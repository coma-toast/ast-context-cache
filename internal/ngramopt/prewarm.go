package ngramopt

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/coma-toast/dragonfly/internal/engineclient"
	"github.com/coma-toast/dragonfly/internal/ignorefiles"
)

// PrewarmResult summarizes either an HTTP prewarm push or a local v1 snapshot merge.
type PrewarmResult struct {
	Mode          string `json:"mode"`
	Added         int    `json:"added"`
	Updated       int    `json:"updated"`
	TotalEntries  int    `json:"total_entries"`
	PreservedHits int    `json:"preserved_hits"`
	SnapshotPath  string `json:"snapshot_path,omitempty"`
}

const maxPrewarmFileBytes = 256 * 1024

var prewarmSlugRe = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

// RepoID returns the deterministic N-gram repository identifier for repoRoot,
// or "" when repoRoot is empty or ".".
func RepoID(repoRoot string) string {
	clean := filepath.Clean(strings.TrimSpace(repoRoot))
	if clean == "" || clean == "." {
		return ""
	}
	base := prewarmSlugRe.ReplaceAllString(filepath.Base(clean), "_")
	sum := sha256.Sum256([]byte(clean))
	return base + "_" + hex.EncodeToString(sum[:4])
}

func safePrewarmSlug(repoRoot string) string {
	if id := RepoID(repoRoot); id != "" {
		return id
	}
	return "default"
}

// IsSecretOrIgnoredPath reports whether a project-relative path looks like a secret or key file.
func IsSecretOrIgnoredPath(rel string) bool {
	base := strings.ToLower(filepath.Base(rel))
	if strings.HasPrefix(base, ".env") || strings.HasSuffix(base, ".pem") || strings.HasSuffix(base, ".key") || strings.HasSuffix(base, ".p12") {
		return true
	}
	if strings.Contains(base, "secret") || strings.Contains(base, "credential") {
		return true
	}
	return false
}

// CollectSafeFileTexts reads up to maxFiles non-secret, non-ignored UTF-8 files from paths
// under projectPath, deduping cleaned paths and capping each file read at maxBytesPerFile.
func CollectSafeFileTexts(projectPath string, paths []string, maxFiles, maxBytesPerFile int) []string {
	cleanRoot := filepath.Clean(strings.TrimSpace(projectPath))
	if cleanRoot == "" || cleanRoot == "." || len(paths) == 0 {
		return nil
	}
	if maxFiles <= 0 {
		maxFiles = 20
	}
	ign := ignorefiles.New(cleanRoot, []string{"node_modules", ".git", "vendor"})
	seen := make(map[string]bool, len(paths))
	var texts []string
	for _, p := range paths {
		if len(texts) >= maxFiles {
			break
		}
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		abs := p
		if !filepath.IsAbs(abs) {
			abs = filepath.Join(cleanRoot, p)
		}
		abs = filepath.Clean(abs)
		if seen[abs] {
			continue
		}
		seen[abs] = true
		if txt, ok := readSafeFileText(cleanRoot, abs, ign, maxBytesPerFile); ok {
			texts = append(texts, txt)
		}
	}
	return texts
}

// CollectSafeDraftTexts walks projectPath and collects up to maxFiles non-secret,
// non-ignored UTF-8 files for Dragonfly Engine N-gram prewarming.
func CollectSafeDraftTexts(projectPath string, maxFiles int) []string {
	cleanRoot := filepath.Clean(strings.TrimSpace(projectPath))
	if cleanRoot == "" || cleanRoot == "." {
		return nil
	}
	if maxFiles <= 0 {
		maxFiles = 20
	}
	ign := ignorefiles.New(cleanRoot, []string{"node_modules", ".git", "vendor"})
	var texts []string
	_ = filepath.WalkDir(cleanRoot, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == "node_modules" || name == "vendor" {
				return filepath.SkipDir
			}
			if ign != nil && path != cleanRoot && ign.Excluded(path, true) {
				return filepath.SkipDir
			}
			return nil
		}
		if len(texts) >= maxFiles {
			return fs.SkipAll
		}
		if txt, ok := readSafeFileText(cleanRoot, path, ign, 0); ok {
			texts = append(texts, txt)
		}
		return nil
	})
	return texts
}

func readSafeFileText(projectPath, abs string, ign *ignorefiles.Matcher, maxBytes int) (string, bool) {
	rel, err := filepath.Rel(projectPath, abs)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", false
	}
	if IsSecretOrIgnoredPath(rel) {
		return "", false
	}
	if ign != nil && ign.Excluded(abs, false) {
		return "", false
	}
	info, err := os.Stat(abs)
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		return "", false
	}
	if maxBytes <= 0 && info.Size() > maxPrewarmFileBytes {
		return "", false
	}
	f, err := os.Open(abs)
	if err != nil {
		return "", false
	}
	defer f.Close()
	limit := int64(maxPrewarmFileBytes)
	if maxBytes > 0 && int64(maxBytes) < limit {
		limit = int64(maxBytes)
	}
	raw, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || len(raw) == 0 {
		return "", false
	}
	if int64(len(raw)) > limit {
		raw = trimIncompleteTrailingRune(raw[:limit])
	}
	if len(raw) == 0 || !utf8.Valid(raw) {
		return "", false
	}
	return string(raw), true
}

func trimIncompleteTrailingRune(b []byte) []byte {
	for i := 1; i <= 3 && i <= len(b); i++ {
		if utf8.RuneStart(b[len(b)-i]) {
			if !utf8.FullRune(b[len(b)-i:]) {
				return b[:len(b)-i]
			}
			return b
		}
	}
	return b
}

// PrewarmRepo pushes texts to Dragonfly Engine via HTTP if enabled, or merges an
// atomic v1 JSON snapshot into snapshotDir when running offline.
func PrewarmRepo(ctx context.Context, client *engineclient.Client, repoRoot, repoID, model, vocabKey string, texts []string, snapshotDir string) (PrewarmResult, error) {
	if repoID == "" {
		repoID = safePrewarmSlug(repoRoot)
	}
	if client != nil && client.Enabled() {
		resp, err := client.Prewarm(ctx, engineclient.PrewarmRequest{
			RepoID:   repoID,
			Model:    model,
			VocabKey: vocabKey,
			Texts:    texts,
			Weight:   1,
		})
		if err == nil {
			return PrewarmResult{
				Mode:         "http",
				Added:        resp.EntriesAdded,
				TotalEntries: resp.TotalEntries,
			}, nil
		}
	}

	if snapshotDir == "" {
		home, _ := os.UserHomeDir()
		snapshotDir = filepath.Join(home, ".omlx", "cache", "ngram")
	}
	if err := os.MkdirAll(snapshotDir, 0o755); err != nil {
		return PrewarmResult{}, err
	}
	snapPath := filepath.Join(snapshotDir, repoID+".json")

	type snapDoc struct {
		Version int              `json:"version"`
		RepoID  string           `json:"repo_id"`
		Entries []map[string]any `json:"entries"`
	}
	doc := snapDoc{Version: 1, RepoID: repoID}
	if raw, err := os.ReadFile(snapPath); err == nil {
		_ = json.Unmarshal(raw, &doc)
	}

	existing := map[string]map[string]any{}
	preservedHits := 0
	for _, e := range doc.Entries {
		if k, ok := e["k"].(string); ok {
			existing[k] = e
			if h, ok := e["hits"].(float64); ok {
				preservedHits += int(h)
			}
		}
	}

	tok, _ := NewTokenizer(TokenizerConfig{Mode: "offline"})
	now := float64(time.Now().Unix())
	added, updated := 0, 0
	for _, txt := range texts {
		ids := tok.Encode(txt)
		for order := 3; order <= 8; order++ {
			if len(ids) < order+1 {
				continue
			}
			for i := 0; i <= len(ids)-order-1; i++ {
				ctxIDs := ids[i : i+order]
				candIDs := ids[i+order : min(len(ids), i+order+3)]
				k := fmt.Sprintf("%x", keyFromIDs(ctxIDs))
				if prev, ok := existing[k]; ok {
					occ, _ := prev["occ"].(float64)
					prev["occ"] = occ + 1
					updated++
				} else {
					entry := map[string]any{
						"k":    k,
						"c":    candIDs,
						"occ":  1,
						"hits": 0,
						"acc":  0,
						"prop": 0,
						"miss": 0,
						"ca":   now,
						"ls":   now,
						"lh":   0.0,
						"ttl":  3600.0,
						"exp":  now + 3600.0,
					}
					existing[k] = entry
					doc.Entries = append(doc.Entries, entry)
					added++
				}
			}
		}
	}

	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return PrewarmResult{}, err
	}
	tmpPath := fmt.Sprintf("%s.tmp.%d", snapPath, time.Now().UnixNano())
	if err := os.WriteFile(tmpPath, data, 0o644); err != nil {
		return PrewarmResult{}, err
	}
	if err := os.Rename(tmpPath, snapPath); err != nil {
		_ = os.Remove(tmpPath)
		return PrewarmResult{}, err
	}
	return PrewarmResult{
		Mode:          "local_snapshot",
		Added:         added,
		Updated:       updated,
		TotalEntries:  len(doc.Entries),
		PreservedHits: preservedHits,
		SnapshotPath:  snapPath,
	}, nil
}
