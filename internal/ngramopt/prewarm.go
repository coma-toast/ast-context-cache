package ngramopt

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/engineclient"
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

var prewarmSlugRe = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

func safePrewarmSlug(repoRoot string) string {
	clean := filepath.Clean(strings.TrimSpace(repoRoot))
	if clean == "" || clean == "." {
		return "default"
	}
	base := prewarmSlugRe.ReplaceAllString(filepath.Base(clean), "_")
	sum := sha256.Sum256([]byte(clean))
	return base + "_" + hex.EncodeToString(sum[:4])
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
