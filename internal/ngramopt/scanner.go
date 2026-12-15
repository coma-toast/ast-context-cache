package ngramopt

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/ignorefiles"
)

var (
	vendorDirs = map[string]bool{
		"node_modules": true, "vendor": true, "target": true,
		".venv": true, "venv": true, "env": true,
		"dist": true, "build": true, "__pycache__": true,
		".git": true, ".astcache": true, ".dragonfly": true,
		"bower_components": true, "Pods": true,
	}
	lockfileNames = map[string]bool{
		"package-lock.json": true, "pnpm-lock.yaml": true, "yarn.lock": true,
		"Cargo.lock": true, "uv.lock": true, "poetry.lock": true,
		"go.sum": true, "Gemfile.lock": true, "composer.lock": true,
	}
	secretExtensions = map[string]bool{
		".pem": true, ".key": true, ".p12": true, ".pfx": true,
	}
)

const parseCacheVersion = 2

type parseCacheFile struct {
	Version int                         `json:"version"`
	Entries map[string]FileParseSummary `json:"entries"`
}

func defaultParseCacheDir() string {
	return filepath.Join(db.GetDataDir(), "ngramopt-cache")
}

func parseCachePath(repoRoot, cacheDir string) string {
	if cacheDir == "" {
		cacheDir = defaultParseCacheDir()
	}
	abs, err := filepath.Abs(repoRoot)
	if err != nil {
		abs = repoRoot
	}
	sum := sha256.Sum256([]byte(abs))
	return filepath.Join(cacheDir, hex.EncodeToString(sum[:12])+".json")
}

func loadParseCache(path string) parseCacheFile {
	out := parseCacheFile{Version: parseCacheVersion, Entries: map[string]FileParseSummary{}}
	raw, err := os.ReadFile(path)
	if err != nil {
		return out
	}
	var parsed parseCacheFile
	if err := json.Unmarshal(raw, &parsed); err != nil || parsed.Version != parseCacheVersion || parsed.Entries == nil {
		return out
	}
	return parsed
}

func saveParseCache(path string, cache parseCacheFile) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	raw, err := json.Marshal(cache)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func isSecretFile(base string) bool {
	low := strings.ToLower(base)
	if low == ".env" || strings.HasPrefix(low, ".env.") {
		return true
	}
	if strings.HasPrefix(low, "id_rsa") || strings.HasPrefix(low, "id_ed25519") {
		return true
	}
	if secretExtensions[filepath.Ext(low)] {
		return true
	}
	return strings.Contains(low, "secret") || strings.Contains(low, "credential")
}

func isMinifiedOrGenerated(base string, content []byte) bool {
	low := strings.ToLower(base)
	if strings.HasSuffix(low, ".min.js") || strings.HasSuffix(low, ".min.css") ||
		strings.HasSuffix(low, ".pb.go") || strings.HasSuffix(low, "_pb2.py") {
		return true
	}
	headLen := min(len(content), 512)
	head := string(content[:headLen])
	return strings.Contains(head, "Code generated") && strings.Contains(head, "DO NOT EDIT")
}

func isBinaryContent(content []byte) bool {
	sample := content[:min(len(content), 8192)]
	if bytes.IndexByte(sample, 0) >= 0 {
		return true
	}
	return !utf8.Valid(content)
}

// DiscoverFiles walks repoRoot honoring .gitignore, built-in safety filters, --scope, and max-files.
func DiscoverFiles(repoRoot string, cfg RepoOptConfig, opts ScanOptions) ([]FileScanEntry, map[string]int, error) {
	skips := map[string]int{}
	maxFiles := opts.MaxFiles
	if maxFiles <= 0 {
		maxFiles = cfg.MaxFiles
	}
	if maxFiles <= 0 {
		maxFiles = defaultMaxFiles
	}
	maxBytes := opts.MaxFileBytes
	if maxBytes <= 0 {
		maxBytes = cfg.MaxFileBytes
	}
	if maxBytes <= 0 {
		maxBytes = defaultMaxFileBytes
	}

	absRoot, err := filepath.Abs(repoRoot)
	if err != nil {
		return nil, skips, err
	}
	scopePrefix := filepath.ToSlash(strings.Trim(strings.TrimSpace(opts.Scope), "/"))
	matcher := ignorefiles.New(absRoot, cfg.Ignore)

	langAllow := map[string]bool{}
	for _, l := range cfg.Languages {
		if norm := strings.ToLower(strings.TrimSpace(l)); norm != "" {
			langAllow[norm] = true
		}
	}

	var entries []FileScanEntry
	err = filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return nil
		}
		if path == absRoot {
			return nil
		}
		base := d.Name()
		if d.IsDir() {
			if vendorDirs[base] {
				skips["vendor"]++
				return filepath.SkipDir
			}
			if matcher.Excluded(path, true) {
				skips["gitignore"]++
				return filepath.SkipDir
			}
			return nil
		}
		if d.Type()&os.ModeSymlink != 0 {
			skips["symlink"]++
			return nil
		}

		rel, relErr := filepath.Rel(absRoot, path)
		if relErr != nil {
			return nil
		}
		relSlash := filepath.ToSlash(rel)
		if scopePrefix != "" && relSlash != scopePrefix && !strings.HasPrefix(relSlash, scopePrefix+"/") {
			skips["scope"]++
			return nil
		}
		if isSecretFile(base) {
			skips["secret"]++
			return nil
		}
		if ignorefiles.IsIgnoreFileName(base) {
			skips["ignorefile"]++
			return nil
		}
		if lockfileNames[base] {
			skips["lockfile"]++
			return nil
		}
		if matcher.Excluded(path, false) {
			skips["gitignore"]++
			return nil
		}

		info, statErr := d.Info()
		if statErr != nil {
			return nil
		}
		if info.Size() > maxBytes {
			skips["too_large"]++
			return nil
		}
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			return nil
		}
		if isBinaryContent(raw) {
			skips["binary"]++
			return nil
		}
		if isMinifiedOrGenerated(base, raw) {
			skips["generated"]++
			return nil
		}

		lang, mode := detectLanguageAndMode(relSlash)
		if len(langAllow) > 0 && !langAllow[lang] {
			skips["language"]++
			return nil
		}
		if len(entries) >= maxFiles {
			skips["max_files"]++
			return nil
		}

		sum := sha256.Sum256(raw)
		entries = append(entries, FileScanEntry{
			RelPath:    relSlash,
			AbsPath:    path,
			Language:   lang,
			ParserMode: mode,
			SizeBytes:  info.Size(),
			MtimeNS:    info.ModTime().UnixNano(),
			SHA256:     hex.EncodeToString(sum[:]),
		})
		return nil
	})
	if err != nil {
		return nil, skips, err
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].RelPath < entries[j].RelPath
	})
	return entries, skips, nil
}

func detectLanguageAndMode(relPath string) (string, string) {
	switch strings.ToLower(filepath.Ext(relPath)) {
	case ".py":
		return "python", "ast"
	case ".ts":
		return "typescript", "ast"
	case ".tsx":
		return "tsx", "ast"
	case ".js", ".mjs", ".cjs":
		return "javascript", "ast"
	case ".jsx":
		return "tsx", "ast"
	case ".go":
		return "go", "ast"
	case ".rs":
		return "rust", "ast"
	default:
		return "text", "token_only"
	}
}
