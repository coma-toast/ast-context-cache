package ngramopt

import (
	"os"
	"path/filepath"

	"github.com/BurntSushi/toml"
)

const (
	defaultMaxFiles     = 2000
	defaultMaxFileBytes = 256 * 1024
	defaultTestTimeout  = 120
)

// DefaultConfig returns the default RepoOptConfig values.
func DefaultConfig() RepoOptConfig {
	return RepoOptConfig{
		Canonical:      map[string]string{},
		Synonyms:       map[string][]string{},
		MaxFiles:       defaultMaxFiles,
		MaxFileBytes:   defaultMaxFileBytes,
		TestTimeoutSec: defaultTestTimeout,
	}
}

// LoadConfig loads <repoRoot>/.ngram-opt.toml if present, returning defaults otherwise.
func LoadConfig(repoRoot string) (RepoOptConfig, error) {
	cfg := DefaultConfig()
	path := filepath.Join(repoRoot, ".ngram-opt.toml")
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return cfg, err
	}
	if _, err := toml.Decode(string(data), &cfg); err != nil {
		return cfg, err
	}
	if cfg.Canonical == nil {
		cfg.Canonical = map[string]string{}
	}
	if cfg.Synonyms == nil {
		cfg.Synonyms = map[string][]string{}
	}
	if cfg.MaxFiles <= 0 {
		cfg.MaxFiles = defaultMaxFiles
	}
	if cfg.MaxFileBytes <= 0 {
		cfg.MaxFileBytes = defaultMaxFileBytes
	}
	if cfg.TestTimeoutSec <= 0 {
		cfg.TestTimeoutSec = defaultTestTimeout
	}
	return cfg, nil
}
