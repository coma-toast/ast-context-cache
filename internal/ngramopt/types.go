// Package ngramopt implements the native Go Repo N-Gram Cache Optimizer for Dragonfly.
package ngramopt

// ScanOptions controls repository scanning, filtering, and external parse caching.
type ScanOptions struct {
	Scope           string
	MaxFiles        int
	MaxFileBytes    int64
	CacheDir        string
	HotFiles        map[string]float64
	IncludeExported bool
}

// RepoOptConfig holds per-repository overrides loaded from .ngram-opt.toml.
type RepoOptConfig struct {
	Canonical          map[string]string   `toml:"canonical" json:"canonical"`
	Synonyms           map[string][]string `toml:"synonyms" json:"synonyms"`
	Ignore             []string            `toml:"ignore" json:"ignore"`
	Languages          []string            `toml:"languages" json:"languages"`
	TestCmd            string              `toml:"test_cmd" json:"test_cmd"`
	MaxFiles           int                 `toml:"max_files" json:"max_files"`
	MaxFileBytes       int64               `toml:"max_file_bytes" json:"max_file_bytes"`
	AllowPublicRenames bool                `toml:"allow_public_renames" json:"allow_public_renames"`
	TestTimeoutSec     int                 `toml:"test_timeout_s" json:"test_timeout_s"`
}

// FileScanEntry describes one scanned file that passed all safety and ignore filters.
type FileScanEntry struct {
	RelPath    string `json:"rel_path"`
	AbsPath    string `json:"abs_path"`
	Language   string `json:"language"`
	ParserMode string `json:"parser_mode"` // "ast" or "token_only"
	SizeBytes  int64  `json:"size_bytes"`
	MtimeNS    int64  `json:"mtime_ns"`
	SHA256     string `json:"sha256"`
}

// SymbolOccurrence is a scope-bound local identifier occurrence eligible for safe unification.
type SymbolOccurrence struct {
	File      string `json:"file"`
	Language  string `json:"language"`
	ScopeID   string `json:"scope_id"`
	Name      string `json:"name"`
	Kind      string `json:"kind"` // "local" or "param"
	StartByte int    `json:"start_byte"`
	EndByte   int    `json:"end_byte"`
	Line      int    `json:"line"`
}

// FunctionSig captures a function/method signature for prefix and parameter-order analysis.
type FunctionSig struct {
	File          string   `json:"file"`
	Language      string   `json:"language"`
	Package       string   `json:"package,omitempty"`
	Name          string   `json:"name"`
	IsExported    bool     `json:"is_exported"`
	IsMethod      bool     `json:"is_method,omitempty"`
	Params        []string `json:"params"`
	NameStartByte int      `json:"name_start_byte,omitempty"`
	NameEndByte   int      `json:"name_end_byte,omitempty"`
	StartByte     int      `json:"start_byte"`
	EndByte       int      `json:"end_byte"`
	Line          int      `json:"line"`
	CallCount     int      `json:"call_count"`
}

// IdentRef records a non-string, non-comment identifier reference for safe call-site renaming.
type IdentRef struct {
	File      string `json:"file"`
	Language  string `json:"language"`
	Qualifier string `json:"qualifier,omitempty"`
	Name      string `json:"name"`
	StartByte int    `json:"start_byte"`
	EndByte   int    `json:"end_byte"`
	Line      int    `json:"line"`
	IsImport  bool   `json:"is_import,omitempty"`
}

// BoilerplateIdiom captures a repeated structural/token pattern across files.
type BoilerplateIdiom struct {
	File       string `json:"file"`
	Language   string `json:"language"`
	Kind       string `json:"kind"`
	Normalized string `json:"normalized"`
	RawLine    string `json:"raw_line,omitempty"`
	LeadingWS  string `json:"leading_ws,omitempty"`
	StartByte  int    `json:"start_byte"`
	EndByte    int    `json:"end_byte"`
	Line       int    `json:"line"`
}

// AdvisoryItem records a contract-protected symbol excluded from automated edits.
type AdvisoryItem struct {
	File   string `json:"file"`
	Name   string `json:"name"`
	Reason string `json:"reason"` // "exported_api", "wire_schema", "sql_column", "http_param", "cli_flag"
	Line   int    `json:"line"`
}

// FileParseSummary is the cached per-file extraction result stored outside the target repo.
type FileParseSummary struct {
	Entry        FileScanEntry       `json:"entry"`
	LocalSymbols []SymbolOccurrence  `json:"local_symbols,omitempty"`
	ScopeNames   map[string][]string `json:"scope_names,omitempty"`
	Functions    []FunctionSig       `json:"functions,omitempty"`
	IdentRefs    []IdentRef          `json:"ident_refs,omitempty"`
	Idioms       []BoilerplateIdiom  `json:"idioms,omitempty"`
	Advisories   []AdvisoryItem      `json:"advisories,omitempty"`
}

// ExtractResult is the aggregated output of scanning and extracting a repository.
type ExtractResult struct {
	RepoRoot     string              `json:"repo_root"`
	Config       RepoOptConfig       `json:"config"`
	Files        []FileScanEntry     `json:"files"`
	LocalSymbols []SymbolOccurrence  `json:"local_symbols"`
	ScopeNames   map[string][]string `json:"scope_names"`
	Functions    []FunctionSig       `json:"functions"`
	IdentRefs    []IdentRef          `json:"ident_refs,omitempty"`
	Idioms       []BoilerplateIdiom  `json:"idioms"`
	Advisories   []AdvisoryItem      `json:"advisories"`
	SkipCounts   map[string]int      `json:"skip_counts"`
	CacheHits    int                 `json:"cache_hits"`
	CacheMisses  int                 `json:"cache_misses"`
}
