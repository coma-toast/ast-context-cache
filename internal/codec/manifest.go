package codec

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gopkg.in/yaml.v3"
)

// RepoManifest declares explicit repo-level macro and parameterized template pattern runes
// (typically loaded from .ast-codec.yaml at a project root).
type RepoManifest struct {
	Version        int           `yaml:"version"`
	Alphabet       Alphabet      `yaml:"alphabet,omitempty"`
	AutoTemplates  bool          `yaml:"auto_templates,omitempty"`
	UnguidedMacros *bool         `yaml:"unguided_macros,omitempty"`
	Patterns       []PatternSpec `yaml:"patterns"`
}

// ManifestWarning flags pattern definitions that hurt LLM authoring reliability.
type ManifestWarning struct {
	Symbol  string `json:"symbol"`
	Code    string `json:"code"`
	Message string `json:"message"`
}

// PatternSpec defines one symbol-to-template mapping in a RepoManifest.
type PatternSpec struct {
	Symbol      string `yaml:"symbol"`
	Description string `yaml:"description,omitempty"`
	Template    string `yaml:"template"`
}

// ParseManifest parses and validates a YAML repo pattern manifest.
func ParseManifest(data []byte) (*RepoManifest, error) {
	var m RepoManifest
	if err := yaml.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("parse repo codec manifest: %w", err)
	}
	if m.Version == 0 {
		m.Version = 1
	}
	if m.Version != 1 {
		return nil, fmt.Errorf("unsupported repo codec manifest version %d", m.Version)
	}
	seenSyms := make([]string, 0, len(m.Patterns))
	seenTmpls := make(map[string]bool, len(m.Patterns))
	for i, p := range m.Patterns {
		if p.Symbol == "" {
			return nil, fmt.Errorf("pattern[%d]: empty symbol", i)
		}
		if p.Template == "" {
			return nil, fmt.Errorf("pattern[%d] (%q): empty template", i, p.Symbol)
		}
		if strings.ContainsAny(p.Symbol, " \t\r\n(),$") || strings.ContainsRune(p.Symbol, '\x00') {
			return nil, fmt.Errorf("pattern[%d] (%q): symbol contains forbidden characters", i, p.Symbol)
		}
		if seenTmpls[p.Template] {
			return nil, fmt.Errorf("pattern[%d] (%q): duplicate template", i, p.Symbol)
		}
		seenTmpls[p.Template] = true
		for _, prev := range seenSyms {
			if prev == p.Symbol || strings.HasPrefix(p.Symbol, prev) || strings.HasPrefix(prev, p.Symbol) {
				return nil, fmt.Errorf("pattern[%d] (%q): collides with symbol %q", i, p.Symbol, prev)
			}
		}
		seenSyms = append(seenSyms, p.Symbol)
	}
	return &m, nil
}

// LoadRepoManifest loads .ast-codec.yaml or .ast-codec.yml from projectPath, returning (nil, nil)
// when no manifest exists.
func LoadRepoManifest(projectPath string) (*RepoManifest, error) {
	if projectPath == "" {
		return nil, nil
	}
	for _, name := range []string{".ast-codec.yaml", ".ast-codec.yml"} {
		full := filepath.Join(projectPath, name)
		raw, err := os.ReadFile(full)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, err
		}
		return ParseManifest(raw)
	}
	return nil, nil
}

// CheckManifestBestPractices inspects patterns for constructs that cause LLMs to drop
// trailing closing delimiters ("unbalanced_braces", "unbalanced_parens", "unbalanced_brackets",
// "unbalanced_quotes") or omit symbol prefixes ("split_identifier").
func CheckManifestBestPractices(m *RepoManifest) []ManifestWarning {
	if m == nil || len(m.Patterns) == 0 {
		return nil
	}
	var warnings []ManifestWarning
	for _, p := range m.Patterns {
		b := inspectDelimiterBalance(p.Template)
		if b.unclosedQuote != 0 {
			warnings = append(warnings, ManifestWarning{
				Symbol:  p.Symbol,
				Code:    "unbalanced_quotes",
				Message: fmt.Sprintf("pattern %q leaves an unclosed %q string/rune literal", p.Symbol, b.unclosedQuote),
			})
		}
		if b.openBraces != b.closeBraces || b.minBraceDepth < 0 {
			warnings = append(warnings, ManifestWarning{
				Symbol: p.Symbol,
				Code:   "unbalanced_braces",
				Message: fmt.Sprintf(
					"pattern %q has %d '{' and %d '}' outside quotes (min depth %d); LLMs frequently drop unmatched closing braces when authoring in rune space",
					p.Symbol, b.openBraces, b.closeBraces, b.minBraceDepth,
				),
			})
		}
		if b.openParens != b.closeParens || b.minParenDepth < 0 {
			warnings = append(warnings, ManifestWarning{
				Symbol: p.Symbol,
				Code:   "unbalanced_parens",
				Message: fmt.Sprintf(
					"pattern %q has %d '(' and %d ')' outside quotes (min depth %d); prefer paren-balanced templates or call-target runes",
					p.Symbol, b.openParens, b.closeParens, b.minParenDepth,
				),
			})
		}
		if b.openBrackets != b.closeBrackets || b.minBracketDepth < 0 {
			warnings = append(warnings, ManifestWarning{
				Symbol: p.Symbol,
				Code:   "unbalanced_brackets",
				Message: fmt.Sprintf(
					"pattern %q has %d '[' and %d ']' outside quotes (min depth %d); prefer bracket-balanced patterns",
					p.Symbol, b.openBrackets, b.closeBrackets, b.minBracketDepth,
				),
			})
		}
		if hasSplitIdentifierSlot(p.Template) {
			warnings = append(warnings, ManifestWarning{
				Symbol: p.Symbol,
				Code:   "split_identifier",
				Message: fmt.Sprintf(
					"pattern %q embeds a $N slot inside an identifier (e.g. handle$1); prefer capturing the full identifier ($1) so symbol names remain intact during reading",
					p.Symbol,
				),
			})
		}
	}
	return warnings
}

type delimiterBalance struct {
	openBraces, closeBraces, minBraceDepth       int
	openParens, closeParens, minParenDepth       int
	openBrackets, closeBrackets, minBracketDepth int
	unclosedQuote                                byte
}

// HasBalancedDelimiters reports whether s has matched braces, parens, brackets, and quotes
// outside quoted literals (supporting Go double-quoted, single-quoted, and raw backtick strings).
func HasBalancedDelimiters(s string) bool {
	b := inspectDelimiterBalance(s)
	return b.unclosedQuote == 0 &&
		b.openBraces == b.closeBraces && b.minBraceDepth >= 0 &&
		b.openParens == b.closeParens && b.minParenDepth >= 0 &&
		b.openBrackets == b.closeBrackets && b.minBracketDepth >= 0
}

func inspectDelimiterBalance(s string) delimiterBalance {
	var b delimiterBalance
	var braceDepth, parenDepth, bracketDepth int
	var quote byte
	escaped := false

	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if escaped {
				escaped = false
				continue
			}
			if c == '\\' && (quote == '"' || quote == '\'') {
				escaped = true
				continue
			}
			if c == quote {
				quote = 0
			}
			continue
		}
		switch c {
		case '"', '\'', '`':
			quote = c
		case '{':
			b.openBraces++
			braceDepth++
		case '}':
			b.closeBraces++
			braceDepth--
			if braceDepth < b.minBraceDepth {
				b.minBraceDepth = braceDepth
			}
		case '(':
			b.openParens++
			parenDepth++
		case ')':
			b.closeParens++
			parenDepth--
			if parenDepth < b.minParenDepth {
				b.minParenDepth = parenDepth
			}
		case '[':
			b.openBrackets++
			bracketDepth++
		case ']':
			b.closeBrackets++
			bracketDepth--
			if bracketDepth < b.minBracketDepth {
				b.minBracketDepth = bracketDepth
			}
		}
	}
	b.unclosedQuote = quote
	return b
}

func hasSplitIdentifierSlot(tmpl string) bool {
	for i := 0; i+1 < len(tmpl); i++ {
		if tmpl[i] == '$' && tmpl[i+1] >= '1' && tmpl[i+1] <= '9' {
			if i+2 < len(tmpl) && tmpl[i+2] >= '0' && tmpl[i+2] <= '9' {
				continue
			}
			leftIdent := i > 0 && isIdentByte(tmpl[i-1])
			rightIdent := i+2 < len(tmpl) && isIdentByte(tmpl[i+2])
			if leftIdent || rightIdent {
				return true
			}
			i++
		}
	}
	return false
}

// ApplyManifest registers all declared patterns from m onto cb.
func (cb *Codebook) ApplyManifest(m *RepoManifest) ([]Entry, error) {
	if cb == nil || m == nil || len(m.Patterns) == 0 {
		return nil, nil
	}
	added := make([]Entry, 0, len(m.Patterns))
	for _, p := range m.Patterns {
		e, err := cb.RegisterPattern(p.Symbol, p.Template)
		if err != nil {
			return added, err
		}
		added = append(added, e)
	}
	return added, nil
}
