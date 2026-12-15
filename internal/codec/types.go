// Package codec implements an append-only, prefix-free symbol-space codec and
// zero-lag streaming byte-trie decoder calibrated against o200k_base BPE counts.
package codec

// Alphabet identifies the symbol encoding scheme used by a Codebook.
type Alphabet string

const (
	// AlphabetSectionMnemonic encodes paths as §<2-char mnemonic> (e.g. §cn) and
	// macros as §<2-digit id> (e.g. §01).
	AlphabetSectionMnemonic Alphabet = "section_mnemonic"
	// AlphabetCircledSingle assigns verified single-token non-ASCII glyphs (①..⑤,
	// neutral geometric shapes, and non-confusable Greek letters) for maximum density.
	AlphabetCircledSingle Alphabet = "circled_single"
	// AlphabetHybrid uses semantic §<2-char mnemonic> symbols for paths and single-token
	// non-ASCII glyphs for repeated verbatim macros.
	AlphabetHybrid Alphabet = "hybrid"

	escapeSigil = "§"
)

// Kind classifies a codebook entry.
type Kind string

const (
	KindPath     Kind = "path"
	KindMacro    Kind = "macro"
	KindTemplate Kind = "template"
)

// Entry is one immutable symbol mapping in a Codebook.
type Entry struct {
	ID         int    `json:"id"`
	Symbol     string `json:"symbol"`
	Value      string `json:"value"`
	Kind       Kind   `json:"kind"`
	Arity      int    `json:"arity,omitempty"`
	OrigTokens int    `json:"orig_tokens"`
	SymTokens  int    `json:"sym_tokens"`
	SeenCount  int    `json:"seen_count"`
}

// MineOptions configures path, macro, and parameterized template candidate selection.
type MineOptions struct {
	EnablePaths               bool
	EnableMacros              bool
	EnableTemplates           bool
	RequireBalancedDelimiters bool
	MaxTemplateLines          int
	MaxTemplateBytes          int
	MinPathFreq               int
	MinPathTokens             int
	MinMacroFreq              int
	MinMacroTokens            int
	MinTemplateFreq           int
	MinTemplateFixedTokens    int
	MaxTemplateArity          int
	MinNetSavings             int
	MaxEntries                int
	// MaxTemplateEntries caps how many of the MaxEntries slots parameterized
	// templates may occupy. The codebook is append-only, so templates mined
	// early would otherwise consume the whole book and starve later path and
	// macro mining for the rest of the session.
	MaxTemplateEntries int
	AmortizeTurns      int
}

// DefaultMineOptions returns conservative break-even mining defaults.
func DefaultMineOptions() MineOptions {
	return MineOptions{
		EnablePaths:            true,
		EnableMacros:           true,
		EnableTemplates:        false,
		MaxTemplateLines:       4,
		MaxTemplateBytes:       320,
		MinPathFreq:            2,
		MinPathTokens:          3,
		MinMacroFreq:           2,
		MinMacroTokens:         6,
		MinTemplateFreq:        2,
		MinTemplateFixedTokens: 5,
		MaxTemplateArity:       3,
		MinNetSavings:          4,
		MaxEntries:             64,
		// One third of the codebook: enough for the highest-value repeated
		// patterns while leaving the majority of slots for paths and macros.
		MaxTemplateEntries: 21,
		AmortizeTurns:      1,
	}
}

// DefaultRepoMineOptions returns repo-level mining defaults supporting deeper multi-line
// declaration preambles (e.g. HTTP handlers and method receivers) while enforcing balanced delimiters.
func DefaultRepoMineOptions() MineOptions {
	o := DefaultMineOptions()
	o.EnableTemplates = true
	o.RequireBalancedDelimiters = true
	o.MaxTemplateLines = 8
	o.MaxTemplateBytes = 512
	return o
}

func (o MineOptions) normalized() MineOptions {
	d := DefaultMineOptions()
	if o.MaxTemplateLines <= 0 {
		o.MaxTemplateLines = d.MaxTemplateLines
	}
	if o.MaxTemplateBytes <= 0 {
		o.MaxTemplateBytes = d.MaxTemplateBytes
	}
	if o.MinPathFreq <= 0 {
		o.MinPathFreq = d.MinPathFreq
	}
	if o.MinPathTokens <= 0 {
		o.MinPathTokens = d.MinPathTokens
	}
	if o.MinMacroFreq <= 0 {
		o.MinMacroFreq = d.MinMacroFreq
	}
	if o.MinMacroTokens <= 0 {
		o.MinMacroTokens = d.MinMacroTokens
	}
	if o.MinTemplateFreq <= 0 {
		o.MinTemplateFreq = d.MinTemplateFreq
	}
	if o.MinTemplateFixedTokens <= 0 {
		o.MinTemplateFixedTokens = d.MinTemplateFixedTokens
	}
	if o.MaxTemplateArity <= 0 {
		o.MaxTemplateArity = d.MaxTemplateArity
	}
	if o.MinNetSavings <= 0 {
		o.MinNetSavings = d.MinNetSavings
	}
	if o.MaxEntries <= 0 {
		o.MaxEntries = d.MaxEntries
	}
	if o.MaxTemplateEntries <= 0 {
		o.MaxTemplateEntries = d.MaxTemplateEntries
	}
	if o.MaxTemplateEntries > o.MaxEntries {
		o.MaxTemplateEntries = o.MaxEntries
	}
	if o.AmortizeTurns <= 0 {
		o.AmortizeTurns = 1
	}
	return o
}

// Snapshot is the JSON-serializable state of a Codebook.
type Snapshot struct {
	Alphabet     Alphabet `json:"alphabet"`
	EscapeSigil  string   `json:"escape_sigil"`
	Entries      []Entry  `json:"entries"`
	EmittedCount int      `json:"emitted_count"`
}

// singleTokenPool lists 48 non-ASCII characters verified to encode as 1 BPE token
// in o200k_base while avoiding common code punctuation (·, —, «, ») and
// ASCII-homoglyph uppercase Greek letters.
var singleTokenPool = []string{
	// Circled digits (5)
	"①", "②", "③", "④", "⑤",
	// Neutral geometric shapes (18)
	"◆", "◇", "●", "○", "■", "□", "▲", "△", "▼", "▽", "★", "☆", "◎", "►", "▶", "▪", "▫", "▬",
	// Non-confusable Greek letters (25)
	"λ", "ψ", "Ω", "δ", "θ", "ξ", "Σ", "Φ", "Λ", "Θ", "Γ", "α", "β", "γ", "ε", "ζ", "η", "κ", "ν", "π", "σ", "τ", "φ", "χ", "ω",
}

// SingleTokenPool returns a copy of the verified single-token non-ASCII symbol pool.
func SingleTokenPool() []string {
	out := make([]string, len(singleTokenPool))
	copy(out, singleTokenPool)
	return out
}

var poolGlyphSet = func() map[string]bool {
	m := make(map[string]bool, len(singleTokenPool))
	for _, g := range singleTokenPool {
		m[g] = true
	}
	return m
}()
