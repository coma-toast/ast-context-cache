package codec

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"unicode"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

// Codebook holds an append-only, prefix-free table of path and macro symbol mappings.
// Existing entries never change ID or Symbol once assigned, keeping prompt prefixes stable.
type Codebook struct {
	alphabet     Alphabet
	entries      []Entry
	bySymbol     map[string]Entry
	byValue      map[string]Entry
	emittedCount int
	escapeSigil  string
	singleIdx    int
	macroSeq     int
	encCache     *encoderIndex
}

// NewCodebook creates an empty append-only Codebook for alphabet.
func NewCodebook(alphabet Alphabet) *Codebook {
	if alphabet == "" {
		alphabet = AlphabetSectionMnemonic
	}
	return &Codebook{
		alphabet:    alphabet,
		bySymbol:    make(map[string]Entry),
		byValue:     make(map[string]Entry),
		escapeSigil: escapeSigil,
	}
}

// Alphabet returns the configured symbol alphabet.
func (cb *Codebook) Alphabet() Alphabet {
	return cb.alphabet
}

// Entries returns a copy of all registered codebook entries in assignment order.
func (cb *Codebook) Entries() []Entry {
	out := make([]Entry, len(cb.entries))
	copy(out, cb.entries)
	return out
}

// Len returns the number of registered entries.
func (cb *Codebook) Len() int {
	return len(cb.entries)
}

// LenByKind counts entries of one kind currently in the codebook.
func (cb *Codebook) LenByKind(k Kind) int {
	n := 0
	for _, e := range cb.entries {
		if e.Kind == k {
			n++
		}
	}
	return n
}

// ResolveSymbol returns the expanded value for sym if registered.
func (cb *Codebook) ResolveSymbol(sym string) (string, bool) {
	e, ok := cb.bySymbol[sym]
	if !ok {
		return "", false
	}
	return e.Value, true
}

// EncodePath rewrites relPath using the longest matching registered path prefix.
func (cb *Codebook) EncodePath(relPath string) string {
	norm := filepath.ToSlash(relPath)
	bestLen := 0
	var best Entry
	for _, e := range cb.entries {
		if e.Kind != KindPath {
			continue
		}
		if len(e.Value) > bestLen && (norm == e.Value || strings.HasPrefix(norm, e.Value+"/")) {
			best = e
			bestLen = len(e.Value)
		}
	}
	if bestLen == 0 {
		return cb.escapeText(norm)
	}
	return best.Symbol + cb.escapeText(norm[bestLen:])
}

// DecodePath expands a symbol-encoded path back to its original path.
func (cb *Codebook) DecodePath(symPath string) string {
	return cb.Decode(symPath)
}

// Legend formats the full legend for all registered entries.
func (cb *Codebook) Legend() string {
	return formatLegend(cb.entries)
}

// DeltaLegend returns a legend containing only entries added since the last MarkEmitted call,
// along with the count of new entries included.
func (cb *Codebook) DeltaLegend() (string, int) {
	return cb.DeltaLegendFrom(cb.emittedCount)
}

// DeltaLegendFrom returns a legend for entries starting at index start,
// along with the count of entries included.
func (cb *Codebook) DeltaLegendFrom(start int) (string, int) {
	if start < 0 {
		start = 0
	}
	if start >= len(cb.entries) {
		return "", 0
	}
	delta := cb.entries[start:]
	return formatLegend(delta), len(delta)
}

// MarkEmitted marks all currently registered entries as emitted to the prompt prefix.
func (cb *Codebook) MarkEmitted() {
	cb.emittedCount = len(cb.entries)
}

// Snapshot returns a serializable copy of the codebook state.
func (cb *Codebook) Snapshot() Snapshot {
	return Snapshot{
		Alphabet:     cb.alphabet,
		EscapeSigil:  cb.escapeSigil,
		Entries:      cb.Entries(),
		EmittedCount: cb.emittedCount,
	}
}

// LoadSnapshot restores a Codebook from a saved Snapshot.
func LoadSnapshot(s Snapshot) *Codebook {
	cb := NewCodebook(s.Alphabet)
	if s.EscapeSigil != "" {
		cb.escapeSigil = s.EscapeSigil
	}
	for _, e := range s.Entries {
		cb.entries = append(cb.entries, e)
		cb.bySymbol[e.Symbol] = e
		cb.byValue[e.Value] = e
		if poolGlyphSet[e.Symbol] {
			for i, g := range singleTokenPool {
				if g == e.Symbol && i+1 > cb.singleIdx {
					cb.singleIdx = i + 1
				}
			}
		}
		if e.Kind == KindMacro || e.Kind == KindTemplate {
			cb.macroSeq++
		}
	}
	if s.EmittedCount > 0 && s.EmittedCount <= len(cb.entries) {
		cb.emittedCount = s.EmittedCount
	}
	return cb
}

// AddPaths selects profitable directory prefixes from relPaths and appends them to cb.
func (cb *Codebook) AddPaths(relPaths []string, opts MineOptions) []Entry {
	opts = opts.normalized()
	if !opts.EnablePaths || len(cb.entries) >= opts.MaxEntries {
		return nil
	}
	normPaths := make([]string, 0, len(relPaths))
	for _, p := range relPaths {
		n := strings.TrimPrefix(filepath.ToSlash(strings.TrimSpace(p)), "./")
		if n != "" {
			normPaths = append(normPaths, n)
		}
	}
	if len(normPaths) == 0 {
		return nil
	}

	// Track which prefix currently covers each path so parent prefixes only receive
	// credit for files not already covered by a deeper registered prefix.
	coveredPrefix := make([]string, len(normPaths))
	for i, p := range normPaths {
		coveredPrefix[i] = cb.longestPathMatch(p)
	}

	// Collect unique directory prefixes of depth >= 1.
	prefixSet := make(map[string]bool)
	for _, p := range normPaths {
		dir := filepath.ToSlash(filepath.Dir(p))
		for dir != "" && dir != "." && dir != "/" {
			if _, exists := cb.byValue[dir]; !exists && !containsEscapeOrPool(dir) {
				prefixSet[dir] = true
			}
			next := filepath.ToSlash(filepath.Dir(dir))
			if next == dir {
				break
			}
			dir = next
		}
	}
	candidates := make([]string, 0, len(prefixSet))
	for dir := range prefixSet {
		candidates = append(candidates, dir)
	}
	sort.Strings(candidates)

	var added []Entry
	for len(cb.entries) < opts.MaxEntries {
		bestDir := ""
		bestSym := ""
		bestNet := -1
		bestFreq := 0
		bestOrigTok := 0
		bestSymTok := 0

		for _, dir := range candidates {
			if _, exists := cb.byValue[dir]; exists {
				continue
			}
			freq := 0
			for i, p := range normPaths {
				if (p == dir || strings.HasPrefix(p, dir+"/")) && len(dir) > len(coveredPrefix[i]) {
					freq++
				}
			}
			if freq < opts.MinPathFreq {
				continue
			}
			origTok := tokens.Count(dir)
			if origTok < opts.MinPathTokens {
				continue
			}
			sym := cb.previewSymbol(KindPath, dir)
			if sym == "" {
				continue
			}
			perHitSaved := tokens.Count(" "+dir+"/file.go") - tokens.Count(" "+sym+"/file.go")
			if perHitSaved <= 0 {
				continue
			}
			legendCost := tokens.Count(" " + sym + "=" + dir + " |")
			net := freq*perHitSaved*opts.AmortizeTurns - legendCost
			if net < opts.MinNetSavings {
				continue
			}
			if net > bestNet || (net == bestNet && dir < bestDir) {
				bestDir = dir
				bestSym = sym
				bestNet = net
				bestFreq = freq
				bestOrigTok = origTok
				bestSymTok = tokens.Count(sym)
			}
		}
		if bestDir == "" {
			break
		}
		entry := cb.register(KindPath, bestSym, bestDir, bestOrigTok, bestSymTok, bestFreq)
		added = append(added, entry)
		for i, p := range normPaths {
			if (p == bestDir || strings.HasPrefix(p, bestDir+"/")) && len(bestDir) > len(coveredPrefix[i]) {
				coveredPrefix[i] = bestDir
			}
		}
	}
	return added
}

// MineMacros discovers repeated multi-line blocks and sub-line code n-grams across corpus
// that achieve net BPE token savings after accounting for legend cost.
func (cb *Codebook) MineMacros(corpus []string, opts MineOptions) []Entry {
	opts = opts.normalized()
	if !opts.EnableMacros || len(cb.entries) >= opts.MaxEntries || len(corpus) == 0 {
		return nil
	}

	// Mask already-registered paths and macros so newly mined macros never overlap them.
	working := make([]string, len(corpus))
	for i, doc := range corpus {
		working[i] = cb.maskRegistered(doc)
	}

	counts := collectMacroCandidates(working, opts.MinMacroFreq)
	if len(counts) == 0 {
		return nil
	}

	type scored struct {
		val        string
		encVal     string
		cnt        int
		origTok    int
		ctxOrigTok int
	}
	pool := make([]scored, 0, len(counts))
	for val, cnt := range counts {
		if cnt < opts.MinMacroFreq {
			continue
		}
		if _, exists := cb.byValue[val]; exists {
			continue
		}
		if containsEscapeOrPool(val) || strings.ContainsRune(val, '\x00') {
			continue
		}
		if opts.RequireBalancedDelimiters && !HasBalancedDelimiters(val) {
			continue
		}
		origTok := tokens.Count(val)
		if origTok < opts.MinMacroTokens {
			continue
		}
		pool = append(pool, scored{
			val:        val,
			encVal:     encodeLegendVal(val),
			cnt:        cnt,
			origTok:    origTok,
			ctxOrigTok: tokens.Count("\n" + val + "\n"),
		})
	}
	if len(pool) == 0 {
		return nil
	}

	// Keep the top candidate pool bounded for fast greedy re-counting.
	sort.Slice(pool, func(i, j int) bool {
		si := pool[i].cnt * pool[i].origTok
		sj := pool[j].cnt * pool[j].origTok
		if si != sj {
			return si > sj
		}
		if len(pool[i].val) != len(pool[j].val) {
			return len(pool[i].val) > len(pool[j].val)
		}
		return pool[i].val < pool[j].val
	})
	if len(pool) > 256 {
		pool = pool[:256]
	}

	var added []Entry
	for len(cb.entries) < opts.MaxEntries {
		sym := cb.previewSymbol(KindMacro, "")
		if sym == "" {
			break
		}
		symTok := tokens.Count(sym)
		ctxSymTok := tokens.Count("\n" + sym + "\n")
		bestIdx := -1
		bestNet := -1
		bestFreq := 0
		bestOrigTok := 0

		for i, c := range pool {
			if _, exists := cb.byValue[c.val]; exists {
				continue
			}
			perHitSaved := c.ctxOrigTok - ctxSymTok
			if perHitSaved <= 0 {
				continue
			}
			// Skip exact re-scan if even the initial frequency cannot beat bestNet.
			if c.cnt*perHitSaved*opts.AmortizeTurns <= bestNet {
				continue
			}
			freq := countNonOverlapping(working, c.val)
			if freq < opts.MinMacroFreq {
				continue
			}
			legendCost := tokens.Count(" " + sym + "=" + c.encVal + " |")
			net := freq*perHitSaved*opts.AmortizeTurns - legendCost
			if net < opts.MinNetSavings {
				continue
			}
			if net > bestNet || (net == bestNet && (len(c.val) > len(pool[bestIdx].val) || (len(c.val) == len(pool[bestIdx].val) && c.val < pool[bestIdx].val))) {
				bestIdx = i
				bestNet = net
				bestFreq = freq
				bestOrigTok = c.origTok
			}
		}
		if bestIdx < 0 {
			break
		}
		chosen := pool[bestIdx]
		entry := cb.register(KindMacro, sym, chosen.val, bestOrigTok, symTok, bestFreq)
		added = append(added, entry)
		maskValue(working, chosen.val)
	}
	return added
}

func (cb *Codebook) longestPathMatch(normPath string) string {
	best := ""
	for _, e := range cb.entries {
		if e.Kind != KindPath {
			continue
		}
		if len(e.Value) > len(best) && (normPath == e.Value || strings.HasPrefix(normPath, e.Value+"/")) {
			best = e.Value
		}
	}
	return best
}

func (cb *Codebook) maskRegistered(doc string) string {
	if len(cb.entries) == 0 {
		return doc
	}
	idx := cb.encoderIndex()
	var b strings.Builder
	b.Grow(len(doc))
	for i := 0; i < len(doc); {
		if e, ok := idx.matchAt(doc, i); ok {
			b.WriteByte('\x00')
			i += len(e.Value)
			continue
		}
		if _, rawLen, _, ok := idx.matchTemplateAt(doc, i); ok {
			b.WriteByte('\x00')
			i += rawLen
			continue
		}
		b.WriteByte(doc[i])
		i++
	}
	return b.String()
}

// RegisterPattern validates and appends a user/repo-defined exact macro or parameterized
// template pattern (detecting $1..$k slots automatically) to cb.
func (cb *Codebook) RegisterPattern(symbol, tmpl string) (Entry, error) {
	if symbol == "" {
		return Entry{}, fmt.Errorf("pattern symbol must not be empty")
	}
	if strings.ContainsAny(symbol, " \t\r\n(),$") || strings.ContainsRune(symbol, '\x00') {
		return Entry{}, fmt.Errorf("pattern symbol %q contains forbidden characters", symbol)
	}
	if symbol == cb.escapeSigil {
		return Entry{}, fmt.Errorf("pattern symbol %q collides with escape sigil", symbol)
	}
	if strings.HasPrefix(symbol, cb.escapeSigil) && len(symbol) == len(cb.escapeSigil)+1 {
		rest := symbol[len(cb.escapeSigil):]
		if rest == "," || rest == ")" || poolGlyphSet[rest] {
			return Entry{}, fmt.Errorf("pattern symbol %q collides with reserved escape sequence", symbol)
		}
	}
	if _, used := cb.bySymbol[symbol]; used {
		return Entry{}, fmt.Errorf("duplicate pattern symbol %q", symbol)
	}
	for existingSym := range cb.bySymbol {
		if strings.HasPrefix(symbol, existingSym) || strings.HasPrefix(existingSym, symbol) {
			return Entry{}, fmt.Errorf("pattern symbol %q has prefix collision with %q", symbol, existingSym)
		}
	}
	if tmpl == "" {
		return Entry{}, fmt.Errorf("template for symbol %q must not be empty", symbol)
	}
	if _, dup := cb.byValue[tmpl]; dup {
		return Entry{}, fmt.Errorf("duplicate pattern template for %q", symbol)
	}

	arity := detectTemplateArity(tmpl)
	origTok := tokens.Count(tmpl)
	symTok := tokens.Count(symbol)
	if arity > 0 {
		candidate := Entry{Symbol: symbol, Value: tmpl, Kind: KindTemplate, Arity: arity}
		if compileTemplate(candidate) == nil {
			return Entry{}, fmt.Errorf("invalid template %q for %q (slots must be contiguous $1..$%d and non-leading)", tmpl, symbol, arity)
		}
		return cb.registerTemplate(symbol, tmpl, arity, origTok, symTok, 0), nil
	}
	return cb.register(KindMacro, symbol, tmpl, origTok, symTok, 0), nil
}

func detectTemplateArity(tmpl string) int {
	maxSlot := 0
	for i := 0; i+1 < len(tmpl); i++ {
		if tmpl[i] == '$' && tmpl[i+1] >= '1' && tmpl[i+1] <= '9' {
			if i+2 < len(tmpl) && tmpl[i+2] >= '0' && tmpl[i+2] <= '9' {
				continue
			}
			slot := int(tmpl[i+1] - '0')
			if slot > maxSlot {
				maxSlot = slot
			}
			i++
		}
	}
	return maxSlot
}

func (cb *Codebook) register(kind Kind, sym, value string, origTok, symTok, seen int) Entry {
	return cb.registerEntry(Entry{
		ID:         len(cb.entries) + 1,
		Symbol:     sym,
		Value:      value,
		Kind:       kind,
		OrigTokens: origTok,
		SymTokens:  symTok,
		SeenCount:  seen,
	})
}

func (cb *Codebook) registerTemplate(sym, value string, arity, origTok, symTok, seen int) Entry {
	return cb.registerEntry(Entry{
		ID:         len(cb.entries) + 1,
		Symbol:     sym,
		Value:      value,
		Kind:       KindTemplate,
		Arity:      arity,
		OrigTokens: origTok,
		SymTokens:  symTok,
		SeenCount:  seen,
	})
}

func (cb *Codebook) registerEntry(e Entry) Entry {
	cb.entries = append(cb.entries, e)
	cb.bySymbol[e.Symbol] = e
	cb.byValue[e.Value] = e
	if poolGlyphSet[e.Symbol] {
		for i, g := range singleTokenPool {
			if g == e.Symbol && i+1 > cb.singleIdx {
				cb.singleIdx = i + 1
			}
		}
	}
	if e.Kind == KindMacro || e.Kind == KindTemplate {
		cb.macroSeq++
	}
	cb.encCache = nil
	return e
}

func (cb *Codebook) previewSymbol(kind Kind, value string) string {
	useSingle := cb.alphabet == AlphabetCircledSingle || (cb.alphabet == AlphabetHybrid && (kind == KindMacro || kind == KindTemplate))
	if useSingle {
		for i := cb.singleIdx; i < len(singleTokenPool); i++ {
			g := singleTokenPool[i]
			if _, used := cb.bySymbol[g]; !used {
				return g
			}
		}
		return cb.nextSectionMacro()
	}
	if kind == KindPath {
		return cb.nextSectionPath(value)
	}
	return cb.nextSectionMacro()
}

// nextSectionPath assigns a prefix-free §[a-z][a-z0-9] mnemonic derived from val's path segments.
func (cb *Codebook) nextSectionPath(value string) string {
	cands := pathMnemonicCandidates(value)
	for _, c := range cands {
		sym := cb.escapeSigil + c
		if _, used := cb.bySymbol[sym]; !used {
			return sym
		}
	}
	first := byte('p')
	if len(cands) > 0 && cands[0][0] >= 'a' && cands[0][0] <= 'z' {
		first = cands[0][0]
	}
	const alphaNum = "abcdefghijklmnopqrstuvwxyz0123456789"
	for i := 0; i < len(alphaNum); i++ {
		sym := cb.escapeSigil + string([]byte{first, alphaNum[i]})
		if _, used := cb.bySymbol[sym]; !used {
			return sym
		}
	}
	for a := byte('a'); a <= 'z'; a++ {
		for i := 0; i < len(alphaNum); i++ {
			sym := cb.escapeSigil + string([]byte{a, alphaNum[i]})
			if _, used := cb.bySymbol[sym]; !used {
				return sym
			}
		}
	}
	return ""
}

// nextSectionMacro assigns a prefix-free §[0-9][0-9] code (§01..§99, §00), overflowing to §[A-Z][A-Z0-9].
func (cb *Codebook) nextSectionMacro() string {
	for i := 1; i <= 99; i++ {
		sym := fmt.Sprintf("%s%02d", cb.escapeSigil, i)
		if _, used := cb.bySymbol[sym]; !used {
			return sym
		}
	}
	sym00 := cb.escapeSigil + "00"
	if _, used := cb.bySymbol[sym00]; !used {
		return sym00
	}
	const upperAlphaNum = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
	for a := byte('A'); a <= 'Z'; a++ {
		for i := 0; i < len(upperAlphaNum); i++ {
			sym := cb.escapeSigil + string([]byte{a, upperAlphaNum[i]})
			if _, used := cb.bySymbol[sym]; !used {
				return sym
			}
		}
	}
	return ""
}

func pathMnemonicCandidates(value string) []string {
	rawSegs := strings.Split(filepath.ToSlash(value), "/")
	filtered := make([]string, 0, len(rawSegs))
	for _, s := range rawSegs {
		clean := asciiLowerAlphaNum(s)
		if clean == "" {
			continue
		}
		if clean == "internal" || clean == "src" || clean == "pkg" || clean == "lib" {
			continue
		}
		filtered = append(filtered, clean)
	}
	if len(filtered) == 0 {
		for _, s := range rawSegs {
			if clean := asciiLowerAlphaNum(s); clean != "" {
				filtered = append(filtered, clean)
			}
		}
	}
	if len(filtered) == 0 {
		return nil
	}

	var out []string
	seen := make(map[string]bool)
	add := func(a, b byte) {
		if a < 'a' || a > 'z' {
			return
		}
		if !((b >= 'a' && b <= 'z') || (b >= '0' && b <= '9')) {
			return
		}
		code := string([]byte{a, b})
		if !seen[code] {
			seen[code] = true
			out = append(out, code)
		}
	}

	last := filtered[len(filtered)-1]
	if len(filtered) >= 2 {
		prev := filtered[len(filtered)-2]
		first := filtered[0]
		add(prev[0], last[0])
		add(first[0], last[0])
	}
	if len(last) >= 2 {
		// Try first letter paired with each subsequent consonant before vowels for readability.
		for i := 1; i < len(last); i++ {
			if !isVowel(last[i]) {
				add(last[0], last[i])
			}
		}
		for i := 1; i < len(last); i++ {
			add(last[0], last[i])
		}
	}
	return out
}

func asciiLowerAlphaNum(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			b.WriteByte(c)
		}
	}
	return b.String()
}

func isVowel(b byte) bool {
	return b == 'a' || b == 'e' || b == 'i' || b == 'o' || b == 'u'
}

func containsEscapeOrPool(s string) bool {
	if strings.Contains(s, escapeSigil) {
		return true
	}
	for _, r := range s {
		if r > 127 && poolGlyphSet[string(r)] {
			return true
		}
	}
	return false
}

func collectMacroCandidates(corpus []string, minFreq int) map[string]int {
	counts := make(map[string]int)
	for _, doc := range corpus {
		// Split at \x00 barriers so candidates never cross already-masked spans.
		for _, segment := range strings.Split(doc, "\x00") {
			lines := strings.Split(segment, "\n")
			for i := 0; i < len(lines); i++ {
				// 1..4 line blocks (exact lines, preserving indentation).
				for k := 1; k <= 4 && i+k <= len(lines); k++ {
					block := strings.Join(lines[i:i+k], "\n")
					if len(strings.TrimSpace(block)) < 16 {
						continue
					}
					if k > 1 && strings.TrimSpace(lines[i]) == "" {
						continue
					}
					if k > 1 && strings.TrimSpace(lines[i+k-1]) == "" {
						continue
					}
					counts[block]++
				}
				// Also trimmed single lines when indentation varies across call sites.
				trimmed := strings.TrimSpace(lines[i])
				if len(trimmed) >= 16 && trimmed != lines[i] {
					counts[trimmed]++
				}
				// Sub-line spans bounded by code/whitespace delimiters.
				extractSublineCandidates(lines[i], counts)
			}
		}
	}
	for k, v := range counts {
		if v < minFreq {
			delete(counts, k)
		}
	}
	return counts
}

func extractSublineCandidates(line string, counts map[string]int) {
	if len(line) < 20 || len(line) > 400 {
		return
	}
	type span struct{ start, end int }
	var pieces []span
	for i := 0; i < len(line); {
		if isSublineSep(line[i]) {
			i++
			continue
		}
		start := i
		for i < len(line) && !isSublineSep(line[i]) {
			i++
		}
		pieces = append(pieces, span{start: start, end: i})
	}
	if len(pieces) < 2 {
		return
	}
	// Limit span count per line to keep mining sub-millisecond on dense files.
	for i := 0; i < len(pieces); i++ {
		for j := i; j < len(pieces) && j <= i+7; j++ {
			s := line[pieces[i].start:pieces[j].end]
			if len(s) < 18 || len(s) > 140 {
				continue
			}
			counts[s]++
		}
	}
}

func isSublineSep(b byte) bool {
	switch b {
	case ' ', '\t', '\r', '(', ')', '[', ']', '{', '}', ',', ';', '"', '\'':
		return true
	default:
		return false
	}
}

func countNonOverlapping(docs []string, sub string) int {
	if sub == "" {
		return 0
	}
	n := 0
	for _, doc := range docs {
		for i := 0; i < len(doc); {
			idx := strings.Index(doc[i:], sub)
			if idx < 0 {
				break
			}
			pos := i + idx
			if validMacroBoundary(doc, pos, len(sub)) {
				n++
				i = pos + len(sub)
			} else {
				i = pos + 1
			}
		}
	}
	return n
}

func maskValue(docs []string, value string) {
	for d := range docs {
		doc := docs[d]
		var b strings.Builder
		changed := false
		for i := 0; i < len(doc); {
			idx := strings.Index(doc[i:], value)
			if idx < 0 {
				if changed {
					b.WriteString(doc[i:])
				}
				break
			}
			pos := i + idx
			if !validMacroBoundary(doc, pos, len(value)) {
				if changed {
					b.WriteString(doc[i : pos+1])
				}
				i = pos + 1
				continue
			}
			if !changed {
				b.Grow(len(doc))
				changed = true
			}
			b.WriteString(doc[i:pos])
			b.WriteByte('\x00')
			i = pos + len(value)
		}
		if changed {
			docs[d] = b.String()
		}
	}
}

func formatLegend(entries []Entry) string {
	if len(entries) == 0 {
		return ""
	}
	parts := make([]string, 0, len(entries))
	for _, e := range entries {
		if e.Kind == KindTemplate && e.Arity > 0 {
			parts = append(parts, formatTemplateLegendEntry(e.Symbol, e.Arity, e.Value))
		} else {
			parts = append(parts, e.Symbol+"="+encodeLegendVal(e.Value))
		}
	}
	return "[codec: " + strings.Join(parts, " | ") + "]\n"
}

func encodeLegendVal(v string) string {
	if !strings.ContainsAny(v, "\\\n\t\r") {
		return v
	}
	r := strings.NewReplacer(`\`, `\\`, "\r", `\r`, "\n", `\n`, "\t", `\t`)
	return r.Replace(v)
}

// isIdentByte reports ASCII identifier characters used for boundary guards.
func isIdentByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
}

func validPathBoundary(text string, pos, length int) bool {
	if pos > 0 && isIdentByte(text[pos-1]) {
		return false
	}
	end := pos + length
	if end < len(text) && isIdentByte(text[end]) {
		return false
	}
	return true
}

func validMacroBoundary(text string, pos, length int) bool {
	if length == 0 {
		return false
	}
	if pos > 0 && isIdentByte(text[pos]) && isIdentByte(text[pos-1]) {
		return false
	}
	end := pos + length
	if end < len(text) && isIdentByte(text[end-1]) && isIdentByte(text[end]) {
		return false
	}
	return true
}

// isRuneLetterOrDigit is kept unused-safe only if needed later; avoid dead code.
var _ = unicode.IsLetter
