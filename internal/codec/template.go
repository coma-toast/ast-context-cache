package codec

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

const (
	coarseIdentPlaceholder  = "\x01I\x02"
	coarseStringPlaceholder = "\x01S\x02"
	coarseNumPlaceholder    = "\x01N\x02"
)

var templateFrozenKeywords = map[string]bool{
	// Go
	"if": true, "else": true, "for": true, "return": true, "func": true,
	"var": true, "const": true, "type": true, "struct": true, "interface": true,
	"package": true, "import": true, "defer": true, "go": true, "select": true,
	"case": true, "default": true, "switch": true, "range": true, "nil": true,
	"true": true, "false": true, "err": true, "ctx": true, "t": true,
	"break": true, "continue": true, "map": true, "chan": true, "error": true,
	"string": true, "int": true, "bool": true, "any": true, "len": true, "append": true,
	// Python / TS / JS
	"def": true, "class": true, "async": true, "await": true, "from": true,
	"try": true, "except": true, "raise": true, "with": true, "let": true,
	"function": true, "export": true, "null": true, "undefined": true,
	"None": true, "True": true, "False": true, "self": true, "this": true,
	// SQL
	"SELECT": true, "FROM": true, "WHERE": true, "INSERT": true, "INTO": true,
	"VALUES": true, "UPDATE": true, "SET": true, "DELETE": true, "JOIN": true,
	"ORDER": true, "BY": true, "LIMIT": true, "AND": true, "OR": true,
	"NOT": true, "AS": true, "ON": true, "IN": true,
}

type tmplSeg struct {
	literal  string
	slotKind byte // 0=literal, 'I'=ident, 'S'=string, 'N'=number
}

type parsedCandidate struct {
	raw        string
	skeleton   string
	segs       []tmplSeg
	slotValues []string
	slotKinds  []byte
}

type compiledTemplate struct {
	entry     Entry
	parts     []string // len == len(slotRefs) + 1
	slotRefs  []int    // 1-based slot index into 1..entry.Arity
	firstByte byte
}

// MineTemplates discovers repeated code patterns with varying identifiers, strings,
// or numbers across corpus and assigns lossless parameterized template entries.
func (cb *Codebook) MineTemplates(corpus []string, opts MineOptions) []Entry {
	opts = opts.normalized()
	tmplUsed := cb.LenByKind(KindTemplate)
	if !opts.EnableTemplates || tmplUsed >= opts.MaxTemplateEntries ||
		len(cb.entries) >= opts.MaxEntries || len(corpus) == 0 {
		return nil
	}

	working := make([]string, len(corpus))
	for i, doc := range corpus {
		working[i] = cb.maskRegistered(doc)
	}

	blocks := collectTemplateBlocks(working, opts.MaxTemplateLines, opts.MaxTemplateBytes, cb.customSymbolList(), opts.RequireBalancedDelimiters)
	if len(blocks) == 0 {
		return nil
	}

	groups := make(map[string][]parsedCandidate)
	for _, blk := range blocks {
		pc, ok := tokenizeCandidateBlock(blk)
		if !ok {
			continue
		}
		groups[pc.skeleton] = append(groups[pc.skeleton], pc)
	}

	// Sort skeleton keys for deterministic candidate enumeration.
	skelKeys := make([]string, 0, len(groups))
	for k, occs := range groups {
		if len(occs) >= opts.MinTemplateFreq {
			skelKeys = append(skelKeys, k)
		}
	}
	sort.Strings(skelKeys)

	type tmplCand struct {
		tmpl     string
		arity    int
		compiled *compiledTemplate
		freq     int
	}
	seenTmpls := make(map[string]bool)
	var pool []tmplCand

	for _, sk := range skelKeys {
		tmpl, arity, ok := specializeGroup(groups[sk], opts)
		if !ok || seenTmpls[tmpl] {
			continue
		}
		if opts.RequireBalancedDelimiters && !HasBalancedDelimiters(tmpl) {
			continue
		}
		if _, exists := cb.byValue[tmpl]; exists {
			continue
		}
		seenTmpls[tmpl] = true
		comp := compileTemplate(Entry{
			Symbol: "§TMP",
			Value:  tmpl,
			Kind:   KindTemplate,
			Arity:  arity,
		})
		if comp == nil {
			continue
		}
		pool = append(pool, tmplCand{
			tmpl:     tmpl,
			arity:    arity,
			compiled: comp,
			freq:     len(groups[sk]),
		})
	}
	if len(pool) == 0 {
		return nil
	}

	sort.Slice(pool, func(i, j int) bool {
		si := pool[i].freq * len(pool[i].tmpl)
		sj := pool[j].freq * len(pool[j].tmpl)
		if si != sj {
			return si > sj
		}
		return pool[i].tmpl < pool[j].tmpl
	})
	if len(pool) > 128 {
		pool = pool[:128]
	}

	var added []Entry
	// Density cap: templates stop at MaxTemplateEntries so the append-only book
	// keeps room for path and macro entries mined on later observations.
	for len(cb.entries) < opts.MaxEntries && cb.LenByKind(KindTemplate) < opts.MaxTemplateEntries {
		sym := cb.previewSymbol(KindTemplate, "")
		if sym == "" {
			break
		}
		symTok := tokens.Count(sym)
		bestIdx := -1
		bestNet := -1
		bestFreq := 0
		bestAvgOrigTok := 0

		for i := range pool {
			c := &pool[i]
			if _, exists := cb.byValue[c.tmpl]; exists {
				continue
			}
			// Cheap upper bound before full matching.
			if c.freq*len(c.tmpl)/3 <= bestNet {
				continue
			}
			matches := findNonOverlappingTemplateMatches(working, c.compiled)
			if len(matches) < opts.MinTemplateFreq {
				continue
			}
			var rawTokSum, encTokSum int
			for _, m := range matches {
				rawTokSum += tokens.Count("\n" + m.raw + "\n")
				encCall := sym + "(" + strings.Join(m.encodedArgs(cb), ", ") + ")"
				encTokSum += tokens.Count("\n" + encCall + "\n")
			}
			legendCost := tokens.Count(" " + formatTemplateLegendEntry(sym, c.arity, c.tmpl) + " |")
			net := (rawTokSum-encTokSum)*opts.AmortizeTurns - legendCost
			if net < opts.MinNetSavings {
				continue
			}
			if net > bestNet || (net == bestNet && c.tmpl < pool[bestIdx].tmpl) {
				bestIdx = i
				bestNet = net
				bestFreq = len(matches)
				bestAvgOrigTok = (rawTokSum + len(matches)/2) / len(matches)
			}
		}
		if bestIdx < 0 {
			break
		}
		chosen := pool[bestIdx]
		entry := cb.registerTemplate(sym, chosen.tmpl, chosen.arity, bestAvgOrigTok, symTok, bestFreq)
		added = append(added, entry)
		maskTemplateMatches(working, chosen.compiled)
	}
	return added
}

func (cb *Codebook) customSymbolList() []string {
	var out []string
	for _, e := range cb.entries {
		if e.Symbol != "" && !strings.HasPrefix(e.Symbol, cb.escapeSigil) && !poolGlyphSet[e.Symbol] {
			out = append(out, e.Symbol)
		}
	}
	return out
}

func collectTemplateBlocks(corpus []string, maxLines, maxBytes int, customSyms []string, balancedOnly bool) []string {
	if maxLines <= 0 {
		maxLines = 4
	}
	if maxBytes <= 0 {
		maxBytes = 320
	}
	var blocks []string
	for _, doc := range corpus {
		for _, segment := range strings.Split(doc, "\x00") {
			lines := strings.Split(segment, "\n")
			for i := 0; i < len(lines); i++ {
				for k := 1; k <= maxLines && i+k <= len(lines); k++ {
					if k > 1 && (strings.TrimSpace(lines[i]) == "" || strings.TrimSpace(lines[i+k-1]) == "") {
						continue
					}
					blk := strings.Join(lines[i:i+k], "\n")
					if validTemplateBlock(blk, maxBytes, customSyms) {
						blocks = append(blocks, blk)
					}
				}
				trimmed := strings.TrimSpace(lines[i])
				if trimmed != lines[i] && validTemplateBlock(trimmed, maxBytes, customSyms) {
					blocks = append(blocks, trimmed)
				}
				// When balancedOnly is set, offer brace-trimmed declaration signatures
				// (e.g. "func handleFoo(w http.ResponseWriter, r *http.Request)") so
				// balanced auto-mining can discover header patterns without trailing '{'.
				if balancedOnly && strings.HasSuffix(trimmed, "{") {
					hdr := strings.TrimRight(strings.TrimSuffix(trimmed, "{"), " \t")
					if validTemplateBlock(hdr, maxBytes, customSyms) && HasBalancedDelimiters(hdr) {
						blocks = append(blocks, hdr)
					}
				}
			}
		}
	}
	return blocks
}

func validTemplateBlock(blk string, maxBytes int, customSyms []string) bool {
	if len(blk) < 20 || len(blk) > maxBytes {
		return false
	}
	if len(strings.TrimSpace(blk)) < 16 {
		return false
	}
	if strings.ContainsRune(blk, '\x00') || containsEscapeOrPool(blk) || containsDollarSlot(blk) {
		return false
	}
	for _, sym := range customSyms {
		if strings.Contains(blk, sym) {
			return false
		}
	}
	return true
}

func containsDollarSlot(s string) bool {
	for i := 0; i+1 < len(s); i++ {
		if s[i] == '$' && s[i+1] >= '1' && s[i+1] <= '9' {
			return true
		}
	}
	return false
}

func tokenizeCandidateBlock(blk string) (parsedCandidate, bool) {
	var segs []tmplSeg
	var slotValues []string
	var slotKinds []byte
	var skel strings.Builder
	var litBuf strings.Builder

	flushLit := func() {
		if litBuf.Len() == 0 {
			return
		}
		s := litBuf.String()
		if len(segs) > 0 && segs[len(segs)-1].slotKind == 0 {
			segs[len(segs)-1].literal += s
		} else {
			segs = append(segs, tmplSeg{literal: s})
		}
		skel.WriteString(s)
		litBuf.Reset()
	}

	var prevWord string
	sawFuncKeyword := false
	inRecvParen := false
	recvParenDepth := 0
	justClosedRecv := false

	for i := 0; i < len(blk); {
		b := blk[i]
		// Double-quoted single-line string literal.
		if b == '"' {
			prevWord = ""
			sawFuncKeyword = false
			justClosedRecv = false
			if end, ok := scanQuotedString(blk, i, '"'); ok && end-i <= 80 && !strings.ContainsRune(blk[i:end], '\n') {
				flushLit()
				value := blk[i:end]
				segs = append(segs, tmplSeg{slotKind: 'S'})
				slotValues = append(slotValues, value)
				slotKinds = append(slotKinds, 'S')
				skel.WriteString(coarseStringPlaceholder)
				i = end
				continue
			}
			litBuf.WriteByte(b)
			i++
			continue
		}
		// Backtick single-line raw string literal.
		if b == '`' {
			prevWord = ""
			sawFuncKeyword = false
			justClosedRecv = false
			if end, ok := scanBacktickString(blk, i); ok && end-i <= 80 && !strings.ContainsRune(blk[i:end], '\n') {
				flushLit()
				value := blk[i:end]
				segs = append(segs, tmplSeg{slotKind: 'S'})
				slotValues = append(slotValues, value)
				slotKinds = append(slotKinds, 'S')
				skel.WriteString(coarseStringPlaceholder)
				i = end
				continue
			}
			litBuf.WriteByte(b)
			i++
			continue
		}
		// Numeric literal.
		if (i == 0 || !isIdentByte(blk[i-1])) && b >= '0' && b <= '9' {
			prevWord = ""
			sawFuncKeyword = false
			justClosedRecv = false
			end := scanNumberEnd(blk, i)
			flushLit()
			value := blk[i:end]
			segs = append(segs, tmplSeg{slotKind: 'N'})
			slotValues = append(slotValues, value)
			slotKinds = append(slotKinds, 'N')
			skel.WriteString(coarseNumPlaceholder)
			i = end
			continue
		}
		// Identifier / selector.
		if isIdentStartByte(b) && (i == 0 || (!isIdentByte(blk[i-1]) && blk[i-1] != '.')) {
			end := scanSelectorEnd(blk, i)
			value := blk[i:end]
			isCallTarget := end < len(blk) && blk[end] == '('
			isDeclTarget := isCallTarget && !inRecvParen &&
				(prevWord == "func" || prevWord == "def" || prevWord == "function" || justClosedRecv)

			if isDeclTarget {
				prevWord = ""
				sawFuncKeyword = false
				justClosedRecv = false
				flushLit()
				segs = append(segs, tmplSeg{slotKind: 'I'})
				slotValues = append(slotValues, value)
				slotKinds = append(slotKinds, 'I')
				skel.WriteString(coarseIdentPlaceholder)
				i = end
				continue
			}
			// Freeze keywords, receiver-inner types, and normal call targets (e.g. fmt.Errorf().
			if inRecvParen || isCallTarget || templateFrozenKeywords[value] {
				litBuf.WriteString(value)
				if !inRecvParen {
					prevWord = value
					sawFuncKeyword = value == "func"
					justClosedRecv = false
				}
				i = end
				continue
			}
			prevWord = ""
			sawFuncKeyword = false
			justClosedRecv = false
			flushLit()
			segs = append(segs, tmplSeg{slotKind: 'I'})
			slotValues = append(slotValues, value)
			slotKinds = append(slotKinds, 'I')
			skel.WriteString(coarseIdentPlaceholder)
			i = end
			continue
		}
		litBuf.WriteByte(b)
		switch {
		case b == ' ' || b == '\t' || b == '\r' || b == '\n':
			// Preserve prevWord/sawFuncKeyword/justClosedRecv across whitespace.
		case b == '(' && sawFuncKeyword && !inRecvParen:
			inRecvParen = true
			recvParenDepth = 1
			sawFuncKeyword = false
			prevWord = ""
			justClosedRecv = false
		case inRecvParen:
			if b == '(' {
				recvParenDepth++
			} else if b == ')' {
				recvParenDepth--
				if recvParenDepth <= 0 {
					inRecvParen = false
					justClosedRecv = true
				}
			}
		default:
			prevWord = ""
			sawFuncKeyword = false
			justClosedRecv = false
		}
		i++
	}
	flushLit()

	if len(slotValues) == 0 {
		return parsedCandidate{}, false
	}
	return parsedCandidate{
		raw:        blk,
		skeleton:   skel.String(),
		segs:       segs,
		slotValues: slotValues,
		slotKinds:  slotKinds,
	}, true
}

func specializeGroup(occs []parsedCandidate, opts MineOptions) (string, int, bool) {
	if len(occs) < opts.MinTemplateFreq {
		return "", 0, false
	}
	base := occs[0]
	numSlots := len(base.slotValues)
	if numSlots == 0 || len(base.segs) == 0 {
		return "", 0, false
	}

	// Determine which coarse slots vary across the group vs remain constant.
	slotToPlaceholder := make([]int, numSlots) // 0 = constant, >=1 = $k
	varyingSlots := make([]int, 0, numSlots)
	for k := 0; k < numSlots; k++ {
		firstVal := occs[0].slotValues[k]
		constant := true
		for _, o := range occs[1:] {
			if len(o.slotValues) != numSlots || o.slotValues[k] != firstVal {
				constant = false
				break
			}
		}
		if !constant {
			varyingSlots = append(varyingSlots, k)
		}
	}
	if len(varyingSlots) == 0 {
		return "", 0, false
	}

	// Deduplicate slots whose captured values are always equal across every occurrence.
	arity := 0
	for idxPos, k := range varyingSlots {
		if slotToPlaceholder[k] != 0 {
			continue
		}
		arity++
		if arity > opts.MaxTemplateArity || arity > 9 {
			return "", 0, false
		}
		slotToPlaceholder[k] = arity
		for _, k2 := range varyingSlots[idxPos+1:] {
			if slotToPlaceholder[k2] != 0 {
				continue
			}
			sameAll := true
			for _, o := range occs {
				if o.slotValues[k] != o.slotValues[k2] {
					sameAll = false
					break
				}
			}
			if sameAll {
				slotToPlaceholder[k2] = arity
			}
		}
	}

	var tmplBuilder strings.Builder
	var fixedJoin strings.Builder
	slotIdx := 0
	startsWithSlot := false
	for si, seg := range base.segs {
		if seg.slotKind == 0 {
			tmplBuilder.WriteString(seg.literal)
			if fixedJoin.Len() > 0 {
				fixedJoin.WriteByte(' ')
			}
			fixedJoin.WriteString(seg.literal)
			continue
		}
		ph := slotToPlaceholder[slotIdx]
		if ph == 0 {
			// Freeze constant value back into template literal.
			value := base.slotValues[slotIdx]
			tmplBuilder.WriteString(value)
			if fixedJoin.Len() > 0 {
				fixedJoin.WriteByte(' ')
			}
			fixedJoin.WriteString(value)
		} else {
			if si == 0 && tmplBuilder.Len() == 0 {
				startsWithSlot = true
			}
			tmplBuilder.WriteByte('$')
			tmplBuilder.WriteString(strconv.Itoa(ph))
		}
		slotIdx++
	}

	tmpl := tmplBuilder.String()
	if startsWithSlot || len(tmpl) == 0 {
		return "", 0, false
	}
	if containsDollarSlotInLiterals(base, slotToPlaceholder) {
		return "", 0, false
	}
	if tokens.Count(fixedJoin.String()) < opts.MinTemplateFixedTokens {
		return "", 0, false
	}
	return tmpl, arity, true
}

func containsDollarSlotInLiterals(pc parsedCandidate, slotToPh []int) bool {
	slotIdx := 0
	for _, seg := range pc.segs {
		if seg.slotKind == 0 {
			if containsDollarSlot(seg.literal) {
				return true
			}
			continue
		}
		if slotToPh[slotIdx] == 0 && containsDollarSlot(pc.slotValues[slotIdx]) {
			return true
		}
		slotIdx++
	}
	return false
}

func compileTemplate(e Entry) *compiledTemplate {
	if e.Kind != KindTemplate || e.Arity <= 0 || e.Arity > 9 || e.Value == "" {
		return nil
	}
	var parts []string
	var refs []int
	last := 0
	tmpl := e.Value
	for i := 0; i+1 < len(tmpl); i++ {
		if tmpl[i] == '$' && tmpl[i+1] >= '1' && tmpl[i+1] <= byte('0'+e.Arity) {
			if i+2 < len(tmpl) && tmpl[i+2] >= '0' && tmpl[i+2] <= '9' {
				continue
			}
			parts = append(parts, tmpl[last:i])
			refs = append(refs, int(tmpl[i+1]-'0'))
			last = i + 2
			i++
		}
	}
	parts = append(parts, tmpl[last:])
	if len(refs) == 0 || parts[0] == "" {
		return nil
	}
	// Ensure every slot 1..Arity appears at least once.
	seen := make([]bool, e.Arity+1)
	for _, r := range refs {
		seen[r] = true
	}
	for r := 1; r <= e.Arity; r++ {
		if !seen[r] {
			return nil
		}
	}
	return &compiledTemplate{
		entry:     e,
		parts:     parts,
		slotRefs:  refs,
		firstByte: parts[0][0],
	}
}

func (ct *compiledTemplate) fixedLen() int {
	n := 0
	for _, p := range ct.parts {
		n += len(p)
	}
	return n
}

func (ct *compiledTemplate) matchAt(text string, pos int) (int, []string, bool) {
	if pos < 0 || pos >= len(text) || !strings.HasPrefix(text[pos:], ct.parts[0]) {
		return 0, nil, false
	}
	args := make([]string, ct.entry.Arity)
	set := make([]bool, ct.entry.Arity)
	endPos, ok := ct.matchFrom(text, pos, pos+len(ct.parts[0]), 0, args, set)
	if !ok {
		return 0, nil, false
	}
	return endPos - pos, args, true
}

func (ct *compiledTemplate) matchFrom(text string, startPos, cur, slotIdx int, args []string, set []bool) (int, bool) {
	if slotIdx >= len(ct.slotRefs) {
		rawLen := cur - startPos
		if !validMacroBoundary(text, startPos, rawLen) {
			return 0, false
		}
		return cur, true
	}

	nextLit := ct.parts[slotIdx+1]
	prevLit := ct.parts[slotIdx]
	ends := scanSlotCandidates(text, cur, prevLit, nextLit)
	if len(ends) == 0 {
		return 0, false
	}
	ph := ct.slotRefs[slotIdx] - 1
	hadPrev := set[ph]
	prevVal := args[ph]

	for _, end := range ends {
		value := text[cur:end]
		if !validTemplateArgValue(value) {
			continue
		}
		if hadPrev && prevVal != value {
			continue
		}
		if nextLit != "" && !strings.HasPrefix(text[end:], nextLit) {
			continue
		}
		if !hadPrev {
			args[ph] = value
			set[ph] = true
		}
		finalEnd, ok := ct.matchFrom(text, startPos, end+len(nextLit), slotIdx+1, args, set)
		if ok {
			return finalEnd, true
		}
		if !hadPrev {
			args[ph] = ""
			set[ph] = false
		}
	}
	return 0, false
}

func validTemplateArgValue(value string) bool {
	if value == "" || len(value) > 120 {
		return false
	}
	if strings.ContainsRune(value, '\n') || strings.ContainsRune(value, '\x00') || containsEscapeOrPool(value) {
		return false
	}
	return true
}

func scanSlotCandidates(text string, pos int, prevLit, nextLit string) []int {
	if pos >= len(text) {
		return nil
	}
	b := text[pos]
	// Joined identifier suffix (e.g. "func handle$1(" matching "func handleStats(" or "handle2FA").
	if len(prevLit) > 0 && isIdentByte(prevLit[len(prevLit)-1]) && pos > 0 && isIdentByte(text[pos-1]) {
		end := pos
		for end < len(text) && isIdentByte(text[end]) {
			end++
		}
		if end > pos {
			return []int{end}
		}
		return nil
	}
	if b == '"' {
		if end, ok := scanQuotedString(text, pos, '"'); ok {
			return []int{end}
		}
		return nil
	}
	if b == '`' {
		if end, ok := scanBacktickString(text, pos); ok {
			return []int{end}
		}
		return nil
	}
	if b >= '0' && b <= '9' && (pos == 0 || !isIdentByte(text[pos-1])) {
		end := scanNumberEnd(text, pos)
		return []int{end}
	}
	if isIdentStartByte(b) && (pos == 0 || (!isIdentByte(text[pos-1]) && text[pos-1] != '.')) {
		fullEnd := scanSelectorEnd(text, pos)
		if nextLit == "" || !strings.HasPrefix(nextLit, ".") {
			return []int{fullEnd}
		}
		// Allow stopping at dot boundaries when nextLit begins with '.' (e.g. $1.QueryRow).
		var cands []int
		for i := fullEnd - 1; i > pos; i-- {
			if text[i] == '.' && i+1 < len(text) && isIdentStartByte(text[i+1]) {
				cands = append(cands, i)
			}
		}
		cands = append([]int{fullEnd}, cands...)
		return cands
	}
	return nil
}

func scanQuotedString(s string, start int, quote byte) (int, bool) {
	escaped := false
	for i := start + 1; i < len(s); i++ {
		c := s[i]
		if c == '\n' {
			return 0, false
		}
		if escaped {
			escaped = false
			continue
		}
		if c == '\\' {
			escaped = true
			continue
		}
		if c == quote {
			return i + 1, true
		}
	}
	return 0, false
}

func scanBacktickString(s string, start int) (int, bool) {
	for i := start + 1; i < len(s); i++ {
		if s[i] == '\n' {
			return 0, false
		}
		if s[i] == '`' {
			return i + 1, true
		}
	}
	return 0, false
}

func scanNumberEnd(s string, start int) int {
	i := start
	for i < len(s) {
		c := s[i]
		if (c >= '0' && c <= '9') || c == '_' || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F') || c == 'x' || c == 'X' {
			i++
			continue
		}
		if c == '.' && i+1 < len(s) && s[i+1] >= '0' && s[i+1] <= '9' {
			i++
			continue
		}
		break
	}
	return i
}

func scanSelectorEnd(s string, start int) int {
	i := start
	for i < len(s) && isIdentByte(s[i]) {
		i++
	}
	for i+1 < len(s) && s[i] == '.' && isIdentStartByte(s[i+1]) {
		j := i + 1
		for j < len(s) && isIdentByte(s[j]) {
			j++
		}
		i = j
	}
	return i
}

func isIdentStartByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_'
}

type templateMatch struct {
	docIdx int
	pos    int
	raw    string
	args   []string
}

func (m templateMatch) encodedArgs(cb *Codebook) []string {
	out := make([]string, len(m.args))
	for i, arg := range m.args {
		out[i] = encodeTemplateArg(cb, arg)
	}
	return out
}

func findNonOverlappingTemplateMatches(docs []string, ct *compiledTemplate) []templateMatch {
	var out []templateMatch
	for d, doc := range docs {
		for i := 0; i < len(doc); {
			if doc[i] == ct.firstByte {
				if rawLen, args, ok := ct.matchAt(doc, i); ok {
					out = append(out, templateMatch{
						docIdx: d,
						pos:    i,
						raw:    doc[i : i+rawLen],
						args:   args,
					})
					i += rawLen
					continue
				}
			}
			i++
		}
	}
	return out
}

func maskTemplateMatches(docs []string, ct *compiledTemplate) {
	for d := range docs {
		if strings.IndexByte(docs[d], ct.firstByte) < 0 {
			continue
		}
		if masked, changed := maskSingleDocTemplate(docs[d], ct); changed {
			docs[d] = masked
		}
	}
}

func maskSingleDocTemplate(doc string, ct *compiledTemplate) (string, bool) {
	var b strings.Builder
	changed := false
	last := 0
	for i := 0; i < len(doc); {
		if doc[i] == ct.firstByte {
			if rawLen, _, ok := ct.matchAt(doc, i); ok {
				if !changed {
					b.Grow(len(doc))
					changed = true
				}
				b.WriteString(doc[last:i])
				b.WriteByte('\x00')
				i += rawLen
				last = i
				continue
			}
		}
		i++
	}
	if !changed {
		return doc, false
	}
	b.WriteString(doc[last:])
	return b.String(), true
}

func encodeTemplateArg(cb *Codebook, rawArg string) string {
	quoted := len(rawArg) >= 2 && ((rawArg[0] == '"' && rawArg[len(rawArg)-1] == '"') ||
		(rawArg[0] == '`' && rawArg[len(rawArg)-1] == '`'))

	var s string
	if quoted && cb != nil {
		s = cb.encodePathsOnly(rawArg)
	} else if cb != nil {
		s = cb.escapeText(rawArg)
	} else {
		s = rawArg
	}
	if !quoted {
		// Unquoted commas and closing parens are escaped so top-level arg parsing never splits them.
		s = strings.NewReplacer(",", escapeSigil+",", ")", escapeSigil+")").Replace(s)
	}
	return s
}

func formatTemplateLegendEntry(sym string, arity int, tmpl string) string {
	params := make([]string, arity)
	for i := 0; i < arity; i++ {
		params[i] = fmt.Sprintf("$%d", i+1)
	}
	return sym + "(" + strings.Join(params, ",") + ")=" + encodeLegendVal(tmpl)
}

// expandTemplate substitutes $1..$k placeholders in a single pass so replacement text containing
// "$2" or similar patterns is never re-expanded.
func expandTemplate(tmpl string, args []string) string {
	if len(args) == 0 || !strings.ContainsRune(tmpl, '$') {
		return tmpl
	}
	var b strings.Builder
	b.Grow(len(tmpl) + len(args)*8)
	for i := 0; i < len(tmpl); i++ {
		if tmpl[i] == '$' && i+1 < len(tmpl) && tmpl[i+1] >= '1' && tmpl[i+1] <= '9' {
			if i+2 >= len(tmpl) || tmpl[i+2] < '0' || tmpl[i+2] > '9' {
				slot := int(tmpl[i+1] - '1')
				if slot >= 0 && slot < len(args) {
					b.WriteString(args[slot])
					i++
					continue
				}
			}
		}
		b.WriteByte(tmpl[i])
	}
	return b.String()
}
