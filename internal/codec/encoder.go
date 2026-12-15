package codec

import (
	"sort"
	"strings"
	"unicode/utf8"
)

type encoderIndex struct {
	forLen           int
	byFirstByte      [256][]Entry
	tmplByFirstByte  [256][]*compiledTemplate
	customEscapeSyms []string
}

func (cb *Codebook) encoderIndex() *encoderIndex {
	if cb.encCache != nil && cb.encCache.forLen == len(cb.entries) {
		return cb.encCache
	}
	sorted := make([]Entry, 0, len(cb.entries))
	var tmpls []*compiledTemplate
	for _, e := range cb.entries {
		if e.Kind == KindTemplate {
			if ct := compileTemplate(e); ct != nil {
				tmpls = append(tmpls, ct)
			}
			continue
		}
		sorted = append(sorted, e)
	}
	sort.Slice(sorted, func(i, j int) bool {
		if len(sorted[i].Value) != len(sorted[j].Value) {
			return len(sorted[i].Value) > len(sorted[j].Value)
		}
		// Prefer KindPath over KindMacro on exact length ties.
		if sorted[i].Kind != sorted[j].Kind {
			return sorted[i].Kind == KindPath
		}
		return sorted[i].Value < sorted[j].Value
	})
	sort.Slice(tmpls, func(i, j int) bool {
		fi, fj := tmpls[i].fixedLen(), tmpls[j].fixedLen()
		if fi != fj {
			return fi > fj
		}
		if tmpls[i].entry.Arity != tmpls[j].entry.Arity {
			return tmpls[i].entry.Arity < tmpls[j].entry.Arity
		}
		return tmpls[i].entry.Value < tmpls[j].entry.Value
	})

	idx := &encoderIndex{forLen: len(cb.entries)}
	for _, e := range sorted {
		if e.Value == "" {
			continue
		}
		fb := e.Value[0]
		idx.byFirstByte[fb] = append(idx.byFirstByte[fb], e)
	}
	for _, ct := range tmpls {
		idx.tmplByFirstByte[ct.firstByte] = append(idx.tmplByFirstByte[ct.firstByte], ct)
	}
	seenEscape := make(map[string]bool)
	for _, e := range cb.entries {
		if e.Symbol == "" || strings.HasPrefix(e.Symbol, cb.escapeSigil) || poolGlyphSet[e.Symbol] {
			continue
		}
		if !seenEscape[e.Symbol] {
			seenEscape[e.Symbol] = true
			idx.customEscapeSyms = append(idx.customEscapeSyms, e.Symbol)
		}
	}
	sort.Slice(idx.customEscapeSyms, func(i, j int) bool {
		if len(idx.customEscapeSyms[i]) != len(idx.customEscapeSyms[j]) {
			return len(idx.customEscapeSyms[i]) > len(idx.customEscapeSyms[j])
		}
		return idx.customEscapeSyms[i] < idx.customEscapeSyms[j]
	})
	cb.encCache = idx
	return idx
}

func (idx *encoderIndex) matchCustomEscape(text string, pos int) (string, bool) {
	for _, sym := range idx.customEscapeSyms {
		if strings.HasPrefix(text[pos:], sym) {
			return sym, true
		}
	}
	return "", false
}

func (idx *encoderIndex) matchTemplateAt(text string, pos int) (*compiledTemplate, int, []string, bool) {
	bucket := idx.tmplByFirstByte[text[pos]]
	for _, ct := range bucket {
		if rawLen, args, ok := ct.matchAt(text, pos); ok {
			return ct, rawLen, args, true
		}
	}
	return nil, 0, nil, false
}

func (idx *encoderIndex) matchAt(text string, pos int) (Entry, bool) {
	bucket := idx.byFirstByte[text[pos]]
	for _, e := range bucket {
		n := len(e.Value)
		if pos+n > len(text) || text[pos:pos+n] != e.Value {
			continue
		}
		if e.Kind == KindPath {
			if validPathBoundary(text, pos, n) {
				return e, true
			}
			continue
		}
		if validMacroBoundary(text, pos, n) {
			return e, true
		}
	}
	return Entry{}, false
}

// Encode compresses text in a single pass using cb's registered path, macro, and template
// symbols while escaping literal escape sigils and single-token pool glyphs for lossless decoding.
func (cb *Codebook) Encode(text string) string {
	return cb.encodeWithOptions(text, true, true)
}

func (cb *Codebook) encodePathsOnly(text string) string {
	return cb.encodeWithOptions(text, false, false)
}

func (cb *Codebook) encodeWithOptions(text string, allowMacros, allowTemplates bool) string {
	if text == "" {
		return ""
	}
	idx := cb.encoderIndex()
	escapePool := cb.alphabet != AlphabetSectionMnemonic
	var b strings.Builder
	b.Grow(len(text))

	for i := 0; i < len(text); {
		e, exactOK := idx.matchAt(text, i)
		if exactOK && !allowMacros && e.Kind != KindPath {
			exactOK = false
		}
		var ct *compiledTemplate
		var rawLen int
		var args []string
		var tmplOK bool
		if allowTemplates && len(idx.tmplByFirstByte[text[i]]) > 0 {
			ct, rawLen, args, tmplOK = idx.matchTemplateAt(text, i)
		}

		if tmplOK && (!exactOK || rawLen > len(e.Value)) {
			b.WriteString(ct.entry.Symbol)
			b.WriteByte('(')
			for ai, rawArg := range args {
				if ai > 0 {
					b.WriteString(", ")
				}
				b.WriteString(encodeTemplateArg(cb, rawArg))
			}
			b.WriteByte(')')
			i += rawLen
			continue
		}
		if exactOK {
			b.WriteString(e.Symbol)
			i += len(e.Value)
			continue
		}
		if strings.HasPrefix(text[i:], cb.escapeSigil) {
			b.WriteString(cb.escapeSigil)
			b.WriteString(cb.escapeSigil)
			i += len(cb.escapeSigil)
			continue
		}
		if escapePool && text[i] >= utf8.RuneSelf {
			r, w := utf8.DecodeRuneInString(text[i:])
			if r != utf8.RuneError && poolGlyphSet[string(r)] {
				b.WriteString(cb.escapeSigil)
				b.WriteString(string(r))
				i += w
				continue
			}
		}
		if len(idx.customEscapeSyms) > 0 {
			if sym, ok := idx.matchCustomEscape(text, i); ok {
				b.WriteString(cb.escapeSigil)
				b.WriteString(sym)
				i += len(sym)
				continue
			}
		}
		if text[i] >= utf8.RuneSelf {
			_, w := utf8.DecodeRuneInString(text[i:])
			b.WriteString(text[i : i+w])
			i += w
			continue
		}
		b.WriteByte(text[i])
		i++
	}
	return b.String()
}

func (cb *Codebook) escapeText(text string) string {
	if text == "" {
		return ""
	}
	idx := cb.encoderIndex()
	escapePool := cb.alphabet != AlphabetSectionMnemonic
	hasCustom := len(idx.customEscapeSyms) > 0
	if !strings.Contains(text, cb.escapeSigil) && !escapePool && !hasCustom {
		return text
	}
	var b strings.Builder
	b.Grow(len(text))
	for i := 0; i < len(text); {
		if strings.HasPrefix(text[i:], cb.escapeSigil) {
			b.WriteString(cb.escapeSigil)
			b.WriteString(cb.escapeSigil)
			i += len(cb.escapeSigil)
			continue
		}
		if escapePool && text[i] >= utf8.RuneSelf {
			r, w := utf8.DecodeRuneInString(text[i:])
			if r != utf8.RuneError && poolGlyphSet[string(r)] {
				b.WriteString(cb.escapeSigil)
				b.WriteString(string(r))
				i += w
				continue
			}
		}
		if hasCustom {
			if sym, ok := idx.matchCustomEscape(text, i); ok {
				b.WriteString(cb.escapeSigil)
				b.WriteString(sym)
				i += len(sym)
				continue
			}
		}
		if text[i] >= utf8.RuneSelf {
			_, w := utf8.DecodeRuneInString(text[i:])
			b.WriteString(text[i : i+w])
			i += w
			continue
		}
		b.WriteByte(text[i])
		i++
	}
	return b.String()
}
