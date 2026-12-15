package codec

import "strings"

type trieNode struct {
	children map[byte]*trieNode
	hasValue bool
	value    string
	arity    int
}

func newTrieNode() *trieNode {
	return &trieNode{}
}

func (n *trieNode) insert(pattern, value string) {
	n.insertWithArity(pattern, value, 0)
}

func (n *trieNode) insertWithArity(pattern, value string, arity int) {
	cur := n
	for i := 0; i < len(pattern); i++ {
		b := pattern[i]
		if cur.children == nil {
			cur.children = make(map[byte]*trieNode, 4)
		}
		next := cur.children[b]
		if next == nil {
			next = newTrieNode()
			cur.children[b] = next
		}
		cur = next
	}
	cur.hasValue = true
	cur.value = value
	cur.arity = arity
}

func buildDecodeTries(cb *Codebook) (root *trieNode, subRoot *trieNode) {
	root = newTrieNode()
	root.insert(escapeSigil+escapeSigil, escapeSigil)
	if cb == nil {
		return root, nil
	}

	subRoot = newTrieNode()
	subRoot.insert(escapeSigil+escapeSigil, escapeSigil)
	subRoot.insert(escapeSigil+",", ",")
	subRoot.insert(escapeSigil+")", ")")

	if cb.alphabet != AlphabetSectionMnemonic {
		for _, g := range singleTokenPool {
			root.insert(escapeSigil+g, g)
			subRoot.insert(escapeSigil+g, g)
		}
	}

	hasTemplates := false
	for _, e := range cb.entries {
		if e.Symbol == "" {
			continue
		}
		if !strings.HasPrefix(e.Symbol, escapeSigil) && !poolGlyphSet[e.Symbol] {
			root.insert(escapeSigil+e.Symbol, e.Symbol)
			subRoot.insert(escapeSigil+e.Symbol, e.Symbol)
		}
		if e.Kind == KindTemplate && e.Arity > 0 {
			root.insertWithArity(e.Symbol, e.Value, e.Arity)
			hasTemplates = true
			continue
		}
		root.insert(e.Symbol, e.Value)
		subRoot.insert(e.Symbol, e.Value)
	}
	if !hasTemplates {
		return root, nil
	}
	return root, subRoot
}

// Decode expands all codec symbols, parameterized templates, and escaped literals in a single pass.
func (cb *Codebook) Decode(text string) string {
	if text == "" {
		return ""
	}
	d := NewStreamingDecoder(cb)
	out := d.Write(text)
	tail := d.Flush()
	if tail == "" {
		return out
	}
	return out + tail
}

// StreamingDecoder incrementally expands codec symbols (including parameterized templates)
// across arbitrary byte chunks. Bytes that cannot begin any symbol or escape pass through
// with zero buffering lag.
type StreamingDecoder struct {
	root           *trieNode
	subRoot        *trieNode
	cur            *trieNode
	buf            []byte
	awaitOpenParen bool
	inCall         bool
	callTmpl       string
	callArity      int
	callRaw        []byte
	callArgs       []string
	argBuf         []byte
	quote          byte
	escaped        bool
	parenDepth     int
}

// NewStreamingDecoder constructs a streaming decoder from cb's current symbol table.
func NewStreamingDecoder(cb *Codebook) *StreamingDecoder {
	root, subRoot := buildDecodeTries(cb)
	return &StreamingDecoder{
		root:    root,
		subRoot: subRoot,
		cur:     root,
		buf:     make([]byte, 0, 16),
	}
}

// Reset discards any buffered partial sequence or in-flight template call and resets to root.
func (d *StreamingDecoder) Reset() {
	d.cur = d.root
	d.buf = d.buf[:0]
	d.resetCallState()
}

func (d *StreamingDecoder) resetCallState() {
	d.awaitOpenParen = false
	d.inCall = false
	d.callTmpl = ""
	d.callArity = 0
	d.callRaw = d.callRaw[:0]
	d.callArgs = d.callArgs[:0]
	d.argBuf = d.argBuf[:0]
	d.quote = 0
	d.escaped = false
	d.parenDepth = 0
}

// Write feeds chunk through the byte trie and returns any decoded text ready for emission.
func (d *StreamingDecoder) Write(chunk string) string {
	if chunk == "" {
		return ""
	}
	var out strings.Builder
	out.Grow(len(chunk))
	for i := 0; i < len(chunk); i++ {
		d.feedByte(chunk[i], &out)
	}
	return out.String()
}

// Flush emits any trailing buffered bytes or incomplete template call verbatim and resets.
func (d *StreamingDecoder) Flush() string {
	if len(d.callRaw) == 0 && len(d.buf) == 0 {
		d.resetCallState()
		return ""
	}
	var b strings.Builder
	if len(d.callRaw) > 0 {
		b.Write(d.callRaw)
	}
	if len(d.buf) > 0 {
		b.Write(d.buf)
	}
	d.Reset()
	return b.String()
}

func (d *StreamingDecoder) feedByte(b byte, out *strings.Builder) {
	if d.awaitOpenParen {
		d.awaitOpenParen = false
		if b == '(' {
			d.inCall = true
			d.callRaw = append(d.callRaw, '(')
			d.callArgs = d.callArgs[:0]
			d.argBuf = d.argBuf[:0]
			d.quote = 0
			d.escaped = false
			d.parenDepth = 0
			return
		}
		out.Write(d.callRaw)
		d.resetCallState()
		// Fall through to process b normally from trie root.
	}
	if d.inCall {
		d.feedInCallByte(b, out)
		return
	}

	if d.cur == d.root {
		next := d.root.children[b]
		if next == nil {
			out.WriteByte(b)
			return
		}
		if next.hasValue && len(next.children) == 0 {
			d.emitTerminal(next, []byte{b}, out)
			return
		}
		d.cur = next
		d.buf = append(d.buf, b)
		return
	}

	if next := d.cur.children[b]; next != nil {
		if next.hasValue && len(next.children) == 0 {
			raw := make([]byte, len(d.buf)+1)
			copy(raw, d.buf)
			raw[len(d.buf)] = b
			d.cur = d.root
			d.buf = d.buf[:0]
			d.emitTerminal(next, raw, out)
			return
		}
		d.cur = next
		d.buf = append(d.buf, b)
		return
	}

	// Prefix mismatch: emit longest matched value if this node was terminal, otherwise
	// shift out buf[0] and replay buf[1:] + b so overlapping UTF-8 lead bytes recover cleanly.
	if d.cur.hasValue {
		node := d.cur
		raw := append([]byte(nil), d.buf...)
		d.cur = d.root
		d.buf = d.buf[:0]
		d.emitTerminal(node, raw, out)
		d.feedByte(b, out)
		return
	}

	out.WriteByte(d.buf[0])
	// Copy remaining bytes before resetting d.buf, because replaying mutates d.buf.
	replay := append([]byte(nil), d.buf[1:]...)
	d.cur = d.root
	d.buf = d.buf[:0]
	for _, rb := range replay {
		d.feedByte(rb, out)
	}
	d.feedByte(b, out)
}

func (d *StreamingDecoder) emitTerminal(node *trieNode, matchedRaw []byte, out *strings.Builder) {
	if node.arity > 0 {
		d.awaitOpenParen = true
		d.callTmpl = node.value
		d.callArity = node.arity
		d.callRaw = append(d.callRaw[:0], matchedRaw...)
		return
	}
	out.WriteString(node.value)
}

func (d *StreamingDecoder) feedInCallByte(b byte, out *strings.Builder) {
	d.callRaw = append(d.callRaw, b)
	if len(d.callRaw) > 2048 || (d.quote == 0 && b == '\n') {
		out.Write(d.callRaw)
		d.resetCallState()
		return
	}

	if d.quote != 0 {
		d.argBuf = append(d.argBuf, b)
		if d.escaped {
			d.escaped = false
			return
		}
		if b == '\\' && (d.quote == '"' || d.quote == '\'') {
			d.escaped = true
			return
		}
		if b == d.quote {
			d.quote = 0
		}
		return
	}

	if b == '"' || b == '\'' || b == '`' {
		d.quote = b
		d.escaped = false
		d.argBuf = append(d.argBuf, b)
		return
	}

	if b == '(' {
		d.parenDepth++
		d.argBuf = append(d.argBuf, b)
		return
	}

	escapedPunct := hasOddTrailingSigil(d.argBuf)
	if b == ',' && !escapedPunct && d.parenDepth == 0 && len(d.callArgs) < d.callArity-1 {
		d.callArgs = append(d.callArgs, trimArgLeadingSpace(d.argBuf, len(d.callArgs) > 0))
		d.argBuf = d.argBuf[:0]
		return
	}

	if b == ')' && !escapedPunct {
		if d.parenDepth > 0 {
			d.parenDepth--
			d.argBuf = append(d.argBuf, b)
			return
		}
		d.callArgs = append(d.callArgs, trimArgLeadingSpace(d.argBuf, len(d.callArgs) > 0))
		if len(d.callArgs) == d.callArity {
			decodedArgs := make([]string, len(d.callArgs))
			for i, a := range d.callArgs {
				decodedArgs[i] = decodeWithRoot(d.subRoot, a)
			}
			out.WriteString(expandTemplate(d.callTmpl, decodedArgs))
			d.resetCallState()
			return
		}
		out.Write(d.callRaw)
		d.resetCallState()
		return
	}

	d.argBuf = append(d.argBuf, b)
}

func decodeWithRoot(root *trieNode, s string) string {
	if s == "" || root == nil {
		return s
	}
	sub := &StreamingDecoder{
		root: root,
		cur:  root,
		buf:  make([]byte, 0, 16),
	}
	out := sub.Write(s)
	if tail := sub.Flush(); tail != "" {
		return out + tail
	}
	return out
}

func hasOddTrailingSigil(buf []byte) bool {
	count := 0
	for len(buf) >= len(escapeSigil) && string(buf[len(buf)-len(escapeSigil):]) == escapeSigil {
		count++
		buf = buf[:len(buf)-len(escapeSigil)]
	}
	return count%2 == 1
}

func trimArgLeadingSpace(buf []byte, trim bool) string {
	s := string(buf)
	if trim && len(s) > 0 && s[0] == ' ' {
		return s[1:]
	}
	return s
}
