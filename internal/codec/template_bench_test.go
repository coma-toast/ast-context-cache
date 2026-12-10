package codec

import (
	"strings"
	"testing"
)

func BenchmarkTemplateStreamingDecode(b *testing.B) {
	cb := NewCodebook(AlphabetHybrid)
	cb.AddPaths([]string{
		"internal/contextnotes/store.go",
		"internal/contextnotes/edit.go",
		"internal/contextnotes/limits.go",
	}, DefaultMineOptions())

	opts := DefaultMineOptions()
	opts.EnableMacros = false
	opts.EnableTemplates = true
	opts.MinTemplateFreq = 2
	opts.MinTemplateFixedTokens = 4
	opts.MinNetSavings = 1
	cb.MineTemplates([]string{
		"\tif err != nil {\n\t\treturn nil, fmt.Errorf(\"open store: %w\", err)\n\t}",
		"\tif err != nil {\n\t\treturn nil, fmt.Errorf(\"edit note: %w\", err)\n\t}",
	}, opts)

	chunk := strings.Repeat("### internal/contextnotes/store.go:10-20\n\tif err != nil {\n\t\treturn nil, fmt.Errorf(\"load item: %w\", err)\n\t}\n", 40)
	encoded := cb.Encode(chunk)
	dec := NewStreamingDecoder(cb)

	b.SetBytes(int64(len(encoded)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dec.Reset()
		_ = dec.Write(encoded)
		_ = dec.Flush()
	}
}
