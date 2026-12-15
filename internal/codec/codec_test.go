package codec

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

func TestSingleTokenAlphabetVerified(t *testing.T) {
	pool := SingleTokenPool()
	require.GreaterOrEqual(t, len(pool), 40)

	seen := make(map[string]bool, len(pool))
	for _, sym := range pool {
		assert.False(t, seen[sym], "duplicate symbol %q", sym)
		seen[sym] = true
		assert.Equal(t, 1, tokens.Count(sym), "isolated symbol %q should be 1 o200k token", sym)

		// Verify context counts stay small (<=2 marginal tokens next to / or newline).
		slashDelta := tokens.Count(" "+sym+"/store.go") - tokens.Count(" /store.go")
		nlDelta := tokens.Count("\n"+sym+"\n") - tokens.Count("\n\n")
		assert.LessOrEqual(t, slashDelta, 2, "slash context delta for %q", sym)
		assert.LessOrEqual(t, nlDelta, 2, "newline context delta for %q", sym)
	}

	// Verify section_mnemonic shapes are compact (2 tokens isolated).
	assert.Equal(t, 2, tokens.Count("§cn"))
	assert.Equal(t, 2, tokens.Count("§01"))
}

func TestEscapingLiteralSigils(t *testing.T) {
	samples := []string{
		"",
		"plain ascii text without symbols",
		"single § sign",
		"double §§ signs and triple §§§ signs",
		"literal §cn and §01 and §① and §§cn",
		"internal/contextnotes/store.go has §cn and ① and ◆ and λ",
		"adjacent ①②③④⑤ and §— em-dash and · middle dot",
		"internal/contextnotes/§cn/①/file.go",
		"line1\n\tif err != nil {\n\t\treturn nil, err\n\t}\n§01\n",
	}

	for _, alpha := range []Alphabet{AlphabetSectionMnemonic, AlphabetCircledSingle, AlphabetHybrid} {
		t.Run(string(alpha), func(t *testing.T) {
			cb := NewCodebook(alpha)
			cb.AddPaths([]string{
				"internal/contextnotes/store.go",
				"internal/contextnotes/edit.go",
				"internal/contextnotes/offload.go",
			}, DefaultMineOptions())
			opts := DefaultMineOptions()
			opts.MinMacroTokens = 3
			opts.MinNetSavings = 1
			cb.MineMacros([]string{
				"\tif err != nil {\n\t\treturn nil, err\n\t}",
				"\tif err != nil {\n\t\treturn nil, err\n\t}",
				"\tif err != nil {\n\t\treturn nil, err\n\t}",
			}, opts)

			for _, in := range samples {
				enc := cb.Encode(in)
				dec := cb.Decode(enc)
				assert.Equal(t, in, dec, "round-trip failed for input %q (encoded=%q)", in, enc)
			}
		})
	}
}

func TestRoundTripLosslessFixtureAndRepo(t *testing.T) {
	type fileItem struct {
		rel  string
		body string
	}
	var items []fileItem

	fixtureRoot := filepath.Join("..", "tokenbench", "testdata", "fixture")
	err := filepath.WalkDir(fixtureRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil || d.IsDir() {
			return walkErr
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(fixtureRoot, path)
		if err != nil {
			return err
		}
		items = append(items, fileItem{rel: filepath.ToSlash(rel), body: string(data)})
		return nil
	})
	require.NoError(t, err)

	repoFiles := []string{
		filepath.Join("..", "render", "render.go"),
		filepath.Join("..", "mcp", "server.go"),
		filepath.Join("..", "tokens", "bpe.go"),
		filepath.Join("..", "..", "docs", "stubs.md"),
	}
	for _, p := range repoFiles {
		data, err := os.ReadFile(p)
		require.NoError(t, err)
		cleanRel := strings.TrimPrefix(filepath.ToSlash(filepath.Clean(p)), "../../")
		cleanRel = strings.TrimPrefix(cleanRel, "../")
		if !strings.HasPrefix(cleanRel, "docs/") {
			cleanRel = "internal/" + cleanRel
		}
		items = append(items, fileItem{rel: cleanRel, body: string(data)})
	}

	var paths []string
	var corpus []string
	for _, it := range items {
		paths = append(paths, it.rel)
		corpus = append(corpus, "### "+it.rel+":1-50\n"+it.body)
	}

	for _, alpha := range []Alphabet{AlphabetSectionMnemonic, AlphabetCircledSingle, AlphabetHybrid} {
		t.Run(string(alpha), func(t *testing.T) {
			cb := NewCodebook(alpha)
			cb.AddPaths(paths, DefaultMineOptions())
			cb.MineMacros(corpus, DefaultMineOptions())
			require.NotEmpty(t, cb.Entries())

			for i, it := range items {
				doc := corpus[i]
				enc := cb.Encode(doc)
				dec := cb.Decode(enc)
				assert.Equal(t, doc, dec, "round-trip mismatch for %s", it.rel)
			}
		})
	}
}

func TestStreamingDecoderArbitraryChunkSplits(t *testing.T) {
	for _, alpha := range []Alphabet{AlphabetSectionMnemonic, AlphabetCircledSingle, AlphabetHybrid} {
		t.Run(string(alpha), func(t *testing.T) {
			cb := NewCodebook(alpha)
			cb.AddPaths([]string{
				"internal/contextnotes/store.go",
				"internal/contextnotes/edit.go",
				"internal/dashboard/components/metrics.go",
				"internal/dashboard/components/health.go",
			}, DefaultMineOptions())
			opts := DefaultMineOptions()
			opts.MinMacroTokens = 3
			opts.MinNetSavings = 1
			cb.MineMacros([]string{
				`if err != nil { return nil, err }`,
				`if err != nil { return nil, err }`,
				`if err != nil { return nil, err }`,
			}, opts)

			raw := strings.Join([]string{
				"### internal/contextnotes/store.go:10-20",
				"\tif err != nil { return nil, err }",
				"literal § and ① and λ and — and ° inside code",
				"### internal/dashboard/components/metrics.go:1-5",
				"if err != nil { return nil, err }",
				"trailing partial §",
			}, "\n")

			encoded := cb.Encode(raw)
			require.Equal(t, raw, cb.Decode(encoded))

			// Also verify malformed/unescaped partial § sequences pass through cleanly.
			malformed := encoded + "§—tail§z"
			wantMalformed := raw + "§—tail§z"

			for _, chunkSize := range []int{1, 2, 3, 5, 7, 13} {
				dec := NewStreamingDecoder(cb)
				var out strings.Builder
				for i := 0; i < len(malformed); i += chunkSize {
					end := i + chunkSize
					if end > len(malformed) {
						end = len(malformed)
					}
					out.WriteString(dec.Write(malformed[i:end]))
				}
				out.WriteString(dec.Flush())
				assert.Equal(t, wantMalformed, out.String(), "chunkSize=%d", chunkSize)
			}
		})
	}
}

func TestAppendOnlyImmutability(t *testing.T) {
	cb := NewCodebook(AlphabetHybrid)
	turn1Paths := []string{
		"internal/dashboard/components/charts.go",
		"internal/dashboard/components/embed_backend_ui.go",
		"internal/dashboard/components/health.go",
		"internal/dashboard/components/index_health.go",
		"internal/dashboard/components/memory.go",
		"internal/dashboard/components/metrics.go",
		"internal/dashboard/components/project.go",
		"internal/dashboard/components/recent.go",
		"internal/dashboard/components/settings.go",
		"internal/dashboard/components/startup_ui.go",
		"internal/dashboard/components/stats.go",
		"internal/dashboard/components/wal_ui.go",
	}
	added1 := cb.AddPaths(turn1Paths, DefaultMineOptions())
	require.NotEmpty(t, added1)
	turn1Map := make(map[int]Entry, len(added1))
	for _, e := range added1 {
		turn1Map[e.ID] = e
	}

	delta1, n1 := cb.DeltaLegend()
	assert.Equal(t, len(added1), n1)
	assert.NotEmpty(t, delta1)
	cb.MarkEmitted()

	deltaEmpty, nEmpty := cb.DeltaLegend()
	assert.Equal(t, 0, nEmpty)
	assert.Empty(t, deltaEmpty)

	// Turn 2 adds new paths without changing any turn-1 ID or Symbol.
	added2 := cb.AddPaths([]string{
		"internal/tokenbench/testdata/fixture/web/src/components/cart.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/a.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/b.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/c.ts",
	}, DefaultMineOptions())
	require.NotEmpty(t, added2)

	for _, e := range cb.Entries() {
		if prev, ok := turn1Map[e.ID]; ok {
			assert.Equal(t, prev.Symbol, e.Symbol)
			assert.Equal(t, prev.Value, e.Value)
		}
	}

	delta2, n2 := cb.DeltaLegend()
	assert.Equal(t, len(added2), n2)
	for _, e := range added1 {
		assert.NotContains(t, delta2, e.Symbol+"=")
	}
	for _, e := range added2 {
		assert.Contains(t, delta2, e.Symbol+"=")
	}

	// Snapshot round-trip preserves entries, IDs, and emitted cursor.
	cb.MarkEmitted()
	snap := cb.Snapshot()
	restored := LoadSnapshot(snap)
	assert.Equal(t, cb.Entries(), restored.Entries())
	assert.Equal(t, cb.Legend(), restored.Legend())
	_, nAfter := restored.DeltaLegend()
	assert.Equal(t, 0, nAfter)
	assert.Equal(t, cb.Encode("internal/tokenbench/testdata/fixture/web/src/components/cart.ts"), restored.Encode("internal/tokenbench/testdata/fixture/web/src/components/cart.ts"))
}

func BenchmarkStreamingDecode(b *testing.B) {
	cb := NewCodebook(AlphabetHybrid)
	cb.AddPaths([]string{
		"internal/contextnotes/store.go",
		"internal/contextnotes/edit.go",
		"internal/dashboard/components/metrics.go",
		"internal/dashboard/components/health.go",
	}, DefaultMineOptions())
	opts := DefaultMineOptions()
	opts.MinMacroTokens = 3
	opts.MinNetSavings = 1
	cb.MineMacros([]string{
		"\tif err != nil {\n\t\treturn nil, err\n\t}",
		"\tif err != nil {\n\t\treturn nil, err\n\t}",
	}, opts)

	chunk := strings.Repeat("### internal/contextnotes/store.go:10-20\n\tif err != nil {\n\t\treturn nil, err\n\t}\n", 45)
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
