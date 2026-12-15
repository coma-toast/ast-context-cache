package codec

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

func TestTemplateMiningAndLosslessRoundtrip(t *testing.T) {
	corpus := []string{
		`func loadUser(id string) error {
	if err != nil {
		return nil, fmt.Errorf("load user: %w", err)
	}
	return cfg
}`,
		`func parseConfig(path string) error {
	if err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	return res
}`,
		`func openDB(dsn string) error {
	if err != nil {
		return nil, fmt.Errorf("open db: %w", err)
	}
	return conn
}`,
		// Repeated $1 idiom with varying receiver/var name:
		`if userRow != nil {
	return userRow
}`,
		`if cfgEntry != nil {
	return cfgEntry
}`,
		`if cachedItem != nil {
	return cachedItem
}`,
	}

	opts := DefaultMineOptions()
	opts.EnableTemplates = true
	opts.MinTemplateFreq = 2
	opts.MinTemplateFixedTokens = 4
	opts.MinNetSavings = 1

	for _, alpha := range []Alphabet{AlphabetSectionMnemonic, AlphabetHybrid, AlphabetCircledSingle} {
		t.Run(string(alpha), func(t *testing.T) {
			cb := NewCodebook(alpha)
			added := cb.MineTemplates(corpus, opts)
			require.NotEmpty(t, added, "expected at least one mined template")

			hasTemplate := false
			for _, e := range added {
				if e.Kind == KindTemplate {
					hasTemplate = true
					assert.GreaterOrEqual(t, e.Arity, 1)
				}
			}
			assert.True(t, hasTemplate)

			// Verify legend includes parameter signature.
			leg := cb.Legend()
			assert.Contains(t, leg, "($1)")

			// Full corpus + adversarial edge cases (commas, parens, quotes, $2 inside string, § literals).
			inputs := append([]string{}, corpus...)
			inputs = append(inputs,
				`func edgeCases() {
	if err != nil {
		return nil, fmt.Errorf("comma, (parens), \"quoted\", $2, §sigil: %w", err)
	}
	if pairVal != nil {
		return pairVal
	}
}`,
			)
			for _, in := range inputs {
				enc := cb.Encode(in)
				assert.Equal(t, in, cb.Decode(enc), "single-shot decode mismatch")

				for _, step := range []int{1, 2, 3, 7} {
					dec := NewStreamingDecoder(cb)
					var out strings.Builder
					for i := 0; i < len(enc); i += step {
						end := min(i+step, len(enc))
						out.WriteString(dec.Write(enc[i:end]))
					}
					out.WriteString(dec.Flush())
					assert.Equal(t, in, out.String(), "chunked decode step=%d mismatch", step)
				}
			}

			// Snapshot/LoadSnapshot preserves template entries, arity, and decoding.
			snap := cb.Snapshot()
			restored := LoadSnapshot(snap)
			assert.Equal(t, cb.Entries(), restored.Entries())
			assert.Equal(t, leg, restored.Legend())
			for _, in := range inputs {
				enc := cb.Encode(in)
				assert.Equal(t, in, restored.Decode(enc))
			}
		})
	}
}

func TestTemplateNestedPathAndFailOpenMalformedCalls(t *testing.T) {
	cb := NewCodebook(AlphabetHybrid)
	pathOpts := DefaultMineOptions()
	addedPaths := cb.AddPaths([]string{
		"internal/tokenbench/testdata/fixture/web/src/components/store.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/edit.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/limits.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/offload.ts",
		"internal/tokenbench/testdata/fixture/web/src/components/revision.ts",
	}, pathOpts)
	require.NotEmpty(t, addedPaths)
	pathSym := addedPaths[0].Symbol
	pathPrefix := addedPaths[0].Value

	opts := DefaultMineOptions()
	opts.EnableMacros = false
	opts.EnableTemplates = true
	opts.MinTemplateFreq = 2
	opts.MinTemplateFixedTokens = 4
	opts.MinNetSavings = 1
	opts.AmortizeTurns = 3

	docs := []string{
		`if err := checkProjectFile(ctx, alpha, "foo.ts"); err != nil { return err }`,
		`if err := checkProjectFile(ctx, beta, "bar.ts"); err != nil { return err }`,
		`if err := checkProjectFile(ctx, gamma, "baz.ts"); err != nil { return err }`,
		`if err := checkProjectFile(ctx, zeta, "qux.ts"); err != nil { return err }`,
	}
	added := cb.MineTemplates(docs, opts)
	require.NotEmpty(t, added)

	var tmplSym string
	for _, e := range cb.Entries() {
		if e.Kind == KindTemplate {
			tmplSym = e.Symbol
			break
		}
	}
	require.NotEmpty(t, tmplSym)

	// Path symbol inside template arg decodes cleanly through subRoot without recursion.
	encSample := fmt.Sprintf(`%s(omega, "%s/offload.ts")`, tmplSym, pathSym)
	assert.Equal(t, fmt.Sprintf(`if err := checkProjectFile(ctx, omega, "%s/offload.ts"); err != nil { return err }`, pathPrefix), cb.Decode(encSample))

	// Roundtrip actual doc with registered path inside string literal arg.
	realDoc := fmt.Sprintf(`if err := checkProjectFile(ctx, delta, "%s/store.ts"); err != nil { return err }`, pathPrefix)
	enc0 := cb.Encode(realDoc)
	assert.Contains(t, enc0, pathSym)
	assert.Equal(t, realDoc, cb.Decode(enc0))

	// Fail-open behaviors:
	// 1. Symbol not followed by '(' emits verbatim.
	assert.Equal(t, tmplSym+" foo", cb.Decode(tmplSym+" foo"))
	// 2. Truncated call emits verbatim on Flush().
	assert.Equal(t, tmplSym+`(alpha, "unterminated`, cb.Decode(tmplSym+`(alpha, "unterminated`))
	// 3. Newline inside unquoted call aborts verbatim and continues decoding next symbol.
	malformed := tmplSym + "(broken\n" + tmplSym + `(ok, "done")`
	assert.Equal(t, tmplSym+"(broken\n"+`if err := checkProjectFile(ctx, ok, "done"); err != nil { return err }`, cb.Decode(malformed))
	// 4. Unquoted escaped commas/parens via §, and §)
	cb2 := NewCodebook(AlphabetHybrid)
	cb2.registerTemplate("①", "call($1, $2)", 2, 8, 1, 2)
	manual := "①(foo§,bar, baz§)qux)"
	assert.Equal(t, "call(foo,bar, baz)qux)", cb2.Decode(manual))
}

func TestParameterizedTemplateAB20Turns(t *testing.T) {
	turns := buildRealRepoSession(t)
	variants := []struct {
		name     string
		alphabet Alphabet
		opts     MineOptions
	}{
		{
			name:     "raw",
			alphabet: AlphabetHybrid,
			opts:     MineOptions{},
		},
		{
			name:     "hybrid_full",
			alphabet: AlphabetHybrid,
			opts:     DefaultMineOptions(),
		},
		{
			name:     "hybrid_tmpl",
			alphabet: AlphabetHybrid,
			opts: func() MineOptions {
				o := DefaultMineOptions()
				o.EnableTemplates = true
				return o
			}(),
		},
		{
			name:     "hybrid_tmpl_only",
			alphabet: AlphabetHybrid,
			opts: func() MineOptions {
				o := DefaultMineOptions()
				o.EnableMacros = false
				o.EnableTemplates = true
				return o
			}(),
		},
		{
			name:     "section_mnemonic_tmpl",
			alphabet: AlphabetSectionMnemonic,
			opts: func() MineOptions {
				o := DefaultMineOptions()
				o.EnableTemplates = true
				return o
			}(),
		},
	}

	type tracker struct {
		name     string
		cb       *Codebook
		opts     MineOptions
		cumRaw   int
		cumBody  int
		cumLeg   int
		turnRaw  int
		turnNet  int
		pathCnt  int
		macroCnt int
		tmplCnt  int
		lossless bool
	}
	trackers := make([]*tracker, len(variants))
	for i, v := range variants {
		trackers[i] = &tracker{
			name:     v.name,
			cb:       NewCodebook(v.alphabet),
			opts:     v.opts,
			lossless: true,
		}
	}

	var seenPaths []string
	var seenCorpus []string
	for _, tr := range turns {
		seenPaths = append(seenPaths, tr.paths...)
		seenCorpus = append(seenCorpus, tr.text)
		rawTok := tokens.Count(tr.text)

		for _, tk := range trackers {
			if tk.name == "raw" {
				tk.cumRaw += rawTok
				tk.cumBody += rawTok
				tk.turnRaw = rawTok
				tk.turnNet = rawTok
				continue
			}
			tk.cb.AddPaths(seenPaths, tk.opts)
			tk.cb.MineMacros(seenCorpus, tk.opts)
			tk.cb.MineTemplates(seenCorpus, tk.opts)
			deltaLeg, _ := tk.cb.DeltaLegend()
			tk.cb.MarkEmitted()

			enc := tk.cb.Encode(tr.text)
			if dec := tk.cb.Decode(enc); dec != tr.text {
				tk.lossless = false
				t.Fatalf("lossless failed variant=%s turn=%d (%s)", tk.name, tr.turnNum, tr.title)
			}
			// Check byte-by-byte streaming equivalence on template variants.
			sd := NewStreamingDecoder(tk.cb)
			var sb strings.Builder
			for i := 0; i < len(enc); i += 5 {
				sb.WriteString(sd.Write(enc[i:min(i+5, len(enc))]))
			}
			sb.WriteString(sd.Flush())
			require.Equal(t, tr.text, sb.String(), "streamed decode mismatch variant=%s turn=%d", tk.name, tr.turnNum)

			bodyTok := tokens.Count(enc)
			legTok := 0
			if deltaLeg != "" {
				legTok = tokens.Count(deltaLeg)
			}
			tk.cumRaw += rawTok
			tk.cumBody += bodyTok
			tk.cumLeg += legTok
			tk.turnRaw = rawTok
			tk.turnNet = bodyTok + legTok
		}
	}

	t.Log("\n=== 20-Turn Real-Repo Parameterized Structural Template A/B Benchmark (o200k_base) ===")
	t.Logf("%-22s %8s %8s %8s %8s %9s %9s %14s %8s",
		"variant", "cum_raw", "cum_body", "cum_leg", "cum_net", "cum_save%", "turn20%", "entries(P/M/T)", "lossless")
	for _, tk := range trackers {
		for _, e := range tk.cb.Entries() {
			switch e.Kind {
			case KindPath:
				tk.pathCnt++
			case KindMacro:
				tk.macroCnt++
			case KindTemplate:
				tk.tmplCnt++
			}
		}
		cumNet := tk.cumBody + tk.cumLeg
		cumSave := 0.0
		if tk.cumRaw > 0 {
			cumSave = 100.0 * float64(tk.cumRaw-cumNet) / float64(tk.cumRaw)
		}
		turn20Save := 0.0
		if tk.turnRaw > 0 {
			turn20Save = 100.0 * float64(tk.turnRaw-tk.turnNet) / float64(tk.turnRaw)
		}
		t.Logf("%-22s %8d %8d %8d %8d %8.2f%% %8.2f%% %4d/%4d/%4d %8v",
			tk.name, tk.cumRaw, tk.cumBody, tk.cumLeg, cumNet, cumSave, turn20Save,
			tk.pathCnt, tk.macroCnt, tk.tmplCnt, tk.lossless)
		require.True(t, tk.lossless)
	}

	hybridTmpl := trackers[2]
	t.Log("\nSample mined templates in hybrid_tmpl:")
	shown := 0
	for _, e := range hybridTmpl.cb.Entries() {
		if e.Kind == KindTemplate {
			t.Logf("  %s($1..$%d) [seen=%d, avg=%d tok]: %s",
				e.Symbol, e.Arity, e.SeenCount, e.OrigTokens, encodeLegendVal(e.Value))
			shown++
			if shown >= 10 {
				break
			}
		}
	}
}

// TestTemplateDensityCapKeepsRoomForPaths reproduces the JD-269 regression: the codebook
// is append-only, so auto-mined templates filled 60+ of 64 slots and no later path prefix
// could ever be registered, costing path compression for the whole session.
func TestTemplateDensityCapKeepsRoomForPaths(t *testing.T) {
	// Many structurally distinct blocks, each repeated, so mining would happily
	// fill the entire book without a density cap.
	shapes := []string{
		"if err != nil {\n\treturn nil, fmt.Errorf(\"load %s: %%w\", err)\n}",
		"select id, name from table_%s where deleted_at is null order by name limit 50",
		"for i := range items_%s {\n\tacc = append(acc, normalize(items_%s[i]))\n}",
		"switch kind_%s {\ncase \"a\":\n\treturn parseA()\ncase \"b\":\n\treturn parseB()\n}",
		"type %sOptions struct {\n\tRetries int\n\tTimeout time.Duration\n\tLogger *slog.Logger\n}",
		"func (s *Service_%s) Handle(w http.ResponseWriter, r *http.Request) error {\n\treturn s.decode(r)\n}",
		"defer func() {\n\tif rec := recover(); rec != nil {\n\t\tslog.Error(\"panic\", \"rec\", rec)\n\t}\n}()",
		"conn, err := pool.Acquire(ctx, \"db_%s\")\n\tif err != nil {\n\t\treturn fmt.Errorf(\"acquire: %%w\", err)\n\t}",
		"mux.HandleFunc(\"/%s\", func(w http.ResponseWriter, r *http.Request) {\n\tserve(w, r)\n})",
		"require.NoError(t, err, \"step %s should not fail\")\n\tassert.Equal(t, want_%s, got)",
	}
	var corpus []string
	for i := 0; i < 60; i++ {
		for _, sh := range shapes {
			corpus = append(corpus, fmt.Sprintf(sh, fmt.Sprintf("v%d", i)))
		}
	}
	opts := DefaultRepoMineOptions()
	opts.MinTemplateFreq = 2
	opts.MinNetSavings = 1

	uncapped := NewCodebook(AlphabetHybrid)
	require.NotEmpty(t, uncapped.MineTemplates(corpus, opts))
	available := uncapped.LenByKind(KindTemplate)
	require.GreaterOrEqual(t, available, 6, "corpus must yield enough templates to exercise the cap")

	capped := opts
	capped.MaxTemplateEntries = 3
	cb := NewCodebook(AlphabetHybrid)
	cb.MineTemplates(corpus, capped)
	assert.Equal(t, 3, cb.LenByKind(KindTemplate), "mining must stop at the density cap")
	assert.Equal(t, 3, cb.Len())

	// Idempotent: a second pass adds nothing once the cap is reached.
	assert.Empty(t, cb.MineTemplates(corpus, capped))

	// A higher cap admits more templates again.
	wide := opts
	wide.MaxTemplateEntries = available
	cb2 := NewCodebook(AlphabetHybrid)
	cb2.MineTemplates(corpus, wide)
	assert.Equal(t, available, cb2.LenByKind(KindTemplate))

	// The freed slots stay usable: later path observations still register.
	paths := []string{}
	for i := 0; i < 40; i++ {
		paths = append(paths, fmt.Sprintf("internal/service/handlers/handler_%d.go", i))
		paths = append(paths, fmt.Sprintf("internal/service/store/store_%d.go", i))
	}
	addedPaths := cb.AddPaths(paths, DefaultMineOptions())
	require.NotEmpty(t, addedPaths, "path mining must still work after templates hit the cap")
	assert.Equal(t, KindPath, addedPaths[0].Kind)
	assert.Less(t, cb.Len(), opts.MaxEntries, "cap must leave headroom in the codebook")
	assert.NotEmpty(t, cb.EncodePath("internal/service/handlers/handler_1.go"))
}

// TestTemplateCapDefaultsScaleWithMaxEntries guards the derivation in normalized().
func TestTemplateCapDefaultsScaleWithMaxEntries(t *testing.T) {
	o := DefaultMineOptions()
	require.Equal(t, 21, o.MaxTemplateEntries)
	require.Equal(t, 64, o.MaxEntries)

	big := o.normalized()
	big.MaxEntries = 10
	assert.Equal(t, 10, big.normalized().MaxTemplateEntries, "cap must clamp to MaxEntries")

	zero := DefaultMineOptions()
	zero.MaxTemplateEntries = 0
	assert.Equal(t, 21, zero.normalized().MaxTemplateEntries)
}
