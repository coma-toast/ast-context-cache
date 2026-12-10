package codec

import (
	"encoding/json"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

func loadTestManifest(t *testing.T, name string) *RepoManifest {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", name))
	require.NoError(t, err)
	m, err := ParseManifest(raw)
	require.NoError(t, err)
	return m
}

func TestManifestParseValidationAndLoadRepo(t *testing.T) {
	// Reject duplicate template, empty symbol, and prefix collisions.
	_, err := ParseManifest([]byte("version: 1\npatterns:\n  - symbol: ''\n    template: abc\n"))
	require.Error(t, err)

	_, err = ParseManifest([]byte("version: 1\npatterns:\n  - symbol: 'ab'\n    template: x\n  - symbol: 'abc'\n    template: y\n"))
	require.Error(t, err)

	_, err = ParseManifest([]byte("version: 1\npatterns:\n  - symbol: '§a'\n    template: same\n  - symbol: '§b'\n    template: same\n"))
	require.Error(t, err)

	// LoadRepoManifest absent vs present (.ast-codec.yaml).
	dir := t.TempDir()
	absent, err := LoadRepoManifest(dir)
	require.NoError(t, err)
	assert.Nil(t, absent)

	cjkBytes, err := os.ReadFile(filepath.Join("testdata", "api-manifest-cjk.yaml"))
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(filepath.Join(dir, ".ast-codec.yaml"), cjkBytes, 0o644))
	loaded, err := LoadRepoManifest(dir)
	require.NoError(t, err)
	require.NotNil(t, loaded)
	assert.Equal(t, 9, len(loaded.Patterns))

	// RegisterPattern invalid slot validation & runtime duplicate rejection.
	cb := NewCodebook(AlphabetHybrid)
	_, err = cb.RegisterPattern("网", "bad $2 missing slot1")
	require.Error(t, err)
	_, err = cb.RegisterPattern("网", "$1 leading")
	require.Error(t, err)
	_, err = cb.ApplyManifest(loaded)
	require.NoError(t, err)
	_, err = cb.RegisterPattern("网", "another")
	require.Error(t, err)
	// Best-practice linter detects unbalanced braces and split identifiers, while both
	// refined manifests pass with 0 warnings.
	cjkManifest := loadTestManifest(t, "api-manifest-cjk.yaml")
	assert.Empty(t, CheckManifestBestPractices(cjkManifest), "api-manifest-cjk.yaml must have zero best-practice warnings")
	secManifest := loadTestManifest(t, "api-manifest-section.yaml")
	assert.Empty(t, CheckManifestBestPractices(secManifest), "api-manifest-section.yaml must have zero best-practice warnings")

	badManifest, err := ParseManifest([]byte(`
version: 1
patterns:
  - symbol: "§b1"
    template: "func handle$1(w http.ResponseWriter, r *http.Request) {"
  - symbol: "§b2"
    template: "map[string]string{\"k\": $1}"
`))
	require.NoError(t, err)
	warns := CheckManifestBestPractices(badManifest)
	require.Len(t, warns, 2)
	assert.Equal(t, "unbalanced_braces", warns[0].Code)
	assert.Equal(t, "§b1", warns[0].Symbol)
	assert.Equal(t, "split_identifier", warns[1].Code)
	assert.Equal(t, "§b1", warns[1].Symbol)
}

func TestManifestCustomSymbolEscapingAndDeclSlots(t *testing.T) {
	m := loadTestManifest(t, "api-manifest-cjk.yaml")
	cb := NewCodebook(m.Alphabet)
	_, err := cb.ApplyManifest(m)
	require.NoError(t, err)

	src := `// comment mentioning literal 网, 邮, 错, and §§ signs
func handle2FA(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"error": "网 failed"})
}

func handleArchiveProject(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		json.NewEncoder(w).Encode(map[string]string{"error": "POST required"})
		return
	}
	var req map[string]string
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	json.NewEncoder(w).Encode(map[string]string{"status": "ok", "note": "邮"})
}
`
	enc := cb.Encode(src)
	assert.Contains(t, enc, "网(handle2FA) {")
	assert.Contains(t, enc, "返(误(\"§网 failed\"))")
	assert.Contains(t, enc, "网(handleArchiveProject) {\n邮")
	assert.Contains(t, enc, "解(req)")
	assert.Contains(t, enc, "§网")
	assert.Contains(t, enc, "§邮")

	// Single-shot + 1-byte chunked StreamingDecoder parity must be 100% lossless.
	assert.Equal(t, src, cb.Decode(enc))
	dec := NewStreamingDecoder(cb)
	var b strings.Builder
	for i := 0; i < len(enc); i++ {
		b.WriteString(dec.Write(enc[i : i+1]))
	}
	b.WriteString(dec.Flush())
	assert.Equal(t, src, b.String())

	// Also verify explicit joined identifier suffix slots still work when declared.
	joinedCB := NewCodebook(AlphabetHybrid)
	_, err = joinedCB.RegisterPattern("§jf", "func handle$1(w http.ResponseWriter, r *http.Request)")
	require.NoError(t, err)
	joinedEnc := joinedCB.Encode("func handle2FA(w http.ResponseWriter, r *http.Request) {}")
	assert.Contains(t, joinedEnc, "§jf(2FA)")
	assert.Equal(t, "func handle2FA(w http.ResponseWriter, r *http.Request) {}", joinedCB.Decode(joinedEnc))
}

func TestDeclarationAutoMiningGoMethodsAndFunctions(t *testing.T) {
	src := `
func (s *Store) HandleCreate(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	return
}

func (s *Store) HandleUpdate(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	return
}

func (s *Store) HandleDelete(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	return
}
`
	cb := NewCodebook(AlphabetHybrid)
	opts := DefaultRepoMineOptions()
	added := cb.MineTemplates([]string{src}, opts)
	require.NotEmpty(t, added, "expected declaration-aware method template to be mined")

	enc := cb.Encode(src)
	assert.Equal(t, src, cb.Decode(enc))
	assert.Less(t, tokens.Count(enc), tokens.Count(src))
}

func TestCheckManifestBestPracticesAllDelimiterChecks(t *testing.T) {
	for _, name := range []string{"api-manifest-cjk.yaml", "api-manifest-section.yaml"} {
		m := loadTestManifest(t, name)
		assert.Empty(t, CheckManifestBestPractices(m), "%s must have zero best-practice warnings", name)
		for _, p := range m.Patterns {
			assert.True(t, HasBalancedDelimiters(p.Template), "%s pattern %q must satisfy HasBalancedDelimiters", name, p.Symbol)
		}
	}

	// Quoted/raw-string edge cases must not trigger false delimiter warnings.
	assert.True(t, HasBalancedDelimiters(`fmt.Sprintf("{([\"", $1)`))
	assert.True(t, HasBalancedDelimiters(`a == '{' || b == ')' || c == '['`))
	assert.True(t, HasBalancedDelimiters("raw := `{unclosed [in (backtick\\`"))

	badManifest, err := ParseManifest([]byte(`
version: 1
patterns:
  - symbol: "§qb"
    template: "s := \"unclosed"
  - symbol: "§bb"
    template: "func foo() { if x {"
  - symbol: "§rb"
    template: "} else {"
  - symbol: "§bp"
    template: "json.NewEncoder(w).Encode("
  - symbol: "§bk"
    template: "items := data[idx"
  - symbol: "§si"
    template: "func handle$1(w http.ResponseWriter, r *http.Request)"
`))
	require.NoError(t, err)

	warns := CheckManifestBestPractices(badManifest)
	codesBySym := make(map[string][]string)
	for _, w := range warns {
		codesBySym[w.Symbol] = append(codesBySym[w.Symbol], w.Code)
	}
	assert.Contains(t, codesBySym["§qb"], "unbalanced_quotes")
	assert.Contains(t, codesBySym["§bb"], "unbalanced_braces")
	assert.Contains(t, codesBySym["§rb"], "unbalanced_braces")
	assert.Contains(t, codesBySym["§bp"], "unbalanced_parens")
	assert.Contains(t, codesBySym["§bk"], "unbalanced_brackets")
	assert.Contains(t, codesBySym["§si"], "split_identifier")
}

func TestBalancedAutoMiningRejectsUnbalancedDelimiters(t *testing.T) {
	apiBytes, err := os.ReadFile(filepath.Join("..", "dashboard", "api.go"))
	require.NoError(t, err)
	apiSrc := string(apiBytes)

	cb := NewCodebook(AlphabetHybrid)
	opts := DefaultRepoMineOptions()
	require.True(t, opts.RequireBalancedDelimiters)
	opts.EnablePaths = false

	tmpls := cb.MineTemplates([]string{apiSrc}, opts)
	macros := cb.MineMacros([]string{apiSrc}, opts)
	require.NotEmpty(t, tmpls, "expected balanced auto-mined templates from api.go")
	require.NotEmpty(t, macros, "expected balanced auto-mined macros from api.go")

	foundDeclHeader := false
	for _, e := range cb.Entries() {
		assert.True(t, HasBalancedDelimiters(e.Value), "auto-mined entry %s (%s) must have balanced delimiters: %q", e.Symbol, e.Kind, e.Value)
		if e.Kind == KindTemplate && strings.HasPrefix(e.Value, "func ") && !strings.HasSuffix(e.Value, "{") {
			foundDeclHeader = true
		}
	}
	assert.True(t, foundDeclHeader, "expected balanced auto-mining to discover brace-free func declaration template")

	enc := cb.Encode(apiSrc)
	assert.Equal(t, apiSrc, cb.Decode(enc))
	sd := NewStreamingDecoder(cb)
	var streamed strings.Builder
	for i := 0; i < len(enc); i += 3 {
		streamed.WriteString(sd.Write(enc[i:min(i+3, len(enc))]))
	}
	streamed.WriteString(sd.Flush())
	assert.Equal(t, apiSrc, streamed.String())
}

func TestBraceBalancedRunesNestedRoundTripAndASTParse(t *testing.T) {
	src := `package demo

import (
	"encoding/json"
	"net/http"
)

// Literal runes 网 邮 标 返 误 §§hg §je §em in comments should round-trip safely.
func handleNestedChecks(w http.ResponseWriter, r *http.Request) {
	pid := r.URL.Query().Get("project_id")
	if r.Method != http.MethodPost {
		w.WriteHeader(http.StatusMethodNotAllowed)
		json.NewEncoder(w).Encode(map[string]string{"error": "POST required"})
		return
	}
	var req struct {
		Items []string ` + "`json:\"items\"`" + `
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	switch len(req.Items) {
	case 0:
		json.NewEncoder(w).Encode(map[string]string{"error": "empty 网 §hg"})
	default:
		out := make([]string, 0, len(req.Items))
		for _, item := range req.Items {
			if item != "" {
				out = append(out, item)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"project_id": pid, "items": out})
	}
}
`

	cases := []struct {
		manifest string
		wantEnc  []string
	}{
		{
			manifest: "api-manifest-cjk.yaml",
			wantEnc:  []string{"网(handleNestedChecks) {", "返(误(", "返(", "§网"},
		},
		{
			manifest: "api-manifest-section.yaml",
			wantEnc:  []string{"§hg(handleNestedChecks) {", "§je(§em(", "§je(", "§§hg"},
		},
	}

	for _, tc := range cases {
		m := loadTestManifest(t, tc.manifest)
		assert.Empty(t, CheckManifestBestPractices(m))
		cb := NewCodebook(m.Alphabet)
		_, err := cb.ApplyManifest(m)
		require.NoError(t, err)

		enc := cb.Encode(src)
		for _, sub := range tc.wantEnc {
			assert.Contains(t, enc, sub, "manifest %s encoded output", tc.manifest)
		}
		assert.Equal(t, src, cb.Decode(enc), "manifest %s full decode", tc.manifest)

		// Verify 1-byte streaming decode produces valid Go AST identical to src.
		sd := NewStreamingDecoder(cb)
		var b strings.Builder
		for i := 0; i < len(enc); i++ {
			b.WriteString(sd.Write(enc[i : i+1]))
		}
		b.WriteString(sd.Flush())
		dec := b.String()
		assert.Equal(t, src, dec, "manifest %s streamed decode", tc.manifest)

		fset := token.NewFileSet()
		_, parseErr := parser.ParseFile(fset, "handlers.go", dec, parser.AllErrors)
		assert.NoError(t, parseErr, "decoded Go source from %s must parse cleanly", tc.manifest)
	}
}

func TestRepoPatternsDashboardAPIBenchmark(t *testing.T) {
	apiBytes, err := os.ReadFile(filepath.Join("..", "dashboard", "api.go"))
	require.NoError(t, err, "read internal/dashboard/api.go")
	apiSrc := string(apiBytes)
	rawTok := tokens.Count(apiSrc)

	type armResult struct {
		name      string
		cb        *Codebook
		bodyTok   int
		legTok    int
		netTok    int
		macroCnt  int
		tmplCnt   int
		postExTok int
		getExTok  int
	}

	buildArm := func(name string, alpha Alphabet, manifestFile string, autoMine bool, templates bool) armResult {
		cb := NewCodebook(alpha)
		if manifestFile != "" {
			m := loadTestManifest(t, manifestFile)
			_, err := cb.ApplyManifest(m)
			require.NoError(t, err)
		}
		if autoMine {
			opts := DefaultMineOptions()
			if templates {
				opts = DefaultRepoMineOptions()
				if name == "auto_repo_decl" {
					opts.RequireBalancedDelimiters = false
				}
			}
			opts.EnablePaths = false
			opts.EnableMacros = true
			opts.EnableTemplates = templates
			if templates && opts.RequireBalancedDelimiters {
				cb.MineTemplates([]string{apiSrc}, opts)
			}
			cb.MineMacros([]string{apiSrc}, opts)
			if templates && !opts.RequireBalancedDelimiters {
				cb.MineTemplates([]string{apiSrc}, opts)
			}
		}

		enc := cb.Encode(apiSrc)
		require.Equal(t, apiSrc, cb.Decode(enc), "full decode mismatch for arm %s", name)

		// Verify 3-byte chunked streaming decode across entire 1,763-line file.
		sd := NewStreamingDecoder(cb)
		var out strings.Builder
		for i := 0; i < len(enc); i += 3 {
			out.WriteString(sd.Write(enc[i:min(i+3, len(enc))]))
		}
		out.WriteString(sd.Flush())
		require.Equal(t, apiSrc, out.String(), "streamed decode mismatch for arm %s", name)

		legTok := tokens.Count(cb.Legend())
		bodyTok := tokens.Count(enc)
		macroCnt, tmplCnt := 0, 0
		for _, e := range cb.Entries() {
			if e.Kind == KindMacro {
				macroCnt++
			} else if e.Kind == KindTemplate {
				tmplCnt++
			}
		}

		// Measure single POST endpoint preamble + single GET endpoint header savings.
		postSample := "func handleArchiveProject(w http.ResponseWriter, r *http.Request) {\n" +
			"\tw.Header().Set(\"Content-Type\", \"application/json\")\n" +
			"\tif r.Method != http.MethodPost {\n" +
			"\t\tw.WriteHeader(http.StatusMethodNotAllowed)\n" +
			"\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": \"POST required\"})\n" +
			"\t\treturn\n" +
			"\t}\n" +
			"\tvar req map[string]string\n" +
			"\tif err := json.NewDecoder(r.Body).Decode(&req); err != nil {\n" +
			"\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": err.Error()})\n" +
			"\t\treturn\n" +
			"\t}\n" +
			"\tjson.NewEncoder(w).Encode(map[string]string{\"status\": \"ok\"})\n" +
			"}"
		getSample := "func handleTools(w http.ResponseWriter, r *http.Request) {\n" +
			"\tpid := r.URL.Query().Get(\"project_id\")\n" +
			"\tstats := queryToolStats(pid)\n" +
			"\tw.Header().Set(\"Content-Type\", \"application/json\")\n" +
			"\tif stats == nil {\n" +
			"\t\tjson.NewEncoder(w).Encode([]any{})\n" +
			"\t\treturn\n" +
			"\t}\n" +
			"\tjson.NewEncoder(w).Encode(stats)\n" +
			"}"

		return armResult{
			name:      name,
			cb:        cb,
			bodyTok:   bodyTok,
			legTok:    legTok,
			netTok:    bodyTok + legTok,
			macroCnt:  macroCnt,
			tmplCnt:   tmplCnt,
			postExTok: tokens.Count(cb.Encode(postSample)),
			getExTok:  tokens.Count(cb.Encode(getSample)),
		}
	}

	arms := []armResult{
		{
			name:      "raw",
			bodyTok:   rawTok,
			netTok:    rawTok,
			postExTok: tokens.Count("func handleArchiveProject(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tif r.Method != http.MethodPost {\n\t\tw.WriteHeader(http.StatusMethodNotAllowed)\n\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": \"POST required\"})\n\t\treturn\n\t}\n\tvar req map[string]string\n\tif err := json.NewDecoder(r.Body).Decode(&req); err != nil {\n\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": err.Error()})\n\t\treturn\n\t}\n\tjson.NewEncoder(w).Encode(map[string]string{\"status\": \"ok\"})\n}"),
			getExTok:  tokens.Count("func handleTools(w http.ResponseWriter, r *http.Request) {\n\tpid := r.URL.Query().Get(\"project_id\")\n\tstats := queryToolStats(pid)\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tif stats == nil {\n\t\tjson.NewEncoder(w).Encode([]any{})\n\t\treturn\n\t}\n\tjson.NewEncoder(w).Encode(stats)\n}"),
		},
		buildArm("hybrid_full", AlphabetHybrid, "", true, false),
		buildArm("auto_repo_decl", AlphabetHybrid, "", true, true),
		buildArm("auto_repo_balanced", AlphabetHybrid, "", true, true),
		buildArm("manifest_section", AlphabetSectionMnemonic, "api-manifest-section.yaml", false, false),
		buildArm("manifest_cjk", AlphabetHybrid, "api-manifest-cjk.yaml", false, false),
		buildArm("manifest_cjk_plus_auto", AlphabetHybrid, "api-manifest-cjk.yaml", true, true),
	}

	t.Logf("\n=== internal/dashboard/api.go (%d lines, raw=%d o200k_base tok) 6-Arm Benchmark ===",
		strings.Count(apiSrc, "\n")+1, rawTok)
	t.Logf("%-24s %8s %8s %8s %9s %9s %9s %9s %9s",
		"arm", "body_tok", "leg_tok", "net_1f", "save_1f%", "body_save", "entries", "post_ep", "get_ep")
	for _, a := range arms {
		save1f := 100.0 * float64(rawTok-a.netTok) / float64(rawTok)
		bodySave := 100.0 * float64(rawTok-a.bodyTok) / float64(rawTok)
		t.Logf("%-24s %8d %8d %8d %8.2f%% %8.2f%% %4d/%4d %9d %9d",
			a.name, a.bodyTok, a.legTok, a.netTok, save1f, bodySave, a.macroCnt, a.tmplCnt, a.postExTok, a.getExTok)
	}

	autoArm := arms[2]
	t.Log("\nSample auto_repo_decl templates mined from api.go:")
	shown := 0
	for _, e := range autoArm.cb.Entries() {
		if e.Kind == KindTemplate {
			t.Logf("  %s($1..$%d) [seen=%d, avg=%d tok]: %s",
				e.Symbol, e.Arity, e.SeenCount, e.OrigTokens, encodeLegendVal(e.Value))
			shown++
			if shown >= 8 {
				break
			}
		}
	}
}

// TestDumpRepoPatternEvalDataset writes a combined reading + compilable-Go authoring dataset
// using real snippets from internal/dashboard/api.go for scripts/repo_pattern_eval.py.
// Run with AST_DUMP_REPO_PATTERN_EVAL=/path/to/dataset.json.
func TestDumpRepoPatternEvalDataset(t *testing.T) {
	outPath := os.Getenv("AST_DUMP_REPO_PATTERN_EVAL")
	if outPath == "" {
		t.Skip("set AST_DUMP_REPO_PATTERN_EVAL=<path> to export repo pattern eval dataset")
	}

	apiBytes, err := os.ReadFile(filepath.Join("..", "dashboard", "api.go"))
	require.NoError(t, err)
	fullAPI := strings.ReplaceAll(string(apiBytes), "\r\n", "\n")
	lines := strings.Split(fullAPI, "\n")

	sliceLines := func(start, end int) string {
		if start < 1 {
			start = 1
		}
		if end > len(lines) {
			end = len(lines)
		}
		return strings.Join(lines[start-1:end], "\n")
	}

	// Representative slice of GET and POST handlers from internal/dashboard/api.go.
	contextRaw := strings.Join([]string{
		sliceLines(185, 217),
		sliceLines(382, 398),
		sliceLines(623, 730),
	}, "\n\n")

	type evalTask struct {
		ID           string   `json:"id"`
		Category     string   `json:"category"`
		Prompt       string   `json:"prompt"`
		ExpectedAll  []string `json:"expected_all,omitempty"`
		RequireBuild bool     `json:"require_build,omitempty"`
	}
	tasks := []evalTask{
		{
			ID:          "E1_read_post_handlers",
			Category:    "repo_reading",
			Prompt:      "List the exact Go function names of all HTTP POST handlers shown in the code above (those checking POST method). Reply concisely with the function names only.",
			ExpectedAll: []string{"handleDeleteProject", "handleProjectLabel", "handleProjectExcludes", "handlePinProject"},
		},
		{
			ID:          "E2_trace_empty_path_error",
			Category:    "repo_reading",
			Prompt:      "In handleProjectLabel, what exact JSON error string is written when projectPath is empty? Reply concisely with that string.",
			ExpectedAll: []string{"project_path required"},
		},
		{
			ID:           "E3_author_get_endpoint",
			Category:     "author_compilable_go",
			Prompt:       "Write ONLY Go source code (no markdown explanation, no package/import lines) for a new GET handler `handleCodecHealth` matching the codebase style: set JSON content type header, read query param `project_id`, and write `{\"status\": \"ok\", \"project_id\": pid}` using `json.NewEncoder(w).Encode(...)`. If compressed pattern runes are active in your legend, use the handler header / JSON / query runes directly instead of spelling out boilerplate.",
			ExpectedAll:  []string{"func handleCodecHealth(w http.ResponseWriter, r *http.Request)", "r.URL.Query().Get(\"project_id\")", "json.NewEncoder(w).Encode("},
			RequireBuild: true,
		},
		{
			ID:           "E4_author_post_endpoint",
			Category:     "author_compilable_go",
			Prompt:       "Write ONLY Go source code (no markdown explanation, no package/import lines) for a new self-contained POST JSON handler `handleArchiveProject` following the exact `http.MethodPost` POST pattern (`\"POST required\"`), decoding JSON into `var req struct { ProjectPath string `json:\"project_path\"` }`, returning JSON `map[string]string{\"error\": \"project_path required\"}` if `req.ProjectPath == \"\"`, otherwise encoding `map[string]string{\"status\": \"archived\", \"project_path\": req.ProjectPath}` directly without calling external package functions. If compressed pattern runes are active in your legend, invoke those exact runes directly.",
			ExpectedAll:  []string{"func handleArchiveProject(w http.ResponseWriter, r *http.Request)", "http.MethodPost", "StatusMethodNotAllowed", "json.NewDecoder(r.Body).Decode(&req)", "json.NewEncoder(w).Encode("},
			RequireBuild: true,
		},
		{
			ID:           "E5_author_two_endpoints",
			Category:     "author_compilable_go",
			Prompt:       "Write ONLY Go source code (no markdown explanation, no package/import lines) implementing TWO handlers: (1) `handleCodecStats` returning JSON `{\"sessions\": 1}` with JSON header, and (2) POST handler `handleClearCodec` checking `http.MethodPost` (`\"POST required\"`), decoding JSON into `var req struct { SessionID string `json:\"session_id\"` }`, and returning `map[string]string{\"cleared\": req.SessionID}`. Use the active pattern runes directly where applicable.",
			ExpectedAll:  []string{"func handleCodecStats(w http.ResponseWriter, r *http.Request)", "func handleClearCodec(w http.ResponseWriter, r *http.Request)", "http.MethodPost", "json.NewDecoder(r.Body).Decode(&req)", "json.NewEncoder(w).Encode("},
			RequireBuild: true,
		},
	}

	type modeSpec struct {
		name           string
		alpha          Alphabet
		manifest       string
		inlineManifest string
		autoBalanced   bool
	}
	const unbalancedManifestYAML = `version: 1
alphabet: hybrid
patterns:
  - symbol: "网"
    description: "Go HTTP handler function header WITH opening brace (unbalanced)"
    template: "func handle$1(w http.ResponseWriter, r *http.Request) {"
  - symbol: "邮"
    description: "Go POST handler header + guard WITH opening brace (unbalanced)"
    template: "func handle$1(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tif r.Method != http.MethodPost {\n\t\tw.WriteHeader(http.StatusMethodNotAllowed)\n\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": \"POST required\"})\n\t\treturn\n\t}"
  - symbol: "帖"
    description: "Go POST handler header + method guard WITH opening brace (unbalanced)"
    template: "func handle$1(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tif r.Method != \"POST\" {\n\t\tw.WriteHeader(http.StatusMethodNotAllowed)\n\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": \"method not allowed\"})\n\t\treturn\n\t}"
  - symbol: "标"
    template: "\tw.Header().Set(\"Content-Type\", \"application/json\")"
  - symbol: "解"
    template: "\tif err := json.NewDecoder(r.Body).Decode(&$1); err != nil {\n\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": err.Error()})\n\t\treturn\n\t}"
  - symbol: "错"
    template: "\tif err != nil {\n\t\tjson.NewEncoder(w).Encode(map[string]string{\"error\": err.Error()})\n\t\treturn\n\t}"
  - symbol: "返"
    template: "json.NewEncoder(w).Encode("
  - symbol: "误"
    template: "map[string]string{\"error\": "
  - symbol: "参"
    template: "r.URL.Query().Get(\"project_id\")"
`
	modes := []modeSpec{
		{name: "raw_go", alpha: AlphabetSectionMnemonic},
		{name: "manifest_cjk_unbalanced", alpha: AlphabetHybrid, inlineManifest: unbalancedManifestYAML},
		{name: "auto_repo_balanced", alpha: AlphabetHybrid, autoBalanced: true},
		{name: "manifest_section_balanced", alpha: AlphabetSectionMnemonic, manifest: "api-manifest-section.yaml"},
		{name: "manifest_cjk_balanced", alpha: AlphabetHybrid, manifest: "api-manifest-cjk.yaml"},
	}

	type dumpedTask struct {
		ID            string   `json:"id"`
		Category      string   `json:"category"`
		Context       string   `json:"context"`
		Prompt        string   `json:"prompt"`
		ContextTokens int      `json:"context_tokens"`
		ExpectedAll   []string `json:"expected_all,omitempty"`
		RequireBuild  bool     `json:"require_build,omitempty"`
	}
	type dumpedMode struct {
		Mode         string       `json:"mode"`
		Snapshot     Snapshot     `json:"snapshot"`
		Legend       string       `json:"legend"`
		LegendTokens int          `json:"legend_tokens"`
		SystemPrompt string       `json:"system_prompt"`
		Tasks        []dumpedTask `json:"tasks"`
	}

	buildExampleHint := func(entries []Entry) string {
		for _, e := range entries {
			if e.Kind == KindTemplate && strings.Contains(e.Value, "ResponseWriter") {
				if strings.HasSuffix(e.Value, "{") {
					return "Use the pattern runes in the legend (note templates ending in '{' still need a matching '}' at the end of the function body)."
				}
				return "Invoke the balanced pattern runes directly (e.g. `" + e.Symbol + "(handleFoo) { ... }` keeps `{` and `}` visibly paired outside the rune), and a deterministic decoder expands your output back into exact compilable Go."
			}
		}
		return "Invoke the pattern runes from the legend above directly where applicable; a deterministic decoder expands your output back into exact compilable Go."
	}

	var dataset []dumpedMode
	for _, ms := range modes {
		cb := NewCodebook(ms.alpha)
		if ms.inlineManifest != "" {
			m, err := ParseManifest([]byte(ms.inlineManifest))
			require.NoError(t, err)
			require.NotEmpty(t, CheckManifestBestPractices(m), "unbalanced control manifest must trigger warnings")
			_, err = cb.ApplyManifest(m)
			require.NoError(t, err)
		}
		if ms.manifest != "" {
			m := loadTestManifest(t, ms.manifest)
			require.Empty(t, CheckManifestBestPractices(m), "balanced manifest %s must have 0 warnings", ms.manifest)
			_, err := cb.ApplyManifest(m)
			require.NoError(t, err)
		}
		if ms.autoBalanced {
			opts := DefaultRepoMineOptions()
			opts.EnablePaths = false
			cb.MineTemplates([]string{fullAPI}, opts)
			cb.MineMacros([]string{fullAPI}, opts)
			for _, e := range cb.Entries() {
				require.True(t, HasBalancedDelimiters(e.Value), "auto_repo_balanced entry %q must be balanced: %q", e.Symbol, e.Value)
			}
		}

		legend := cb.Legend()
		sysPrompt := "You are an expert Go backend engineer working on ast-context-cache."
		if legend != "" {
			sysPrompt += "\nThis repository uses lossless compressed pattern runes (`sym($1)=...` are templates, `sym=...` are exact blocks):\n" +
				legend +
				buildExampleHint(cb.Entries())
		}

		ctx := contextRaw
		if legend != "" {
			ctx = cb.Encode(contextRaw)
			require.Equal(t, contextRaw, cb.Decode(ctx), "dataset parity mismatch for %s", ms.name)
		}

		dm := dumpedMode{
			Mode:         ms.name,
			Snapshot:     cb.Snapshot(),
			Legend:       legend,
			LegendTokens: tokens.Count(legend),
			SystemPrompt: sysPrompt,
		}
		ctxTok := tokens.Count(ctx)
		for _, tk := range tasks {
			dm.Tasks = append(dm.Tasks, dumpedTask{
				ID:            tk.ID,
				Category:      tk.Category,
				Context:       ctx,
				Prompt:        tk.Prompt,
				ContextTokens: ctxTok,
				ExpectedAll:   tk.ExpectedAll,
				RequireBuild:  tk.RequireBuild,
			})
		}
		dataset = append(dataset, dm)
	}

	rawJSON, err := json.MarshalIndent(dataset, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(outPath, rawJSON, 0o644))
	t.Logf("Wrote repo pattern eval dataset (%d modes, %d tasks each) to %s", len(dataset), len(tasks), outPath)
}
