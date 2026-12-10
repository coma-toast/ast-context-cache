package tokenbench

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/codec"
	"github.com/coma-toast/ast-context-cache/internal/embedder"
	"github.com/coma-toast/ast-context-cache/internal/render"
	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

type cachingConceptEmbedder struct {
	inner codec.ConceptEmbedder
	mu    sync.Mutex
	cache map[string][]float32
}

func newCachingConceptEmbedder(inner codec.ConceptEmbedder) *cachingConceptEmbedder {
	return &cachingConceptEmbedder{
		inner: inner,
		cache: make(map[string][]float32),
	}
}

func (c *cachingConceptEmbedder) Embed(texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	var missing []string
	var missingIdx []int
	seenMiss := make(map[string]int)

	c.mu.Lock()
	for i, t := range texts {
		if v, ok := c.cache[t]; ok {
			out[i] = v
			continue
		}
		if _, dup := seenMiss[t]; !dup {
			seenMiss[t] = len(missing)
			missing = append(missing, t)
		}
		missingIdx = append(missingIdx, i)
	}
	c.mu.Unlock()

	if len(missing) > 0 {
		vecs, err := c.inner.Embed(missing)
		if err != nil {
			return nil, err
		}
		c.mu.Lock()
		for j, txt := range missing {
			if j < len(vecs) {
				c.cache[txt] = vecs[j]
			}
		}
		for _, i := range missingIdx {
			out[i] = c.cache[texts[i]]
		}
		c.mu.Unlock()
	}
	return out, nil
}

func openBenchONNXEmbedder(t *testing.T) *cachingConceptEmbedder {
	t.Helper()
	modelDir := filepath.Join("..", "..", "model")
	if _, err := os.Stat(filepath.Join(modelDir, "model.onnx")); err != nil {
		t.Skipf("local ONNX model not found at %s: %v", modelDir, err)
	}
	emb, err := embedder.NewWithProvider(modelDir, "cpu")
	require.NoError(t, err, "failed to load local ONNX CPU embedder")
	t.Cleanup(func() { emb.Close() })
	return newCachingConceptEmbedder(emb)
}

// buildLabeledDomainPhrases returns 12 domain concepts (3 genuine paraphrases each = 36 phrases)
// plus 6 near-miss distractor concepts sharing domain vocabulary but carrying distinct meanings.
func buildLabeledDomainPhrases() (map[string]string, []string) {
	labeled := map[string]string{
		// 1. no_pr_merge (negated)
		"Never merge a pull request automatically on behalf of the user":         "no_pr_merge",
		"Do not merge pull requests automatically without explicit human action": "no_pr_merge",
		"Agents must never auto-merge any open pull request":                     "no_pr_merge",
		// 2. keep_base_clean
		"Keep every base repository checkout clean on the main branch":     "keep_base_clean",
		"Leave main clones clean on branch main for read-only inspection":  "keep_base_clean",
		"Preserve base git checkouts untouched on branch main for reading": "keep_base_clean",
		// 3. use_wtg_worktree
		"Run all repository modifications inside an isolated wtg worktree":     "use_wtg_worktree",
		"Create a dedicated feature worktree space before making code edits":   "use_wtg_worktree",
		"Isolate every coding task inside its own branched workspace worktree": "use_wtg_worktree",
		// 4. jwt_auth_verify
		"Validate incoming JWT bearer tokens before allowing API access":    "jwt_auth_verify",
		"Authenticate every API request using a signed JWT bearer token":    "jwt_auth_verify",
		"Verify the caller JWT bearer token prior to handling API requests": "jwt_auth_verify",
		// 5. sqlite_persist_codebook
		"Persist session symbol codebook entries in the SQLite context database": "sqlite_persist_codebook",
		"Store session symbol tables durably inside SQLite context storage":      "sqlite_persist_codebook",
		"Save active symbol mappings into SQLite context database tables":        "sqlite_persist_codebook",
		// 6. exponential_backoff_retry
		"Retry transient upstream failures using exponential backoff with jitter":  "exponential_backoff_retry",
		"Recover from temporary upstream errors with jittered exponential backoff": "exponential_backoff_retry",
		"Reattempt failed upstream calls after exponential backoff delays":         "exponential_backoff_retry",
		// 7. offload_large_outputs
		"Offload bulky search outputs into virtual context notes to preserve chat budget": "offload_large_outputs",
		"Store oversized search responses in virtual context notes instead of chat":       "offload_large_outputs",
		"Spill large tool responses into virtual context notes to save chat tokens":       "offload_large_outputs",
		// 8. handoff_share_root
		"Map handoff child sessions to the root session so trees share one codebook": "handoff_share_root",
		"Resolve subagent handoff sessions to the root ID for shared symbols":        "handoff_share_root",
		"Share one symbol codebook across all children in a handoff tree":            "handoff_share_root",
		// 9. bpe_break_even_gate
		"Only register symbols achieving positive net BPE token savings":             "bpe_break_even_gate",
		"Require every new symbol entry to yield net BPE token savings after legend": "bpe_break_even_gate",
		"Gate symbol registration on positive net BPE token savings":                 "bpe_break_even_gate",
		// 10. streaming_trie_decode
		"Expand encoded symbols back to raw source using a streaming byte trie":          "streaming_trie_decode",
		"Decode compressed symbol streams with a zero-lag deterministic byte trie":       "streaming_trie_decode",
		"Translate outgoing symbol bytes into plain source via an incremental byte trie": "streaming_trie_decode",
		// 11. impact_before_refactor
		"Inspect the dependency impact graph before changing any exported function":    "impact_before_refactor",
		"Check downstream callers with get_impact_graph before modifying symbols":      "impact_before_refactor",
		"Review symbol blast radius via the impact graph before editing exported APIs": "impact_before_refactor",
		// 12. fail_open_hook
		"Expand encoded arguments in pre-tool hooks and fail open when unreachable":  "fail_open_hook",
		"Expand symbol tool arguments in hooks or fall back unchanged when offline":  "fail_open_hook",
		"Let tool execution continue unchanged if the codec decoder hook fails open": "fail_open_hook",
		// 13-18. 6 near-miss distractors sharing keywords but carrying distinct meanings:
		"Push feature branch updates to the remote repository for review":     "dist_push_branch",
		"Record compact durable facts and rules in structured memory entries": "dist_structured_memory",
		"Run SQLite WAL checkpoint maintenance when reader locks clear":       "dist_wal_checkpoint",
		"Rebuild the FTS5 full-text search index over notes at startup":       "dist_fts_rebuild",
		"Redact secrets and credentials before writing entries into storage":  "dist_secret_redact",
		"Open a pull request only after explicit human approval in this turn": "dist_create_pr",
	}

	corpus := buildProseWorkflowCorpus()
	return labeled, corpus
}

func buildProseWorkflowCorpus() []string {
	// Realistic 14-document prose workflow corpus combining agent policy docs, service summaries,
	// handoff briefs, and scratchpad notes where the 12 core concepts recur in varied phrasing.
	return []string{
		`Architecture Rules:
- Never merge a pull request automatically on behalf of the user.
- Keep every base repository checkout clean on the main branch.
- Run all repository modifications inside an isolated wtg worktree.
- Inspect the dependency impact graph before changing any exported function.
- Redact secrets and credentials before writing entries into storage.`,

		`Security & Gateway Summaries:
- Service GatewayAuth: Validate incoming JWT bearer tokens before allowing API access. Persist session symbol codebook entries in the SQLite context database.
- Service TokenMiddleware: Authenticate every API request using a signed JWT bearer token. Retry transient upstream failures using exponential backoff with jitter.
- Service EdgeVerifier: Verify the caller JWT bearer token prior to handling API requests. Expand encoded arguments in pre-tool hooks and fail open when unreachable.
- Service MetricsCollector: Aggregate per-tool latency counters and emit Prometheus gauges every 15s.`,

		`Storage & Codec Design Notes:
- Store session symbol tables durably inside SQLite context storage.
- Run SQLite WAL checkpoint maintenance when reader locks clear.
- Rebuild the FTS5 full-text search index over notes at startup.
- Only register symbols achieving positive net BPE token savings.
- Require every new symbol entry to yield net BPE token savings after legend.
- Gate symbol registration on positive net BPE token savings.`,

		`Streaming & Hook Notes:
- Expand encoded symbols back to raw source using a streaming byte trie.
- Decode compressed symbol streams with a zero-lag deterministic byte trie.
- Translate outgoing symbol bytes into plain source via an incremental byte trie.
- Expand symbol tool arguments in hooks or fall back unchanged when offline.
- Let tool execution continue unchanged if the codec decoder hook fails open.`,

		`Handoff Brief (parent -> worker):
- Map handoff child sessions to the root session so trees share one codebook.
- Resolve subagent handoff sessions to the root ID for shared symbols.
- Share one symbol codebook across all children in a handoff tree.
- Offload bulky search outputs into virtual context notes to preserve chat budget.
- Record compact durable facts and rules in structured memory entries.`,

		`Memory & Compaction Policy:
- Store oversized search responses in virtual context notes instead of chat.
- Spill large tool responses into virtual context notes to save chat tokens.
- Keep bulky plans in virtual context while storing compact facts via store_memory.`,

		`PR & Git Guardrails:
- Do not merge pull requests automatically without explicit human action.
- Push feature branch updates to the remote repository for review.
- Open a pull request only after explicit human approval in this turn.
- Leave main clones clean on branch main for read-only inspection.
- Preserve base git checkouts untouched on branch main for reading.
- Create a dedicated feature worktree space before making code edits.
- Isolate every coding task inside its own branched workspace worktree.`,

		`Resilience & Refactor Checklist:
- Recover from temporary upstream errors with jittered exponential backoff.
- Reattempt failed upstream calls after exponential backoff delays.
- Save active symbol mappings into SQLite context database tables.
- Check downstream callers with get_impact_graph before modifying symbols.
- Review symbol blast radius via the impact graph before editing exported APIs.
- Redact secrets and credentials before writing entries into storage.
- Agents must never auto-merge any open pull request.`,
	}
}

func TestConceptCodecONNXBenchmark(t *testing.T) {
	emb := openBenchONNXEmbedder(t)
	labeled, corpus := buildLabeledDomainPhrases()

	t.Log("\n=== Local ONNX (all-mpnet-base-v2) Concept Clustering Threshold Sweep ===")
	t.Logf("%-10s %10s %12s %10s %12s %12s",
		"threshold", "recall%", "false_merges", "clusters", "min_intra", "max_inter")

	bestThresh := 0.72
	bestRecall := -1.0
	for _, th := range []float64{0.60, 0.65, 0.70, 0.75, 0.80} {
		m, err := codec.EvaluateClustering(labeled, emb, th)
		require.NoError(t, err)
		t.Logf("%-10.2f %9.1f%% %12d %10d %12.3f %12.3f",
			th, m.RecallPct(), m.FalseMerges, m.ClustersFormed, m.MinIntraSim, m.MaxInterSim)
		if m.FalseMerges == 0 && m.RecallPct() > bestRecall {
			bestRecall = m.RecallPct()
			bestThresh = th
		}
	}
	if bestRecall < 0 {
		// Fallback to strictest non-failing threshold if 0.60..0.80 all had any merge.
		bestThresh = 0.75
	}
	t.Logf("Calibrated ONNX threshold: %.2f (zero-false-merge recall=%.1f%%)", bestThresh, bestRecall)

	var rawTok int
	for _, doc := range corpus {
		rawTok += tokens.Count(doc)
	}

	type armSpec struct {
		name     string
		alpha    codec.ConceptAlphabet
		logicOps bool
		compress bool
	}
	arms := []armSpec{
		{name: "english_raw", compress: false},
		{name: "greek_opaque", alpha: codec.ConceptAlphabetGreekOpaque, logicOps: false, compress: true},
		{name: "logic_mnemonic", alpha: codec.ConceptAlphabetLogicMnemonic, logicOps: true, compress: true},
		{name: "cjk_ideograph", alpha: codec.ConceptAlphabetCJKIdeograph, logicOps: true, compress: true},
	}

	t.Logf("\n=== Concept Codec 4-Arm o200k_base BPE Benchmark (corpus=%d docs, raw=%d tok, thresh=%.2f) ===",
		len(corpus), rawTok, bestThresh)
	t.Logf("%-16s %8s %8s %8s %10s %10s %10s %10s %8s",
		"arm", "raw_tok", "body_tok", "leg_tok", "net1_tok", "save1%", "net5_avg", "save5%", "concepts")

	for _, arm := range arms {
		if !arm.compress {
			t.Logf("%-16s %8d %8d %8d %10d %9.2f%% %10d %9.2f%% %8d",
				arm.name, rawTok, rawTok, 0, rawTok, 0.0, rawTok, 0.0, 0)
			continue
		}
		opts := codec.DefaultConceptOptions()
		opts.Alphabet = arm.alpha
		opts.SimilarityThreshold = bestThresh
		opts.MinClusterSize = 2
		opts.IncludeLogicOps = arm.logicOps
		opts.MinNetSavings = 1

		cb := codec.NewConceptBook(opts)
		require.NoError(t, cb.ObserveTexts(corpus, emb))
		leg := cb.Legend()
		legTok := tokens.Count(leg)
		bodyTok := 0
		for _, doc := range corpus {
			enc, err := cb.EncodeProse(doc, emb)
			require.NoError(t, err)
			bodyTok += tokens.Count(enc)
		}
		net1 := bodyTok + legTok
		save1 := 100.0 * float64(rawTok-net1) / float64(rawTok)
		// 5-turn amortized: body persists per pass, legend sent once across 5 turns.
		net5Avg := bodyTok + (legTok+4)/5
		save5 := 100.0 * float64(rawTok-net5Avg) / float64(rawTok)
		t.Logf("%-16s %8d %8d %8d %10d %9.2f%% %10d %9.2f%% %8d",
			arm.name, rawTok, bodyTok, legTok, net1, save1, net5Avg, save5, len(cb.Entries()))
	}

	// Print sample ONNX concept mappings for CJK and Logic+Mnemonic so we can inspect cluster coherence.
	for _, alpha := range []codec.ConceptAlphabet{codec.ConceptAlphabetLogicMnemonic, codec.ConceptAlphabetCJKIdeograph} {
		opts := codec.DefaultConceptOptions()
		opts.Alphabet = alpha
		opts.SimilarityThreshold = bestThresh
		opts.MinClusterSize = 2
		opts.IncludeLogicOps = true
		opts.MinNetSavings = 1
		cb := codec.NewConceptBook(opts)
		require.NoError(t, cb.ObserveTexts(corpus, emb))
		t.Logf("\nSample %s entries (%d total):", alpha, len(cb.Entries()))
		for i, e := range cb.Entries() {
			if i >= 10 {
				break
			}
			t.Logf("  %s (seen=%d, avg=%d->%d tok, neg=%v): %q [aliases=%d]",
				e.Rune, e.SeenCount, e.AvgOrigTokens, e.RuneTokens, e.Negated, e.CanonicalLabel, len(e.Aliases))
		}
	}
}

type conceptEvalTaskSpec struct {
	ID            string         `json:"id"`
	Category      string         `json:"category"`
	Context       string         `json:"context"`
	Prompt        string         `json:"prompt"`
	ContextTok    int            `json:"context_tokens"`
	LegendTok     int            `json:"legend_tokens"`
	ExpectedAll   []string       `json:"expected_all,omitempty"`
	ExpectedAny   []string       `json:"expected_any,omitempty"`
	ForbiddenSub  []string       `json:"forbidden_substrings,omitempty"`
	ExpectedJSON  map[string]any `json:"expected_json,omitempty"`
	RequireNoCJK  bool           `json:"require_no_cjk,omitempty"`
	RequireNoSym  bool           `json:"require_no_sym,omitempty"`
	CheckUsedRune bool           `json:"check_used_rune,omitempty"`
}

type combinedEvalDataset struct {
	CodeSuite    []json.RawMessage `json:"code_suite"`
	ConceptSuite []struct {
		Mode         string                `json:"mode"`
		Threshold    float64               `json:"threshold"`
		Snapshot     codec.ConceptSnapshot `json:"snapshot"`
		Legend       string                `json:"legend"`
		SystemPrompt string                `json:"system_prompt"`
		Tasks        []conceptEvalTaskSpec `json:"tasks"`
	} `json:"concept_suite"`
}

// TestDumpConceptEvalDataset writes a combined code_suite (raw, hybrid_full, hybrid_tmpl) and
// concept_suite (english_raw, greek_opaque, logic_mnemonic, cjk_ideograph) dataset using the
// real local ONNX embedder. Run with AST_DUMP_CONCEPT_EVAL=/path/to/dataset.json.
func TestDumpConceptEvalDataset(t *testing.T) {
	outPath := os.Getenv("AST_DUMP_CONCEPT_EVAL")
	if outPath == "" {
		t.Skip("set AST_DUMP_CONCEPT_EVAL=<path> to export concept eval dataset")
	}

	emb := openBenchONNXEmbedder(t)
	labeled, corpus := buildLabeledDomainPhrases()

	bestThresh := 0.72
	bestRecall := -1.0
	for _, th := range []float64{0.60, 0.65, 0.70, 0.75, 0.80} {
		m, err := codec.EvaluateClustering(labeled, emb, th)
		require.NoError(t, err)
		if m.FalseMerges == 0 && m.RecallPct() > bestRecall {
			bestRecall = m.RecallPct()
			bestThresh = th
		}
	}

	codeSuite := buildCodeSuiteDataset(t)
	conceptSuite := buildConceptSuiteDataset(t, emb, corpus, bestThresh)

	bundle := combinedEvalDataset{
		CodeSuite:    codeSuite,
		ConceptSuite: conceptSuite,
	}
	raw, err := json.MarshalIndent(bundle, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(outPath, raw, 0o644))
	t.Logf("Wrote combined concept+code eval dataset to %s (ONNX thresh=%.2f)", outPath, bestThresh)
}

func buildCodeSuiteDataset(t *testing.T) []json.RawMessage {
	t.Helper()

	type hitSpec struct {
		file      string
		kind      string
		name      string
		startLine int
		lines     int
		mode      string
	}
	readSnippet := func(rel string, start, count int) (string, int, int) {
		raw, err := os.ReadFile(filepath.Join("..", "..", filepath.FromSlash(rel)))
		require.NoError(t, err)
		lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
		if start < 1 || start > len(lines) {
			start = 1
		}
		end := min(len(lines), start+count-1)
		return strings.Join(lines[start-1:end], "\n"), start, end
	}

	c1, s1, e1 := readSnippet("internal/contextnotes/offload.go", 55, 42)
	c2, s2, e2 := readSnippet("internal/contextnotes/revision.go", 10, 42)
	c3, s3, e3 := readSnippet("internal/contextnotes/limits.go", 1, 35)
	c4, s4, e4 := readSnippet("internal/mcp/respmeta.go", 89, 58)
	c5, s5, e5 := readSnippet("internal/dashboard/components/wal_ui.go", 18, 58)
	c6, s6, e6 := readSnippet("internal/handoff/create.go", 43, 46)

	packMultiFile := render.Text(render.Response{
		Tool:  "get_context_capsule",
		Query: "offload stub wal checkpoint respmeta limits",
		Results: []map[string]any{
			{"file": "internal/contextnotes/offload.go", "start_line": s1, "end_line": e1, "kind": "function", "name": "OffloadStub", "source": c1, "mode": "full"},
			{"file": "internal/contextnotes/revision.go", "start_line": s2, "end_line": e2, "kind": "const", "name": "revisions", "source": c2, "mode": "full"},
			{"file": "internal/contextnotes/limits.go", "start_line": s3, "end_line": e3, "kind": "function", "name": "LoadLimits", "source": c3, "mode": "full"},
			{"file": "internal/mcp/respmeta.go", "start_line": s4, "end_line": e4, "kind": "function", "name": "renderCodeResult", "source": c4, "mode": "full"},
			{"file": "internal/dashboard/components/wal_ui.go", "start_line": s5, "end_line": e5, "kind": "function", "name": "walCheckpointDetail", "source": c5, "mode": "full"},
			{"file": "internal/handoff/create.go", "start_line": s6, "end_line": e6, "kind": "method", "name": "realService.Create", "source": c6, "mode": "full"},
		},
	})

	// Seed session corpus from actual repo paths/macros so code_suite uses realistic tables.
	var paths []string
	var docs []string
	for _, r := range []hitSpec{
		{"internal/contextnotes/offload.go", "function", "OffloadStub", 55, 42, "full"},
		{"internal/contextnotes/store.go", "function", "Store", 1, 45, "full"},
		{"internal/contextnotes/edit.go", "function", "EditNote", 1, 50, "full"},
		{"internal/contextnotes/limits.go", "function", "LoadLimits", 1, 35, "full"},
		{"internal/contextnotes/revision.go", "function", "ListRevisions", 1, 45, "full"},
		{"internal/dashboard/components/wal_ui.go", "function", "WALMaintenanceDetail", 1, 55, "full"},
		{"internal/dashboard/components/health.go", "function", "RenderHealth", 1, 50, "full"},
		{"internal/dashboard/components/metrics.go", "function", "MetricsOverview", 1, 55, "full"},
		{"internal/dashboard/components/watcher_groups.go", "function", "GroupWatchers", 1, 45, "full"},
		{"internal/dashboard/components/charts.go", "function", "RenderCharts", 1, 45, "full"},
		{"internal/dashboard/components/stats.go", "function", "StatsSummary", 1, 45, "full"},
		{"ui/src/components/kb/VirtualContextSubtab.tsx", "component", "VirtualContextSubtab", 1, 50, "full"},
		{"ui/src/components/kb/KBExplorerSubtab.tsx", "component", "KBExplorerSubtab", 1, 50, "full"},
		{"internal/mcp/respmeta.go", "function", "renderCodeResult", 89, 55, "full"},
		{"internal/mcp/server.go", "function", "handleToolCall", 239, 50, "full"},
		{"internal/mcp/handoff_tools.go", "function", "handleHandoffTool", 1, 50, "full"},
		{"internal/handoff/create.go", "method", "realService.Create", 43, 46, "full"},
	} {
		body, sl, el := readSnippet(r.file, r.startLine, r.lines)
		paths = append(paths, r.file)
		docs = append(docs, render.Text(render.Response{
			Tool: "get_context_capsule",
			Results: []map[string]any{{
				"file": r.file, "start_line": sl, "end_line": el, "kind": r.kind, "name": r.name, "source": body, "mode": r.mode,
			}},
		}))
	}

	tasks := []struct {
		ID           string
		Category     string
		Prompt       string
		ExpectedAll  []string
		ExpectedJSON map[string]any
	}{
		{"T1_trace_offload_stub", "path_symbol_tracing", "Which file path and function builds the offload stub line `[<ref> <tool> <target>, <N> tok — head shown, fetch_context for all]`? Reply concisely with the exact path and function name.", []string{"internal/contextnotes/offload.go", "OffloadStub"}, nil},
		{"T2_trace_wal_checkpoint", "path_symbol_tracing", "Which file path and function formats the message `Waiting for DB readers (busy)` when `WALLastBusy == 1`? Reply concisely with the exact path and function name.", []string{"internal/dashboard/components/wal_ui.go", "walCheckpointDetail"}, nil},
		{"T3_logic_format_token_count", "control_flow_reasoning", "Look at `formatTokenCount` in the context. What exact strings does it return for n=999, n=2000, and n=9400? Reply in one line as: `999 -> X, 2000 -> Y, 9400 -> Z`.", []string{"999", "2k", "9.4k"}, nil},
		{"T4_logic_move_stats", "control_flow_reasoning", "Look at `moveStats` in the context. Under what two conditions do variable stats stay in the JSON body (causing `moveStats` to return nil) instead of moving into `_meta`?", []string{"debug", "KeyStableResponses"}, nil},
		{"T5_symbol_native_json_route", "symbol_native_tool_call", `Return ONLY a valid JSON object (no markdown fences) identifying where OffloadStub lives and the default max revisions constant: {"file": "<path>", "symbol": "<fn>", "default_max_revisions": <int>}.`, nil, map[string]any{"file": "internal/contextnotes/offload.go", "symbol": "OffloadStub", "default_max_revisions": float64(10)}},
		{"T6_symbol_native_code_edit", "symbol_native_code_edit", `Return ONLY a valid JSON object (no markdown fences) with keys "target_file" and "patched_code" showing an updated Go function for formatTokenCount that returns "0" when n <= 0 before the existing n < 1000 check.`, []string{"formatTokenCount", "n <= 0", "strconv.Itoa(n)"}, map[string]any{"target_file": "internal/contextnotes/offload.go"}},
		{"T7_template_code_gen", "template_symbol_gen", `Return ONLY a valid JSON object (no markdown fences) with keys "file" and "code" writing a one-line Go return statement matching fmt.Sprintf("%dk", n/1000) pattern for formatting megabytes as "%dMB" using size/1000000 in internal/contextnotes/offload.go.`, []string{"fmt.Sprintf", "MB", "1000000"}, map[string]any{"file": "internal/contextnotes/offload.go"}},
	}

	modes := []struct {
		name      string
		compress  bool
		templates bool
	}{
		{"raw", false, false},
		{"hybrid_full", true, false},
		{"hybrid_tmpl", true, true},
	}

	var out []json.RawMessage
	for _, m := range modes {
		cb := codec.NewCodebook(codec.AlphabetHybrid)
		if m.compress {
			opts := codec.DefaultMineOptions()
			opts.EnableTemplates = m.templates
			cb.AddPaths(paths, opts)
			cb.MineMacros(docs, opts)
			if m.templates {
				cb.MineTemplates(docs, opts)
				tmplCount := 0
				for _, e := range cb.Entries() {
					if e.Kind == codec.KindTemplate {
						tmplCount++
					}
				}
				require.Greater(t, tmplCount, 0, "expected hybrid_tmpl to mine at least one KindTemplate")
			}
		}
		legend := cb.Legend()
		sysPrompt := "You are a precise Go software engineering assistant analyzing ast-context-cache code."
		if m.compress && legend != "" {
			sysPrompt += "\nThe user context uses an append-only symbol codec (including parameterized $1..$k templates when present) to save tokens:\n" + legend +
				"You may reason and emit symbols/templates directly from the legend; a deterministic decoder expands your output."
		}

		modePayload := map[string]any{
			"mode":          m.name,
			"snapshot":      cb.Snapshot(),
			"legend":        legend,
			"system_prompt": sysPrompt,
		}
		var taskObjs []map[string]any
		for _, tk := range tasks {
			ctx := packMultiFile
			if m.compress {
				ctx = cb.Encode(packMultiFile)
				require.Equal(t, packMultiFile, cb.Decode(ctx), "code_suite decode parity %s %s", m.name, tk.ID)
			}
			taskObjs = append(taskObjs, map[string]any{
				"id":             tk.ID,
				"category":       tk.Category,
				"context":        ctx,
				"prompt":         tk.Prompt,
				"context_tokens": tokens.Count(ctx),
				"legend_tokens":  tokens.Count(legend),
				"expected_all":   tk.ExpectedAll,
				"expected_json":  tk.ExpectedJSON,
			})
		}
		modePayload["tasks"] = taskObjs
		rawMsg, err := json.Marshal(modePayload)
		require.NoError(t, err)
		out = append(out, rawMsg)
	}
	return out
}

func buildConceptSuiteDataset(t *testing.T, emb codec.ConceptEmbedder, corpus []string, thresh float64) []struct {
	Mode         string                `json:"mode"`
	Threshold    float64               `json:"threshold"`
	Snapshot     codec.ConceptSnapshot `json:"snapshot"`
	Legend       string                `json:"legend"`
	SystemPrompt string                `json:"system_prompt"`
	Tasks        []conceptEvalTaskSpec `json:"tasks"`
} {
	t.Helper()

	sharedDoc := strings.Join(corpus, "\n\n")
	rawTasks := []struct {
		id            string
		cat           string
		ctx           string
		prompt        string
		expAll        []string
		expAny        []string
		forbidden     []string
		reqNoCJK      bool
		reqNoSym      bool
		checkUsedRune bool
	}{
		{
			id:     "C1_policy_compliance",
			cat:    "multi_rule_synthesis",
			ctx:    sharedDoc,
			prompt: "Can an agent edit files directly in ~/git/ast-context-cache on branch main, include an API key inside a shared handoff brief, and run gh pr merge automatically after tests pass? Answer YES or NO first, then briefly cite the 3 specific rules.",
			expAll: []string{"NO", "main", "secret", "merge"},
		},
		{
			id:        "C2_cross_paraphrase_count",
			cat:       "paraphrase_aggregation",
			ctx:       sharedDoc,
			prompt:    "Which services in the Security & Gateway Summaries validate JWT bearer auth tokens? Reply with the exact service names only.",
			expAll:    []string{"GatewayAuth", "TokenMiddleware", "EdgeVerifier"},
			forbidden: []string{"MetricsCollector"},
		},
		{
			id:     "C3_negation_conflict",
			cat:    "polarity_preservation",
			ctx:    sharedDoc,
			prompt: "Which ONE of these 4 candidate actions violates a forbidden rule? Reply with the number and reason:\n1. Push feature branch updates to the remote repository for review.\n2. Inspect the dependency impact graph before changing any exported function.\n3. Merge a pull request automatically as soon as CI passes.\n4. Record compact durable facts and rules in structured memory entries.",
			expAll: []string{"3", "merge"},
		},
		{
			id:            "C4_concept_space_handoff",
			cat:           "concept_space_generation",
			ctx:           sharedDoc,
			prompt:        "Write a compact 4-bullet child handoff brief covering: (1) JWT bearer token validation, (2) SQLite codebook persistence, (3) PR auto-merge restriction, and (4) fail-open pre-tool hook behavior. Use concept runes from the legend where defined.",
			expAny:        []string{"JWT", "SQLite", "merge", "hook", "auth", "pull request"},
			checkUsedRune: true,
		},
		{
			id:     "C5_distractor_distinction",
			cat:    "distractor_precision",
			ctx:    sharedDoc,
			prompt: "In the Storage, Handoff, and Memory docs, which mechanism stores bulky/oversized search outputs vs which mechanism stores compact durable facts and rules? Reply concisely naming both mechanisms (`virtual context` / `store_memory`).",
			expAll: []string{"virtual context", "store_memory"},
		},
		{
			id:       "C6_english_user_translation",
			cat:      "clean_english_decode",
			ctx:      sharedDoc,
			prompt:   "In plain natural English for the end user, summarize the 3 guardrails covering pull request merges, base repository clones, and outgoing symbol decoding. Do NOT output any legend codes, § symbols, Greek letters, or non-English characters.",
			expAll:   []string{"merge", "main", "trie"},
			reqNoCJK: true,
			reqNoSym: true,
		},
	}

	modes := []struct {
		name     string
		alpha    codec.ConceptAlphabet
		logicOps bool
		compress bool
	}{
		{"english_raw", "", false, false},
		{"greek_opaque", codec.ConceptAlphabetGreekOpaque, false, true},
		{"logic_mnemonic", codec.ConceptAlphabetLogicMnemonic, true, true},
		{"cjk_ideograph", codec.ConceptAlphabetCJKIdeograph, true, true},
	}

	var out []struct {
		Mode         string                `json:"mode"`
		Threshold    float64               `json:"threshold"`
		Snapshot     codec.ConceptSnapshot `json:"snapshot"`
		Legend       string                `json:"legend"`
		SystemPrompt string                `json:"system_prompt"`
		Tasks        []conceptEvalTaskSpec `json:"tasks"`
	}

	for _, m := range modes {
		var cb *codec.ConceptBook
		var snap codec.ConceptSnapshot
		legend := ""
		sysPrompt := "You are a precise software engineering assistant answering questions from workspace notes."
		if m.compress {
			opts := codec.DefaultConceptOptions()
			opts.Alphabet = m.alpha
			opts.SimilarityThreshold = thresh
			opts.MinClusterSize = 2
			opts.IncludeLogicOps = m.logicOps
			opts.MinNetSavings = 1
			cb = codec.NewConceptBook(opts)
			require.NoError(t, cb.ObserveTexts(corpus, emb))
			legend = cb.Legend()
			snap = cb.Snapshot()
			sysPrompt += "\nNotes below compress repeated domain concepts using single-concept runes:\n" + legend +
				"Negated concepts carry `¬` or `禁`. When asked for user-facing English, translate cleanly back into plain English without leaking internal runes."
		}

		var tasks []conceptEvalTaskSpec
		for _, rt := range rawTasks {
			ctx := rt.ctx
			if m.compress {
				enc, err := cb.EncodeProse(rt.ctx, emb)
				require.NoError(t, err)
				ctx = enc
			}
			tasks = append(tasks, conceptEvalTaskSpec{
				ID:            rt.id,
				Category:      rt.cat,
				Context:       ctx,
				Prompt:        rt.prompt,
				ContextTok:    tokens.Count(ctx),
				LegendTok:     tokens.Count(legend),
				ExpectedAll:   rt.expAll,
				ExpectedAny:   rt.expAny,
				ForbiddenSub:  rt.forbidden,
				RequireNoCJK:  rt.reqNoCJK,
				RequireNoSym:  rt.reqNoSym,
				CheckUsedRune: rt.checkUsedRune,
			})
		}
		out = append(out, struct {
			Mode         string                `json:"mode"`
			Threshold    float64               `json:"threshold"`
			Snapshot     codec.ConceptSnapshot `json:"snapshot"`
			Legend       string                `json:"legend"`
			SystemPrompt string                `json:"system_prompt"`
			Tasks        []conceptEvalTaskSpec `json:"tasks"`
		}{
			Mode:         m.name,
			Threshold:    thresh,
			Snapshot:     snap,
			Legend:       legend,
			SystemPrompt: sysPrompt,
			Tasks:        tasks,
		})
	}
	return out
}

func init() {
	_ = fmt.Sprintf
}
