package codec

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/render"
	"github.com/coma-toast/ast-context-cache/internal/tokens"
)

type sessionTurn struct {
	turnNum int
	title   string
	paths   []string
	text    string
}

type codecVariant struct {
	name     string
	alphabet Alphabet
	opts     MineOptions
}

type variantTracker struct {
	variant  codecVariant
	cb       *Codebook
	cumRaw   int
	cumBody  int
	cumLeg   int
	turnRaw  int
	turnNet  int
	lossless bool
}

func loadSnippet(t *testing.T, relPath string, startLine, maxLines int) (string, int, int) {
	t.Helper()
	diskPath := filepath.Join("..", "..", filepath.FromSlash(relPath))
	raw, err := os.ReadFile(diskPath)
	require.NoError(t, err, "read %s", relPath)
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	if startLine < 1 {
		startLine = 1
	}
	if startLine > len(lines) {
		startLine = 1
	}
	endLine := startLine + maxLines - 1
	if endLine > len(lines) {
		endLine = len(lines)
	}
	return strings.Join(lines[startLine-1:endLine], "\n"), startLine, endLine
}

func buildRealRepoSession(t *testing.T) []sessionTurn {
	t.Helper()
	type hitSpec struct {
		file      string
		kind      string
		name      string
		startLine int
		lines     int
		mode      string
	}
	type turnSpec struct {
		title     string
		tool      string
		query     string
		locations bool
		hits      []hitSpec
	}

	specs := []turnSpec{
		{
			title: "contextnotes_store_and_offload",
			tool:  "get_context_capsule",
			query: "StoreOffload context notes limits",
			hits: []hitSpec{
				{"internal/contextnotes/offload.go", "function", "OffloadStub", 55, 38, "full"},
				{"internal/contextnotes/store.go", "function", "Store", 1, 40, "full"},
				{"internal/contextnotes/limits.go", "function", "LoadLimits", 1, 35, "full"},
				{"internal/contextnotes/edit.go", "function", "Edit", 1, 25, "skeleton"},
			},
		},
		{
			title: "contextnotes_revisions_and_kv",
			tool:  "get_context_capsule",
			query: "context revisions kv repair",
			hits: []hitSpec{
				{"internal/contextnotes/revision.go", "function", "ListRevisions", 1, 45, "full"},
				{"internal/contextnotes/kv_repair.go", "function", "RecordKVRepair", 1, 40, "full"},
				{"internal/contextnotes/fn.go", "function", "ApplyFn", 1, 40, "full"},
				{"internal/contextnotes/stats.go", "function", "SessionStats", 1, 25, "skeleton"},
			},
		},
		{
			title: "contextnotes_edit_detail",
			tool:  "get_file_context",
			query: "internal/contextnotes/edit.go",
			hits: []hitSpec{
				{"internal/contextnotes/edit.go", "function", "EditNote", 1, 50, "full"},
				{"internal/contextnotes/edit.go", "function", "applyEditOp", 51, 45, "full"},
				{"internal/contextnotes/offload.go", "function", "PurgeExpiredOffloads", 95, 40, "full"},
			},
		},
		{
			title: "contextnotes_fts_and_handoff",
			tool:  "retrieve",
			query: "context notes FTS and handoff retention",
			hits: []hitSpec{
				{"internal/contextnotes/fts.go", "function", "SearchNotesFTS", 1, 40, "full"},
				{"internal/contextnotes/handoff.go", "function", "PromoteResult", 1, 40, "full"},
				{"internal/contextnotes/pinned.go", "function", "Pinned", 1, 35, "full"},
			},
		},
		{
			title: "dashboard_wal_and_health",
			tool:  "get_context_capsule",
			query: "WAL maintenance banner progress",
			hits: []hitSpec{
				{"internal/dashboard/components/wal_ui.go", "method", "IndexHealth.WALMaintenanceDetail", 1, 55, "full"},
				{"internal/dashboard/components/health.go", "function", "RenderHealth", 1, 45, "full"},
				{"internal/dashboard/components/index_health.go", "struct", "IndexHealth", 1, 40, "full"},
			},
		},
		{
			title: "dashboard_metrics_and_watchers",
			tool:  "get_context_capsule",
			query: "dashboard metrics worker controls",
			hits: []hitSpec{
				{"internal/dashboard/components/metrics.go", "function", "MetricsOverview", 1, 50, "full"},
				{"internal/dashboard/components/watcher_groups.go", "function", "GroupWatchers", 1, 45, "full"},
				{"internal/dashboard/components/startup_ui.go", "function", "StartupStatus", 1, 40, "full"},
			},
		},
		{
			title: "dashboard_stats_and_charts",
			tool:  "retrieve",
			query: "dashboard charts and tool stats",
			hits: []hitSpec{
				{"internal/dashboard/components/charts.go", "function", "RenderCharts", 1, 40, "full"},
				{"internal/dashboard/components/stats.go", "function", "StatsSummary", 1, 40, "full"},
				{"internal/dashboard/components/tool_stats.go", "function", "ToolBreakdown", 1, 35, "full"},
				{"internal/dashboard/components/recent.go", "function", "RecentQueries", 1, 35, "full"},
			},
		},
		{
			title: "dashboard_components_kb_ui",
			tool:  "get_context_capsule",
			query: "VirtualContextSubtab KBExplorerSubtab",
			hits: []hitSpec{
				{"ui/src/components/kb/VirtualContextSubtab.tsx", "component", "VirtualContextSubtab", 1, 50, "full"},
				{"ui/src/components/kb/KBExplorerSubtab.tsx", "component", "KBExplorerSubtab", 1, 50, "full"},
				{"ui/src/components/kb/kbHelpers.ts", "function", "formatEntry", 1, 45, "full"},
			},
		},
		{
			title: "mcp_server_dispatch_and_meta",
			tool:  "get_context_capsule",
			query: "handleToolCall renderCodeResult",
			hits: []hitSpec{
				{"internal/mcp/server.go", "function", "handleToolCall", 239, 50, "full"},
				{"internal/mcp/respmeta.go", "function", "renderCodeResult", 89, 55, "full"},
				{"internal/mcp/handlers.go", "function", "handleFileContextWithMeta", 175, 40, "full"},
			},
		},
		{
			title: "mcp_handoff_and_memory_tools",
			tool:  "get_context_capsule",
			query: "handleHandoffTool handleMemoryTool",
			hits: []hitSpec{
				{"internal/mcp/handoff_tools.go", "function", "handleHandoffTool", 1, 50, "full"},
				{"internal/mcp/memory_tools.go", "function", "handleMemoryTool", 1, 50, "full"},
				{"internal/mcp/context_tools.go", "function", "handleContextTool", 1, 45, "full"},
			},
		},
		{
			title: "mcp_retrieve_and_stream",
			tool:  "retrieve",
			query: "retrieve pipeline and SSE stream",
			hits: []hitSpec{
				{"internal/mcp/retrieve.go", "function", "handleRetrieve", 1, 55, "full"},
				{"internal/mcp/stream.go", "function", "writeSSE", 1, 45, "full"},
				{"internal/mcp/protocol.go", "function", "writeToolResult", 1, 40, "full"},
			},
		},
		{
			title: "mcp_context_fn_and_edit",
			tool:  "get_file_context",
			query: "internal/mcp/context_fn_tool.go",
			hits: []hitSpec{
				{"internal/mcp/context_fn_tool.go", "function", "handleContextFn", 1, 45, "full"},
				{"internal/mcp/edit_context_tool.go", "function", "handleEditContext", 1, 45, "full"},
				{"internal/mcp/search_hooks.go", "function", "annotateSearch", 1, 40, "full"},
			},
		},
		{
			title: "handoff_create_and_open",
			tool:  "get_context_capsule",
			query: "handoff Create Open snapshot",
			hits: []hitSpec{
				{"internal/handoff/create.go", "method", "realService.Create", 43, 50, "full"},
				{"internal/handoff/open.go", "method", "realService.Open", 1, 50, "full"},
				{"internal/handoff/snapshot.go", "function", "gatherSnapshot", 1, 45, "full"},
			},
		},
		{
			title: "handoff_complete_and_collect",
			tool:  "get_context_capsule",
			query: "handoff Complete Collect fan-in",
			hits: []hitSpec{
				{"internal/handoff/complete.go", "method", "realService.Complete", 1, 50, "full"},
				{"internal/handoff/collect.go", "method", "realService.Collect", 1, 50, "full"},
				{"internal/handoff/expand.go", "method", "realService.Expand", 1, 45, "full"},
			},
		},
		{
			title: "handoff_claims_and_scratchpad",
			tool:  "retrieve",
			query: "scratchpad claim release advisory FIFO",
			hits: []hitSpec{
				{"internal/handoff/claims.go", "method", "realService.Claim", 1, 50, "full"},
				{"internal/handoff/scratchpad.go", "method", "realService.Scratchpad", 1, 50, "full"},
				{"internal/handoff/types.go", "struct", "CreateRequest", 1, 45, "full"},
			},
		},
		{
			title: "handoff_annotate_and_limits",
			tool:  "get_context_capsule",
			query: "handoff limits tree caps annotate",
			hits: []hitSpec{
				{"internal/handoff/limits.go", "function", "LoadLimits", 1, 45, "full"},
				{"internal/handoff/annotate.go", "function", "Annotate", 1, 45, "full"},
				{"internal/handoff/tree_caps.go", "function", "chargeTreeTokensTx", 1, 40, "full"},
			},
		},
		{
			title: "ui_kb_drawer_and_sources",
			tool:  "get_context_capsule",
			query: "KBDetailDrawer DocSourcesSubtab",
			hits: []hitSpec{
				{"ui/src/components/kb/KBDetailDrawer.tsx", "component", "KBDetailDrawer", 1, 50, "full"},
				{"ui/src/components/kb/DocSourcesSubtab.tsx", "component", "DocSourcesSubtab", 1, 50, "full"},
				{"ui/src/components/kb/KBTimelineSubtab.tsx", "component", "KBTimelineSubtab", 1, 45, "full"},
			},
		},
		{
			title:     "locations_cross_package_1",
			tool:      "get_context_capsule",
			query:     "contextnotes mcp handoff",
			locations: true,
			hits: []hitSpec{
				{"internal/contextnotes/offload.go", "function", "OffloadStub", 58, 4, "skeleton"},
				{"internal/contextnotes/store.go", "function", "Store", 40, 10, "skeleton"},
				{"internal/contextnotes/edit.go", "function", "EditNote", 30, 10, "skeleton"},
				{"internal/mcp/respmeta.go", "function", "renderCodeResult", 89, 10, "skeleton"},
				{"internal/mcp/server.go", "function", "handleToolCall", 239, 10, "skeleton"},
				{"internal/handoff/create.go", "method", "realService.Create", 46, 10, "skeleton"},
				{"internal/dashboard/components/wal_ui.go", "function", "walCheckpointDetail", 37, 10, "skeleton"},
				{"ui/src/components/kb/VirtualContextSubtab.tsx", "component", "VirtualContextSubtab", 1, 10, "skeleton"},
			},
		},
		{
			title:     "locations_cross_package_2",
			tool:      "search_semantic",
			query:     "WAL checkpoint error wrap",
			locations: true,
			hits: []hitSpec{
				{"internal/dashboard/components/wal_ui.go", "function", "WALMaintenanceDetail", 18, 10, "skeleton"},
				{"internal/dashboard/components/health.go", "function", "RenderHealth", 1, 10, "skeleton"},
				{"internal/dashboard/components/metrics.go", "function", "MetricsOverview", 1, 10, "skeleton"},
				{"internal/dashboard/components/watcher_groups.go", "function", "GroupWatchers", 1, 10, "skeleton"},
				{"internal/contextnotes/revision.go", "function", "ListRevisions", 68, 10, "skeleton"},
				{"internal/contextnotes/limits.go", "function", "LoadLimits", 1, 10, "skeleton"},
				{"internal/handoff/open.go", "method", "realService.Open", 1, 10, "skeleton"},
				{"internal/handoff/collect.go", "method", "realService.Collect", 1, 10, "skeleton"},
			},
		},
		{
			title: "final_cross_repo_synthesis",
			tool:  "retrieve",
			query: "end to end tool offload handoff wal ui",
			hits: []hitSpec{
				{"internal/contextnotes/offload.go", "function", "checkOffloadLimit", 71, 40, "full"},
				{"internal/mcp/respmeta.go", "function", "moveStats", 119, 30, "full"},
				{"internal/handoff/create.go", "method", "realService.Create", 46, 45, "full"},
				{"internal/dashboard/components/wal_ui.go", "function", "walCheckpointDetail", 37, 45, "full"},
				{"ui/src/components/kb/kbHelpers.ts", "function", "formatEntry", 1, 40, "full"},
			},
		},
	}

	turns := make([]sessionTurn, 0, len(specs))
	for i, sp := range specs {
		resp := render.Response{
			Tool:  sp.tool,
			Query: sp.query,
			Total: len(sp.hits),
		}
		var paths []string
		for _, h := range sp.hits {
			body, sLine, eLine := loadSnippet(t, h.file, h.startLine, h.lines)
			key := "source"
			if h.mode == "skeleton" {
				key = "skeleton"
			}
			resp.Results = append(resp.Results, map[string]any{
				"file":       h.file,
				"start_line": sLine,
				"end_line":   eLine,
				"kind":       h.kind,
				"name":       h.name,
				key:          body,
				"mode":       h.mode,
				"score":      0.92,
			})
			paths = append(paths, h.file)
		}
		var txt string
		if sp.locations {
			txt = render.Locations(resp)
		} else {
			txt = render.Text(resp)
		}
		turns = append(turns, sessionTurn{
			turnNum: i + 1,
			title:   sp.title,
			paths:   paths,
			text:    txt,
		})
	}
	return turns
}

func TestCodecABRealRepo20Turns(t *testing.T) {
	turns := buildRealRepoSession(t)
	variants := []codecVariant{
		{name: "raw", alphabet: AlphabetSectionMnemonic, opts: MineOptions{EnablePaths: false, EnableMacros: false}},
		{name: "section_mnemonic_paths", alphabet: AlphabetSectionMnemonic, opts: MineOptions{EnablePaths: true, EnableMacros: false, MinPathFreq: 2, MinPathTokens: 3, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "section_mnemonic_full", alphabet: AlphabetSectionMnemonic, opts: MineOptions{EnablePaths: true, EnableMacros: true, MinPathFreq: 2, MinPathTokens: 3, MinMacroFreq: 2, MinMacroTokens: 6, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "circled_single_paths", alphabet: AlphabetCircledSingle, opts: MineOptions{EnablePaths: true, EnableMacros: false, MinPathFreq: 2, MinPathTokens: 3, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "circled_single_full", alphabet: AlphabetCircledSingle, opts: MineOptions{EnablePaths: true, EnableMacros: true, MinPathFreq: 2, MinPathTokens: 3, MinMacroFreq: 2, MinMacroTokens: 6, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
		{name: "hybrid_full", alphabet: AlphabetHybrid, opts: MineOptions{EnablePaths: true, EnableMacros: true, MinPathFreq: 2, MinPathTokens: 3, MinMacroFreq: 2, MinMacroTokens: 6, MinNetSavings: 4, MaxEntries: 64, AmortizeTurns: 1}},
	}

	trackers := make([]*variantTracker, len(variants))
	for i, v := range variants {
		trackers[i] = &variantTracker{
			variant:  v,
			cb:       NewCodebook(v.alphabet),
			lossless: true,
		}
	}

	checkpoints := map[int]bool{1: true, 5: true, 10: true, 20: true}
	var seenPaths []string
	var seenCorpus []string

	t.Log("\n=== 20-Turn Real-Repo BPE (o200k_base) Codec A/B Benchmark ===")
	for _, tr := range turns {
		seenPaths = append(seenPaths, tr.paths...)
		seenCorpus = append(seenCorpus, tr.text)
		rawTok := tokens.Count(tr.text)

		for _, vt := range trackers {
			if vt.variant.name == "raw" {
				vt.cumRaw += rawTok
				vt.cumBody += rawTok
				vt.turnRaw = rawTok
				vt.turnNet = rawTok
				continue
			}
			vt.cb.AddPaths(seenPaths, vt.variant.opts)
			vt.cb.MineMacros(seenCorpus, vt.variant.opts)
			deltaLeg, _ := vt.cb.DeltaLegend()
			vt.cb.MarkEmitted()

			enc := vt.cb.Encode(tr.text)
			dec := vt.cb.Decode(enc)
			if dec != tr.text {
				vt.lossless = false
				t.Fatalf("lossless check failed for %s turn %d (%s)", vt.variant.name, tr.turnNum, tr.title)
			}

			bodyTok := tokens.Count(enc)
			legTok := 0
			if deltaLeg != "" {
				legTok = tokens.Count(deltaLeg)
			}
			vt.cumRaw += rawTok
			vt.cumBody += bodyTok
			vt.cumLeg += legTok
			vt.turnRaw = rawTok
			vt.turnNet = bodyTok + legTok
		}

		if checkpoints[tr.turnNum] {
			t.Logf("\n-- After Turn %d (%s) --", tr.turnNum, tr.title)
			t.Logf("%-24s %8s %8s %8s %8s %9s %9s %7s %8s",
				"variant", "cum_raw", "cum_body", "cum_leg", "cum_net", "cum_save%", "turn_save%", "entries", "lossless")
			for _, vt := range trackers {
				cumNet := vt.cumBody + vt.cumLeg
				cumSavePct := 0.0
				if vt.cumRaw > 0 {
					cumSavePct = 100.0 * float64(vt.cumRaw-cumNet) / float64(vt.cumRaw)
				}
				turnSavePct := 0.0
				if vt.turnRaw > 0 {
					turnSavePct = 100.0 * float64(vt.turnRaw-vt.turnNet) / float64(vt.turnRaw)
				}
				t.Logf("%-24s %8d %8d %8d %8d %8.2f%% %8.2f%% %7d %8v",
					vt.variant.name, vt.cumRaw, vt.cumBody, vt.cumLeg, cumNet, cumSavePct, turnSavePct, vt.cb.Len(), vt.lossless)
			}
		}
	}

	// Verify every lossless check passed and dump final entries summary for hybrid_full.
	for _, vt := range trackers {
		require.True(t, vt.lossless, "lossless failed for %s", vt.variant.name)
	}
	hybrid := trackers[len(trackers)-1]
	t.Logf("\nSample hybrid_full entries (%d total):", hybrid.cb.Len())
	for i, e := range hybrid.cb.Entries() {
		if i >= 12 {
			break
		}
		t.Logf("  [%d] %s (%s, seen=%d, orig=%d tok -> sym=%d tok): %s",
			e.ID, e.Symbol, e.Kind, e.SeenCount, e.OrigTokens, e.SymTokens, encodeLegendVal(e.Value))
	}
}

type evalTaskSpec struct {
	ID            string         `json:"id"`
	Category      string         `json:"category"`
	Prompt        string         `json:"prompt"`
	ExpectedExact []string       `json:"expected_exact,omitempty"`
	ExpectedAny   []string       `json:"expected_any,omitempty"`
	ExpectedJSON  map[string]any `json:"expected_json,omitempty"`
	ContextRaw    string         `json:"-"`
}

type evalModePayload struct {
	Mode         string   `json:"mode"`
	Snapshot     Snapshot `json:"snapshot"`
	Legend       string   `json:"legend"`
	SystemPrompt string   `json:"system_prompt"`
	Tasks        []struct {
		ID           string         `json:"id"`
		Category     string         `json:"category"`
		Context      string         `json:"context"`
		Prompt       string         `json:"prompt"`
		ContextTok   int            `json:"context_tokens"`
		LegendTok    int            `json:"legend_tokens"`
		ExpectedAll  []string       `json:"expected_all,omitempty"`
		ExpectedAny  []string       `json:"expected_any,omitempty"`
		ExpectedJSON map[string]any `json:"expected_json,omitempty"`
	} `json:"tasks"`
}

// TestDumpCodecEvalDataset writes a JSON dataset of 6 real-code tasks encoded with the exact
// Go codec across raw, section_mnemonic_full, circled_single_full, and hybrid_full for
// scripts/codec_eval.py. Run with AST_DUMP_CODEC_EVAL=/path/to/dataset.json.
func TestDumpCodecEvalDataset(t *testing.T) {
	outPath := os.Getenv("AST_DUMP_CODEC_EVAL")
	if outPath == "" {
		t.Skip("set AST_DUMP_CODEC_EVAL=<path> to export eval dataset")
	}

	turns := buildRealRepoSession(t)
	var sessionPaths []string
	var sessionDocs []string
	for _, tr := range turns {
		sessionPaths = append(sessionPaths, tr.paths...)
		sessionDocs = append(sessionDocs, tr.text)
	}

	// Build concise, realistic context packs from actual repo files so every task fits cleanly
	// in local 8B/35B context windows while still repeating paths and patterns enough to compress.
	ctxOffload, s1, e1 := loadSnippet(t, "internal/contextnotes/offload.go", 55, 42)
	ctxRev, s2, e2 := loadSnippet(t, "internal/contextnotes/revision.go", 10, 42)
	ctxLimits, s3, e3 := loadSnippet(t, "internal/contextnotes/limits.go", 1, 35)
	ctxResp, s4, e4 := loadSnippet(t, "internal/mcp/respmeta.go", 89, 58)
	ctxWal, s5, e5 := loadSnippet(t, "internal/dashboard/components/wal_ui.go", 18, 58)
	ctxHandoff, s6, e6 := loadSnippet(t, "internal/handoff/create.go", 43, 46)

	packMultiFile := render.Text(render.Response{
		Tool:  "get_context_capsule",
		Query: "offload stub wal checkpoint respmeta limits",
		Results: []map[string]any{
			{"file": "internal/contextnotes/offload.go", "start_line": s1, "end_line": e1, "kind": "function", "name": "OffloadStub", "source": ctxOffload, "mode": "full"},
			{"file": "internal/contextnotes/revision.go", "start_line": s2, "end_line": e2, "kind": "const", "name": "revisions", "source": ctxRev, "mode": "full"},
			{"file": "internal/contextnotes/limits.go", "start_line": s3, "end_line": e3, "kind": "function", "name": "LoadLimits", "source": ctxLimits, "mode": "full"},
			{"file": "internal/mcp/respmeta.go", "start_line": s4, "end_line": e4, "kind": "function", "name": "renderCodeResult", "source": ctxResp, "mode": "full"},
			{"file": "internal/dashboard/components/wal_ui.go", "start_line": s5, "end_line": e5, "kind": "function", "name": "walCheckpointDetail", "source": ctxWal, "mode": "full"},
			{"file": "internal/handoff/create.go", "start_line": s6, "end_line": e6, "kind": "method", "name": "realService.Create", "source": ctxHandoff, "mode": "full"},
		},
	})

	tasks := []evalTaskSpec{
		{
			ID:            "T1_trace_offload_stub",
			Category:      "path_symbol_tracing",
			ContextRaw:    packMultiFile,
			Prompt:        "Which file path and function builds the offload stub line `[<ref> <tool> <target>, <N> tok — head shown, fetch_context for all]`? Reply concisely with the exact path and function name.",
			ExpectedExact: []string{"internal/contextnotes/offload.go", "OffloadStub"},
		},
		{
			ID:            "T2_trace_wal_checkpoint",
			Category:      "path_symbol_tracing",
			ContextRaw:    packMultiFile,
			Prompt:        "Which file path and function formats the message `Waiting for DB readers (busy)` when `WALLastBusy == 1`? Reply concisely with the exact path and function name.",
			ExpectedExact: []string{"internal/dashboard/components/wal_ui.go", "walCheckpointDetail"},
		},
		{
			ID:            "T3_logic_format_token_count",
			Category:      "control_flow_reasoning",
			ContextRaw:    packMultiFile,
			Prompt:        "Look at `formatTokenCount` in the context. What exact strings does it return for n=999, n=2000, and n=9400? Reply in one line as: `999 -> X, 2000 -> Y, 9400 -> Z`.",
			ExpectedExact: []string{"999", "2k", "9.4k"},
		},
		{
			ID:            "T4_logic_move_stats",
			Category:      "control_flow_reasoning",
			ContextRaw:    packMultiFile,
			Prompt:        "Look at `moveStats` in the context. Under what two conditions do variable stats stay in the JSON body (causing `moveStats` to return nil) instead of moving into `_meta`?",
			ExpectedExact: []string{"debug", "KeyStableResponses"},
		},
		{
			ID:         "T5_symbol_native_json_route",
			Category:   "symbol_native_tool_call",
			ContextRaw: packMultiFile,
			Prompt:     `Return ONLY a valid JSON object (no markdown fences) identifying where OffloadStub lives and the default max revisions constant: {"file": "<path>", "symbol": "<fn>", "default_max_revisions": <int>}.`,
			ExpectedJSON: map[string]any{
				"file":                  "internal/contextnotes/offload.go",
				"symbol":                "OffloadStub",
				"default_max_revisions": float64(10),
			},
		},
		{
			ID:         "T6_symbol_native_code_edit",
			Category:   "symbol_native_code_edit",
			ContextRaw: packMultiFile,
			Prompt:     `Return ONLY a valid JSON object (no markdown fences) with keys "target_file" and "patched_code" showing an updated Go function for formatTokenCount that returns "0" when n <= 0 before the existing n < 1000 check.`,
			ExpectedJSON: map[string]any{
				"target_file": "internal/contextnotes/offload.go",
			},
			ExpectedExact: []string{"formatTokenCount", "n <= 0", "strconv.Itoa(n)"},
		},
	}

	modes := []struct {
		name     string
		alphabet Alphabet
		compress bool
	}{
		{"raw", AlphabetSectionMnemonic, false},
		{"section_mnemonic_full", AlphabetSectionMnemonic, true},
		{"circled_single_full", AlphabetCircledSingle, true},
		{"hybrid_full", AlphabetHybrid, true},
	}

	opts := DefaultMineOptions()
	var dataset []evalModePayload

	for _, m := range modes {
		cb := NewCodebook(m.alphabet)
		if m.compress {
			cb.AddPaths(sessionPaths, opts)
			cb.MineMacros(sessionDocs, opts)
		}
		legend := cb.Legend()
		sysPrompt := "You are a precise Go software engineering assistant analyzing ast-context-cache code."
		if m.compress && legend != "" {
			sysPrompt += "\nThe user context uses an append-only symbol codec to save tokens:\n" + legend +
				"You may reason and answer directly using the compressed symbols from the legend (do NOT manually expand symbols back to full strings; a deterministic decoder expands your output for the user)."
		}

		payload := evalModePayload{
			Mode:         m.name,
			Snapshot:     cb.Snapshot(),
			Legend:       legend,
			SystemPrompt: sysPrompt,
		}
		for _, task := range tasks {
			ctx := task.ContextRaw
			if m.compress {
				ctx = cb.Encode(ctx)
				require.Equal(t, task.ContextRaw, cb.Decode(ctx))
			}
			payload.Tasks = append(payload.Tasks, struct {
				ID           string         `json:"id"`
				Category     string         `json:"category"`
				Context      string         `json:"context"`
				Prompt       string         `json:"prompt"`
				ContextTok   int            `json:"context_tokens"`
				LegendTok    int            `json:"legend_tokens"`
				ExpectedAll  []string       `json:"expected_all,omitempty"`
				ExpectedAny  []string       `json:"expected_any,omitempty"`
				ExpectedJSON map[string]any `json:"expected_json,omitempty"`
			}{
				ID:           task.ID,
				Category:     task.Category,
				Context:      ctx,
				Prompt:       task.Prompt,
				ContextTok:   tokens.Count(ctx),
				LegendTok:    tokens.Count(legend),
				ExpectedAll:  task.ExpectedExact,
				ExpectedAny:  task.ExpectedAny,
				ExpectedJSON: task.ExpectedJSON,
			})
		}
		dataset = append(dataset, payload)
	}

	rawJSON, err := json.MarshalIndent(dataset, "", "  ")
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(outPath, rawJSON, 0o644))
	t.Logf("Wrote codec eval dataset (%d modes, %d tasks each) to %s", len(dataset), len(tasks), outPath)
}

func init() {
	_ = fmt.Sprintf
}
