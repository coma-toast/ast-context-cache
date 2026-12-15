package mcp

import (
	stdctx "context"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/coma-toast/dragonfly/internal/codescripts"
	"github.com/coma-toast/dragonfly/internal/context"
	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/docs"
	"github.com/coma-toast/dragonfly/internal/embedqueue"
	"github.com/coma-toast/dragonfly/internal/flags"
	"github.com/coma-toast/dragonfly/internal/handoff"
	"github.com/coma-toast/dragonfly/internal/hubclient"
	"github.com/coma-toast/dragonfly/internal/memory"
	"github.com/coma-toast/dragonfly/internal/projectlinks"
	"github.com/coma-toast/dragonfly/internal/render"
	"github.com/coma-toast/dragonfly/internal/search"
	"github.com/coma-toast/dragonfly/internal/trail"
)

const (
	selectSymbolLinesQuery = "SELECT COALESCE(start_line,0), COALESCE(end_line,0) FROM symbols WHERE name = ? AND file = ? AND project_path = ? LIMIT 1"
	// retrieveConservativeBaselineKey carries the conservative baseline beside the result
	// to the query log; it is never serialized into the tool response.
	retrieveConservativeBaselineKey = "conservative_baseline"
	// retrieveTimingsKey and retrieveViewKey carry the call's timings and its full chunks beside
	// the result to handleToolCall, which places the timings (_meta or body) and renders the
	// chunks; neither is serialized as is.
	retrieveTimingsKey = "timings"
	retrieveViewKey    = "view"
	// maxRetrieveBudgetMisses ends budgetChunks after this many consecutive chunks over budget.
	maxRetrieveBudgetMisses = 5
)

type RetrieveResult struct {
	Query           string             `json:"query"`
	Context         string             `json:"context"`
	Chunks          []RetrieveChunk    `json:"chunks"`
	Stats           RetrieveStats      `json:"stats"`
	CodeScriptHints []codescripts.Hint `json:"code_script_hints,omitempty"`
	// Handoff carries the session's handoff tree annotations (OP-9, SP-6); never cached.
	Handoff map[string]any `json:"handoff,omitempty"`
	// Withheld counts code hits held back by the relevance floor and chunks the token budget
	// skipped; NoMatch is set when the top code hit was too weak (no code chunks); Collapsed
	// lists the test, mock and duplicate code hits folded away.
	Withheld  *context.Withheld `json:"withheld,omitempty"`
	NoMatch   *render.NoMatch   `json:"no_match,omitempty"`
	Collapsed []render.Collapse `json:"collapsed,omitempty"`
}

type RetrieveChunk struct {
	Type          string  `json:"type"`
	Name          string  `json:"name"`
	QualifiedName string  `json:"qualified_name,omitempty"` // Class.method for a member
	Kind          string  `json:"kind"`
	File          string  `json:"file"`
	StartLine     int     `json:"start_line,omitempty"`
	EndLine       int     `json:"end_line,omitempty"`
	Score         float64 `json:"score"`
	Source        string  `json:"source"`
	// Content is cleared unless include_chunks is true; the assembled context carries it.
	Content string `json:"content,omitempty"`
	// ParentExplored marks a code chunk the session's handoff parent was already returned (OP-10).
	ParentExplored bool `json:"parent_explored,omitempty"`

	// absFile locates a code chunk's symbol for dedup logging and baselines; File is
	// project-relative for display. mode is the mode it was packed in.
	absFile string
	mode    string
}

type RetrieveStats struct {
	CodeResults int `json:"code_results"`
	DocResults  int `json:"doc_results"`
	TotalTokens int `json:"total_tokens"`
	// Pipeline observability (hybrid search + assembly)
	BM25Candidates       int `json:"bm25_candidates,omitempty"`
	VectorCandidates     int `json:"vector_candidates,omitempty"`
	HybridAfterFuse      int `json:"hybrid_after_fuse,omitempty"`
	AfterDedup           int `json:"after_dedup,omitempty"`
	ChunksInBudget       int `json:"chunks_in_budget,omitempty"`
	TokensEstAllChunks   int `json:"tokens_est_all_chunks,omitempty"`
	SymbolBaselineTokens int `json:"symbol_baseline_tokens,omitempty"`
	DedupTokensSaved     int `json:"dedup_tokens_saved,omitempty"`
	DedupedCount         int `json:"deduped,omitempty"`
	TokensSaved          int `json:"tokens_saved,omitempty"`
	SavingsVsCandidates  int `json:"savings_vs_candidates,omitempty"`
	BudgetTokensSaved    int `json:"budget_tokens_saved,omitempty"`
	MemoryTokens         int `json:"memory_tokens,omitempty"`
	MemoryLines          int `json:"memory_lines,omitempty"`
}

// retrieveTimings are a retrieve call's stage timings. They vary run to run, so with
// feature_stable_responses they go to _meta, and to the body as "timings" only with debug=true.
type retrieveTimings struct {
	SearchTimeMs   float64 `json:"search_time_ms"`
	CodeRetrieveMs float64 `json:"code_retrieve_ms,omitempty"`
	DocsRetrieveMs float64 `json:"docs_retrieve_ms,omitempty"`
	DedupBudgetMs  float64 `json:"dedup_budget_ms,omitempty"`
}

// retrieveView is what rendering a retrieve result needs beyond its body: the delivered chunks
// with their content, and the memory preamble and format the context was assembled from, so a
// head of the first n chunks can be reassembled.
type retrieveView struct {
	chunks           []RetrieveChunk
	preamble, format string
}

// context is the assembled context for the first n chunks.
func (v *retrieveView) context(n int) string {
	return v.preamble + assembleContext(v.chunks[:n], v.format)
}

type codeRetrieveMeta struct {
	dedupCount     int
	dedupTokens    int
	symbolBaseline int
	// hits are the trail refs of every code candidate, before session dedup.
	hits []string
	// withheld, noMatch and collapsed are the precision pass's outcome for the code part.
	withheld  context.Withheld
	noMatch   *render.NoMatch
	collapsed []render.Collapse
}

// HandleRetrieve answers a retrieve call with {"result": json.RawMessage} on success, or
// {"error"}. It records the search in the session's trail and annotates it for a handoff tree.
func HandleRetrieve(args map[string]interface{}, projectPath string) map[string]interface{} {
	query, _ := args["query"].(string)
	if query == "" {
		return map[string]interface{}{"error": "query is required"}
	}

	limit := 10
	if l, ok := args["limit"].(float64); ok && l > 0 {
		limit = int(l)
	}

	tokenBudget := 4000
	if tb, ok := args["token_budget"].(float64); ok && tb > 0 {
		tokenBudget = int(tb)
	}

	includeDocs := true
	if id, ok := args["include_docs"].(bool); ok {
		includeDocs = id
	}

	includeSource := false
	if is, ok := args["include_source"].(bool); ok {
		includeSource = is
	}
	includeChunks, _ := args["include_chunks"].(bool)

	format := "markdown"
	if f, ok := args["format"].(string); ok {
		format = f
	}
	mode := "skeleton"
	if m, ok := args["mode"].(string); ok && m != "" {
		mode = m
	}
	if mode == "edit" {
		return map[string]interface{}{"error": "retrieve does not support mode=edit; use get_context_capsule or get_file_context with mode=edit"}
	}
	sessionID, _ := args["session_id"].(string)
	includeMemory := false
	if im, ok := args["include_memory"].(bool); ok {
		includeMemory = im
	}
	memoryPreamble := ""
	memoryTokens := 0
	memoryLines := 0
	if includeMemory {
		memBudget := tokenBudget / 5
		if memBudget < 200 {
			memBudget = 200
		}
		var memText string
		var memTokens, memLines int
		if hc := GetHubClient(); hc != nil {
			if formatted, lines, tokensUsed, err := hc.RecallMemory(stdctx.Background(), query, sessionID, projectPath, memBudget); err == nil {
				memText = formatted
				memTokens = tokensUsed
				memLines = lines
			}
		} else if memRes, err := memory.Recall(memory.RecallInput{
			Query: query, SessionID: sessionID, ProjectPath: projectPath,
			TokenBudget: memBudget, IncludeRepoSiblings: true,
		}, GetEmbedder()); err == nil {
			memText = memRes.Formatted
			if memText == "" && len(memRes.Lines) > 0 {
				var lines []string
				for _, l := range memRes.Lines {
					if l.Line != "" {
						lines = append(lines, "- "+l.Line)
					}
				}
				memText = strings.Join(lines, "\n")
			}
			memTokens = memRes.TokensUsed
			memLines = len(memRes.Lines)
		}
		if memText != "" {
			memoryPreamble = "## Agent memory\n" + memText + "\n\n"
			memoryTokens = memTokens
			memoryLines = memLines
			tokenBudget -= memoryTokens
			if tokenBudget < 800 {
				tokenBudget = 800
			}
		}
	}

	filters := search.ParseSearchFilters(args)
	tStart := time.Now()

	tCode := time.Now()
	codeChunks, codeCount, hybridMetrics, codeMeta, hintRows := retrieveCode(query, projectPath, limit, includeSource, mode, sessionID, filters, context.ParsePrecisionArgs(args))
	codeMs := float64(time.Since(tCode).Milliseconds())

	var docChunks []RetrieveChunk
	docCount := 0
	var docsMs float64
	if includeDocs {
		tDocs := time.Now()
		if hc := GetHubClient(); hc != nil {
			docChunks, docCount = retrieveDocsFromHub(hc, query, limit/2)
		} else {
			docChunks, docCount = retrieveDocs(query, limit/2)
		}
		docsMs = float64(time.Since(tDocs).Milliseconds())
	}

	chunks := append(codeChunks, docChunks...)

	tDedup := time.Now()
	chunks = rankAndDedup(chunks)
	afterDedup := len(chunks)
	tokensEstAll := 0
	for _, c := range chunks {
		tokensEstAll += db.EstimateTokens(c.Content)
	}
	chunks, totalTokens, budgetWithheld := budgetChunks(chunks, tokenBudget)
	dedupBudgetMs := float64(time.Since(tDedup).Milliseconds())
	markDeliveredCode(sessionID, projectPath, chunks)
	symbolBaseline := baselineForChunks(chunks, projectPath)
	budgetSaved := tokensEstAll - totalTokens
	if budgetSaved < 0 {
		budgetSaved = 0
	}
	savings := context.ComputeSavings(totalTokens, symbolBaseline, 0, codeMeta.dedupTokens)
	savings.ConservativeBaseline = conservativeBaselineForChunks(chunks)
	savings.DedupedCount = codeMeta.dedupCount
	savings.Mode = mode

	result := RetrieveResult{
		Query:  query,
		Chunks: chunks,
		Stats: RetrieveStats{
			CodeResults:          codeCount,
			DocResults:           docCount,
			TotalTokens:          totalTokens,
			BM25Candidates:       hybridMetrics.BM25Candidates,
			VectorCandidates:     hybridMetrics.VectorCandidates,
			HybridAfterFuse:      hybridMetrics.HybridAfterFuse,
			AfterDedup:           afterDedup,
			ChunksInBudget:       len(chunks),
			TokensEstAllChunks:   tokensEstAll,
			SymbolBaselineTokens: symbolBaseline,
			DedupTokensSaved:     codeMeta.dedupTokens,
			DedupedCount:         codeMeta.dedupCount,
			TokensSaved:          savings.TokensSaved,
			SavingsVsCandidates:  budgetSaved,
			BudgetTokensSaved:    budgetSaved,
			MemoryTokens:         memoryTokens,
			MemoryLines:          memoryLines,
		},
	}

	withheld := codeMeta.withheld
	withheld.Add(budgetWithheld)
	if withheld.Count > 0 {
		result.Withheld = &withheld
	}
	result.NoMatch, result.Collapsed = codeMeta.noMatch, codeMeta.collapsed
	result.Context = memoryPreamble + assembleContext(chunks, format)
	if memoryTokens > 0 {
		result.Stats.TotalTokens += memoryTokens
	}
	result.CodeScriptHints = codescripts.MatchHints("retrieve", query, projectPath, hintRows)

	entry := trail.Entry{
		Tool: "retrieve", Query: query, FiltersKey: filters.NormalizedKey(projectPath), Mode: mode, ProjectPath: projectPath,
		HitCount: codeCount + docCount, ZeroHit: codeCount+docCount == 0,
		TopHits: codeMeta.hits[:min(len(codeMeta.hits), trail.MaxTopHits)], CandidateHits: codeMeta.hits,
	}
	recordSearch(sessionID, entry)
	result.Handoff = annotateChunks(sessionID, entry, result.Chunks)
	view := &retrieveView{chunks: result.Chunks, preamble: memoryPreamble, format: format}
	if !includeChunks {
		result.Chunks = make([]RetrieveChunk, len(view.chunks))
		for i, c := range view.chunks {
			c.Content = ""
			result.Chunks[i] = c
		}
	}
	timings := retrieveTimings{SearchTimeMs: float64(time.Since(tStart).Milliseconds()), CodeRetrieveMs: codeMs, DocsRetrieveMs: docsMs, DedupBudgetMs: dedupBudgetMs}
	resultJSON, _ := json.Marshal(result)
	// conservative_baseline is for the query log only; it is not part of the response body.
	return map[string]interface{}{
		"result": json.RawMessage(resultJSON), retrieveConservativeBaselineKey: savings.ConservativeBaseline,
		retrieveTimingsKey: timings, retrieveViewKey: view,
	}
}

// annotateChunks annotates a retrieve search for a handoff tree session, marking the code chunks
// its parent already explored; outside a tree it builds nothing.
func annotateChunks(sessionID string, e trail.Entry, chunks []RetrieveChunk) map[string]any {
	svc := treeService(sessionID, e)
	if svc == nil {
		return nil
	}
	keyed := make([]map[string]any, 0, len(chunks))
	idx := make([]int, 0, len(chunks))
	for i, c := range chunks {
		if c.Type != "code" {
			continue
		}
		keyed = append(keyed, map[string]any{"file": c.File, "name": c.Name, "start_line": c.StartLine})
		idx = append(idx, i)
	}
	ann := svc.Annotate(handoff.SessionID(sessionID), handoff.SearchEventFor(e), keyed)
	for j, k := range keyed {
		if explored, _ := k["parent_explored"].(bool); explored {
			chunks[idx[j]].ParentExplored = true
		}
	}
	return ann
}

// retrieveCode ranks code chunks for query after the precision pass, skipping symbols
// already returned to sessionID in a mode at least as rich and duplicates within the list. It
// records nothing: HandleRetrieve marks only the chunks that survive the token budget as
// returned.
func retrieveCode(query, projectPath string, limit int, includeSource bool, mode, sessionID string, filters *search.SearchFilters, precArgs context.PrecisionArgs) ([]RetrieveChunk, int, *search.HybridSearchMetrics, codeRetrieveMeta, []map[string]interface{}) {
	stage := "retrieve:bm25"
	if emb != nil {
		embedqueue.EnsureProjectEmbeddings(projectPath)
		stage = "retrieve:hybrid"
	}
	results, metrics, _ := context.RankedHybrid(context.CandidateQuery{Stage: stage, Query: query, ProjectPath: projectPath, Limit: limit * 2, Filters: filters}, emb)
	if len(results) > limit {
		results = results[:limit]
	}
	meta := codeRetrieveMeta{}
	// Resolve every candidate's lines first: the trail covers them all, before the floor and dedup.
	for _, r := range results {
		name, _ := r.Data["name"].(string)
		file, _ := r.Data["file"].(string)
		if file == "" || name == "" {
			continue
		}
		// Use the hit's own lines: a bare-name lookup can't tell same-named
		// methods of different classes apart.
		if startLine, _ := r.Data["start_line"].(int); startLine == 0 {
			var endLine int
			if indexDB, err := db.IndexReader(); err == nil {
				indexDB.QueryRow(selectSymbolLinesQuery, name, file, projectlinks.OwningProject(file, projectPath)).Scan(&startLine, &endLine)
			}
			r.Data["start_line"], r.Data["end_line"] = startLine, endLine
		}
		startLine, _ := r.Data["start_line"].(int)
		meta.hits = append(meta.hits, trail.HitRef(db.RelPath(file, projectPath), name, startLine))
	}
	fileCache := map[string][]string{}
	prec := context.ApplyPrecision(results, query, projectPath, precArgs, false)
	meta.withheld = context.EstimateWithheld(prec.Withheld, projectPath, fileCache)
	meta.noMatch, meta.collapsed = prec.NoMatch, prec.Collapsed
	hintRows := make([]map[string]interface{}, 0, len(prec.Kept))
	for _, r := range prec.Kept {
		file, _ := r.Data["file"].(string)
		hintRows = append(hintRows, map[string]interface{}{
			"name": r.Data["name"],
			"kind": r.Data["kind"],
			"file": db.RelPath(file, projectPath),
		})
	}
	returned := context.ReturnedModes(sessionID)
	v2 := flags.Enabled(flags.KeyModeV2)
	var chunks []RetrieveChunk
	fullCount := 0
	maxScore := 0.0
	if len(prec.Kept) > 0 {
		maxScore = prec.Kept[0].Score
	}
	for _, r := range prec.Kept {
		name, _ := r.Data["name"].(string)
		kind, _ := r.Data["kind"].(string)
		file, _ := r.Data["file"].(string)
		if file == "" || name == "" {
			continue
		}
		owner := projectlinks.OwningProject(file, projectPath)
		qualified, _ := r.Data["qualified_name"].(string)
		startLine, _ := r.Data["start_line"].(int)
		endLine, _ := r.Data["end_line"].(int)
		effective := retrieveMode(mode, includeSource, v2, len(chunks), r.Score, maxScore, fullCount)
		key := context.SymbolDedupKey(file, name, startLine)
		if context.DedupCovers(returned, key, effective) {
			meta.dedupCount++
			meta.dedupTokens += context.WouldSendTokens(file, name, owner, effective, startLine, endLine, 0, 0, 0, fileCache)
			continue
		}
		content := context.SymbolContentForRetrieve(file, name, owner, startLine, endLine, false, effective, 0, 0, 0, fileCache)
		if content == "" {
			continue
		}
		if effective == "full" {
			fullCount++
		}
		returned[key] = effective
		chunks = append(chunks, RetrieveChunk{
			Type:          "code",
			Name:          name,
			QualifiedName: qualified,
			Kind:          kind,
			File:          db.RelPath(file, projectPath),
			StartLine:     startLine,
			Score:         r.Score,
			Source:        "code",
			Content:       content,
			EndLine:       endLine,
			absFile:       file,
			mode:          effective,
		})
	}
	return chunks, len(results), metrics, meta, hintRows
}

// retrieveMode is the mode a code chunk is packed in: full with include_source or mode=full;
// for auto, by delivered rank (feature_mode_v2) or score ratio; skeleton otherwise.
func retrieveMode(mode string, includeSource, v2 bool, rank int, score, maxScore float64, fullCount int) string {
	switch {
	case includeSource || mode == "full":
		return "full"
	case mode == "auto" && v2:
		return context.EffectiveModeV2(mode, rank)
	case mode == "auto" && context.EffectiveMode(mode, score, maxScore, fullCount) == "full":
		return "full"
	default:
		return "skeleton"
	}
}

// markDeliveredCode records the code chunks actually sent as returned to sessionID, each in
// the mode it was packed in. Chunks cut by the token budget were never seen, so they stay
// eligible next call.
func markDeliveredCode(sessionID, projectPath string, chunks []RetrieveChunk) {
	var delivered []context.ReturnedSymbol
	for _, c := range chunks {
		if c.Type != "code" || c.absFile == "" {
			continue
		}
		delivered = append(delivered, context.ReturnedSymbol{File: c.absFile, Name: c.Name, ProjectPath: projectPath, StartLine: c.StartLine, Mode: c.mode, Tokens: db.EstimateTokens(c.Content)})
	}
	context.MarkReturned(sessionID, delivered...)
}

func baselineForChunks(chunks []RetrieveChunk, projectPath string) int {
	fileCache := map[string][]string{}
	total := 0
	for _, c := range chunks {
		if c.Type == "doc" {
			total += db.EstimateTokens(c.Content)
			continue
		}
		owner := projectlinks.OwningProject(c.absFile, projectPath)
		total += context.FullSourceTokens(c.absFile, c.Name, owner, c.StartLine, c.EndLine, fileCache)
	}
	return total
}

// conservativeBaselineForChunks is the TL-3 baseline: code chunks widened by 20 lines and
// merged per file, plus doc chunks as returned.
func conservativeBaselineForChunks(chunks []RetrieveChunk) int {
	var spans []context.LineSpan
	total := 0
	for _, c := range chunks {
		if c.Type == "doc" {
			total += db.EstimateTokens(c.Content)
			continue
		}
		spans = append(spans, context.LineSpan{File: c.absFile, Start: c.StartLine, End: c.EndLine})
	}
	return total + context.ConservativeBaselineTokens(spans, map[string][]string{})
}

func retrieveDocs(query string, limit int) ([]RetrieveChunk, int) {
	scored, err := docs.SearchDocsHybrid(query, limit, docs.Embedder())
	if err != nil || len(scored) == 0 {
		entries, err2 := docs.SearchDocs(query, limit)
		if err2 != nil {
			return nil, 0
		}
		scored = make([]docs.ScoredDoc, len(entries))
		for i, e := range entries {
			scored[i] = docs.ScoredDoc{Entry: e, Score: 0.5}
		}
	}
	var chunks []RetrieveChunk
	for _, s := range scored {
		score := s.Score
		if score <= 0 {
			score = 0.5
		}
		chunks = append(chunks, RetrieveChunk{
			Type:    "doc",
			Name:    s.Entry.Title,
			Kind:    "documentation",
			File:    s.Entry.Path,
			Score:   score,
			Source:  "docs",
			Content: s.Entry.Content,
		})
	}
	return chunks, len(chunks)
}

func retrieveDocsFromHub(hc *hubclient.Client, query string, limit int) ([]RetrieveChunk, int) {
	hits, err := hc.SearchDocs(stdctx.Background(), query, limit)
	if err != nil {
		return nil, 0
	}
	chunks := make([]RetrieveChunk, 0, len(hits))
	for _, h := range hits {
		chunks = append(chunks, RetrieveChunk{
			Type:    "doc",
			Name:    h.Title,
			Kind:    "documentation",
			File:    h.Path,
			Score:   h.Score,
			Source:  "doc",
			Content: h.Content,
		})
	}
	return chunks, len(chunks)
}

func rankAndDedup(chunks []RetrieveChunk) []RetrieveChunk {
	seen := map[string]bool{}
	var unique []RetrieveChunk

	for _, c := range chunks {
		// StartLine tells same-named methods of different classes in one file apart.
		key := c.Type + "|" + c.File + "|" + c.Name + "|" + strconv.Itoa(c.StartLine)
		if seen[key] {
			continue
		}
		seen[key] = true
		unique = append(unique, c)
	}

	sort.SliceStable(unique, func(i, j int) bool {
		a, b := unique[i], unique[j]
		if a.Score != b.Score {
			return a.Score > b.Score
		}
		if a.Type != b.Type {
			return a.Type < b.Type
		}
		if a.File != b.File {
			return a.File < b.File
		}
		if a.StartLine != b.StartLine {
			return a.StartLine < b.StartLine
		}
		return a.Name < b.Name
	})

	return unique
}

// budgetChunks keeps chunks in order while they fit budget. A chunk that does not fit is
// skipped (a later, smaller one may), and after five consecutive misses the rest are skipped;
// every skipped chunk is counted in the returned withheld with its token estimate.
func budgetChunks(chunks []RetrieveChunk, budget int) ([]RetrieveChunk, int, context.Withheld) {
	var result []RetrieveChunk
	var withheld context.Withheld
	totalTokens, misses := 0, 0
	for _, c := range chunks {
		tokens := db.EstimateTokens(c.Content)
		if misses >= maxRetrieveBudgetMisses || totalTokens+tokens > budget {
			misses++
			withheld.Add(context.Withheld{Count: 1, Tokens: tokens})
			continue
		}
		misses = 0
		totalTokens += tokens
		result = append(result, c)
	}
	return result, totalTokens, withheld
}

func assembleContext(chunks []RetrieveChunk, format string) string {
	if len(chunks) == 0 {
		return "No relevant context found."
	}

	var sb strings.Builder

	switch format {
	case "markdown":
		sb.WriteString("# Retrieved Context\n\n")
		for i, c := range chunks {
			sb.WriteString(fmt.Sprintf("## %d. %s (%s)\n\n", i+1, c.Name, c.Type))
			if c.Type == "code" {
				sb.WriteString(fmt.Sprintf("**File:** `%s` | **Kind:** `%s` | **Score:** %.3f\n\n", c.File, c.Kind, c.Score))
				sb.WriteString(fmt.Sprintf("```%s\n%s\n```\n\n", render.LangFromExt(c.File), c.Content))
			} else {
				sb.WriteString(fmt.Sprintf("**Source:** Documentation | **Score:** %.3f\n\n", c.Score))
				sb.WriteString(c.Content + "\n\n")
			}
		}
	case "xml":
		sb.WriteString("<context>\n")
		for _, c := range chunks {
			sb.WriteString(fmt.Sprintf("  <chunk type=\"%s\" name=\"%s\" file=\"%s\" score=\"%.3f\">\n", c.Type, escapeXML(c.Name), escapeXML(c.File), c.Score))
			sb.WriteString(fmt.Sprintf("    <![CDATA[%s]]>\n", c.Content))
			sb.WriteString("  </chunk>\n")
		}
		sb.WriteString("</context>\n")
	case "json":
		data, _ := json.MarshalIndent(chunks, "", "  ")
		sb.Write(data)
	default:
		for _, c := range chunks {
			sb.WriteString(fmt.Sprintf("[%s] %s (%s)\n%s\n---\n", c.Type, c.Name, c.File, c.Content))
		}
	}

	return sb.String()
}

func escapeXML(s string) string {
	s = strings.ReplaceAll(s, "&", "&amp;")
	s = strings.ReplaceAll(s, "<", "&lt;")
	s = strings.ReplaceAll(s, ">", "&gt;")
	s = strings.ReplaceAll(s, "\"", "&quot;")
	return s
}
