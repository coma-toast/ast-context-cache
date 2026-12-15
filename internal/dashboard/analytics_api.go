package dashboard

import (
	"database/sql"
	"encoding/json"
	"math"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
)

// The Analytics tab reads tool calls over a time range: per-bucket health series, the
// same totals for the period before, and one row per tool. SQLite has no percentile
// function, so one indexed scan of the range feeds an aggregation in Go, and the result
// is cached briefly so a refresh or a second browser tab does not rescan the table.

const (
	// analyticsSlowThresholdMs flags a tool whose slowest 5% of calls take this long.
	analyticsSlowThresholdMs = 10_000
	// analyticsScanSlack widens the SQL lower bound. queries.timestamp is RFC3339 text
	// with whatever UTC offset the writer had, so text comparison can be off by up to a
	// day; rows are filtered exactly once parsed.
	analyticsScanSlack     = 24 * time.Hour
	analyticsSlowestLimit  = 10
	analyticsQueryMaxRunes = 160
	// tsTextLayout matches the text prefix of queries.timestamp.
	tsTextLayout   = "2006-01-02T15:04:05"
	legacyTSLayout = "2006-01-02 15:04:05"

	errKindNone    = 0
	errKindError   = 1
	errKindTimeout = 2

	// timeoutErrorClause recognises a timeout from the error text; there is no column for it.
	timeoutErrorClause = "(error LIKE '%timeout%' OR error LIKE '%timed out%' OR error LIKE '%deadline exceeded%')"

	selectAnalyticsRowsQuery = `SELECT timestamp, tool_name, COALESCE(duration_ms, 0), ` + tokensSavedCol + `,
	CASE WHEN COALESCE(error, '') = '' THEN 0 WHEN ` + timeoutErrorClause + ` THEN 2 ELSE 1 END
FROM queries WHERE timestamp >= ? AND ` + excludeWatcherFromToolStats
	selectAnalyticsSlowestQuery = `SELECT timestamp, COALESCE(duration_ms, 0), COALESCE(project_path, ''), COALESCE(session_id, ''),
	COALESCE(error, ''), COALESCE(substr(arguments, 1, 2000), '')
FROM queries WHERE timestamp >= ? AND tool_name = ?`
	analyticsSlowestOrderClause = " ORDER BY duration_ms DESC LIMIT ?"
)

// analyticsHistogramEdgesMs are the upper bounds of the latency spread bins; the last
// bin is everything at or above the final edge.
var analyticsHistogramEdgesMs = []float64{10, 100, 1_000, 10_000, 60_000}

type analyticsRange struct {
	key     string
	buckets int
	unit    string // "5min", "hour" or "day"
	ttl     time.Duration
}

var analyticsRanges = map[string]analyticsRange{
	"1h":  {key: "1h", buckets: 12, unit: "5min", ttl: 10 * time.Second},
	"24h": {key: "24h", buckets: 24, unit: "hour", ttl: 30 * time.Second},
	"7d":  {key: "7d", buckets: 7, unit: "day", ttl: 60 * time.Second},
	"30d": {key: "30d", buckets: 30, unit: "day", ttl: 60 * time.Second},
}

const defaultAnalyticsRange = "30d"

// AnalyticsTotals sums one period. Percentiles are nil when the period has no calls.
type AnalyticsTotals struct {
	Calls       int      `json:"calls"`
	TokensSaved int      `json:"tokens_saved"`
	Errors      int      `json:"errors"`
	Timeouts    int      `json:"timeouts"`
	P50Ms       *float64 `json:"p50_ms"`
	P95Ms       *float64 `json:"p95_ms"`
}

// AnalyticsBucket is one bar on the time axis. Empty buckets are present with zero
// counts so the axis is evenly spaced.
type AnalyticsBucket struct {
	Start string `json:"start"`
	AnalyticsTotals
}

// AnalyticsTool is one tool's row for the current period.
type AnalyticsTool struct {
	Name        string  `json:"tool_name"`
	Calls       int     `json:"calls"`
	PrevCalls   int     `json:"prev_calls"`
	AvgMs       float64 `json:"avg_ms"`
	P50Ms       float64 `json:"p50_ms"`
	P95Ms       float64 `json:"p95_ms"`
	MaxMs       float64 `json:"max_ms"`
	TotalMs     float64 `json:"total_ms"`
	PrevTotalMs float64 `json:"prev_total_ms"`
	Errors      int     `json:"errors"`
	Timeouts    int     `json:"timeouts"`
	TokensSaved int     `json:"tokens_saved"`
	Slow        bool    `json:"slow"`
	// Histogram counts calls per latency bin (see histogram_edges_ms).
	Histogram []int `json:"histogram"`
	// Trend is calls per bucket, aligned with series.
	Trend []int `json:"trend"`
}

// AnalyticsResponse is the body of GET /api/dashboard/analytics.
type AnalyticsResponse struct {
	Range            string            `json:"range"`
	BucketUnit       string            `json:"bucket_unit"`
	GeneratedAt      string            `json:"generated_at"`
	SlowThresholdMs  float64           `json:"slow_threshold_ms"`
	HistogramEdgesMs []float64         `json:"histogram_edges_ms"`
	Totals           AnalyticsTotals   `json:"totals"`
	Previous         AnalyticsTotals   `json:"previous"`
	Series           []AnalyticsBucket `json:"series"`
	Tools            []AnalyticsTool   `json:"tools"`
}

// AnalyticsSlowCall is one of a tool's slowest recent calls.
type AnalyticsSlowCall struct {
	Timestamp  string  `json:"timestamp"`
	DurationMs float64 `json:"duration_ms"`
	Project    string  `json:"project"`
	SessionID  string  `json:"session_id"`
	Error      string  `json:"error"`
	Query      string  `json:"query"`
}

func registerAnalyticsAPI(mux *http.ServeMux) {
	mux.HandleFunc("/api/dashboard/analytics", handleDashboardAnalyticsJSON)
	mux.HandleFunc("/api/dashboard/analytics/slowest", handleDashboardAnalyticsSlowestJSON)
}

type analyticsCacheEntry struct {
	expires time.Time
	body    *AnalyticsResponse
}

var (
	analyticsCacheMu sync.Mutex
	analyticsCache   = map[string]analyticsCacheEntry{}
	// analyticsNow is the clock; tests replace it.
	analyticsNow = time.Now
)

func resetAnalyticsCache() {
	analyticsCacheMu.Lock()
	analyticsCache = map[string]analyticsCacheEntry{}
	analyticsCacheMu.Unlock()
}

func parseAnalyticsRange(raw string) analyticsRange {
	if rg, ok := analyticsRanges[raw]; ok {
		return rg
	}
	return analyticsRanges[defaultAnalyticsRange]
}

func handleDashboardAnalyticsJSON(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	rg := parseAnalyticsRange(r.URL.Query().Get("range"))
	pid := r.URL.Query().Get("project_id")
	now := analyticsNow()
	if !usageDBReady() {
		json.NewEncoder(w).Encode(emptyAnalytics(rg, now))
		return
	}
	// The lock is held across the scan on purpose: concurrent requests for the same
	// data wait for one scan instead of each starting their own.
	analyticsCacheMu.Lock()
	defer analyticsCacheMu.Unlock()
	key := rg.key + "\x00" + pid
	if e, ok := analyticsCache[key]; ok && now.Before(e.expires) {
		json.NewEncoder(w).Encode(e.body)
		return
	}
	body, err := buildAnalytics(db.DB, rg, pid, now)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	for k, e := range analyticsCache {
		if !now.Before(e.expires) {
			delete(analyticsCache, k)
		}
	}
	analyticsCache[key] = analyticsCacheEntry{expires: now.Add(rg.ttl), body: body}
	json.NewEncoder(w).Encode(body)
}

func handleDashboardAnalyticsSlowestJSON(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	tool := strings.TrimSpace(r.URL.Query().Get("tool"))
	if tool == "" {
		w.WriteHeader(http.StatusBadRequest)
		json.NewEncoder(w).Encode(map[string]string{"error": "tool is required"})
		return
	}
	out := []AnalyticsSlowCall{}
	if !usageDBReady() {
		json.NewEncoder(w).Encode(out)
		return
	}
	rg := parseAnalyticsRange(r.URL.Query().Get("range"))
	pid := r.URL.Query().Get("project_id")
	starts, end := analyticsBucketStarts(rg, analyticsNow())
	// Over-fetch: the text lower bound is loose, so some rows fall outside the range.
	q := selectAnalyticsSlowestQuery
	args := []any{starts[0].Add(-analyticsScanSlack).Format(tsTextLayout), tool}
	if pid != "" {
		q += projectPathClause
		args = append(args, pid)
	}
	args = append(args, analyticsSlowestLimit*4)
	rows, err := db.DB.Query(q+analyticsSlowestOrderClause, args...)
	if err != nil {
		w.WriteHeader(http.StatusInternalServerError)
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
		return
	}
	defer rows.Close()
	for rows.Next() && len(out) < analyticsSlowestLimit {
		var c AnalyticsSlowCall
		var args string
		if err := rows.Scan(&c.Timestamp, &c.DurationMs, &c.Project, &c.SessionID, &c.Error, &args); err != nil {
			continue
		}
		ts, ok := parseQueryTimestamp(c.Timestamp)
		if !ok || ts.Before(starts[0]) || !ts.Before(end) {
			continue
		}
		c.Query = slowCallQuery(args)
		out = append(out, c)
	}
	json.NewEncoder(w).Encode(out)
}

// slowCallQuery pulls a short human-readable subject out of a call's JSON arguments.
func slowCallQuery(args string) string {
	var m map[string]any
	subject := ""
	if json.Unmarshal([]byte(args), &m) == nil {
		for _, k := range []string{"query", "symbol", "file", "path", "label", "ref"} {
			if s, ok := m[k].(string); ok && s != "" {
				subject = s
				break
			}
		}
	}
	r := []rune(subject)
	if len(r) > analyticsQueryMaxRunes {
		return string(r[:analyticsQueryMaxRunes]) + "…"
	}
	return subject
}

// analyticsBucketStarts returns the start of every bucket in the range, oldest first,
// and the end of the last one. The last bucket is the one containing now.
func analyticsBucketStarts(rg analyticsRange, now time.Time) ([]time.Time, time.Time) {
	now = now.Local()
	starts := make([]time.Time, rg.buckets)
	var end time.Time
	switch rg.unit {
	case "day":
		// Calendar days, so a daylight-saving change does not shift the boundaries.
		y, m, d := now.Date()
		for i := range starts {
			starts[i] = time.Date(y, m, d-(rg.buckets-1-i), 0, 0, 0, 0, now.Location())
		}
		end = time.Date(y, m, d+1, 0, 0, 0, 0, now.Location())
	default:
		step := time.Hour
		if rg.unit == "5min" {
			step = 5 * time.Minute
		}
		last := now.Truncate(step)
		for i := range starts {
			starts[i] = last.Add(-time.Duration(rg.buckets-1-i) * step)
		}
		end = last.Add(step)
	}
	return starts, end
}

// analyticsPrevStart is the start of the period of equal length just before the range.
func analyticsPrevStart(rg analyticsRange, starts []time.Time, end time.Time) time.Time {
	if rg.unit == "day" {
		y, m, d := starts[0].Date()
		return time.Date(y, m, d-rg.buckets, 0, 0, 0, 0, starts[0].Location())
	}
	return starts[0].Add(-end.Sub(starts[0]))
}

func parseQueryTimestamp(s string) (time.Time, bool) {
	if t, err := time.Parse(time.RFC3339, s); err == nil {
		return t, true
	}
	// Rows written by SQLite's datetime('now') are UTC with a space separator.
	if t, err := time.Parse(legacyTSLayout, s); err == nil {
		return t, true
	}
	return time.Time{}, false
}

func emptyAnalytics(rg analyticsRange, now time.Time) *AnalyticsResponse {
	starts, _ := analyticsBucketStarts(rg, now)
	series := make([]AnalyticsBucket, len(starts))
	for i, s := range starts {
		series[i].Start = s.Format(time.RFC3339)
	}
	return &AnalyticsResponse{
		Range:            rg.key,
		BucketUnit:       rg.unit,
		GeneratedAt:      now.Format(time.RFC3339),
		SlowThresholdMs:  analyticsSlowThresholdMs,
		HistogramEdgesMs: analyticsHistogramEdgesMs,
		Series:           series,
		Tools:            []AnalyticsTool{},
	}
}

// analyticsAcc accumulates one group of calls (a bucket, a period or a tool).
type analyticsAcc struct {
	calls, tokens, errors, timeouts int
	durations                       []float64
	sumMs                           float64
}

func (a *analyticsAcc) add(durMs float64, tokens, errKind int) {
	a.calls++
	a.tokens += tokens
	switch errKind {
	case errKindTimeout:
		a.timeouts++
	case errKindError:
		a.errors++
	}
	a.durations = append(a.durations, durMs)
	a.sumMs += durMs
}

// totals sorts the durations in place.
func (a *analyticsAcc) totals() AnalyticsTotals {
	t := AnalyticsTotals{Calls: a.calls, TokensSaved: a.tokens, Errors: a.errors, Timeouts: a.timeouts}
	if a.calls > 0 {
		sort.Float64s(a.durations)
		p50, p95 := percentile(a.durations, 0.50), percentile(a.durations, 0.95)
		t.P50Ms, t.P95Ms = &p50, &p95
	}
	return t
}

// percentile uses the nearest-rank method on a sorted slice.
func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	rank := int(math.Ceil(p*float64(len(sorted)))) - 1
	if rank < 0 {
		rank = 0
	}
	return sorted[rank]
}

type analyticsToolAcc struct {
	analyticsAcc
	prevCalls   int
	prevTotalMs float64
	trend       []int
}

func buildAnalytics(conn *sql.DB, rg analyticsRange, pid string, now time.Time) (*AnalyticsResponse, error) {
	starts, end := analyticsBucketStarts(rg, now)
	prevStart := analyticsPrevStart(rg, starts, end)
	q := selectAnalyticsRowsQuery
	args := []any{prevStart.Add(-analyticsScanSlack).Format(tsTextLayout)}
	if pid != "" {
		q += projectPathClause
		args = append(args, pid)
	}
	rows, err := conn.Query(q, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	buckets := make([]analyticsAcc, len(starts))
	var cur, prev analyticsAcc
	tools := map[string]*analyticsToolAcc{}
	toolAcc := func(name string) *analyticsToolAcc {
		t := tools[name]
		if t == nil {
			t = &analyticsToolAcc{trend: make([]int, len(starts))}
			tools[name] = t
		}
		return t
	}
	for rows.Next() {
		var tsText, tool string
		var durMs float64
		var tokens, errKind int
		if err := rows.Scan(&tsText, &tool, &durMs, &tokens, &errKind); err != nil {
			continue
		}
		ts, ok := parseQueryTimestamp(tsText)
		if !ok || ts.Before(prevStart) || !ts.Before(end) {
			continue
		}
		if ts.Before(starts[0]) {
			prev.add(durMs, tokens, errKind)
			// A tool seen only in the previous period is dropped below: it has no
			// current row to compare against.
			t := toolAcc(tool)
			t.prevCalls++
			t.prevTotalMs += durMs
			continue
		}
		// First bucket whose start is after ts, minus one.
		i := sort.Search(len(starts), func(i int) bool { return starts[i].After(ts) }) - 1
		buckets[i].add(durMs, tokens, errKind)
		cur.add(durMs, tokens, errKind)
		t := toolAcc(tool)
		t.add(durMs, tokens, errKind)
		t.trend[i]++
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	out := emptyAnalytics(rg, now)
	out.Totals, out.Previous = cur.totals(), prev.totals()
	for i := range buckets {
		out.Series[i].AnalyticsTotals = buckets[i].totals()
	}
	for name, t := range tools {
		if t.calls == 0 {
			continue
		}
		sort.Float64s(t.durations)
		row := AnalyticsTool{
			Name:        name,
			Calls:       t.calls,
			PrevCalls:   t.prevCalls,
			AvgMs:       t.sumMs / float64(t.calls),
			P50Ms:       percentile(t.durations, 0.50),
			P95Ms:       percentile(t.durations, 0.95),
			MaxMs:       t.durations[len(t.durations)-1],
			TotalMs:     t.sumMs,
			PrevTotalMs: t.prevTotalMs,
			Errors:      t.errors,
			Timeouts:    t.timeouts,
			TokensSaved: t.tokens,
			Histogram:   make([]int, len(analyticsHistogramEdgesMs)+1),
			Trend:       t.trend,
		}
		row.Slow = row.P95Ms >= analyticsSlowThresholdMs
		for _, d := range t.durations {
			row.Histogram[sort.SearchFloat64s(analyticsHistogramEdgesMs, math.Nextafter(d, math.Inf(1)))]++
		}
		out.Tools = append(out.Tools, row)
	}
	sort.Slice(out.Tools, func(i, j int) bool {
		if out.Tools[i].TotalMs != out.Tools[j].TotalMs {
			return out.Tools[i].TotalMs > out.Tools[j].TotalMs
		}
		return out.Tools[i].Name < out.Tools[j].Name
	})
	return out, nil
}
