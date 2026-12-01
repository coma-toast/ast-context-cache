package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
)

const insertAnalyticsRow = `INSERT INTO queries (timestamp, tool_name, session_id, project_path, tokens_saved, duration_ms, error, arguments)
	VALUES (?, ?, 'sess-a', ?, ?, ?, ?, ?)`

type analyticsRow struct {
	at      time.Time
	tool    string
	project string
	saved   int
	ms      float64
	errText string
	args    string
}

// analyticsFixture pins the clock to noon local time so day buckets are stable.
func analyticsFixture(t *testing.T, rows func(now time.Time) []analyticsRow) time.Time {
	t.Helper()
	testEmbedDB(t)
	resetAnalyticsCache()
	y, m, d := time.Now().Date()
	now := time.Date(y, m, d, 12, 0, 0, 0, time.Local)
	orig := analyticsNow
	analyticsNow = func() time.Time { return now }
	t.Cleanup(func() { analyticsNow = orig; resetAnalyticsCache() })
	if rows == nil {
		return now
	}
	for _, r := range rows(now) {
		project := r.project
		if project == "" {
			project = "/proj-a"
		}
		_, err := db.DB.Exec(insertAnalyticsRow, r.at.Format(time.RFC3339), r.tool, project, r.saved, r.ms, r.errText, r.args)
		require.NoError(t, err)
	}
	return now
}

func getAnalytics(t *testing.T, query string) AnalyticsResponse {
	t.Helper()
	rec := httptest.NewRecorder()
	handleDashboardAnalyticsJSON(rec, httptest.NewRequest(http.MethodGet, "/api/dashboard/analytics"+query, nil))
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	var out AnalyticsResponse
	require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
	return out
}

func TestAnalyticsEmptyRangeIsZeroFilled(t *testing.T) {
	analyticsFixture(t, nil)
	tests := []struct {
		rng     string
		buckets int
		unit    string
	}{
		{"1h", 12, "5min"},
		{"24h", 24, "hour"},
		{"7d", 7, "day"},
		{"30d", 30, "day"},
		{"bogus", 30, "day"},
	}
	for _, tt := range tests {
		t.Run(tt.rng, func(t *testing.T) {
			out := getAnalytics(t, "?range="+tt.rng)
			assert.Len(t, out.Series, tt.buckets)
			assert.Equal(t, tt.unit, out.BucketUnit)
			assert.Equal(t, 0, out.Totals.Calls)
			assert.Nil(t, out.Totals.P50Ms, "no calls means no percentile, not zero")
			assert.Nil(t, out.Series[0].P95Ms)
			assert.NotNil(t, out.Tools, "tools must encode as [] not null")
			assert.Empty(t, out.Tools)
		})
	}
}

func TestAnalyticsBucketsTotalsAndPreviousPeriod(t *testing.T) {
	day := 24 * time.Hour
	analyticsFixture(t, func(now time.Time) []analyticsRow {
		return []analyticsRow{
			// Today: three capsule calls and one error.
			{at: now.Add(-1 * time.Hour), tool: "get_context_capsule", saved: 100, ms: 10},
			{at: now.Add(-2 * time.Hour), tool: "get_context_capsule", saved: 200, ms: 20},
			{at: now.Add(-3 * time.Hour), tool: "get_context_capsule", saved: 300, ms: 4000, errText: "embed query: boom"},
			// Three days ago: a slow search that timed out; store_context savings are not counted.
			{at: now.Add(-3 * day), tool: "search_semantic", saved: 50, ms: 30_000, errText: "context deadline exceeded"},
			{at: now.Add(-3 * day), tool: "store_context", saved: 9000, ms: 5},
			// The file watcher is not an MCP call.
			{at: now.Add(-1 * time.Hour), tool: "file_watcher", ms: 1},
			// Previous period (8 to 14 days ago).
			{at: now.Add(-9 * day), tool: "get_context_capsule", saved: 70, ms: 7},
			{at: now.Add(-10 * day), tool: "recall_memory", ms: 3},
			// Older than both periods.
			{at: now.Add(-20 * day), tool: "get_context_capsule", saved: 1, ms: 1},
		}
	})

	out := getAnalytics(t, "?range=7d")
	require.Len(t, out.Series, 7)
	assert.Equal(t, 5, out.Totals.Calls)
	assert.Equal(t, 650, out.Totals.TokensSaved)
	assert.Equal(t, 1, out.Totals.Errors)
	assert.Equal(t, 1, out.Totals.Timeouts)
	require.NotNil(t, out.Totals.P50Ms)
	assert.Equal(t, 20.0, *out.Totals.P50Ms)
	assert.Equal(t, 30_000.0, *out.Totals.P95Ms)

	assert.Equal(t, 2, out.Previous.Calls)
	assert.Equal(t, 70, out.Previous.TokensSaved)

	today, threeDaysAgo, quiet := out.Series[6], out.Series[3], out.Series[5]
	assert.Equal(t, 3, today.Calls)
	assert.Equal(t, 1, today.Errors)
	assert.Equal(t, 2, threeDaysAgo.Calls)
	assert.Equal(t, 1, threeDaysAgo.Timeouts)
	assert.Equal(t, 0, quiet.Calls, "a day with no calls is still on the axis")
	assert.Nil(t, quiet.P50Ms)

	byName := map[string]AnalyticsTool{}
	for _, tool := range out.Tools {
		byName[tool.Name] = tool
	}
	assert.NotContains(t, byName, "file_watcher")
	assert.NotContains(t, byName, "recall_memory", "a tool with calls only in the previous period is not listed")
	require.Equal(t, "search_semantic", out.Tools[0].Name, "tools are ordered by total time")

	capsule := byName["get_context_capsule"]
	assert.Equal(t, 3, capsule.Calls)
	assert.Equal(t, 1, capsule.PrevCalls)
	assert.Equal(t, 7.0, capsule.PrevTotalMs)
	assert.Equal(t, 4030.0, capsule.TotalMs)
	assert.Equal(t, 20.0, capsule.P50Ms)
	assert.Equal(t, 4000.0, capsule.P95Ms)
	assert.Equal(t, 4000.0, capsule.MaxMs)
	assert.False(t, capsule.Slow)
	assert.Equal(t, []int{0, 2, 0, 1, 0, 0}, capsule.Histogram, "10 ms falls in the 10-100 ms bin")
	assert.Equal(t, []int{0, 0, 0, 0, 0, 0, 3}, capsule.Trend)

	search := byName["search_semantic"]
	assert.True(t, search.Slow, "slowest 5% at or over the threshold")
	assert.Equal(t, 1, search.Timeouts)
	assert.Equal(t, 0, search.Errors, "a timeout is not double counted as an error")
	assert.Equal(t, []int{0, 0, 0, 0, 1, 0}, search.Histogram)
}

func TestAnalyticsProjectFilterAndTimestampFormats(t *testing.T) {
	testEmbedDB(t)
	resetAnalyticsCache()
	t.Cleanup(resetAnalyticsCache)
	now := time.Now()
	// One row per timestamp format the table holds: local RFC3339, UTC RFC3339 and
	// SQLite's datetime('now').
	for _, ts := range []string{
		now.Add(-time.Minute).Format(time.RFC3339),
		now.Add(-time.Minute).UTC().Format(time.RFC3339),
		now.Add(-time.Minute).UTC().Format(legacyTSLayout),
	} {
		_, err := db.DB.Exec(insertAnalyticsRow, ts, "retrieve", "/proj-a", 0, 5, "", "")
		require.NoError(t, err)
	}
	_, err := db.DB.Exec(insertAnalyticsRow, now.Add(-time.Minute).Format(time.RFC3339), "retrieve", "/proj-b", 0, 5, "", "")
	require.NoError(t, err)

	assert.Equal(t, 4, getAnalytics(t, "?range=24h").Totals.Calls)
	assert.Equal(t, 3, getAnalytics(t, "?range=24h&project_id=/proj-a").Totals.Calls)
	assert.Equal(t, 1, getAnalytics(t, "?range=24h&project_id=/proj-b").Totals.Calls)
}

func TestAnalyticsResponseIsCachedPerRangeAndProject(t *testing.T) {
	now := analyticsFixture(t, nil)
	assert.Equal(t, 0, getAnalytics(t, "?range=7d").Totals.Calls)
	_, err := db.DB.Exec(insertAnalyticsRow, now.Add(-time.Hour).Format(time.RFC3339), "retrieve", "/proj-a", 0, 5, "", "")
	require.NoError(t, err)
	assert.Equal(t, 0, getAnalytics(t, "?range=7d").Totals.Calls, "served from cache inside the TTL")
	assert.Equal(t, 1, getAnalytics(t, "?range=30d").Totals.Calls, "another range is its own entry")
	analyticsNow = func() time.Time { return now.Add(2 * time.Minute) }
	assert.Equal(t, 1, getAnalytics(t, "?range=7d").Totals.Calls, "rescanned after the TTL")
}

func TestAnalyticsSlowestCalls(t *testing.T) {
	now := analyticsFixture(t, nil)
	insert := func(at time.Time, tool, project string, ms float64, errText, args string) {
		t.Helper()
		_, err := db.DB.Exec(insertAnalyticsRow, at.Format(time.RFC3339), tool, project, 0, ms, errText, args)
		require.NoError(t, err)
	}
	insert(now.Add(-time.Hour), "search_semantic", "/proj-a", 900, "", `{"query":"where is auth handled"}`)
	insert(now.Add(-2*time.Hour), "search_semantic", "/proj-a", 45_000, "context deadline exceeded", `{"query":"slow one"}`)
	insert(now.Add(-2*time.Hour), "search_semantic", "/proj-b", 70_000, "", `not json`)
	insert(now.Add(-2*time.Hour), "retrieve", "/proj-a", 99_000, "", `{"query":"other tool"}`)
	insert(now.Add(-40*24*time.Hour), "search_semantic", "/proj-a", 500_000, "", `{"query":"too old"}`)

	get := func(query string) (int, []AnalyticsSlowCall) {
		rec := httptest.NewRecorder()
		handleDashboardAnalyticsSlowestJSON(rec, httptest.NewRequest(http.MethodGet, "/api/dashboard/analytics/slowest"+query, nil))
		var out []AnalyticsSlowCall
		_ = json.Unmarshal(rec.Body.Bytes(), &out)
		return rec.Code, out
	}

	code, _ := get("?range=7d")
	assert.Equal(t, http.StatusBadRequest, code, "tool is required")

	code, calls := get("?range=7d&tool=search_semantic")
	require.Equal(t, http.StatusOK, code)
	require.Len(t, calls, 3)
	assert.Equal(t, 70_000.0, calls[0].DurationMs)
	assert.Equal(t, "", calls[0].Query, "arguments that are not JSON give no subject")
	assert.Equal(t, "slow one", calls[1].Query)
	assert.Equal(t, "context deadline exceeded", calls[1].Error)

	_, calls = get("?range=7d&tool=search_semantic&project_id=/proj-a")
	require.Len(t, calls, 2)
	assert.Equal(t, 45_000.0, calls[0].DurationMs)

	code, calls = get("?range=7d&tool=never_called")
	assert.Equal(t, http.StatusOK, code)
	assert.NotNil(t, calls, "must encode as [] not null")
	assert.Empty(t, calls)
}

func TestPercentileNearestRank(t *testing.T) {
	tests := []struct {
		name   string
		sorted []float64
		p      float64
		want   float64
	}{
		{"empty", nil, 0.95, 0},
		{"single", []float64{7}, 0.5, 7},
		{"median of four", []float64{1, 2, 3, 4}, 0.5, 2},
		{"p95 of twenty", []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 0.95, 19},
		{"p95 of three is the max", []float64{1, 2, 3}, 0.95, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, percentile(tt.sorted, tt.p))
		})
	}
}
