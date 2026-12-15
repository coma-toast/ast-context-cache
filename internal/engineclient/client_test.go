package engineclient

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
	"github.com/coma-toast/ast-context-cache/internal/flags"
)

func TestFeatureDragonflyEngineFlagAndStandaloneSafety(t *testing.T) {
	t.Run("flag defaults off and gates get_draft_context", func(t *testing.T) {
		t.Setenv("DRAGONFLY_FEATURE_ENGINE", "")
		t.Setenv("AST_FEATURE_DRAGONFLY_ENGINE", "")
		dbtest.Init(t)
		flags.Reload()

		assert.False(t, flags.Enabled(flags.KeyDragonflyEngine))
		assert.False(t, flags.ToolEnabled("get_draft_context"))

		t.Setenv("DRAGONFLY_FEATURE_ENGINE", "true")
		flags.Reload()
		assert.True(t, flags.Enabled(flags.KeyDragonflyEngine))
		assert.True(t, flags.ToolEnabled("get_draft_context"))
	})

	t.Run("disabled or unset URL returns standalone without dialing", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.WriteHeader(http.StatusOK)
		}))
		defer srv.Close()

		cDisabled := New(Config{Enabled: false, BaseURL: srv.URL, Timeout: 200 * time.Millisecond})
		stats, err := cDisabled.GetStats(context.Background(), "")
		require.NoError(t, err)
		assert.False(t, stats.Connected)
		assert.Equal(t, "standalone", stats.Mode)
		assert.Equal(t, int32(0), calls.Load())

		cUnset := New(Config{Enabled: true, BaseURL: "", Timeout: 200 * time.Millisecond})
		stats2, err := cUnset.GetStats(context.Background(), "")
		require.NoError(t, err)
		assert.False(t, stats2.Connected)
		assert.Equal(t, int32(0), calls.Load())
	})

	t.Run("unreachable endpoint trips circuit breaker without blocking", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.WriteHeader(http.StatusServiceUnavailable)
		}))
		defer srv.Close()

		c := New(Config{
			Enabled:          true,
			BaseURL:          srv.URL,
			Timeout:          200 * time.Millisecond,
			FailureThreshold: 1,
			Cooldown:         5 * time.Second,
		})

		start := time.Now()
		st1, err := c.GetStats(context.Background(), "repo-1")
		require.NoError(t, err)
		assert.False(t, st1.Connected)
		assert.Less(t, time.Since(start), time.Second)
		assert.Equal(t, int32(1), calls.Load())

		// Second call during cooldown must short-circuit without dialing.
		st2, err := c.GetStats(context.Background(), "repo-1")
		require.NoError(t, err)
		assert.False(t, st2.Connected)
		assert.Equal(t, int32(1), calls.Load())
	})

	t.Run("GetStats sends rich analytics query params and ResetStats posts safely", func(t *testing.T) {
		var gotStatsQuery string
		var gotResetPath string
		var gotResetQuery string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			switch {
			case r.Method == http.MethodGet && r.URL.Path == "/admin/api/ngram/stats":
				gotStatsQuery = r.URL.RawQuery
				_, _ = w.Write([]byte(`{"totals":{"requests_served":3},"repos":[]}`))
			case r.Method == http.MethodPost && r.URL.Path == "/admin/api/ngram/stats/reset":
				gotResetPath = r.URL.Path
				gotResetQuery = r.URL.RawQuery
				_, _ = w.Write([]byte(`{"status":"ok","tables_reset":2}`))
			default:
				http.NotFound(w, r)
			}
		}))
		defer srv.Close()

		c := New(Config{Enabled: true, BaseURL: srv.URL, Timeout: time.Second})
		st, err := c.GetStats(context.Background(), "demo-repo")
		require.NoError(t, err)
		assert.True(t, st.Connected)
		assert.Contains(t, gotStatsQuery, "top_k=15")
		assert.Contains(t, gotStatsQuery, "include_recent=true")
		assert.Contains(t, gotStatsQuery, "include_disk=true")
		assert.Contains(t, gotStatsQuery, "repo_id=demo-repo")

		rr, err := c.ResetStats(context.Background(), "demo-repo", true)
		require.NoError(t, err)
		assert.Equal(t, "ok", rr.Status)
		assert.Equal(t, 2, rr.TablesReset)
		assert.Equal(t, "/admin/api/ngram/stats/reset", gotResetPath)
		assert.Contains(t, gotResetQuery, "repo_id=demo-repo")
		assert.Contains(t, gotResetQuery, "clear_entries=true")

		cOff := New(Config{Enabled: false, BaseURL: srv.URL})
		rrOff, err := cOff.ResetStats(context.Background(), "demo-repo", false)
		require.NoError(t, err)
		assert.Empty(t, rrOff.Status)
	})
}
