package hooks

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/codec"
)

func testCodecSnapshot() codec.Snapshot {
	cb := codec.NewCodebook(codec.AlphabetHybrid)
	paths := []string{
		"internal/contextnotes/offload.go",
		"internal/contextnotes/store.go",
		"internal/contextnotes/edit.go",
		"internal/contextnotes/fn.go",
		"internal/contextnotes/limits.go",
		"internal/contextnotes/revision.go",
		"internal/contextnotes/stats.go",
		"internal/contextnotes/kv_repair.go",
		"internal/contextnotes/fts.go",
		"internal/contextnotes/pinned.go",
		"internal/contextnotes/handoff.go",
		"internal/contextnotes/query.go",
	}
	cb.AddPaths(paths, codec.DefaultMineOptions())
	opts := codec.DefaultMineOptions()
	opts.MinMacroTokens = 3
	opts.MinNetSavings = 1
	cb.MineMacros([]string{
		"\tif err != nil {\n\t\treturn nil, err\n\t}",
		"\tif err != nil {\n\t\treturn nil, err\n\t}",
	}, opts)
	return cb.Snapshot()
}

func TestPreToolUseCodecExpandFastPathAndBypass(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		http.NotFound(w, r)
	}))
	defer srv.Close()

	h := New(srv.URL+"/mcp", t.TempDir())

	// Pure ASCII Edit call makes 0 HTTP requests.
	asciiPayload := encode(t, map[string]any{
		"session_id":      "s1",
		"hook_event_name": "PreToolUse",
		"tool_name":       "Edit",
		"tool_input": map[string]any{
			"file_path":  "internal/contextnotes/offload.go",
			"old_string": "if n < 1000 {",
			"new_string": "if n <= 0 { return \"0\" }\nif n < 1000 {",
		},
	})
	assert.Empty(t, run(t, h, EventPreToolUseCodecExpand, asciiPayload))
	assert.Zero(t, hits.Load())

	// ast-context-cache MCP tool call with symbols makes 0 HTTP requests and stays in symbol space.
	astPayload := encode(t, map[string]any{
		"session_id":      "s1",
		"hook_event_name": "PreToolUse",
		"tool_name":       "mcp__ast-context-cache__get_file_context",
		"tool_input": map[string]any{
			"file":       "§cn/offload.go",
			"session_id": "s1",
		},
	})
	assert.Empty(t, run(t, h, EventPreToolUseCodecExpand, astPayload))
	assert.Zero(t, hits.Load())
}

func TestPreToolUseCodecExpandExpandsAndFailsOpen(t *testing.T) {
	snap := testCodecSnapshot()
	cb := codec.LoadSnapshot(snap)
	symPath := cb.EncodePath("internal/contextnotes/offload.go")
	macroRaw := "\tif err != nil {\n\t\treturn nil, err\n\t}"
	macroEnc := cb.Encode(macroRaw)
	require.NotEqual(t, "internal/contextnotes/offload.go", symPath)
	require.NotEqual(t, macroRaw, macroEnc)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/codec/snapshot" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"enabled":     true,
				"has_entries": true,
				"snapshot":    snap,
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	h := New(srv.URL+"/mcp", t.TempDir())
	payload := encode(t, map[string]any{
		"session_id":      "s1",
		"hook_event_name": "PreToolUse",
		"tool_name":       "Edit",
		"tool_input": map[string]any{
			"file_path":  symPath,
			"old_string": "if n < 1000 {",
			"new_string": "func f() error {\n" + macroEnc + "\n\treturn nil\n}",
		},
	})
	out := decodeOutput(t, run(t, h, EventPreToolUseCodecExpand, payload))
	assert.Equal(t, "PreToolUse", out.HookSpecificOutput.HookEventName)

	var filePath, oldStr, newStr string
	require.NoError(t, json.Unmarshal(out.HookSpecificOutput.UpdatedInput["file_path"], &filePath))
	require.NoError(t, json.Unmarshal(out.HookSpecificOutput.UpdatedInput["old_string"], &oldStr))
	require.NoError(t, json.Unmarshal(out.HookSpecificOutput.UpdatedInput["new_string"], &newStr))
	assert.Equal(t, "internal/contextnotes/offload.go", filePath)
	assert.Equal(t, "if n < 1000 {", oldStr)
	assert.Equal(t, "func f() error {\n"+macroRaw+"\n\treturn nil\n}", newStr)

	// Unreachable server fails open with empty stdout.
	dead := New("http://127.0.0.1:1/mcp", t.TempDir())
	assert.Empty(t, run(t, dead, EventPreToolUseCodecExpand, payload))
}

func TestSessionStartAnnouncesSymbolCodecWhenEnabled(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "healthy", "symbol_codec": true})
			return
		}
		var req struct {
			ID int `json:"id"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0", "id": req.ID,
			"result": map[string]any{"content": []map[string]any{{"type": "text", "text": "{}"}}, "isError": false},
		})
	}))
	defer srv.Close()

	h := New(srv.URL+"/mcp", t.TempDir())
	out := decodeOutput(t, run(t, h, EventSessionStart, encode(t, fixture(t, "SessionStart.startup"))))
	assert.Contains(t, out.HookSpecificOutput.AdditionalContext, "Symbol codec active:")
}

func TestPreToolUseCodecExpandManifestTemplates(t *testing.T) {
	cb := codec.NewCodebook(codec.AlphabetHybrid)
	_, err := cb.RegisterPattern("网", "func $1(w http.ResponseWriter, r *http.Request)")
	require.NoError(t, err)
	_, err = cb.RegisterPattern("标", "\tw.Header().Set(\"Content-Type\", \"application/json\")")
	require.NoError(t, err)
	_, err = cb.RegisterPattern("返", "json.NewEncoder(w).Encode(")
	require.NoError(t, err)
	snap := cb.Snapshot()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/codec/snapshot" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"enabled":     true,
				"has_entries": true,
				"snapshot":    snap,
			})
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	h := New(srv.URL+"/mcp", t.TempDir())
	payload := encode(t, map[string]any{
		"session_id":      "s-tmpl-1",
		"hook_event_name": "PreToolUse",
		"tool_name":       "Write",
		"tool_input": map[string]any{
			"file_path": "internal/dashboard/health.go",
			"content":   "网(handleCodecHealth) {\n标\n\t返map[string]string{\"status\": \"ok\"})\n}",
		},
	})
	out := decodeOutput(t, run(t, h, EventPreToolUseCodecExpand, payload))
	var got string
	require.NoError(t, json.Unmarshal(out.HookSpecificOutput.UpdatedInput["content"], &got))
	want := "func handleCodecHealth(w http.ResponseWriter, r *http.Request) {\n" +
		"\tw.Header().Set(\"Content-Type\", \"application/json\")\n" +
		"\tjson.NewEncoder(w).Encode(map[string]string{\"status\": \"ok\"})\n" +
		"}"
	assert.Equal(t, want, got)
}
