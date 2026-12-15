package hubclient

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewValidationAndNormalization(t *testing.T) {
	t.Run("rejects empty and invalid schemes", func(t *testing.T) {
		for _, raw := range []string{"", "   ", "ftp://example.com", "example.com:7821", "http://", "unix://", "unix:///", "unix://host/path.sock"} {
			c, err := New(Config{URL: raw})
			assert.Error(t, err, "url=%q", raw)
			assert.Nil(t, c, "url=%q", raw)
		}
	})

	t.Run("normalizes http and https urls", func(t *testing.T) {
		c, err := New(Config{
			URL:     "  https://user:secret@hub.example.com:7821/prefix/mcp/  ",
			Token:   "  df_tok_123  ",
			PathMap: " /local=/remote ",
		})
		require.NoError(t, err)
		assert.Equal(t, "https://hub.example.com:7821/prefix", c.URL())
		assert.Equal(t, "https://hub.example.com:7821/prefix/embed", c.EmbedURL())
		assert.Equal(t, "df_tok_123", c.Token())
		assert.False(t, c.IsUnixSocket())
		assert.Nil(t, c.Transport())
		assert.NotContains(t, c.URL(), "df_tok_123")
		assert.NotContains(t, c.URL(), "secret")
		assert.Equal(t, DefaultTimeout, c.http.Timeout)
	})

	t.Run("normalizes unix socket url and custom timeout", func(t *testing.T) {
		c, err := New(Config{
			URL:     "unix:///var/run/dragonfly.sock/mcp/",
			Token:   "tok",
			Timeout: 15 * time.Second,
		})
		require.NoError(t, err)
		assert.Equal(t, "unix:///var/run/dragonfly.sock", c.URL())
		assert.Equal(t, "http://unix/embed", c.EmbedURL())
		assert.Equal(t, "tok", c.Token())
		assert.True(t, c.IsUnixSocket())
		assert.NotNil(t, c.Transport())
		assert.NotContains(t, c.URL(), "tok")
		assert.Equal(t, 15*time.Second, c.http.Timeout)
	})
}

func TestCallToolSuccessAndHeaders(t *testing.T) {
	var seenIDs []float64
	var seenPathMaps []string
	var seenAuths []string
	var seenToolNames []string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "/mcp", r.URL.Path)
		assert.Equal(t, "application/json", r.Header.Get("Content-Type"))
		assert.Equal(t, "application/json", r.Header.Get("Accept"))

		seenAuths = append(seenAuths, r.Header.Get("Authorization"))
		seenPathMaps = append(seenPathMaps, r.Header.Get("X-Dragonfly-Path-Map"))

		var req map[string]any
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req))
		assert.Equal(t, "2.0", req["jsonrpc"])
		assert.Equal(t, "tools/call", req["method"])
		seenIDs = append(seenIDs, req["id"].(float64))

		params := req["params"].(map[string]any)
		seenToolNames = append(seenToolNames, params["name"].(string))

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      req["id"],
			"result": map[string]any{
				"content": []map[string]any{
					{"type": "text", "text": `{"ok":true}`},
				},
				"isError": false,
				"_meta": map[string]any{
					"ast-context-cache/stats": map[string]any{"tokens_saved": 42},
				},
			},
		})
	}))
	defer srv.Close()

	client, err := New(Config{
		URL:     srv.URL + "/mcp/",
		Token:   "secret-bearer-token",
		PathMap: "/a=/hub/a",
	})
	require.NoError(t, err)

	res1, err := client.CallTool(context.Background(), "index_status", map[string]any{"project_path": "/a"}, "")
	require.NoError(t, err)
	assert.False(t, res1.IsError)
	require.Len(t, res1.Content, 1)
	assert.Equal(t, `{"ok":true}`, res1.Content[0]["text"])
	assert.NotNil(t, res1.Meta["ast-context-cache/stats"])

	res2, err := client.CallTool(context.Background(), "get_context_capsule", map[string]any{"query": "auth"}, "/b=/hub/b")
	require.NoError(t, err)
	assert.False(t, res2.IsError)

	assert.Equal(t, []float64{1, 2}, seenIDs)
	assert.Equal(t, []string{"Bearer secret-bearer-token", "Bearer secret-bearer-token"}, seenAuths)
	assert.Equal(t, []string{"/a=/hub/a", "/a=/hub/a,/b=/hub/b"}, seenPathMaps)
	assert.Equal(t, []string{"index_status", "get_context_capsule"}, seenToolNames)
}

func TestCallToolPathMapHeaderOnlyAndNoToken(t *testing.T) {
	var gotAuth string
	var gotPathMap string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotPathMap = r.Header.Get("X-Dragonfly-Path-Map")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"result": map[string]any{
				"content": []map[string]any{{"type": "text", "text": "denied"}},
				"isError": true,
			},
		})
	}))
	defer srv.Close()

	client, err := New(Config{URL: srv.URL})
	require.NoError(t, err)

	res, err := client.CallTool(context.Background(), "execute_code", nil, "/local=/remote")
	require.NoError(t, err)
	assert.Empty(t, gotAuth)
	assert.Equal(t, "/local=/remote", gotPathMap)
	assert.True(t, res.IsError)
	require.Len(t, res.Content, 1)
	assert.Equal(t, "denied", res.Content[0]["text"])
}

func TestCallToolErrors(t *testing.T) {
	const bearer = "super-secret-token-xyz"

	t.Run("http 401 never leaks token and truncates body", func(t *testing.T) {
		longBody := strings.Repeat("unauthorized ", 40) + "Bearer " + bearer
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(longBody))
		}))
		defer srv.Close()

		client, err := New(Config{URL: srv.URL, Token: bearer})
		require.NoError(t, err)

		_, err = client.CallTool(context.Background(), "index_status", nil, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "401")
		assert.NotContains(t, err.Error(), bearer)
		assert.LessOrEqual(t, len(err.Error()), 340)
	})

	t.Run("json-rpc error", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"jsonrpc": "2.0",
				"id":      1,
				"error": map[string]any{
					"code":    -32601,
					"message": "Unknown method: tools/call",
				},
			})
		}))
		defer srv.Close()

		client, err := New(Config{URL: srv.URL})
		require.NoError(t, err)

		_, err = client.CallTool(context.Background(), "index_status", nil, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "-32601")
		assert.Contains(t, err.Error(), "Unknown method")
	})

	t.Run("invalid json response", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte("{not-json"))
		}))
		defer srv.Close()

		client, err := New(Config{URL: srv.URL})
		require.NoError(t, err)

		_, err = client.CallTool(context.Background(), "index_status", nil, "")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "invalid json")
	})
}

func TestHealthAndHelperMethods(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/health" {
			assert.Equal(t, http.MethodGet, r.Method)
			assert.Equal(t, "Bearer tok-health", r.Header.Get("Authorization"))
			_ = json.NewEncoder(w).Encode(map[string]any{
				"status":  "healthy",
				"version": "5.0.45",
			})
			return
		}
		assert.Equal(t, http.MethodPost, r.Method)
		assert.Equal(t, "/mcp", r.URL.Path)

		var req struct {
			ID     any `json:"id"`
			Params struct {
				Name      string         `json:"name"`
				Arguments map[string]any `json:"arguments"`
			} `json:"params"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&req))

		var payload any
		switch req.Params.Name {
		case "store_context":
			assert.Equal(t, "sess-1", req.Params.Arguments["session_id"])
			assert.Equal(t, "/proj", req.Params.Arguments["project_path"])
			assert.Equal(t, "big output", req.Params.Arguments["content"])
			assert.Equal(t, "get_context_capsule main.go", req.Params.Arguments["label"])
			assert.Equal(t, "offload", req.Params.Arguments["kind"])
			assert.Equal(t, "offload,get_context_capsule", req.Params.Arguments["tags"])
			payload = map[string]any{
				"ref":                   "ctx_abc123def456",
				"label":                 "get_context_capsule main.go",
				"virtual_tokens_stored": 3100,
			}
		case "recall_memory":
			assert.Equal(t, "auth flow", req.Params.Arguments["query"])
			assert.Equal(t, "sess-1", req.Params.Arguments["session_id"])
			assert.Equal(t, "/proj", req.Params.Arguments["project_path"])
			assert.Equal(t, float64(400), req.Params.Arguments["token_budget"])
			payload = map[string]any{
				"formatted": "",
				"lines": []map[string]any{
					{"ref": "mem_1", "kind": "fact", "line": "hub uses bearer auth"},
					{"ref": "mem_2", "kind": "procedure", "line": "PROC: run tests"},
				},
				"tokens_used": 28,
			}
		case "search_docs":
			assert.Equal(t, "dragonfly", req.Params.Arguments["query"])
			assert.Equal(t, float64(5), req.Params.Arguments["limit"])
			payload = map[string]any{
				"query": "dragonfly",
				"total": 2,
				"results": []map[string]any{
					{
						"id":        1,
						"source_id": 7,
						"title":     "Remote Hub",
						"content":   "Pattern B forwards tool calls.",
						"path":      "/docs/remote.md",
						"score":     0.032,
					},
					{
						"id":        2,
						"source_id": 9,
						"title":     "Auth",
						"content":   "Use Bearer token.",
						"path":      "/docs/auth.md",
						"score":     0.025,
					},
				},
			}
		default:
			t.Fatalf("unexpected tool %q", req.Params.Name)
		}

		textBytes, err := json.Marshal(payload)
		require.NoError(t, err)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result": map[string]any{
				"content": []map[string]any{{"type": "text", "text": string(textBytes)}},
				"isError": false,
			},
		})
	}))
	defer srv.Close()

	client, err := New(Config{URL: srv.URL, Token: "tok-health"})
	require.NoError(t, err)

	health, err := client.Health(context.Background())
	require.NoError(t, err)
	assert.Equal(t, "healthy", health["status"])
	assert.Equal(t, "5.0.45", health["version"])

	ref, err := client.StoreOffload(context.Background(), "sess-1", "/proj", "big output", "get_context_capsule", "main.go")
	require.NoError(t, err)
	assert.Equal(t, "ctx_abc123def456", ref)

	formatted, lines, tokensUsed, err := client.RecallMemory(context.Background(), "auth flow", "sess-1", "/proj", 400)
	require.NoError(t, err)
	assert.Equal(t, "- hub uses bearer auth\n- PROC: run tests", formatted)
	assert.Equal(t, 2, lines)
	assert.Equal(t, 28, tokensUsed)

	hits, err := client.SearchDocs(context.Background(), "dragonfly", 5)
	require.NoError(t, err)
	require.Len(t, hits, 2)
	assert.Equal(t, DocHit{
		Title:    "Remote Hub",
		Content:  "Pattern B forwards tool calls.",
		Path:     "/docs/remote.md",
		SourceID: 7,
		Score:    0.032,
	}, hits[0])
	assert.Equal(t, 9, hits[1].SourceID)
}

func TestRecallMemoryExplicitFormattedAndHelperErrors(t *testing.T) {
	mode := "recall_formatted"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var result map[string]any
		switch mode {
		case "recall_formatted":
			result = map[string]any{
				"content": []map[string]any{{"type": "text", "text": `{"formatted":"existing text","lines":3,"tokens_used":99}`}},
				"isError": false,
			}
		case "is_error":
			result = map[string]any{
				"content": []map[string]any{{"type": "text", "text": `{"error":"boom"}`}},
				"isError": true,
			}
		case "missing_ref":
			result = map[string]any{
				"content": []map[string]any{{"type": "text", "text": `{"label":"x"}`}},
				"isError": false,
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"result":  result,
		})
	}))
	defer srv.Close()

	client, err := New(Config{URL: srv.URL})
	require.NoError(t, err)

	formatted, lines, tokens, err := client.RecallMemory(context.Background(), "q", "", "", 0)
	require.NoError(t, err)
	assert.Equal(t, "existing text", formatted)
	assert.Equal(t, 3, lines)
	assert.Equal(t, 99, tokens)

	mode = "is_error"
	_, err = client.StoreOffload(context.Background(), "s", "/p", "c", "t", "x")
	require.Error(t, err)
	_, _, _, err = client.RecallMemory(context.Background(), "q", "s", "/p", 100)
	require.Error(t, err)
	_, err = client.SearchDocs(context.Background(), "q", 5)
	require.Error(t, err)

	mode = "missing_ref"
	_, err = client.StoreOffload(context.Background(), "s", "/p", "c", "t", "x")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "missing ref")
}

func TestUnixSocketEndToEnd(t *testing.T) {
	// Use a short /tmp directory so sun_path stays well under macOS's 104-byte limit.
	dir, err := os.MkdirTemp("", "dfhub-")
	require.NoError(t, err)
	defer os.RemoveAll(dir)

	sockPath := filepath.Join(dir, "hub.sock")
	ln, err := net.Listen("unix", sockPath)
	require.NoError(t, err)
	defer ln.Close()

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "healthy", "transport": "unix"})
	})
	mux.HandleFunc("/embed", func(w http.ResponseWriter, r *http.Request) {
		raw, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		assert.Contains(t, string(raw), "hello")
		_ = json.NewEncoder(w).Encode(map[string]any{"embeddings": [][]float32{{1, 0}}})
	})
	mux.HandleFunc("/mcp", func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, "Bearer unix-tok", r.Header.Get("Authorization"))
		assert.Equal(t, "/local=/hub", r.Header.Get("X-Dragonfly-Path-Map"))
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      1,
			"result": map[string]any{
				"content": []map[string]any{{"type": "text", "text": `{"ref":"ctx_unix123456"}`}},
				"isError": false,
			},
		})
	})

	srv := &http.Server{Handler: mux}
	go func() {
		_ = srv.Serve(ln)
	}()
	defer srv.Close()

	client, err := New(Config{
		URL:     "unix://" + sockPath,
		Token:   "unix-tok",
		PathMap: "/local=/hub",
	})
	require.NoError(t, err)
	assert.True(t, client.IsUnixSocket())
	assert.Equal(t, "unix://"+sockPath, client.URL())
	assert.Equal(t, "http://unix/embed", client.EmbedURL())

	health, err := client.Health(context.Background())
	require.NoError(t, err)
	assert.Equal(t, "healthy", health["status"])
	assert.Equal(t, "unix", health["transport"])

	ref, err := client.StoreOffload(context.Background(), "s1", "/local", "payload", "retrieve", "auth")
	require.NoError(t, err)
	assert.Equal(t, "ctx_unix123456", ref)

	// Verify EmbedURL() + Transport() also work end-to-end against /embed over the Unix socket.
	embedHTTP := &http.Client{Transport: client.Transport(), Timeout: 5 * time.Second}
	resp, err := embedHTTP.Post(client.EmbedURL(), "application/json", strings.NewReader(`{"texts":["hello"]}`))
	require.NoError(t, err)
	defer resp.Body.Close()
	assert.Equal(t, http.StatusOK, resp.StatusCode)
}
