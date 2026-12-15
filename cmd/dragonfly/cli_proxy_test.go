package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coma-toast/dragonfly/internal/httpguard"
	"github.com/coma-toast/dragonfly/internal/pathmap"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProxyCLIHelpAndValidation(t *testing.T) {
	t.Run("help exits zero and never leaks token", func(t *testing.T) {
		t.Setenv("DRAGONFLY_ACCESS_TOKEN", "super-secret-do-not-print")
		var out, errBuf bytes.Buffer
		code, handled := runCLIWithProg("dragonfly", []string{"proxy", "--help"}, &out, &errBuf)
		assert.True(t, handled)
		assert.Equal(t, exitOK, code)
		assert.Contains(t, out.String(), "dragonfly proxy --remote URL")
		assert.NotContains(t, out.String(), "super-secret-do-not-print")
		assert.NotContains(t, errBuf.String(), "super-secret-do-not-print")
	})

	t.Run("rejects missing remote, bad scheme, bad unix path, bad path-map, and unreadable token-file", func(t *testing.T) {
		cases := []struct {
			name string
			args []string
		}{
			{name: "missing remote", args: nil},
			{name: "bad scheme", args: []string{"--remote", "ftp://example.com"}},
			{name: "relative unix socket", args: []string{"--remote", "unix://relative.sock"}},
			{name: "bad path map", args: []string{"--remote", "http://127.0.0.1:7821", "--path-map", "no-equals"}},
			{name: "missing token file", args: []string{"--remote", "http://127.0.0.1:7821", "--token-file", filepath.Join(t.TempDir(), "missing.tok")}},
			{name: "both token and token-file", args: []string{"--remote", "http://127.0.0.1:7821", "--token", "abc", "--token-file", filepath.Join(t.TempDir(), "t.tok")}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Setenv("DRAGONFLY_REMOTE_URL", "")
				t.Setenv("AST_REMOTE_URL", "")
				var out, errBuf bytes.Buffer
				code := runProxyWithContext(context.Background(), tc.args, strings.NewReader(""), &out, &errBuf)
				assert.Equal(t, exitError, code)
				assert.NotEmpty(t, errBuf.String())
			})
		}
	})

	t.Run("env precedence, token-file trim, remote normalization, and repeatable path-map", func(t *testing.T) {
		tokFile := filepath.Join(t.TempDir(), "token")
		require.NoError(t, os.WriteFile(tokFile, []byte("  file-secret\n"), 0o600))

		t.Setenv("AST_REMOTE_URL", "http://fallback.invalid:7821")
		t.Setenv("DRAGONFLY_REMOTE_URL", "https://remote.example:8443/prefix/mcp/")
		t.Setenv("DRAGONFLY_ACCESS_TOKEN", "env-secret")
		t.Setenv("DRAGONFLY_PATH_MAP", "/workspace=/Users/jason/base,/old=/Users/jason/old")

		var out, errBuf bytes.Buffer
		cfg, code, done := parseProxyArgs([]string{
			"--token-file", tokFile,
			"--path-map", "/workspace=/Users/jason/override",
			"--path-map", "/extra=/Users/jason/extra",
		}, &out, &errBuf)
		require.False(t, done, errBuf.String())
		require.Equal(t, exitOK, code)
		assert.Equal(t, "https://remote.example:8443/prefix", cfg.target.String())
		assert.Equal(t, "file-secret", cfg.token)
		assert.Equal(t, "/old=/Users/jason/old,/workspace=/Users/jason/override,/extra=/Users/jason/extra", cfg.mapper.FormatHeader())
	})
}

func TestProxyHTTPForwardingAndHeaders(t *testing.T) {
	type capturedReq struct {
		path       string
		host       string
		auth       string
		pathMap    []string
		connHeader string
		customHop  string
	}
	var mu sync.Mutex
	var captured []capturedReq

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		captured = append(captured, capturedReq{
			path:       r.URL.Path,
			host:       r.Host,
			auth:       r.Header.Get("Authorization"),
			pathMap:    r.Header.Values(pathmap.HeaderName),
			connHeader: r.Header.Get("Connection"),
			customHop:  r.Header.Get("X-Custom-Hop"),
		})
		mu.Unlock()

		switch r.URL.Path {
		case "/prefix/mcp":
			if r.Method == http.MethodGet {
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("event: ping\ndata: {}\n\n"))
				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"ok":true}}`))
		case "/prefix/health":
			_, _ = w.Write([]byte(`{"status":"healthy"}`))
		case "/prefix/embed":
			_, _ = w.Write([]byte(`{"embeddings":[[0.1]]}`))
		case "/prefix/embed/health":
			_, _ = w.Write([]byte(`{"embed_state":"ready"}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer upstream.Close()

	var out, errBuf bytes.Buffer
	cfg, code, done := parseProxyArgs([]string{
		"--remote", upstream.URL + "/prefix/mcp/",
		"--token", "proxy-token",
		"--path-map", "/workspace=/Users/jason/app,/shared=/Users/jason/shared",
	}, &out, &errBuf)
	require.False(t, done, errBuf.String())
	require.Equal(t, exitOK, code)

	handler := newProxyHandler(cfg)
	proxySrv := httptest.NewServer(handler)
	defer proxySrv.Close()

	t.Run("forwards all four routes and strips hop-by-hop headers", func(t *testing.T) {
		for _, path := range []string{"/mcp", "/health", "/embed", "/embed/health"} {
			req, err := http.NewRequest(http.MethodGet, proxySrv.URL+path, nil)
			require.NoError(t, err)
			req.Header.Set("Connection", "X-Custom-Hop")
			req.Header.Set("X-Custom-Hop", "drop-me")
			resp, err := http.DefaultClient.Do(req)
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			resp.Body.Close()
			require.NoError(t, err)
			assert.Equal(t, http.StatusOK, resp.StatusCode, "path=%s body=%s", path, string(body))
		}

		// Unexposed paths return 404.
		resp, err := http.Get(proxySrv.URL + "/dashboard/")
		require.NoError(t, err)
		resp.Body.Close()
		assert.Equal(t, http.StatusNotFound, resp.StatusCode)

		mu.Lock()
		defer mu.Unlock()
		require.GreaterOrEqual(t, len(captured), 4)
		for _, c := range captured {
			assert.Equal(t, strings.TrimPrefix(upstream.URL, "http://"), c.host)
			assert.Equal(t, "Bearer proxy-token", c.auth)
			assert.Empty(t, c.connHeader)
			assert.Empty(t, c.customHop)
			assert.Equal(t, []string{"/workspace=/Users/jason/app,/shared=/Users/jason/shared"}, c.pathMap)
		}
	})

	t.Run("merges incoming X-Dragonfly-Path-Map and preserves explicit Authorization", func(t *testing.T) {
		mu.Lock()
		captured = nil
		mu.Unlock()

		req, err := http.NewRequest(http.MethodPost, proxySrv.URL+"/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"ping"}`))
		require.NoError(t, err)
		req.Header.Set("Authorization", "Bearer caller-token")
		req.Header.Add(pathmap.HeaderName, "/workspace=/Users/jason/override")
		req.Header.Add(pathmap.HeaderName, "/extra=/Users/jason/extra")

		resp, err := http.DefaultClient.Do(req)
		require.NoError(t, err)
		resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode)

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, captured, 1)
		assert.Equal(t, "Bearer caller-token", captured[0].auth)
		assert.Equal(t, []string{"/shared=/Users/jason/shared,/workspace=/Users/jason/override,/extra=/Users/jason/extra"}, captured[0].pathMap)
	})
}

func TestProxyUnixSocketUpstreamAndHTTPServerLifecycle(t *testing.T) {
	// Use /tmp directly so macOS sun_path never exceeds 104 bytes.
	sockDir, err := os.MkdirTemp("/tmp", "dfpx-*")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
	sockPath := filepath.Join(sockDir, "dragonfly.sock")

	unixLn, err := net.Listen("unix", sockPath)
	require.NoError(t, err)

	httpguard.SetAccessToken("unix-still-allows")
	t.Cleanup(func() { httpguard.SetAccessToken("") })

	var gotHost, gotPathMap string
	upstreamMux := http.NewServeMux()
	upstreamMux.Handle("/mcp", httpguard.MCPMiddleware("127.0.0.1", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotHost = r.Host
		gotPathMap = r.Header.Get(pathmap.HeaderName)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"transport":"unix"}}`))
	})))
	upstreamMux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"status":"healthy"}`))
	})

	unixSrv := &http.Server{Handler: httpguard.WrapUnixSocket(httpguard.RequireMCPAuth(upstreamMux, "/health"))}
	go func() { _ = unixSrv.Serve(unixLn) }()
	t.Cleanup(func() { _ = unixSrv.Close() })

	// Pick an unused loopback port, close it, then launch runProxyWithContext on it.
	probe, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	listenAddr := probe.Addr().String()
	_ = probe.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var out, errBuf bytes.Buffer
	exitCh := make(chan int, 1)
	go func() {
		exitCh <- runProxyWithContext(ctx, []string{
			"--remote", "unix://" + sockPath,
			"--listen", listenAddr,
			"--path-map", "/guest=/host",
		}, strings.NewReader(""), &out, &errBuf)
	}()

	// Wait for proxy listener to start.
	healthURL := fmt.Sprintf("http://%s/health", listenAddr)
	require.Eventually(t, func() bool {
		resp, err := http.Get(healthURL)
		if err != nil {
			return false
		}
		resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}, 3*time.Second, 20*time.Millisecond)

	// Verify /mcp forwards over Unix socket with Host=unix and X-Dragonfly-Path-Map.
	resp, err := http.Post(fmt.Sprintf("http://%s/mcp", listenAddr), "application/json", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"ping"}`))
	require.NoError(t, err)
	body, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	require.NoError(t, err)
	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.JSONEq(t, `{"jsonrpc":"2.0","id":1,"result":{"transport":"unix"}}`, string(body))
	assert.Equal(t, "unix", gotHost)
	assert.Equal(t, "/guest=/host", gotPathMap)

	cancel()
	select {
	case code := <-exitCh:
		assert.Equal(t, exitOK, code)
	case <-time.After(3 * time.Second):
		t.Fatal("proxy did not shut down cleanly on context cancel")
	}
}

func TestProxyStdioMode(t *testing.T) {
	type seenCall struct {
		auth      string
		pathMap   string
		sessionID string
		body      string
	}
	var calls []seenCall

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		require.Equal(t, "/mcp", r.URL.Path)
		raw, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		calls = append(calls, seenCall{
			auth:      r.Header.Get("Authorization"),
			pathMap:   r.Header.Get(pathmap.HeaderName),
			sessionID: r.Header.Get("Mcp-Session-Id"),
			body:      string(raw),
		})

		var rpc struct {
			ID     any    `json:"id"`
			Method string `json:"method"`
		}
		require.NoError(t, json.Unmarshal(raw, &rpc))

		switch rpc.Method {
		case "initialize":
			w.Header().Set("Mcp-Session-Id", "sess-123")
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte("{\n  \"jsonrpc\": \"2.0\",\n  \"id\": 1,\n  \"result\": {\"ok\": true}\n}\n"))
		case "notifications/initialized":
			w.WriteHeader(http.StatusAccepted)
		case "tools/call":
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"content\":[]}}\n\n"))
		default:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"jsonrpc":"2.0","id":3,"result":{}}`))
		}
	}))
	defer upstream.Close()

	stdinData := strings.Join([]string{
		"",
		`{"jsonrpc":"2.0","id":1,"method":"initialize"}`,
		"   ",
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/call"}`,
		"",
	}, "\n")

	var out, errBuf bytes.Buffer
	code := runProxyWithContext(context.Background(), []string{
		"--remote", upstream.URL,
		"--token", "stdio-tok",
		"--path-map", "/workspace=/Users/jason/app",
		"--stdio",
	}, strings.NewReader(stdinData), &out, &errBuf)

	require.Equal(t, exitOK, code, errBuf.String())
	assert.Empty(t, errBuf.String())

	// Notification (202) emits no stdout line; multi-line JSON is compacted; SSE data emits JSON line.
	lines := strings.Split(strings.TrimSuffix(out.String(), "\n"), "\n")
	require.Len(t, lines, 2)
	assert.JSONEq(t, `{"jsonrpc":"2.0","id":1,"result":{"ok":true}}`, lines[0])
	assert.JSONEq(t, `{"jsonrpc":"2.0","id":2,"result":{"content":[]}}`, lines[1])

	require.Len(t, calls, 3)
	assert.Equal(t, "Bearer stdio-tok", calls[0].auth)
	assert.Equal(t, "/workspace=/Users/jason/app", calls[0].pathMap)
	assert.Equal(t, "", calls[0].sessionID)

	assert.Equal(t, "sess-123", calls[1].sessionID)
	assert.Equal(t, "sess-123", calls[2].sessionID)
}
