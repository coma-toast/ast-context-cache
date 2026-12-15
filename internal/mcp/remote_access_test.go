package mcp

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/db/dbtest"
	"github.com/coma-toast/dragonfly/internal/httpguard"
	"github.com/coma-toast/dragonfly/internal/hubclient"
	"github.com/coma-toast/dragonfly/internal/pathmap"
)

func postMCPRequest(t *testing.T, handler http.Handler, headers map[string]string, toolName string, arguments map[string]any) (int, map[string]any, string) {
	t.Helper()
	payload, err := json.Marshal(JSONRPCRequest{
		JSONRPC: JSONRPCVersion,
		ID:      1,
		Method:  "tools/call",
		Params: map[string]any{
			"name":      toolName,
			"arguments": arguments,
		},
	})
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	var resp struct {
		Result map[string]any `json:"result"`
		Error  *JSONRPCError  `json:"error"`
	}
	if rec.Code == http.StatusOK {
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &resp), rec.Body.String())
		require.Nil(t, resp.Error, "unexpected rpc error: %+v", resp.Error)
	}
	var text strings.Builder
	if content, ok := resp.Result["content"].([]any); ok {
		for _, item := range content {
			if m, ok := item.(map[string]any); ok {
				if s, ok := m["text"].(string); ok {
					text.WriteString(s)
				}
			}
		}
	}
	return rec.Code, resp.Result, text.String()
}

func TestPatternA_PathMapTranslationOverHTTP(t *testing.T) {
	dbtest.Init(t)
	origCfg := GetConfig()
	SetConfig(DefaultConfig())
	t.Cleanup(func() {
		SetConfig(origCfg)
		SetDefaultPathMap(nil)
		SetHubClient(nil)
	})
	SetDefaultPathMap(nil)
	SetHubClient(nil)

	hostDir := t.TempDir()
	hostFile := filepath.Join(hostDir, "sample.py")
	err := os.WriteFile(hostFile, []byte("def greet_sandbox(name: str) -> str:\n    return f'hello {name}'\n"), 0o644)
	require.NoError(t, err)

	handler := NewHandler()
	headers := map[string]string{
		pathmap.HeaderName: "/workspace=" + hostDir,
	}

	// 1. Index using guest path /workspace/sample.py.
	status, res, txt := postMCPRequest(t, handler, headers, "index_files", map[string]any{
		"path":         "/workspace/sample.py",
		"project_path": "/workspace",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "/workspace")
	assert.NotContains(t, txt, hostDir)

	var count int
	err = db.IndexDB.QueryRow("SELECT COUNT(*) FROM symbols WHERE project_path = ? AND name = ?", hostDir, "greet_sandbox").Scan(&count)
	require.NoError(t, err)
	assert.Equal(t, 1, count, "symbol should be indexed under host project path")

	// 2. get_file_context using guest path /workspace/sample.py.
	status, res, txt = postMCPRequest(t, handler, headers, "get_file_context", map[string]any{
		"file":         "/workspace/sample.py",
		"project_path": "/workspace",
		"output":       "json",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "greet_sandbox")
	assert.NotContains(t, txt, hostDir)

	// 3. get_context_capsule using guest project_path /workspace.
	status, res, txt = postMCPRequest(t, handler, headers, "get_context_capsule", map[string]any{
		"query":        "greet_sandbox",
		"project_path": "/workspace",
		"output":       "text",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "greet_sandbox")
	assert.NotContains(t, txt, hostDir)

	// 4. index_status rewrites project_path back to /workspace without leaking hostDir.
	status, res, txt = postMCPRequest(t, handler, headers, "index_status", map[string]any{
		"project_path": "/workspace",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "/workspace")
	assert.NotContains(t, txt, hostDir)
}

type fakeHubServer struct {
	mu       sync.Mutex
	calls    []string
	headers  []string
	contexts map[string]string
	memories []string
	handoffs map[string]string
	seq      int
}

func newFakeHubServer() *fakeHubServer {
	return &fakeHubServer{
		contexts: make(map[string]string),
		handoffs: make(map[string]string),
	}
}

func (f *fakeHubServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path == "/health" {
		_ = json.NewEncoder(w).Encode(map[string]any{"status": "healthy"})
		return
	}
	if r.Header.Get("Authorization") != "Bearer hub-secret" {
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":"unauthorized"}`))
		return
	}

	var req JSONRPCRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	name, _ := req.Params["name"].(string)
	args, _ := req.Params["arguments"].(map[string]any)

	f.mu.Lock()
	f.calls = append(f.calls, name)
	f.headers = append(f.headers, r.Header.Get(pathmap.HeaderName))
	f.seq++
	seq := f.seq
	f.mu.Unlock()

	var payload map[string]any
	switch name {
	case "store_context":
		ref := fmt.Sprintf("ctx_hub%04d", seq)
		content, _ := args["content"].(string)
		f.mu.Lock()
		f.contexts[ref] = content
		f.mu.Unlock()
		payload = map[string]any{"ref": ref, "status": "stored", "project_path": args["project_path"]}
	case "fetch_context":
		var ref string
		if refs, ok := args["refs"].([]any); ok && len(refs) > 0 {
			ref, _ = refs[0].(string)
		}
		f.mu.Lock()
		content := f.contexts[ref]
		f.mu.Unlock()
		payload = map[string]any{
			"notes": []map[string]any{{"ref": ref, "content": content}},
		}
	case "store_memory":
		ref := fmt.Sprintf("mem_hub%04d", seq)
		line, _ := args["content"].(string)
		if line == "" {
			line = "hub memory entry"
		}
		f.mu.Lock()
		f.memories = append(f.memories, line)
		f.mu.Unlock()
		payload = map[string]any{"ref": ref, "status": "stored"}
	case "recall_memory":
		f.mu.Lock()
		mems := append([]string(nil), f.memories...)
		f.mu.Unlock()
		lines := make([]map[string]any, 0, len(mems))
		var formatted []string
		for i, m := range mems {
			lines = append(lines, map[string]any{"ref": fmt.Sprintf("mem_%d", i), "line": m})
			formatted = append(formatted, "- "+m)
		}
		payload = map[string]any{
			"formatted":   strings.Join(formatted, "\n"),
			"lines":       lines,
			"tokens_used": 42,
		}
	case "handoff":
		hofRef := fmt.Sprintf("hof_hub%04d", seq)
		f.mu.Lock()
		f.handoffs[hofRef] = "open"
		f.mu.Unlock()
		payload = map[string]any{"handoff": hofRef, "stub": "[handoff " + hofRef + "]"}
	case "open_handoff":
		hofRef, _ := args["handoff"].(string)
		payload = map[string]any{"handoff": hofRef, "session_id": hofRef + ".c1"}
	case "search_docs":
		payload = map[string]any{
			"results": []map[string]any{
				{
					"title":     "Hub Architecture Guide",
					"content":   "load_model runs on the hub doc cache",
					"path":      "docs/hub.md",
					"source_id": 1,
					"score":     0.95,
				},
			},
		}
	case "search_semantic":
		payload = map[string]any{
			"query":    args["query"],
			"doc_type": args["doc_type"],
			"results": []map[string]any{
				{"title": "Hub Semantic Doc", "content": "semantic doc hit", "path": "docs/sem.md", "score": 0.9},
			},
			"total": 1,
		}
	default:
		payload = map[string]any{"error": "unexpected hub call: " + name}
	}

	raw, _ := json.Marshal(payload)
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(JSONRPCResponse{
		JSONRPC: JSONRPCVersion,
		ID:      req.ID,
		Result: map[string]any{
			"content": []map[string]any{{"type": "text", "text": string(raw)}},
			"isError": false,
		},
	})
}

func TestPatternB_HubForwardingRetrieveAndOffload(t *testing.T) {
	origCfg := GetConfig()
	SetConfig(DefaultConfig())
	t.Cleanup(func() {
		SetConfig(origCfg)
		SetDefaultPathMap(nil)
		SetHubClient(nil)
	})

	// Index local code on the spoke (dbtest.Init is called inside indexedPython).
	project, _ := indexedPython(t, "clients.py", twoClientsPy)
	SetDefaultPathMap(nil)

	hubMock := newFakeHubServer()
	hubSrv := httptest.NewServer(hubMock)
	defer hubSrv.Close()

	hc, err := hubclient.New(hubclient.Config{
		URL:   hubSrv.URL,
		Token: "hub-secret",
	})
	require.NoError(t, err)
	SetHubClient(hc)

	spokeHandler := NewHandler()
	pmHeaders := map[string]string{
		pathmap.HeaderName: "/guestproj=" + project,
	}

	// 1. Stateful tools forward to Hub and rewrite response paths back to guest.
	status, res, txt := postMCPRequest(t, spokeHandler, pmHeaders, "store_context", map[string]any{
		"session_id":   "s-hub-1",
		"project_path": "/guestproj",
		"content":      "remembered plan",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "/guestproj")
	assert.NotContains(t, txt, project)

	var storeOut struct {
		Ref string `json:"ref"`
	}
	require.NoError(t, json.Unmarshal([]byte(txt), &storeOut))
	require.NotEmpty(t, storeOut.Ref)

	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "fetch_context", map[string]any{
		"refs": []string{storeOut.Ref},
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "remembered plan")

	// store_memory + recall_memory forwarding
	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "store_memory", map[string]any{
		"kind":    "fact",
		"subject": "hub",
		"content": "prefer hub memory for federated spokes",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)

	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "recall_memory", map[string]any{
		"query": "federated",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "prefer hub memory for federated spokes")

	// handoff + open_handoff forwarding
	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "handoff", map[string]any{
		"action":       "create",
		"session_id":   "s-parent",
		"project_path": "/guestproj",
		"brief":        "delegate work",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	var hofOut struct {
		Handoff string `json:"handoff"`
	}
	require.NoError(t, json.Unmarshal([]byte(txt), &hofOut))
	require.NotEmpty(t, hofOut.Handoff)

	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "open_handoff", map[string]any{
		"handoff": hofOut.Handoff,
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, hofOut.Handoff+".c1")

	// search_docs and search_semantic(doc_type=doc) forwarding
	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "search_docs", map[string]any{
		"query": "hub",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "Hub Architecture Guide")

	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "search_semantic", map[string]any{
		"query":    "hub",
		"doc_type": "doc",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "Hub Semantic Doc")

	// 2. retrieve combines local spoke code + hub memory + hub docs.
	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "retrieve", map[string]any{
		"query":          "load_model",
		"project_path":   "/guestproj",
		"include_memory": true,
		"include_docs":   true,
		"include_chunks": true,
		"output":         "json",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	var retr RetrieveResult
	require.NoError(t, json.Unmarshal([]byte(txt), &retr))
	assert.GreaterOrEqual(t, retr.Stats.CodeResults, 1, "expected local code chunks")
	assert.Equal(t, 1, retr.Stats.DocResults, "expected hub doc chunks")
	assert.Equal(t, 42, retr.Stats.MemoryTokens)
	assert.Equal(t, 1, retr.Stats.MemoryLines)
	assert.Contains(t, retr.Context, "## Agent memory")
	assert.Contains(t, retr.Context, "prefer hub memory for federated spokes")
	assert.Contains(t, retr.Context, "Hub Architecture Guide")

	// 3. Local codeResult.offload stores offloaded content on Hub.
	t.Setenv("AST_RESULT_OFFLOAD_THRESHOLD", "10")
	t.Setenv("AST_FEATURE_RESULT_OFFLOAD", "true")
	status, res, txt = postMCPRequest(t, spokeHandler, pmHeaders, "get_file_context", map[string]any{
		"file":         "/guestproj/clients.py",
		"project_path": "/guestproj",
		"session_id":   "s-offload",
		"mode":         "full",
		"output":       "text",
	})
	require.Equal(t, http.StatusOK, status)
	require.NotEqual(t, true, res["isError"], txt)
	assert.Contains(t, txt, "[ctx_hub")
	assert.NotContains(t, txt, project)

	hubMock.mu.Lock()
	calls := append([]string(nil), hubMock.calls...)
	hubMock.mu.Unlock()
	assert.Contains(t, calls, "store_context")
	assert.Contains(t, calls, "recall_memory")
	assert.Contains(t, calls, "search_docs")
	assert.NotContains(t, calls, "get_file_context", "code tools must execute locally on spoke")
}

func TestUnixSocketAuthBypassAndNonLoopbackRejection(t *testing.T) {
	dbtest.Init(t)
	origCfg := GetConfig()
	SetConfig(DefaultConfig())
	httpguard.SetAccessToken("secret")
	t.Cleanup(func() {
		httpguard.SetAccessToken("")
		SetConfig(origCfg)
		SetDefaultPathMap(nil)
		SetHubClient(nil)
	})

	coreHandler := httpguard.RequireMCPAuth(httpguard.MCPMiddleware("127.0.0.1", NewHandler()), "/health")

	// 1. Unwrapped non-loopback request without Bearer token is rejected with 401.
	reqBody, err := json.Marshal(JSONRPCRequest{
		JSONRPC: JSONRPCVersion,
		ID:      1,
		Method:  "ping",
	})
	require.NoError(t, err)
	tcpReq := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(reqBody))
	tcpReq.RemoteAddr = "198.51.100.42:43210"
	tcpReq.Header.Set("Content-Type", "application/json")
	tcpRec := httptest.NewRecorder()
	coreHandler.ServeHTTP(tcpRec, tcpReq)
	assert.Equal(t, http.StatusUnauthorized, tcpRec.Code)

	// 2. Unix socket wrapped with WrapUnixSocket succeeds without Bearer token.
	sockDir, err := os.MkdirTemp("/tmp", "dfmcp-*")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
	sockPath := filepath.Join(sockDir, "mcp.sock")

	unixLn, err := net.Listen("unix", sockPath)
	require.NoError(t, err)
	t.Cleanup(func() { _ = unixLn.Close() })

	srv := &http.Server{Handler: httpguard.WrapUnixSocket(coreHandler)}
	go func() { _ = srv.Serve(unixLn) }()
	t.Cleanup(func() { _ = srv.Close() })

	dialer := &net.Dialer{}
	client := &http.Client{
		Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return dialer.DialContext(ctx, "unix", sockPath)
			},
		},
	}

	httpReq, err := http.NewRequest(http.MethodPost, "http://unix/mcp", bytes.NewReader(reqBody))
	require.NoError(t, err)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(httpReq)
	require.NoError(t, err)
	defer resp.Body.Close()
	assert.Equal(t, http.StatusOK, resp.StatusCode)
}
