// Package hubclient implements an HTTP and Unix-socket MCP client for Pattern B
// federated Dragonfly mode, forwarding tool calls, health checks, context
// offloads, memory recalls, and doc searches to a central Dragonfly hub.
package hubclient

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"sync/atomic"
	"time"

	"github.com/coma-toast/dragonfly/internal/errs"
)

const (
	// DefaultTimeout is applied when Config.Timeout is zero or negative.
	DefaultTimeout = 60 * time.Second

	maxResponseBytes  = 16 << 20
	maxErrorBodyBytes = 256
)

// Config configures a federated Dragonfly hub Client.
type Config struct {
	URL     string
	Token   string
	PathMap string
	Timeout time.Duration
}

// ToolResult holds a decoded MCP tools/call result payload.
type ToolResult struct {
	Content []map[string]any `json:"content"`
	IsError bool             `json:"isError,omitempty"`
	Meta    map[string]any   `json:"_meta,omitempty"`
}

// DocHit represents a single cached documentation hit returned by search_docs.
type DocHit struct {
	Title    string  `json:"title"`
	Content  string  `json:"content"`
	Path     string  `json:"path,omitempty"`
	SourceID int     `json:"source_id"`
	Score    float64 `json:"score"`
}

// Client calls a remote or Unix-socket Dragonfly hub over HTTP.
type Client struct {
	baseURL    string
	displayURL string
	socketPath string
	token      string
	pathMap    string
	transport  *http.Transport
	http       *http.Client
	nextID     atomic.Int64
}

type rpcRequest struct {
	JSONRPC string     `json:"jsonrpc"`
	ID      int64      `json:"id"`
	Method  string     `json:"method"`
	Params  callParams `json:"params"`
}

type callParams struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Data    any    `json:"data,omitempty"`
}

type rpcResponse struct {
	JSONRPC string      `json:"jsonrpc"`
	ID      any         `json:"id"`
	Result  *ToolResult `json:"result,omitempty"`
	Error   *rpcError   `json:"error,omitempty"`
}

// New validates cfg and constructs a Client targeting an HTTP, HTTPS, or Unix-socket hub.
func New(cfg Config) (*Client, error) {
	rawURL := strings.TrimSpace(cfg.URL)
	if rawURL == "" {
		return nil, errs.New("hub url is required")
	}

	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, errs.WrapMessage("invalid hub url", err)
	}

	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = DefaultTimeout
	}

	c := &Client{
		token:   strings.TrimSpace(cfg.Token),
		pathMap: strings.TrimSpace(cfg.PathMap),
	}

	scheme := strings.ToLower(parsed.Scheme)
	switch scheme {
	case "http", "https":
		if parsed.Host == "" {
			return nil, errs.New("hub url missing host")
		}
		parsed.Scheme = scheme
		parsed.User = nil
		parsed.RawQuery = ""
		parsed.Fragment = ""
		parsed.Path = trimHubPath(parsed.Path)
		parsed.RawPath = ""
		norm := strings.TrimRight(parsed.String(), "/")
		c.baseURL = norm
		c.displayURL = norm
		c.http = &http.Client{Timeout: timeout}
	case "unix":
		if parsed.Host != "" {
			return nil, errs.New("unix hub url must use unix:///path/to.sock format")
		}
		sockPath := trimHubPath(parsed.Path)
		if sockPath == "" {
			return nil, errs.New("unix hub url missing socket path")
		}
		dialer := &net.Dialer{}
		tr := &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return dialer.DialContext(ctx, "unix", sockPath)
			},
		}
		c.socketPath = sockPath
		c.baseURL = "http://unix"
		c.displayURL = "unix://" + sockPath
		c.transport = tr
		c.http = &http.Client{Timeout: timeout, Transport: tr}
	default:
		return nil, errs.New(fmt.Sprintf("unsupported hub url scheme %q", parsed.Scheme), "scheme", parsed.Scheme)
	}

	return c, nil
}

func trimHubPath(p string) string {
	p = strings.TrimRight(p, "/")
	p = strings.TrimSuffix(p, "/mcp")
	return strings.TrimRight(p, "/")
}

// URL returns the normalized base URL (or unix:///... for socket) without any token.
func (c *Client) URL() string {
	if c == nil {
		return ""
	}
	return c.displayURL
}

// EmbedURL returns the hub's /embed endpoint URL.
func (c *Client) EmbedURL() string {
	if c == nil {
		return ""
	}
	return c.baseURL + "/embed"
}

// Token returns the configured bearer token.
func (c *Client) Token() string {
	if c == nil {
		return ""
	}
	return c.token
}

// IsUnixSocket reports whether the client connects over a Unix domain socket.
func (c *Client) IsUnixSocket() bool {
	return c != nil && c.socketPath != ""
}

// Transport returns the custom HTTP transport for Unix sockets, or nil for standard TCP/TLS.
func (c *Client) Transport() http.RoundTripper {
	if c == nil || c.transport == nil {
		return nil
	}
	return c.transport
}

// DoRequest sends an authenticated HTTP request to path relative to the hub base URL.
func (c *Client) DoRequest(ctx context.Context, method, path string, body []byte, headers map[string]string) (int, []byte, error) {
	if c == nil {
		return 0, nil, errs.New("hub client is nil")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if !strings.HasPrefix(path, "/") {
		path = "/" + path
	}
	var bodyReader io.Reader
	if body != nil {
		bodyReader = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, bodyReader)
	if err != nil {
		return 0, nil, errs.WrapMessage("build hub request", err, "method", method, "path", path)
	}
	if c.token != "" {
		req.Header.Set("Authorization", "Bearer "+c.token)
	}
	if c.pathMap != "" {
		req.Header.Set("X-Dragonfly-Path-Map", c.pathMap)
	}
	for k, v := range headers {
		if v == "" {
			req.Header.Del(k)
			continue
		}
		req.Header.Set(k, v)
	}

	resp, err := c.http.Do(req)
	if err != nil {
		return 0, nil, errs.WrapMessage("hub request failed", err, "method", method, "path", path)
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBytes))
	if err != nil {
		return resp.StatusCode, nil, errs.WrapMessage("read hub response", err, "method", method, "path", path)
	}
	return resp.StatusCode, raw, nil
}

// CallTool invokes an MCP tool on the hub via JSON-RPC 2.0 POST /mcp.
func (c *Client) CallTool(ctx context.Context, toolName string, args map[string]any, pathMapHeader string) (ToolResult, error) {
	if c == nil {
		return ToolResult{}, errs.New("hub client is nil")
	}
	if args == nil {
		args = map[string]any{}
	}
	reqID := c.nextID.Add(1)
	payload, err := json.Marshal(rpcRequest{
		JSONRPC: "2.0",
		ID:      reqID,
		Method:  "tools/call",
		Params: callParams{
			Name:      toolName,
			Arguments: args,
		},
	})
	if err != nil {
		return ToolResult{}, errs.WrapMessage("encode hub tool request", err, "tool", toolName)
	}

	headers := map[string]string{
		"Content-Type": "application/json",
		"Accept":       "application/json",
	}
	if pm := mergePathMap(c.pathMap, pathMapHeader); pm != "" {
		headers["X-Dragonfly-Path-Map"] = pm
	}

	status, raw, err := c.DoRequest(ctx, http.MethodPost, "/mcp", payload, headers)
	if err != nil {
		return ToolResult{}, err
	}
	if status < 200 || status >= 300 {
		return ToolResult{}, c.formatHTTPStatusError(fmt.Sprintf("hub tool %s", toolName), status, raw, "tool", toolName)
	}

	var rpc rpcResponse
	if err := json.Unmarshal(raw, &rpc); err != nil {
		return ToolResult{}, errs.WrapMessage(fmt.Sprintf("hub tool %s: invalid json response", toolName), err, "tool", toolName)
	}
	if rpc.Error != nil {
		return ToolResult{}, errs.New(
			fmt.Sprintf("hub tool %s: rpc error %d: %s", toolName, rpc.Error.Code, rpc.Error.Message),
			"tool", toolName, "code", rpc.Error.Code,
		)
	}
	if rpc.Result == nil {
		return ToolResult{}, errs.New(fmt.Sprintf("hub tool %s: missing result", toolName), "tool", toolName)
	}
	return *rpc.Result, nil
}

// Health fetches GET <base>/health from the hub.
func (c *Client) Health(ctx context.Context) (map[string]any, error) {
	status, raw, err := c.DoRequest(ctx, http.MethodGet, "/health", nil, map[string]string{
		"Accept": "application/json",
	})
	if err != nil {
		return nil, err
	}
	if status < 200 || status >= 300 {
		return nil, c.formatHTTPStatusError("hub health", status, raw)
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, errs.WrapMessage("hub health: invalid json response", err)
	}
	return out, nil
}

// StoreOffload stores an offloaded tool result on the hub via store_context and returns its ctx_* ref.
func (c *Client) StoreOffload(ctx context.Context, sessionID, projectPath, content, tool, target string) (string, error) {
	tags := "offload"
	if tool != "" {
		tags = "offload," + tool
	}
	args := map[string]any{
		"session_id": sessionID,
		"content":    content,
		"kind":       "offload",
		"tags":       tags,
	}
	if projectPath != "" {
		args["project_path"] = projectPath
	}
	if label := strings.TrimSpace(tool + " " + target); label != "" {
		args["label"] = label
	}

	res, err := c.CallTool(ctx, "store_context", args, "")
	if err != nil {
		return "", err
	}
	text, err := extractToolText(res, "store_context")
	if err != nil {
		return "", err
	}

	var out struct {
		Ref   string `json:"ref"`
		Error string `json:"error"`
	}
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		return "", errs.WrapMessage("store_context: invalid result json", err)
	}
	if out.Error != "" {
		return "", errs.New("store_context failed: "+out.Error, "tool", "store_context")
	}
	if out.Ref == "" {
		return "", errs.New("store_context response missing ref", "tool", "store_context")
	}
	return out.Ref, nil
}

// RecallMemory queries recall_memory on the hub and returns formatted text, line count, and tokens used.
func (c *Client) RecallMemory(ctx context.Context, query, sessionID, projectPath string, tokenBudget int) (formatted string, lines int, tokensUsed int, err error) {
	args := map[string]any{}
	if query != "" {
		args["query"] = query
	}
	if sessionID != "" {
		args["session_id"] = sessionID
	}
	if projectPath != "" {
		args["project_path"] = projectPath
	}
	if tokenBudget > 0 {
		args["token_budget"] = tokenBudget
	}

	res, err := c.CallTool(ctx, "recall_memory", args, "")
	if err != nil {
		return "", 0, 0, err
	}
	text, err := extractToolText(res, "recall_memory")
	if err != nil {
		return "", 0, 0, err
	}

	var out struct {
		Formatted  string          `json:"formatted"`
		Lines      json.RawMessage `json:"lines"`
		TokensUsed int             `json:"tokens_used"`
		Error      string          `json:"error"`
	}
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		return "", 0, 0, errs.WrapMessage("recall_memory: invalid result json", err)
	}
	if out.Error != "" {
		return "", 0, 0, errs.New("recall_memory failed: "+out.Error, "tool", "recall_memory")
	}

	formatted = out.Formatted
	lines, compactFormatted, err := parseRecallLines(out.Lines)
	if err != nil {
		return "", 0, 0, errs.WrapMessage("recall_memory: invalid lines field", err)
	}
	if formatted == "" && compactFormatted != "" {
		formatted = compactFormatted
	}
	return formatted, lines, out.TokensUsed, nil
}

// SearchDocs queries search_docs on the hub and returns parsed documentation hits.
func (c *Client) SearchDocs(ctx context.Context, query string, limit int) ([]DocHit, error) {
	args := map[string]any{
		"query": query,
	}
	if limit > 0 {
		args["limit"] = limit
	}

	res, err := c.CallTool(ctx, "search_docs", args, "")
	if err != nil {
		return nil, err
	}
	text, err := extractToolText(res, "search_docs")
	if err != nil {
		return nil, err
	}

	var out struct {
		Results []DocHit `json:"results"`
		Error   string   `json:"error"`
	}
	if err := json.Unmarshal([]byte(text), &out); err != nil {
		return nil, errs.WrapMessage("search_docs: invalid result json", err)
	}
	if out.Error != "" {
		return nil, errs.New("search_docs failed: "+out.Error, "tool", "search_docs")
	}
	return out.Results, nil
}

func mergePathMap(base, override string) string {
	base = strings.TrimSpace(base)
	override = strings.TrimSpace(override)
	switch {
	case base != "" && override != "":
		return base + "," + override
	case override != "":
		return override
	default:
		return base
	}
}

func (c *Client) formatHTTPStatusError(prefix string, status int, body []byte, kv ...any) error {
	detail := strings.TrimSpace(string(body))
	if c.token != "" && detail != "" {
		detail = strings.ReplaceAll(detail, c.token, "[REDACTED]")
	}
	if len(detail) > maxErrorBodyBytes {
		detail = detail[:maxErrorBodyBytes] + "…"
	}
	fields := append([]any{"status_code", status}, kv...)
	if detail == "" {
		return errs.New(fmt.Sprintf("%s: http %d", prefix, status), fields...)
	}
	return errs.New(fmt.Sprintf("%s: http %d: %s", prefix, status, detail), fields...)
}

func extractToolText(res ToolResult, toolName string) (string, error) {
	var text string
	if len(res.Content) > 0 {
		text, _ = res.Content[0]["text"].(string)
	}
	if res.IsError {
		detail := strings.TrimSpace(text)
		if len(detail) > maxErrorBodyBytes {
			detail = detail[:maxErrorBodyBytes] + "…"
		}
		if detail == "" {
			return "", errs.New(fmt.Sprintf("hub tool %s returned an error", toolName), "tool", toolName)
		}
		return "", errs.New(fmt.Sprintf("hub tool %s error: %s", toolName, detail), "tool", toolName)
	}
	if len(res.Content) == 0 || text == "" {
		return "", errs.New(fmt.Sprintf("hub tool %s returned empty content", toolName), "tool", toolName)
	}
	return text, nil
}

func parseRecallLines(raw json.RawMessage) (int, string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return 0, "", nil
	}
	if trimmed[0] == '[' {
		var items []struct {
			Line string `json:"line"`
		}
		if err := json.Unmarshal(trimmed, &items); err != nil {
			return 0, "", err
		}
		var bullets []string
		for _, item := range items {
			if item.Line != "" {
				bullets = append(bullets, "- "+item.Line)
			}
		}
		return len(items), strings.Join(bullets, "\n"), nil
	}
	var count int
	if err := json.Unmarshal(trimmed, &count); err != nil {
		return 0, "", err
	}
	return count, "", nil
}
