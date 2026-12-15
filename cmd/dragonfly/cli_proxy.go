package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/coma-toast/dragonfly/internal/pathmap"
)

const (
	defaultProxyListen  = "127.0.0.1:7821"
	proxyShutdownWindow = 5 * time.Second
)

const proxyUsage = `usage:
  dragonfly proxy --remote URL [flags]

Forward local MCP requests to a remote Dragonfly server over HTTP, HTTPS, or a
Unix domain socket, optionally injecting Bearer auth and X-Dragonfly-Path-Map.`

type stringSliceFlag []string

func (s *stringSliceFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *stringSliceFlag) Set(value string) error {
	*s = append(*s, value)
	return nil
}

type proxyConfig struct {
	target    *url.URL
	transport http.RoundTripper
	token     string
	mapper    *pathmap.Mapper
	listen    string
	stdio     bool
	remoteRaw string
}

// runProxy implements "dragonfly proxy", either as a local HTTP reverse proxy
// (default) or a newline-delimited JSON-RPC stdio bridge (--stdio).
func runProxy(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	return runProxyWithContext(ctx, args, stdin, stdout, stderr)
}

func runProxyWithContext(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	cfg, code, done := parseProxyArgs(args, stdout, stderr)
	if done {
		return code
	}
	if cfg.stdio {
		return runStdioProxy(ctx, cfg, stdin, stdout, stderr)
	}
	return runHTTPProxy(ctx, cfg, stderr)
}

func parseProxyArgs(args []string, stdout, stderr io.Writer) (proxyConfig, int, bool) {
	fs := flag.NewFlagSet("proxy", flag.ContinueOnError)
	fs.SetOutput(stderr)

	remoteDefault := firstNonEmptyEnv("DRAGONFLY_REMOTE_URL", "AST_REMOTE_URL")
	remoteFlag := fs.String("remote", remoteDefault, "Remote server base URL (http://, https://, or unix:///abs/path.sock; env DRAGONFLY_REMOTE_URL / AST_REMOTE_URL)")
	// Keep token flag default empty so PrintDefaults never prints a secret from env.
	tokenFlag := fs.String("token", "", "Access token (env DRAGONFLY_ACCESS_TOKEN / AST_ACCESS_TOKEN)")
	tokenFileFlag := fs.String("token-file", "", "Path to file containing access token")
	listenFlag := fs.String("listen", defaultProxyListen, "Local address to listen on in HTTP proxy mode")
	stdioFlag := fs.Bool("stdio", false, "Bridge newline-delimited JSON-RPC on stdin/stdout to <remote>/mcp")
	var pathMapFlags stringSliceFlag
	fs.Var(&pathMapFlags, "path-map", "Guest=host path mapping rules (repeatable; env DRAGONFLY_PATH_MAP / AST_PATH_MAP)")

	fs.Usage = func() {
		w := fs.Output()
		fmt.Fprintln(w, proxyUsage)
		fmt.Fprintln(w)
		fs.PrintDefaults()
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fs.SetOutput(stdout)
			fs.Usage()
			return proxyConfig{}, exitOK, true
		}
		return proxyConfig{}, exitError, true
	}

	target, transport, err := parseRemoteTarget(*remoteFlag)
	if err != nil {
		fmt.Fprintf(stderr, "invalid --remote: %v\n", err)
		return proxyConfig{}, exitError, true
	}

	token, err := resolveProxyToken(*tokenFlag, *tokenFileFlag)
	if err != nil {
		fmt.Fprintf(stderr, "failed to load token: %v\n", err)
		return proxyConfig{}, exitError, true
	}

	mapper, err := resolveProxyPathMap(pathMapFlags)
	if err != nil {
		fmt.Fprintf(stderr, "invalid --path-map: %v\n", err)
		return proxyConfig{}, exitError, true
	}

	listen := strings.TrimSpace(*listenFlag)
	if !*stdioFlag && listen == "" {
		fmt.Fprintln(stderr, "invalid --listen: address must not be empty")
		return proxyConfig{}, exitError, true
	}

	return proxyConfig{
		target:    target,
		transport: transport,
		token:     token,
		mapper:    mapper,
		listen:    listen,
		stdio:     *stdioFlag,
		remoteRaw: strings.TrimSpace(*remoteFlag),
	}, exitOK, false
}

func firstNonEmptyEnv(keys ...string) string {
	for _, k := range keys {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	return ""
}

func resolveProxyToken(tokenFlag, tokenFileFlag string) (string, error) {
	tok := strings.TrimSpace(tokenFlag)
	tokFile := strings.TrimSpace(tokenFileFlag)
	if tok != "" && tokFile != "" {
		return "", errors.New("cannot specify both --token and --token-file")
	}
	if tok != "" {
		return tok, nil
	}
	if tokFile != "" {
		data, err := os.ReadFile(tokFile)
		if err != nil {
			return "", err
		}
		return strings.TrimSpace(string(data)), nil
	}
	return firstNonEmptyEnv("DRAGONFLY_ACCESS_TOKEN", "AST_ACCESS_TOKEN"), nil
}

func resolveProxyPathMap(flagValues []string) (*pathmap.Mapper, error) {
	var mapper *pathmap.Mapper
	if envRaw := firstNonEmptyEnv("DRAGONFLY_PATH_MAP", "AST_PATH_MAP"); envRaw != "" {
		m, err := pathmap.Parse(envRaw)
		if err != nil {
			return nil, err
		}
		mapper = pathmap.Merge(mapper, m)
	}
	for _, raw := range flagValues {
		m, err := pathmap.Parse(raw)
		if err != nil {
			return nil, err
		}
		mapper = pathmap.Merge(mapper, m)
	}
	return mapper, nil
}

func parseRemoteTarget(raw string) (*url.URL, http.RoundTripper, error) {
	trimmed := normalizeRemoteURL(raw)
	if trimmed == "" {
		return nil, nil, errors.New("URL is required (use --remote or DRAGONFLY_REMOTE_URL)")
	}
	u, err := url.Parse(trimmed)
	if err != nil {
		return nil, nil, err
	}
	switch strings.ToLower(u.Scheme) {
	case "http", "https":
		if u.Host == "" {
			return nil, nil, errors.New("missing host in remote URL")
		}
		u.RawQuery = ""
		u.Fragment = ""
		return u, http.DefaultTransport, nil
	case "unix":
		sockPath := u.Path
		if u.Host != "" || sockPath == "" || !filepath.IsAbs(sockPath) || sockPath == "/" {
			return nil, nil, errors.New("unix URL must use an absolute socket path (unix:///abs/path.sock)")
		}
		dialer := &net.Dialer{Timeout: 10 * time.Second}
		tr := &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return dialer.DialContext(ctx, "unix", sockPath)
			},
		}
		return &url.URL{Scheme: "http", Host: "unix"}, tr, nil
	default:
		return nil, nil, fmt.Errorf("unsupported scheme %q (expected http, https, or unix)", u.Scheme)
	}
}

func normalizeRemoteURL(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.TrimRight(s, "/")
	if strings.HasSuffix(s, "/mcp") {
		s = strings.TrimSuffix(s, "/mcp")
		s = strings.TrimRight(s, "/")
	}
	return s
}

func newProxyHandler(cfg proxyConfig) http.Handler {
	rp := &httputil.ReverseProxy{
		FlushInterval: -1,
		Transport:     cfg.transport,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(cfg.target)
			pr.Out.Host = cfg.target.Host
			if cfg.token != "" && pr.Out.Header.Get("Authorization") == "" {
				pr.Out.Header.Set("Authorization", "Bearer "+cfg.token)
			}
			reqMapper := pathmap.ParseHeaders(pr.In.Header.Values(pathmap.HeaderName))
			if merged := pathmap.Merge(cfg.mapper, reqMapper); merged != nil {
				pr.Out.Header.Set(pathmap.HeaderName, merged.FormatHeader())
			} else {
				pr.Out.Header.Del(pathmap.HeaderName)
			}
		},
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			logger.Warn("Proxy upstream error", "method", r.Method, "path", r.URL.Path, "error", err)
			http.Error(w, "bad gateway", http.StatusBadGateway)
		},
	}

	mux := http.NewServeMux()
	mux.Handle("/mcp", rp)
	mux.Handle("/health", rp)
	mux.Handle("/embed", rp)
	mux.Handle("/embed/health", rp)
	return mux
}

func runHTTPProxy(ctx context.Context, cfg proxyConfig, stderr io.Writer) int {
	ln, err := net.Listen("tcp", cfg.listen)
	if err != nil {
		fmt.Fprintf(stderr, "failed to listen on %s: %v\n", cfg.listen, err)
		return exitError
	}
	srv := &http.Server{
		Handler:           newProxyHandler(cfg),
		ReadHeaderTimeout: 30 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- srv.Serve(ln)
	}()

	fmt.Fprintf(stderr, "dragonfly proxy listening on http://%s\n", ln.Addr().String())

	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), proxyShutdownWindow)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
		if tr, ok := cfg.transport.(*http.Transport); ok {
			tr.CloseIdleConnections()
		}
		return exitOK
	case err := <-errCh:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(stderr, "proxy server error: %v\n", err)
			return exitError
		}
		return exitOK
	}
}

func runStdioProxy(ctx context.Context, cfg proxyConfig, stdin io.Reader, stdout, stderr io.Writer) int {
	client := &http.Client{Transport: cfg.transport}
	if tr, ok := cfg.transport.(*http.Transport); ok {
		defer tr.CloseIdleConnections()
	}

	endpoint := strings.TrimRight(cfg.target.String(), "/") + "/mcp"
	pathMapHeader := cfg.mapper.FormatHeader()

	reader := bufio.NewReaderSize(stdin, 64*1024)
	var sessionID string

	for {
		lineBytes, err := reader.ReadBytes('\n')
		trimmed := bytes.TrimSpace(lineBytes)
		if len(trimmed) > 0 {
			nextSession, sendErr := forwardStdioLine(ctx, client, endpoint, cfg.token, pathMapHeader, sessionID, trimmed, stdout, stderr)
			if nextSession != "" {
				sessionID = nextSession
			}
			if sendErr != nil {
				fmt.Fprintf(stderr, "proxy stdio request error: %v\n", sendErr)
				if ctx.Err() != nil {
					return exitOK
				}
				return exitError
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return exitOK
			}
			fmt.Fprintf(stderr, "proxy stdin read error: %v\n", err)
			return exitError
		}
	}
}

func forwardStdioLine(
	ctx context.Context,
	client *http.Client,
	endpoint string,
	token string,
	pathMapHeader string,
	sessionID string,
	payload []byte,
	stdout io.Writer,
	stderr io.Writer,
) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	if pathMapHeader != "" {
		req.Header.Set(pathmap.HeaderName, pathMapHeader)
	}
	if sessionID != "" {
		req.Header.Set("Mcp-Session-Id", sessionID)
	}

	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	nextSession := resp.Header.Get("Mcp-Session-Id")
	if resp.StatusCode == http.StatusAccepted {
		_, _ = io.Copy(io.Discard, resp.Body)
		return nextSession, nil
	}

	contentType := strings.ToLower(resp.Header.Get("Content-Type"))
	if strings.Contains(contentType, "text/event-stream") {
		if err := forwardSSELines(resp.Body, stdout); err != nil {
			return nextSession, err
		}
		return nextSession, nil
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nextSession, err
	}
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 {
		if resp.StatusCode >= http.StatusBadRequest {
			fmt.Fprintf(stderr, "upstream returned HTTP %d with empty body\n", resp.StatusCode)
		}
		return nextSession, nil
	}
	if err := writeJSONLine(stdout, trimmed); err != nil {
		return nextSession, err
	}
	return nextSession, nil
}

func forwardSSELines(r io.Reader, stdout io.Writer) error {
	br := bufio.NewReader(r)
	for {
		line, err := br.ReadBytes('\n')
		trimmed := bytes.TrimSpace(line)
		if bytes.HasPrefix(trimmed, []byte("data:")) {
			data := bytes.TrimSpace(bytes.TrimPrefix(trimmed, []byte("data:")))
			if len(data) > 0 && data[0] == '{' {
				if werr := writeJSONLine(stdout, data); werr != nil {
					return werr
				}
			}
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return nil
			}
			return err
		}
	}
}

func writeJSONLine(w io.Writer, raw []byte) error {
	var compacted bytes.Buffer
	if json.Compact(&compacted, raw) == nil {
		compacted.WriteByte('\n')
		_, err := w.Write(compacted.Bytes())
		return err
	}
	line := make([]byte, len(raw)+1)
	copy(line, raw)
	line[len(raw)] = '\n'
	_, err := w.Write(line)
	return err
}
