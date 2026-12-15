package embedder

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
	"time"

	"github.com/coma-toast/dragonfly/internal/errs"
)

// HTTPEmbedder calls a service that matches ast-mcp’s POST /embed JSON: request {"texts":[...]} response {"embeddings":[[...float32]...]}.
// Use with a local sidecar, a proxy to OpenAI, Text Embeddings Inference, etc. Vectors must be 768 dimensions to match the vector index.
type HTTPEmbedder struct {
	URL      string
	Bearer   string
	client   *http.Client
	canceler *requestCanceler
}

// NewHTTPEmbedder creates a remote embedder. rawURL should be a full URL
// (e.g. http://127.0.0.1:9000/embed or unix:///tmp/dragonfly.sock).
func NewHTTPEmbedder(rawURL, bearer string) *HTTPEmbedder {
	return newHTTPEmbedder(rawURL, bearer, ResolveRemoteTimeout())
}

// NewHTTPEmbedderWithTransport creates a remote embedder with an explicit HTTP transport
// (for example a hubclient Unix-socket transport paired with hubclient.EmbedURL).
func NewHTTPEmbedderWithTransport(rawURL, bearer string, tr http.RoundTripper) *HTTPEmbedder {
	h := newHTTPEmbedder(rawURL, bearer, ResolveRemoteTimeout())
	if tr != nil {
		h.client.Transport = tr
	}
	return h
}

func newHTTPEmbedder(rawURL, bearer string, timeout time.Duration) *HTTPEmbedder {
	u := strings.TrimSpace(rawURL)
	if u == "" {
		u = "http://127.0.0.1:8080/embed"
	}
	if timeout <= 0 {
		timeout = DefaultHTTPEmbedTimeout
	}
	client := &http.Client{Timeout: timeout}
	if strings.HasPrefix(strings.ToLower(u), "unix://") {
		if parsed, err := url.Parse(u); err == nil && parsed.Host == "" && parsed.Path != "" {
			sockPath := strings.TrimSuffix(strings.TrimRight(parsed.Path, "/"), "/embed")
			if sockPath != "" {
				dialer := &net.Dialer{}
				client.Transport = &http.Transport{
					DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
						return dialer.DialContext(ctx, "unix", sockPath)
					},
				}
				u = "http://unix/embed"
			}
		}
	}
	return &HTTPEmbedder{
		URL:      u,
		Bearer:   strings.TrimSpace(bearer),
		client:   client,
		canceler: newRequestCanceler(),
	}
}

type httpEmbedReq struct {
	Texts []string `json:"texts"`
}

type httpEmbedResp struct {
	Embeddings [][]float32 `json:"embeddings"`
}

func (h *HTTPEmbedder) Embed(texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	trimmed := make([]string, len(texts))
	for i, t := range texts {
		trimmed[i] = TruncateRemoteEmbedInput(t)
	}
	body, err := json.Marshal(httpEmbedReq{Texts: trimmed})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(h.canceler.Context(), http.MethodPost, h.URL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if h.Bearer != "" {
		req.Header.Set("Authorization", "Bearer "+h.Bearer)
	}
	resp, err := h.client.Do(req)
	if err != nil {
		return nil, errs.WrapMessage("embed http", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, FormatHTTPError("embed http", resp.StatusCode, resp.Status, raw)
	}
	var out httpEmbedResp
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, errs.WrapMessage("failed to decode embed response json", err)
	}
	if len(out.Embeddings) != len(trimmed) {
		return nil, errs.New("embed returned wrong vector count", "vectors", len(out.Embeddings), "inputs", len(trimmed))
	}
	if err := checkDims(out.Embeddings, GetActiveDim()); err != nil {
		return nil, err
	}
	return out.Embeddings, nil
}

func (h *HTTPEmbedder) EmbedSingle(text string) ([]float32, error) {
	vecs, err := h.Embed([]string{text})
	if err != nil {
		return nil, err
	}
	if len(vecs) == 0 {
		return nil, errs.New("embed returned empty result")
	}
	return vecs[0], nil
}

func (h *HTTPEmbedder) CancelInFlight() {
	h.canceler.CancelInFlight()
}

func truncateForErr(b []byte, n int) string {
	s := string(b)
	if len(s) > n {
		return s[:n] + "…"
	}
	return s
}

func checkDims(emb [][]float32, want int) error {
	for i, v := range emb {
		if len(v) != want {
			return errs.New(fmt.Sprintf("embedding[%d] has %d dimensions (expected %d for this index; re-embed or match backend to %d-dim model)",
				i, len(v), want, want), "index", i, "dims", len(v), "want_dims", want)
		}
		NormalizeL2(emb[i])
	}
	return nil
}
