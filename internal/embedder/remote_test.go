package embedder

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestHTTPEmbedder_Success(t *testing.T) {
	ActiveDim = 768
	vec := make([]float32, 768)
	for i := range vec {
		vec[i] = 1
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(httpEmbedResp{Embeddings: [][]float32{vec}})
	}))
	defer srv.Close()
	SetActive("http", "test", 768, "test", srv.URL)
	h := NewHTTPEmbedder(srv.URL, "")
	out, err := h.Embed([]string{"a"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || len(out[0]) != 768 {
		t.Fatalf("bad shape: %d x %d", len(out), len(out[0]))
	}
}

func TestHTTPEmbedder_WrongDim(t *testing.T) {
	ActiveDim = 768
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(httpEmbedResp{Embeddings: [][]float32{make([]float32, 12)}})
	}))
	defer srv.Close()
	SetActive("http", "test", 768, "test", srv.URL)
	h := NewHTTPEmbedder(srv.URL, "")
	_, err := h.Embed([]string{"a"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestOllamaEmbedder_Parse(t *testing.T) {
	ActiveDim = 768
	vec := make([]float32, 768)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(ollamaEmbedResp{Embeddings: [][]float32{vec}})
	}))
	defer srv.Close()
	SetActive("ollama", "nomic-embed-text", 768, "ollama", srv.URL)
	o := NewOllamaEmbedder(srv.URL, "m")
	out, err := o.postEmbed([]string{"x"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 {
		t.Fatal(len(out))
	}
}

func TestHTTPEmbedder_UnixSocket(t *testing.T) {
	ActiveDim = 768
	vec := make([]float32, 768)
	vec[0] = 1

	// Use /tmp directly so macOS sun_path stays well under 104 bytes.
	dir, err := os.MkdirTemp("/tmp", "dfemb-*")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	sockPath := filepath.Join(dir, "embed.sock")

	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })

	var gotPaths []string
	var gotAuth string
	srv := &http.Server{
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotPaths = append(gotPaths, r.URL.Path)
			gotAuth = r.Header.Get("Authorization")
			_ = json.NewEncoder(w).Encode(httpEmbedResp{Embeddings: [][]float32{vec}})
		}),
	}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() { _ = srv.Close() })

	SetActive("http", "test", 768, "http", "unix://"+sockPath)

	h := NewHTTPEmbedder("unix://"+sockPath, "tok-unix")
	out, err := h.Embed([]string{"hello"})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || len(out[0]) != 768 {
		t.Fatalf("bad shape: %d", len(out))
	}
	if gotAuth != "Bearer tok-unix" {
		t.Fatalf("auth = %q, want Bearer tok-unix", gotAuth)
	}

	hWithEmbedSuffix := NewHTTPEmbedder("unix://"+sockPath+"/embed", "")
	if _, err := hWithEmbedSuffix.Embed([]string{"hello2"}); err != nil {
		t.Fatal(err)
	}

	dialer := &net.Dialer{}
	tr := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, "unix", sockPath)
		},
	}
	hTransport := NewHTTPEmbedderWithTransport("http://unix/embed", "", tr)
	if _, err := hTransport.Embed([]string{"hello3"}); err != nil {
		t.Fatal(err)
	}

	if len(gotPaths) != 3 {
		t.Fatalf("got %d requests, want 3", len(gotPaths))
	}
	for i, p := range gotPaths {
		if p != "/embed" {
			t.Fatalf("request %d path = %q, want /embed", i, p)
		}
	}
}
