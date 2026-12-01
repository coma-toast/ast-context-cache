package embedder

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A local onnx aux embedder must not open an ONNX session until an aux worker embeds, so zero
// aux workers means no CoreML/ANE/GPU work on this machine.
func TestNewAuxEmbedderONNXIsLazyAndPinnedToAuxProvider(t *testing.T) {
	dir := t.TempDir()
	for _, f := range []string{"model.onnx", "tokenizer.json"} {
		if err := os.WriteFile(filepath.Join(dir, f), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv(AuxONNXProviderSetting, "cpu")
	raw, provider, err := newAuxEmbedder(Settings{Backend: "onnx"}, dir)
	if err != nil {
		t.Fatalf("newAuxEmbedder: %v", err)
	}
	le, ok := raw.(*LazyEmbedder)
	if !ok {
		t.Fatalf("aux onnx embedder is %T, want *LazyEmbedder", raw)
	}
	defer le.Stop()
	if provider != onnxProviderCPU || le.provider != onnxProviderCPU {
		t.Fatalf("provider = %q (lazy %q), want cpu", provider, le.provider)
	}
	if le.IsLoaded() || le.LoadedProvider() != "" {
		t.Fatal("aux embedder loaded an ONNX session before any embed call")
	}
}

func TestCurrentAuxStatusRemoteBackend(t *testing.T) {
	auxMu.Lock()
	prevRaw, prevB, prevM, prevP := auxRaw, auxBackend, auxModel, auxProvider
	auxRaw, auxBackend, auxModel, auxProvider = nil, "openai", "nomic", ""
	auxMu.Unlock()
	t.Cleanup(func() {
		auxMu.Lock()
		auxRaw, auxBackend, auxModel, auxProvider = prevRaw, prevB, prevM, prevP
		auxMu.Unlock()
	})
	st := CurrentAuxStatus()
	if st.Local || st.Loaded || st.Provider != "" || st.Device != "remote (openai)" {
		t.Fatalf("remote aux status = %+v", st)
	}
}

// Health and the dashboard read the aux status while a load (minutes for a first CoreML compile)
// or an embed holds le.mu; the status reads must not wait for it.
func TestLazyEmbedderStatusDoesNotBlockOnLoadLock(t *testing.T) {
	le := NewLazyWithProvider(t.TempDir(), onnxProviderCPU)
	defer le.Stop()
	le.mu.Lock()
	le.loading.Store(true)
	done := make(chan struct{})
	go func() {
		_ = le.LoadedProvider()
		_ = le.Loading()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		le.mu.Unlock()
		t.Fatal("LoadedProvider/Loading blocked on le.mu")
	}
	if !le.Loading() || le.LoadedProvider() != "" {
		t.Fatalf("loading=%v loaded=%q; want true, empty", le.Loading(), le.LoadedProvider())
	}
	le.mu.Unlock()
}
