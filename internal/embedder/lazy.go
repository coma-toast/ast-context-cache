package embedder

import (
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/errs"
	"github.com/coma-toast/ast-context-cache/internal/realtime"
)

type LazyEmbedder struct {
	mu       sync.Mutex
	modelDir string
	// provider, when set, is the execution provider to load with; empty follows EMBED_ONNX_PROVIDER.
	provider string
	// loadedProv and loading mirror the session state without le.mu, which is held for a whole
	// load (minutes for a first CoreML compile) and every embed: status readers must not block.
	loadedProv atomic.Value // string; "" when nothing is loaded
	loading    atomic.Bool
	inner      *Embedder
	lastUsed   time.Time
	stopIdle   chan struct{}
	stopped    bool
}

var errEmbedderStopped = errs.New("embedder stopped")

func NewLazy(modelDir string) *LazyEmbedder {
	le := &LazyEmbedder{modelDir: modelDir, stopIdle: make(chan struct{})}
	go le.idleLoop()
	return le
}

// NewLazyWithProvider is NewLazy pinned to one execution provider (the aux catch-up embedder).
func NewLazyWithProvider(modelDir, provider string) *LazyEmbedder {
	le := &LazyEmbedder{modelDir: modelDir, provider: provider, stopIdle: make(chan struct{})}
	go le.idleLoop()
	return le
}

// getLocked returns the loaded embedder, lazy-loading it if necessary. The
// caller must already hold le.mu — for the whole duration of the actual
// Embed/EmbedSingle call, not just for fetching the pointer. Releasing the
// lock right after fetching le.inner (the previous behavior) let idleLoop's
// ticker acquire le.mu and Close() the same *Embedder instance while a caller
// was still mid-call on it, a use-after-close race for a large in-flight batch.
func (le *LazyEmbedder) getLocked() (*Embedder, error) {
	// A stopped embedder must not lazy-load a fresh ONNX session behind the restart or
	// swap that stopped it (and its idle loop is gone, so it would never unload).
	if le.stopped {
		return nil, errEmbedderStopped
	}
	le.lastUsed = time.Now()
	if le.inner != nil {
		return le.inner, nil
	}
	provider := le.provider
	if provider == "" {
		provider = ONNXProvider()
	}
	logger.Info("Lazy-loading embedder", "model_dir", le.modelDir, "provider", provider)
	le.loading.Store(true)
	realtime.Notify(realtime.HealthBar)
	e, err := NewWithProvider(le.modelDir, provider)
	le.loading.Store(false)
	if err != nil {
		return nil, err
	}
	le.inner = e
	le.loadedProv.Store(e.Provider())
	// Restart the idle clock: a first CoreML compile can outlast idle_unload_minutes, and the
	// idle loop would otherwise unload the session the moment it opened.
	le.lastUsed = time.Now()
	logger.Info("Embedder loaded", "model", ModelName, "dims", Dimensions, "provider", e.Provider(), "device", ONNXProviderDevice(e.Provider()))
	realtime.Notify(realtime.HealthBar)
	return e, nil
}

// touchLocked marks the session used at the end of a call, so a long batch doesn't count as idle.
func (le *LazyEmbedder) touchLocked() {
	le.lastUsed = time.Now()
}

func (le *LazyEmbedder) Embed(texts []string) ([][]float32, error) {
	le.mu.Lock()
	defer le.mu.Unlock()
	defer le.touchLocked()
	e, err := le.getLocked()
	if err != nil {
		return nil, err
	}
	return e.Embed(texts)
}

func (le *LazyEmbedder) EmbedSingle(text string) ([]float32, error) {
	le.mu.Lock()
	defer le.mu.Unlock()
	defer le.touchLocked()
	e, err := le.getLocked()
	if err != nil {
		return nil, err
	}
	return e.EmbedSingle(text)
}

// LoadedProvider returns the provider of the loaded session, or "" when nothing is loaded.
// It never waits on an in-progress load or embed.
func (le *LazyEmbedder) LoadedProvider() string {
	v, _ := le.loadedProv.Load().(string)
	return v
}

// Loading reports whether an ONNX session is being opened (a first CoreML compile takes minutes).
func (le *LazyEmbedder) Loading() bool {
	return le.loading.Load()
}

func (le *LazyEmbedder) IsLoaded() bool {
	le.mu.Lock()
	defer le.mu.Unlock()
	return le.inner != nil
}

func (le *LazyEmbedder) Close() {
	le.mu.Lock()
	defer le.mu.Unlock()
	if le.inner != nil {
		le.inner.Close()
		le.inner = nil
		le.loadedProv.Store("")
		logger.Info("Embedder unloaded (idle timeout)")
		realtime.Notify(realtime.HealthBar)
	}
}

// Stop ends the idle loop and closes the ONNX session for good; later calls fail with
// errEmbedderStopped instead of reloading the model. It is safe to call more than once.
func (le *LazyEmbedder) Stop() {
	le.mu.Lock()
	if le.stopped {
		le.mu.Unlock()
		return
	}
	le.stopped = true
	close(le.stopIdle)
	le.mu.Unlock()
	le.Close()
}

func (le *LazyEmbedder) idleTimeout() time.Duration {
	value := db.GetSetting("idle_unload_minutes", "1")
	mins, err := strconv.Atoi(value)
	if err != nil || mins < 0 {
		mins = 1
	}
	if mins == 0 {
		return 0
	}
	return time.Duration(mins) * time.Minute
}

func (le *LazyEmbedder) idleLoop() {
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			timeout := le.idleTimeout()
			if timeout == 0 {
				continue
			}
			le.mu.Lock()
			if le.inner != nil && time.Since(le.lastUsed) > timeout {
				le.inner.Close()
				le.inner = nil
				le.loadedProv.Store("")
				logger.Info("Embedder unloaded after idle", "idle", timeout)
				realtime.Notify(realtime.HealthBar)
			}
			le.mu.Unlock()
		case <-le.stopIdle:
			return
		}
	}
}
