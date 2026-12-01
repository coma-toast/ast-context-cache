package embedder

import (
	"strings"
	"sync"

	"github.com/coma-toast/ast-context-cache/internal/errs"
)

const embedAuxBackendSetting = "EMBED_AUX_BACKEND"

var errAuxRuntimeNotInitialized = errs.New("aux embedder runtime not initialized")

var (
	auxMu          sync.Mutex
	auxModelDir    string
	auxInitialized bool
	auxRaw         Interface
	auxBackend     string
	auxModel       string
	auxProvider    string
)

// AuxBackend returns the configured catch-up embedder backend (default onnx).
func AuxBackend() string {
	b := normalizeEmbedBackend(EffectiveEnv(embedAuxBackendSetting))
	if b == "" {
		return "onnx"
	}
	return b
}

// InitAuxRuntime wires the auxiliary embed queue embedder from its stored profile.
func InitAuxRuntime(modelDir string) error {
	auxModelDir = modelDir
	auxInitialized = true
	return reloadAuxRuntime()
}

// RawAux returns the auxiliary embedder (queue workers only; no health tracking).
func RawAux() Interface {
	auxMu.Lock()
	defer auxMu.Unlock()
	return auxRaw
}

// AuxSnapshot returns display metadata for the auxiliary embedder.
func AuxSnapshot() (backend, model string) {
	auxMu.Lock()
	defer auxMu.Unlock()
	return auxBackend, auxModel
}

// AuxSharesPrimary reports whether aux uses the same backend as the primary embedder.
func AuxSharesPrimary() bool {
	return normalizeEmbedBackend(AuxBackend()) == normalizeEmbedBackend(EffectiveEnv("EMBED_BACKEND"))
}

// AuxRuntimeReady reports whether InitAuxRuntime has completed.
func AuxRuntimeReady() bool {
	auxMu.Lock()
	defer auxMu.Unlock()
	return auxInitialized
}

// ReloadAuxRuntime rebuilds the auxiliary embedder from current settings.
func ReloadAuxRuntime() error {
	return reloadAuxRuntime()
}

func reloadAuxRuntime() error {
	if !auxInitialized {
		return errAuxRuntimeNotInitialized
	}
	cfg, _ := ConfigByID(AuxID)
	s := cfg.Settings()
	raw, provider, err := newAuxEmbedder(s, auxModelDir)
	if err != nil {
		return err
	}
	b, m, _, _, _ := SnapshotForSettings(s)
	auxMu.Lock()
	prev := auxRaw
	auxRaw = raw
	auxBackend = b
	auxModel = m
	auxProvider = provider
	auxMu.Unlock()
	// The replaced aux embedder would otherwise keep its idle loop and ONNX session.
	shutdownEmbedder(prev)
	if provider != "" {
		logger.Info("Aux embedder configured (loads on first catch-up job)", "backend", b, "model", m,
			"provider", provider, "device", ONNXProviderDevice(provider))
	} else {
		logger.Info("Aux embedder active", "backend", b, "model", m)
	}
	return nil
}

// newAuxEmbedder builds the aux embedder for s. A local onnx aux embedder is lazy: it loads no
// ONNX session until an aux worker embeds something and unloads after idle_unload_minutes, so
// zero aux workers means nothing runs on this machine. provider is the requested ONNX execution
// provider, or "" for a remote backend.
func newAuxEmbedder(s Settings, modelDir string) (Interface, string, error) {
	if normalizeEmbedBackend(s.Backend) != "onnx" && strings.TrimSpace(s.Backend) != "" {
		raw, err := NewFromSettings(s, modelDir)
		return raw, "", err
	}
	if modelDir == "" {
		modelDir = strings.TrimSpace(s.ModelDir)
	}
	if err := EnsureModel(modelDir); err != nil {
		return nil, "", errs.WrapMessage("failed to ensure model files", err, "model_dir", modelDir)
	}
	provider := AuxONNXProvider()
	return NewLazyWithProvider(modelDir, provider), provider, nil
}

// AuxStatus describes where catch-up embedding runs and whether a local model is loaded.
type AuxStatus struct {
	Backend        string `json:"backend"`
	Model          string `json:"model"`
	Local          bool   `json:"local"`            // the aux embedder runs on this machine (onnx)
	SharesPrimary  bool   `json:"shares_primary"`   // aux workers reuse the primary embedder
	Provider       string `json:"provider"`         // requested ONNX provider ("" for remote)
	ProviderSet    string `json:"provider_setting"` // raw EMBED_AUX_ONNX_PROVIDER ("" = inherit)
	Device         string `json:"device"`           // hardware for Provider, or the remote backend
	Loaded         bool   `json:"loaded"`           // a local ONNX session is open right now
	Loading        bool   `json:"loading"`          // a local ONNX session is being opened (CoreML compile)
	LoadedProvider string `json:"loaded_provider"`  // provider of the open session (after any CPU fallback)
}

// CurrentAuxStatus snapshots the aux embedder for health and the dashboard.
func CurrentAuxStatus() AuxStatus {
	auxMu.Lock()
	raw, b, m, provider := auxRaw, auxBackend, auxModel, auxProvider
	auxMu.Unlock()
	if b == "" {
		b = AuxBackend()
	}
	st := AuxStatus{Backend: b, Model: m, Provider: provider, ProviderSet: AuxONNXProviderValue(), SharesPrimary: AuxSharesPrimary()}
	st.Local = normalizeEmbedBackend(b) == "onnx"
	if st.Local {
		if st.Provider == "" {
			st.Provider = AuxONNXProvider()
		}
		st.Device = ONNXProviderDevice(st.Provider)
	} else {
		st.Device = "remote (" + b + ")"
	}
	if le, ok := raw.(*LazyEmbedder); ok {
		st.LoadedProvider = le.LoadedProvider()
		st.Loaded = st.LoadedProvider != ""
		st.Loading = le.Loading()
	}
	return st
}

// stopAux stops the auxiliary embedder and forgets it.
func stopAux() {
	auxMu.Lock()
	prev := auxRaw
	auxRaw = nil
	auxMu.Unlock()
	shutdownEmbedder(prev)
}
