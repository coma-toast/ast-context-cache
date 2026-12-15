package embedder

import (
	"path/filepath"
	"runtime"
	"strings"

	ort "github.com/yalue/onnxruntime_go"

	"github.com/coma-toast/ast-context-cache/internal/errs"
)

// onnxProviderSetting selects the ONNX Runtime execution provider for the local embedder.
const onnxProviderSetting = "EMBED_ONNX_PROVIDER"

// ONNXProviderSetting is the settings key (and env var) for the primary local embedder's provider.
const ONNXProviderSetting = onnxProviderSetting

// AuxONNXProviderSetting selects the execution provider for the local (aux) catch-up embedder.
// Empty means "same as EMBED_ONNX_PROVIDER".
const AuxONNXProviderSetting = "EMBED_AUX_ONNX_PROVIDER"

const (
	onnxProviderAuto      = "auto"
	onnxProviderCPU       = "cpu"
	onnxProviderCoreML    = "coreml"     // CoreML on every compute unit it likes (CPU, GPU, Neural Engine)
	onnxProviderCoreMLANE = "coreml-ane" // CoreML restricted to the CPU and the Neural Engine
	onnxProviderCoreMLGPU = "coreml-gpu" // CoreML restricted to the CPU and the GPU
	onnxProviderCUDA      = "cuda"
)

// ONNXProviderOption is one execution provider choice offered on this host.
type ONNXProviderOption struct {
	Value  string `json:"value"`
	Label  string `json:"label"`
	Device string `json:"device"`
}

// hasNeuralEngine reports whether goos/goarch is a Mac with an Apple Neural Engine (Apple Silicon).
func hasNeuralEngine(goos, goarch string) bool {
	return goos == "darwin" && goarch == "arm64"
}

// NeuralEngineAvailable reports whether this host has an Apple Neural Engine.
func NeuralEngineAvailable() bool {
	return hasNeuralEngine(runtime.GOOS, runtime.GOARCH)
}

// onnxProviderOptions lists the providers worth offering on goos/goarch, "auto" first.
func onnxProviderOptions(goos, goarch string) []ONNXProviderOption {
	autoDev := ONNXProviderDevice(resolveONNXProvider("", goos, goarch))
	opts := []ONNXProviderOption{{Value: onnxProviderAuto, Label: "auto (" + autoDev + ")", Device: autoDev}}
	add := func(value, label string) {
		opts = append(opts, ONNXProviderOption{Value: value, Label: label, Device: ONNXProviderDevice(value)})
	}
	if goos == "darwin" {
		if hasNeuralEngine(goos, goarch) {
			add(onnxProviderCoreMLANE, "Neural Engine (ANE)")
		}
		add(onnxProviderCoreMLGPU, "GPU (CoreML)")
		add(onnxProviderCoreML, "CoreML, any unit")
	} else {
		add(onnxProviderCUDA, "CUDA GPU")
	}
	add(onnxProviderCPU, "CPU")
	return opts
}

// ONNXProviderOptions lists the execution providers this host can offer.
func ONNXProviderOptions() []ONNXProviderOption {
	return onnxProviderOptions(runtime.GOOS, runtime.GOARCH)
}

// ValidONNXProviderSetting reports whether value is a provider setting this host offers ("" means inherit).
func ValidONNXProviderSetting(value string) bool {
	v := strings.ToLower(strings.TrimSpace(value))
	if v == "" {
		return true
	}
	for _, o := range ONNXProviderOptions() {
		if o.Value == v {
			return true
		}
	}
	return false
}

// ONNXProviderDevice names the hardware a resolved provider runs on, for display.
func ONNXProviderDevice(provider string) string {
	switch provider {
	case onnxProviderCoreMLANE:
		return "Neural Engine"
	case onnxProviderCoreMLGPU:
		return "GPU"
	case onnxProviderCoreML:
		return "CoreML (CPU/GPU/ANE)"
	case onnxProviderCUDA:
		return "CUDA GPU"
	case onnxProviderCPU:
		return "CPU"
	}
	return provider
}

// resolveONNXProvider maps a setting value to a concrete provider for goos/goarch.
// auto (or empty) uses CoreML on macOS and the CPU elsewhere; coreml-ane without a Neural Engine
// falls back to coreml (macOS) or the CPU; unknown values fall back to the CPU.
func resolveONNXProvider(value, goos, goarch string) string {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case onnxProviderCPU:
		return onnxProviderCPU
	case onnxProviderCoreML:
		return onnxProviderCoreML
	case onnxProviderCoreMLGPU:
		return onnxProviderCoreMLGPU
	case onnxProviderCoreMLANE:
		if hasNeuralEngine(goos, goarch) {
			return onnxProviderCoreMLANE
		}
		logger.Warn("No Neural Engine on this host; ignoring coreml-ane", "goos", goos, "goarch", goarch)
		if goos == "darwin" {
			return onnxProviderCoreML
		}
		return onnxProviderCPU
	case onnxProviderCUDA:
		return onnxProviderCUDA
	case "", onnxProviderAuto:
		if goos == "darwin" {
			return onnxProviderCoreML
		}
		return onnxProviderCPU
	default:
		logger.Warn("Unknown ONNX provider; using the CPU", "value", value)
		return onnxProviderCPU
	}
}

// ONNXProvider returns the execution provider the local (primary) embedder asks for.
func ONNXProvider() string {
	return resolveONNXProvider(EffectiveEnv(onnxProviderSetting), runtime.GOOS, runtime.GOARCH)
}

// AuxONNXProviderValue returns the raw aux provider setting ("" = inherit EMBED_ONNX_PROVIDER).
func AuxONNXProviderValue() string {
	return strings.ToLower(strings.TrimSpace(EffectiveEnv(AuxONNXProviderSetting)))
}

// AuxONNXProvider returns the execution provider the local aux catch-up embedder asks for.
func AuxONNXProvider() string {
	if v := AuxONNXProviderValue(); v != "" {
		return resolveONNXProvider(v, runtime.GOOS, runtime.GOARCH)
	}
	return ONNXProvider()
}

// coreMLComputeUnits maps a CoreML provider to its MLComputeUnits option.
func coreMLComputeUnits(provider string) string {
	switch provider {
	case onnxProviderCoreMLANE:
		return "CPUAndNeuralEngine"
	case onnxProviderCoreMLGPU:
		return "CPUAndGPU"
	}
	return "ALL"
}

// newONNXSessionOptions builds session options that append provider. The CPU needs none (nil).
func newONNXSessionOptions(provider, cacheDir string) (*ort.SessionOptions, error) {
	if provider == onnxProviderCPU {
		return nil, nil
	}
	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, errs.WrapMessage("failed to create ONNX session options", err)
	}
	switch provider {
	case onnxProviderCoreML, onnxProviderCoreMLANE, onnxProviderCoreMLGPU:
		// With the fixed-shape model (see static_model.go) CoreML compiles the whole graph; MLProgram
		// was 2x faster than the CPU and ~3x faster than NeuralNetwork on an M4.
		coreml := map[string]string{
			"ModelFormat":              "MLProgram",
			"MLComputeUnits":           coreMLComputeUnits(provider),
			"RequireStaticInputShapes": "1",
		}
		// Compiling the model takes about 2 minutes on an M4; the cache makes later starts fast.
		if cacheDir != "" {
			coreml["ModelCacheDirectory"] = cacheDir
		}
		err = opts.AppendExecutionProviderCoreMLV2(coreml)
	case onnxProviderCUDA:
		var cuda *ort.CUDAProviderOptions
		cuda, err = ort.NewCUDAProviderOptions()
		if err == nil {
			defer cuda.Destroy()
			err = opts.AppendExecutionProviderCUDA(cuda)
		}
	}
	if err != nil {
		opts.Destroy()
		return nil, errs.WrapMessage("failed to enable ONNX execution provider", err, "provider", provider)
	}
	return opts, nil
}

// newONNXSession opens the embedding model with provider's session options.
func newONNXSession(modelPath, provider string, inputs, outputs []ort.ArbitraryTensor) (*ort.AdvancedSession, error) {
	opts, err := newONNXSessionOptions(provider, filepath.Join(filepath.Dir(modelPath), "coreml-cache"))
	if err != nil {
		return nil, err
	}
	if opts != nil {
		defer opts.Destroy()
	}
	return ort.NewAdvancedSession(modelPath,
		[]string{"input_ids", "attention_mask"},
		[]string{"sentence_embedding"},
		inputs, outputs, opts)
}

// Provider reports the execution provider the session runs on (cpu, coreml or cuda).
func (e *Embedder) Provider() string {
	if e == nil {
		return ""
	}
	return e.provider
}
