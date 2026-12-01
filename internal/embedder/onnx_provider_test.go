package embedder

import (
	"slices"
	"testing"
)

func TestResolveONNXProvider(t *testing.T) {
	cases := []struct {
		value, goos, goarch, want string
	}{
		{"", "darwin", "arm64", onnxProviderCoreML},
		{"auto", "darwin", "arm64", onnxProviderCoreML},
		{"", "linux", "amd64", onnxProviderCPU},
		{"AUTO", "linux", "amd64", onnxProviderCPU},
		{"cpu", "darwin", "arm64", onnxProviderCPU},
		{" CoreML ", "linux", "amd64", onnxProviderCoreML},
		{"cuda", "linux", "amd64", onnxProviderCUDA},
		{"tpu", "darwin", "arm64", onnxProviderCPU},
		{"coreml-ane", "darwin", "arm64", onnxProviderCoreMLANE},
		{"coreml-ane", "darwin", "amd64", onnxProviderCoreML}, // Intel Mac: no Neural Engine
		{"coreml-ane", "linux", "arm64", onnxProviderCPU},
		{"coreml-gpu", "darwin", "arm64", onnxProviderCoreMLGPU},
	}
	for _, c := range cases {
		if got := resolveONNXProvider(c.value, c.goos, c.goarch); got != c.want {
			t.Errorf("resolveONNXProvider(%q, %q, %q) = %q, want %q", c.value, c.goos, c.goarch, got, c.want)
		}
	}
}

func TestCoreMLComputeUnits(t *testing.T) {
	cases := map[string]string{
		onnxProviderCoreML:    "ALL",
		onnxProviderCoreMLANE: "CPUAndNeuralEngine",
		onnxProviderCoreMLGPU: "CPUAndGPU",
	}
	for provider, want := range cases {
		if got := coreMLComputeUnits(provider); got != want {
			t.Errorf("coreMLComputeUnits(%q) = %q, want %q", provider, got, want)
		}
	}
}

func optionValues(opts []ONNXProviderOption) []string {
	out := make([]string, len(opts))
	for i, o := range opts {
		out[i] = o.Value
	}
	return out
}

func TestONNXProviderOptionsOfferANEOnlyOnAppleSilicon(t *testing.T) {
	cases := []struct {
		goos, goarch string
		want         []string
	}{
		{"darwin", "arm64", []string{"auto", "coreml-ane", "coreml-gpu", "coreml", "cpu"}},
		{"darwin", "amd64", []string{"auto", "coreml-gpu", "coreml", "cpu"}},
		{"linux", "amd64", []string{"auto", "cuda", "cpu"}},
	}
	for _, c := range cases {
		if got := optionValues(onnxProviderOptions(c.goos, c.goarch)); !slices.Equal(got, c.want) {
			t.Errorf("onnxProviderOptions(%s/%s) = %v, want %v", c.goos, c.goarch, got, c.want)
		}
	}
}

func TestValidONNXProviderSetting(t *testing.T) {
	for _, v := range []string{"", "auto", "CPU", " cpu "} {
		if !ValidONNXProviderSetting(v) {
			t.Errorf("ValidONNXProviderSetting(%q) = false, want true", v)
		}
	}
	if ValidONNXProviderSetting("tpu") {
		t.Error("ValidONNXProviderSetting(tpu) = true, want false")
	}
}

func TestAuxONNXProviderInheritsPrimary(t *testing.T) {
	t.Setenv(onnxProviderSetting, "cpu")
	t.Setenv(AuxONNXProviderSetting, "")
	if got := AuxONNXProvider(); got != onnxProviderCPU {
		t.Fatalf("AuxONNXProvider() with empty aux setting = %q, want inherited cpu", got)
	}
	t.Setenv(AuxONNXProviderSetting, "coreml-gpu")
	if got := AuxONNXProvider(); got != onnxProviderCoreMLGPU {
		t.Fatalf("AuxONNXProvider() = %q, want coreml-gpu", got)
	}
}

func TestNewONNXSessionOptionsCPUNeedsNone(t *testing.T) {
	opts, err := newONNXSessionOptions(onnxProviderCPU, "")
	if err != nil || opts != nil {
		t.Fatalf("cpu options = %v, %v; want nil, nil", opts, err)
	}
}

func TestONNXProviderIsAnEmbedSetting(t *testing.T) {
	if !IsSettingKey(onnxProviderSetting) {
		t.Fatalf("%s is not an embed setting key", onnxProviderSetting)
	}
}

// The aux provider must not be a primary embed setting: saving it reloads only the aux embedder.
func TestAuxONNXProviderIsNotAPrimaryEmbedSetting(t *testing.T) {
	if IsSettingKey(AuxONNXProviderSetting) {
		t.Fatalf("%s must not reload the primary embedder", AuxONNXProviderSetting)
	}
}
