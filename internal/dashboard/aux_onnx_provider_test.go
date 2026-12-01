package dashboard

import (
	"testing"

	"github.com/coma-toast/ast-context-cache/internal/embedder"
)

func TestValidateAuxONNXProviderSetting(t *testing.T) {
	ok := map[string]string{
		"":         "",
		"inherit":  "", // the dashboard's "Same as primary"
		" CPU ":    "cpu",
		"auto":     "auto",
		"INHERIT ": "",
	}
	for in, want := range ok {
		got, err := validateSetting(embedder.AuxONNXProviderSetting, in, settingsView{})
		if err != nil || got != want {
			t.Errorf("validateSetting(%q) = %q, %v; want %q, nil", in, got, err, want)
		}
	}
	if _, err := validateSetting(embedder.AuxONNXProviderSetting, "tpu", settingsView{}); err == nil {
		t.Error("validateSetting(tpu) accepted an unknown provider")
	}
}

func TestAuxONNXProviderRefreshesIndexHealth(t *testing.T) {
	if settingNotifyMask(embedder.AuxONNXProviderSetting) == 0 {
		t.Fatal("saving the aux ONNX provider must refresh the Overview panels")
	}
}
