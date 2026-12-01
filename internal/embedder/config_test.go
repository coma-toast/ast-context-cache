package embedder

import (
	"testing"

	"github.com/coma-toast/ast-context-cache/internal/db"
	"github.com/coma-toast/ast-context-cache/internal/db/dbtest"
)

func setSettings(t *testing.T, kv map[string]string) {
	t.Helper()
	for k, v := range kv {
		if err := db.SetSetting(k, v); err != nil {
			t.Fatal(err)
		}
	}
}

// A fresh instance resolves to today's pair: a local primary and a local second embedder.
func TestResolveListDefaults(t *testing.T) {
	dbtest.Init(t)
	list := ResolveList()
	if len(list) != 2 {
		t.Fatalf("len = %d, want 2", len(list))
	}
	if list[0].ID != PrimaryID || list[1].ID != AuxID {
		t.Fatalf("ids = %q, %q", list[0].ID, list[1].ID)
	}
	for _, c := range list {
		if c.Backend != "onnx" {
			t.Fatalf("%s backend = %q, want onnx", c.ID, c.Backend)
		}
	}
	if _, ok := ConfigByID("nope"); ok {
		t.Fatal("unknown id must not resolve")
	}
}

// The first entry is the flat keys exactly as the running embedder reads them, with a
// non-empty environment variable winning over the stored value.
func TestResolveListPrimaryMatchesEffectiveSettings(t *testing.T) {
	dbtest.Init(t)
	setSettings(t, map[string]string{
		"EMBED_BACKEND":           "litellm",
		"EMBED_OPENAI_BASE_URL":   "http://db-host/v1",
		"EMBED_OPENAI_MODEL":      "db-model",
		"EMBED_OPENAI_API_KEY":    "db-key",
		"EMBED_OPENAI_DIMENSIONS": "0",
		"EMBED_ONNX_PROVIDER":     "CPU",
		"OLLAMA_HOST":             "unused-by-openai",
	})
	t.Setenv("EMBED_OPENAI_MODEL", "env-model")

	c, ok := ConfigByID(PrimaryID)
	if !ok {
		t.Fatal("no primary entry")
	}
	if c.Backend != "openai" {
		t.Fatalf("backend = %q, want openai (litellm alias)", c.Backend)
	}
	if c.ONNXProvider != "cpu" {
		t.Fatalf("provider = %q", c.ONNXProvider)
	}
	if _, has := c.Fields["OLLAMA_HOST"]; has {
		t.Fatal("only the selected backend's fields belong to the entry")
	}
	got, want := c.Settings(), EffectiveSettings()
	if got.OpenAIBaseURL != want.OpenAIBaseURL || got.OpenAIModel != want.OpenAIModel ||
		got.OpenAIAPIKey != want.OpenAIAPIKey || got.OpenAIDimensions != want.OpenAIDimensions {
		t.Fatalf("settings = %+v, want the effective %+v", got, want)
	}
	if got.OpenAIModel != "env-model" || got.OpenAIDimensions != "0" {
		t.Fatalf("model/dims = %q/%q", got.OpenAIModel, got.OpenAIDimensions)
	}
}

// The second entry is EMBED_AUX_BACKEND plus that backend's saved profile, each empty
// field falling back to the flat key: what the aux embedder has always been built from.
func TestResolveListAuxUsesStoredProfile(t *testing.T) {
	dbtest.Init(t)
	setSettings(t, map[string]string{
		"EMBED_BACKEND":          "onnx",
		"EMBED_AUX_BACKEND":      "ollama",
		"OLLAMA_HOST":            "http://flat-host:11434",
		"OLLAMA_EMBED_MODEL":     "flat-model",
		"embed_backend_profiles": `{"ollama":{"OLLAMA_HOST":"http://profile-host:11434"}}`,
	})
	t.Setenv(AuxONNXProviderSetting, "coreml-ane")

	c, ok := ConfigByID(AuxID)
	if !ok {
		t.Fatal("no aux entry")
	}
	if c.Backend != "ollama" || c.ONNXProvider != "coreml-ane" {
		t.Fatalf("backend/provider = %q/%q", c.Backend, c.ONNXProvider)
	}
	s := c.Settings()
	if s.OllamaHost != "http://profile-host:11434" {
		t.Fatalf("host = %q, want the profile's", s.OllamaHost)
	}
	if s.OllamaModel != "flat-model" {
		t.Fatalf("model = %q, want the flat key fallback", s.OllamaModel)
	}
	if s != SettingsForStoredProfile(AuxBackend()) {
		t.Fatalf("entry settings %+v differ from the stored profile's", s)
	}
}
