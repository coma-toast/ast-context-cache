package embedder

import "strings"

// Ids of the two embedders every instance has today. They are also the embed queue's pool
// ids and the values of the activity "pool" field.
const (
	PrimaryID = "primary"
	AuxID     = "aux"
)

// Config is one embedder in the list ast-mcp runs: where it embeds and with what. The first
// entry answers search; every entry has its own worker pool in the embed queue.
type Config struct {
	ID   string
	Name string
	// Backend is the normalized backend: onnx, http, ollama, openai or docker.
	Backend string
	// Fields holds the backend's settings under their existing key names
	// (EMBED_OPENAI_MODEL, OLLAMA_HOST, ...), including secrets.
	Fields map[string]string
	// ONNXProvider is the raw local-device setting; "" means auto for the first entry and
	// "same as the first" for the others.
	ONNXProvider string
}

// Settings returns the entry as embedder build settings.
func (c Config) Settings() Settings {
	m := map[string]string{"EMBED_BACKEND": c.Backend}
	for k, v := range c.Fields {
		m[k] = v
	}
	return SettingsFromMap(m)
}

// ResolveList returns the embedders this process is configured to run, in list order. It
// reads today's settings: the first entry from the flat EMBED_* keys and the second from
// EMBED_AUX_BACKEND plus that backend's stored profile. A non-empty environment variable
// overrides the stored value of the same name, as everywhere else.
func ResolveList() []Config {
	return []Config{resolvePrimaryConfig(), resolveAuxConfig()}
}

func resolvePrimaryConfig() Config {
	backend := normalizeEmbedBackend(EffectiveEnv("EMBED_BACKEND"))
	fields := map[string]string{}
	for _, k := range profileKeysForBackend(backend) {
		fields[k] = EffectiveEnv(k)
	}
	if backend == "openai" {
		fields["EMBED_OPENAI_DIMENSIONS"] = effectiveOpenAIDimensionsSetting()
	}
	return Config{
		ID:           PrimaryID,
		Name:         "Embedder 1",
		Backend:      backend,
		Fields:       fields,
		ONNXProvider: strings.ToLower(strings.TrimSpace(EffectiveEnv("EMBED_ONNX_PROVIDER"))),
	}
}

func resolveAuxConfig() Config {
	backend := AuxBackend()
	return Config{
		ID:           AuxID,
		Name:         "Embedder 2",
		Backend:      backend,
		Fields:       storedProfileFields(backend),
		ONNXProvider: AuxONNXProviderValue(),
	}
}

// ConfigByID returns the configured embedder with that id.
func ConfigByID(id string) (Config, bool) {
	for _, c := range ResolveList() {
		if c.ID == id {
			return c, true
		}
	}
	return Config{}, false
}
