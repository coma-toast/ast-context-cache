package embedder

import (
	"strings"
	"time"
)

// DefaultRemoteTimeout is the HTTP client timeout for dashboard probes and connectivity checks.
const DefaultRemoteTimeout = 15 * time.Second

// DefaultHTTPEmbedTimeout is the HTTP client timeout for remote embedding API calls.
const DefaultHTTPEmbedTimeout = 300 * time.Second

// RemoteTimeoutSetting is the settings key (and env var) for the remote embedding call timeout.
const RemoteTimeoutSetting = "EMBED_REMOTE_TIMEOUT"

// ValidRemoteTimeoutSetting reports whether value is empty (the default) or a positive Go duration.
func ValidRemoteTimeoutSetting(value string) bool {
	if strings.TrimSpace(value) == "" {
		return true
	}
	_, ok := parseDurationSetting(value)
	return ok
}

// ResolveRemoteTimeout returns EMBED_REMOTE_TIMEOUT when set (env or dashboard settings),
// otherwise DefaultHTTPEmbedTimeout.
func ResolveRemoteTimeout() time.Duration {
	if d, ok := parseDurationSetting(EffectiveEnv(RemoteTimeoutSetting)); ok {
		return d
	}
	return DefaultHTTPEmbedTimeout
}

func parseDurationSetting(v string) (time.Duration, bool) {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0, false
	}
	d, err := time.ParseDuration(v)
	if err != nil || d <= 0 {
		return 0, false
	}
	return d, true
}
