package dashboard

import (
	"encoding/json"
	"strings"

	"github.com/coma-toast/ast-context-cache/internal/netlisten"
)

// secretSetSuffix names the marker that replaces a secret in a settings response:
// "<key>_set" is "true" when a value is stored and "false" when it is not.
const secretSetSuffix = "_set"

// redactSecretSettings blanks every secret in the generic settings GET and adds its set marker,
// in the flat keys and inside the per-backend profiles row. The access token is left to
// redactNetworkSettings, which also counts a token that comes from the environment.
func redactSecretSettings(settings map[string]string) {
	for key := range secretSettingKeys {
		if key == netlisten.KeyAccessToken {
			continue
		}
		redactSecretField(settings, key)
	}
	if raw, ok := settings[embedProfilesKey]; ok {
		settings[embedProfilesKey] = redactEmbedProfiles(raw)
	}
}

// redactSecretField swaps one secret in fields for a blank value and its set marker.
func redactSecretField(fields map[string]string, key string) {
	set := strings.TrimSpace(fields[key]) != ""
	fields[key] = ""
	fields[key+secretSetSuffix] = "false"
	if set {
		fields[key+secretSetSuffix] = "true"
	}
}

// redactEmbedProfiles returns the stored profiles JSON with each profile's secrets swapped for
// set markers. A row that does not parse is dropped, since it cannot be shown to hold no secret.
func redactEmbedProfiles(raw string) string {
	if strings.TrimSpace(raw) == "" {
		return raw
	}
	var profiles embedProfiles
	if err := json.Unmarshal([]byte(raw), &profiles); err != nil {
		return ""
	}
	for _, fields := range profiles {
		for key := range secretSettingKeys {
			if _, ok := fields[key]; ok {
				redactSecretField(fields, key)
			}
		}
	}
	out, err := json.Marshal(profiles)
	if err != nil {
		return ""
	}
	return string(out)
}
