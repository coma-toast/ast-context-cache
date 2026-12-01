package dashboard

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/ast-context-cache/internal/db"
)

const (
	testEmbedBearer = "bearer-s3cret-value"
	testEmbedAPIKey = "sk-test-s3cret-value"
)

// getSettings returns the raw GET /api/settings body and its decoded map.
func getSettings(t *testing.T, h http.Handler) (string, map[string]string) {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/api/settings", nil)
	req.Host = "127.0.0.1:7830"
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	require.Equal(t, http.StatusOK, rr.Code, rr.Body.String())
	var out map[string]string
	require.NoError(t, json.Unmarshal(rr.Body.Bytes(), &out), rr.Body.String())
	return rr.Body.String(), out
}

// storeEmbedSecrets saves a bearer under the http backend and an API key under openai, so both
// the flat keys and the per-backend profiles row hold a secret.
func storeEmbedSecrets(t *testing.T, h http.Handler) {
	t.Helper()
	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_BACKEND":"http","EMBED_HTTP_BEARER":"`+testEmbedBearer+`"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	code, out = postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_BACKEND":"openai","EMBED_OPENAI_API_KEY":"`+testEmbedAPIKey+`"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	require.Equal(t, testEmbedBearer, db.GetSetting("EMBED_HTTP_BEARER", ""))
	require.Equal(t, testEmbedAPIKey, db.GetSetting("EMBED_OPENAI_API_KEY", ""))
	stored := db.GetSetting(embedProfilesKey, "")
	require.Contains(t, stored, testEmbedBearer, "the profiles row holds the bearer")
	require.Contains(t, stored, testEmbedAPIKey, "the profiles row holds the API key")
}

func TestSettingsGETHidesEmbedSecrets(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	storeEmbedSecrets(t, h)

	raw, settings := getSettings(t, h)
	assert.NotContains(t, raw, testEmbedBearer)
	assert.NotContains(t, raw, testEmbedAPIKey)
	for _, key := range []string{"EMBED_HTTP_BEARER", "EMBED_OPENAI_API_KEY"} {
		assert.Empty(t, settings[key], key)
		assert.Equal(t, "true", settings[key+secretSetSuffix], key)
	}
	assert.Equal(t, "http://127.0.0.1:8080/embed", settings["EMBED_HTTP_URL"], "non-secret values are still returned")

	var profiles map[string]map[string]string
	require.NoError(t, json.Unmarshal([]byte(settings[embedProfilesKey]), &profiles))
	assert.Empty(t, profiles["http"]["EMBED_HTTP_BEARER"])
	assert.Equal(t, "true", profiles["http"]["EMBED_HTTP_BEARER"+secretSetSuffix])
	assert.Empty(t, profiles["openai"]["EMBED_OPENAI_API_KEY"])
	assert.Equal(t, "true", profiles["openai"]["EMBED_OPENAI_API_KEY"+secretSetSuffix])
	assert.Equal(t, "http://127.0.0.1:8080/embed", profiles["http"]["EMBED_HTTP_URL"], "profile URLs are still returned")
}

func TestSettingsGETReportsUnsetSecrets(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_BACKEND":"http","EMBED_HTTP_URL":"http://embed.example/embed"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)

	_, settings := getSettings(t, h)
	for _, key := range []string{"EMBED_HTTP_BEARER", "EMBED_OPENAI_API_KEY"} {
		assert.Empty(t, settings[key], key)
		assert.Equal(t, "false", settings[key+secretSetSuffix], key)
	}
	var profiles map[string]map[string]string
	require.NoError(t, json.Unmarshal([]byte(settings[embedProfilesKey]), &profiles))
	assert.Equal(t, "false", profiles["http"]["EMBED_HTTP_BEARER"+secretSetSuffix])
}

func TestSettingsGETDropsUnreadableProfiles(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	require.NoError(t, db.SetSetting(embedProfilesKey, `{"http":{"EMBED_HTTP_BEARER":"`+testEmbedBearer+`"`))

	raw, settings := getSettings(t, h)
	assert.NotContains(t, raw, testEmbedBearer)
	assert.Empty(t, settings[embedProfilesKey], "a profiles row that cannot be parsed is not passed through")
}

// No client reads a secret from GET /api/settings and posts it back, so the save rules stay as
// they were: saving another key leaves a stored secret alone, and an explicit blank clears it.
func TestSettingsSaveKeepsSecretUnlessCleared(t *testing.T) {
	h, _ := setupSettingsBatch(t, "")
	storeEmbedSecrets(t, h)

	code, out := postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_OPENAI_BASE_URL":"https://llm.example/v1"}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	assert.Equal(t, testEmbedAPIKey, db.GetSetting("EMBED_OPENAI_API_KEY", ""), "saving another key keeps the secret")
	_, settings := getSettings(t, h)
	assert.Equal(t, "true", settings["EMBED_OPENAI_API_KEY"+secretSetSuffix])

	code, out = postBatch(t, h, http.MethodPost, `{"settings":{"EMBED_OPENAI_API_KEY":""}}`)
	require.Equal(t, http.StatusOK, code, out.Error)
	assert.Empty(t, db.GetSetting("EMBED_OPENAI_API_KEY", ""), "an explicit blank clears the secret")
	_, settings = getSettings(t, h)
	assert.Equal(t, "false", settings["EMBED_OPENAI_API_KEY"+secretSetSuffix])
}
