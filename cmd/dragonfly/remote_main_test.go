package main

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/coma-toast/dragonfly/internal/mcp"
)

func TestResolveDefaultPathMap(t *testing.T) {
	t.Setenv("DRAGONFLY_PATH_MAPS", "/shared=/host/shared")
	m, err := resolveDefaultPathMap([]string{"/workspace=/host/ws"})
	require.NoError(t, err)
	require.NotNil(t, m)
	assert.Equal(t, "/host/shared/a.go", m.ToHost("/shared/a.go"))
	assert.Equal(t, "/host/ws/b.go", m.ToHost("/workspace/b.go"))

	_, err = resolveDefaultPathMap([]string{"missing-equals"})
	assert.Error(t, err)
}

func TestConfigureHubModeAndHealthPayload(t *testing.T) {
	t.Cleanup(func() { mcp.SetHubClient(nil) })

	t.Run("http hub sets embed env when unset", func(t *testing.T) {
		t.Setenv("EMBED_BACKEND", "")
		t.Setenv("EMBED_HTTP_URL", "")
		t.Setenv("EMBED_HTTP_BEARER", "")

		require.NoError(t, configureHubMode("https://hub.example.ts.net:7821", "tok-123", "/w=/h", false))
		assert.Equal(t, "http", os.Getenv("EMBED_BACKEND"))
		assert.Equal(t, "https://hub.example.ts.net:7821/embed", os.Getenv("EMBED_HTTP_URL"))
		assert.Equal(t, "tok-123", os.Getenv("EMBED_HTTP_BEARER"))

		payload := buildHealthPayload()
		hub, ok := payload["hub"].(map[string]interface{})
		require.True(t, ok)
		assert.Equal(t, true, hub["enabled"])
		assert.Equal(t, "https://hub.example.ts.net:7821", hub["url"])
	})

	t.Run("unix hub sets unix embed url", func(t *testing.T) {
		t.Setenv("EMBED_BACKEND", "")
		t.Setenv("EMBED_HTTP_URL", "")
		t.Setenv("EMBED_HTTP_BEARER", "")

		require.NoError(t, configureHubMode("unix:///tmp/hub.sock", "", "", false))
		assert.Equal(t, "http", os.Getenv("EMBED_BACKEND"))
		assert.Equal(t, "unix:///tmp/hub.sock", os.Getenv("EMBED_HTTP_URL"))
		assert.Equal(t, "", os.Getenv("EMBED_HTTP_BEARER"))
	})

	t.Run("hub-local-embed leaves EMBED_BACKEND unset", func(t *testing.T) {
		t.Setenv("EMBED_BACKEND", "")
		t.Setenv("EMBED_HTTP_URL", "")
		require.NoError(t, configureHubMode("http://127.0.0.1:7821", "", "", true))
		assert.Equal(t, "", os.Getenv("EMBED_BACKEND"))
		assert.Equal(t, "", os.Getenv("EMBED_HTTP_URL"))
	})

	t.Run("explicit EMBED_BACKEND is preserved", func(t *testing.T) {
		t.Setenv("EMBED_BACKEND", "ollama")
		t.Setenv("EMBED_HTTP_URL", "")
		require.NoError(t, configureHubMode("http://127.0.0.1:7821", "", "", false))
		assert.Equal(t, "ollama", os.Getenv("EMBED_BACKEND"))
		assert.Equal(t, "", os.Getenv("EMBED_HTTP_URL"))
	})
}

func TestMCPUnixSocketLifecycleAndSafety(t *testing.T) {
	dir, err := os.MkdirTemp("/tmp", "dfsock-*")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(dir) })

	// Refuse non-socket regular files.
	regular := filepath.Join(dir, "regular.txt")
	require.NoError(t, os.WriteFile(regular, []byte("keep me"), 0o600))
	assert.Error(t, validateMCPSocketPath(regular))
	_, err = os.Stat(regular)
	assert.NoError(t, err, "regular file must not be removed")

	// Start and cleanly stop Unix socket listener + health payload exposure.
	sockPath := filepath.Join(dir, "mcp.sock")
	mcpSrv := &http.Server{Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})}
	require.NoError(t, startMCPUnixSocketServer(sockPath, mcpSrv))
	t.Cleanup(closeMCPUnixSocketServer)

	assert.Equal(t, sockPath, activeMCPSocket())
	assert.Equal(t, sockPath, buildHealthPayload()["mcp_socket"])

	closeMCPUnixSocketServer()
	assert.Equal(t, "", activeMCPSocket())
	_, err = os.Lstat(sockPath)
	assert.True(t, os.IsNotExist(err), "socket should be removed on close")
	_ = mcpSrv.Shutdown(context.Background())
}
