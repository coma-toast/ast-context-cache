package main

import (
	"bytes"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDragonflyCLIBrandAndAliases(t *testing.T) {
	t.Run("version supports dragonfly and legacy ast-mcp", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		code, handled := runCLIWithProg("dragonfly", []string{"version"}, &out, &errBuf)
		assert.True(t, handled)
		assert.Equal(t, exitOK, code)
		assert.Contains(t, out.String(), "dragonfly")

		out.Reset()
		errBuf.Reset()
		code, handled = runCLIWithProg("ast-mcp", []string{"version"}, &out, &errBuf)
		assert.True(t, handled)
		assert.Equal(t, exitOK, code)
		assert.Contains(t, out.String(), "ast-mcp")

		out.Reset()
		errBuf.Reset()
		code, handled = runCLIWithProg("/usr/local/bin/custom-bin", []string{"version"}, &out, &errBuf)
		assert.True(t, handled)
		assert.Equal(t, exitOK, code)
		assert.Contains(t, out.String(), "dragonfly")
	})

	t.Run("optimize subcommand resolves cleanly", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		code, handled := runCLIWithProg("dragonfly", []string{"optimize", "--help"}, &out, &errBuf)
		assert.True(t, handled)
		assert.Equal(t, exitOK, code)
		assert.Contains(t, out.String(), "optimize")
	})

	t.Run("DRAGONFLY_MCP_PORT precedes AST_MCP_PORT and install supports server-name dragonfly", func(t *testing.T) {
		home := cliHome(t)
		t.Setenv("AST_MCP_PORT", "7911")
		t.Setenv("DRAGONFLY_MCP_PORT", "7922")

		var out, errBuf bytes.Buffer
		code, handled := runCLIWithProg("dragonfly", []string{"install", "--target", "cursor", "--component", "mcp", "--yes", "--json", "--server-name", "dragonfly"}, &out, &errBuf)
		assert.True(t, handled)
		assert.Equal(t, exitOK, code, errBuf.String())
		written := readTestFile(t, filepath.Join(home, ".cursor", "mcp.json"))
		assert.Contains(t, written, "http://127.0.0.1:7922/mcp")
		assert.Contains(t, written, `"dragonfly"`)
	})
}
