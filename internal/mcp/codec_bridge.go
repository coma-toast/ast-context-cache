package mcp

import (
	"path/filepath"
	"strings"

	"github.com/coma-toast/ast-context-cache/internal/codec"
	"github.com/coma-toast/ast-context-cache/internal/flags"
)

// decodeCodecArgs decodes symbol-encoded MCP arguments in place when feature_symbol_codec is
// enabled. Relative file/path values that changed on decode are resolved under projectPath.
func decodeCodecArgs(sid, projectPath string, toolArgs map[string]any) {
	if !flags.Enabled(flags.KeySymbolCodec) || sid == "" || len(toolArgs) == 0 {
		return
	}
	codecSID := codec.DefaultStore.ResolveSessionKey(sid)
	// Never mutate control keys like session_id, output, or mode.
	toDecode := make(map[string]any, len(toolArgs))
	for k, v := range toolArgs {
		switch k {
		case "session_id", "output", "mode":
			continue
		default:
			toDecode[k] = v
		}
	}
	decoded, changed, err := codec.DefaultStore.DecodeJSONArgs(codecSID, toDecode)
	if err != nil {
		logger.Warn("Failed to decode codec arguments", "session_id", sid, "error", err)
		return
	}
	if !changed {
		return
	}
	for k, v := range decoded {
		oldStr, oldIsStr := toolArgs[k].(string)
		newStr, newIsStr := v.(string)
		if (k == "file" || k == "path") && oldIsStr && newIsStr && newStr != oldStr && projectPath != "" && !filepath.IsAbs(newStr) {
			v = filepath.Join(projectPath, filepath.FromSlash(newStr))
		}
		toolArgs[k] = v
	}
}

func encodeCodecOutput(sid, projectPath string, results []map[string]any, text string) (encoded, deltaLegend string, stats codec.EncodeStats, ok bool) {
	if !flags.Enabled(flags.KeySymbolCodec) || sid == "" || text == "" {
		return text, "", codec.EncodeStats{}, false
	}
	codecSID := codec.DefaultStore.ResolveSessionKey(sid)
	paths := extractResultRelPaths(projectPath, results)
	enc, delta, st, err := codec.DefaultStore.ObserveAndEncodeForCaller(sid, codecSID, projectPath, paths, text)
	if err != nil {
		logger.Warn("Failed to encode codec output", "session_id", sid, "error", err)
		return text, "", codec.EncodeStats{}, false
	}
	return enc, delta, st, true
}

func encodeCodecHead(sid, text string) string {
	if !flags.Enabled(flags.KeySymbolCodec) || sid == "" || text == "" {
		return text
	}
	codecSID := codec.DefaultStore.ResolveSessionKey(sid)
	return codec.DefaultStore.EncodeWithExisting(codecSID, text)
}

func extractResultRelPaths(root string, results []map[string]any) []string {
	paths := make([]string, 0, len(results))
	for _, r := range results {
		f, _ := r["file"].(string)
		if f == "" {
			f, _ = r["path"].(string)
		}
		if f == "" {
			continue
		}
		if root != "" && filepath.IsAbs(f) {
			if rel, err := filepath.Rel(root, f); err == nil && !strings.HasPrefix(rel, "..") {
				f = rel
			}
		}
		paths = append(paths, filepath.ToSlash(f))
	}
	return paths
}
