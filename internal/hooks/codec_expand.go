package hooks

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"strings"
	"unicode/utf8"

	"github.com/coma-toast/ast-context-cache/internal/codec"
)

// EventPreToolUseCodecExpand is the PreToolUse hook event that expands symbol-space
// arguments before non-ast-context-cache host tools (Edit, Write, Bash, etc.) execute.
const EventPreToolUseCodecExpand = "pre-tool-use-codec-expand"

type codecSnapshotResponse struct {
	Enabled    bool           `json:"enabled"`
	HasEntries bool           `json:"has_entries"`
	Snapshot   codec.Snapshot `json:"snapshot"`
}

// preToolUseCodecExpand intercepts non-ast-context-cache tool inputs containing symbol-space
// bytes (>= 0x80 or \u escapes), fetches the session's codebook snapshot, and emits UpdatedInput.
// Any pure-ASCII payload, ast-context-cache call, or server error fails open immediately.
func (h *Handler) preToolUseCodecExpand(ctx context.Context, in *Input) (*Output, error) {
	if in.SessionID == "" || len(in.ToolInput) == 0 || isASTCodecBypassTool(in.ToolName) {
		return nil, nil
	}
	if !toolInputNeedsDecode(in.ToolInput) {
		return nil, nil
	}
	snapURL := codecSnapshotURL(h.client.url, in.SessionID)
	if snapURL == "" {
		return nil, nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, snapURL, nil)
	if err != nil {
		return nil, nil
	}
	resp, err := h.client.http.Do(req)
	if err != nil {
		logger.Debug("Codec snapshot fetch failed", "error", err)
		return nil, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, nil
	}
	var payload codecSnapshotResponse
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxResponseBytes)).Decode(&payload); err != nil {
		return nil, nil
	}
	if !payload.Enabled || !payload.HasEntries {
		return nil, nil
	}

	cb := codec.LoadSnapshot(payload.Snapshot)
	updated := make(map[string]json.RawMessage, len(in.ToolInput))
	anyChanged := false
	for k, raw := range in.ToolInput {
		var value any
		if err := json.Unmarshal(raw, &value); err != nil {
			updated[k] = raw
			continue
		}
		decoded, changed := codec.DecodeJSONValue(cb, value)
		if !changed {
			updated[k] = raw
			continue
		}
		reencoded, err := marshalNoEscapeHTML(decoded)
		if err != nil {
			updated[k] = raw
			continue
		}
		updated[k] = reencoded
		anyChanged = true
	}
	if !anyChanged {
		return nil, nil
	}
	return &Output{
		HookSpecificOutput: HookSpecificOutput{
			HookEventName: hookNamePreToolUse,
			UpdatedInput:  updated,
		},
	}, nil
}

func isASTCodecBypassTool(toolName string) bool {
	if toolName == "" {
		return false
	}
	if IsASTTool(toolName) {
		return true
	}
	low := strings.ToLower(toolName)
	return strings.Contains(low, "ast-context-cache") || strings.Contains(low, "ast_context_cache")
}

func toolInputNeedsDecode(input map[string]json.RawMessage) bool {
	for _, raw := range input {
		for i := 0; i < len(raw); i++ {
			if raw[i] >= utf8.RuneSelf {
				return true
			}
		}
		if bytes.Contains(raw, []byte(`\u`)) {
			var v any
			if json.Unmarshal(raw, &v) == nil && anyContainsNonASCII(v) {
				return true
			}
		}
	}
	return false
}

func anyContainsNonASCII(v any) bool {
	switch x := v.(type) {
	case string:
		for i := 0; i < len(x); i++ {
			if x[i] >= utf8.RuneSelf {
				return true
			}
		}
	case []any:
		for _, item := range x {
			if anyContainsNonASCII(item) {
				return true
			}
		}
	case map[string]any:
		for _, item := range x {
			if anyContainsNonASCII(item) {
				return true
			}
		}
	}
	return false
}

func codecSnapshotURL(mcpURL, sessionID string) string {
	u, err := url.Parse(mcpURL)
	if err != nil || u.Host == "" {
		return ""
	}
	u.Path = strings.TrimSuffix(strings.TrimSuffix(u.Path, "/"), "/mcp") + "/api/codec/snapshot"
	q := u.Query()
	q.Set("session_id", sessionID)
	u.RawQuery = q.Encode()
	u.Fragment = ""
	return u.String()
}

func marshalNoEscapeHTML(v any) (json.RawMessage, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSpace(buf.Bytes()), nil
}
