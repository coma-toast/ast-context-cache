package mcp

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	appctx "github.com/coma-toast/dragonfly/internal/context"
	"github.com/coma-toast/dragonfly/internal/db"
	"github.com/coma-toast/dragonfly/internal/hubclient"
	"github.com/coma-toast/dragonfly/internal/pathmap"
	"github.com/coma-toast/dragonfly/internal/sys"
)

var (
	defaultPathMap atomic.Pointer[pathmap.Mapper]
	hubClient      atomic.Pointer[hubclient.Client]
)

// SetDefaultPathMap configures the server-wide fallback guest=host path mapper.
func SetDefaultPathMap(m *pathmap.Mapper) {
	defaultPathMap.Store(m)
}

// GetDefaultPathMap returns the configured fallback path mapper, or nil.
func GetDefaultPathMap() *pathmap.Mapper {
	return defaultPathMap.Load()
}

// SetHubClient configures the Pattern B federated hub client.
func SetHubClient(c *hubclient.Client) {
	hubClient.Store(c)
}

// GetHubClient returns the configured Pattern B hub client, or nil in standalone mode.
func GetHubClient() *hubclient.Client {
	return hubClient.Load()
}

type requestOptions struct {
	ctx        context.Context
	pathMap    *pathmap.Mapper
	rawPathMap string
}

func extractRequestOptions(r *http.Request) requestOptions {
	if r == nil {
		return requestOptions{pathMap: GetDefaultPathMap()}
	}
	headerVals := r.Header.Values(pathmap.HeaderName)
	var rawParts []string
	for _, v := range headerVals {
		if trimmed := strings.TrimSpace(v); trimmed != "" {
			rawParts = append(rawParts, trimmed)
		}
	}
	return requestOptions{
		ctx:        r.Context(),
		pathMap:    pathmap.Merge(GetDefaultPathMap(), pathmap.ParseHeaders(headerVals)),
		rawPathMap: strings.Join(rawParts, ","),
	}
}

var hubForwardedTools = map[string]bool{
	// Context / CLM (11)
	"store_context":          true,
	"edit_context":           true,
	"define_context_fn":      true,
	"apply_context_fn":       true,
	"list_context_fns":       true,
	"fetch_context":          true,
	"list_context":           true,
	"search_context":         true,
	"flush_context":          true,
	"report_kv_repair_event": true,
	"get_pinned_note":        true,
	// Memory (3)
	"store_memory":  true,
	"recall_memory": true,
	"forget_memory": true,
	// Handoff (3)
	"handoff":      true,
	"open_handoff": true,
	"scratchpad":   true,
	// Docs (6)
	"search_docs":       true,
	"fetch_doc":         true,
	"add_doc_source":    true,
	"remove_doc_source": true,
	"list_doc_sources":  true,
	"update_doc_source": true,
}

func isHubForwardedTool(name string, toolArgs map[string]any) bool {
	if hubForwardedTools[name] {
		return true
	}
	return name == "search_semantic" && strArg(toolArgs, "doc_type") == "doc"
}

func rewriteContentText(content []map[string]interface{}, pm *pathmap.Mapper) {
	if pm == nil || len(content) == 0 {
		return
	}
	for _, item := range content {
		if item == nil {
			continue
		}
		if typ, ok := item["type"].(string); ok && typ != "" && typ != "text" {
			continue
		}
		if text, ok := item["text"].(string); ok && text != "" {
			item["text"] = pm.RewriteText(text)
		}
	}
}

func forwardToolToHub(
	w http.ResponseWriter,
	rpcID any,
	toolName string,
	toolArgs, rawArgs map[string]interface{},
	projectPath string,
	reqOpts requestOptions,
	hc *hubclient.Client,
	start time.Time,
	cpuStart sys.CPUSample,
) {
	res, err := hc.CallTool(reqOpts.ctx, toolName, toolArgs, reqOpts.rawPathMap)
	if err != nil {
		errPayload, _ := json.Marshal(map[string]string{"error": "hub forward " + toolName + ": " + err.Error()})
		logToolQuery(toolName, rawArgs, len(errPayload), 0, 0, appctx.SavingsMeta{}, start, cpuStart, projectPath, err.Error())
		writeToolResult(w, rpcID, []map[string]interface{}{{"type": "text", "text": string(errPayload)}}, true, nil)
		return
	}
	content := make([]map[string]interface{}, len(res.Content))
	for i, item := range res.Content {
		content[i] = maps.Clone(item)
	}
	rewriteContentText(content, reqOpts.pathMap)

	resultChars := 0
	outTokens := 0
	errMsg := ""
	for _, item := range content {
		if text, ok := item["text"].(string); ok {
			resultChars += len(text)
			outTokens += db.EstimateTokens(text)
			if res.IsError && errMsg == "" {
				errMsg = text
			}
		}
	}
	logToolQuery(toolName, rawArgs, resultChars, 0, outTokens, appctx.SavingsMeta{}, start, cpuStart, projectPath, errMsg)
	var meta toolMeta
	if len(res.Meta) > 0 {
		meta = toolMeta(maps.Clone(res.Meta))
	}
	writeToolResult(w, rpcID, content, res.IsError, meta)
}
