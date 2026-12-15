# Dragonfly for Pi (`@dragonfly/pi`) *(formerly `pi-ade`)*

High-performance Pi coding-agent extension bridging Pi with Dragonfly and Dragonfly Engine to provide symbol-space compression, virtual context management, memory pinning, live file draft context injection, and adaptive thinking escalation.

## Overview

The Dragonfly Pi extension bridges Pi with the Dragonfly server to deliver:

- **Symbol Codec**: Compress tool outputs using learned macro and template symbols, reducing token consumption by 40–70%
- **Virtual Context**: Store and retrieve large tool results off-session with `[ctx_*]` references
- **Memory Pinning**: Automatically inject session memory into system prompts for KV cache prefix stability
- **Dragonfly Engine Request Controls**: Forward `x-dragonfly-session-id` (and legacy `x-ast-session-id`), `ast_draft_texts`, `specprefill`, `cache_pin_prefix_tokens`, `thinking_budget`, `no_repeat_ngram_size`, and Qwen thinking guards to Dragonfly Engine (oMLX)
- **Adaptive Thinking**: Escalate thinking level on errors, de-escalate on clean turns
- **Intelligent Pruning**: Offload stale tool outputs when context usage exceeds threshold

## Installation

### As a Pi Package

Add to your project's `package.json`:

```json
{
  "dependencies": {
    "@dragonfly/pi": "workspace:*"
  },
  "pi": {
    "extensions": ["@dragonfly/pi"]
  }
}
```

### Manual Registration

```typescript
import dragonflyExtension from "@dragonfly/pi/extensions/dragonfly.ts";

export default function (pi) {
  dragonflyExtension(pi);
}
```

*(For backward compatibility, `@dragonfly/pi/extensions/ast-ade.ts` exports a shim forwarding to `extensions/dragonfly.ts`.)*

## Configuration

All configuration is via environment variables:

### Core Settings

- **`DRAGONFLY_PI_ENABLED`**: Set to `"false"` to disable the extension (default: enabled)
- **`DRAGONFLY_PI_REGISTER_MCP`**: Set to `"false"` to skip MCP server registration (default: register)
- **`DRAGONFLY_PI_MCP_SERVER_NAME`**: Registered MCP server key in Pi (default: `"dragonfly"`)
- **`DRAGONFLY_MCP_URL`**: MCP server URL (default: `${DRAGONFLY_API_BASE}/mcp`)
- **`DRAGONFLY_API_BASE`**: Dragonfly HTTP/Codec API base URL (default: `http://127.0.0.1:7821`)
- **`DRAGONFLY_SESSION_ID`**: Session ID for codec state and headers (default: `dragonfly-pi-<uuid8>`)
- **`DRAGONFLY_TOKEN`**: Bearer token for authentication
- **`DRAGONFLY_PI_TIMEOUT_MS`**: Request timeout in milliseconds (default: `1500`)

### Tool Codec

- **`DRAGONFLY_PI_OFFLOAD_CHARS`**: Character threshold for offloading tool results (default: `6000`)
- **`DRAGONFLY_PI_MIN_ENCODE_CHARS`**: Minimum characters to trigger encoding (default: `120`)
- **`DRAGONFLY_PI_TEMPLATES_ONLY`**: Set to `"false"` to allow full symbol codec (default: `"true"`, templates only)

### Cache Compaction

- **`DRAGONFLY_PI_PRUNE_PCT`**: Context usage percentage to trigger pruning (default: `65`)
- **`DRAGONFLY_PI_PRUNE_KEEP_RECENT`**: Number of recent entries to protect (default: `6`)
- **`DRAGONFLY_PI_PRUNE_MIN_CHARS`**: Minimum tool result length to prune (default: `3000`)
- **`DRAGONFLY_PI_ENABLE_PRUNE`**: Set to `"false"` to disable pruning (default: enabled)
- **`DRAGONFLY_PI_PIN_MEMORY`**: Set to `"false"` to disable memory pinning (default: enabled)

### Adaptive Thinking & Dragonfly Engine Controls

- **`DRAGONFLY_PI_ADAPTIVE_THINKING`**: Set to `"true"` to enable adaptive thinking (default: disabled)
- **`DRAGONFLY_PI_ADAPTIVE_ERROR_THRESHOLD`**: Consecutive errors to escalate thinking (default: `2`)
- **`DRAGONFLY_PI_ADAPTIVE_MAX_THINKING`**: Maximum thinking level (`off`, `low`, `medium`, `high`, `xhigh`; default: `medium`)
- **`DRAGONFLY_PI_QWEN_THINKING_GUARD`**: Set to `"false"` to disable Qwen `enable_thinking: false` guard when thinking is `off` (default: enabled)
- **`DRAGONFLY_PI_THINKING_BUDGET`**: Optional positive integer injected as `thinking_budget` when thinking is active
- **`DRAGONFLY_PI_NO_REPEAT_NGRAM`**: Optional positive integer injected as `no_repeat_ngram_size`
- **`DRAGONFLY_PI_NGRAM_WINDOW`**: Optional positive integer injected as `ngram_window`
- **`DRAGONFLY_PI_SPECPREFILL`**: Set to `"true"` to inject `specprefill: true`
- **`DRAGONFLY_PI_SPECPREFILL_KEEP_PCT`**: Optional positive float injected as `specprefill_keep_pct`
- **`DRAGONFLY_PI_SPECPREFILL_THRESHOLD`**: Optional positive integer injected as `specprefill_threshold`
- **`DRAGONFLY_PI_CACHE_PIN_PREFIX_TOKENS`**: Optional positive integer injected as `cache_pin_prefix_tokens`
- **`DRAGONFLY_PI_CACHE_PIN_TTL_S`**: Optional positive float injected as `cache_pin_ttl_s`
- **`DRAGONFLY_PI_DRAFT_CONTEXT`**: Set to `"true"` to inject bounded recent file-read snippets as `ast_draft_texts`

### Legacy Compatibility

Every `DRAGONFLY_PI_*` and `DRAGONFLY_*` variable above automatically falls back to its legacy alias when unset (`DRAGONFLY_*` wins when both are set):

- `DRAGONFLY_API_BASE` → `AST_CODEC_API_BASE`
- `DRAGONFLY_MCP_URL` → `AST_MCP_URL`
- `DRAGONFLY_SESSION_ID` → `AST_CODEC_SESSION_ID`
- `DRAGONFLY_TOKEN` → `AST_CODEC_TOKEN`
- `DRAGONFLY_PI_*` → `AST_ADE_*` (e.g., `AST_ADE_ENABLED`, `AST_ADE_DRAFT_CONTEXT`, `AST_ADE_ADAPTIVE_THINKING`)

Legacy TypeScript symbols (`src/ast-client.ts`, `AstClient`, `isAstToolName`, `formatAstStatus`, `extensions/ast-ade.ts`, `/ast-status`) also remain available as compatibility aliases.

## Architecture

### Modules

- **`src/env.ts`**: Environment lookup helper implementing phased `DRAGONFLY_*` → legacy `AST_*` resolution
- **`src/dragonfly-client.ts`**: HTTP client for Dragonfly codec API and MCP tools (`src/ast-client.ts` re-exports compat aliases)
- **`src/tool-codec.ts`**: Tool result compression, Dragonfly MCP tool exclusion, draft snippet capture, and tool call decoding
- **`src/thinking-router.ts`**: Adaptive thinking escalation, Qwen guard, and opt-in Dragonfly Engine (oMLX) request parameters
- **`src/cache-and-compaction.ts`**: Memory pinning, context pruning, and session compaction
- **`src/ui-decoder.ts`**: Client-side snapshot decoding and `/dragonfly-status` formatting
- **`extensions/dragonfly.ts`**: Pi extension entry point and hook wiring (`extensions/ast-ade.ts` forwards for legacy imports)

### Data Flow

1. **Session Start**: Client warms `/health` and `/api/codec/snapshot`
2. **Before Agent Start**: Memory is recalled and pinned to system prompt (KV cache prefix)
3. **Before Provider Request**: Session headers (`x-dragonfly-session-id` / `x-ast-session-id`) and configured Engine knobs (`ast_draft_texts`, `specprefill`, etc.) are attached
4. **Tool Call**: Tool inputs are decoded if they contain codec symbols
5. **Tool Result**: Read snippets update the draft buffer; large outputs are encoded or offloaded to virtual context
6. **Turn End**: Context usage is monitored; stale entries are pruned if threshold exceeded
7. **Session Compaction**: Active refs and file ops are archived before compaction

### Symbol Codec

The codec learns project-specific patterns:

- **Paths**: Compress long file paths to short symbols (e.g., `§cn` for `internal/codec/`)
- **Macros**: Replace repeated code patterns with single tokens (e.g., `①` for common constructs)
- **Templates**: Parameterized patterns with `$1..$9` placeholders (e.g., `func $1($2 $3) { ... }`)

Symbols are mined from your codebase and stored in session-scoped snapshots. The client-side decoder expands symbols synchronously during UI rendering.

## Commands

### `/dragonfly-status` *(alias `/ast-status`)*

Display current Dragonfly Pi extension status:

```
/dragonfly-status
```

Shows:
- Server URL, session ID, and project path
- Offload/encode/decode statistics
- Cached snapshot entry count
- Memory pinning status
- Adaptive thinking level

## Testing

Run the test suite:

```bash
node --test integrations/pi-ade/tests/dragonfly.test.ts
```

Tests cover:
- HTTP client operations (health, encode, decode, snapshot, stats) and `DRAGONFLY_*` → `AST_*` env fallback
- MCP tool calls (JSON and SSE responses)
- Tool result compression and offloading
- Tool call decoding and Dragonfly MCP tool filtering
- Cache compaction and pruning
- Adaptive thinking escalation and Dragonfly Engine parameter injection
- UI decoder (macros, templates, escapes, `/dragonfly-status`)
- Extension wiring, hook registration, and compatibility shims

All tests use an inline HTTP mock server and require no external dependencies.

## Compatibility

- **Node.js**: v26+ (native TypeScript type-stripping)
- **Pi**: 1.8.0+
- **TypeScript**: Type-compatible with Pi's `ExtensionAPI` (no runtime imports from `@earendil-works/*`)

## License

Private — internal use only.

## See Also

- [Dragonfly Server](../../README.md)
- [Pi Extensions Documentation](https://github.com/earendil-works/pi)
