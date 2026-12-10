# AST Context Cache — Pi ADE (Agentic Development Environment)

High-performance integration for Pi coding agent providing symbol-space compression, virtual context management, memory persistence, and adaptive thinking escalation.

## Overview

The AST ADE extension bridges Pi with the AST Context Cache server to deliver:

- **Symbol Codec**: Compress tool outputs using learned macro and template symbols, reducing token consumption by 40-70%
- **Virtual Context**: Store and retrieve large tool results off-session with `[ctx_*]` references
- **Memory Pinning**: Automatically inject session memory into system prompts for KV cache prefix stability
- **Adaptive Thinking**: Escalate thinking level on errors, de-escalate on clean turns
- **Intelligent Pruning**: Offload stale tool outputs when context usage exceeds threshold

## Installation

### As a Pi Package

Add to your project's `package.json`:

```json
{
  "dependencies": {
    "@ast-context-cache/pi-ade": "workspace:*"
  },
  "pi": {
    "extensions": ["@ast-context-cache/pi-ade"]
  }
}
```

### Manual Registration

```typescript
import astAdeExtension from "@ast-context-cache/pi-ade/extensions/ast-ade.ts";

export default function(pi) {
  astAdeExtension(pi);
}
```

## Configuration

All configuration is via environment variables:

### Core Settings

- **`AST_ADE_ENABLED`**: Set to `"false"` to disable the extension (default: enabled)
- **`AST_ADE_REGISTER_MCP`**: Set to `"false"` to skip MCP server registration (default: register)
- **`AST_MCP_URL`**: MCP server URL (default: `${AST_CODEC_API_BASE}/mcp`)
- **`AST_CODEC_API_BASE`**: Codec API base URL (default: `http://127.0.0.1:7821`)
- **`AST_CODEC_SESSION_ID`**: Session ID for codec state (default: auto-generated)
- **`AST_CODEC_TOKEN`**: Bearer token for authentication

### Tool Codec

- **`AST_ADE_OFFLOAD_CHARS`**: Character threshold for offloading tool results (default: 6000)
- **`AST_ADE_MIN_ENCODE_CHARS`**: Minimum characters to trigger encoding (default: 120)
- **`AST_ADE_TEMPLATES_ONLY`**: Set to `"false"` to allow full symbol codec (default: `"true"`, templates only)

### Cache Compaction

- **`AST_ADE_PRUNE_PCT`**: Context usage percentage to trigger pruning (default: 65)
- **`AST_ADE_PRUNE_KEEP_RECENT`**: Number of recent entries to protect (default: 6)
- **`AST_ADE_PRUNE_MIN_CHARS`**: Minimum tool result length to prune (default: 3000)
- **`AST_ADE_ENABLE_PRUNE`**: Set to `"false"` to disable pruning (default: enabled)
- **`AST_ADE_PIN_MEMORY`**: Set to `"false"` to disable memory pinning (default: enabled)

### Adaptive Thinking

- **`AST_ADE_ADAPTIVE_THINKING`**: Set to `"true"` to enable adaptive thinking (default: disabled)
- **`AST_ADE_ADAPTIVE_ERROR_THRESHOLD`**: Consecutive errors to escalate thinking (default: 2)
- **`AST_ADE_ADAPTIVE_MAX_THINKING`**: Maximum thinking level (`off`, `low`, `medium`, `high`, `xhigh`; default: `medium`)
- **`AST_ADE_QWEN_THINKING_GUARD`**: Set to `"false"` to disable Qwen thinking guard (default: enabled)

## Architecture

### Modules

- **`src/ast-client.ts`**: HTTP client for codec API and MCP tools
- **`src/tool-codec.ts`**: Tool result compression and tool call decoding
- **`src/thinking-router.ts`**: Adaptive thinking escalation and Qwen guard
- **`src/cache-and-compaction.ts`**: Memory pinning, context pruning, and session compaction
- **`src/ui-decoder.ts`**: Client-side snapshot decoding and status formatting
- **`extensions/ast-ade.ts`**: Pi extension entry point and hook wiring

### Data Flow

1. **Session Start**: Client warms health check and codec snapshot
2. **Before Agent Start**: Memory is recalled and pinned to system prompt (KV cache prefix)
3. **Tool Call**: Tool inputs are decoded if they contain codec symbols
4. **Tool Result**: Large outputs are encoded or offloaded to virtual context
5. **Turn End**: Context usage is monitored; stale entries are pruned if threshold exceeded
6. **Session Compaction**: Active refs and file ops are archived before compaction

### Symbol Codec

The codec learns project-specific patterns:

- **Paths**: Compress long file paths to short symbols (e.g., `§cn` for `internal/codec/`)
- **Macros**: Replace repeated code patterns with single tokens (e.g., `①` for common constructs)
- **Templates**: Parameterized patterns with `$1..$9` placeholders (e.g., `func $1($2 $3) { ... }`)

Symbols are mined from your codebase and stored in session-scoped snapshots. The client-side decoder expands symbols synchronously during UI rendering.

## Commands

### `/ast-status`

Display current AST Context Cache status:

```
/ast-status
```

Shows:
- Server URL and session ID
- Offload/encode/decode statistics
- Cached snapshot entry count
- Memory pinning status
- Adaptive thinking level

## Testing

Run the test suite:

```bash
node --test integrations/pi-ade/tests/ast-ade.test.ts
```

Tests cover:
- HTTP client operations (health, encode, decode, snapshot, stats)
- MCP tool calls (JSON and SSE responses)
- Tool result compression and offloading
- Tool call decoding
- Cache compaction and pruning
- Adaptive thinking escalation
- UI decoder (macros, templates, escapes)
- Extension wiring and hook registration

All tests use an inline HTTP mock server and require no external dependencies.

## Compatibility

- **Node.js**: v26+ (native TypeScript type-stripping)
- **Pi**: 1.8.0+
- **TypeScript**: Type-compatible with Pi's `ExtensionAPI` (no runtime imports from `@earendil-works/*`)

## License

Private — internal use only.

## See Also

- [AST Context Cache Server](../../README.md)
- [Pi Extensions Documentation](https://github.com/earendil-works/pi)