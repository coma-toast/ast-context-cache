# LiteLLM Symbol Codec Callback

Drop-in `CustomLogger` callback for LiteLLM Proxy that keeps the LLM and `ast-context-cache` inside a single compressed symbol space while deterministically expanding symbols back to plain text/code on the outer edge (SSE streams, non-streaming replies, and non-`ast-context-cache` tool-call arguments).

## How it works

1. **Incoming messages (`messages`):** `[codec: ...]` delta legends emitted by `ast-context-cache` stay in the prompt; the callback reads `X-Ast-Session-Id` (or `metadata.session_id` / `metadata.trace_id` / `user`) and resolves the session codebook from:
   - `GET {AST_CODEC_URL}/api/codec/snapshot?session_id={sid}` (5s TTL cache, auto-refreshed when a newer `[codec: ...]` block appears), and/or
   - **In-band `[codec: ...]` parsing** directly from chat history when LiteLLM cannot reach `ast-mcp` over localhost.
2. **Streaming SSE (`async_post_call_streaming_iterator_hook`):**
   - `delta.content` passes through a zero-lag byte-trie `StreamingDecoder` (identical semantics to `internal/codec/decoder.go`), buffering only while a symbol prefix (`§` or active 1-token glyph) is incomplete and handling mid-UTF-8 SSE chunk splits.
   - `delta.tool_calls` for `ast-context-cache` tools pass through **unchanged in symbol space**.
   - `delta.tool_calls` for external tools (`edit_file`, `bash`, etc.) buffer argument fragments until completion, parse JSON first, decode every string value recursively, and re-serialize valid JSON.
3. **Non-streaming (`async_post_call_success_hook`):** Decodes `choices[].message.content` and non-`ast-context-cache` tool-call arguments identically.

## Configuration

Add the directory containing `symbol_codec_callback.py` to `PYTHONPATH` in your LiteLLM proxy container/environment and register the instance in `litellm_config.yaml`:

```yaml
litellm_settings:
  callbacks:
    - symbol_codec_callback.proxy_handler_instance
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AST_CODEC_URL` | `http://127.0.0.1:7821` | Base URL of the `ast-mcp` server serving `/api/codec/snapshot` (optional when relying on in-band `[codec: ...]` legends). |
| `AST_CODEC_TOKEN` | `""` | Optional bearer token sent as `Authorization: Bearer ...` if `ast-mcp` enforces remote HTTP auth. |

## Running tests

```bash
python3 -m unittest discover -s integrations/litellm -v
```
