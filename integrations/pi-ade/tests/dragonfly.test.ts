import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

import { DragonflyClient, createEmptyStats } from "../src/dragonfly-client.ts";
import { AstClient } from "../src/ast-client.ts";
import {
  handleToolResult,
  handleToolCall,
  isDragonflyToolName,
  isAstToolName,
  hasNonAsciiOrUnicodeEscape,
  loadToolCodecConfig,
  recordDraftText
} from "../src/tool-codec.ts";
import {
  loadCacheCompactionConfig,
  handleBeforeAgentStart,
  handleTurnEndPrune,
  handleSessionBeforeCompact,
  createCacheCompactionState
} from "../src/cache-and-compaction.ts";
import {
  loadThinkingRouterConfig,
  handleBeforeProviderHeaders,
  handleBeforeProviderRequest,
  handleAdaptiveThinkingTurnEnd,
  createAdaptiveThinkingState
} from "../src/thinking-router.ts";
import {
  decodeWithSnapshot,
  createMarkdownTransformer,
  formatDragonflyStatus,
  formatAstStatus
} from "../src/ui-decoder.ts";
import { registerDragonflyExtension } from "../extensions/dragonfly.ts";
import { registerAstAdeExtension } from "../extensions/ast-ade.ts";

let mockServer: http.Server | null = null;
let mockPort = 0;
let mockUrls: { base: string; mcp: string } = { base: "", mcp: "" };

const requestCounts = {
  health: 0,
  encode: 0,
  decode: 0,
  snapshot: 0,
  stats: 0,
  mcp: 0
};

const lastRequests = {
  encodeBody: null as any,
  decodeBody: null as any,
  mcpBody: null as any
};

const mockConfig = {
  mcpMode: "json" as "json" | "sse" | "both",
  healthStatus: 200,
  encodeStatus: 200,
  decodeStatus: 200,
  snapshotStatus: 200,
  statsStatus: 200,
  mcpStatus: 200
};

before(async () => {
  mockServer = http.createServer((req, res) => {
    let body = "";
    req.on("data", chunk => {
      body += chunk.toString();
    });
    req.on("end", () => {
      const url = new URL(req.url || "", `http://127.0.0.1:${mockPort}`);
      const path = url.pathname;

      if (path === "/health") {
        requestCounts.health++;
        res.writeHead(mockConfig.healthStatus, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ status: "ok", version: "1.0.0" }));
      } else if (path === "/api/codec/encode") {
        requestCounts.encode++;
        lastRequests.encodeBody = JSON.parse(body);
        res.writeHead(mockConfig.encodeStatus, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          enabled: true,
          session_id: lastRequests.encodeBody.session_id,
          resolved_session_id: lastRequests.encodeBody.session_id,
          text: "ENCODED_TEXT",
          delta_legend: "LEGEND",
          stats: { tokens_saved: 10 },
          changed: true
        }));
      } else if (path === "/api/codec/decode") {
        requestCounts.decode++;
        lastRequests.decodeBody = JSON.parse(body);
        res.writeHead(mockConfig.decodeStatus, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          session_id: lastRequests.decodeBody.session_id,
          resolved_session_id: lastRequests.decodeBody.session_id,
          text: "DECODED_TEXT",
          changed: true
        }));
      } else if (path === "/api/codec/snapshot") {
        requestCounts.snapshot++;
        res.writeHead(mockConfig.snapshotStatus, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          enabled: true,
          session_id: url.searchParams.get("session_id") || "test-session",
          resolved_session_id: url.searchParams.get("session_id") || "test-session",
          has_entries: true,
          snapshot: {
            alphabet: "abc",
            escape_sigil: "§",
            entries: [
              { id: 1, symbol: "MACRO1", value: "MACRO_VALUE", kind: "macro", orig_tokens: 10, sym_tokens: 1, seen_count: 1 }
            ]
          }
        }));
      } else if (path === "/api/codec/stats") {
        requestCounts.stats++;
        res.writeHead(mockConfig.statsStatus, { "Content-Type": "application/json" });
        res.end(JSON.stringify({
          enabled: true,
          alphabet: "abc",
          active_sessions: 1,
          total_entries: 10,
          total_tokens_saved: 100
        }));
      } else if (path === "/mcp") {
        requestCounts.mcp++;
        lastRequests.mcpBody = JSON.parse(body);

        const callName = lastRequests.mcpBody.params?.name;

        if (callName === "store_context") {
          if (mockConfig.mcpMode === "sse") {
            res.writeHead(mockConfig.mcpStatus, { "Content-Type": "text/event-stream" });
            res.end(`data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\\"ref\\":\\"ctx_123\\",\\"text\\":\\"stored successfully\\"}"}]}}\n\n`);
          } else {
            res.writeHead(mockConfig.mcpStatus, { "Content-Type": "application/json" });
            res.end(JSON.stringify({
              jsonrpc: "2.0",
              id: 1,
              result: {
                content: [{ type: "text", text: JSON.stringify({ ref: "ctx_123", text: "stored successfully" }) }]
              }
            }));
          }
        } else if (callName === "recall_memory") {
          if (mockConfig.mcpMode === "sse") {
            res.writeHead(mockConfig.mcpStatus, { "Content-Type": "text/event-stream" });
            res.end(`data: {"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"recalled memory"}]}}\n\n`);
          } else {
            res.writeHead(mockConfig.mcpStatus, { "Content-Type": "application/json" });
            res.end(JSON.stringify({
              jsonrpc: "2.0",
              id: 2,
              result: {
                content: [{ type: "text", text: "recalled memory" }]
              }
            }));
          }
        } else {
          if (mockConfig.mcpMode === "sse") {
            res.writeHead(mockConfig.mcpStatus, { "Content-Type": "text/event-stream" });
            res.end(`data: {"jsonrpc":"2.0","id":99,"result":{"content":[{"type":"text","text":"{}"}]}}\n\n`);
          } else {
            res.writeHead(mockConfig.mcpStatus, { "Content-Type": "application/json" });
            res.end(JSON.stringify({
              jsonrpc: "2.0",
              id: 99,
              result: { content: [{ type: "text", text: "{}" }] }
            }));
          }
        }
      } else {
        res.writeHead(404);
        res.end("Not Found");
      }
    });
  });

  await new Promise<void>((resolve) => {
    mockServer!.listen(0, "127.0.0.1", () => {
      const addr = mockServer!.address() as any;
      mockPort = addr.port;
      mockUrls = {
        base: `http://127.0.0.1:${mockPort}`,
        mcp: `http://127.0.0.1:${mockPort}/mcp`
      };
      resolve();
    });
  });
});

after(() => {
  if (mockServer) mockServer.close();
});

describe("DragonflyClient", () => {
  it("should fail open when server is unreachable", async () => {
    const client = new DragonflyClient({
      baseUrl: "http://127.0.0.1:12345",
      mcpUrl: "http://127.0.0.1:12345/mcp",
      timeoutMs: 100
    });
    assert.equal(await client.health(), null);
    assert.equal(await client.encode("test"), null);
    assert.equal(await client.decode("test"), null);
    assert.equal(await client.snapshot(), null);
    assert.equal(await client.stats(), null);
    assert.equal(await client.storeContext("test", "test"), null);
    assert.equal(await client.recallMemory(), null);
  });

  it("should resolve DRAGONFLY_* env vars with precedence over AST_* legacy aliases", () => {
    const primary = new DragonflyClient({
      env: {
        DRAGONFLY_API_BASE: "http://127.0.0.1:9001",
        AST_CODEC_API_BASE: "http://127.0.0.1:7821",
        DRAGONFLY_MCP_URL: "http://127.0.0.1:9001/custom-mcp",
        AST_MCP_URL: "http://127.0.0.1:7821/mcp",
        DRAGONFLY_SESSION_ID: "df-sess",
        AST_CODEC_SESSION_ID: "ast-sess",
        DRAGONFLY_TOKEN: "df-tok",
        AST_CODEC_TOKEN: "ast-tok",
        DRAGONFLY_PI_TIMEOUT_MS: "2500",
        AST_ADE_TIMEOUT_MS: "900"
      }
    });
    assert.equal(primary.baseUrl, "http://127.0.0.1:9001");
    assert.equal(primary.mcpUrl, "http://127.0.0.1:9001/custom-mcp");
    assert.equal(primary.sessionId, "df-sess");
    assert.equal(primary.token, "df-tok");
    assert.equal(primary.timeoutMs, 2500);

    const legacy = new DragonflyClient({
      env: {
        AST_CODEC_API_BASE: "http://127.0.0.1:8888",
        AST_MCP_URL: "http://127.0.0.1:8888/mcp",
        AST_CODEC_SESSION_ID: "legacy-sess",
        AST_CODEC_TOKEN: "legacy-tok",
        AST_ADE_TIMEOUT_MS: "3200"
      }
    });
    assert.equal(legacy.baseUrl, "http://127.0.0.1:8888");
    assert.equal(legacy.mcpUrl, "http://127.0.0.1:8888/mcp");
    assert.equal(legacy.sessionId, "legacy-sess");
    assert.equal(legacy.token, "legacy-tok");
    assert.equal(legacy.timeoutMs, 3200);

    const defaults = new DragonflyClient({ env: {} });
    assert.ok(defaults.sessionId.startsWith("dragonfly-pi-"));
  });

  it("should keep AstClient compat shim working", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    assert.ok(client instanceof DragonflyClient);
    const res = await client.health();
    assert.ok(res);
    assert.equal(res.status, "ok");
  });

  it("should handle health()", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const res = await client.health();
    assert.ok(res);
    assert.equal(res.status, "ok");
  });

  it("should handle encode()", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const res = await client.encode("test text");
    assert.ok(res);
    assert.equal(res.text, "ENCODED_TEXT");
    assert.equal(res.changed, true);
    assert.equal(lastRequests.encodeBody.templates_only, true);
  });

  it("should handle decode()", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const res = await client.decode("encoded text");
    assert.ok(res);
    assert.equal(res.text, "DECODED_TEXT");
  });

  it("should handle stats()", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const res = await client.stats();
    assert.ok(res);
    assert.equal(res.total_entries, 10);
  });

  it("should cache snapshot within TTL and respect invalidateSnapshot()", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base, snapshotTtlMs: 5000 });

    const res1 = await client.snapshot();
    assert.ok(res1);
    assert.equal(requestCounts.snapshot, 1);

    const res2 = await client.snapshot();
    assert.ok(res2);
    assert.equal(requestCounts.snapshot, 1);

    client.invalidateSnapshot();
    assert.equal(client.getCachedSnapshot(), null);

    const res3 = await client.snapshot();
    assert.ok(res3);
    assert.equal(requestCounts.snapshot, 2);
  });

  it("should handle callMcpTool with application/json", async () => {
    mockConfig.mcpMode = "json";
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const res = await client.storeContext("content", "label");
    assert.ok(res);
    assert.equal(res.ref, "ctx_123");
  });

  it("should handle callMcpTool with text/event-stream", async () => {
    mockConfig.mcpMode = "sse";
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const res = await client.storeContext("content", "label");
    assert.ok(res);
    assert.equal(res.ref, "ctx_123");
  });

  it("should handle recallMemory()", async () => {
    mockConfig.mcpMode = "json";
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const mem = await client.recallMemory("query");
    assert.equal(mem, "recalled memory");
  });
});

describe("Tool Codec", () => {
  it("should identify Dragonfly and legacy AST tools correctly", () => {
    assert.equal(isDragonflyToolName("mcp__dragonfly__optimize_repo"), true);
    assert.equal(isDragonflyToolName("dragonfly:get_context_capsule"), true);
    assert.equal(isDragonflyToolName("optimize_repo"), true);
    assert.equal(isDragonflyToolName("get_draft_context"), true);
    assert.equal(isDragonflyToolName("mcp__ast-context-cache__get_context_capsule"), true);
    assert.equal(isDragonflyToolName("get_file_context"), true);
    assert.equal(isAstToolName("optimize_repo"), true);
    assert.equal(isDragonflyToolName("read"), false);
    assert.equal(isDragonflyToolName("bash"), false);
    assert.equal(isDragonflyToolName("dragonfly_custom_unrelated"), false);
    assert.equal(hasNonAsciiOrUnicodeEscape("café"), true);
    assert.equal(hasNonAsciiOrUnicodeEscape("ascii"), false);
  });

  it("should load tool codec config from DRAGONFLY_PI_* with AST_ADE_* fallback", () => {
    const primary = loadToolCodecConfig({
      DRAGONFLY_PI_OFFLOAD_CHARS: "8000",
      AST_ADE_OFFLOAD_CHARS: "2000",
      DRAGONFLY_PI_MIN_ENCODE_CHARS: "250",
      AST_ADE_MIN_ENCODE_CHARS: "50",
      DRAGONFLY_PI_TEMPLATES_ONLY: "false",
      AST_ADE_TEMPLATES_ONLY: "true"
    });
    assert.equal(primary.offloadChars, 8000);
    assert.equal(primary.minEncodeChars, 250);
    assert.equal(primary.templatesOnly, false);

    const legacy = loadToolCodecConfig({
      AST_ADE_OFFLOAD_CHARS: "1500",
      AST_ADE_MIN_ENCODE_CHARS: "90",
      AST_ADE_TEMPLATES_ONLY: "false"
    });
    assert.equal(legacy.offloadChars, 1500);
    assert.equal(legacy.minEncodeChars, 90);
    assert.equal(legacy.templatesOnly, false);
  });

  it("should skip isError:true and Dragonfly tools in handleToolResult", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const config = loadToolCodecConfig({});
    const stats = createEmptyStats();

    let res = await handleToolResult(
      { toolName: "read", isError: true, content: [{ type: "text", text: "err" }] },
      client,
      config,
      stats
    );
    assert.equal(res, undefined);

    res = await handleToolResult(
      { toolName: "mcp__dragonfly__optimize_repo", content: [{ type: "text", text: "res" }] },
      client,
      config,
      stats
    );
    assert.equal(res, undefined);

    res = await handleToolResult(
      { toolName: "mcp__ast-context-cache__get_context_capsule", content: [{ type: "text", text: "res" }] },
      client,
      config,
      stats
    );
    assert.equal(res, undefined);
  });

  it("should encode medium/large outputs and update stats", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const config = loadToolCodecConfig({});
    const stats = createEmptyStats();

    const text = "a".repeat(150);
    const res = await handleToolResult(
      { toolName: "read", input: { path: "test.ts" }, content: [{ type: "text", text }] },
      client,
      config,
      stats
    );

    assert.ok(res);
    assert.equal(res.content[0].text, "LEGEND\n\nENCODED_TEXT");
    assert.equal(stats.encodes, 1);
    assert.equal(stats.codecTokensSaved, 10);
  });

  it("should offload outputs exceeding offloadChars and tag dragonfly-pi", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const config = loadToolCodecConfig({ DRAGONFLY_PI_OFFLOAD_CHARS: "100" });
    const stats = createEmptyStats();

    const text = "b".repeat(3000);
    const res = await handleToolResult(
      { toolName: "bash", input: { command: "echo hi" }, content: [{ type: "text", text }] },
      client,
      config,
      stats
    );

    assert.ok(res);
    assert.ok(res.content[0].text.includes("ctx_123"));
    assert.deepEqual(lastRequests.mcpBody.params.arguments.tags, ["dragonfly-pi", "tool-offload", "bash"]);
    assert.equal(stats.offloads, 1);
    assert.ok(stats.offloadedCharsSaved > 0);
  });

  it("should skip decoding ASCII args in handleToolCall", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const stats = createEmptyStats();

    const input = { path: "src/main.ts" };
    await handleToolCall({ toolName: "read", input }, client, stats);

    assert.equal(stats.decodes, 0);
  });

  it("should decode non-ASCII args and update stats in handleToolCall", async () => {
    const client = new DragonflyClient({ baseUrl: mockUrls.base });
    const stats = createEmptyStats();

    const input = { path: "src/café.ts" };
    await handleToolCall({ toolName: "read", input }, client, stats);

    assert.equal(stats.decodes, 1);
    assert.equal(input.path, "DECODED_TEXT");
    assert.equal(stats.lastDecodedTool, "read");
  });
});

describe("Cache Stability & Compaction", () => {
  it("should load compaction config from DRAGONFLY_PI_* with AST_ADE_* fallback", () => {
    const primary = loadCacheCompactionConfig({
      DRAGONFLY_PI_PRUNE_PCT: "75",
      AST_ADE_PRUNE_PCT: "40",
      DRAGONFLY_PI_PRUNE_KEEP_RECENT: "4",
      DRAGONFLY_PI_PRUNE_MIN_CHARS: "2000",
      DRAGONFLY_PI_ENABLE_PRUNE: "true",
      AST_ADE_ENABLE_PRUNE: "false",
      DRAGONFLY_PI_PIN_MEMORY: "false",
      AST_ADE_PIN_MEMORY: "true"
    });
    assert.equal(primary.prunePct, 75);
    assert.equal(primary.keepRecent, 4);
    assert.equal(primary.pruneMinChars, 2000);
    assert.equal(primary.enablePrune, true);
    assert.equal(primary.pinMemory, false);

    const legacy = loadCacheCompactionConfig({
      AST_ADE_PRUNE_PCT: "50",
      AST_ADE_PRUNE_KEEP_RECENT: "3",
      AST_ADE_PRUNE_MIN_CHARS: "500",
      AST_ADE_ENABLE_PRUNE: "false",
      AST_ADE_PIN_MEMORY: "false"
    });
    assert.equal(legacy.prunePct, 50);
    assert.equal(legacy.keepRecent, 3);
    assert.equal(legacy.pruneMinChars, 500);
    assert.equal(legacy.enablePrune, false);
    assert.equal(legacy.pinMemory, false);
  });

  it("should pin memory and return byte-identical systemPrompt suffix across turns", async () => {
    mockConfig.mcpMode = "json";
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const state = createCacheCompactionState();
    const config = loadCacheCompactionConfig({});

    const res1 = await handleBeforeAgentStart({ systemPrompt: "SYS" }, client, state, config);
    assert.ok(res1);
    assert.ok(res1.systemPrompt.includes("MEMORY (pinned)"));
    assert.equal(state.memoryFetched, true);

    const res2 = await handleBeforeAgentStart({ systemPrompt: "SYS" }, client, state, config);
    assert.ok(res2);
    assert.equal(res2.systemPrompt, res1.systemPrompt);
  });

  it("should prune old entries but protect recent ones in handleTurnEndPrune", async () => {
    mockConfig.mcpMode = "json";
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const config = loadCacheCompactionConfig({
      AST_ADE_PRUNE_PCT: "50",
      AST_ADE_PRUNE_MIN_CHARS: "100",
      AST_ADE_PRUNE_KEEP_RECENT: "2"
    });
    const stats = createEmptyStats();
    const state = createCacheCompactionState();

    const contextEntries = [];
    for (let i = 0; i < 10; i++) {
      contextEntries.push({
        id: `e${i}`,
        message: {
          role: "toolResult",
          toolName: "read",
          content: "c".repeat(200)
        }
      });
    }

    const ctx = { getContextUsage: () => ({ percent: 80 }) };
    const res = await handleTurnEndPrune({ context: { contextEntries } }, ctx, client, config, stats, state);

    assert.ok(res);
    assert.equal(res.entries.length, 8);
    assert.equal(stats.offloads, 8);
    assert.deepEqual(lastRequests.mcpBody.params.arguments.tags, ["dragonfly-pi", "pruned"]);

    const res2 = await handleTurnEndPrune({ context: { contextEntries } }, ctx, client, config, stats, state);
    assert.equal(res2, undefined);
  });

  it("should handle session_before_compact", async () => {
    mockConfig.mcpMode = "json";
    const client = new DragonflyClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const state = createCacheCompactionState();
    state.memoryFetched = true;
    state.pinnedPrefixBlock = "PINNED";

    const res = await handleSessionBeforeCompact(
      {
        preparation: {
          firstKeptEntryId: "e10",
          messagesToSummarize: [{ role: "user", content: "Check [ctx_123]" }],
          tokensBefore: 1000,
          fileOps: { readFiles: ["a.ts"], modifiedFiles: ["b.ts"] }
        }
      },
      client,
      state
    );

    assert.ok(res);
    assert.ok(res.compaction.summary.includes("ctx_123"));
    assert.ok(res.compaction.summary.includes("Full archive: [ctx_123]"));
    assert.deepEqual(lastRequests.mcpBody.params.arguments.tags, ["dragonfly-pi", "compaction"]);
    assert.equal(res.compaction.firstKeptEntryId, "e10");
  });

  it("should fail open in handleSessionBeforeCompact if offline", async () => {
    const client = new DragonflyClient({
      baseUrl: "http://127.0.0.1:12345",
      mcpUrl: "http://127.0.0.1:12345/mcp",
      timeoutMs: 100
    });
    const state = createCacheCompactionState();

    const res = await handleSessionBeforeCompact(
      {
        preparation: { firstKeptEntryId: "e1", tokensBefore: 100 }
      },
      client,
      state
    );

    assert.ok(res);
    assert.ok(!res.compaction.summary.includes("Full archive:"));
  });
});

describe("Thinking Router", () => {
  it("should set both x-dragonfly-session-id and x-ast-session-id in handleBeforeProviderHeaders", () => {
    const event = { headers: {} as Record<string, string> };
    handleBeforeProviderHeaders(event, "test-session");
    assert.equal(event.headers["x-dragonfly-session-id"], "test-session");
    assert.equal(event.headers["x-ast-session-id"], "test-session");
  });

  it("should inject chat_template_kwargs in handleBeforeProviderRequest", () => {
    const config = loadThinkingRouterConfig({ DRAGONFLY_PI_QWEN_THINKING_GUARD: "true" });
    const event = { payload: { messages: [] } };
    const res = handleBeforeProviderRequest(event, "off", config);

    assert.ok(res);
    assert.equal((res as any).chat_template_kwargs.enable_thinking, false);
  });

  it("should not clobber existing enable_thinking", () => {
    const config = loadThinkingRouterConfig({ AST_ADE_QWEN_THINKING_GUARD: "true" });
    const event = { payload: { chat_template_kwargs: { enable_thinking: true } } };
    const res = handleBeforeProviderRequest(event, "off", config);
    assert.equal(res, undefined);
  });

  it("should handle adaptive thinking", () => {
    const config = loadThinkingRouterConfig({
      DRAGONFLY_PI_ADAPTIVE_THINKING: "true",
      DRAGONFLY_PI_ADAPTIVE_ERROR_THRESHOLD: "2"
    });
    const state = createAdaptiveThinkingState("off");

    const setLevels: string[] = [];
    const setThinking = (l: any) => setLevels.push(l);

    handleAdaptiveThinkingTurnEnd({ toolResults: [{ isError: true }] }, setThinking, state, config);
    assert.equal(state.consecutiveErrors, 1);

    handleAdaptiveThinkingTurnEnd({ toolResults: [{ isError: true }] }, setThinking, state, config);
    assert.equal(state.currentThinking, "low");

    handleAdaptiveThinkingTurnEnd({ toolResults: [{ isError: false }] }, setThinking, state, config);
    assert.equal(state.currentThinking, "off");
  });

  it("should omit opt-in Dragonfly Engine parameters by default and inject them when configured", () => {
    const defaults = loadThinkingRouterConfig({});
    const noChange = handleBeforeProviderRequest({ payload: { messages: [] } }, "low", defaults, ["file body"]);
    assert.equal(noChange, undefined);

    const configured = loadThinkingRouterConfig({
      DRAGONFLY_PI_QWEN_THINKING_GUARD: "true",
      AST_ADE_QWEN_THINKING_GUARD: "false",
      DRAGONFLY_PI_THINKING_BUDGET: "256",
      AST_ADE_THINKING_BUDGET: "128",
      DRAGONFLY_PI_NO_REPEAT_NGRAM: "12",
      DRAGONFLY_PI_NGRAM_WINDOW: "1024",
      DRAGONFLY_PI_SPECPREFILL: "true",
      DRAGONFLY_PI_SPECPREFILL_KEEP_PCT: "0.35",
      DRAGONFLY_PI_SPECPREFILL_THRESHOLD: "4096",
      DRAGONFLY_PI_CACHE_PIN_PREFIX_TOKENS: "2048",
      DRAGONFLY_PI_CACHE_PIN_TTL_S: "120",
      DRAGONFLY_PI_DRAFT_CONTEXT: "true"
    });

    const offRes = handleBeforeProviderRequest({ payload: { messages: [] } }, "off", configured, ["snippet-1"]) as any;
    assert.equal(offRes.chat_template_kwargs.enable_thinking, false);
    assert.equal("thinking_budget" in offRes, false);
    assert.equal(offRes.no_repeat_ngram_size, 12);
    assert.equal(offRes.ngram_window, 1024);
    assert.equal(offRes.specprefill, true);
    assert.equal(offRes.specprefill_keep_pct, 0.35);
    assert.equal(offRes.specprefill_threshold, 4096);
    assert.equal(offRes.cache_pin_prefix_tokens, 2048);
    assert.equal(offRes.cache_pin_ttl_s, 120);
    assert.deepEqual(offRes.ast_draft_texts, ["snippet-1"]);

    const lowRes = handleBeforeProviderRequest(
      { payload: { messages: [] } },
      "low",
      configured,
      ["s1", "s2", "s3", "s4", "s5", "s1"]
    ) as any;
    assert.equal(lowRes.thinking_budget, 256);
    assert.equal(lowRes.ast_draft_texts.length, 4);

    const overrideRes = handleBeforeProviderRequest(
      { payload: { thinking_budget: 99, no_repeat_ngram_size: 4 } },
      "medium",
      configured
    ) as any;
    assert.equal(overrideRes.thinking_budget, 99);
    assert.equal(overrideRes.no_repeat_ngram_size, 4);

    const ring: string[] = [];
    for (const s of ["a", "b", "c", "d", "b", "e"]) {
      recordDraftText(ring, s);
    }
    assert.deepEqual(ring, ["c", "d", "b", "e"]);
    const big = "x".repeat(15 * 1024);
    const ringBytes: string[] = [];
    recordDraftText(ringBytes, big + "1");
    recordDraftText(ringBytes, big + "2");
    assert.equal(ringBytes.length, 1);
    assert.ok(ringBytes[0].endsWith("2"));
  });

  it("should fall back to AST_ADE_* env vars in loadThinkingRouterConfig", () => {
    const legacy = loadThinkingRouterConfig({
      AST_ADE_QWEN_THINKING_GUARD: "true",
      AST_ADE_THINKING_BUDGET: "512",
      AST_ADE_NO_REPEAT_NGRAM: "8",
      AST_ADE_NGRAM_WINDOW: "2048",
      AST_ADE_SPECPREFILL: "true",
      AST_ADE_SPECPREFILL_KEEP_PCT: "0.5",
      AST_ADE_SPECPREFILL_THRESHOLD: "8192",
      AST_ADE_CACHE_PIN_PREFIX_TOKENS: "1024",
      AST_ADE_CACHE_PIN_TTL_S: "60",
      AST_ADE_DRAFT_CONTEXT: "true"
    });
    assert.equal(legacy.thinkingBudget, 512);
    assert.equal(legacy.noRepeatNgramSize, 8);
    assert.equal(legacy.ngramWindow, 2048);
    assert.equal(legacy.specprefill, true);
    assert.equal(legacy.specprefillKeepPct, 0.5);
    assert.equal(legacy.specprefillThreshold, 8192);
    assert.equal(legacy.cachePinPrefixTokens, 1024);
    assert.equal(legacy.cachePinTtlS, 60);
    assert.equal(legacy.astDraftContext, true);
  });
});

describe("UI Decoder", () => {
  it("should decode with snapshot", () => {
    const snapshot = {
      alphabet: "abc",
      escape_sigil: "§",
      entries: {
        M1: { id: 1, symbol: "§M1", value: "MACRO", kind: "macro", orig_tokens: 1, sym_tokens: 1, seen_count: 1 },
        T1: {
          id: 2,
          symbol: "§T1",
          value: "Template: $1 and $2",
          kind: "template",
          arity: 2,
          orig_tokens: 1,
          sym_tokens: 1,
          seen_count: 1
        }
      }
    };

    assert.equal(decodeWithSnapshot("ASCII", snapshot), "ASCII");
    assert.equal(decodeWithSnapshot("§§", snapshot), "§");
    assert.equal(decodeWithSnapshot("§M1", snapshot), "MACRO");
    assert.equal(decodeWithSnapshot("§T1(a,b)", snapshot), "Template: a and b");
  });

  it("should handle createMarkdownTransformer", () => {
    const snapshot = {
      entries: [{ symbol: "§M1", value: "MACRO", kind: "macro", orig_tokens: 1, sym_tokens: 1, seen_count: 1, id: 1 }]
    };
    const transformer = createMarkdownTransformer(() => snapshot as any);
    assert.equal(transformer("# §M1"), "# MACRO");
  });

  it("should formatDragonflyStatus and keep formatAstStatus alias", () => {
    const client = new DragonflyClient({ baseUrl: "http://test" });
    const state = createCacheCompactionState();
    const thinkingState = createAdaptiveThinkingState("off");
    const stats = createEmptyStats();
    const codecStats = { enabled: true, alphabet: "abc", active_sessions: 1, total_entries: 10, total_tokens_saved: 100 };

    const res = formatDragonflyStatus(client, state, thinkingState, stats, codecStats);
    assert.ok(res.includes("Dragonfly Status"));
    assert.ok(res.includes("Alphabet: abc"));
    assert.ok(res.includes("Consecutive clean: 0"));
    assert.equal(formatAstStatus(client, state, thinkingState, stats, codecStats), res);
  });
});

describe("Extension Entry", () => {
  it("should register hooks, dragonfly MCP server, /dragonfly-status, and /ast-status alias", async () => {
    const registered: Record<string, any> = {};
    const mcpServers: any[] = [];
    const commands: any[] = [];

    const mockPi = {
      on: (name: string, handler: any) => {
        registered[name] = handler;
      },
      registerMcpServer: (name: string, config: any) => {
        mcpServers.push({ name, config });
      },
      registerMarkdownTransformer: (t: any) => {
        registered.transformer = t;
      },
      registerCommand: (name: string, handler: any) => {
        commands.push({ name, handler });
      },
      getThinkingLevel: () => "off",
      setThinkingLevel: () => {}
    };

    const env = {
      DRAGONFLY_PI_REGISTER_MCP: "true",
      DRAGONFLY_PI_ENABLED: "true",
      DRAGONFLY_API_BASE: mockUrls.base
    };

    await registerDragonflyExtension(mockPi, { env });

    assert.equal(mcpServers.length, 1);
    assert.equal(mcpServers[0].name, "dragonfly");
    assert.ok(commands.some(c => c.name === "dragonfly-status"));
    assert.ok(commands.some(c => c.name === "ast-status"));
    assert.ok(registered.before_agent_start);

    const statusCmd = commands.find(c => c.name === "dragonfly-status");
    let notified = "";
    await statusCmd.handler("", {
      ui: {
        notify: (s: string) => {
          notified = s;
        }
      }
    });
    assert.ok(notified.includes("Dragonfly Status"));

    const legacyCmd = commands.find(c => c.name === "ast-status");
    let legacyNotified = "";
    await legacyCmd.handler("", {
      ui: {
        notify: (s: string) => {
          legacyNotified = s;
        }
      }
    });
    assert.ok(legacyNotified.includes("Dragonfly Status"));
  });

  it("should respect DRAGONFLY_PI_MCP_SERVER_NAME override", async () => {
    const mcpServers: any[] = [];
    const mockPi = {
      on: () => {},
      registerMcpServer: (name: string, config: any) => {
        mcpServers.push({ name, config });
      }
    };

    await registerDragonflyExtension(mockPi, {
      env: { DRAGONFLY_PI_MCP_SERVER_NAME: "ast-context-cache" }
    });
    assert.equal(mcpServers.length, 1);
    assert.equal(mcpServers[0].name, "ast-context-cache");
  });

  it("should enforce DRAGONFLY_PI_* precedence over AST_ADE_* for enable and MCP toggles", async () => {
    const mcpServers: any[] = [];
    const mockPiEnabled = {
      on: () => {},
      registerMcpServer: (name: string) => {
        mcpServers.push(name);
      }
    };

    // DRAGONFLY_PI_ENABLED="true" overrides AST_ADE_ENABLED="false"
    // DRAGONFLY_PI_REGISTER_MCP="false" overrides AST_ADE_REGISTER_MCP="true"
    await registerDragonflyExtension(mockPiEnabled, {
      env: {
        DRAGONFLY_PI_ENABLED: "true",
        AST_ADE_ENABLED: "false",
        DRAGONFLY_PI_REGISTER_MCP: "false",
        AST_ADE_REGISTER_MCP: "true"
      }
    });
    assert.equal(mcpServers.length, 0);

    // DRAGONFLY_PI_ENABLED="false" overrides AST_ADE_ENABLED="true" and skips all hooks
    const hooksCalled: string[] = [];
    await registerDragonflyExtension(
      {
        on: (name: string) => {
          hooksCalled.push(name);
        },
        registerMcpServer: (name: string) => {
          mcpServers.push(name);
        }
      },
      {
        env: {
          DRAGONFLY_PI_ENABLED: "false",
          AST_ADE_ENABLED: "true"
        }
      }
    );
    assert.equal(hooksCalled.length, 0);
    assert.equal(mcpServers.length, 0);
  });

  it("should skip registerMcpServer if legacy AST_ADE_REGISTER_MCP is false", async () => {
    const mcpServers: any[] = [];
    const mockPi = {
      on: () => {},
      registerMcpServer: (name: string) => {
        mcpServers.push(name);
      }
    };

    await registerAstAdeExtension(mockPi, { env: { AST_ADE_REGISTER_MCP: "false" } });
    assert.equal(mcpServers.length, 0);
  });
});
