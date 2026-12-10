import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

import { AstClient, createEmptyStats } from "../src/ast-client.ts";
import { handleToolResult, handleToolCall, isAstToolName, hasNonAsciiOrUnicodeEscape, loadToolCodecConfig, recordDraftText } from "../src/tool-codec.ts";
import { loadCacheCompactionConfig, handleBeforeAgentStart, handleTurnEndPrune, handleSessionBeforeCompact, createCacheCompactionState } from "../src/cache-and-compaction.ts";
import { loadThinkingRouterConfig, handleBeforeProviderHeaders, handleBeforeProviderRequest, handleAdaptiveThinkingTurnEnd, createAdaptiveThinkingState } from "../src/thinking-router.ts";
import { decodeWithSnapshot, createMarkdownTransformer, formatAstStatus } from "../src/ui-decoder.ts";
import { registerAstAdeExtension } from "../extensions/ast-ade.ts";

let mockServer: http.Server | null = null;
let mockPort = 0;
let mockUrls: { base: string; mcp: string } = { base: "", mcp: "" };

// In-memory request counters for mock server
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

// Config for the mock server to allow simulating different responses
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

      // Reset for new request? No, accumulate.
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
          // generic success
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

describe("AstClient", () => {
  it("should fail open when server is unreachable", async () => {
    const client = new AstClient({ baseUrl: "http://127.0.0.1:12345", mcpUrl: "http://127.0.0.1:12345/mcp", timeoutMs: 100 });
    assert.equal(await client.health(), null);
    assert.equal(await client.encode("test"), null);
    assert.equal(await client.decode("test"), null);
    assert.equal(await client.snapshot(), null);
    assert.equal(await client.stats(), null);
    assert.equal(await client.storeContext("test", "test"), null);
    assert.equal(await client.recallMemory(), null);
  });

  it("should handle health()", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const res = await client.health();
    assert.ok(res);
    assert.equal(res.status, "ok");
  });

  it("should handle encode()", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const res = await client.encode("test text");
    assert.ok(res);
    assert.equal(res.text, "ENCODED_TEXT");
    assert.equal(res.changed, true);
    assert.equal(lastRequests.encodeBody.templates_only, true);
  });

  it("should handle decode()", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const res = await client.decode("encoded text");
    assert.ok(res);
    assert.equal(res.text, "DECODED_TEXT");
  });

  it("should handle stats()", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const res = await client.stats();
    assert.ok(res);
    assert.equal(res.total_entries, 10);
  });

  it("should cache snapshot within TTL and respect invalidateSnapshot()", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base, snapshotTtlMs: 5000 });

    // First call fetches
    const res1 = await client.snapshot();
    assert.ok(res1);
    assert.equal(requestCounts.snapshot, 1);

    // Second call uses cache
    const res2 = await client.snapshot();
    assert.ok(res2);
    assert.equal(requestCounts.snapshot, 1); // Count didn't increase

    // Invalidate
    client.invalidateSnapshot();
    assert.equal(client.getCachedSnapshot(), null);

    // Third call fetches again
    const res3 = await client.snapshot();
    assert.ok(res3);
    assert.equal(requestCounts.snapshot, 2);
  });

  it("should handle callMcpTool with application/json", async () => {
    mockConfig.mcpMode = "json";
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const res = await client.storeContext("content", "label");
    assert.ok(res);
    assert.equal(res.ref, "ctx_123");
  });

  it("should handle callMcpTool with text/event-stream", async () => {
    mockConfig.mcpMode = "sse";
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const res = await client.storeContext("content", "label");
    assert.ok(res);
    assert.equal(res.ref, "ctx_123");
  });

  it("should handle recallMemory()", async () => {
    mockConfig.mcpMode = "json";
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const mem = await client.recallMemory("query");
    assert.equal(mem, "recalled memory");
  });
});

describe("Tool Codec", () => {
  it("should identify AST tools correctly", () => {
    assert.equal(isAstToolName("mcp__ast-context-cache__get_context_capsule"), true);
    assert.equal(isAstToolName("get_file_context"), true);
    assert.equal(isAstToolName("read"), false);
  });

  it("should skip isError:true and AST tools in handleToolResult", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const config = loadToolCodecConfig({});
    const stats = createEmptyStats();

    // isError
    let res = await handleToolResult({ toolName: "read", isError: true, content: [{ type: "text", text: "err" }] }, client, config, stats);
    assert.equal(res, undefined);

    // AST tool
    res = await handleToolResult({ toolName: "mcp__ast-context-cache__get_context_capsule", content: [{ type: "text", text: "res" }] }, client, config, stats);
    assert.equal(res, undefined);
  });

  it("should encode medium/large outputs and update stats", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const config = loadToolCodecConfig({});
    const stats = createEmptyStats();

    // Need length >= minEncodeChars (120)
    const text = "a".repeat(150);
    const res = await handleToolResult({ toolName: "read", input: { path: "test.ts" }, content: [{ type: "text", text }] }, client, config, stats);

    assert.ok(res);
    assert.equal(res.content[0].text, "LEGEND\n\nENCODED_TEXT");
    assert.equal(stats.encodes, 1);
    assert.equal(stats.codecTokensSaved, 10);
    // Encodes invalidates snapshot if legend returned
  });

  it("should offload outputs exceeding offloadChars and update stats", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const config = loadToolCodecConfig({ AST_ADE_OFFLOAD_CHARS: "100" }); // Lower threshold for test
    const stats = createEmptyStats();

    const text = "b".repeat(3000);
    const res = await handleToolResult({ toolName: "bash", input: { command: "echo hi" }, content: [{ type: "text", text }] }, client, config, stats);

    assert.ok(res);
    assert.ok(res.content[0].text.includes("ctx_123"));
    assert.equal(stats.offloads, 1);
    // stats.offloadedCharsSaved should be > 0
    assert.ok(stats.offloadedCharsSaved > 0);
  });

  it("should skip decoding ASCII args in handleToolCall", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const stats = createEmptyStats();

    const input = { path: "src/main.ts" };
    await handleToolCall({ toolName: "read", input }, client, stats);

    assert.equal(stats.decodes, 0);
  });

  it("should decode non-ASCII args and update stats in handleToolCall", async () => {
    const client = new AstClient({ baseUrl: mockUrls.base });
    const stats = createEmptyStats();

    const input = { path: "src/café.ts" };
    await handleToolCall({ toolName: "read", input }, client, stats);

    assert.equal(stats.decodes, 1);
    assert.equal(input.path, "DECODED_TEXT");
    assert.equal(stats.lastDecodedTool, "read");
  });
});

describe("Cache Stability & Compaction", () => {
  it("should pin memory and return byte-identical systemPrompt suffix across turns", async () => {
    mockConfig.mcpMode = "json";
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const state = createCacheCompactionState();
    const config = loadCacheCompactionConfig({});

    const res1 = await handleBeforeAgentStart({ systemPrompt: "SYS" }, client, state, config);
    assert.ok(res1);
    assert.ok(res1.systemPrompt.includes("MEMORY (pinned)"));
    assert.equal(state.memoryFetched, true);

    // Second call should not fetch again but should return same prompt
    const res2 = await handleBeforeAgentStart({ systemPrompt: "SYS" }, client, state, config);
    assert.ok(res2);
    assert.equal(res2.systemPrompt, res1.systemPrompt);
  });

  it("should prune old entries but protect recent ones in handleTurnEndPrune", async () => {
    mockConfig.mcpMode = "json";
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const config = loadCacheCompactionConfig({ AST_ADE_PRUNE_PCT: "50", AST_ADE_PRUNE_MIN_CHARS: "100", AST_ADE_PRUNE_KEEP_RECENT: "2" });
    const stats = createEmptyStats();
    const state = createCacheCompactionState();

    // 10 entries, keepRecent=2 (default). Should process entries 0-7.
    const contextEntries = [];
    for (let i = 0; i < 10; i++) {
      contextEntries.push({
        id: `e${i}`,
        message: {
          role: "toolResult",
          toolName: "read",
          content: "c".repeat(200) // > pruneMinChars (100)
        }
      });
    }

    const ctx = { getContextUsage: () => ({ percent: 80 }) };
    const res = await handleTurnEndPrune({ context: { contextEntries } }, ctx, client, config, stats, state);

    assert.ok(res);
    // Should have 8 edits (10 - keepRecent 2)
    assert.equal(res.entries.length, 8);
    assert.equal(stats.offloads, 8);

    // Run again with same state, should not prune already pruned IDs
    const res2 = await handleTurnEndPrune({ context: { contextEntries } }, ctx, client, config, stats, state);
    assert.equal(res2, undefined); // All pruned
  });

  it("should handle session_before_compact", async () => {
    mockConfig.mcpMode = "json";
    const client = new AstClient({ baseUrl: mockUrls.base, mcpUrl: mockUrls.mcp });
    const state = createCacheCompactionState();
    state.memoryFetched = true;
    state.pinnedPrefixBlock = "PINNED";

    const res = await handleSessionBeforeCompact({
      preparation: {
        firstKeptEntryId: "e10",
        messagesToSummarize: [
          { role: "user", content: "Check [ctx_123]" }
        ],
        tokensBefore: 1000,
        fileOps: { readFiles: ["a.ts"], modifiedFiles: ["b.ts"] }
      }
    }, client, state);

    assert.ok(res);
    assert.ok(res.compaction.summary.includes("ctx_123"));
    assert.ok(res.compaction.summary.includes("Full archive: [ctx_123]"));
    assert.equal(res.compaction.firstKeptEntryId, "e10");
  });

  it("should fail open in handleSessionBeforeCompact if offline", async () => {
    // handleSessionBeforeCompact returns summary even if offline, it just has no archiveRef.
    const client = new AstClient({ baseUrl: "http://127.0.0.1:12345", mcpUrl: "http://127.0.0.1:12345/mcp", timeoutMs: 100 });
    const state = createCacheCompactionState();

    const res = await handleSessionBeforeCompact({
      preparation: { firstKeptEntryId: "e1", tokensBefore: 100 }
    }, client, state);

    assert.ok(res);
    assert.ok(!res.compaction.summary.includes("Full archive:"));
  });
});

describe("Thinking Router", () => {
  it("should set x-ast-session-id in handleBeforeProviderHeaders", () => {
    const event = { headers: {} };
    handleBeforeProviderHeaders(event, "test-session");
    assert.equal(event.headers["x-ast-session-id"], "test-session");
  });

  it("should inject chat_template_kwargs in handleBeforeProviderRequest", () => {
    const config = loadThinkingRouterConfig({ AST_ADE_QWEN_THINKING_GUARD: "true" });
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
    const config = loadThinkingRouterConfig({ AST_ADE_ADAPTIVE_THINKING: "true", AST_ADE_ADAPTIVE_ERROR_THRESHOLD: "2" });
    const state = createAdaptiveThinkingState("off");

    const setLevels: string[] = [];
    const setThinking = (l: any) => setLevels.push(l);

    // Error 1
    handleAdaptiveThinkingTurnEnd({ toolResults: [{ isError: true }] }, setThinking, state, config);
    assert.equal(state.consecutiveErrors, 1);

    // Error 2 (escalate to low)
    handleAdaptiveThinkingTurnEnd({ toolResults: [{ isError: true }] }, setThinking, state, config);
    assert.equal(state.currentThinking, "low");

    // Clean (reset to off)
    handleAdaptiveThinkingTurnEnd({ toolResults: [{ isError: false }] }, setThinking, state, config);
    assert.equal(state.currentThinking, "off");
  });

  it("should omit opt-in oMLX parameters by default and inject them when configured", () => {
    const defaults = loadThinkingRouterConfig({});
    const noChange = handleBeforeProviderRequest({ payload: { messages: [] } }, "low", defaults, ["file body"]);
    assert.equal(noChange, undefined);

    const configured = loadThinkingRouterConfig({
      AST_ADE_QWEN_THINKING_GUARD: "true",
      AST_ADE_THINKING_BUDGET: "256",
      AST_ADE_NO_REPEAT_NGRAM: "12",
      AST_ADE_NGRAM_WINDOW: "1024",
      AST_ADE_SPECPREFILL: "true",
      AST_ADE_SPECPREFILL_KEEP_PCT: "0.35",
      AST_ADE_SPECPREFILL_THRESHOLD: "4096",
      AST_ADE_CACHE_PIN_PREFIX_TOKENS: "2048",
      AST_ADE_CACHE_PIN_TTL_S: "120",
      AST_ADE_DRAFT_CONTEXT: "true"
    });

    // When thinking is "off", thinking_budget should NOT be injected, Qwen guard should apply.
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

    // When thinking is active, thinking_budget should be injected unless already explicitly set.
    const lowRes = handleBeforeProviderRequest(
      { payload: { messages: [] } },
      "low",
      configured,
      ["s1", "s2", "s3", "s4", "s5", "s1"]
    ) as any;
    assert.equal(lowRes.thinking_budget, 256);
    assert.equal(lowRes.ast_draft_texts.length, 4);

    // Explicit caller override wins.
    const overrideRes = handleBeforeProviderRequest(
      { payload: { thinking_budget: 99, no_repeat_ngram_size: 4 } },
      "medium",
      configured
    ) as any;
    assert.equal(overrideRes.thinking_budget, 99);
    assert.equal(overrideRes.no_repeat_ngram_size, 4);

    // Ring buffer deduplicates and enforces 4 entries / 24 KB bound.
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
});

describe("UI Decoder", () => {
  it("should decode with snapshot", () => {
    const snapshot = {
      alphabet: "abc",
      escape_sigil: "§",
      entries: {
        "M1": { id: 1, symbol: "§M1", value: "MACRO", kind: "macro", orig_tokens: 1, sym_tokens: 1, seen_count: 1 },
        "T1": { id: 2, symbol: "§T1", value: "Template: $1 and $2", kind: "template", arity: 2, orig_tokens: 1, sym_tokens: 1, seen_count: 1 }
      }
    };

    assert.equal(decodeWithSnapshot("ASCII", snapshot), "ASCII");
    assert.equal(decodeWithSnapshot("§§", snapshot), "§");
    assert.equal(decodeWithSnapshot("§M1", snapshot), "MACRO");
    assert.equal(decodeWithSnapshot("§T1(a,b)", snapshot), "Template: a and b");
  });

  it("should handle createMarkdownTransformer", () => {
    const snapshot = { entries: [{ symbol: "§M1", value: "MACRO", kind: "macro", orig_tokens: 1, sym_tokens: 1, seen_count: 1, id: 1 }] };
    const transformer = createMarkdownTransformer(() => snapshot as any);
    assert.equal(transformer("# §M1"), "# MACRO");
  });

  it("should formatAstStatus", () => {
    const client = new AstClient({ baseUrl: "http://test" });
    const state = createCacheCompactionState();
    const thinkingState = createAdaptiveThinkingState("off");
    const stats = createEmptyStats();
    const codecStats = { enabled: true, alphabet: "abc", active_sessions: 1, total_entries: 10, total_tokens_saved: 100 };

    const res = formatAstStatus(client, state, thinkingState, stats, codecStats);
    assert.ok(res.includes("AST Context Cache Status"));
    assert.ok(res.includes("Alphabet: abc"));
  });
});

describe("Extension Entry", () => {
  it("should register hooks and commands", async () => {
    const registered: Record<string, any> = {};
    const mcpServers: any[] = [];
    const commands: any[] = [];

    const mockPi = {
      on: (name: string, handler: any) => { registered[name] = handler; },
      registerMcpServer: (name: string, config: any) => { mcpServers.push({ name, config }); },
      registerMarkdownTransformer: (t: any) => { registered.transformer = t; },
      registerCommand: (name: string, handler: any) => { commands.push({ name, handler }); },
      getThinkingLevel: () => "off",
      setThinkingLevel: (l: any) => { }
    };

    const env = {
      AST_ADE_REGISTER_MCP: "true",
      AST_ADE_ENABLED: "true"
    };

    await registerAstAdeExtension(mockPi, { env });

    assert.ok(mcpServers.length > 0);
    assert.equal(mcpServers[0].name, "ast-context-cache");
    assert.ok(commands.some(c => c.name === "ast-status"));
    assert.ok(registered.before_agent_start);

    // Test /ast-status command
    const statsClient = new AstClient({ baseUrl: mockUrls.base });
    const statusCmd = commands.find(c => c.name === "ast-status");
    let notified = "";
    await statusCmd.handler("", { ui: { notify: (s: string) => { notified = s; } } });
    assert.ok(notified.includes("AST Context Cache Status"));
  });

  it("should skip registerMcpServer if AST_ADE_REGISTER_MCP is false", async () => {
    const mcpServers: any[] = [];
    const mockPi = {
      on: () => { },
      registerMcpServer: (name: string) => { mcpServers.push(name); }
    };

    await registerAstAdeExtension(mockPi, { env: { AST_ADE_REGISTER_MCP: "false" } });
    assert.equal(mcpServers.length, 0);
  });
});