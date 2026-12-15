import type { DragonflyClient, DragonflyPiStats } from "./dragonfly-client.ts";
import { getEnv } from "./env.ts";

/**
 * Default codec tools list.
 */
export const DEFAULT_CODEC_TOOLS = new Set(["read", "bash", "grep", "find", "ls"]);

/**
 * Bare core Dragonfly MCP tool names excluded from codec processing.
 */
const BARE_DRAGONFLY_TOOLS = new Set([
  "get_context_capsule",
  "search_semantic",
  "get_file_context",
  "get_project_map",
  "get_impact_graph",
  "diff_impact",
  "check_symbol_exists",
  "check_deletion_safety",
  "index_status",
  "index_files",
  "search_docs",
  "fetch_doc",
  "add_doc_source",
  "remove_doc_source",
  "update_doc_source",
  "list_doc_sources",
  "retrieve",
  "cache_summary",
  "store_context",
  "edit_context",
  "fetch_context",
  "list_context",
  "search_context",
  "flush_context",
  "define_context_fn",
  "apply_context_fn",
  "list_context_fns",
  "get_pinned_note",
  "report_kv_repair_event",
  "store_memory",
  "recall_memory",
  "forget_memory",
  "handoff",
  "open_handoff",
  "scratchpad",
  "analyze_dead_code",
  "analyze_complexity",
  "set_project_retention",
  "optimize_repo",
  "get_draft_context",
  "execute_code"
]);

/**
 * Checks if a tool name belongs to Dragonfly (or legacy ast-context-cache).
 */
export function isDragonflyToolName(toolName: string): boolean {
  if (!toolName) return false;
  const lower = toolName.toLowerCase();
  if (
    lower.startsWith("mcp__dragonfly__") ||
    lower.startsWith("dragonfly__") ||
    lower.startsWith("dragonfly:") ||
    lower.startsWith("dragonfly/") ||
    lower.startsWith("mcp__ast-context-cache__") ||
    lower.startsWith("mcp__ast_context_cache__")
  ) {
    return true;
  }
  if (lower.includes("ast-context-cache") || lower.includes("ast_context_cache")) {
    return true;
  }
  const bare = lower.split("__").pop()!.split(":").pop()!.split("/").pop()!;
  return BARE_DRAGONFLY_TOOLS.has(bare);
}

/**
 * Backward-compatible alias for isDragonflyToolName.
 */
export const isAstToolName = isDragonflyToolName;

/**
 * Recursively checks if a value contains non-ASCII characters or \u escapes.
 */
export function hasNonAsciiOrUnicodeEscape(value: unknown): boolean {
  if (typeof value === "string") {
    for (let i = 0; i < value.length; i++) {
      const code = value.charCodeAt(i);
      if (code >= 0x80 || code === 0x5c) { // 0x5c is backslash '\'
        // check for \u pattern
        if (code === 0x5c && i + 1 < value.length && value[i + 1] === 'u') {
          return true;
        }
        if (code >= 0x80) {
          return true;
        }
      }
    }
    return false;
  }
  if (Array.isArray(value)) {
    return value.some(item => hasNonAsciiOrUnicodeEscape(item));
  }
  if (typeof value === "object" && value !== null) {
    return Object.values(value).some(v => hasNonAsciiOrUnicodeEscape(v));
  }
  return false;
}

/**
 * Configuration for tool codec.
 */
export interface ToolCodecConfig {
  offloadChars: number;
  minEncodeChars: number;
  templatesOnly: boolean;
  targetTools: Set<string>;
  enableEncode: boolean;
  enableOffload: boolean;
}

/**
 * Loads tool codec configuration from environment variables.
 */
export function loadToolCodecConfig(env: Record<string, string | undefined> = process.env): ToolCodecConfig {
  const offloadChars = parseInt(getEnv(env, "DRAGONFLY_PI_OFFLOAD_CHARS", "AST_ADE_OFFLOAD_CHARS") || "", 10);
  const minEncodeChars = parseInt(getEnv(env, "DRAGONFLY_PI_MIN_ENCODE_CHARS", "AST_ADE_MIN_ENCODE_CHARS") || "", 10);
  const templatesOnlyEnv = getEnv(env, "DRAGONFLY_PI_TEMPLATES_ONLY", "AST_ADE_TEMPLATES_ONLY");

  return {
    offloadChars: !isNaN(offloadChars) && offloadChars > 0 ? offloadChars : 6000,
    minEncodeChars: !isNaN(minEncodeChars) && minEncodeChars > 0 ? minEncodeChars : 120,
    templatesOnly: templatesOnlyEnv !== "false",
    targetTools: DEFAULT_CODEC_TOOLS,
    enableEncode: true,
    enableOffload: true
  };
}

/**
 * Appends a read file snippet to a bounded ring buffer (max 4 unique entries,
 * max 24 KB total) for opt-in AST-guided speculative drafting.
 */
export function recordDraftText(
  ring: string[],
  text: string,
  maxEntries: number = 4,
  maxTotalBytes: number = 24 * 1024
): void {
  if (!text) return;
  const trimmed = text.length > maxTotalBytes ? text.slice(0, maxTotalBytes) : text;
  const existingIdx = ring.indexOf(trimmed);
  if (existingIdx !== -1) {
    ring.splice(existingIdx, 1);
  }
  ring.push(trimmed);
  while (ring.length > maxEntries) {
    ring.shift();
  }
  let totalBytes = ring.reduce((acc, s) => acc + Buffer.byteLength(s, "utf8"), 0);
  while (ring.length > 1 && totalBytes > maxTotalBytes) {
    const removed = ring.shift();
    if (removed) {
      totalBytes -= Buffer.byteLength(removed, "utf8");
    }
  }
}

/**
 * Handles the result of a tool call, potentially offloading or encoding it.
 */
export async function handleToolResult(
  event: {
    toolName: string;
    input?: Record<string, unknown>;
    content?: Array<{ type: string; text?: string; [k: string]: unknown }>;
    isError?: boolean;
  },
  client: DragonflyClient,
  cfg: ToolCodecConfig,
  stats: DragonflyPiStats,
  draftBuffer?: string[]
): Promise<{ content: Array<{ type: string; text?: string; [k: string]: unknown }> } | undefined> {
  if (event.isError || isDragonflyToolName(event.toolName) || !cfg.targetTools.has(event.toolName.toLowerCase())) {
    return undefined;
  }

  if (!Array.isArray(event.content)) {
    return undefined;
  }

  const textParts = event.content.filter(c => c.type === "text" && typeof c.text === "string");
  const nonTextParts = event.content.filter(c => c.type !== "text");

  if (textParts.length === 0) {
    return undefined;
  }

  const combined = textParts.map(t => t.text!).join("\n");
  if (!combined || combined.startsWith("[ctx_")) {
    return undefined;
  }

  if (draftBuffer && event.toolName.toLowerCase() === "read") {
    recordDraftText(draftBuffer, combined);
  }

  let target = event.toolName;
  if (event.input) {
    target = (event.input.path || event.input.file_path || event.input.file || event.input.pattern || event.input.command) as string || target;
  }

  const paths: string[] = [];
  if (event.input) {
    if (event.input.path) paths.push(String(event.input.path));
    if (event.input.file_path) paths.push(String(event.input.file_path));
    if (event.input.file) paths.push(String(event.input.file));
  }

  if (cfg.enableOffload && combined.length > cfg.offloadChars) {
    const stored = await client.storeContext(
      combined,
      `${event.toolName}:${target.slice(0, 80)}`,
      ["dragonfly-pi", "tool-offload", event.toolName]
    );

    if (stored && stored.ref) {
      const head = combined.slice(0, 1200);
      const tail = combined.slice(-400);
      const omittedChars = Math.max(0, combined.length - 1600);
      const stub = `[${stored.ref} ${event.toolName} ${target.slice(0, 80)}, ${combined.length} chars offloaded — call fetch_context(refs="${stored.ref}", session_id="${client.sessionId}") for full text]`;
      const text = `${head}\n\n... [${omittedChars} chars omitted] ...\n\n${tail}\n\n${stub}`;

      stats.offloads++;
      stats.offloadedCharsSaved += Math.max(0, combined.length - text.length);

      return {
        content: [{ type: "text", text }, ...nonTextParts]
      };
    }
  } else if (cfg.enableEncode && combined.length >= cfg.minEncodeChars) {
    const res = await client.encode(combined, paths, cfg.templatesOnly);
    if (res && res.enabled && res.changed && res.text) {
      let outText = res.text;
      if (res.delta_legend) {
        outText = `${res.delta_legend}\n\n${outText}`;
        client.invalidateSnapshot();
      }

      stats.encodes++;
      stats.codecTokensSaved += res.stats?.tokens_saved ?? 0;

      return {
        content: [{ type: "text", text: outText }, ...nonTextParts]
      };
    }
  }

  return undefined;
}

/**
 * Handles the arguments of a tool call, potentially decoding them.
 */
export async function handleToolCall(
  event: { toolName: string; input?: Record<string, unknown> },
  client: DragonflyClient,
  stats: DragonflyPiStats
): Promise<void> {
  if (isDragonflyToolName(event.toolName) || !event.input || !hasNonAsciiOrUnicodeEscape(event.input)) {
    return;
  }

  const cache = new Map<string, string>();
  let anyChanged = false;

  async function processValue(val: unknown): Promise<unknown> {
    if (typeof val === "string") {
      if (!hasNonAsciiOrUnicodeEscape(val)) return val;

      let decoded = cache.get(val);
      if (decoded === undefined) {
        const res = await client.decode(val);
        if (res && res.changed && res.text) {
          decoded = res.text;
        } else {
          decoded = val;
        }
        cache.set(val, decoded);
      }

      if (decoded !== val) {
        anyChanged = true;
      }
      return decoded;
    }

    if (Array.isArray(val)) {
      let arrChanged = false;
      const res = await Promise.all(val.map(processValue));
      for (let i = 0; i < val.length; i++) {
        if (res[i] !== val[i]) {
          arrChanged = true;
        }
      }
      if (arrChanged) anyChanged = true;
      return res;
    }

    if (typeof val === "object" && val !== null) {
      const entries = Object.entries(val);
      let objChanged = false;
      const res = await Promise.all(entries.map(async ([k, v]) => [k, await processValue(v)] as const));
      for (const [k, newVal] of res) {
        if (newVal !== val[k]) {
          objChanged = true;
        }
      }
      if (objChanged) anyChanged = true;
      return Object.fromEntries(res);
    }

    return val;
  }

  try {
    const updatedInput = await processValue(event.input);
    if (anyChanged) {
      for (const k of Object.keys(event.input)) {
        if ((updatedInput as any)[k] !== event.input[k]) {
          (event.input as any)[k] = (updatedInput as any)[k];
        }
      }
      stats.decodes++;
      stats.lastDecodedTool = event.toolName;
    }
  } catch {
    // fail open
  }
}