import * as crypto from "node:crypto";
import { getEnv } from "./env.ts";

/**
 * Configuration options for the DragonflyClient.
 */
export interface DragonflyClientConfig {
  /** Base URL of the Dragonfly server. */
  baseUrl?: string;
  /** MCP URL. */
  mcpUrl?: string;
  /** Session ID. */
  sessionId?: string;
  /** Project path. */
  projectPath?: string;
  /** Authentication token. */
  token?: string;
  /** Request timeout in milliseconds. */
  timeoutMs?: number;
  /** Snapshot cache TTL in milliseconds. */
  snapshotTtlMs?: number;
  /** Environment map override for configuration lookup. */
  env?: Record<string, string | undefined>;
}

/**
 * Statistics tracked by the Dragonfly Pi extension.
 */
export interface DragonflyPiStats {
  offloads: number;
  offloadedCharsSaved: number;
  encodes: number;
  codecTokensSaved: number;
  decodes: number;
  lastDecodedTool: string;
}

/**
 * Response from POST /api/codec/encode.
 */
export interface CodecEncodeResponse {
  enabled: boolean;
  session_id: string;
  resolved_session_id: string;
  text: string;
  delta_legend: string;
  stats?: EncodeStats;
  changed: boolean;
}

/**
 * Response from POST /api/codec/decode.
 */
export interface CodecDecodeResponse {
  session_id: string;
  resolved_session_id: string;
  text: string;
  changed: boolean;
  json?: unknown;
}

/**
 * Snapshot data structure.
 */
export interface CodecSnapshotData {
  [key: string]: unknown;
}

/**
 * Response from GET /api/codec/snapshot.
 */
export interface CodecSnapshotResponse {
  enabled: boolean;
  session_id: string;
  resolved_session_id: string;
  has_entries: boolean;
  snapshot: CodecSnapshotData;
}

/**
 * Response from GET /api/codec/stats.
 */
export interface CodecStatsResponse {
  enabled: boolean;
  alphabet: string;
  active_sessions: number;
  total_entries: number;
  total_tokens_saved: number;
}

/**
 * Result from store_context.
 */
export interface StoreContextResult {
  ref: string;
  text: string;
}

/**
 * Stats returned by encode.
 */
export interface EncodeStats {
  tokens_saved?: number;
  [key: string]: unknown;
}

/**
 * Creates an empty stats object.
 */
export function createEmptyStats(): DragonflyPiStats {
  return {
    offloads: 0,
    offloadedCharsSaved: 0,
    encodes: 0,
    codecTokensSaved: 0,
    decodes: 0,
    lastDecodedTool: ""
  };
}

/**
 * Client for communicating with the Dragonfly server and MCP tools.
 */
export class DragonflyClient {
  public baseUrl: string;
  public mcpUrl: string;
  public sessionId: string;
  public projectPath: string;
  public token: string;
  public timeoutMs: number;
  public snapshotTtlMs: number;

  private cachedSnapshot: CodecSnapshotData | null = null;
  private snapshotExpiresAt: number = 0;

  /**
   * Initializes the client with configuration, falling back to DRAGONFLY_* and legacy AST_* environment variables.
   */
  constructor(cfg: DragonflyClientConfig = {}) {
    const env = cfg.env ?? process.env;
    const rawMcpUrl = getEnv(env, "DRAGONFLY_MCP_URL", "AST_MCP_URL");
    const rawBaseUrl =
      getEnv(env, "DRAGONFLY_API_BASE", "AST_CODEC_API_BASE") ||
      rawMcpUrl?.replace(/\/mcp$/, "");

    this.baseUrl = rawBaseUrl || "http://127.0.0.1:7821";
    this.mcpUrl = rawMcpUrl || `${this.baseUrl}/mcp`;
    this.sessionId =
      getEnv(env, "DRAGONFLY_SESSION_ID", "AST_CODEC_SESSION_ID") ||
      `dragonfly-pi-${crypto.randomUUID().slice(0, 8)}`;
    this.projectPath = process.cwd();
    this.token = getEnv(env, "DRAGONFLY_TOKEN", "AST_CODEC_TOKEN") || "";

    const timeout = parseInt(getEnv(env, "DRAGONFLY_PI_TIMEOUT_MS", "AST_ADE_TIMEOUT_MS") || "", 10);
    this.timeoutMs = !isNaN(timeout) && timeout > 0 ? timeout : 1500;
    this.snapshotTtlMs = 5000;

    if (cfg.baseUrl !== undefined) this.baseUrl = cfg.baseUrl;
    if (cfg.mcpUrl !== undefined) this.mcpUrl = cfg.mcpUrl;
    if (cfg.sessionId !== undefined) this.sessionId = cfg.sessionId;
    if (cfg.projectPath !== undefined) this.projectPath = cfg.projectPath;
    if (cfg.token !== undefined) this.token = cfg.token;
    if (cfg.timeoutMs !== undefined) this.timeoutMs = cfg.timeoutMs;
    if (cfg.snapshotTtlMs !== undefined) this.snapshotTtlMs = cfg.snapshotTtlMs;
  }

  private getHeaders(): Record<string, string> {
    const headers: Record<string, string> = {};
    if (this.token) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }
    return headers;
  }

  /**
   * Checks the health of the server.
   */
  async health(): Promise<Record<string, unknown> | null> {
    try {
      const res = await fetch(`${this.baseUrl}/health`, {
        headers: this.getHeaders(),
        signal: AbortSignal.timeout(this.timeoutMs)
      });
      if (res.status === 200) {
        return await res.json() as Record<string, unknown>;
      }
      return null;
    } catch {
      return null;
    }
  }

  /**
   * Encodes text.
   */
  async encode(text: string, paths?: string[], templatesOnly: boolean = true): Promise<CodecEncodeResponse | null> {
    try {
      const res = await fetch(`${this.baseUrl}/api/codec/encode`, {
        method: "POST",
        headers: {
          ...this.getHeaders(),
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          session_id: this.sessionId,
          project_path: this.projectPath,
          paths: paths || [],
          text,
          templates_only: templatesOnly
        }),
        signal: AbortSignal.timeout(this.timeoutMs)
      });
      if (res.status === 200) {
        return await res.json() as CodecEncodeResponse;
      }
      return null;
    } catch {
      return null;
    }
  }

  /**
   * Decodes text.
   */
  async decode(text: string): Promise<CodecDecodeResponse | null> {
    try {
      const res = await fetch(`${this.baseUrl}/api/codec/decode`, {
        method: "POST",
        headers: {
          ...this.getHeaders(),
          "Content-Type": "application/json"
        },
        body: JSON.stringify({
          session_id: this.sessionId,
          text
        }),
        signal: AbortSignal.timeout(this.timeoutMs)
      });
      if (res.status === 200) {
        return await res.json() as CodecDecodeResponse;
      }
      return null;
    } catch {
      return null;
    }
  }

  /**
   * Fetches a codec snapshot.
   */
  async snapshot(force: boolean = false): Promise<CodecSnapshotResponse | null> {
    if (!force && this.cachedSnapshot && Date.now() < this.snapshotExpiresAt) {
      return {
        enabled: true,
        session_id: this.sessionId,
        resolved_session_id: this.sessionId,
        has_entries: true,
        snapshot: this.cachedSnapshot
      };
    }

    try {
      const url = new URL(`${this.baseUrl}/api/codec/snapshot`);
      url.searchParams.set("session_id", this.sessionId);

      const res = await fetch(url.toString(), {
        headers: this.getHeaders(),
        signal: AbortSignal.timeout(this.timeoutMs)
      });
      if (res.status === 200) {
        const data = await res.json() as CodecSnapshotResponse;
        if (data.enabled && data.has_entries && data.snapshot) {
          this.cachedSnapshot = data.snapshot;
          this.snapshotExpiresAt = Date.now() + this.snapshotTtlMs;
        }
        return data;
      }
      return null;
    } catch {
      return null;
    }
  }

  /**
   * Gets the cached snapshot data if valid.
   */
  getCachedSnapshot(): CodecSnapshotData | null {
    return Date.now() < this.snapshotExpiresAt ? this.cachedSnapshot : null;
  }

  /**
   * Invalidates the cached snapshot.
   */
  invalidateSnapshot(): void {
    this.cachedSnapshot = null;
    this.snapshotExpiresAt = 0;
  }

  /**
   * Fetches codec stats.
   */
  async stats(): Promise<CodecStatsResponse | null> {
    try {
      const url = new URL(`${this.baseUrl}/api/codec/stats`);
      url.searchParams.set("session_id", this.sessionId);

      const res = await fetch(url.toString(), {
        headers: this.getHeaders(),
        signal: AbortSignal.timeout(this.timeoutMs)
      });
      if (res.status === 200) {
        return await res.json() as CodecStatsResponse;
      }
      return null;
    } catch {
      return null;
    }
  }

  /**
   * Calls an MCP tool via JSON-RPC.
   */
  async callMcpTool(name: string, args: Record<string, unknown>): Promise<Record<string, unknown> | null> {
    try {
      const res = await fetch(this.mcpUrl, {
        method: "POST",
        headers: {
          ...this.getHeaders(),
          "Content-Type": "application/json",
          "Accept": "application/json, text/event-stream"
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: crypto.randomUUID(),
          method: "tools/call",
          params: { name, arguments: args }
        }),
        signal: AbortSignal.timeout(this.timeoutMs)
      });

      if (res.status !== 200) return null;

      const contentType = res.headers.get("content-type") || "";
      let payload: any = null;

      if (contentType.includes("text/event-stream")) {
        const text = await res.text();
        for (const line of text.split("\n")) {
          if (line.startsWith("data: ")) {
            try {
              const dataStr = line.slice(6).trim();
              if (dataStr) {
                const parsed = JSON.parse(dataStr);
                if (parsed.result) {
                  payload = parsed.result;
                  break;
                }
              }
            } catch {
              // ignore parse errors on lines
            }
          }
        }
      } else {
        const parsed = await res.json() as any;
        payload = parsed.result;
      }

      if (!payload) return null;

      const result: Record<string, unknown> = { _rawText: "" };

      if (payload.structuredContent) {
        Object.assign(result, payload.structuredContent);
      }

      let hasStructured = false;
      if (Array.isArray(payload.content) && payload.content.length > 0) {
        const first = payload.content[0];
        if (first && typeof first.text === "string") {
          result._rawText = first.text;
          if (!payload.structuredContent) {
            try {
              const textJson = JSON.parse(first.text);
              if (typeof textJson === "object" && textJson !== null) {
                Object.assign(result, textJson);
                hasStructured = true;
              }
            } catch {
              // plain text, not JSON
            }
          } else {
            hasStructured = true;
          }
        }
      }

      if (!hasStructured && !payload.structuredContent && result._rawText === "") {
        return null;
      }

      return result;
    } catch {
      return null;
    }
  }

  /**
   * Stores content in context.
   */
  async storeContext(content: string, label: string, tags?: string[]): Promise<StoreContextResult | null> {
    const payload = await this.callMcpTool("store_context", {
      content,
      session_id: this.sessionId,
      label,
      project_path: this.projectPath,
      tags: tags || []
    });

    if (!payload) return null;

    let ref = "";
    if (typeof payload.ref === "string") ref = payload.ref;
    else if (typeof payload.context_ref === "string") ref = payload.context_ref;
    else if (typeof payload.id === "string") ref = payload.id;
    else if (typeof payload._rawText === "string") {
      const match = payload._rawText.match(/\b(ctx_[a-zA-Z0-9_-]+)\b/);
      if (match) ref = match[1];
    }

    if (!ref) return null;

    let text = "";
    if (typeof payload.text === "string") text = payload.text;
    else if (typeof payload.message === "string") text = payload.message;
    else if (typeof payload._rawText === "string") text = payload._rawText;

    return { ref, text };
  }

  /**
   * Recalls memory.
   */
  async recallMemory(query?: string): Promise<string | null> {
    const args: Record<string, unknown> = {
      session_id: this.sessionId,
      project_path: this.projectPath
    };
    if (query) {
      args.query = query;
    }

    const payload = await this.callMcpTool("recall_memory", args);
    if (!payload) return null;

    if (typeof payload.text === "string") return payload.text;
    if (typeof payload.message === "string") return payload.message;
    if (typeof payload._rawText === "string") return payload._rawText;

    return JSON.stringify(payload);
  }
}
