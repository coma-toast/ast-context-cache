import { DragonflyClient, createEmptyStats } from "../src/dragonfly-client.ts";
import type { DragonflyPiStats } from "../src/dragonfly-client.ts";
import { getEnv } from "../src/env.ts";
import { loadToolCodecConfig, handleToolResult, handleToolCall } from "../src/tool-codec.ts";
import {
  loadThinkingRouterConfig,
  handleBeforeProviderHeaders,
  handleBeforeProviderRequest,
  handleAdaptiveThinkingTurnEnd,
  createAdaptiveThinkingState
} from "../src/thinking-router.ts";
import {
  loadCacheCompactionConfig,
  handleBeforeAgentStart,
  handleTurnEndPrune,
  handleSessionBeforeCompact,
  createCacheCompactionState
} from "../src/cache-and-compaction.ts";
import { createMarkdownTransformer, formatDragonflyStatus } from "../src/ui-decoder.ts";

export interface DragonflyExtensionOptions {
  client?: DragonflyClient;
  env?: Record<string, string | undefined>;
}

/**
 * Registers the Dragonfly Pi extension with the Pi extension API.
 *
 * Reads DRAGONFLY_PI_* / DRAGONFLY_* environment variables (with phased fallback
 * to legacy AST_ADE_* / AST_* aliases) to configure MCP registration, hooks, and commands.
 */
export async function registerDragonflyExtension(
  pi: any,
  options: DragonflyExtensionOptions = {}
): Promise<void> {
  const env = options.env || process.env;

  if (getEnv(env, "DRAGONFLY_PI_ENABLED", "AST_ADE_ENABLED") === "false") {
    return;
  }

  const client = options.client || new DragonflyClient({ env });
  const stats: DragonflyPiStats = createEmptyStats();

  const codecConfig = loadToolCodecConfig(env);
  const thinkingConfig = loadThinkingRouterConfig(env);
  const compactionConfig = loadCacheCompactionConfig(env);
  const compactionState = createCacheCompactionState();
  const thinkingState = createAdaptiveThinkingState("off");
  const recentDraftTexts: string[] = [];

  if (
    getEnv(env, "DRAGONFLY_PI_REGISTER_MCP", "AST_ADE_REGISTER_MCP") !== "false" &&
    typeof pi.registerMcpServer === "function"
  ) {
    const serverName = getEnv(env, "DRAGONFLY_PI_MCP_SERVER_NAME") || "dragonfly";
    try {
      pi.registerMcpServer(serverName, {
        url: client.mcpUrl,
        exposure: "direct",
        timeout: 90,
        description: "Dragonfly code intelligence, virtual context, memory, handoffs, N-gram optimization, and docs"
      });
    } catch {
      // Fail silently
    }
  }

  if (typeof pi.on === "function") {
    pi.on("session_start", (ctx: any) => {
      if (ctx?.cwd) {
        client.projectPath = ctx.cwd;
      }

      // Warm health and snapshot asynchronously (never block)
      (async () => {
        try {
          await client.health();
          await client.snapshot();
        } catch {
          // Fail silently
        }
      })();
    });

    pi.on("before_agent_start", async (event: any) => {
      return handleBeforeAgentStart(event, client, compactionState, compactionConfig);
    });

    pi.on("before_provider_headers", (event: any) => {
      handleBeforeProviderHeaders(event, client.sessionId);
    });

    pi.on("before_provider_request", (event: any) => {
      const thinkingLevel = pi.getThinkingLevel?.() || "off";
      return handleBeforeProviderRequest(
        event,
        thinkingLevel,
        thinkingConfig,
        thinkingConfig.astDraftContext ? recentDraftTexts : undefined
      );
    });

    pi.on("tool_call", async (event: any) => {
      return handleToolCall(event, client, stats);
    });

    pi.on("tool_result", async (event: any) => {
      return handleToolResult(
        event,
        client,
        codecConfig,
        stats,
        thinkingConfig.astDraftContext ? recentDraftTexts : undefined
      );
    });

    pi.on("turn_end", async (event: any, ctx: any) => {
      handleAdaptiveThinkingTurnEnd(
        event,
        (level) => pi.setThinkingLevel?.(level),
        thinkingState,
        thinkingConfig
      );

      return handleTurnEndPrune(
        event,
        ctx,
        client,
        compactionConfig,
        stats,
        compactionState
      );
    });

    pi.on("session_before_compact", async (event: any) => {
      return handleSessionBeforeCompact(event, client, compactionState);
    });
  }

  if (typeof pi.registerMarkdownTransformer === "function") {
    try {
      const transformer = createMarkdownTransformer(() => client.getCachedSnapshot());
      pi.registerMarkdownTransformer(transformer);
    } catch {
      // Fail silently
    }
  }

  if (typeof pi.registerCommand === "function") {
    const statusHandler = async (_args: string, ctx: any) => {
      const codecStats = await client.stats();
      const status = formatDragonflyStatus(client, compactionState, thinkingState, stats, codecStats);

      if (ctx?.ui?.notify) {
        ctx.ui.notify(status);
      } else if (typeof pi.sendMessage === "function") {
        pi.sendMessage(status);
      }
    };

    for (const cmdName of ["dragonfly-status", "ast-status"]) {
      try {
        pi.registerCommand(cmdName, statusHandler);
      } catch {
        // Fail silently
      }
    }
  }
}

/**
 * Default export for the Dragonfly Pi extension.
 */
export default function dragonflyExtension(pi: any): void {
  registerDragonflyExtension(pi);
}
