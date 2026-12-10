import { AstClient, createEmptyStats } from "../src/ast-client.ts";
import type { AdeStats } from "../src/ast-client.ts";
import { loadToolCodecConfig, handleToolResult } from "../src/tool-codec.ts";
import { loadThinkingRouterConfig, handleBeforeProviderHeaders, handleBeforeProviderRequest, handleAdaptiveThinkingTurnEnd, createAdaptiveThinkingState } from "../src/thinking-router.ts";
import { loadCacheCompactionConfig, handleBeforeAgentStart, handleTurnEndPrune, handleSessionBeforeCompact, createCacheCompactionState } from "../src/cache-and-compaction.ts";
import { createMarkdownTransformer, formatAstStatus } from "../src/ui-decoder.ts";

export interface AstAdeExtensionOptions {
  client?: AstClient;
  env?: Record<string, string | undefined>;
}

/**
 * Registers the AST ADE extension with the Pi extension API.
 * 
 * Reads environment variables to determine if the extension should be enabled and
 * which features to register (MCP server, hooks, commands).
 */
export async function registerAstAdeExtension(
  pi: any,
  options: AstAdeExtensionOptions = {}
): Promise<void> {
  const env = options.env || process.env;

  // Check if extension is enabled
  if (env.AST_ADE_ENABLED === "false") {
    return;
  }

  // Create or use provided client
  const client = options.client || new AstClient();
  const stats: AdeStats = createEmptyStats();

  // Load configurations
  const codecConfig = loadToolCodecConfig(env);
  const thinkingConfig = loadThinkingRouterConfig(env);
  const compactionConfig = loadCacheCompactionConfig(env);
  const compactionState = createCacheCompactionState();
  const thinkingState = createAdaptiveThinkingState("off");
  const recentDraftTexts: string[] = [];

  // Register MCP server if enabled
  if (env.AST_ADE_REGISTER_MCP !== "false" && typeof pi.registerMcpServer === "function") {
    try {
      pi.registerMcpServer("ast-context-cache", {
        url: client.mcpUrl,
        exposure: "direct",
        timeout: 90,
        description: "ast-context-cache code intelligence, virtual context, memory, handoffs, and docs"
      });
    } catch (err) {
      // Fail silently
    }
  }

  // Register session_start hook
  if (typeof pi.on === "function") {
    pi.on("session_start", (ctx: any) => {
      // Update project path from context
      if (ctx?.cwd) {
        client.projectPath = ctx.cwd;
      }

      // Warm health and snapshot asynchronously (never block)
      (async () => {
        try {
          await client.health();
          await client.snapshot();
        } catch (err) {
          // Fail silently
        }
      })();
    });

    // Register before_agent_start hook
    pi.on("before_agent_start", async (event: any, ctx: any) => {
      const result = await handleBeforeAgentStart(event, client, compactionState, compactionConfig);
      return result;
    });

    // Register before_provider_headers hook
    pi.on("before_provider_headers", (event: any, ctx: any) => {
      handleBeforeProviderHeaders(event, client.sessionId);
    });

    // Register before_provider_request hook
    pi.on("before_provider_request", (event: any, ctx: any) => {
      const thinkingLevel = pi.getThinkingLevel?.() || "off";
      const result = handleBeforeProviderRequest(
        event,
        thinkingLevel,
        thinkingConfig,
        thinkingConfig.astDraftContext ? recentDraftTexts : undefined
      );
      return result;
    });

    // Register tool_call hook
    pi.on("tool_call", async (event: any, ctx: any) => {
      // Import dynamically to avoid circular dependency
      const { handleToolCall } = await import("../src/tool-codec.ts");
      return handleToolCall(event, client, stats);
    });

    // Register tool_result hook
    pi.on("tool_result", async (event: any, ctx: any) => {
      return handleToolResult(
        event,
        client,
        codecConfig,
        stats,
        thinkingConfig.astDraftContext ? recentDraftTexts : undefined
      );
    });

    // Register turn_end hook
    pi.on("turn_end", async (event: any, ctx: any) => {
      // Adaptive thinking
      handleAdaptiveThinkingTurnEnd(
        event,
        (level) => pi.setThinkingLevel?.(level),
        thinkingState,
        thinkingConfig
      );

      // Cache compaction
      const pruneResult = await handleTurnEndPrune(
        event,
        ctx,
        client,
        compactionConfig,
        stats,
        compactionState
      );

      return pruneResult;
    });

    // Register session_before_compact hook
    pi.on("session_before_compact", async (event: any, ctx: any) => {
      return handleSessionBeforeCompact(event, client, compactionState);
    });
  }

  // Register markdown transformer if available
  if (typeof pi.registerMarkdownTransformer === "function") {
    try {
      const transformer = createMarkdownTransformer(() => client.getCachedSnapshot());
      pi.registerMarkdownTransformer(transformer);
    } catch (err) {
      // Fail silently
    }
  }

  // Register /ast-status command if available
  if (typeof pi.registerCommand === "function") {
    try {
      pi.registerCommand("ast-status", async (args: string, ctx: any) => {
        const codecStats = await client.stats();
        const status = formatAstStatus(client, compactionState, thinkingState, stats, codecStats);

        if (ctx?.ui?.notify) {
          ctx.ui.notify(status);
        } else if (typeof pi.sendMessage === "function") {
          pi.sendMessage(status);
        }
      });
    } catch (err) {
      // Fail silently
    }
  }
}

/**
 * Default export for the AST ADE extension.
 */
export default function astAdeExtension(pi: any): void {
  registerAstAdeExtension(pi);
}