import type { DragonflyClient, DragonflyPiStats, StoreContextResult } from "./dragonfly-client.ts";
import { getEnv } from "./env.ts";

/**
 * Configuration options for cache compaction and pruning.
 */
export interface CacheCompactionConfig {
  /** Percentage threshold to trigger pruning (default 65). */
  prunePct: number;
  /** Number of recent entries to keep during pruning (default 6). */
  keepRecent: number;
  /** Minimum character length before offloading tool results (default 3000). */
  pruneMinChars: number;
  /** Whether pruning is enabled (default true). */
  enablePrune: boolean;
  /** Whether to pin memory during agent start (default true). */
  pinMemory: boolean;
}

/**
 * State tracking for cache compaction across a session.
 */
export interface CacheCompactionState {
  /** Whether memory has been fetched for this session. */
  memoryFetched: boolean;
  /** The pinned prefix block to inject into system prompt. */
  pinnedPrefixBlock: string;
  /** Set of entry IDs that have already been pruned. */
  prunedEntryIds: Set<string>;
}

/**
 * Loads cache compaction configuration from environment variables.
 */
export function loadCacheCompactionConfig(env: Record<string, string | undefined> = process.env): CacheCompactionConfig {
  const prunePct = parseInt(getEnv(env, "DRAGONFLY_PI_PRUNE_PCT", "AST_ADE_PRUNE_PCT") || "", 10);
  const keepRecent = parseInt(getEnv(env, "DRAGONFLY_PI_PRUNE_KEEP_RECENT", "AST_ADE_PRUNE_KEEP_RECENT") || "", 10);
  const pruneMinChars = parseInt(getEnv(env, "DRAGONFLY_PI_PRUNE_MIN_CHARS", "AST_ADE_PRUNE_MIN_CHARS") || "", 10);

  return {
    prunePct: !isNaN(prunePct) && prunePct > 0 ? prunePct : 65,
    keepRecent: !isNaN(keepRecent) && keepRecent > 0 ? keepRecent : 6,
    pruneMinChars: !isNaN(pruneMinChars) && pruneMinChars > 0 ? pruneMinChars : 3000,
    enablePrune: getEnv(env, "DRAGONFLY_PI_ENABLE_PRUNE", "AST_ADE_ENABLE_PRUNE") !== "false",
    pinMemory: getEnv(env, "DRAGONFLY_PI_PIN_MEMORY", "AST_ADE_PIN_MEMORY") !== "false"
  };
}

/**
 * Creates an empty cache compaction state.
 */
export function createCacheCompactionState(): CacheCompactionState {
  return {
    memoryFetched: false,
    pinnedPrefixBlock: "",
    prunedEntryIds: new Set()
  };
}

/**
 * Handles the before_agent_start event by recalling memory and pinning it to the system prompt.
 * 
 * On the first call (when memoryFetched is false and pinMemory is true), it fetches memory
 * and stores a deterministic footer/header block in state.pinnedPrefixBlock. This block is
 * cached so every subsequent turn returns the exact byte-identical block, ensuring KV cache
 * prefix stability.
 * 
 * Returns an updated system prompt with the pinned block appended if it's non-empty and
 * not already present.
 */
export async function handleBeforeAgentStart(
  event: { systemPrompt: string },
  client: DragonflyClient,
  state: CacheCompactionState,
  cfg: CacheCompactionConfig
): Promise<{ systemPrompt: string } | undefined> {
  if (!state.memoryFetched && cfg.pinMemory) {
    state.memoryFetched = true;
    
    try {
      const memoryText = await client.recallMemory();
      if (memoryText && memoryText.trim()) {
        state.pinnedPrefixBlock = `--- MEMORY (pinned) ---\n${memoryText.trim()}\n--- END MEMORY ---`;
      }
    } catch (err) {
      // Fail open: log but don't throw
      // In production, you might want to log this
    }
  }

  if (state.pinnedPrefixBlock && !event.systemPrompt.includes(state.pinnedPrefixBlock)) {
    return {
      systemPrompt: `${event.systemPrompt}\n\n${state.pinnedPrefixBlock}`
    };
  }

  return undefined;
}

/**
 * Handles the turn_end event by pruning old tool results if context usage exceeds the threshold.
 * 
 * Checks the context usage percentage and only prunes if:
 * - Pruning is enabled
 * - Usage percentage is above the threshold
 * 
 * Protects the most recent entries and tracks already-pruned IDs to avoid duplicates.
 * Offloads large tool results via storeContext and returns context edit entries.
 */
export async function handleTurnEndPrune(
  event: { 
    context?: { 
      contextEntries?: Array<{ 
        id?: string; 
        type?: string; 
        message?: { 
          role?: string; 
          toolName?: string; 
          content?: unknown 
        } 
      }> 
    } 
  },
  ctx: { getContextUsage?: () => { percent?: number | null } | undefined },
  client: DragonflyClient,
  cfg: CacheCompactionConfig,
  stats: DragonflyPiStats,
  state?: CacheCompactionState
): Promise<{ 
  entries: Array<{ 
    type: "context_edit"; 
    targetId: string; 
    replacement: { 
      content: Array<{ type: "text"; text: string }> 
    } 
  }> 
} | undefined> {
  if (!cfg.enablePrune) {
    return undefined;
  }

  const usage = ctx.getContextUsage?.();
  if (!usage || usage.percent == null || usage.percent < cfg.prunePct) {
    return undefined;
  }

  const entries = event.context?.contextEntries ?? [];
  if (entries.length === 0) {
    return undefined;
  }

  // Protect the last N entries
  const protectCount = Math.min(cfg.keepRecent, entries.length);
  const candidates = entries.slice(0, entries.length - protectCount);

  const edits: Array<{
    type: "context_edit";
    targetId: string;
    replacement: {
      content: Array<{ type: "text"; text: string }>;
    };
  }> = [];

  for (const entry of candidates) {
    if (!entry.id || !entry.message) {
      continue;
    }

    // Skip if already pruned
    if (state?.prunedEntryIds.has(entry.id)) {
      continue;
    }

    // Only process toolResult messages
    if (entry.message.role !== "toolResult") {
      continue;
    }

    // Extract text content
    let text = "";
    if (typeof entry.message.content === "string") {
      text = entry.message.content;
    } else if (Array.isArray(entry.message.content)) {
      const textParts = entry.message.content.filter(
        (c): c is { type: string; text?: string } => 
          typeof c === "object" && c !== null && typeof (c as any).type === "string" && typeof (c as any).text === "string"
      );
      text = textParts.map(p => p.text!).join("\n");
    }

    if (!text || text.startsWith("[ctx_")) {
      continue;
    }

    if (text.length <= cfg.pruneMinChars) {
      continue;
    }

    // Offload via storeContext
    try {
      const toolName = entry.message.toolName || "tool";
      const stored = await client.storeContext(
        text,
        `prune:${toolName}`,
        ["dragonfly-pi", "pruned"]
      );

      if (stored && stored.ref) {
        const stubText = `[${stored.ref} pruned stale tool output (${text.length} chars) — call fetch_context(refs="${stored.ref}") to restore]`;
        
        edits.push({
          type: "context_edit",
          targetId: entry.id,
          replacement: {
            content: [{ type: "text", text: stubText }]
          }
        });

        stats.offloads++;
        stats.offloadedCharsSaved += text.length;

        if (state) {
          state.prunedEntryIds.add(entry.id);
        }
      }
    } catch (err) {
      // Fail open: skip this entry but continue with others
      continue;
    }
  }

  if (edits.length > 0) {
    return { entries: edits };
  }

  return undefined;
}

/**
 * Handles the session_before_compact event by archiving session context and creating a summary.
 * 
 * Collects information from messages to summarize, file operations, and any context/memory refs.
 * Archives the full digest via storeContext and returns a compaction summary that preserves
 * active refs, file lists, and recovery hints.
 * 
 * If archiving fails, returns undefined (fail open).
 */
export async function handleSessionBeforeCompact(
  event: { 
    preparation: { 
      firstKeptEntryId: string; 
      messagesToSummarize?: Array<{ role?: string; content?: unknown }>; 
      tokensBefore: number; 
      previousSummary?: string; 
      fileOps?: { readFiles?: string[]; modifiedFiles?: string[] } 
    } 
  },
  client: DragonflyClient,
  state: CacheCompactionState
): Promise<{ 
  compaction: { 
    summary: string; 
    firstKeptEntryId: string; 
    tokensBefore: number; 
    details: Record<string, unknown> 
  } 
} | undefined> {
  const prep = event.preparation;
  const messages = prep.messagesToSummarize ?? [];
  const fileOps = prep.fileOps ?? {};

  // Extract refs and build summary lines
  const refs = new Set<string>();
  const summaryLines: string[] = [];

  // Collect refs from messages
  for (const msg of messages) {
    if (typeof msg.content === "string") {
      const ctxMatches = msg.content.match(/\[ctx_[a-zA-Z0-9_-]+\]/g) || [];
      const memMatches = msg.content.match(/\[mem_[a-zA-Z0-9_-]+\]/g) || [];
      ctxMatches.forEach(ref => refs.add(ref.replace(/[\[\]]/g, "")));
      memMatches.forEach(ref => refs.add(ref.replace(/[\[\]]/g, "")));
      
      // Add a brief digest
      const preview = msg.content.slice(0, 200).replace(/\n/g, " ");
      if (msg.role) {
        summaryLines.push(`${msg.role}: ${preview}${msg.content.length > 200 ? "..." : ""}`);
      }
    }
  }

  // Add file operation info
  if (fileOps.readFiles && fileOps.readFiles.length > 0) {
    summaryLines.push(`Read files: ${fileOps.readFiles.join(", ")}`);
  }
  if (fileOps.modifiedFiles && fileOps.modifiedFiles.length > 0) {
    summaryLines.push(`Modified files: ${fileOps.modifiedFiles.join(", ")}`);
  }

  // Build the full digest for archiving
  const archiveContent = [
    `Session compaction archive at ${new Date().toISOString()}`,
    `Tokens before: ${prep.tokensBefore}`,
    "",
    ...summaryLines,
    "",
    refs.size > 0 ? `Active refs: ${Array.from(refs).join(", ")}` : ""
  ].join("\n").trim();

  // Archive via storeContext
  let archiveRef = "";
  try {
    const stored = await client.storeContext(
      archiveContent,
      "session-compaction-archive",
      ["dragonfly-pi", "compaction"]
    );
    if (stored && stored.ref) {
      archiveRef = stored.ref;
    }
  } catch (err) {
    // Fail open: return undefined if archiving fails
    return undefined;
  }

  // Build the summary with refs, file lists, and recovery hints
  const summaryParts: string[] = [
    `Session compacted (${prep.tokensBefore} tokens before)`
  ];

  if (refs.size > 0) {
    summaryParts.push(`Active context refs: ${Array.from(refs).join(", ")}`);
  }

  if (fileOps.readFiles && fileOps.readFiles.length > 0) {
    summaryParts.push(`Read: ${fileOps.readFiles.join(", ")}`);
  }

  if (fileOps.modifiedFiles && fileOps.modifiedFiles.length > 0) {
    summaryParts.push(`Modified: ${fileOps.modifiedFiles.join(", ")}`);
  }

  if (archiveRef) {
    summaryParts.push(`Full archive: [${archiveRef}]`);
    summaryParts.push(`To restore: fetch_context(refs="${archiveRef}")`);
  }

  if (state.memoryFetched && state.pinnedPrefixBlock) {
    summaryParts.push(`Memory pinned: recall_memory(query="...")`);
  }

  const summary = summaryParts.join("\n");

  const details: Record<string, unknown> = {};
  if (fileOps.readFiles) details.readFiles = fileOps.readFiles;
  if (fileOps.modifiedFiles) details.modifiedFiles = fileOps.modifiedFiles;
  if (archiveRef) details.archiveRef = archiveRef;

  return {
    compaction: {
      summary,
      firstKeptEntryId: prep.firstKeptEntryId,
      tokensBefore: prep.tokensBefore,
      details
    }
  };
}