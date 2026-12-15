import type { DragonflyClient, DragonflyPiStats, CodecSnapshotData, CodecStatsResponse } from "./dragonfly-client.ts";
import type { CacheCompactionState } from "./cache-and-compaction.ts";
import type { AdaptiveThinkingState } from "./thinking-router.ts";

/**
 * Snapshot entry structure matching the Go codec types.
 */
interface CodecEntry {
  id: number;
  symbol: string;
  value: string;
  kind: "path" | "macro" | "template";
  arity?: number;
  orig_tokens: number;
  sym_tokens: number;
  seen_count: number;
}

/**
 * Decoded snapshot structure.
 */
interface DecodedSnapshot {
  alphabet?: string;
  escape_sigil?: string;
  entries?: CodecEntry[] | Record<string, CodecEntry>;
  emitted_count?: number;
}

/**
 * Fast check if text might contain non-ASCII or codec symbols.
 */
function hasGlyphCandidates(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    // Non-ASCII or § (U+00A7)
    if (code >= 0x80 || code === 0xa7) {
      return true;
    }
  }
  return false;
}

/**
 * Expands template arguments by substituting $1..$9 with provided values.
 */
function expandTemplate(template: string, args: string[]): string {
  let result = template;
  for (let i = 0; i < args.length && i < 9; i++) {
    const placeholder = `$${i + 1}`;
    result = result.replace(new RegExp(placeholder.replace(/\$/g, "\\$"), "g"), args[i]);
  }
  return result;
}

/**
 * Parses arguments from a template call, handling quotes and nested parentheses.
 */
function parseTemplateArgs(text: string, start: number): { args: string[]; end: number } | null {
  const args: string[] = [];
  let i = start;
  let current = "";
  let depth = 0;
  let quote = "";

  if (text[i] !== "(") return null;
  i++; // skip opening paren

  while (i < text.length) {
    const ch = text[i];

    if (quote) {
      current += ch;
      if (ch === quote && text[i - 1] !== "\\") {
        quote = "";
      }
      i++;
      continue;
    }

    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      current += ch;
      i++;
      continue;
    }

    if (ch === "(") {
      depth++;
      current += ch;
      i++;
      continue;
    }

    if (ch === ")") {
      if (depth === 0) {
        args.push(current);
        return { args, end: i + 1 };
      }
      depth--;
      current += ch;
      i++;
      continue;
    }

    if (ch === "," && depth === 0) {
      args.push(current.trim());
      current = "";
      i++;
      continue;
    }

    current += ch;
    i++;
  }

  return null; // Unclosed
}

/**
 * Decodes text using a codec snapshot, expanding macros, templates, and escaped sigils.
 * 
 * Fast-path: returns text unchanged if no glyph candidates or snapshot is empty.
 * 
 * Supports:
 * - Escaped sigils: §§ -> §, §, -> ,, §) -> )
 * - Macro expansion: longest-match from snapshot entries
 * - Parameterized templates: Glyph(arg1, arg2) with $1..$9 substitution
 */
export function decodeWithSnapshot(
  text: string,
  snapshot: CodecSnapshotData | null | undefined
): string {
  if (!text || !snapshot) {
    return text;
  }

  if (!hasGlyphCandidates(text)) {
    return text;
  }

  const decoded = snapshot as unknown as DecodedSnapshot;
  const escapeSigil = decoded.escape_sigil || "§";
  const entries = decoded.entries;

  if (!entries) {
    return text;
  }

  // Build entry lookup
  const entryMap = new Map<string, CodecEntry>();
  const entryArray = Array.isArray(entries) ? entries : Object.values(entries);

  for (const entry of entryArray) {
    if (entry.symbol) {
      entryMap.set(entry.symbol, entry);
    }
  }

  // Sort by symbol length descending for longest-match
  const sortedSymbols = Array.from(entryMap.keys()).sort((a, b) => b.length - a.length);

  let result = "";
  let i = 0;

  while (i < text.length) {
    const ch = text[i];

    // Check for escaped sigil
    if (ch === escapeSigil && i + 1 < text.length) {
      const next = text[i + 1];

      // §§ -> §
      if (next === escapeSigil) {
        result += escapeSigil;
        i += 2;
        continue;
      }

      // §, -> ,
      if (next === ",") {
        result += ",";
        i += 2;
        continue;
      }

      // §) -> )
      if (next === ")") {
        result += ")";
        i += 2;
        continue;
      }
    }

    // Try to match a symbol (longest match)
    let matched = false;
    for (const symbol of sortedSymbols) {
      if (text.startsWith(symbol, i)) {
        const entry = entryMap.get(symbol)!;

        // Template with arity
        if (entry.kind === "template" && entry.arity && entry.arity > 0) {
          const afterSymbol = i + symbol.length;
          if (afterSymbol < text.length && text[afterSymbol] === "(") {
            const parsed = parseTemplateArgs(text, afterSymbol);
            if (parsed) {
              const expanded = expandTemplate(entry.value, parsed.args);
              result += expanded;
              i = parsed.end;
              matched = true;
              break;
            }
          }
        }

        // Regular macro or path
        result += entry.value;
        i += symbol.length;
        matched = true;
        break;
      }
    }

    if (!matched) {
      result += ch;
      i++;
    }
  }

  return result;
}

/**
 * Creates a markdown transformer that decodes codec symbols in markdown content.
 */
export function createMarkdownTransformer(
  getSnapshot: () => CodecSnapshotData | null
): (markdown: string, context?: unknown) => string {
  return (markdown: string, _context?: unknown): string => {
    const snapshot = getSnapshot();
    return decodeWithSnapshot(markdown, snapshot);
  };
}

/**
 * Formats Dragonfly status information for display.
 */
export function formatDragonflyStatus(
  client: DragonflyClient,
  state: CacheCompactionState,
  thinkingState: AdaptiveThinkingState,
  stats: DragonflyPiStats,
  codecStats?: CodecStatsResponse | null
): string {
  const lines: string[] = [];

  lines.push("Dragonfly Status");
  lines.push("================");
  lines.push(`Server: ${client.baseUrl}`);
  lines.push(`Session: ${client.sessionId}`);
  lines.push(`Project: ${client.projectPath}`);
  lines.push("");

  lines.push("Tool Codec:");
  lines.push(`  Offloads: ${stats.offloads} (${stats.offloadedCharsSaved} chars saved)`);
  lines.push(`  Encodes: ${stats.encodes} (${stats.codecTokensSaved} tokens saved)`);
  lines.push(`  Decodes: ${stats.decodes}${stats.lastDecodedTool ? ` (last: ${stats.lastDecodedTool})` : ""}`);
  lines.push("");

  if (codecStats) {
    lines.push("Codec Stats:");
    lines.push(`  Alphabet: ${codecStats.alphabet}`);
    lines.push(`  Active sessions: ${codecStats.active_sessions}`);
    lines.push(`  Total entries: ${codecStats.total_entries}`);
    lines.push(`  Total tokens saved: ${codecStats.total_tokens_saved}`);
    lines.push("");
  }

  const snapshot = client.getCachedSnapshot();
  if (snapshot) {
    const decoded = snapshot as unknown as DecodedSnapshot;
    const entryCount = Array.isArray(decoded.entries) 
      ? decoded.entries.length 
      : decoded.entries 
        ? Object.keys(decoded.entries).length 
        : 0;
    lines.push(`Snapshot: ${entryCount} entries cached`);
  } else {
    lines.push("Snapshot: not cached");
  }

  lines.push("");
  lines.push("Memory:");
  lines.push(`  Pinned: ${state.memoryFetched ? "yes" : "no"}`);
  lines.push(`  Prefix block: ${state.pinnedPrefixBlock ? `${state.pinnedPrefixBlock.length} chars` : "empty"}`);
  lines.push("");

  lines.push("Adaptive Thinking:");
  lines.push(`  Current: ${thinkingState.currentThinking}`);
  lines.push(`  Baseline: ${thinkingState.baselineThinking}`);
  lines.push(`  Consecutive errors: ${thinkingState.consecutiveErrors}`);
  lines.push(`  Consecutive clean: ${thinkingState.consecutiveClean}`);

  return lines.join("\n");
}

/**
 * Backward-compatible alias for formatDragonflyStatus.
 */
export const formatAstStatus = formatDragonflyStatus;