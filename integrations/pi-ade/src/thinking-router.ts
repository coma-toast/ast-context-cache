/**
 * Available thinking levels.
 */
export type ThinkingLevelString = "off" | "minimal" | "low" | "medium" | "high" | "xhigh";

/**
 * Configuration for the thinking router and optional oMLX engine controls.
 */
export interface ThinkingRouterConfig {
  enabled: boolean;
  errorThreshold: number;
  maxThinking: ThinkingLevelString;
  qwenThinkingGuard: boolean;
  thinkingBudget?: number;
  noRepeatNgramSize?: number;
  ngramWindow?: number;
  specprefill?: boolean;
  specprefillKeepPct?: number;
  specprefillThreshold?: number;
  cachePinPrefixTokens?: number;
  cachePinTtlS?: number;
  astDraftContext?: boolean;
}

/**
 * State for adaptive thinking.
 */
export interface AdaptiveThinkingState {
  currentThinking: ThinkingLevelString;
  baselineThinking: ThinkingLevelString;
  consecutiveErrors: number;
  consecutiveClean: number;
}

function parsePositiveInt(raw: string | undefined): number | undefined {
  if (!raw) return undefined;
  const n = parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

function parsePositiveFloat(raw: string | undefined): number | undefined {
  if (!raw) return undefined;
  const n = parseFloat(raw);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}

/**
 * Loads thinking router configuration from environment variables.
 */
export function loadThinkingRouterConfig(env: Record<string, string | undefined> = process.env): ThinkingRouterConfig {
  const cfg: ThinkingRouterConfig = {
    enabled: env.AST_ADE_ADAPTIVE_THINKING === "true",
    errorThreshold: parseInt(env.AST_ADE_ADAPTIVE_ERROR_THRESHOLD || "2", 10),
    maxThinking: (env.AST_ADE_ADAPTIVE_MAX_THINKING as ThinkingLevelString) || "medium",
    qwenThinkingGuard: env.AST_ADE_QWEN_THINKING_GUARD !== "false",
    astDraftContext: env.AST_ADE_DRAFT_CONTEXT === "true"
  };

  const thinkingBudget = parsePositiveInt(env.AST_ADE_THINKING_BUDGET);
  if (thinkingBudget !== undefined) cfg.thinkingBudget = thinkingBudget;

  const noRepeatNgramSize = parsePositiveInt(env.AST_ADE_NO_REPEAT_NGRAM);
  if (noRepeatNgramSize !== undefined) cfg.noRepeatNgramSize = noRepeatNgramSize;

  const ngramWindow = parsePositiveInt(env.AST_ADE_NGRAM_WINDOW);
  if (ngramWindow !== undefined) cfg.ngramWindow = ngramWindow;

  if (env.AST_ADE_SPECPREFILL === "true") {
    cfg.specprefill = true;
    const keepPct = parsePositiveFloat(env.AST_ADE_SPECPREFILL_KEEP_PCT);
    if (keepPct !== undefined) cfg.specprefillKeepPct = keepPct;
    const threshold = parsePositiveInt(env.AST_ADE_SPECPREFILL_THRESHOLD);
    if (threshold !== undefined) cfg.specprefillThreshold = threshold;
  }

  const cachePinPrefixTokens = parsePositiveInt(env.AST_ADE_CACHE_PIN_PREFIX_TOKENS);
  if (cachePinPrefixTokens !== undefined) {
    cfg.cachePinPrefixTokens = cachePinPrefixTokens;
    const ttl = parsePositiveFloat(env.AST_ADE_CACHE_PIN_TTL_S);
    if (ttl !== undefined) cfg.cachePinTtlS = ttl;
  }

  return cfg;
}

/**
 * Creates an adaptive thinking state.
 */
export function createAdaptiveThinkingState(baseline: ThinkingLevelString = "off"): AdaptiveThinkingState {
  return {
    currentThinking: baseline,
    baselineThinking: baseline,
    consecutiveErrors: 0,
    consecutiveClean: 0
  };
}

/**
 * Sets the session ID header before provider request.
 */
export function handleBeforeProviderHeaders(
  event: { headers?: Record<string, string | null | undefined> },
  sessionId: string
): void {
  if (event?.headers && sessionId) {
    event.headers["x-ast-session-id"] = sessionId;
  }
}

const MAX_DRAFT_SNIPPETS = 4;
const MAX_DRAFT_BYTES = 24 * 1024;

function boundDraftTexts(draftTexts: readonly string[] | undefined): string[] {
  if (!draftTexts || draftTexts.length === 0) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  let totalBytes = 0;
  for (let i = draftTexts.length - 1; i >= 0 && out.length < MAX_DRAFT_SNIPPETS; i--) {
    const raw = draftTexts[i];
    if (typeof raw !== "string" || raw.length === 0 || seen.has(raw)) continue;
    const bytes = Buffer.byteLength(raw, "utf8");
    if (totalBytes + bytes > MAX_DRAFT_BYTES) {
      if (out.length === 0 && raw.length > 0) {
        out.push(raw.slice(0, MAX_DRAFT_BYTES));
      }
      continue;
    }
    seen.add(raw);
    out.push(raw);
    totalBytes += bytes;
  }
  return out.reverse();
}

/**
 * Modifies the provider request payload with the Qwen thinking guard and
 * opt-in oMLX parameters (thinking_budget, no_repeat_ngram_size, specprefill,
 * cache_pin_prefix_tokens, ast_draft_texts). Returns undefined if unchanged.
 */
export function handleBeforeProviderRequest(
  event: { payload: unknown },
  currentThinkingLevel: string,
  config: ThinkingRouterConfig,
  draftTexts?: readonly string[]
): unknown | undefined {
  if (!event?.payload || typeof event.payload !== "object" || Array.isArray(event.payload)) {
    return undefined;
  }

  const payload = event.payload as Record<string, unknown>;
  let next: Record<string, unknown> | undefined;
  const ensureCopy = (): Record<string, unknown> => {
    if (!next) {
      next = { ...payload };
    }
    return next;
  };

  if (config.qwenThinkingGuard && currentThinkingLevel === "off") {
    const existing = payload.chat_template_kwargs;
    if (!(existing && typeof existing === "object" && !Array.isArray(existing) && "enable_thinking" in existing)) {
      ensureCopy().chat_template_kwargs = {
        ...(existing && typeof existing === "object" && !Array.isArray(existing) ? existing : {}),
        enable_thinking: false
      };
    }
  }

  if (config.thinkingBudget !== undefined && config.thinkingBudget > 0 && currentThinkingLevel !== "off") {
    if (!("thinking_budget" in payload)) {
      ensureCopy().thinking_budget = config.thinkingBudget;
    }
  }

  if (config.noRepeatNgramSize !== undefined && config.noRepeatNgramSize > 0) {
    if (!("no_repeat_ngram_size" in payload)) {
      ensureCopy().no_repeat_ngram_size = config.noRepeatNgramSize;
    }
    if (config.ngramWindow !== undefined && config.ngramWindow > 0 && !("ngram_window" in payload)) {
      ensureCopy().ngram_window = config.ngramWindow;
    }
  }

  if (config.specprefill === true) {
    if (!("specprefill" in payload)) {
      ensureCopy().specprefill = true;
    }
    if (config.specprefillKeepPct !== undefined && !("specprefill_keep_pct" in payload)) {
      ensureCopy().specprefill_keep_pct = config.specprefillKeepPct;
    }
    if (config.specprefillThreshold !== undefined && !("specprefill_threshold" in payload)) {
      ensureCopy().specprefill_threshold = config.specprefillThreshold;
    }
  }

  if (config.cachePinPrefixTokens !== undefined && config.cachePinPrefixTokens > 0) {
    if (!("cache_pin_prefix_tokens" in payload)) {
      ensureCopy().cache_pin_prefix_tokens = config.cachePinPrefixTokens;
    }
    if (config.cachePinTtlS !== undefined && !("cache_pin_ttl_s" in payload)) {
      ensureCopy().cache_pin_ttl_s = config.cachePinTtlS;
    }
  }

  if (config.astDraftContext === true && !("ast_draft_texts" in payload)) {
    const bounded = boundDraftTexts(draftTexts);
    if (bounded.length > 0) {
      ensureCopy().ast_draft_texts = bounded;
    }
  }

  return next;
}

const THINKING_ORDER: ThinkingLevelString[] = ["off", "low", "medium", "high", "xhigh"];

/**
 * Handles the end of a turn and adaptively updates the thinking level.
 */
export function handleAdaptiveThinkingTurnEnd(
  event: { toolResults?: Array<{ isError?: boolean }> },
  setThinkingLevel: (level: ThinkingLevelString) => void,
  state: AdaptiveThinkingState,
  config: ThinkingRouterConfig
): ThinkingLevelString | null {
  if (!config.enabled) {
    return null;
  }

  const results = event.toolResults ?? [];
  if (results.length === 0) {
    return null;
  }

  const hasError = results.some(r => r.isError === true);

  if (hasError) {
    state.consecutiveErrors++;
    state.consecutiveClean = 0;

    if (state.consecutiveErrors >= config.errorThreshold) {
      const currentIdx = THINKING_ORDER.indexOf(state.currentThinking);
      const maxIdx = THINKING_ORDER.indexOf(config.maxThinking);

      if (currentIdx !== -1 && maxIdx !== -1 && currentIdx < maxIdx) {
        state.currentThinking = THINKING_ORDER[currentIdx + 1];
        setThinkingLevel(state.currentThinking);
        return state.currentThinking;
      }
    }
  } else {
    state.consecutiveErrors = 0;
    state.consecutiveClean++;

    if (state.currentThinking !== state.baselineThinking) {
      state.currentThinking = state.baselineThinking;
      setThinkingLevel(state.baselineThinking);
      return state.baselineThinking;
    }
  }

  return null;
}