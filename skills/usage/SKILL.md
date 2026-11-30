# ast-context-cache Usage Skill

## Goals

Serve **token-efficient, precise code context** over MCP, **preserve conversation state across host compaction** with virtual context (`store_context` / `fetch_context`, `ctx_*`), **remember compact prefs/rules** with structured memory (`store_memory` / `recall_memory`, `mem_*`), and **hand subagents what you already explored** with subagent handoff (`handoff` / `open_handoff` / `scratchpad`, `hof_*`). All data stays local (`~/.astcache`).

## When to Use

When you need to search, understand, or analyze code in a project efficiently.
Use this skill when the user asks to:
- Find functions, classes, or symbols
- Understand code structure
- Find dependencies or impact of changes
- Search code by meaning/intent
- Find unused or complex code
- Search documentation for libraries/frameworks
- Run code analysis against search results
- Offload bulky conversation context before host compaction (virtual context)
- Store or recall user prefs / coding conventions (structured memory)
- Delegate to a subagent, or work as one: your prompt contains `[handoff hof_…]` (subagent handoff)

**Not for server config** (embeddings, dashboard settings, log retention, virtual context limits) — use [operator/SKILL.md](../operator/SKILL.md).

## Agent workflow (follow in order)

```
1. index_status(project_path="/absolute/path/to/repo")
2. index_files(path="...", project_path="...")     # if needed; dirs may return a job → poll index_status
3. get_project_map(project_path="...", depth=2)    # ~200 tokens orientation
4. get_context_capsule(query="...", project_path="...", mode="auto", session_id="...")
5. get_file_context(file="...", project_path="...", mode="skeleton")  # one file; default skeleton
6. search_semantic(query="...", project_path="...", session_id="...")  # intent / exploration
7. get_impact_graph(symbol="...", project_path="...")                   # before edits
8. retrieve(query="...", project_path="...", session_id="...", include_memory=true)  # RAG ± memory
```

Generate a stable **`session_id`** per conversation (e.g. UUID) and pass it on **`get_context_capsule`**, **`search_semantic`**, **`retrieve`**, **`get_file_context`**, **virtual context tools** (`store_context`, `fetch_context`, `list_context`, `search_context`, `flush_context`), **memory tools** (`store_memory`, `recall_memory`, `forget_memory`), and **handoff tools** (`handoff`, `scratchpad`) so symbols and notes stay scoped to the thread. As a handoff child, use the `session_id` that `open_handoff` returns instead.

## Quick Reference

| Step | Tool | Key params |
|------|------|------------|
| Indexed? | `index_status` | `project_path` absolute |
| Keep a project indexed longer | `set_project_retention` | `project_path`, `retention` (days, `never`, `default`); extended tier |
| Index | `index_files` | `path`, `project_path`; extended tier |
| Orient | `get_project_map` | `depth=2` |
| Keyword search | `get_context_capsule` | `mode=auto`, `session_id`, `token_budget` |
| One file | `get_file_context` | **`mode=skeleton`** (default), `session_id`, `token_budget` |
| By meaning | `search_semantic` | `session_id`, `token_budget`, optional `doc_type` |
| Blast radius | `get_impact_graph` | `symbol`, `project_path` |
| RAG | `retrieve` | `session_id`, `token_budget`, `format` |
| Library docs | `search_docs` | FTS over cached sources |

## Output format

The four code tools (`get_context_capsule`, `search_semantic`, `get_file_context`, `retrieve`) take **`output`**:

| `output` | Response |
|----------|----------|
| `text` (default with `feature_text_format`) | Summary line (`<tool> "<query>" · <n> results · <tok> tok`, plus withheld / collapsed / no-match), then per symbol a `### <file>:<start>-<end> <kind> <name> (<mode>)` heading and a fenced block. `retrieve`: summary line, the assembled `context`, then one `file:lines kind name score` line per chunk |
| `json` | The structured body, results first, then counts and budget, savings, hints. Use it for `execute_code` and scripts |
| `locations` | Summary line, then one `file:lines kind name score` line per hit — cheapest way to see where things are |

- Timings, pipeline counts, cache hits and `total_vectors` are in the result's **`_meta["ast-context-cache/stats"]`**, so identical calls return identical text. **`debug=true`** keeps them in the body (`retrieve` adds `timings`).
- `code_script_hints` are in the body only with `output=json`; otherwise in **`_meta.hints`**.
- `retrieve` leaves chunk content out of `chunks` unless **`include_chunks=true`**; the assembled `context` carries it.
- A result over ~2k tokens is offloaded (below); **`offload=false`** returns it whole. Stub grammars: `docs/stubs.md`.

## Tool availability (tiers)

If `index_files`, `execute_code`, or other tools are missing from `tools/list`, the server tier is too low or the tool is disabled in `~/.astcache/tools.json`. Agents cannot change tier—ask the user to set `AST_MCP_TIER` / edit overrides and restart ast-mcp. If `handoff`, `open_handoff`, or `scratchpad` is missing, or an action returns `feature_disabled`, a feature flag is off (dashboard Settings → Features or `AST_FEATURE_*`); flags apply live. See [README](../../README.md#tool-tiers-and-per-tool-overrides).

## Tool selection

| Need | Tool | Notes |
|------|------|-------|
| Find specific function/class | `get_context_capsule` | `mode=auto` (default) |
| Explore unfamiliar code | `get_context_capsule` or `search_semantic` | `mode=skeleton` |
| All symbols in one file | `get_file_context` | **`mode=skeleton` default**; use `full` only when implementing |
| Search by meaning | `search_semantic` | Natural language; optional `doc_type` |
| Project tree | `get_project_map` | `depth=2` (~200 tokens) |
| Before changing exports | `get_impact_graph` | Shows dependents |
| Blast radius of a branch or PR | `diff_impact` | `base_ref`/`head_ref`, or `pr` for a GitHub PR that is not checked out |
| Is this name real? | `check_symbol_exists` | Verify a testid constant or renamed method before trusting a reference |
| Before deleting code | `check_deletion_safety` | Removed symbols that other files still reference |
| Dead code | `analyze_dead_code` | Extended tier |
| Complexity hotspots | `analyze_complexity` | Extended tier |
| Cache findings | `cache_summary` | Enables `mode=summary` later |
| Best single-shot context | `retrieve` | Code + optional docs, reranked |
| External library docs | `search_docs` then `fetch_doc` | Not WebFetch when MCP is up |
| List doc URLs | `list_doc_sources` | Core tier |
| Transform results in JS | `execute_code` | Complete tier; optional `script_id`; check `code_script_hints` first |
| Virtual context compaction | `store_context` / `fetch_context` / `flush_context` | Extended write; core read; same `session_id`; bulky `ctx_*` notes |
| Context-as-a-file editing | `edit_context` | Extended; in-place rewrite of a `ctx_*` note, reversible via revisions |
| Reusable context functions | `define_context_fn` / `apply_context_fn` | Extended; named transform defined once, re-invoked across notes or a session. Default off |
| Prefs / rules (compact) | `store_memory` / `recall_memory` / `forget_memory` | Extended write; core read; `mem_*` — not bulky notes |
| KV repair signal | `report_kv_repair_event` | Extended; before/after `fetch_context` on `kind=kv_repair` |
| Delegate to a subagent | `handoff` (`create`, then `collect`) | Core; paste the stub into the subagent prompt |
| Prompt contains `[handoff hof_…]` | `open_handoff` | Core; call **before any search**; use the returned `session_id` |
| Coordinate parallel subagents | `scratchpad` | Core; findings, dead ends, advisory claims |

## Virtual context compaction

### Compaction policy (agents)

When **`store_context`** is available (**extended** tier or `tools.json` override), agents **must** use ast-context-cache for conversation offload—not host-only summarization alone.

| Phase | Action |
|-------|--------|
| **Before** compaction / ~70% context | `store_context(content, session_id, label?)` → write `[ctx_…] label` in chat |
| **After** compaction | `fetch_context(refs)` if stubs remain; else `list_context` or `search_context` |
| **Done** | `flush_context(session_id=...)` |

Use the **same `session_id`** as `get_context_capsule`, `retrieve`, and other context tools.

### Why

Host editors (Cursor, Claude, etc.) **compact or summarize** chat when the context window fills. Long analysis, architecture notes, and pasted diffs disappear from what the model can see—even though the task still needs them. **Virtual context** stores that material in local SQLite and gives you **`ctx_*` refs** to keep in chat instead of the full text. Nothing leaves your machine.

This is **not** the same as code **`cache_summary`** (summaries of indexed symbols) or **`retrieve`** (RAG over the codebase). Virtual context is for **conversation offload**, not repo search.

### When to use each tool

| Situation | Tool | Tier |
|-----------|------|------|
| Bulky thread text you may need after compaction | **`store_context`** | extended |
| You kept `ctx_*` stubs in chat | **`fetch_context(refs=[...])`** | core |
| Forgot what you stored; need refs + labels | **`list_context(session_id=...)`** | core |
| Stubs were lost; search by topic/keyword | **`search_context(query=..., session_id=...)`** | core |
| Thread done or quota error | **`flush_context(session_id=...)`** | extended |
| A stored note is stale, too long, or has grown noise | **`edit_context(action="replace"\|\"delete", ref=...)`** | extended |

**Store early:** Before compaction warnings or when the thread is ~70%+ full—not after content is already gone.

**Fetch first:** Prefer **`fetch_context`** when refs exist; **`search_context`** is the fallback.

**Flush when done:** Stubs become invalid after flush. Orphans (stored, never fetched) show on the dashboard—flush stale sessions to free quota.

**Edit, don't re-store:** A stored note is a file you own. Change it with **`edit_context`** (extended) and keep the same `ctx_*` ref—`append` to add, `replace`/`delete` (regex or 1-indexed inclusive line range) to reshape or shrink, `rewrite` to restructure, `revert` to undo. Never flush and re-store just to change content: that invalidates the stub already in chat, mints a new ref, and debits quota again. Every edit reports **`tokens_before` / `tokens_after` / `tokens_reclaimed`**, so you can see whether shrinking paid for itself; pass **`expect_revision`** when a note is shared across a handoff tree. Same transform every turn → define it once with **`define_context_fn`** and re-invoke with **`apply_context_fn`** (default off; dry-run anything wider than a couple of refs). **Avoid compaction as a way to make room** — reserve it for refs that are genuinely lost. See [docs/context-edit.md](../../docs/context-edit.md) and [docs/context-fn.md](../../docs/context-fn.md).

### Workflow

```
Before compaction:
  store_context(
    content="long analysis or plan...",
    session_id="conv-uuid",
    label="auth refactor plan",
    project_path="/abs/path/to/repo",   # optional
    tags="auth,design"                  # optional
  )
  → response: ref "ctx_a1b2c3d4e5f6", virtual_tokens_stored, stats.session_quota
  → in chat write: [ctx_a1b2c3d4e5f6] auth refactor plan

After compaction:
  fetch_context(refs=["ctx_a1b2c3d4e5f6"], session_id="conv-uuid")
  OR list_context(session_id="conv-uuid")
  OR search_context(query="auth refactor", session_id="conv-uuid")

When finished:
  flush_context(session_id="conv-uuid")
```

**Session isolation:** `fetch_context` with `session_id` rejects refs owned by other sessions (returns empty notes, not an error).

**Quota errors:** Response includes `context_limit_exceeded` with `limit`, `current`, `max`. Fix by flushing old notes, raising limits (dashboard Settings), or enabling **`lru_session`** policy to evict oldest note in session.

### Host context clearing

When `feature_result_offload` is on, a search result over ~2k tokens comes back as its top results plus a stub line like `[ctx_… get_context_capsule auth flow, 9.4k tok — head shown, fetch_context for all]`. Keep that stub when the host clears tool output: `fetch_context(refs=["ctx_…"])` returns the full result. Offloads have their own budget (they never use your session quota) and expire 24h after their last fetch; an expired ref comes back from `fetch_context` under `expired` with the `tool` and `args` to re-run. Copy anything you need longer into your own `store_context` note. Pass `offload=false` to get a result inline. See [docs/USAGE.md](../../docs/USAGE.md#host-context-clearing).

### Defaults and limits

| Setting | Default |
|---------|---------|
| Max notes per session | 50 |
| Max tokens per session | 32,000 |
| Max notes global | 500 |
| Max tokens global | 200,000 |
| Limit policy | `reject` (`lru_session` evicts oldest in session; global cap always rejects) |

Operators configure via dashboard **Settings → Virtual context** or env (`AST_CONTEXT_MAX_*`, `AST_CONTEXT_LIMIT_POLICY`). See [operator/SKILL.md](../operator/SKILL.md).

### Metrics (separate from code Tokens saved)

| Tool | Response fields | Dashboard |
|------|-----------------|-----------|
| `store_context` | `virtual_tokens_stored`, `stats.session_quota` | Virtual context card: inventory ↑ |
| `fetch_context` / `search_context` | `stats.virtual_tokens_returned` | 30d accessed, utilization % |
| `edit_context` | `tokens_before` / `tokens_after` / `tokens_reclaimed` | Virtual context card: tokens reclaimed |
| `apply_context_fn` | `tokens_reclaimed`, per-ref `revision` | Virtual context card: tokens reclaimed by a sweep |
| `flush_context` | `flushed_refs`, freed tokens | inventory ↓, flushed 30d ↑ |

Code **`tokens_saved`** on the main dashboard card counts **`get_context_capsule`**, **`get_file_context`**, **`search_semantic`**, **`retrieve`**, and **`execute_code`** — compression + session dedup only, not virtual context or memory writes (`store_context`, `store_memory`, …).

### Tier requirements

- **`store_context`** and **`flush_context`** require **extended** tier (or `tools.json` override).
- **`fetch_context`**, **`list_context`**, **`search_context`** are **core** — agents can recover after compaction even in read-only profiles if an operator stored notes earlier.
- **`handoff`**, **`open_handoff`**, **`scratchpad`** are **core** (they write, but delegation should work at every tier); feature flags turn them off.

If `store_context` is missing from `tools/list`, ask the user to set `AST_MCP_TIER=extended` and restart ast-mcp.

## Structured memory (Knowledge Base)

**Virtual context** (`ctx_*`) = bulky notes/plans/diffs. **Structured memory** (`mem_*`) = compact facts, rules, preferences, events, config changes, and discoveries — much smaller than `store_context`. Prefer **`recall_memory`** over **`fetch_context`** when you need preferences, conventions, incidents, or procedures, not full notes.

| Tool | Tier | Role |
|------|------|------|
| `store_memory` | extended | Store `fact`, `procedure`, `preference`, `event`, `config_change`, or `discovery`; scope `session` / `project` / `global` (`session_id` optional for `project`/`global`); optional `body` (max 16 KB Markdown), `tags`, `actor`, `category`, `severity`, `target`/`before_value`/`after_value`/`reason`, `occurred_at` (redacts secrets with `warnings`/`redacted_fields`) |
| `recall_memory` | core | Tier-1 compact lines within `token_budget` (default 800, cap 2000), or Tier-2 full bodies/diffs with `expand=true` or `refs` (cap 8000); supports `query`, `since`/`until`, `tags`, `actor`, `verified_only`, `as_of` |
| `forget_memory` | extended | Invalidate by `refs` (array or comma list; scope read from each ref), `subject`+`predicate`, or `all=true` |

```
store_memory(kind="fact", session_id="conv-uuid", subject="user.shell", predicate="is", object="fish")
store_memory(kind="procedure", session_id="conv-uuid", rule="Always run make test before committing")
store_memory(kind="preference", scope="global", object="concise diffs")
store_memory(kind="event", project_path="/abs/repo", title="Deploy rolled back", severity="warning", tags=["prod"])
store_memory(kind="config_change", project_path="/abs/repo", target="max_conns", before_value="50", after_value="100", reason="Avoid pool exhaustion")
store_memory(kind="discovery", project_path="/abs/repo", title="Batch loader removes N+1", body="## Details\n...")
recall_memory(project_path="/abs/repo", since="2026-01-01T00:00:00Z", expand=true, token_budget=4000)
forget_memory(refs=["mem_a", "mem_b"])  # or "mem_a,mem_b"; or subject+predicate, or all=true
```

`forget_memory(refs=…)` needs no `scope`/`session_id` and touches only the named refs; the response lists `invalidated`, `not_found`, `already_invalid`, and `scope_mismatch` (if you pass `scope`, it only guards), and is an error when nothing was invalidated.

Facts and preferences auto-invalidate prior same `subject`+`predicate` in scope (`invalidate_previous` default true); `config_change` auto-invalidates prior active entries for the same `target` in scope. Optional: `store_context(..., extract_memory=true)` saves only lines starting with `FACT:`, `RULE:`, `PREFERENCE:`, `EVENT:`, `CONFIG_CHANGE:`, or `DISCOVERY:` as session-scoped `mem_*`; headings, prose, and fenced code are ignored and text is kept as written. Unparseable marked lines come back in `memory_skipped`. RAG: `retrieve(..., include_memory=true)` prepends compact memory (~20% of `token_budget`), retrieving relevant `global` and `project` memory even without `session_id`.

**Environment gotchas — store them as you find them.** Any non-obvious quirk of a project belongs in project-scoped memory the moment you hit it, so the next session recalls it instead of rediscovering it:

```
store_memory(kind="discovery", scope="project", project_path="/abs/repo",
             title="login.form matches by internal user id, not display name")
recall_memory(project_path="/abs/repo", scope="project")  # do this before reading code
```

Project memories key on the repo, not the checkout: one stored in a WTG worktree is recalled from a sibling worktree on a different branch. Pass `repo_siblings=false` to limit recall to the single checkout.

**Pinned notes (`kind=pinned` via `store_context`):** Each project has at most one pinned note (max 500 tokens), returned by `open_handoff` and SessionStart hooks. **Change the pinned note rarely** — frequent edits invalidate the host's cached prefix.

## Subagent handoff

A subagent normally starts with an empty window: it re-runs your searches, re-reads the same code, and returns a long report. A handoff gives it a snapshot of what you explored (a stub of at most 60 tokens in its prompt) and gives you back a ref plus a summary capped at 300 tokens. Full guide: [docs/handoff.md](../../docs/handoff.md).

| Tool | Actions | Who |
|------|---------|-----|
| `handoff` | `create`, `complete`, `collect`, `list`, `status`, `flush` | `create` / `collect` / `list`: parent; `complete`: child |
| `open_handoff` | `open`, `expand`, `resume` | child |
| `scratchpad` | `post`, `read`, `retract`, `claim`, `release` | any session in the tree |

### W1: one fresh subagent (any MCP host)

```
# Parent: explore with your session_id first, then
handoff(action="create", session_id="conv-uuid", project_path="/abs/repo",
        brief="Find why retries ignore max delay; propose a fix, don't edit.",
        label="retry backoff",
        pointers=[{"key": "internal/retry/backoff.go", "note": "suspect"}],
        ctx_refs=["ctx_…"])            # optional; mem_refs too
→ stub: [handoff hof_…] retry backoff — call open_handoff first
# Put the stub in the subagent prompt.

# Child: first call, before any search
open_handoff(handoff="hof_…", project_path="/abs/repo")
→ session_id (yours: pass it on EVERY later call), brief, pointers, notes, memory, trail, scratchpad digest
open_handoff(action="expand", handoff="hof_…", session_id="<child>", section="pointer", items=[1], mode="auto")
# search as usual with session_id="<child>"
handoff(action="complete", session_id="<child>", status="done",
        content="<full result>\nFACT: retry.backoff | ignores | max_delay when jitter is on",
        summary="Jitter is added after the clamp.")
→ stub: [result ctx_… for hof_…] done — Jitter is added after the clamp.
# Output that stub as your final message.

# Parent: read the summary; fetch_context(refs=["ctx_…"]) only if you need the full result.
```

- **Prune** the snapshot at create: `exclude_trail=[ids]` or `["all"]`, `exclude_trail_query="substring"`, `include_manifest=false`. Over the tree cap → `handoff_tree_limit_exceeded` with a per-section breakdown.
- **Stale pointers** return the current code with `stale: true` and `change` (`modified`, `moved`, `deleted`, `file_missing`), never an error.
- **Annotations** in the child's searches: `parent_trail_match` (the parent already ran this search), `parent_explored: true` (fresh mode: the parent already saw this symbol).
- `FACT:` / `RULE:` lines in the result are promoted to the parent's session memory (`recall_memory`).
- **Never put credentials or secrets in a brief, note, result, or scratchpad post**: anyone holding the ref can read the tree.

### W2: Claude Code with hooks (opt-in)

When the Claude Code handoff hooks are installed (`feature_handoff_hooks` on, then `ast-mcp install --target claude_code --component hooks`), they do W1's plumbing: your `session_id` is injected at session start, each `Agent` call gets a handoff stub appended to its prompt, and the subagent starts with its child `session_id` and digest already opened (don't call `open_handoff` `open` again; `expand` still works). The child still finishes with `handoff` `complete`; if it stops without completing, its final message is saved as a `partial` result. Hooks fail open, so without a server everything runs as plain W1. Details: [docs/handoff.md](../../docs/handoff.md#claude-code-hooks).

### W3: fork vs fresh

| `mode` | Use when | Effect |
|--------|----------|--------|
| `fresh` (default) | The subagent starts with an empty window (Claude Code general-purpose agents, Cursor subagents, workflow agents, any manual delegation) | Child dedup starts empty; parent-explored symbols are returned and marked |
| `fork` | **Only** for a host fork that inherited your window (Claude Code `fork` subagents) | Child dedup is seeded with your explored symbols, so it skips what is already in its window |

Forks inherit the parent's window **and** its warm prompt cache (confirmed in the Claude Code hook spike), so re-sending explored code to a fork is pure waste. A fresh subagent shares neither, so seeding its dedup would hide symbols it has never seen: when unsure, use `fresh`.

### W4: workflow fan-out (N parallel children)

1. Create **one** handoff; give the **same** stub to up to 16 agents. Each `open` mints its own child `session_id` (a 17th open returns `handoff_children_exceeded`).
2. Share as you go: `scratchpad(action="post", session_id, type="finding"|"dead_end", text, refs?)`; read others' new entries with `scratchpad(action="read", session_id, since=<next_cursor>)` (your own entries are excluded by default).
3. Searches are shared automatically as `trail` entries; a sibling's identical search returns `sibling_trail_match` and is served from the shared cache.
4. Before editing a shared file: `scratchpad(action="claim", session_id, key="internal/x/file.go", reason?)` → `granted`, or `queued` with `holder` and `position`. A later grant arrives as `[claims_granted] …` on your next call. `release` when done; `complete` releases all your claims. A claim that would deadlock returns `claim_deadlock_risk`.
5. **Claims are advisory** — the server never blocks an edit; they only coordinate agents that check them.
6. Parent fans in once: `handoff(action="collect", session_id)` (add `recursive=true` for nested handoffs, `wait_seconds` ≤ 60 to long-poll).

### Recovery and cleanup

- **Parent compacted, `hof_` ref lost:** `handoff(action="list", session_id)` → then `collect`.
- **Child resumed with its history:** `open_handoff(action="resume", handoff, session_id=<child>)`.
- **Child idle 30 min:** marked `abandoned`; its notes stay readable via `collect` and `fetch_context`.
- **Done:** `handoff(action="flush", handoff="hof_…")` deletes the whole tree; otherwise it expires 7 days after last access. `flush_context` on the parent does **not** delete handoff snapshots.

## KV repair archives (quantized KV recovery)

Golden **text archives** for inference hosts that use quantized KV caches (`q4_0`, `q8_0`, …). When the host loses KV state (cache miss, eviction, session restart) or output quality degrades, the agent fetches the archive and the host **re-prefills with f16/bf16** — same pattern as LMCache miss→recompute, but the tokens live in ast-context-cache after host compaction.

### Triggers (same repair path)

| Trigger | Who detects | Phase 1 |
|---------|-------------|---------|
| **cache_miss** | Inference host (LMCache/vLLM miss, OOM unload) | Document contract; `report_kv_repair_event` + `fetch_context(repair_reason=cache_miss)` |
| **quality** | Agent/heuristics (repetition, needle fail) | Manual + documented heuristics |
| **manual** | User or agent | Primary for ast-context-cache-only setups |

### Store (proactive archive)

```
store_context(
  content="<full prompt + generation archive>",
  session_id="conv-uuid",
  label="session kv archive",
  kind="kv_repair",
  tags=["kv_repair"],
  metadata={
    "model_id": "llama-3.1-8b",
    "kv_quant": "q4_0",
    "token_count": 32000,
    "trigger_hint": "proactive"
  }
)
→ [ctx_…] session kv archive
```

`kind=kv_repair` or tag `kv_repair` marks the note. Metadata round-trips in `metadata_json` on fetch.

### Repair fetch

```
report_kv_repair_event(reason="cache_miss", session_id="...", ref="ctx_...", model_id="...", kv_quant="q4_0")
fetch_context(refs=["ctx_..."], session_id="...", repair_reason="cache_miss")
→ host re-prefills archived text with non-quant KV
report_kv_repair_event(reason="cache_miss", outcome="success", session_id="...", ref="ctx_...")
```

Pass **`repair_reason`** on every repair fetch (`cache_miss`, `quality`, `manual`) for dashboard metrics.

### Host contract (optional JSON on miss)

```json
{"repair_reason":"cache_miss","session_id":"…","ctx_ref":"ctx_…","model_id":"…","kv_quant":"q4_0"}
```

Agent calls `fetch_context` then retries generation with f16/bf16 KV.

### Tier 2 manual checklist (no inference harness in repo)

1. Start ast-mcp (extended tier for `store_context` / `report_kv_repair_event`).
2. `store_context` with `kind=kv_repair` and metadata; keep `[ctx_…]` stub in chat.
3. Clear chat (simulate compaction); stub remains.
4. `fetch_context(refs=[...], repair_reason=manual)` — verify byte-exact text.
5. Dashboard **Memory → KV repair** shows archives and repair counts.

### Limits

KV repair notes share **virtual context quotas** (same as compaction notes). Separate `AST_KV_REPAIR_MAX_*` env only if kv_repair crowds session storage.

## Mode defaults (important)

| Tool | Default mode | Agent should use |
|------|--------------|------------------|
| `get_context_capsule` | `auto` | Keep `auto` for most searches |
| `get_file_context` | **`skeleton`** | Keep `skeleton` to review a file; `full` only when editing |
| `search_semantic` | `skeleton` | Signatures unless you need full bodies |
| `retrieve` | skeleton-style chunks | `include_source=true` for full source |

| Mode | Token use | When |
|------|-----------|------|
| `auto` | ~20% of full | `get_context_capsule` — full for top hits, skeleton for rest |
| `skeleton` | ~10% of full | Exploration, file review |
| `summary` | ~6% of full | After `cache_summary` for those symbols |
| `full` | 100% | Implementation details only |

## Token savings tracking

`tokens_saved = max(0, full_source_baseline − tokens_returned) + session_dedup_skips`

| Counted | Not counted |
|---------|-------------|
| `get_context_capsule`, `get_file_context`, `search_semantic`, `retrieve`, `execute_code` | `fetch_doc`, `search_docs`, `index_*`, maps, impact graph, `store_context`, `store_memory`, … |

- Context tool JSON (`output=json`) includes **`tokens_saved`**, **`tokens_used`**, **`symbol_baseline_tokens`**, **`dedup_tokens_saved`**
- Dashboard **Tokens saved** = compression + dedup from those five search/read tools only; virtual context and memory writes never count (doc-only days → **0** is normal)
- **`mode=full`** ≈ no savings; **`auto`** / **`skeleton`** / **`summary`** are where savings come from
- Same **`session_id`** on all four context tools for dedup credit
- **`execute_code`:** `tokens_saved = max(0, data_baseline_tokens − tokens_used)`

## Code-mode scripts

Search tools may attach **`code_script_hints`** when a built-in or repo script fits (many results, query regex, etc.): in the body with `output=json`, in `_meta.hints` otherwise. Hints are visible on **core** tier; running scripts needs **complete** + **`AST_MCP_CODE_MODE`**.

**When hints appear:** Large result sets, structure/overview queries, export/impact queries — see [scripts/code-mode/README.md](../../scripts/code-mode/README.md).

**Do not:** Paste huge `results` JSON into chat when a hint offers `script_id` — run `execute_code` and use `result` only.

```
1. get_context_capsule / search_semantic / retrieve with output=json
2. If code_script_hints[] → top script_id
3. execute_code(script_id=..., data=<JSON string of results>, project_path=...)
4. Read result + tokens_saved only
```

## RAG: `retrieve`

```
retrieve(
  query="how does authentication work",
  project_path="/absolute/path/to/repo",
  session_id="conv-uuid",
  token_budget=4000,
  format="markdown"
)
```

- `include_docs=false` — code only  
- `include_source=false` (default) — signatures/skeleton in code chunks; `true` for full source  
- `include_chunks=false` (default) — `chunks` list locations and scores only; `true` keeps each chunk's content  
- `format` — how `context` is assembled (`markdown`, `xml`, `json`); `output` is the response format  
- `mode` — `skeleton`, `auto`, or `full` when `include_source` is false  
- Filters: `path_prefix`, `language`, `kinds` / `kind` (same as search tools)

Response **`stats`** (`output=json`): `after_dedup`, `chunks_in_budget`, plus **`tokens_saved`**, **`symbol_baseline_tokens`**, **`dedup_tokens_saved`**, **`budget_tokens_saved`**. Hybrid counts (`bm25_candidates`, `vector_candidates`, `hybrid_after_fuse`) and timings (`search_time_ms`, `code_retrieve_ms`, `docs_retrieve_ms`, `dedup_budget_ms`) are in `_meta["ast-context-cache/stats"]`, or in the body with `debug=true`.

## Optional search filters

On **`get_context_capsule`**, **`search_semantic`**, and **`retrieve`**:

| Parameter | Purpose |
|-----------|---------|
| `path_prefix` | Subtree only (e.g. `internal/mcp`) |
| `language` | `go`, `python`, `typescript`, `javascript`, `yaml`, … |
| `kinds` / `kind` | `function`, `method`, … |
| `doc_type` | **`search_semantic` only** — e.g. `code`, `doc` |

## Pipeline observability

- **`get_context_capsule`** → `pipeline`: `bm25_candidates`, `vector_candidates`, `hybrid_after_fuse`
- **`retrieve`** → `stats` with hybrid counts and `code_retrieve_ms`, `docs_retrieve_ms`, etc.

## Documentation (Context7-style)

```
search_docs(query="useState hook", limit=5)
fetch_doc(name="React", type="markdown", url="https://...", version="18")
list_doc_sources()
update_doc_source(id=1)
remove_doc_source(id=1)
```

Tracked sources re-fetch when older than **7 days** (daily background check). Types: `markdown`, `html`, `json`.

**No-match signal:** `search_docs` (and `search_semantic` with `doc_type=doc`) drop sections below a relevance floor and always return `no_match` and `below_floor`. `no_match: true` (with a `hint`) means nothing cached is relevant — call `fetch_doc`; do not treat leftover low-ranked sections as answers. The returned `score` is rank fusion (max ≈0.033), not a relevance percentage; hybrid rows also carry `term_coverage` (share of query terms present, floor 0.5) and `vector_similarity` (cosine; a section without lexical support needs ≥0.6, override with `AST_DOCS_MIN_VECTOR_SIMILARITY`).

## Indexing notes for agents

- **`index_files`** starts a file watcher (FSEvents on macOS, fsnotify elsewhere) and queues **embeddings** (priority + background channels). Large repos fill the queue gradually—use **`index_status`** and dashboard embed gauges if the user cares about progress.
- **Directory `index_files` runs as a background job.** If it finishes within ~2s the reply is the usual `{"indexed": n, "status": "completed", ...}`; otherwise it returns at once with `status` `queued`/`running`, a `job_id`, `files_done`, and a `poll` hint. Poll **`index_status(project_path=...)`**: `index_jobs` lists recent jobs (newest first) with `files_done`, `symbols_indexed`, `elapsed_ms`, `status` (`completed`/`failed` + `error`), and `indexing: true` while one is active. A repeat call for the same directory (or a subdirectory of a running job) joins that job (`already_running: true`) instead of indexing twice. Single files stay synchronous.
- **`index_status` → `disk_pressure`** appears only when the data directory's volume is low on space (`low` < 5 GiB: embedding capped at 2 workers; `critical` < 1 GiB: embedding paused). Tell the user to free space; nothing is lost, embedding resumes on its own.
- **Dormant projects.** A project with no activity (a file change, or a tool call that names it) for its retention goes dormant: its index is dropped; notes, memory, handoffs and files stay. Defaults: 14 days, 90 for a pinned project, never for a base clone; a pin or retention on a space folder covers its checkouts. Any tool call on a dormant project wakes it: the call answers at once and ends with `[project_waking] <path> was dormant and is re-indexing in the background …`. Treat search results as partial until **`index_status`** stops returning `waking: true`; saved notes and memory are complete throughout. **`index_status`** → `retention` shows the value, its `source` (`default`, `pinned`, `base_clone`, `space`, `explicit` with `set_by`), `last_activity` and `days_until_dormant`; without `project_path`, `dormancy.dormant_projects` lists what is dormant.
- **`set_project_retention(project_path, retention)`** (extended) keeps a project longer or shorter: `retention` is a number of days, `"never"`, or `"default"` to clear an earlier setting; `project_path` may be a space folder. Pass `actor` (or `session_id`) so the change is attributed. It does not wake a dormant project and is not activity. Set it when you know a space will sit idle but must stay searchable; do not set `never` on throwaway spaces.
- **Plain `.log` / `.txt`** are not indexed unless enabled in dashboard Settings (FTS only, no embeddings).
- **Watcher ignore globs** in Settings skip noisy paths (e.g. `dist/**`, `*.pb.go`).
- **`file_watcher`** events are logged for observability—they are **not** MCP tools and do not appear in the Tool Usage chart.

## Supported languages

Python, JavaScript/JSX, TypeScript/TSX, Go, Bash, Fish, YAML (use `language` filter by extension).

## When MCP is unavailable

Use grep only for exact symbols in known files. For exploration or cross-module intent, ask the user to start ast-mcp (`make run` or `ast-mcp start`) then use MCP.

## Ports

| Service | URL |
|---------|-----|
| MCP | `http://localhost:7821/mcp` |
| Health | `http://localhost:7821/health` |
| Dashboard | `http://localhost:7830` (operators — see [operator/SKILL.md](../operator/SKILL.md)) |

`project_path` must be the **absolute** repository root.
