# Agent Code Research Guidelines

## Goals (ast-context-cache)

Local-first MCP server for AI coding agents. **No cloud, no account** — indexes code with tree-sitter + SQLite, serves token-efficient search over MCP.

| Goal | How |
|------|-----|
| **Minimize tokens** | Hybrid BM25+vector search; `auto`/`skeleton`/`summary` modes; session dedup; `execute_code` scripts; dashboard **Tokens saved** |
| **Precise code context** | Symbol-level AST index, source in results, impact graph, RAG `retrieve` |
| **Fresh index** | `index_files` + fsnotify watcher; bounded embed queue; pin heavy projects |
| **Library docs offline** | `search_docs` / `fetch_doc` cached locally (Context7-style) |
| **Survive host compaction** | **Virtual context** — `store_context` → `ctx_*` stubs → `fetch_context` after compaction (extended write, core read) |
| **Remember prefs / rules** | **Structured memory** — `store_memory` → `mem_*` facts/procedures → `recall_memory` (extended write, core read) |
| **Delegate without re-exploring** | **Subagent handoff** — `handoff` create → `[handoff hof_…]` stub in the subagent prompt → `open_handoff` → `handoff` complete returns a short stub (all core) |

MCP: `http://localhost:7821/mcp` · Dashboard: `http://localhost:7830`

## Running the MCP server

Start the server from this repo with `make run`, or use `ast-mcp start` after `make install`. Register it with your agent hosts with `ast-mcp install --target <host> --yes` (or dashboard Settings → Agent integration) — see [docs/INSTALL.md](docs/INSTALL.md#connect-your-agents). **Optional:** For an external launcher that supervises `ast-mcp` and manages `~/.astcache/tools.json`, see [mcp-local](https://github.com/coma-toast/mcp-local) (its registration delegates to `ast-mcp install`) — agent workflows: [mcp-local/AGENTS.md](https://github.com/coma-toast/mcp-local/blob/main/AGENTS.md).

## Tool tiers (server policy)

The host sets which MCP tools exist via **`AST_MCP_TIER`** (`core` | `extended` | `complete`) and optional **`~/.astcache/tools.json`** per-tool `enabled` / `tier` overrides (`AST_MCP_TOOLS_CONFIG` for path). **`AST_MCP_CODE_MODE=false`** disables `execute_code`. Tier and `tools.json` are read at **ast-mcp startup** only. **Feature flags** (dashboard Settings → Features, or `AST_FEATURE_*` env locks) switch whole features such as handoff on and off **live**, and the server sends `tools/list_changed`. A tool is listed only when its flag, `tools.json`, and the tier all allow it.

Agents see only `tools/list` results—they cannot negotiate tier over MCP. If `index_files` or `execute_code` is missing, ask the user to raise tier or adjust `tools.json` and restart. Full tables and examples: [README.md](README.md#tool-tiers-and-per-tool-overrides), [skills/tools.json.example](skills/tools.json.example).

## Skills / Ready-Made Agent Instructions

### Cursor (discoverable)

Project skills under [`.cursor/skills/`](.cursor/skills/) load when the task matches their description:

| Skill | When it applies |
|-------|-----------------|
| `ast-context-cache-usage` | MCP search, RAG, modes, filters, **virtual context compaction**, **subagent handoff**, **context as a file** |
| `ast-context-cache-install` | Install, MCP config, tool tiers, **virtual context tier requirements** |
| `ast-context-cache-rebuild` | Rebuild or restart ast-mcp after code changes |
| `ast-context-cache-operator` | Embeddings, dashboard settings, logs, **virtual context limits** |

See [skills/README.md](skills/README.md) for syncing from portable sources.

### Other editors (portable)

The `skills/` directory has copy-paste blocks and MCP JSON:

| Skill | Contents |
|-------|----------|
| `skills/agents/SKILL.md` | Installer pointer, manual MCP entries per host, the shared AGENTS.md / CLAUDE.md block |
| `skills/install/SKILL.md` | Install, troubleshoot, **tool tiers for virtual context** |
| `skills/usage/SKILL.md` | Tool selection, RAG, token tips, **virtual context compaction**, **subagent handoff** |
| `skills/operator/SKILL.md` | Embeddings, dashboard, log retention |

Read `skills/<name>/SKILL.md` when not using Cursor project skills.

## Standard agent workflow

Use MCP in this order for unfamiliar code (generate a stable **`session_id`** per conversation):

1. **`index_status`** — `project_path` must be the **absolute** repo root (for WTG worktrees, use the checkout path e.g. `~/spaces/nightly/slapi`, not the main git clone).
2. **`index_files`** — if unindexed (extended tier); starts watcher + embed queue.
3. **`get_project_map`** — `depth=2` (~200 tokens).
4. **`get_context_capsule`** — `mode=auto` (default), `session_id`, `token_budget` (default 4000).
5. **`get_file_context`** — **`mode=skeleton`** (default); use `full` only when implementing.
6. **`search_semantic`** — natural-language / intent; pass `session_id`, `token_budget`.
7. **`get_impact_graph`** — before changing exported symbols.
8. **`retrieve`** — single-shot RAG (code ± docs); `session_id`, filters as needed.

**Virtual context (long threads) — use ast-context-cache, not host-only summarization:** Before host compaction, **`store_context`** (extended) with the same `session_id`; keep **`ctx_*` stubs** in chat (e.g. `[ctx_a1b2c3d4e5f6] auth plan`). After compaction: **`fetch_context`** (refs), **`list_context`**, or **`search_context`** (core). **`flush_context`** when done. See [Virtual context compaction](#virtual-context-compaction) below.

**Structured memory (prefs / rules):** Use **`store_memory`** / **`recall_memory`** / **`forget_memory`** for compact facts and procedures (`mem_*`) — not bulky notes. Prefer **`recall_memory`** over **`fetch_context`** when you need preferences or rules. Optional: `retrieve(..., include_memory=true)`. See [Structured memory](#structured-memory-facts--procedures) below.

**Subagent handoff (delegation):** If your prompt contains **`[handoff hof_…]`**, call **`open_handoff`** before any search and use the child `session_id` it returns. To delegate, **`handoff`** `action=create` (brief, pointers) and paste the returned stub into the subagent prompt; the child ends with `handoff` `action=complete` and outputs the return stub. See [Subagent handoff](#subagent-handoff) below.

**Context as a file (CLM):** When managing virtual context across turns, treat notes as **mutable files**: use **`edit_context`** to append, replace, delete, rewrite, or revert text in place while keeping the same `ctx_*` ref. Only re-store when necessary. Avoid compaction — let edits shrink the note and report `tokens_reclaimed`. See [Virtual context compaction](#virtual-context-compaction) and [`docs/context-edit.md`](docs/context-edit.md).

**Defaults:** `get_context_capsule` → `auto`; `get_file_context` → **`skeleton`**; `search_semantic` → `skeleton`. Do not read whole source files when MCP can return structured symbols.

**Output format (the four code tools):** `get_context_capsule`, `search_semantic`, `get_file_context` and `retrieve` take **`output`**: `text` (default with `feature_text_format`: a summary line, then a `### <file>:<start>-<end> <kind> <name> (<mode>)` heading and a fenced block per symbol), `json` (the structured body, results first; needed for `execute_code`), or `locations` (one `file:lines kind name score` line per hit). Timings, pipeline counts and cache stats are in the result's `_meta["ast-context-cache/stats"]`; pass **`debug=true`** to keep them in the body. A result over `result_offload_threshold` tokens (default 2000) comes back as a head plus an offload stub `[ctx_… <tool> <target>, <N> tok — head shown, fetch_context for all]`; `fetch_context` returns the rest, and **`offload=false`** returns it whole. `retrieve` keeps chunk content out of `chunks` unless **`include_chunks=true`** (the assembled `context` carries it). Stub grammars: [`docs/stubs.md`](docs/stubs.md).

**Operators** (embeddings, dashboard, log retention): [skills/operator/SKILL.md](skills/operator/SKILL.md) — dashboard http://localhost:7830 (embed queue gauge; tool performance with CPU/latency).

## MCP Server Tools (Preferred)

When working with codebases that have an MCP server available, **always prefer MCP tools** over direct grep/read/glob:

- **get_context_capsule** - Search code with token-efficient modes (auto, skeleton, summary)
- **search_semantic** - Natural language search: "function that handles auth"
- **get_file_context** - Get all symbols in a specific file (use instead of reading files)
- **get_impact_graph** - See all files depending on a symbol before making changes
- **retrieve** - RAG-style retrieval combining code + docs into formatted context
- **search_docs** - Search cached library/framework documentation
- **cache_summary** - Cache your own summaries for future queries
- **handoff** / **open_handoff** / **scratchpad** - Delegate to subagents with a snapshot instead of re-exploring
- **edit_context** - Manage virtual context in-place (append/replace/delete/rewrite/revert) without losing `ctx_*` refs

### All Tools

#### Core

| Tool | Description |
|------|-------------|
| `get_context_capsule` | BM25+vector hybrid search. Modes: `full`, `skeleton`, `summary`, `auto`. |
| `search_semantic` | Semantic search by meaning using vector embeddings. Optional `doc_type` (e.g. `code`, `doc`). |
| `get_file_context` | All symbols in a file; **default `skeleton`**. Use instead of reading files; pass `session_id`, `token_budget`. |
| `get_project_map` | Project structure overview (depth 1=dirs, 2=files, 3=symbols). |
| `get_impact_graph` | Blast radius of a symbol -- files that import or depend on it. |
| `diff_impact` | Blast radius of a branch (`base_ref`...`head_ref`) or of a GitHub PR by number (`pr`, no checkout needed). |
| `check_symbol_exists` | Is this name actually declared anywhere? Returns every file and line that declares it. |
| `check_deletion_safety` | Symbols a change removes, split into still-referenced (unsafe) and no remaining callers (safe). |
| `index_status` | Check if a project is indexed. Returns file/symbol counts, plus `retention` (days or never, its source, last activity, `days_until_dormant`) and `waking` for a project; without `project_path`, `dormancy` lists dormant projects. |
| `search_docs` | Search locally cached documentation (FTS). Try before WebFetch for library/framework docs. |
| `list_doc_sources` | List all tracked documentation sources (read-only). |
| `retrieve` | RAG-style retrieval: hybrid search + reranking + context assembly (code + docs). `format` assembles the context as `markdown`, `xml` or `json`; `output` picks the response format; optional `include_memory`, `include_chunks`. |
| `fetch_context` | Retrieve offloaded virtual context by `ctx_*` ref(s). |
| `list_context` | List stored virtual context refs for a session (metadata only). |
| `search_context` | Find stored virtual context by keyword/meaning. |
| `recall_memory` | Compact structured facts/procedures (`mem_*`); prefer over `fetch_context` for prefs/rules. |
| `handoff` | Delegate and fan in. Actions `create` (parent: snapshot → `hof_` ref + prompt stub), `complete` (child: store result → return stub), `collect`, `list`, `status`, `flush`. |
| `open_handoff` | Child entry point: if your prompt contains `[handoff hof_…]`, call it before any search. Actions `open`, `expand`, `resume`. |
| `scratchpad` | Shared notes for a handoff tree. Actions `post`, `read`, `retract`, `claim`, `release`; claims are advisory. |

#### Extended

| Tool | Description |
|------|-------------|
| `index_files` | Index a file or directory. Starts a file watcher for incremental re-indexing. Plain `.log` is not indexed unless enabled in dashboard settings; watcher ignore globs apply to paths that would otherwise be indexed as code. |
| `cache_summary` | Store a summary for a file/symbol for cheap future lookups. |
| `set_project_retention` | Set how long a project (or every checkout of a space folder) may go without activity before it goes dormant: days, `never`, or `default`. Recorded with actor and time; does not wake a dormant project. |
| `store_context` | Offload arbitrary conversation/code notes before compaction; returns stable `ctx_*` refs. Supports `kind=kv_repair` and `extract_memory`. |
| `edit_context` | Edit a stored note **in place**, keeping its `ctx_*` ref: `append`, `replace`, `delete`, `rewrite`, `revert`. Context-as-a-file; every edit is reversible — see [docs/context-edit.md](docs/context-edit.md). |
| `define_context_fn` / `apply_context_fn` | Register and re-invoke a **named reusable transform** across notes or a whole session. Off by default (`feature_context_fn`) — see [docs/context-fn.md](docs/context-fn.md). |
| `flush_context` | Delete stored virtual context (session, refs, or all). |
| `store_memory` | Structured memory (`fact`, `procedure`, `preference`, `event`, `config_change`, `discovery`) → `mem_*` refs (auto-supersedes matching fact/preference/config_change; secret-redacted; `session_id` optional for `project`/`global`). |
| `forget_memory` | Invalidate structured memory (refs, subject+predicate, or all). |
| `report_kv_repair_event` | Report KV cache miss/quality signal before/after `fetch_context` (observability). |
| `analyze_dead_code` | Find unused functions, classes, and imports. |
| `analyze_complexity` | Calculate cyclomatic complexity to find hard-to-maintain code. |
| `fetch_doc` | Fetch a documentation URL, store it in the local cache, and return entries (prefer over WebFetch). |
| `add_doc_source` | Track a documentation URL for async background caching (markdown, html, webpage, json). |
| `remove_doc_source` | Remove a tracked documentation source. |
| `update_doc_source` | Manually refresh a documentation source. |

#### Complete

| Tool | Description |
|------|-------------|
| `execute_code` | Run JS in a sandbox against search JSON (`data`). Optional `script_id`; response includes `tokens_saved`. |

### Code-mode scripts

Search responses may include **`code_script_hints`** (core tier): in the body with `output=json`, in `_meta.hints` with text or locations output. Running scripts needs **complete** tier + **`AST_MCP_CODE_MODE`**.

1. Search with `get_context_capsule`, `search_semantic`, or `retrieve`, with **`output=json`** (scripts read the JSON results).
2. If `code_script_hints[]` is non-empty → use top `script_id`.
3. `execute_code(script_id=..., data=<results JSON string>, project_path=...)`.
4. Use **`result` only** — do not re-ingest full search JSON into chat.
5. Check `tokens_saved`; dashboard **Tokens saved** includes `execute_code`.

Repo scripts: `{project}/scripts/code-mode/`. Manifest: [scripts/code-mode/README.md](scripts/code-mode/README.md).

### Mode Selection

| Mode | Use Case | Token Savings |
|------|----------|---------------|
| `auto` | **`get_context_capsule` default** — full for top hits, skeleton for rest | ~80% |
| `skeleton` | **`get_file_context` / `search_semantic` default** — exploration | ~90% |
| `summary` | High-level overviews (requires cache_summary first) | ~94% |
| `full` | Only when you need complete implementation details | 0% |

### Best Practices

1. **Use session_id** - On `get_context_capsule`, `search_semantic`, `retrieve`, and `get_file_context` to skip symbols already returned
2. **Set token_budget** - Default 4000, adjust based on need
3. **Use get_project_map first** - ~200 tokens for full project overview
4. **Use get_file_context over read** - Default **`skeleton`**; only use `full` when editing implementation
5. **Cache summaries** - Call cache_summary after understanding key files
6. **Use search_docs** - For library/framework documentation; use **`fetch_doc`** (not WebFetch) when the cache misses
7. **Optional filters** - On `get_context_capsule`, `search_semantic`, and `retrieve`, pass `path_prefix`, `language`, `kinds` / `kind`, and on `search_semantic` optional `doc_type` to narrow results
8. **Supported languages** - Python, JavaScript/JSX, TypeScript/TSX, Go, Bash, Fish, YAML (see README for full list)
9. **Pipeline stats** - `get_context_capsule` returns `pipeline` counts; `retrieve` stats include hybrid-stage counts and timings (see README / CLAUDE.md)
10. **Dormant projects** - A project with no activity (file change or tool call) for its retention (14 days; 90 pinned; never for base clones) goes dormant: only its index is dropped, and notes, memory and handoffs stay. A tool call wakes it; the response then ends with a `[project_waking]` notice and results are partial until `index_status` stops reporting `waking`. Use `set_project_retention` to keep a project longer. See [docs/spaces-indexing.md](docs/spaces-indexing.md#dormant-projects-and-retention) and [GLOSSARY.md](GLOSSARY.md)
11. **Indexing load** - Embeddings go through a bounded **queue** with workers (dashboard: embed queue / active). **Pin** heavy projects in Settings for priority embedding, no idle watcher stop, and warmer vector unload behavior

### Virtual context compaction

Host editors drop bulky chat history when the context window fills. Virtual context keeps that material on disk with stable refs so agents can recover it without re-pasting megabytes into chat.

| Tool | Tier | Role |
|------|------|------|
| `store_context` | extended | Offload text → `ctx_*` ref + quota stats |
| `fetch_context` | core | Recover by ref(s); primary post-compaction path |
| `list_context` | core | List refs/labels for a session (no full content) |
| `search_context` | core | Keyword + hybrid search when refs lost from chat |
| `flush_context` | extended | Delete notes; free quota; stubs become invalid |

**Why:** Preserve reasoning, plans, long diffs, and summaries across compaction without burning context window on repeat content.

**When to store:** Long analysis you will reference later; before compaction warnings; when the thread is getting large. Pass the same **`session_id`** as `get_context_capsule` / `retrieve`.

**When to fetch vs search:** Use **`fetch_context`** when chat still has `ctx_*` stubs. Use **`list_context`** to discover refs. Use **`search_context`** when stubs were summarized away.

**When to flush:** Conversation finished; `context_limit_exceeded` errors; user asks to clear stored notes. Operators can also flush all via dashboard Settings.

**Parameters:**

```
store_context(content, session_id, label?, project_path?, tags?)
fetch_context(refs, session_id?)     # session_id enforces ownership
list_context(session_id, project_path?, limit?)
search_context(query, session_id?, project_path?, limit?)
flush_context(session_id? | refs? | all=true, project_path?)
```

**Limits (defaults):** 50 notes / 32k tokens per session; 500 notes / 200k tokens global. Policy `reject` or `lru_session` for session caps (global always rejects). Configure in dashboard **Settings → Virtual context** or env `AST_CONTEXT_MAX_*`.

**Metrics (separate from code Tokens saved):**

| Event | Tracked as |
|-------|------------|
| `store_context` | `virtual_tokens_stored` (not counted in dashboard **Tokens saved**) |
| `fetch_context` / `search_context` | `virtual_tokens_returned`; query log `tokens_used` |
| `flush_context` | freed tokens in flush stats |

Dashboard **Virtual context** card: active inventory, 30d stored vs accessed, utilization %, orphan notes (stored but never fetched), flushed tokens. API: `GET http://localhost:7830/api/context-stats`.

**Chat pattern:** After store, write `[ctx_…] label` in the thread instead of the full content. After compaction, fetch by ref.

**Handoffs and compaction:** handoff snapshots and child results belong to the handoff tree, so `flush_context` on the parent does not delete them. If compaction loses a `hof_` ref, `handoff(action="list", session_id=...)` recovers it.

### Context as a file (CLM) — **avoid compaction at all costs**

Virtual context is normally write-once: `store_context` creates a new note with a fresh `ctx_*` ref. Every edit used to mean re-store, which mints a new ref and debits quota again. Now use **`edit_context`** to mutate the note in place while keeping the same ref.

Treat context as a mutable file across turns:

| Action | When to use |
|--------|-------------|
| `append` | Add new info (score list, budget counter) to an existing block |
| `replace` | Rewrite text with regex or line range; shrink stale sections |
| `delete` | Drop irrelevant rows/dead ends without touching the rest |
| `rewrite` | Replace the entire note when structure changes |
| `revert` | Undo a bad edit; revisions only increase so undo-undo is safe |

Guardrails:

- **Revisions:** every edit stores the prior body in `context_note_revisions` (bounded at 10 by default) and bumps `revision`. Use `edit_context(action="revert", ref=..., to_revision=N)` to restore.
- **`expect_revision`:** notes can be shared across a handoff tree; pass the revision you read to fail with `revision_conflict` instead of clobbering.
- **Quotas:** edits are charged against the same caps as store (`single_note_tokens`, `session_tokens`, `global_tokens`), so growth is bounded by delta.
- **Search & vectors:** edits reindex FTS explicitly and swap vectors (old deleted before new inserted).

Every edit reports **`tokens_before`**, **`tokens_after`**, and **`tokens_reclaimed`** — that number is the point of a compaction loop, since it tells you if shrinking paid for itself.

**Do not compact unless necessary.** If chat still has `ctx_*` stubs and you need to update content, edit in place rather than re-store. Only flush or re-store when refs are lost or structure changed beyond editing.

See [`docs/context-edit.md`](docs/context-edit.md) for full details and examples.

### Subagent handoff

A subagent normally starts empty, re-runs the parent's searches, and returns a long report. A handoff passes it a snapshot of what the parent explored and returns a ref plus a capped summary. Full guide: [docs/handoff.md](docs/handoff.md).

| Tool | Tier | Role |
|------|------|------|
| `handoff` | core | `create` (parent), `complete` (child), `collect` / `list` / `status` / `flush` (fan-in and recovery) |
| `open_handoff` | core | `open` (child, first call), `expand` (pointer source, notes, memory, trail, manifest), `resume` |
| `scratchpad` | core | `post` findings / dead ends, `read` since a cursor, `retract`, `claim` / `release` (advisory, FIFO) |

```
# parent
handoff(action="create", session_id="parent", project_path="/abs/repo", brief="…", label="…",
        pointers=[{"key": "internal/x/file.go", "note": "start here"}], mode="fresh")
→ stub "[handoff hof_…] <label> — call open_handoff first"  → paste into the subagent prompt

# child
open_handoff(handoff="hof_…", project_path="/abs/repo")          → session_id (use it everywhere), digest
open_handoff(action="expand", handoff="hof_…", session_id="<child>", section="pointer", items=[1], mode="auto")
handoff(action="complete", session_id="<child>", content="<full result>", status="done", summary="…")
→ stub "[result ctx_… for hof_…] done — <summary>"  → output as the final message

# parent, after compaction lost the ref
handoff(action="list", session_id="parent")  then  handoff(action="collect", session_id="parent")
```

- **Fork vs fresh:** `mode="fork"` only when the host spawned a fork that inherited your window (and prompt cache); it seeds the child's dedup with your explored symbols. Otherwise use the default `fresh`.
- **Fan-out:** give one stub to up to 16 agents; each `open` mints its own child session. Siblings share findings and dead ends through `scratchpad`, see each other's searches (`sibling_trail_match`), and claim files before editing. **Claims are advisory**; nothing blocks edits.
- **Annotations:** `parent_trail_match` (the parent already ran this search), `parent_explored: true` (fresh child, symbol already returned to the parent), `[claims_granted]` notice.
- **Limits:** depth 3, 16 children per handoff, 64k tokens / 300 entries per tree, summary 300 tokens, trees expire 7 days after last access (settings `handoff_*`, env `AST_HANDOFF_*`).
- **Errors** carry stable codes: `handoff_not_found`, `handoff_expired`, `handoff_depth_exceeded`, `handoff_children_exceeded`, `handoff_tree_limit_exceeded`, `claim_deadlock_risk`, `feature_disabled`.
- **Never put credentials in a brief or scratchpad post**: anyone holding the ref can read the tree.

### Structured memory (Knowledge Base)

**Virtual context** (`ctx_*`) = bulky notes/plans/diffs. **Structured memory** (`mem_*`) = compact facts, rules, preferences, events, config changes, and discoveries — much smaller than `store_context`.

| Tool | Tier | Role |
|------|------|------|
| `store_memory` | extended | Save `fact`, `procedure`, `preference`, `event`, `config_change`, or `discovery`; scope: `session` / `project` / `global` (`session_id` optional for `project`/`global`); optional `body` (max 16 KB Markdown), `tags`, `actor`, `category`, `severity`, `target`/`before_value`/`after_value`/`reason`, `occurred_at`; redacts secrets with `warnings`/`redacted_fields` |
| `recall_memory` | core | Tier-1 compact lines within `token_budget` (default 800, cap 2000), or Tier-2 full bodies/diffs via `expand=true` or `refs` (cap 8000); supports `query`, `since`/`until`, `tags`, `actor`, `verified_only`, `as_of` |
| `forget_memory` | extended | Invalidate by `refs` (array or comma list; scope read from each ref; `not_found` lists unknown refs), `subject`+`predicate`, or `all=true` |

**When to use:** user/project preferences, coding conventions, procedural rules, incidents/events, config changes, and discoveries — not unbounded transcripts (keep `body` ≤ 16 KB or offload to `store_context` + `source_ref`). Facts and preferences auto-invalidate prior matching `subject`+`predicate` in scope; `config_change` auto-invalidates prior matching `target` in scope. `store_context(..., extract_memory=true)` and handoff completion promote `FACT:`, `RULE:`, `PREFERENCE:`, `EVENT:`, `CONFIG_CHANGE:`, and `DISCOVERY:` lines.

**Environment gotchas:** when you hit a non-obvious quirk of a project — "this app's login form matches by internal user id, not display name", a fixture that must be seeded first, a flag that silently no-ops — `store_memory` it with `scope=project` (no `session_id` needed) right then, so the next session recalls it instead of rediscovering it. Open any task on a project with `recall_memory(project_path=…)` before reading code. Project memories key on the repo, not the checkout: one stored in a WTG worktree comes back in a sibling worktree on a different branch (pass `repo_siblings=false` to limit recall to the one checkout).

**RAG integration:** `retrieve(..., include_memory=true)` prepends compact memory (~20% of `token_budget`), retrieving relevant `global` and `project` entries even without `session_id`.

**KV repair:** For quantized KV miss/quality signals, call **`report_kv_repair_event`** (extended) before/after `fetch_context` on a `kind=kv_repair` archive. See [skills/usage/SKILL.md](skills/usage/SKILL.md).

### Token savings tracking

Savings are measured vs **full source** for symbols actually returned:

`tokens_saved = max(0, symbol_baseline − tokens_returned) + dedup_skips`

| Tools that increment dashboard **Tokens saved** | Tools that do not |
|-------------------------------------------------|-------------------|
| `get_context_capsule`, `get_file_context`, `search_semantic`, `retrieve`, `execute_code` | `fetch_doc`, `search_docs`, `index_*`, `get_project_map`, `get_impact_graph`, `store_context`, `store_memory`, … |

- Responses include **`tokens_saved`**, **`tokens_used`**, **`symbol_baseline_tokens`**, optional **`dedup_tokens_saved`**
- **`mode=full`** → ~0 savings; use **`auto`** / **`skeleton`** for real reductions
- Pass **`session_id`** on all four context tools for dedup credit
- Dashboard **Tokens saved** = compression + dedup from search/read tools only, never virtual context or memory writes
- Dashboard sublabel on **Tokens saved** shows 30d total, **avg/day**, **dedup**, and **vs files**

### Documentation Tools

Track and search external documentation (similar to Context7):

```
search_docs(query="useState hook", limit=5)
fetch_doc(name="React", type="markdown", url="https://...", version="18")
add_doc_source(name="React", type="markdown", url="https://...", version="18")  # async track only
list_doc_sources()
update_doc_source(id=1)
remove_doc_source(id=1)
```

**Workflow:** `search_docs` first → on miss, **`fetch_doc`** (registers + fetches in one call). Do not use WebFetch for library docs when MCP is available.

Tracked sources re-fetch automatically when older than **7 days** (daily background check). Use `update_doc_source` or `fetch_doc` with `force_refresh=true` to refresh sooner. Types: `markdown`, `html`, `webpage` (JS-rendered via Playwright Firefox), `json`. On `fetch_doc`, pass `render_js=true` to store as `webpage`.

## When MCP Not Available

Use grep/ast_grep only when:
- You know exactly what to search (single keyword)
- Known file location
- MCP server is not running

Avoid:
- Multi-angle searches (use MCP search_semantic instead)
- Cross-module pattern discovery
- Unfamiliar codebase exploration

## Slide / `slidehq` workspaces

When researching or changing code in Slide repositories (for example `common`, `sandbox`, `box`, `cloud`, `agent`), **prefer shared logic and patterns from [`github.com/slidehq/common`](https://github.com/slidehq/common)** over inventing new abstractions in a single repo. Check common for existing utilities, errors, task patterns, retries, and logging before adding parallel implementations elsewhere.

<!-- dragonfly:ngram-conventions:begin -->
## N-gram & Speculative Decoding Conventions

Write new code using this repository's canonical vocabulary so Dragonfly Engine's dynamic 3..8-gram lookahead stays hot:

- Keep local parameter, variable, and helper names consistent with `.ngram-opt.toml` canonical spellings.
- Canonical naming & casing forms:
  - `ftsCount` (prefer over ftsCnt)
  - `idxPath` (prefer over indexPath)
  - `ctxPath` (prefer over contextPath)
  - `newVal` (prefer over newValue)
  - `rawTok` (prefer over rawToken)
- Highest-impact N-gram clusters:
  - `value` (synonym_local, +17 simulated decode steps)
  - `ftsCount` (naming_drift, +11 simulated decode steps)
  - `idxPath` (naming_drift, +8 simulated decode steps)
  - `ctxPath` (naming_drift, +7 simulated decode steps)
  - `cfg` (synonym_local, +6 simulated decode steps)
  - `newVal` (naming_drift, +2 simulated decode steps)
  - `rawTok` (naming_drift, +2 simulated decode steps)
  - `idx` (synonym_local, +1 simulated decode steps)
<!-- dragonfly:ngram-conventions:end -->
