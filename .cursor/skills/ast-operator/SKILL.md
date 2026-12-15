---
name: ast-context-cache-operator
description: Use when operating the ast-mcp server — embedding backends, dashboard settings, feature flags, handoff limits, log indexing and retention, watcher ignores, virtual context limits.
---

## When to Use

When configuring or operating the ast-mcp server (not day-to-day MCP search). Use when the user asks about:
- Embedding backends (ONNX, Ollama, HTTP, OpenAI/LiteLLM)
- Dashboard UI (port 7830)
- Virtual context limits, flush, or metrics
- Log file indexing or retention
- Watcher ignore globs, pause/start/delete watchers
- Health checks or server restart after config changes

For MCP search workflows, point agents to [usage/SKILL.md](../ast-usage/SKILL.md).

## Embedding backends

Vectors must stay **768-dimensional** L2-normalized to match the index. Changing model or dimension requires re-index or clearing vectors.

- `onnx` (default) — local; `make setup` downloads model + tokenizer (`MODEL_DIR`). Needs ONNX Runtime 1.25+: `ast-mcp install --yes` installs 1.31.0 under `~/.astcache/lib/`, or Settings → Embedding → **Install ONNX Runtime** (then **Restart now**). When it can't load, `/health` has `aux_available: false` with `aux_unavailable_reason`, and the aux controls are hidden
- `ollama` — Ollama with 768-d model, e.g. `nomic-embed-text` (`OLLAMA_HOST`, `OLLAMA_EMBED_MODEL`)
- `http` — custom `POST` JSON embed service (`EMBED_HTTP_URL`, `EMBED_HTTP_BEARER`)
- `openai` / `litellm` — OpenAI-compatible `POST /v1/embeddings` (`EMBED_OPENAI_BASE_URL`, `EMBED_OPENAI_MODEL`, `EMBED_OPENAI_API_KEY`, `EMBED_OPENAI_DIMENSIONS`)
- `docker` — [Docker Model Runner](https://docs.docker.com/ai/model-runner/) on port **12434** (`EMBED_DOCKER_URL`, `EMBED_DOCKER_MODEL`, `EMBED_DOCKER_DIMENSIONS`)

**Process env** must export these vars for whatever starts `ast-mcp`. **Dashboard → Settings** saves the same keys to `~/.astcache/usage.db`; **non-empty env always overrides** SQLite. **Restart ast-mcp** after changing embedding settings. Confirm via `GET http://localhost:7821/health` and `GET /embed/health`.

Canonical reference: [`docs/embedding-backends.md`](../../../docs/embedding-backends.md).

## Dashboard (http://localhost:7830/dashboard/)

Open after `make run` or `ast-mcp dash`. The UI is a **React + MUI** SPA embedded at `/dashboard/` (root `/` redirects). Updates use **WebSocket `/ws`** (`refresh` panel events + MCP toasts), not SSE or HTMX partials.

**Dev:** `make ui-dev` (Vite on :5173, proxies API/WS) while ast-mcp runs on :7830.

### Header

| Element | Meaning |
|---------|---------|
| Health bar | Embedder state, queue depth, throughput, cache hit %, heap, uptime, version |
| Project filter | Filters stats, index health, memory, recent, and charts to one repo |

### Sidebar tabs

| Tab | What it shows |
|-----|----------------|
| **Overview** | Query activity, weekly digest, feature coverage, virtual context summary, index & runtime (embed queue, corpus, watchers) |
| **Memory** | Virtual context stats, doc sources (add/refresh/delete, **Add starter doc pack**) |
| **Activity** | Time series (daily/hourly, queries vs tokens saved) |
| **Analytics** | Tool performance table, symbol/language/import charts |
| **Recent** | MCP tool calls vs indexing activity (accessible error expand) |
| **Settings** | Performance, virtual context, embedding backend, watcher, retention, **storage (move data directory, prune, drive/SSD health)**, **projects (link/unlink subprojects)**, feature flags (**Features**: live toggles, env-locked flags read-only), agent integration (installer preview / apply / backups), MCP tier (read-only) |

### Settings (operators)

- **Link subproject** — container parent + child picker (`POST /api/project-links`); auto-link still runs on index
- **Pin project** — priority embedding queue, watchers stay warm longer
- **Virtual context** — limits + **Flush all**; per-session flush via API `POST /api/flush-context` with `session_id`
- **Watcher ignore globs** — JSON array
- **Embedding backend** — persisted to SQLite; env overrides on restart
- **MCP tier** — read-only card (`AST_MCP_TIER`, and the `tools.json` path the server loads: `AST_MCP_TOOLS_CONFIG` or `~/.astcache/tools.json`)
- **Features** — feature flags (`feature_handoff`, `feature_handoff_scratchpad`, `feature_handoff_claims`, `feature_handoff_live_trail`, `feature_handoff_hooks`, `feature_shared_query_cache`); toggles apply live and send `tools/list_changed`. A non-empty `AST_FEATURE_*` env value locks a flag. API: `GET`/`POST /api/dashboard/flags`
- **Handoff limits** — settings `handoff_ttl_days`, `handoff_summary_max_tokens`, `handoff_child_inactive_minutes`, `handoff_tree_max_tokens`, `handoff_tree_max_entries`, `handoff_max_depth`, `handoff_max_children`, `handoff_open_budget_tokens` (env `AST_HANDOFF_*`); see [docs/handoff.md](../../../docs/handoff.md#settings-and-limits)
- **Agent integration** — installer for 7 hosts with preview diff, apply, backups and restore (same engine as `ast-mcp install`; see [install/SKILL.md](../ast-install/SKILL.md))

### Dormant projects (operators)

Settings → **Dormant projects**. A project with no activity for its retention goes dormant: its index is dropped; notes, memory and handoffs stay; a tool call wakes it. Full reference: [docs/spaces-indexing.md](../../../docs/spaces-indexing.md#dormant-projects-and-retention).

- **Report first.** Dormancy is off on a new or upgraded instance. The sweep (startup, then daily) only lists what would go dormant: read the report in the section, in the log (`Project would go dormant`), or with `ast-mcp retention sweep`. Turn on **Make idle projects dormant** (`dormancy_enabled`, `AST_DORMANCY_ENABLED`) when the list looks right. The switch is per instance.
- **Defaults:** 14 days unpinned, 90 pinned, never for base clones (`retention_default`, `retention_pinned`, `retention_base_clone`). Per-project overrides: the table in the section, `ast-mcp retention set <dir> <days|never|default>`, or the `set_project_retention` MCP tool (agents; recorded with actor and time).
- **Base clones** are recognised from git (the main worktree of a repository, outside any space folder). Add `base_clone_roots` only for layouts that rule misses.
- **Disk:** going dormant frees pages inside `index.db`; run **Prune** afterwards to shrink the file.
- **Missing folders** (the 5-minute sweep, Prune, Spaces Refresh) lose only their index too. **Delete project and its notes, memory and handoffs** is the one full delete.

### Storage (operators)

Settings → Storage covers moving the data directory to another disk (e.g. a USB drive), reclaiming space, and disk health.

- **Move data directory** — `POST /api/data-dir/move` (picker, not free text) copies `index.db`, `context.db`, `usage.db` to a new location via SQLite `VACUUM INTO`, live while ast-mcp keeps serving traffic. Old files at the current location are never modified or removed. The new location takes effect on the next `ast-mcp restart`. Each copy is written to `<file>.move-tmp` and renamed into place only after all three copies succeeded, so a failed or interrupted move leaves the target as it was. The move first checks that the target volume has room for the copies. `GET /api/data-dir/status` reports progress and, per file, whether it was:
  - copied normally (nothing was at the target),
  - **recreated** fresh and empty — the source file was missing or its pool wasn't open (e.g. the WAL-maintenance quiesce couldn't reopen it because the backing drive was unreachable); the dashboard flags which project(s) will need re-indexing,
  - **kept** as-is — a database existed at the target and there was nothing to copy from the current location (same missing-source case), so it was adopted,
  - **refreshed** — a database existed at the target and was shown to be an older copy of the current one, so it was overwritten with current data, or
  - **replaced** — a database existed at the target, could not be shown to be an older copy, and the caller chose to replace it; the old file was renamed to `<file>.replaced-<YYYYMMDD-HHMMSS>` next to it (path in `replaced[].path`) before the copy went in.
- **Move: existing data at the target** — a target database counts as an older copy only when one of two checks holds; anything else stops the move before a single file is copied:
  - *Move record*: every move writes `.astcache-move.json` in both directories. If the target file is unchanged since an earlier move from the current directory copied it (same size, time and hash, no pending write-ahead log), it is an older copy. This is how re-running a move to the same place works, at any file size. Files up to 256 MiB are additionally required to share at least one row key with the current database, a backstop for a current database that was started fresh since.
  - *Row for row*: with no usable record, files up to 256 MiB are compared directly. The target is an older copy only if every one of its rows exists identically in the current database and its schema is not newer. A row found only at the target makes it a conflict, because a row deleted here since and a row written there separately look the same.
  - When the move stops, status has `needs_decision: true` and `conflicts[]` (`file`, `reason`, `details`, `target_bytes`, `target_modified`, `rebuildable` — true for `index.db`, which re-indexing can recreate). Send the move again with `"on_conflict": "replace"` to back up and replace, or `"on_conflict": "cancel"` to drop it. `on_conflict` defaults to `"ask"`; nothing is replaced unless a caller says so. Expect to be asked once for copies made by a version without move records.
  - Writes made after the copy and before the restart stay at the old location. Restart soon after a move; if that is not possible, run the same move again right before restarting, which refreshes the copy without asking.
- **Prune** — `POST /api/prune` sweeps projects whose directory no longer exists, removes orphaned code vectors, prunes query history past retention, then runs `VACUUM` on all three databases so freed space actually shrinks the files (needs roughly as much free disk as the current DB size; fails as a plain disk-full error on a near-full volume). `GET /api/prune/status` reports size before/after, projects swept, orphan vectors removed, and queries pruned.
- **Index removals** — `GET /api/removals` lists every index removal: `active` (queued or running, with `phase`, `rows_removed` of `rows_total`, `queue_position`, and `batch_index` of `batch_size` for a sweep) and `recent` (the last 50, kept across restarts, with `reason`, `rows_removed`, `bytes_freed`, `duration_ms`, `error`). `POST /api/delete` and `POST /api/delete-watcher` return at once with `status: queued` and a `removal_id`; poll `/api/removals` for the outcome. The same response carries `reclaimable_bytes` (free space inside `index.db`), `index_bytes` and `last_compaction` (`before_bytes`, `after_bytes`, `error`, `retry_at`); a removal that compacted carries its own `compaction`. A failed VACUUM is logged as `VACUUM failed` with the database and error, and retried after 1, 5, 15, 30 and 60 minutes.
- **Drive/SSD health** — internal SSD and external/USB drive status (model, protocol, capacity/free space, SMART status, wear/spare percentage, data written, temperature) shown alongside the storage stats; falls back to `smartctl` (if installed) when `diskutil`'s own SMART verdict is incomplete, without letting a weaker `smartctl` result override a stronger `diskutil` one.

### Helping users interpret gauges

- **Tokens saved (today)** — sums `tokens_saved` from **`get_context_capsule`**, **`get_file_context`**, **`search_semantic`**, **`retrieve`**, and **`execute_code`** only (compression + dedup). **`fetch_doc` / `search_docs` / `index_*`** and virtual context / memory writes (**`store_context`**, **`store_memory`**) do not contribute; **0 today** with heavy doc activity is expected. Sublabel shows 30d total, **avg/day**, dedup, and vs-files. **`mode=full`** calls save ~nothing.
- **Virtual context card** — separate from Tokens saved. **Active inventory** = notes still on disk; **30d stored** = `store_context` volume; **30d accessed** = `fetch_context` + `search_context`; **utilization** = accessed/stored; **orphans** = never fetched. **`GET /api/context-stats`** returns JSON for the same rollup (includes nested **`kv_repair`**). **`POST /api/flush-context`** with `{"all":true}` or `{"session_id":"..."}` (also in Settings).
- **KV repair card** (Memory tab) — golden text archives for quantized KV recovery. **Archives active** = notes with `kind=kv_repair` or tag `kv_repair`; **30d repairs** = `fetch_context` with `repair_reason`; sublabel splits **miss / quality / manual** from `report_kv_repair_event` + repair fetches; **utilization** = repairs / archives stored; **orphans** = archives never fetched for repair. **`GET /api/kv-repair-stats`** (`?project_id=` optional) returns the rollup JSON.
- **Feature coverage card** (Overview) — of the sessions with at least one agent tool call in the window (default 7 days, `file_watcher` rows excluded), the share that used each feature at least once: code search, impact, virtual context, memory, docs, code mode, handoff, context functions, analysis, indexing. The grouping is `internal/coverage` (`coverage.Features`), the one source for the card, the digest and `/metrics`. The highlighted **search-less sessions** count is sessions that never called a search tool (`get_context_capsule`, `search_semantic`, `retrieve`, `get_file_context`, `get_project_map`, `check_symbol_exists`); it turns orange at 50% or more. Chips show the week-over-week change in points from the weekly digest. **Without session_id** counts hourly buckets for calls made without a `session_id`, so many of them mean agents are not passing one and coverage is understated. **Unmapped tools** lists tools missing from `coverage.Features`. Follows the project filter. API: **`GET /api/dashboard/feature-coverage`** (`?project_id=`, `?days=` up to 90); the weekly digest (`GET /api/dashboard/weekly-digest`) carries the same per-feature % with the previous week's under `Coverage`.
  - **Reading low coverage:** a high search-less share with docs/memory/handoff traffic means agents load the MCP server but explore with grep and whole-file reads; check that their rules carry the usage protocol (`ast-mcp install --component rules`). Low virtual context or memory on long sessions means plans are lost to host compaction. Low impact means exported symbols change without a blast-radius check. A feature at 0% across many sessions is usually not exposed at the host's tier or is behind a flag, not unused by choice.
- **Embed queue ring** — fill vs combined capacity (priority + background limits, 128 + 2048 by default; see [Embed queue limits](#embed-queue-limits)). Green → orange → red as backlog grows.
- **Pinned projects** — use when one repo should index faster under load.

MCP coding agents normally use MCP tools only; mention the dashboard when the user asks about indexing progress, embeddings, or server health.

### Embed queue limits

**Settings → Embed queue** sets how many embed jobs each in-memory channel holds. Changes apply live (no restart); the card shows each channel's current depth beside its limit.

| Channel | Setting / env | Default | Range | When it is full |
|---------|---------------|---------|-------|-----------------|
| Retry (pending) | `embed_queue_pending_cap` / `EMBED_QUEUE_PENDING_CAP` | 128 | 1–1024 | Failed files stay in the pending table and retry on the next flush |
| Priority | `embed_queue_high_cap` / `EMBED_QUEUE_HIGH_CAP` | 128 | 1–1024 | Jobs overflow to background; if both are full the submitter waits |
| Background | `embed_queue_low_cap` / `EMBED_QUEUE_LOW_CAP` | 2048 | 1–16384 | Indexing waits until workers free a slot (backpressure) |

- **Lower** a limit to use less memory and push back on indexing sooner, e.g. on a small machine or when a big re-index floods a slow embedder.
- **Raise** it to hold bigger bursts in memory, e.g. many watchers firing at once with a fast embedder, so indexing does not stall waiting for slots.
- Lowering a limit never drops queued jobs: new submissions wait until the depth falls below it.
- A set env var wins and makes the field read-only (POST answers 409). Out-of-range values answer 400. `/metrics` reports the effective limits as `astcache_embed_queue_cap{queue="pending|high|low"}`.

### Prometheus scrape

Dashboard exposes Prometheus metrics at **`http://localhost:7830/metrics`** (prefix `astcache_`: process up, embed queue/workers and queue limits, embedder state, index WAL bytes, tokens saved today, MCP tool call counts + duration, 7-day feature coverage: `astcache_feature_session_coverage_ratio{feature=…}` (0..1), `astcache_coverage_active_sessions`, `astcache_coverage_searchless_sessions`, cached for a minute per scrape). Example scrape job:

```yaml
- job_name: ast-context-cache
  static_configs:
    - targets: ["localhost:7830"]
  metrics_path: /metrics
```

## Shell helper

After `make install`:

```bash
dragonfly start|start-safe|supervise|stop|restart|status|health|log|build|dash
```
(The legacy `ast-mcp` alias also works.)

## Keep-alive

For a long-running local process that restarts on crash:

```bash
dragonfly supervise
```

Backoff is 1s → 2s → 5s (cap). Stop with **Ctrl+C** in that terminal, or `dragonfly stop` from another shell (kills the child and ends the supervise loop; the `ast-mcp` alias forwards to `dragonfly`).

Docker equivalent (`restart: unless-stopped`), separate from DMR embeddings:

```bash
docker compose -f docker/dragonfly/compose.yml up -d --build
```

See [`docker/dragonfly/README.md`](../../../docker/dragonfly/README.md). Parent [`docker/README.md`](../../../docker/README.md) is only for Docker Model Runner embeddings.

## Failure modes (embed & process)

| Symptom | Likely cause | What to expect / do |
|---------|--------------|---------------------|
| **Workers = 0 (intentional)** | Operator set target to 0 (Embeddings −/− or Settings) | Queue pauses by design. **Auto-recover does not fire** while target is 0. Raise workers when you want indexing again. |
| **Workers = 0 (stuck)** | Target &gt; 0 but live/effective count stayed 0 after a failed restore or bug | After **≥ 5 minutes**, stuck-worker **auto-recover** restores primary (and aux if target &gt; 0). Log: `embedqueue: auto-recovered workers after stuck pause`. Dashboard may show `LastAutoRecoverUnix`. |
| **WAL throttle** | Large `index.db-wal` | Effective workers drop (64 MB → 8, 128 MB → 4, 256 MB → 2) while **target** stays high, then keep **halving every 30s — to 0 if needed** — while the WAL is not draining. Aux is capped the same way. At 0 the server forces a TRUNCATE once in-flight embeds finish; workers climb back as the WAL shrinks. UI: “WAL n/target”. See [SQLite WAL runbook](#sqlite-wal-runbook). |
| **Maintenance pause** | Quiet/forced maintenance or swap (WAL TRUNCATE, embed backend swap) | Writers paused; UI may show compacting/maintenance. On success, workers restore. **Auto-recover ignores active maintenance.** If restore fails and workers stay stuck at 0 with target &gt; 0, the 5m auto-recover path applies after maintenance ends. |
| **Embedder error + aux catch-up** | Primary embedder health = `error` | Primary workers idle; if aux (e.g. ONNX) can catch up, pending files still flush via aux. Log: `flush pending via aux catch-up`. Fix primary (`GET /embed/health`, Settings → Retry), or rely on aux until healthy. |
| **Process down** | Crash or kill | Without keep-alive, MCP/dashboard stop. Use **`dragonfly supervise`** (or the `ast-mcp` alias; 1s→2s→5s backoff) or Docker Compose `restart: unless-stopped`. Abnormal prior exit may show a crash/restart banner on next start. |
| **Too many open files** | Descriptor limit reached (`kern.maxfilesperproc`, 61,440 by default on macOS; Go already raises the soft limit to it) | `index_status` → `resources.file_descriptors` and the dashboard **Open files** row show usage; the log warns at 70% and 90%. On macOS each watcher is one FSEvents stream and costs no descriptors per file. If usage is high anyway, check `resources.watch_backend`: `kqueue` (forced with `AST_MCP_WATCHER_BACKEND=fsnotify`, or a failed FSEvents start) holds a descriptor per watched file and directory. |
| **Drive disconnected** | The data directory lives on a USB/external drive that was unplugged mid-session | Detected within **~10s** (reachability + device-id checked every 5s; declared after 2 consecutive misses). Embed workers pause and no new DB work starts; dashboard shows a red **Drive disconnected** banner (higher priority than the WAL-maintenance banner) — but this only shrinks the crash window, it cannot prevent one: SQLite's WAL mode memory-maps its `-shm` file, and touching a mapped page whose backing device just vanished raises `SIGBUS`, which is fatal and unrecoverable in Go. **No auto-reconnect** — reconnect the drive, then `ast-mcp restart`. |

**Auto-recover (5m):** Restores workers only when target &gt; 0, live count is 0, and **not** intentional pause / **not** maintenance. Does not override workers=0 you set on purpose.

## Rebuild after source changes

```bash
make build && ast-mcp restart
```

Cursor: skill `ast-context-cache-rebuild` in `.cursor/skills/ast-rebuild/`.

## SQLite WAL runbook

The code index lives in **`index.db`** (WAL mode). **`index.db-wal`** is the file that grows under embed load — not `usage.db-wal` (typically small). Large index WAL can block TRUNCATE checkpoints and make `ast-mcp stop` appear hung.

**Symptoms:** Dashboard shows **Compacting database WAL** for minutes; `index.db-wal` is hundreds of MB or GB; `GET /api/wal-status` shows `last_busy=1`; logs repeat TRUNCATE with `busy=1`.

**Emergency fix (server stopped):**

```bash
ast-mcp stop   # waits 5s then SIGKILL if checkpoint stuck
sqlite3 ~/.astcache/index.db "PRAGMA wal_checkpoint(TRUNCATE);"
ast-mcp start
```

If `ast-mcp stop` hangs, kill the listener: `kill -9 $(lsof -t -iTCP:7821 -sTCP:LISTEN)` then run the offline checkpoint above.

**Prevention (built-in):** Per-DB WAL metrics on dashboard/API (`index_wal_bytes`, `usage_wal_bytes`, `context_wal_bytes`). PASSIVE on **index** every 30s when index WAL &gt; 32 MB; TRUNCATE when index WAL &gt; 64 MB (quiesces index pool — closes readers, fresh conn); defer TRUNCATE until embed queue idle (up to 2 min); force RESTART+TRUNCATE at 128 MB or after 3 busy streaks; **5m/15m backoff** when TRUNCATE stays busy (no 90s retry storm). Worker throttle uses **index** WAL: 64 MB → 8 workers, 128 MB → 4, 256 MB → 2.

**Adaptive backpressure:** every 30s the throttle re-samples index WAL. If it has not shrunk by **≥ 4 MB** since the last sample, the worker ceiling **halves** (2 → 1 → 0) for **both primary and aux** pools until writers stop entirely; the WAL can then be truncated. Once the WAL shrinks the ceiling doubles back toward the size-based cap, and drops below 64 MB it is removed. Logs: `embed queue: throttled workers 2 -> 1`, `embed queue: aux workers … (WAL ceiling …)`, `WAL: quiet period (wal_backpressure) — attempting TRUNCATE`. **Stuck-worker auto-recover is suppressed** while backpressure holds workers at 0 (that zero is intentional, not stuck).

**Dashboard progress:** Amber **Compacting database WAL** banner with phase, elapsed time, index WAL shrink, progress bar. After 2 min with `busy=1`, shows **TRUNCATE blocked — deferring until readers idle**. **Checkpoint WAL now** or `POST /api/wal-checkpoint`; status via `GET /api/wal-status` (includes per-DB WAL bytes).

**Logs:** When started from a TTY, ast-mcp logs to `~/.astcache/ast-mcp.log` by default. **mcp-local** may log to `~/.mcp-local/ast-context-cache.log`; dashboard Logs tab picks the newest file. Override with `AST_MCP_LOG_PATH`.

## WTG / multi-worktree projects

When using [wtg](https://github.com/coma-toast/wtg) with `~/spaces/<workspace>/<repo>` checkouts, ast-mcp:

- **Discovers** git repos under `spaces.root_dir` from `~/.config/wtg/config.yaml` (default `~/spaces`) plus indexed paths
- **Labels** projects as `slapi · nightly` (repo · workspace) in the dashboard dropdown and Settings list
- **Starts watchers** for WTG space checkouts on startup (workspace label present)
- **Never watches** the spaces root, the discovery root, `$HOME`, or a directory above them: a watcher there would walk and re-index every checkout under it. `index_status` shows `watcher.blocked_reason` for such a path; sessions started there still get searches, just no watcher
- **Excludes** repos matching `project_exclude_paths` (Settings) or `discovery.exclude` in WTG config — hidden from the project filter and skipped during auto-discovery

Each worktree path is a separate `project_path` for MCP — pass the absolute checkout root (e.g. `~/spaces/nightly/slapi`). Override config with `WTG_CONFIG`.

- **Container linking:** indexing a parent folder (e.g. `~/git`) auto-links already-indexed sub-repos; parent skips duplicate indexing and search includes linked children. Manage links in Settings → Projects (Unlink per child).

Full detail: [README](../../../README.md).
