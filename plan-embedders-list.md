# Plan: A list of embedders instead of primary + aux

`ast-mcp` holds a list of embedders. A small host has one. A larger machine can have several, each with its own backend, device and workers. Today's fixed primary + aux pair becomes the first two entries of that list, with no change in behaviour for an existing instance.

- **Date:** 2026-12-01
- **Task:** JD-1477 (child of JD-1474)
- **Builds on:** PR #161 (`jd-1474-settings-tabs`) and PR #162 (`jd-1474-embedders-list`), both open. This branch is cut from `jd-1474-embedders-list`.
- **Delivery:** one PR per phase (see [Phases](#phases)). Agents never merge.
- **Code references** are as of `b87ce4a`.
- **Status:** design only. Open decisions are listed under [Decisions to confirm](#decisions-to-confirm); nothing is built until they are answered.

---

## Context

### What exists today

**Primary embedder** (`internal/embedder/factory.go`, `runtime.go`)
- Built by `NewForMain` from flat keys: `EMBED_BACKEND`, `MODEL_DIR`, `EMBED_ONNX_PROVIDER`, `EMBED_HTTP_*`, `OLLAMA_*`, `EMBED_OPENAI_*`, `EMBED_DOCKER_*`.
- Each key is read with `EffectiveEnv` (`env_resolve.go`): a non-empty process env var wins, otherwise the `settings` row of the same name.
- `Reload` swaps it live. Package-level globals hold the one instance (`runtimeRaw`, `runtimeTracked`).
- It is the only embedder wrapped by `TrackHealth`. Health state, the connectivity probe and the recovery callbacks in `health.go` are package globals, so they describe the primary only.
- `OnSwap` (`cmd/ast-mcp/main.go:411`) hands it to MCP search, docs, context notes, memory, handoff and the embed queue.

**Aux embedder** (`internal/embedder/aux_runtime.go`, `profiles.go`)
- Backend comes from `EMBED_AUX_BACKEND` (default `onnx`). Its fields come from that backend's entry in the `embed_backend_profiles` settings row, falling back to the flat keys.
- So the aux embedder and the primary cannot use the same backend with different URLs or models. When both name the same backend, `AuxSharesPrimary` is true and the aux workers are handed the primary embedder.
- A local `onnx` aux embedder is lazy and takes its device from `EMBED_AUX_ONNX_PROVIDER`.
- It has no health tracking.

**Worker pools** (`internal/embedqueue/workers.go`, `aux_workers.go`, `queue.go`)
- Two copies of the same pool code: `EMBED_WORKERS` / `embed_worker_max` (default 3, max 15, hard max 64) and `EMBED_AUX_WORKERS` / `embed_aux_worker_max` (default 0, max 10, hard max 32).
- Both pools read the same three lanes (`pending`, `high`, `low`).
- **Aux workers take jobs all the time, not only when the primary is down.** `auxWorker` (`aux_workers.go:204`) has no health or "primary is busy" check.
- `primaryShouldProcess` (`queue.go:188`) makes the primary pool stand back only when the primary is in `error` and `auxCanCatchUp` is true.
- `auxCanCatchUp` also decides whether new jobs are queued or parked as pending while the primary is in `error` (`queue.go:286`, `recovery.go:140`, `:188`, `prioritize.go:26`, `queue.go:542`).
- WAL backpressure caps each pool separately (`applyPrimaryCeiling`, `applyAuxCeiling`). Maintenance and embedder-swap pauses have one code path per pool (`maintenance.go`, `swap.go`, `quiet.go`, `watchdog.go`).

**Settings and payloads**
- `/api/settings` and `/api/settings/batch` save flat keys (`internal/dashboard/settings_save.go`). Secrets are `EMBED_HTTP_BEARER` and `EMBED_OPENAI_API_KEY`; they are never echoed.
- `/api/embed-workers` and `/api/embed-aux-workers` change worker counts live (`internal/dashboard/api.go:125`).
- `/health` carries `embed_mode`, `embed_model`, `aux{...}`, `aux_available`, `aux_unavailable_reason` (`cmd/ast-mcp/main.go:549`).
- Index health carries `EmbedAux*` fields and an activity `Pool` of `"primary"` or `"aux"` (`internal/dashboard/components/index_health.go`).
- Prometheus has `astcache_embed_aux_workers_target` and `astcache_embed_aux_workers_live`.
- UI: `ui/src/components/SettingsFormSections.tsx` (`EmbeddingSection`, `SecondEmbedderSection`), `EmbeddingsPanel.tsx`, `WorkerControls.tsx` (`WorkerPool = 'primary' | 'aux'`), `ui/src/lib/auxEmbedder.ts`, `settingsSections.ts`.

### Finding: vectors from two models are mixed today

This was the open question. The code answers it:

- The `vectors` table has no model column (`internal/db/schema_index.go:50`). A row is keyed by `content_hash, project_path`.
- `indexer.EmbedFileSymbols` (`internal/indexer/embed.go:53`) writes whatever the pool's embedder returns. The only check anywhere is the length: 768 (`search.VectorDims`).
- Search embeds the query with the primary embedder only (`internal/search/hybrid.go:35`, `internal/mcp/semantic_candidates.go:13`).
- Nothing re-embeds when a backend or model changes.

So when the primary and aux use different models, the index holds vectors from both, with no record of which is which. A query vector from the primary is compared against aux-written vectors from another model. Those cosine scores carry no meaning. Hybrid search still finds things by keyword, so the damage is quiet: worse semantic ranking for every symbol the aux pool embedded.

The running instance on this Mac is in that state: `/health` on 2026-12-01 shows the primary as `openai` / `vm/nomic-embed-text-v1.5.Q4_K_M.gguf` and aux as `onnx` / `all-mpnet-base-v2` with 10 live workers.

The same gap applies to changing the primary's model: old vectors stay and are compared against the new model's queries.

Memory, context notes and doc vectors are written by the primary only, so they are consistent.

---

## Design

### 1. Stored shape

One settings row, key `embedders`, holding a JSON array in list order. It follows the existing `embed_backend_profiles` row, needs no schema change, and saves in one transaction.

```json
[
  {
    "id": "primary",
    "name": "Embedder 1",
    "enabled": true,
    "backend": "openai",
    "fields": {
      "EMBED_OPENAI_BASE_URL": "http://vm:4000/v1",
      "EMBED_OPENAI_MODEL": "nomic-embed-text",
      "EMBED_OPENAI_API_KEY": "…",
      "EMBED_OPENAI_DIMENSIONS": ""
    },
    "onnx_provider": "",
    "workers": 3,
    "max_workers": 15
  }
]
```

- `id` is stable and never reused. Migrated entries get `primary` and `aux`; new ones get a short random id.
- `fields` uses the existing key names per backend (`profileKeysForBackend`), so `embedder.SettingsFromMap` builds an embedder from an entry unchanged. Only the selected backend's fields are stored.
- Secrets live in `fields`, as they already do in `embed_backend_profiles`. They are blanked on every read path and replaced by `has_secret: true`. A save that sends a blank secret keeps the stored one.
- `onnx_provider` is the local device (`auto`, `coreml-ane`, `coreml-gpu`, `coreml`, `cuda`, `cpu`); empty on the first entry means `auto`, on later entries means "same as the first".
- `MODEL_DIR` stays one process-wide setting. Every `onnx` entry uses the same bundled model.
- Limits: 1 to 8 entries. The first entry cannot be removed or disabled.

**Migration, no behaviour change**

The list is resolved by one function, `embedder.ResolveList()`:

1. If the `embedders` row exists, use it.
2. If not, build the list from today's keys, exactly as the current code reads them:
   - entry `primary` from the flat keys, `EMBED_WORKERS`, `embed_worker_max`, `EMBED_ONNX_PROVIDER`;
   - entry `aux` from `EMBED_AUX_BACKEND`, that backend's stored profile, `EMBED_AUX_ONNX_PROVIDER`, `EMBED_AUX_WORKERS`, `embed_aux_worker_max`. It is always present, with 0 workers by default, as today.
3. The row is written the first time someone saves through the new list API. Until then nothing in the database changes, so an upgrade followed by a downgrade is a no-op.

Environment variables keep working:

- Flat `EMBED_*`, `OLLAMA_*`, `MODEL_DIR`, `EMBED_WORKERS` env vars override the matching field of entry `primary`, on every resolve, whether or not the row exists. Same for `EMBED_AUX_*` and entry `aux`. This is today's "non-empty env wins" rule.
- An instance configured only by env therefore resolves to the same two embedders before and after.
- Overridden fields are reported as `env_overrides` per entry (the primary already does this) and shown read-only in the UI.
- Entries beyond `primary` and `aux` are configured by dashboard or API only (see decision 6).

The "same backend" case: today the aux workers borrow the primary embedder. After migration entry `aux` simply has the same backend and fields, and builds its own client. For remote backends that is the same requests to the same URL. For `onnx` + `onnx` the code keeps sharing one session when backend, model dir and device match, so no second model is loaded.

Old flat keys, for one release:

- Reads: `/api/settings` and `/api/dashboard/settings` keep returning the flat keys, filled from entries `primary` and `aux`.
- Writes: a save of a flat key is translated into an edit of entry `primary` or `aux`.
- Once the row exists, the flat rows are still written alongside it (mirror), so a downgrade reads current values. The mirror and the flat-key translation are removed one release later (decision 5).

### 2. Queue: N pools

`embedqueue` gets one `pool` type replacing the two copies:

```go
type pool struct {
    id        string
    emb       embedder.Interface   // health-tracked
    count, target int
    live      atomic.Int64
    inFlight  atomic.Int64
    stop      chan struct{}
    manualOverrideAt time.Time
}
```

- All pools read the same three lanes, as both do today. No per-pool queues and no job assignment step: a free worker in any pool takes the next job. Faster embedders naturally take more.
- Every embedder gets its own health tracker and probe. `health.go`'s globals move into a per-embedder struct; the package-level functions (`HealthState`, `MarkError`, …) stay and report the first entry, so existing callers and payloads do not change.

What replaces the two predicates:

| Today | With a list |
|---|---|
| `primaryShouldProcess()` | `pool.shouldProcess()`: a pool takes jobs unless its own embedder is in `error`. An errored pool sleeps 200 ms and re-checks, as the primary does today. |
| `auxCanCatchUp()` | `anyPoolCanProcess()`: some enabled pool has workers and a healthy embedder. Jobs are queued when true, parked as pending when false. |
| `e == queueEmbedder()` check in `runWithEmbedder` | the job's own pool health |
| `OnEmbedderError` → flush pending if aux can catch up | same, per embedder: when one errors, pending is re-queued if any other pool can process |

Two behaviours are kept exactly for a migrated pair:

- The `aux` pool has no health gate today. After the change it has one, which only matters when it is failing: instead of failing each job and re-pending it, it waits for its probe to pass. Jobs still go to the other pool.
- With the primary in `error` and the aux pool at 0 workers, jobs are parked as pending. Unchanged.

Other pool mechanics become loops over the list: WAL backpressure ceiling (still applied per pool), maintenance pause and restore, quiet period, stuck-worker watchdog, `kickBackpressureCheckpoint`, `Snapshot`. Reloading one embedder pauses only its pool. Removing an entry drains and stops its pool, then shuts its embedder down.

Activity entries carry the embedder id in `Pool`. Migrated ids are `primary` and `aux`, so that field's values do not change for an existing instance.

### 3. Vector compatibility rule

Rule: **every embedder that writes to the index must produce vectors in the same vector space as the embedder that answers queries.** One index, one space. A per-model index was considered and rejected: it multiplies storage and embed work by the number of models, and every query would have to be embedded once per model.

How "same space" is established, since model names differ across backends (the same model can be `nomic-embed-text` in Ollama and `vm/nomic-embed-text-v1.5.Q4_K_M.gguf` behind a gateway):

- **Compatibility probe.** Embed a fixed set of about 8 short texts on the candidate and on the first entry, and compare them pairwise by cosine. The same model at different quantisations scores about 0.98 or higher; different models score near 0. Threshold 0.9, to be confirmed on the throwaway instance with real pairs.
- The probe runs when an entry is added or its backend, URL or model changes, at startup, and on demand (`POST /api/embedders/{id}/check`).
- Result per entry: `compatible`, `incompatible`, or `unknown` (one side unreachable).

What the result does:

- A **new** entry that is `incompatible` cannot be enabled. The save is refused with the measured score. `unknown` can be saved; its pool starts when the probe passes.
- A **migrated** `aux` entry that is `incompatible` keeps running, because stopping it would change an existing instance. Health, index health and the UI show a warning that names both models and says its vectors do not match search (decision 1).

Stamping, so the mix becomes visible and fixable:

- `vectors` gets a nullable `embed_space` column (additive `ALTER TABLE`, like other columns in `schema_index.go`). New rows store the writing embedder's space id: a short hash of the first entry's probe vectors, shared by every compatible embedder; an incompatible one gets its own.
- Existing rows stay `NULL` (unknown).
- Index health reports the count of code vectors per space. Search behaviour is unchanged.
- A later, separate action "re-embed vectors that don't match" can use the stamp. It is not part of this plan's required phases.

### 4. Which embedder answers search

The first entry in the list. It is the embedder MCP search, docs, context notes, memory and handoff receive (`OnSwap`), exactly the primary today.

- If it is down, semantic search degrades to keyword, as today.
- Failover to the next healthy compatible entry is a small follow-on (decision 3). It is safe only for `compatible` entries, which is why it comes after section 3.
- The UI labels the first card "Answers search" and offers "Move to top" on the others. Reordering is a save like any other and swaps the query embedder through the existing `Reload` path.

### 5. API and payloads

New:

| Endpoint | Purpose |
|---|---|
| `GET /api/embedders` | The resolved list. Secrets blank with `has_secret`. Each entry also carries `status`: health state, `compatible`, `device`, `loaded`, `workers_live`, `active`, `env_overrides`. |
| `PUT /api/embedders` | Replace the list (add, edit, remove, reorder) in one validated save. Same auth as other settings writes. Errors are keyed by entry id and field. |
| `POST /api/embedders/{id}/workers` | `{count}` or `{delta}`; live change, persisted to the entry. |
| `POST /api/embedders/{id}/check` | Run the compatibility probe now. |
| `POST /api/embedder/test` | Existing endpoint; accepts an entry body as well as flat keys. |

Kept readable for one release, then removed:

| Old | Served from |
|---|---|
| Flat `EMBED_*`, `EMBED_AUX_*`, worker keys in `/api/settings`, `/api/settings/batch`, `/api/dashboard/settings` | entries `primary` and `aux` |
| `/api/embed-workers` | `/api/embedders/primary/workers` |
| `/api/embed-aux-workers` | `/api/embedders/aux/workers`; 404 with a clear message if no `aux` entry |
| `/health`: `embed_mode`, `embed_model`, `embedder`, `aux{…}`, `aux_available`, `aux_unavailable_reason` | first entry and entry `aux`; `aux` is omitted when there is no such entry |
| Index health `EmbedAux*`, `EmbedWorkers*` | same |
| `astcache_embed_aux_workers_target`, `_live` | same |

Added next to them: `/health` → `embedders: [...]`, index health → `Embedders: [...]`, Prometheus → `astcache_embedder_workers_target{embedder="…"}` and `astcache_embedder_workers_live{embedder="…"}`.

If the `aux` entry is removed, the old fields report an empty second embedder (0 workers, not enabled), so older dashboards and scripts read "no catch-up pool" instead of failing.

### 6. UI

**Settings → Embedding** (on top of PR #162)
- The two fixed cards become a list rendered from `GET /api/embedders`: one card per entry, reusing `BackendFields` and `WorkerFields`.
- Card header: name (editable), backend and model summary, enabled switch, compatibility chip, menu with Test, Check compatibility, Move to top, Remove (confirmed).
- First card: "Answers search" chip, no Remove, no enabled switch.
- **Add embedder** button under the list. A new card starts disabled with 0 workers and the `onnx` backend.
- Each card is its own draft with the existing unsaved marker; the tab saves the whole list with one `PUT`.
- Env-overridden fields are read-only with the existing "set by environment" note.
- `secondEmbedderSaved`, `SECOND_EMBEDDER_SECTION_ID` and `SecondEmbedderSection` are removed; `#embedder-2` deep links map to the second card.

**Overview → Embeddings card**
- The Primary and Catch-up rows become one row per embedder: name, backend/model, device and loaded state, health dot, active jobs, and `WorkerControls` (`pool` becomes the embedder id).
- The incompatible warning appears on the row and in the alert banner area.
- `ui/src/lib/auxEmbedder.ts` becomes `embedderStatus.ts`, taking one entry.
- With one embedder the card looks like today's without the Catch-up row.

### 7. Phases

One PR per phase, each green on `make test`, `make lint`, `cd ui && npm test && npm run lint`, and tested on a throwaway instance (own port and data dir).

| # | PR | Contents | Proves |
|---|---|---|---|
| 1 | Pools and runtime as a list, same config | `embedder` registry replacing `runtime.go`/`aux_runtime.go` globals; per-embedder health; one `pool` type; `ResolveList()` reading today's keys only; exactly two entries; payloads unchanged. | The refactor changes nothing: every existing embedder and queue test passes untouched, and `/health` and index health are byte-compatible on a copy of a real data dir. |
| 2 | Vector space | Compatibility probe, `embed_space` column and stamping, per-space counts and the warning in health and index health. | The mixed-model state is detected on a throwaway instance set up like this Mac, and same-model pairs across backends pass. |
| 3 | Stored list and API | `embedders` row, lazy migration, env overrides, mirror to flat keys, `/api/embedders*`, old endpoints as aliases, more than two entries, add/remove at run time, Prometheus labels. | Three embedders run with their own workers; an upgraded instance and an env-only instance resolve to the same pair as before; downgrade still reads current values. |
| 4 | Settings UI | List with Add, Remove, Move to top, compatibility chip. Rebuilt bundle. | The list is fully editable from the dashboard; screenshots for one, two and three embedders. |
| 5 | Overview UI | Per-embedder rows and worker controls. Rebuilt bundle. | Live worker changes per embedder; one-embedder hosts lose nothing. |
| 6 | Cleanup, one release later | Remove the flat-key mirror and translation, old endpoints and old payload fields. | Nothing reads the old names. |

Docs (`README.md` settings table, `docs/embedding-backends.md`, `docs/INSTALL.md`) are updated in the phase that changes what they describe.

---

## Decisions to confirm

Each has a recommendation; the plan above assumes it.

1. **Vector rule.** One index, one vector space; new incompatible embedders are refused; an existing incompatible aux pool keeps running with a warning. Alternatives: also stop the existing pool until confirmed; or no enforcement, warning only.
2. **Job routing.** All healthy pools take jobs all the time (today's behaviour). Alternative: add a per-embedder "standby" mode that only works while embedders above it are down.
3. **Search failover.** First entry only, keyword fallback when it is down (today). Alternative: fail over to the next healthy compatible entry.
4. **Storage.** One `embedders` settings row. Alternative: a new table with one row per embedder.
5. **Old keys.** Mirror flat keys for one release so downgrade works, then remove. Alternative: one-way migration, no mirror.
6. **Env config for extra embedders.** Dashboard and API only. Alternative: an `EMBEDDERS_JSON` env var or file that defines the whole list.

## Risks

- **WAL pressure grows with pools.** The ceiling is per pool, so N pools can run N × ceiling writers. Kept per pool for no change at two; revisit if three or more pools show WAL growth on the throwaway instance.
- **Probe threshold.** 0.9 is an estimate. Phase 2 measures real pairs before it is fixed.
- **Per-embedder health** touches `health.go`, which the dashboard alert banner and recovery callbacks depend on. Phase 1 keeps the package-level functions as the first entry's view to contain it.
- **Secrets in a JSON row.** Same exposure as `embed_backend_profiles` today. If the settings-secrets work (space `ai-astcache-settings-secrets`) changes how secrets are stored, the `embedders` row follows it.
