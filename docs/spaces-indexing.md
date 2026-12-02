# Indexing wtg spaces and worktrees

A wtg space is a directory holding one git worktree per repo, plus `go.work` and often `SPACE.md`:

```
~/git/ast-context-cache            # base clone, already indexed
~/spaces/my-task/
  go.work
  SPACE.md
  ast-context-cache/               # worktree (.git is a file)
  sandbox/                         # worktree
```

Most files in a new worktree are byte-identical to the base clone, so ast-context-cache copies the base clone's index for them instead of parsing and embedding them again.

## Sibling reuse

When a project has no index of its own yet, the first index of it looks for an already-indexed checkout of the same repository (same `git rev-parse --git-common-dir`, see `projectlinks.RepoSiblings`) and picks the one with the most indexed files. For each file:

- **Byte-identical to the sibling's copy** (SHA-256 match), and the sibling's rows were made by the current parser: symbols, import edges and code vectors are copied under the new path. No tree-sitter parse, and no embedding unless the sibling hadn't finished embedding that file yet.
- **Otherwise**: the file is parsed normally and queued for embedding.

Every first-index path goes through `indexer.IndexOrReuse`:

| Path | Trigger |
|------|---------|
| Watcher catch-up | any tool call with a new `project_path`, `open_handoff`, the dashboard's Start watcher, pinned projects at startup |
| Directory index job | `index_files` with a directory |
| Dashboard / CLI | `POST /api/index-project`, `ast-mcp index <dir>` |

The server log shows one line per project, for example:

```
INFO Reused unchanged files from sibling checkout files=784 parsed=3 sibling=/Users/jason/git/ast-context-cache project=/Users/jason/spaces/my-task/ast-context-cache
INFO Catch-up complete project=... reindexed=3 reused=784 removed=0
```

A project that already has an index keeps today's behaviour (incremental catch-up, or a full re-parse for an explicit `index_files`).

## Space roots

A directory is treated as a **space root** when it is not a git checkout itself, has at least one child directory with a `.git` entry, and either has `go.work` or `SPACE.md` or at least one child that is a worktree (`.git` file). A plain folder (a notes vault, a folder of loose scripts, a single repo) is still indexed as one project.

A space root is never indexed or watched as one project. Indexing or watching it (including any tool call that passes it as `project_path`, which is what an agent whose cwd is the space does):

1. Links each child checkout under the root (`project_links`). Linking removes any rows the root already had for files inside that checkout.
2. Watches and indexes each checkout as its own project, with sibling reuse.

Search and analysis tools called with the space root as `project_path` search every linked checkout: they resolve scope with `projectlinks.ResolveScope`, the same mechanism monorepo containers use. `index_status` on the root reports the checkouts under `linked`.

`index_files` with a space root as `project_path`:

- `path` = the root: indexes every checkout.
- `path` inside a checkout (file or directory): indexes it under that checkout's project.
- `path` elsewhere under the root (e.g. `SPACE.md`, a loose `notes/` folder): returns an error. Index such a folder with its own `project_path` if you need it.

**Limits.** Loose files at the space root (plans, `SPACE.md`, folders that are not checkouts) are not indexed. Watchers are refused, as before, for `$HOME`, the wtg spaces root and the discovery root, so those are never fanned out by a watcher. A space with many checkouts starts one watcher per checkout.

## Indexing when a space is created

`ast-mcp index` indexes directories through the running server. It calls the dashboard API (`POST /api/index-project`) instead of opening the databases, because the server owns the index writer. It waits until indexing finishes.

```bash
ast-mcp index ~/spaces/my-task               # every checkout in the space
ast-mcp index ~/spaces/my-task/sandbox       # one checkout
ast-mcp index --json ~/spaces/my-task        # raw server response
```

The server is found at `$AST_DASHBOARD_URL`, else `http://127.0.0.1:$AST_DASHBOARD_PORT` (default 7830).

To index a space as soon as wtg creates it, call it from your wtg `always.run` hook. This is an example snippet, not something the installer writes:

```bash
#!/bin/bash
# ~/.config/wtg/on-event (wtg config: [always] run = "~/.config/wtg/on-event")
case "$WTG_SPACE_EVENT" in
  create)
    # Index every checkout now, copying unchanged files from ~/git/<repo>.
    # Backgrounded so wtg returns immediately; output goes to a log.
    if command -v ast-mcp >/dev/null 2>&1; then
      nohup ast-mcp index "$WTG_SPACE_ROOT" >>"$HOME/.astcache/space-index.log" 2>&1 &
    fi
    ;;
esac
```

If ast-mcp isn't running, the command fails with a "not reachable" message and nothing else happens. The space is still indexed with reuse the first time an agent uses it.

## Cleaning up space roots indexed before this change

Older versions indexed a space root as one project whenever an agent's cwd was the space. `ast-mcp prune-projects --space-roots` lists those projects. It is a dry run unless you pass `--apply`:

```console
$ ast-mcp prune-projects --space-roots
/Users/jason/spaces/devx  files=4562 symbols=48210 checkouts=5  covered
/Users/jason/spaces/old-task  files=812 symbols=9020 checkouts=2  skipped, 1 checkout(s) not indexed yet
  not indexed: /Users/jason/spaces/old-task/sandbox (run: ast-mcp index /Users/jason/spaces/old-task/sandbox)
dry run: re-run with --apply to prune 1 covered space root(s)

$ ast-mcp prune-projects --space-roots --apply
/Users/jason/spaces/devx  files=4562 symbols=48210 checkouts=5  pruned
...
```

A root is **covered** when every checkout in it has an index of its own. `--apply` prunes only covered roots: it links the checkouts under the root, then deletes the root's index rows (symbols, edges, vectors, indexed files, summaries, pending embeds). It does not touch notes, structured memory, handoffs or query history recorded under the root. Searches with the root as `project_path` keep working through the links.

The same API is available at `GET /api/prune-space-roots` (dry run) and `POST /api/prune-space-roots` with `{"apply": true}`.

## Dormant projects and retention

Terms are defined in [GLOSSARY.md](../GLOSSARY.md); the reasoning is in [ADR 0001](adr/0001-idle-or-missing-project-loses-its-index-never-its-notes.md).

A project that sees no **activity** for its **retention** goes **dormant**: its index is dropped (symbols, edges, vectors, indexed-file rows, summaries, pending embed work, the watcher). Its notes, structured memory, context functions, handoffs, usage history, pin and files on disk are untouched. The next tool call that names it **wakes** it: the normal first-index path runs in the background, copying unchanged files from an indexed sibling checkout when there is one, and the response carries a notice:

```
[project_waking] /home/me/spaces/task/api was dormant and is re-indexing in the background (unchanged files are copied from an indexed sibling checkout when one exists). Results are partial until it finishes; index_status shows progress.
```

**Activity** is a file change seen by the project's watcher, or any tool call with the project as `project_path` (`set_project_retention` excepted). It is held in memory and written to `usage.db` once a minute, so a tool call costs no extra write. Until activity has been recorded for a project, it is estimated as the later of its newest indexed-file time and its newest query time; the first sweep stores that estimate. Starting a watcher, catching up and re-indexing are not activity. A file changed while no watcher is running is not seen until the next tool call.

### Which retention applies

The first rule that matches wins:

| # | Rule | Retention | `source` |
|---|------|-----------|----------|
| 1 | The project has its own retention | that value | `explicit` |
| 2 | The project is a base clone | `retention_base_clone` (never) | `base_clone` |
| 3 | The project is pinned | `retention_pinned` (90 days) | `pinned` |
| 4 | The project's space folder has a retention | that value | `space` |
| 5 | The project's space folder is pinned | `retention_pinned` | `space` |
| 6 | Otherwise | `retention_default` (14 days) | `default` |

So a checkout's own retention or pin beats its space's, and a pin or retention on a space folder covers every checkout that has none of its own. Activity in any checkout of a space, or a tool call on the space folder, counts for all of its checkouts.

A **base clone** is the main worktree of its repository (its own `.git` directory is the repository's common git dir, the same identity `projectlinks.RepoSiblings` uses) that is not a checkout inside a space folder. `~/git/<repo>` on a Mac and `/home/paperclip/git/<repo>` on the Paperclip host both match without configuration. For layouts the rule misses (bare repositories whose every checkout is a linked worktree), list the parent directories in `base_clone_roots`: every direct child of one is a base clone.

When a repository with two or more known checkouts has no indexed base clone, the sweep keeps its most recently active checkout indexed as the copy source (`kept_as_copy_source` in the report).

### The sweep

The dormancy sweep runs at startup and every 24 hours, beside the deleted-project sweep. It is **report-first**: with dormancy off (the default) it only logs and stores what it would make dormant. Switching it on is a per-instance setting.

A project is never made dormant while it is busy: a re-index is pending or running, an embed job or `index_files` job is running, or its watcher is running. A watcher that never idles out (a pinned project, or `idle_unload_minutes` = 0) stops counting ten minutes after its last file event or tool call; otherwise a pinned project could not reach the end of its retention.

Dropping an index frees pages inside `index.db`; run **Prune** in the dashboard afterwards to shrink the file.

### Settings (per instance)

| Setting | Env | Default | Meaning |
|---------|-----|---------|---------|
| `dormancy_enabled` | `AST_DORMANCY_ENABLED` | `false` | Off: the sweep only reports. On: it makes projects dormant. |
| `retention_default` | `AST_RETENTION_DEFAULT` | `14` | Days, or `never`, for an unpinned project. |
| `retention_pinned` | `AST_RETENTION_PINNED` | `90` | Days, or `never`, for a pinned project or a checkout of a pinned space. |
| `retention_base_clone` | `AST_RETENTION_BASE_CLONE` | `never` | Days, or `never`, for a base clone. |
| `base_clone_roots` | `AST_BASE_CLONE_ROOTS` | none | Extra directories whose direct children are base clones. |

### Where to see and change it

- **MCP** `index_status` with a `project_path` returns `retention` (value, `source`, `set_by` / `set_via` / `set_at` for an explicit one, `last_activity`, `last_activity_estimated`, `days_until_dormant`, `dormant`) and `waking: true` while a woken project is re-indexing. Without a path it returns `dormancy` (settings, `dormant_projects`, the last sweep's counts). `set_project_retention(project_path, retention)` (extended tier) sets days, `"never"` or `"default"` on a project or a space folder; the change is recorded with actor and time. It does not wake a dormant project and is not activity.
- **Dashboard** Settings → Dormant projects: the switch, the defaults, the would-go-dormant report, every project's retention with a control to change it, and the dormant list. While a sweep makes projects dormant the card shows the one going dormant now ("project 2 of 5"), the ones waiting and each result.
- **Dashboard** Settings → Index removals: every index removal on the instance, whatever started it (a project went dormant, its folder disappeared, a reset, a prune, a delete by a person). A running removal shows its phase, rows removed of the total and the time so far; queued ones show their place in line. The recent list (the last 50, kept across restarts) shows the reason, rows removed, space freed, duration and any error. `GET /api/removals` returns the same as JSON. Removals run one at a time. A removal that meets index maintenance (a WAL checkpoint or VACUUM) waits up to five minutes for it instead of failing. "Space freed … for reuse" is free pages inside the database, filled again by later indexing; "on disk" means the compaction after a delete really shrank the files.

### When a space is deleted from disk

Nothing has to be done in ast-context-cache when a space folder is removed.

1. **Index.** The deleted-project sweep (every 5 minutes) drops the index of a project whose folder has been missing for three sweeps in a row, about 15 minutes. Prune and Spaces → Refresh do it at once.
2. **Project list.** A project with no folder and no index is no longer listed (`/api/projects`, Settings → Projects, the project picker). Before, it stayed for as long as it had query history.
3. **What is kept.** Its notes, structured memory, handoffs and query history stay in the databases under the same `project_path`. Find them in the dashboard's Memory tab, or with `list_context` / `search_context` / `recall_memory` and that path. They expire by their own rules.
4. **Disk.** Dropping an index leaves free pages inside `index.db`; the file shrinks only when a compaction (VACUUM) runs. A sweep asks for one after its last project when the index holds at least 256 MB of free space, or a quarter of the file (and at least 32 MB). The daily compaction, Prune and a dashboard delete or reset compact regardless. A compaction that fails (a busy database is the usual cause) is logged with the error and retried after 1, 5, 15, 30 and 60 minutes. Settings → Index removals shows the free space inside the index, the last compaction's result, and for each removal the files' size before and after or the error and retry time.
5. **If the folder comes back** at the same path, it is listed again and the next tool call indexes it through the normal first-index path.

The entry with an empty path in `/api/projects` is the tool calls that named no `project_path`. It is not a folder and is left as it is.
- **CLI**, through the running server:

```bash
ast-mcp retention get                       # every project, plus the instance defaults
ast-mcp retention get ~/spaces/task/api     # one project
ast-mcp retention set ~/spaces/task 60      # a space folder: covers its checkouts
ast-mcp retention set ~/git/api never
ast-mcp retention set ~/spaces/task default # back to the defaults
ast-mcp retention sweep                     # dry run: what would go dormant, nothing changes
```

- **API**: `GET /api/retention`, `POST /api/retention` (`project_path`, `retention`, `actor`), `POST /api/retention/settings`, `POST /api/retention/sweep` (`{"dry_run": true, "scope": "all", "background": false}`), `GET /api/retention/sweep`.
- **Run it now**: the dashboard's **Dormancy sweep** card (Settings → Projects, at the top) previews and runs the same sweep the daily job runs. `scope` limits a sweep to `projects` (checkouts not in a space) or `spaces` (checkouts inside a space); the default is `all`. With `"background": true` the call returns 202 at once (409 while another sweep runs) and `GET /api/retention/sweep` shows the sweep in progress, then its report. A real run (`"dry_run": false`) drops nothing while dormancy is off on the instance.

Every retention change, and each time a project went dormant or woke, is kept in `project_lifecycle_events` and shown in the dashboard.

## Folders missing from disk

The deleted-project sweep (every 5 minutes, after 3 consecutive misses), the dashboard's **Prune** and the Spaces card's **Refresh** drop only the index of a project whose folder is gone. Its notes, structured memory, context functions and handoffs stay and follow their own expiry. Older versions deleted them too, pinned or not.

The full delete (index plus notes, memory, context functions, handoffs, usage history, pin and retention) is only reachable from the dashboard's explicit **Delete project and its notes, memory and handoffs** action. **Reset project** drops the index so it is rebuilt from disk, and keeps everything saved.
