# Installing ast-context-cache

## Prerequisites

- Go 1.25+ with CGO enabled
- macOS (with Homebrew) or Linux
- onnxruntime library (installed by `make setup` / `make deps`)

## Quick install

```bash
git clone https://github.com/coma-toast/dragonfly.git
cd dragonfly
make setup
make run
```

`make setup` installs the dependencies and builds the `ast-mcp` binary in the repo root. Then [connect your agents](#connect-your-agents).

## Install from a release

Every merge to `main` publishes a [GitHub release](https://github.com/coma-toast/dragonfly/releases) with prebuilt binaries for macOS (Apple Silicon) and Linux (amd64 and arm64), plus `checksums.txt`. Each archive holds `ast-mcp` and these docs.

```bash
tar -xzf ast-context-cache_<version>_darwin_arm64.tar.gz
./ast-mcp --version
```

The binary needs no build tools. The local ONNX embedding backend also needs the ONNX Runtime library, 1.25 or newer: `ast-mcp install --target <host> --yes` installs ONNX Runtime 1.31.0 for you (see [ONNX Runtime](#onnx-runtime)), or use `brew install onnxruntime` or set `ONNXRUNTIME_LIB`. It also needs the model files (`make download-model` in a clone, or point `MODEL_DIR` at them). A remote embedder (Ollama, or an OpenAI-compatible endpoint) needs neither; pick it in the dashboard's Embedding settings. Other platforms build from source below.

### Updating

Dashboard **Settings → Updates** compares the running build with the latest release. **Update** downloads the archive for this platform, checks it against `checksums.txt`, and replaces `ast-mcp` in place, keeping the old binary as `ast-mcp.prev`; **Restart now** then switches over to the path ast-mcp was started from (resolved at startup, so it never re-runs `ast-mcp.prev`). A build from source is offered the release too, with a warning, since its version number may not match its code. If a supervisor rebuilds ast-mcp from source on restart (for example an mcp-local `build_command`), remove that step, or it will overwrite the installed release.

**Upgrading `≤ v5.0.43` across the `ast-context-cache` → `dragonfly` repo rename:** Pre-`v5.0.44` builds stop at the first redirect on the old repo URL and report `"GitHub releases did not point to a latest release"`. Bridge once onto `v5.0.44+` using [`scripts/update.sh`](../scripts/update.sh) (downloads, SHA-256 checks, backs up to `ast-mcp.prev`, and swaps in place):

```bash
curl -fsSL https://raw.githubusercontent.com/coma-toast/dragonfly/main/scripts/update.sh | bash -s -- --target /path/to/ast-mcp
```

Alternatively, start the existing `≤ v5.0.43` server once with `AST_GITHUB_TOKEN` (or `GITHUB_TOKEN`) set so **Settings → Updates** uses the GitHub API endpoint (which follows the repo-rename redirect), install `v5.0.44+`, restart, and unset the token. See [MIGRATING.md](MIGRATING.md#upgrading-across-the-dragonfly-rename--v5043--v5044).

### Restarting

**Restart now** (after an update or a data-directory move) first quiesces the process: it stops background loops and the embed queue, drains the MCP and dashboard servers, stops file watchers, closes the embedder's ONNX sessions and the ONNX Runtime environment, flushes buffered writes and closes the databases. It then replaces the process one of three ways, chosen by `AST_RESTART_STRATEGY`:

| Strategy | Default on | What happens |
|---|---|---|
| `spawn` | macOS | Starts the binary again as a detached process (same arguments, environment, stdout and stderr; new session), waits up to 60s for it to answer `/health` on the MCP port, then exits 0. If the new process exits or never answers, it is killed and ast-mcp falls back to `exec`, logging `RESTART FALLBACK`. |
| `exec` | Linux and others | Replaces the process in place (`execve`), keeping its PID, which is what systemd and other PID-tracking supervisors expect. A watchdog exits 1 if the exec hasn't completed after 20s, logging `RESTART HUNG` and the goroutine stacks captured just before it. |
| `exit` | — | Exits with status 75 for a supervisor to start the new binary (systemd `Restart=on-failure` or `always`, launchd `KeepAlive`). |

macOS defaults to `spawn` because an in-place exec there can hang for good: `execve` must stop every other thread and waits on one stuck in the kernel, and meanwhile the Go runtime can't start threads to recover, so the service stays down with its ports closed. Under a supervisor that restarts on failure, the `exec` watchdog's exit 1 brings the service back by itself. Under launchd with `KeepAlive`, prefer `exit`: a `spawn` child would race the copy launchd starts.

A process started by a restart retries binding its ports for up to 15s while the old sockets close, and logs `Started by a restart` with the previous PID. `/health` reports `pid`, so a supervisor can see the change. When mcp-local started ast-mcp, a `spawn` restart rewrites the mcp-local PID file (`~/.mcp-local/pids/<service>.pid`) that names the old PID to name the new process, with its start time, so `mcp-local status` and `stop` keep tracking it.

## Manual steps

### 1. Install dependencies

```bash
make deps
```

This installs onnxruntime (via brew on macOS), downloads the embedding model, and downloads the tokenizer library.

### 2. Build

```bash
make build
```

### 3. Run

```bash
make run
```

Starts the MCP server on `http://127.0.0.1:7821/mcp` and the dashboard on `http://127.0.0.1:7830`.

| Flag / env | Default | Purpose |
|---|---|---|
| `--mcp-port` / `AST_MCP_PORT` | 7821 | MCP HTTP port (`DRAGONFLY_MCP_PORT` takes precedence). The installer CLI (`--mcp-port` default) and the Claude Code hooks read `AST_MCP_PORT` too, so one export moves the server, its registrations, and the hooks together. |
| `--dashboard-port` / `AST_DASHBOARD_PORT` | 7830 | Dashboard HTTP port (`DRAGONFLY_DASHBOARD_PORT` takes precedence) |
| `--listen` / `AST_LISTEN` | `127.0.0.1` | Address both servers bind (`DRAGONFLY_LISTEN` takes precedence). The default loopback bind also listens on `[::1]`, so `http://localhost:7821/mcp` works wherever `localhost` resolves to IPv6. Docker sets `0.0.0.0` so published ports work. |
| `--mcp-socket` / `DRAGONFLY_MCP_SOCKET` | unset | Optional Unix domain socket path for local/sandbox MCP requests (`AST_MCP_SOCKET` fallback). Bypasses bearer auth via `WrapUnixSocket`. |
| `--path-map` / `DRAGONFLY_PATH_MAPS` | unset | Repeatable `guest=host` path translation rules (`AST_PATH_MAPS` fallback; requests can also send `X-Dragonfly-Path-Map`). |
| `--hub-url` / `DRAGONFLY_HUB_URL` | unset | Central Dragonfly Hub URL (`http://`, `https://`, or `unix:///abs/path.sock`; `AST_HUB_URL` fallback) for Pattern B federated mode. |
| `--hub-token` / `DRAGONFLY_HUB_TOKEN` | unset | Bearer token for authenticating to the central Hub (`AST_HUB_TOKEN` fallback). |
| `--hub-local-embed` / `DRAGONFLY_HUB_LOCAL_EMBED` | `false` | Keep the spoke's own embedder in Hub mode instead of automatically offloading `/embed` to the Hub. |
| `DRAGONFLY_REMOTE_URL` / `AST_REMOTE_URL` | unset | Default `--remote` upstream URL for `dragonfly proxy`. |
| `AST_LISTEN_EXTRA` | unset | Extra IPs both servers also listen on, comma or newline separated (for example a Tailscale IP). Overrides and locks Settings → Network access. See [Remote access](#remote-access-tailscale). |
| `AST_TRUSTED_HOSTS` | unset | Extra hostnames (for example a MagicDNS name) accepted in `Host` and `Origin` headers. Overrides and locks the setting. |
| `AST_ACCESS_TOKEN` | unset | Token every non-loopback client must present. Overrides and locks the setting. |
| `AST_LOG_FORMAT` | `text` | `text` or `json` (structured `slog` output) |
| `AST_LOG_LEVEL` | `info` | `debug`, `info`, `warn`, or `error` |

**Network exposure.** Loopback clients never authenticate. Anything else that can reach the servers can read indexed code, virtual context, and handoff data unless you set an access token, so keep the default bind unless you need remote access, and prefer [extra listen addresses plus a token](#remote-access-tailscale) over `--listen 0.0.0.0`. The server logs a warning for a non-loopback bind and for extra addresses without a token.

**Origin and Host checks.** `/mcp`, the dashboard's mutating routes, and its WebSocket reject a browser `Origin` that is not loopback (`localhost`, `127.0.0.1`, `[::1]`, any port) or a trusted host with **403 `forbidden origin`**, and any other `Host` header with **403 `forbidden host`** (unless the server listens on a wildcard address). Trusted hosts are the extra listen addresses plus the trusted hostnames from Settings → Network access. Native MCP clients and `curl` send no `Origin` and are unaffected. If a browser-based tool gets 403s, open it from `localhost` or add its hostname to trusted hosts.

## Remote access (Tailscale)

To use the server from another machine on your tailnet, keep the loopback bind and add the Tailscale address on top. Everything below applies live; no restart.

1. **Listen on the Tailscale IP.** Run `tailscale ip -4` on the server machine and add the address under dashboard **Settings → Network access → Extra listen addresses** (or set `AST_LISTEN_EXTRA=100.x.y.z`). Both servers keep listening on `127.0.0.1` and `[::1]`, and also open `100.x.y.z:7821` and `100.x.y.z:7830`. The status chips show each listener; one that fails (the address isn't on this host yet, the port is taken) is retried every 30 seconds, so it comes up once `tailscaled` does.
2. **Trust the MagicDNS name.** Add the machine's MagicDNS name (for example `my-laptop.tailnet-name.ts.net`, and the short name `my-laptop` if you use it) under **Trusted hostnames** (`AST_TRUSTED_HOSTS`). Extra listen addresses are trusted automatically; hostnames have to be listed so the dashboard opened at `http://my-laptop.tailnet-name.ts.net:7830` can save settings.
3. **Set an access token.** Click **Generate** under **Access token** (or set `AST_ACCESS_TOKEN`), and copy the token: it is shown once and never returned by the API. With a token set, every request that does not come from loopback must carry `Authorization: Bearer <token>`, on both ports and every method, WebSocket upgrades included. Remote browsers are sent to `/login` once, which sets an `HttpOnly`, `SameSite=Strict` session cookie derived from the token; generating a new token signs everyone out. The MCP port's `/health` stays open for monitors. Without a token the dashboard warns that anyone who can reach the address can use the server.
4. **Point the remote client at it**, with the token in a header (never in the URL):

   Claude Code (`~/.claude.json`, or `claude mcp add --transport http --scope user ast-context-cache http://100.x.y.z:7821/mcp --header "Authorization: Bearer <token>"`):

   ```json
   "mcpServers": {
     "ast-context-cache": {
       "type": "http",
       "url": "http://100.x.y.z:7821/mcp",
       "headers": { "Authorization": "Bearer <token>" }
     }
   }
   ```

   Cursor (`~/.cursor/mcp.json`):

   ```json
   "mcpServers": {
     "ast-context-cache": {
       "url": "http://my-laptop.tailnet-name.ts.net:7821/mcp",
       "headers": { "Authorization": "Bearer <token>" }
     }
   }
   ```

   Other hosts take the same URL plus an `Authorization` header in their HTTP server config. A wrong or missing token gets **401** with JSON-RPC error code `-32001` (`unauthorized`).

Clients on the server machine itself (including the Claude Code hooks and the installer) keep using `http://127.0.0.1:7821/mcp` with no token. Use [Tailscale ACLs](https://tailscale.com/kb/1018/acls) to limit which devices can reach ports 7821 and 7830 at all, as defense in depth.

Notes:

- Traffic is plain HTTP inside the tailnet (WireGuard encrypts it between devices). Don't expose these ports beyond networks you trust.
- A reverse proxy on the same machine, such as `tailscale serve`, connects from loopback, so its clients skip the token. Put authentication in the proxy if you use one.
- With `--listen 0.0.0.0` (Docker) extra addresses are not opened separately because the base bind already covers every interface; they still count as trusted hosts. Set `AST_ACCESS_TOKEN` in the environment there, since a token stored in Settings only takes effect once the databases have opened during startup.

## Sandbox & remote access (Docker, sbx, and Hub mode)

Dragonfly supports two remote-workspace patterns depending on where your repository files live:

### Pattern A: Host server + sandbox proxy (`--mcp-socket`, `--path-map`, `dragonfly proxy`)

When the host already holds the repo (for example a Docker bind mount or `sbx` microVM mounting `/Users/me/repo` at `/workspace`), run one Dragonfly server on the host and forward requests from inside the sandbox:

1. **Expose a Unix socket or HTTP listener on the host** (and optionally set a default path map):

   ```bash
   dragonfly --mcp-socket /tmp/dragonfly.sock --path-map /workspace=/Users/me/repo
   ```

   Bind-mount `/tmp/dragonfly.sock` into the sandbox (or reach the host over TCP/Tailscale with `Authorization: Bearer <token>`). Unix-socket connections are marked local by `WrapUnixSocket` and skip bearer auth while keeping TCP listeners guarded.

2. **Forward requests from the sandbox with `dragonfly proxy`**:

   - **HTTP proxy** (default `127.0.0.1:7821` inside the sandbox, translating `/workspace` ↔ `/Users/me/repo` via `X-Dragonfly-Path-Map`):

     ```bash
     dragonfly proxy --remote unix:///run/dragonfly.sock --path-map /workspace=/Users/me/repo
     # or over HTTP(S) with a bearer token:
     DRAGONFLY_REMOTE_URL=https://hub.tailnet.ts.net:7821 DRAGONFLY_ACCESS_TOKEN=<token> \
       dragonfly proxy --path-map /workspace=/Users/me/repo
     ```

   - **Stdio bridge** (`--stdio`) for MCP clients that launch a local command:

     ```bash
     dragonfly proxy --stdio --remote unix:///run/dragonfly.sock --path-map /workspace=/Users/me/repo
     ```

   On each request, Dragonfly merges `--path-map` (`DRAGONFLY_PATH_MAPS`) with `X-Dragonfly-Path-Map` headers, rewrites inbound `project_path`/`path`/`file`/`path_prefix`/`changed_files`/`pointers[].key` arguments before indexing or searching, and rewrites host paths back to guest paths in response text.

### Pattern B: Federated Hub + Spoke (`--hub-url`, `--hub-token`)

When a remote sandbox, VM, or laptop has its own local checkout (and no shared filesystem with your central Dragonfly host), run a local **spoke** instance backed by a central **hub**:

```bash
DRAGONFLY_HUB_TOKEN=<token> dragonfly \
  --hub-url https://hub.tailnet.ts.net:7821 \
  --path-map /workspace=/home/coder/repo
```

- **Local code, shared state:** Code indexing and AST search (`index_files`, `get_context_capsule`, `get_file_context`, `get_project_map`, impact tools, `retrieve` code chunks) run locally on the spoke. Stateful tools—virtual context/CLM (`store_context`, `fetch_context`, `edit_context`, …), structured memory (`store_memory`, `recall_memory`, `forget_memory`), handoffs (`handoff`, `open_handoff`, `scratchpad`), docs (`search_docs`, `fetch_doc`, …), and `search_semantic(doc_type=doc)`—forward to the hub.
- **Hybrid `retrieve` & offload:** `retrieve` on the spoke combines local code chunks with hub `recall_memory` and `search_docs`, and oversized tool results offload to the hub via `store_context`.
- **Automatic `/embed` offload:** Unless `EMBED_BACKEND` is already set or `--hub-local-embed` (`DRAGONFLY_HUB_LOCAL_EMBED=true`) is passed, the spoke sets `EMBED_BACKEND=http` and routes `/embed` calls (including over `unix:///...`) to the hub so the spoke never loads local ONNX Runtime or model weights.
- **`/health` status:** Reports `"hub": {"enabled": true, "url": "..."}` and `"mcp_socket": "..."` when configured.

## Shell function (optional)

```bash
make install
```

Adds an `ast-mcp start|start-safe|supervise|stop|restart|status|health|log|build|dash` shell function (bash, zsh, fish). It also passes `install`, `uninstall`, `verify`, `backups`, `restore`, `version` (`--version`), and `hook` straight to the built binary, with their exit codes, so the [installer commands](#cli) below work from any directory. The function and the server both follow `AST_MCP_PORT` / `AST_DASHBOARD_PORT`.

## Connect your agents

The installer registers the MCP server and installs skills, rules or instruction blocks, and hooks (the search-first nudge, plus opt-in Claude Code handoff hooks) for **Claude Code, Cursor, OpenCode, Codex, Claude Desktop, VS Code, and JetBrains**. It is merge-only: it previews a per-file diff, backs up every file it changes, edits only its own entries and marker blocks, and preserves comments in JSONC and TOML. The exact files and keys per host are in [host-integration.md](host-integration.md).

### Dashboard

Settings → **Agent integration**: pick targets and components, **Preview** the diff, then **Apply**. Backups are listed with a Restore button. It registers the running server's actual MCP port.

### CLI

The CLI runs in-process against the same installer; the server does not need to be running. `ast-mcp` below is the [shell function](#shell-function-optional); without it, run the binary directly (`./ast-mcp` in the repo), which takes the same arguments.

```bash
ast-mcp install --target cursor --dry-run          # preview the diff, write nothing
ast-mcp install --target cursor --yes              # apply
ast-mcp install --target claude_code,codex --component mcp,rules --yes
ast-mcp install --target all --yes                 # every target; unsupported components are skipped
ast-mcp verify                                     # status table for every target
ast-mcp uninstall --target cursor --yes            # remove only what the installer added
ast-mcp backups                                    # list backups (newest first)
ast-mcp restore --yes 20261005-142233/%Users%me%.cursor%mcp.json
ast-mcp version
```

| Flag | Applies to | Meaning |
|---|---|---|
| `--target` | install, uninstall, verify | `claude_code`, `cursor`, `opencode`, `codex`, `claude_desktop`, `vscode`, `jetbrains`, or `all`. Repeatable or comma-separated. Required for install/uninstall; verify defaults to all. |
| `--component` | install, uninstall | `mcp`, `skills`, `rules`, `hooks` (comma list). Default: every supported component. `hooks` is the [search-first nudge](host-integration.md#search-first-nudge) (Claude Code, Cursor, OpenCode; offered while `feature_search_nudge` is on, the default) plus the Claude Code handoff hooks (only while `feature_handoff_hooks` is on; see [handoff.md](handoff.md#claude-code-hooks)). |
| `--dry-run` | install, uninstall | Print the diff and statuses without writing. |
| `--yes` | install, uninstall, restore | Apply. Without `--yes` or `--dry-run`, install/uninstall print the preview and exit 2. |
| `--mcp-url` | install, uninstall, verify | Register this URL verbatim. |
| `--mcp-port` | install, uninstall, verify | Register `http://127.0.0.1:<port>/mcp`. Default `$AST_MCP_PORT`, then 7821. Use it when the server runs with a non-default `--mcp-port`. |
| `--recheck` | install, uninstall | After applying while Claude Desktop is running, wait this long (default `10s`) and verify it did not undo the change; `0` skips. |
| `--skip-onnxruntime` | install | Don't install ONNX Runtime with `--yes` (see [ONNX Runtime](#onnx-runtime)). |
| `--replace-external` | install, uninstall | Replace externally managed skill or rule paths (for example a symlinked `~/.claude/skills/ast-context-cache`); a backup is taken first. |
| `--json` | all | Machine-readable output: `{"changes": [...], "status": [...], "warnings": [...]}` (`backups` prints the backup list). |

| Exit code | Meaning |
|---|---|
| 0 | OK (applied, previewed with `--dry-run`, or nothing to do) |
| 1 | Error (bad flags, unknown target, database unavailable) |
| 2 | Confirmation required: changes are pending; re-run with `--yes` |
| 3 | Conflict: a file changed since the preview, or a config file could not be parsed (nothing was written), or a running Claude Desktop undid the change during `--recheck` |
| 4 | Unsupported: every requested component is unsupported for a named target |

`ast-mcp hook <event>` is the command the installed Claude Code and Cursor hooks run; you don't call it yourself except to debug ([handoff.md](handoff.md#claude-code-hooks), [search-first nudge](host-integration.md#search-first-nudge)). To turn the nudge off without uninstalling, switch off `feature_search_nudge` in the dashboard (Settings → Features) or set `AST_FEATURE_SEARCH_NUDGE=false`.

### ONNX Runtime

The local `onnx` embedder (the default primary backend and the default aux catch-up backend) loads ONNX Runtime 1.25 or newer at run time. `ast-mcp install ... --yes` installs ONNX Runtime **1.31.0** into `<data dir>/lib/onnxruntime-1.31.0/` (`~/.astcache/lib/` by default) unless it is already there:

- It downloads the official `onnxruntime-<platform>-1.31.0.tgz` from the [microsoft/onnxruntime GitHub release](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0) for linux-x64, linux-aarch64 or osx-arm64, and refuses it unless its sha256 matches the digest pinned in `internal/ortinstall`.
- It extracts only the `libonnxruntime*` files into a temp directory and renames it into place. An older managed version stays on disk until the new one has loaded, and is removed then.
- A failed download or checksum is a warning, not an error: the editor install still completes and the output says `aux embedder unavailable: <reason>`. Pass `--skip-onnxruntime` to leave ONNX Runtime alone.
- Restart ast-mcp to load a newly installed runtime.

The server looks for the library in this order: `ONNXRUNTIME_LIB`, the `ast-mcp.ortlib` file `make build` writes next to the binary, the managed install, then `/usr/lib/libonnxruntime.so` (Linux) or `/opt/homebrew/lib/libonnxruntime.dylib` (macOS). `ast-mcp verify` prints which one it found, with its version and path, or why it is missing.

`/health` reports `aux_available`, `aux_unavailable_reason`, `onnxruntime_version`, `onnxruntime_path` and `onnxruntime_source`. In the dashboard, **Settings → Embedding** shows the runtime's state; when it is missing the aux worker controls are hidden and an **Install ONNX Runtime** button runs the same verified install (`POST /api/onnxruntime/install`, local clients or the access token, like other changes). An **Update** button appears when the managed install is older than the pinned version. Then use **Restart now**.

**Backups** live in `~/.astcache/backups/<YYYYMMDD-HHMMSS>/`, one file per modified path with `/` replaced by `%`. The newest 5 per file are kept (setting `installer_backup_keep`). `restore` backs up the current file before writing the old one back.

**Status values** reported by `verify` and the dashboard: `installed`, `outdated`, `modified_by_user`, `missing`, `not_installed`, `externally_managed`, `covered`, `unsupported`. See [host-integration.md](host-integration.md#status-values).

**Upgrading from 3.x.** Re-run the installer to repair pre-4.0 installs. The first 4.0 start re-checks the old install records; the first install (or the dashboard) prints the warnings once, and `verify` and the dashboard keep them until you dismiss them in the dashboard. In particular, the old Claude Code target could overwrite `~/.claude.json`, which Claude Code backs up in `~/.claude/backups/`. Close Claude Code before applying a change to `~/.claude.json`, and quit Claude Desktop before changing `claude_desktop_config.json`: both apps rewrite their file while running, and Claude Desktop drops the entry.

### Manual registration

If you prefer to edit config yourself, use the same entries the installer writes. Never add an `env` block to a URL entry: hosts apply `env` only to processes they launch, so it has no effect on an HTTP server. Set `AST_MCP_TIER` and friends on the `ast-mcp` process instead.

| Host | File | Entry |
|---|---|---|
| Claude Code | `~/.claude.json` (or `claude mcp add --transport http --scope user ast-context-cache http://127.0.0.1:7821/mcp`) | `"mcpServers": {"ast-context-cache": {"type": "http", "url": "http://127.0.0.1:7821/mcp"}}` |
| Cursor | `~/.cursor/mcp.json` | `"mcpServers": {"ast-context-cache": {"url": "http://127.0.0.1:7821/mcp"}}` |
| OpenCode | `~/.config/opencode/opencode.jsonc` (or `.json`) | `"mcp": {"ast-context-cache": {"type": "remote", "url": "http://127.0.0.1:7821/mcp", "enabled": true}}` |
| Codex | `~/.codex/config.toml` | `[mcp_servers.ast-context-cache]` then `url = "http://127.0.0.1:7821/mcp"` |
| VS Code | user `mcp.json` ("MCP: Open User Configuration") | `"servers": {"ast-context-cache": {"type": "http", "url": "http://127.0.0.1:7821/mcp"}}` |
| Claude Desktop | `claude_desktop_config.json` | `"mcpServers": {"ast-context-cache": {"command": "/abs/path/to/mcp-local", "args": ["bridge", "http://127.0.0.1:7821/mcp"]}}` (needs [mcp-local](https://github.com/coma-toast/mcp-local) with the `bridge` command), or `{"command": "npx", "args": ["-y", "mcp-remote", "http://127.0.0.1:7821/mcp"]}` |
| JetBrains AI Assistant | Settings → Tools → AI Assistant → Model Context Protocol (MCP) → Add, server level Global | `{"mcpServers": {"ast-context-cache": {"url": "http://127.0.0.1:7821/mcp"}}}` |

For agent instructions, paste the usage protocol [`rules/protocol.md`](../rules/protocol.md) into the host's global instructions file (for example `~/.claude/CLAUDE.md` or `~/.codex/AGENTS.md`), or for Cursor into Settings → Rules → User Rules. It is the single source the installer's `rules` component writes for every host.

## Tool tiers and feature flags

`AST_MCP_TIER` (`core` / `extended` / `complete`, default `complete`), `AST_MCP_CODE_MODE`, and `tools.json` (`AST_MCP_TOOLS_CONFIG`, default `~/.astcache/tools.json`) decide which tools agents see; they are read at server start. Feature flags (`AST_FEATURE_*`, or dashboard Settings → Features) switch whole features such as subagent handoff on and off live. See [README](../README.md#tool-tiers-and-per-tool-overrides) and [handoff.md](handoff.md#feature-flags).

## Dashboard

Visit `http://127.0.0.1:7830` for query statistics and token savings, index health, embeddings, memory and virtual context, handoff trees, settings (feature flags, agent integration), and Prometheus metrics at `/metrics`.

### Running in a container or VM

Inside an LXC container or a VM the dashboard can't read SMART data, because the disks belong to the hypervisor host. To see them on the disk card, run [smartctl_exporter](https://github.com/prometheus-community/smartctl_exporter) on the host and paste its `/metrics` URL into **Settings → Host disks**. [host-disk-health.md](host-disk-health.md) covers installing it (release binary, Docker, or Debian package), the root permission it needs, and keeping it off the internet.

## Troubleshooting

### "library 'tokenizers' not found" or `Undefined symbols ... tokenizers_version`

Usually a missing or **wrong-architecture** `libtokenizers.a` (e.g. arm64 lib on an Intel Mac). `make build` re-downloads when arch mismatches (`darwin-amd64` uses the `darwin-x86_64` release asset). To force:

```bash
make clean-tokenizer-lib download-tokenizer-lib
make build
```

### "aux embedder unavailable" or "Error loading ONNX shared library"

ast-mcp could not load ONNX Runtime, so the local `onnx` embedder (and the aux catch-up pool, which defaults to it) is off. Run `ast-mcp verify` to see which library path it tried. Install the managed runtime with `ast-mcp install --target <host> --yes` or **Settings → Embedding → Install ONNX Runtime**, then **Restart now**. A host without network access can point `ONNXRUNTIME_LIB` at an ONNX Runtime 1.25+ library instead. Remove a stale `ONNXRUNTIME_LIB` (for example in a systemd override), because it wins over the managed install.

### Model files missing

```bash
make download-model
```

### Port already in use

```bash
lsof -i :7821
# Kill the existing process, or move to another port: export AST_MCP_PORT=<port> before starting the
# server (ast-mcp install and the Claude Code hooks read it too), or pass --mcp-port to both.
```

### 403 `forbidden origin` / `forbidden host`

A browser page or proxy reached the server with an `Origin` or `Host` that is neither loopback nor trusted. Use `http://localhost:<port>` or `http://127.0.0.1:<port>`, or for deliberate remote access add the address to Settings → Network access (extra listen addresses or trusted hostnames; see [Remote access](#remote-access-tailscale)).

### 401 `unauthorized`

An access token is set and the request came from another machine without `Authorization: Bearer <token>` or a dashboard session. Add the header to the MCP client config, or sign in at `http://<address>:7830/login`. After the token is regenerated, update every remote client.

### The installer refuses to edit a file

A parse error (exit 3) means the existing config is not valid JSON, JSONC, or TOML; fix it and re-run. VS Code tolerates some invalid JSON that the installer will not rewrite; its error message includes the manual steps.
