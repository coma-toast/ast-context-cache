<p>
  <img src="docs/images/dragonfly-logo.svg" alt="Dragonfly logo" width="56" height="56" />
</p>

# Dragonfly *(formerly `ast-context-cache`)*

[![Release](https://img.shields.io/github/v/release/coma-toast/dragonfly)](https://github.com/coma-toast/dragonfly/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Context Reduction](https://img.shields.io/badge/Context%20Reduction-74.8%25-4ade80.svg)](#benchmarks--honest-trade-offs)
[![Compression](https://img.shields.io/badge/Compression-3.96x-38bdf8.svg)](#benchmarks--honest-trade-offs)

**Give AI coding agents the exact code they need in a fraction of the tokens.** Dragonfly is a local-first MCP server (tree-sitter AST + SQLite FTS5 + embeddings) that answers agents with ranked symbols, skeletons, virtual context (`ctx_*`), and subagent handoffs (`hof_*`) — working standalone with any LLM or provider, with optional **Dragonfly Engine** (Apple Silicon oMLX overlay) and `dragonfly optimize` for dynamic multi-order N-gram decoding. *(`ast-mcp` remains a backward-compatible binary alias and `~/.astcache/` remains supported alongside `~/.dragonfly/`.)*

![Dashboard overview](docs/images/dashboard-overview.png)

## Why Dragonfly

Without an AST index, agents read whole files, re-grep callers before edits, lose plans to chat compaction, and restart every subagent from zero. Dragonfly cuts waste at every step:

![Context Efficiency Benchmark](docs/images/benchmark-context-efficiency.svg)

| Instead of… | Dragonfly returns… | Saving |
|---|---|---|
| Reading whole files | Matching **symbols** via hybrid BM25 + vector search (`auto` mode: top 3 full, rest skeletons) | ~80% fewer tokens |
| Reading source to learn file shape | **Skeletons** only (`get_file_context`, `mode=skeleton`; e.g., `internal/selfupdate/selfupdate.go`: `1,293` vs `393` tok) | ~90% fewer tokens |
| Re-reading understood code | Your cached **summary** (`cache_summary` + `mode=summary`) | ~94% fewer tokens |
| Pre-edit caller greps | **`mode=edit`** (target source + callee skeletons) & impact checks (`get_impact_graph`, `diff_impact`, `check_deletion_safety`) | One call, exact blast radius |
| Noisy JSON, repeats, or weak hits | Compact **text** / `locations` output, **relevance floor** (`no_match` + `collapsed` tests/mocks), **self-offload** (`>2k` tok), & **session dedup** | 100% repeat skip, zero padding |
| Losing long plans to compaction | **Virtual context** (`store_context` / `fetch_context` `ctx_*`) + reversible in-place **`edit_context`** reporting `tokens_reclaimed` | Costs a ref, keeps paid quota |
| Subagents re-exploring parent reads | **Subagent handoff** (`handoff` / `open_handoff` / `scratchpad` `hof_*`) with snapshot + capped return summary | No repeated exploration |
| Repeated doc fetches & raw JSON | Local **doc cache** (`search_docs` / `fetch_doc`) & **code mode** (`execute_code` JS sandbox) | Answer only, no raw dumps |

The four code tools (`get_context_capsule`, `search_semantic`, `get_file_context`, `retrieve`) accept `output=text|json|locations`:

````text
get_context_capsule(query="load_model", project_path="/repo")
→ get_context_capsule "load_model" · 2 results · 75 tok
  ### clients.py:2-3 method LlamaCppClient.load_model (full)
  ```python
  def load_model(self, name):
      return 'llama'
  ```

get_context_capsule(query="load_model", project_path="/repo", output="locations")
→ get_context_capsule "load_model" · 2 results · 38 tok
  clients.py:2-3 method LlamaCppClient.load_model 0.0328
  clients.py:7-8 method OMLXClient.load_model 0.0323
````

Responses are byte-stable: variable timings, pipeline counts, and cache hits live in `_meta["ast-context-cache/stats"]` (`debug=true` keeps them in the body; stub formats in [docs/stubs.md](docs/stubs.md)). Measured savings use `tokens_saved = max(0, full_source_baseline − tokens_returned) + dedup_skips`, tracked separately from virtual context/memory and a conservative `±20`-line baseline floor ([token savings tracking](docs/USAGE.md#token-savings-tracking), [relevance floor](docs/USAGE.md#relevance-floor)).

## How It Works

![Dragonfly and Dragonfly Engine Architecture](docs/images/dragonfly-architecture.svg)

1. **Dragonfly Core (standalone, works with any LLM):** Serves MCP (`:7821`) and the React dashboard + Prometheus `/metrics` (`:7830`) over tree-sitter ASTs, SQLite WAL (`index.db`, `context.db`, `usage.db`), and embeddings — returning symbols, skeletons, `ctx_*` notes, `hof_*` handoffs, `mem_*` memory, and impact graphs. Shows a `Standalone` badge when no Engine URL is configured.
2. **Native Go Optimizer (`dragonfly optimize`):** Scans repositories to rank repeated code tokens (`analyze`), standardize noisy naming patterns (`apply`), and push safe non-secret corpus patterns (`prewarm`) in `<1s` (`0.81s` cold / `0.18s` warm on 1,000 files at `44.7 MiB` RSS).
3. **Dragonfly Engine (optional Apple Silicon MLX overlay):** Extends oMLX with adaptive block-aware N-gram speculative decoding, hit-weighted TTL extension, miss pruning, and live telemetry streamed to Dragonfly's dashboard.

## Quick Start & Editor Setup

### From a release

Every merge to `main` publishes a [release](https://github.com/coma-toast/dragonfly/releases) for macOS (Apple Silicon) and Linux (`amd64`/`arm64`) — see [install from a release](docs/INSTALL.md#install-from-a-release):

```bash
tar -xzf dragonfly_<version>_darwin_arm64.tar.gz
./dragonfly --version
```

The local ONNX embedder needs ONNX Runtime (`dragonfly install --target <host> --yes` installs a checksum-verified copy under `~/.dragonfly/lib/`; [ONNX Runtime](docs/INSTALL.md#onnx-runtime)) and model files.

### From source

**Prerequisites:** Go 1.25+ with CGO enabled, and Homebrew on macOS (for `onnxruntime`).

```bash
git clone https://github.com/coma-toast/dragonfly.git && cd dragonfly
make setup && make run
```

Servers bind to loopback only (`http://127.0.0.1:7821/mcp` and `http://127.0.0.1:7830`); for Tailscale/LAN access, see [remote access](docs/INSTALL.md#remote-access-tailscale), or for Docker/`sbx` sandboxes and federated Hub/Spoke mode see [sandbox & remote access](docs/INSTALL.md#sandbox--remote-access-docker-sbx-and-hub-mode).

### Connect your editor

```bash
dragonfly install --target cursor --dry-run     # preview per-file diff
dragonfly install --target cursor --yes         # apply (pass --server-name dragonfly on new installs)
dragonfly verify                                # check every host
```

Supports 7 targets (`claude_code`, `cursor`, `opencode`, `codex`, `claude_desktop`, `vscode`, `jetbrains`, or `all`) and 4 components (`mcp`, `skills`, `rules`, `hooks` — including opt-in [Claude Code hooks](docs/handoff.md#claude-code-hooks)). Full CLI & host reference: [connect your agents](docs/INSTALL.md#connect-your-agents), [host integration](docs/host-integration.md), [`AGENTS.md`](AGENTS.md), and [`skills/usage/SKILL.md`](skills/usage/SKILL.md).

Manual registration uses a URL entry (never add an `"env"` block — set env vars on the server process instead):

```json
{
  "mcpServers": {
    "dragonfly": { "url": "http://127.0.0.1:7821/mcp" }
  }
}
```

## Capabilities

![Capabilities Beyond Token Savings](docs/images/capabilities-beyond-tokens.svg)

### Code Intelligence & Search

| Capability | Details |
|---|---|
| **Token-efficient search** | `get_context_capsule`, `search_semantic`, `get_file_context`, and RAG `retrieve` (code + docs + memory) with `auto`/`skeleton`/`summary`/`full`/`edit` modes, relevance floor, session dedup, and path/language/kind filters |
| **Impact & safety** | `get_impact_graph`, `diff_impact` (branch or GitHub PR), `check_symbol_exists`, and `check_deletion_safety` before edits or deletes |
| **Languages & analysis** | Python, JS/JSX, TS/TSX, Go, Bash, Fish, YAML; dead-code and cyclomatic complexity analysis |
| **Code mode & doc cache** | `execute_code` JS sandbox (`scripts/code-mode/`) and `search_docs` / `fetch_doc` locally cached library docs refreshed weekly |

### Context, Memory & Delegation

| Capability | Details |
|---|---|
| **Virtual context & functions** | `store_context`, `fetch_context`, `search_context`, `edit_context` (in-place reversible edits; [docs](docs/context-edit.md)), `flush_context`, plus reusable `define_context_fn` / `apply_context_fn` ([docs](docs/context-fn.md)) |
| **Structured memory & KV repair** | `store_memory`, `recall_memory`, `forget_memory` (`mem_*` temporal facts/procedures), and `report_kv_repair_event` golden archives |
| **Subagent handoff** | `handoff`, `open_handoff`, `scratchpad` with snapshot briefs, capped return summaries, and advisory claims for up to 16 parallel children ([docs](docs/handoff.md)) |
| **Pi integration (`@dragonfly/pi`)** | Coding-agent extension in [`integrations/pi-ade`](integrations/pi-ade/README.md) with symbol codec expansion, tool offload/pruning, pinned memory, and Engine knobs |

### Runtime & Operations

| Capability | Details |
|---|---|
| **File watcher & spaces** | Single FSEvents stream on macOS (`fsnotify` elsewhere); `wtg` sibling vector/symbol reuse and multi-checkout space roots ([docs](docs/spaces-indexing.md)) |
| **Dormant projects** | Drops index after 14d idle (90d pinned, never for base clones) while keeping notes, memory & handoffs; wakes on next call ([docs](docs/spaces-indexing.md#dormant-projects-and-retention), [glossary](GLOSSARY.md)) |
| **Embeddings & queue** | ONNX, Ollama, HTTP, OpenAI/LiteLLM, and Docker Model Runner with an auxiliary catch-up pool and priority queue ([docs](docs/embedding-backends.md)) |
| **Dashboard & hardening** | `:7830` React UI, instance name & custom favicon, [host disk health](docs/host-disk-health.md), bearer-token remote access, Prometheus `/metrics`, `log/slog` |

## Benchmarks & Honest Trade-Offs

| Suite & Model | Key Measured Results | Source |
|---|---|---|
| **Standalone MCP Context Efficiency** (`Qwen3.8-27B-Q4_K_M`) | **`-74.8%`** total prompt tokens (`146,136 → 36,890`), **`3.96x`** compression, **`-88.4%`** blast-radius tokens, **`-64.5%`** compaction/handoff tokens, `<25ms` warm search | [`dragonfly-4way-report.md`](docs/benchmarks/dragonfly-4way-report.md) |
| **Adaptive Engine + `pi-ade` 3-Stage DeepSWE** (`Qwen4-35B-A3B-oQ4e-mtp`, DFlash2-aware) | **`1/3`** full Docker pass vs `0/3` Stock, **`-22.0%`** standard tool calls (`450 → 351`), **`-17.3%`** uncached input tokens, **`-4.5%`** Indexed wall time (`5,514s → 5,264s`); live micro-bench **`+12.8% / +15.2%`** (`107.01` TPS Turn 2) | [`dragonfly-pi-ade-report.md`](docs/benchmarks/dragonfly-pi-ade-report.md) |
| **Fixture Token Bench** (`make bench-tokens`, 27 scenarios) | `32,564 → 6,666` tokens (4.x JSON → 5.0 text + relevance floor) with **`0`** lost expected hits | `internal/tokenbench` |

- **Mixed-turn TPS gap vs Stock DFlash2 (`-4.6% / -6.8%`):** On `Qwen4-35B` + `DFlash2` (`block=7`), neural drafting remains faster on mixed reasoning/editing turns (`64.62` Fresh / `63.17` Indexed vs `67.76` Stock TPS) than `38–39%` repo N-gram acceptance.
- **Cold Turn-1 TTFT & Go `prewarm` gap:** Turn-1 TTFT spiked to `13.42s` Fresh / `6.38s` Indexed before settling to `~2.9s` multi-turn (`2.93s` / `2.90s`), and `prewarm` loaded `29,620` Python entries on `fastapi` vs `0` on Go repos (`abs`, `expr`).
- **Standalone `exp_off` parity:** With Engine N-gram drafting off (`exp_off`), Dragonfly Engine beat Stock oMLX (`61.41` vs `59.04` TPS, `0/3` timeouts, `6/6` `abs` PASS, `137/137` `fastapi` F2P) — adding zero standalone overhead.

## Screenshots

![Dragonfly Engine Connected](docs/images/dragonfly-engine-connected.png)

![Dragonfly Engine Standalone](docs/images/dragonfly-engine-standalone.png)

<details>
<summary>More dashboard screenshots (Index, Memory, Embeddings, Settings)</summary>

![Index & runtime](docs/images/dashboard-overview-index-runtime.png)

![Memory](docs/images/dashboard-memory.png)

![Embeddings](docs/images/dashboard-embeddings.png)

![Settings](docs/images/dashboard-settings.png)

</details>

Screenshots render from Storybook fixtures (`make dashboard-screenshot`, `make verify-stories`, `make storybook` on port `6008`).

## Operations Reference

### Tool tiers & per-tool overrides

| Tier | Typical tools |
|---|---|
| **core** | Search, maps, docs, `retrieve`, impact checks (`get_impact_graph`, `diff_impact`, `check_symbol_exists`, `check_deletion_safety`), context **read**, `recall_memory`, and handoff (`handoff` / `open_handoff` / `scratchpad`) |
| **extended** | + indexing, `set_project_retention`, `store_context` / `edit_context` / memory write, analysis, doc-source management (`define_context_fn` / `apply_context_fn` behind `feature_context_fn`) |
| **complete** | + `execute_code` |

`AST_MCP_TIER` (default `complete`), `AST_MCP_CODE_MODE`, and `DRAGONFLY_MCP_TOOLS_CONFIG` / `AST_MCP_TOOLS_CONFIG` (`~/.dragonfly/tools.json`, falling back to `~/.astcache/tools.json`) are read at startup; feature flags apply live. A tool is listed only when its flag, `tools.json`, and tier all allow it ([`AGENTS.md`](AGENTS.md#tool-tiers-server-policy), [`skills/tools.json.example`](skills/tools.json.example), [`docs/handoff.md`](docs/handoff.md#feature-flags)).

### Upgrading & rename migration

Settings → **Updates** installs releases in place (`dragonfly.prev` backup), and **Restart now** quiesces and restarts (`AST_RESTART_STRATEGY`: `exec`/`spawn`/`exit`; [`docs/INSTALL.md`](docs/INSTALL.md#restarting)). From source: `git pull && make build`.

> **Upgrading from `≤ v5.0.43` (before the `ast-context-cache` → `dragonfly` repo rename):** Run the bridge script once to update binaries and config cleanly:
> ```bash
> curl -fsSL https://raw.githubusercontent.com/coma-toast/dragonfly/main/scripts/update.sh | bash -s -- --target /path/to/dragonfly
> ```
> Details: [`docs/MIGRATING.md#upgrading-across-the-dragonfly-rename--v5043--v5044`](docs/MIGRATING.md#upgrading-across-the-dragonfly-rename--v5043--v5044).

### Running continuously

- **Shell function:** `make install` provides `dragonfly start | supervise | stop | restart | status | health | log | build | dash` (plus `install`/`verify` from any directory, with a legacy `ast-mcp` alias).
- **Docker:** `docker compose -f docker/dragonfly/compose.yml up -d --build` ([`docker/dragonfly/README.md`](docker/dragonfly/README.md)).
- **Multi-server supervisor:** **[mcp-local](https://github.com/coma-toast/mcp-local)** manages several MCP servers and merges host configs.

<details>
<summary>Environment variables & platform build notes (Linux, cross-platform)</summary>

Non-empty env vars override matching dashboard settings. Newer `DRAGONFLY_*` aliases take precedence over `AST_*` where listed (e.g., `DRAGONFLY_MCP_PORT`, `DRAGONFLY_MCP_TOOLS_CONFIG`, `DRAGONFLY_FEATURE_*`). Embedding backend variables: [`docs/embedding-backends.md`](docs/embedding-backends.md).

| Variable | Description | Default |
|---|---|---|
| `ONNXRUNTIME_LIB` | ONNX Runtime library path (1.25+) | Sidecar → managed install → system ([order](docs/INSTALL.md#onnx-runtime)) |
| `MODEL_DIR` / `DB_PATH` | Model directory / base DB path | `./model` / `~/.dragonfly/usage.db` (`~/.astcache/` fallback) |
| `EMBED_AUX_BACKEND` / `EMBED_AUX_WORKERS` / `EMBED_AUX_ONNX_PROVIDER` | Auxiliary catch-up pool & ONNX device (`auto`, `coreml-ane`, `coreml-gpu`, `cuda`, `cpu`) | `onnx` / `0` / unset (`EMBED_ONNX_PROVIDER`) |
| `EMBED_QUEUE_PENDING_CAP` / `_HIGH_CAP` / `_LOW_CAP` | Embed channel caps (`1–1024`, `1–1024`, `1–16384`) | `128` / `128` / `2048` |
| `AST_CONTEXT_MAX_*` / `AST_CONTEXT_LIMIT_POLICY` | Virtual context quotas & eviction policy | See `AGENTS.md` / Settings |
| `AST_LISTEN` / `AST_LISTEN_EXTRA` / `AST_TRUSTED_HOSTS` / `AST_ACCESS_TOKEN` | Bind IP, extra Tailscale/LAN IPs, allowed `Host`/`Origin`, bearer token | `127.0.0.1` / unset / unset / unset |
| `AST_INSTANCE_NAME` / `AST_INSTANCE_FAVICON_COLOR` / `_BADGE` | Tab title, login scope, custom favicon color & 1–2 char badge | Unset (Settings value) |
| `DRAGONFLY_MCP_PORT` (`AST_MCP_PORT`) / `AST_DASHBOARD_PORT` | MCP & dashboard HTTP ports | `7821` / `7830` |
| `DRAGONFLY_MCP_SOCKET` / `DRAGONFLY_PATH_MAPS` | Unix domain socket listener & `guest=host` path maps (`AST_*` fallback) | Unset / unset |
| `DRAGONFLY_HUB_URL` / `DRAGONFLY_HUB_TOKEN` / `DRAGONFLY_HUB_LOCAL_EMBED` | Pattern B hub URL, bearer token, and keep-local-embedder flag (`AST_*` fallback) | Unset / unset / `false` |
| `DRAGONFLY_REMOTE_URL` (`AST_REMOTE_URL`) | Upstream `--remote` URL for `dragonfly proxy` | Unset |
| `AST_LOG_FORMAT` / `AST_LOG_LEVEL` | `log/slog` format (`text`\|`json`) & level | `text` / `info` |
| `AST_GITHUB_TOKEN` (`GITHUB_TOKEN`) | Optional GitHub token for Settings → Updates | Unset |
| `AST_MCP_TIER` / `AST_MCP_CODE_MODE` / `DRAGONFLY_MCP_TOOLS_CONFIG` (`AST_MCP_TOOLS_CONFIG`) | Tool tier, `execute_code` switch, `tools.json` path | `complete` / on / `~/.dragonfly/tools.json` |
| `DRAGONFLY_FEATURE_*` (`AST_FEATURE_*`) / `AST_HANDOFF_*` | Feature-flag locks & handoff caps ([docs](docs/handoff.md#settings-and-limits)) | Unset / see docs |
| `AST_RELEVANCE_MIN_RELATIVE` / `_VECTOR_MIN` / `_COVERAGE_MIN` | Relevance floor thresholds ([tuning](docs/USAGE.md#relevance-floor)) | `0.7` / `0.45` ONNX (`0.30` other) / `0.5` |

- **Linux:** Install ONNX Runtime 1.25+ (`libonnxruntime-dev` or [releases](https://github.com/microsoft/onnxruntime/releases)) before `make setup`.
- **Cross-platform build:** `make download-tokenizer-lib` fetches prebuilt `libtokenizers.a` for your `GOOS`/`GOARCH` from [daulet/tokenizers](https://github.com/daulet/tokenizers/releases).

</details>

## Documentation

| Document | Topic | Document | Topic |
|---|---|---|---|
| [`AGENTS.md`](AGENTS.md) | Agent workflow, tool tiers & conventions | [`docs/embedding-backends.md`](docs/embedding-backends.md) | ONNX, Ollama, HTTP, OpenAI & DMR backends |
| [`docs/INSTALL.md`](docs/INSTALL.md) | Releases, ONNX Runtime, Tailscale & restarts | [`docs/host-disk-health.md`](docs/host-disk-health.md) | Proxmox/VM host `smartctl_exporter` integration |
| [`docs/USAGE.md`](docs/USAGE.md) | Tools, token savings tracking & relevance floor | [`docs/MIGRATING.md`](docs/MIGRATING.md) | Upgrade notes (3.0, 4.0, 5.0 & rename bridge) |
| [`docs/host-integration.md`](docs/host-integration.md) | Exact config files & keys for 7 agent hosts | [`docs/stubs.md`](docs/stubs.md) | `ctx_*`, `hof_*`, and offload stub grammars |
| [`docs/handoff.md`](docs/handoff.md) | Subagent handoffs, scratchpad, flags & hooks | [`docs/symbol-codec.md`](docs/symbol-codec.md) | Symbol codec design & legend compression |
| [`docs/context-edit.md`](docs/context-edit.md) | In-place reversible virtual context edits | [`integrations/pi-ade/README.md`](integrations/pi-ade/README.md) | `@dragonfly/pi` Pi coding-agent extension |
| [`docs/context-fn.md`](docs/context-fn.md) | Reusable virtual context transforms | [`GLOSSARY.md`](GLOSSARY.md) | Domain terms, ledgers & retention definitions |
| [`docs/spaces-indexing.md`](docs/spaces-indexing.md) | `wtg` worktree reuse, space roots & dormancy | | |

## License

[MIT](LICENSE) © coma-toast
