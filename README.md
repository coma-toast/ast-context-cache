<p>
  <img src="docs/images/dragonfly-logo.svg" alt="Dragonfly logo" width="56" height="56" />
</p>

# Dragonfly *(formerly `ast-context-cache`)*

[![Release](https://img.shields.io/github/v/release/coma-toast/dragonfly)](https://github.com/coma-toast/dragonfly/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Context Reduction](https://img.shields.io/badge/Context%20Reduction-74.8%25-4ade80.svg)](#benchmarks--context-efficiency)
[![Compression](https://img.shields.io/badge/Compression-3.96x-38bdf8.svg)](#benchmarks--context-efficiency)

**Give AI coding agents the code they need in a fraction of the tokens — and optionally accelerate local Apple Silicon MLX decoding.** Dragonfly is a local-first MCP server that indexes your repos with tree-sitter and answers agents with symbols, signatures, and summaries instead of whole files, while keeping plans alive across compaction (`ctx_*`) and handing subagents what their parent already read (`hof_*`). Everything runs locally on your machine: **Dragonfly works cleanly standalone with any model or provider**, and optionally connects to **Dragonfly Engine** (our oMLX inference overlay) for dynamic multi-order 3..8-gram speculative decoding and repo pattern optimization (`dragonfly optimize`). *(`ast-mcp` remains a backward-compatible binary alias.)*

![Dashboard overview](docs/images/dashboard-overview.png)

## How It Works

![Dragonfly and Dragonfly Engine Architecture](docs/images/dragonfly-architecture.svg)

1. **Dragonfly Core (standalone, works with any LLM):** Indexes codebases with tree-sitter + SQLite FTS5 + ONNX embeddings (`:7821`), returning ranked symbol hits, skeletons, virtual context refs (`ctx_*`), handoff snapshots (`hof_*`), structured memory (`mem_*`), and impact graphs. When no Engine URL is configured, the operator dashboard (`:7830`) shows `Standalone`.
2. **Native Go N-Gram Optimizer (`dragonfly optimize`):** Scans a repository to rank high-value repeated code tokens (`analyze`), rewrite/standardize noisy naming patterns (`apply`), and push safe non-secret corpus patterns to an Engine (`prewarm`) in `<1s` (`0.81s` cold / `0.18s` warm on 1,000 files at `44.7 MiB` RSS).
3. **Dragonfly Engine (optional Apple Silicon MLX overlay):** Extends oMLX with a dynamic, hit-weighted `3..8-gram` table that learns repo-specific sequences during decode, extends TTL on verified hits, prunes misses, and streams per-order telemetry back to Dragonfly's dashboard.

## How it saves tokens

An agent without it reads whole files, greps, re-reads the same code after compaction, and starts every subagent from zero. Each of those is a place ast-context-cache cuts tokens:

| Instead of… | ast-context-cache returns… | Typical saving |
|---|---|---|
| Reading a whole file to find one function | The matching **symbols**, ranked by hybrid BM25 + vector search | Only what matched, not the file around it |
| Reading full source to learn a file's shape | A **skeleton**: signatures and types only (`get_file_context`, `mode=skeleton`) | ~90% fewer tokens |
| Re-reading code you've understood | Your cached **summary** of it (`cache_summary`, then `mode=summary`) | ~94% fewer tokens |
| Full source for every search hit | **`auto` mode**: full source for the top 3 hits, skeletons for the rest | ~80% fewer tokens |
| Full source plus a grep for each function it calls, before an edit | **`mode=edit`**: the target's exact source and skeletons of its callees | One call, only the signatures it needs |
| Loose hits padding out a weak search | The **relevance floor**: hits far below the top score are withheld (and counted), a weak query returns `no_match` with a hint, and test, mock, vendored and duplicate hits fold into one `collapsed` line | No tokens spent on near-misses |
| A JSON envelope around every hit | **Text output** (default): a summary line, then a `### file:lines kind name (mode)` heading and fenced block per symbol; `output=locations` for one line per hit, `output=json` for the structured body | No keys, escapes or stats in the model's context |
| A search result that floods the context | **Self-offload**: a result over 2k tokens comes back as its top hits plus a `[ctx_… <tool> <target>, <N> tok — head shown, fetch_context for all]` stub | The rest costs a ref until it's needed |
| Sending the same symbol twice in a conversation | Nothing: **session dedup** skips symbols already returned to that `session_id` | 100% of the repeat |
| Grepping callers before an edit | **Impact checks** (`get_impact_graph`, `diff_impact`, `check_deletion_safety`) list exactly what depends on a symbol | One answer instead of many reads |
| Losing a long plan to chat compaction, then rebuilding it | **Virtual context**: `store_context` keeps the plan on disk behind a short `ctx_*` ref; `fetch_context` brings it back | The plan costs a ref until it's needed |
| Rewriting a stored note by flushing and re-storing it | **`edit_context`** edits it in place — same ref, reversible, and it reports `tokens_reclaimed` | The ref and the quota already paid for |
| A subagent re-exploring what its parent already read | **Subagent handoff**: a snapshot of the parent's findings behind one `[handoff hof_…]` stub, and a capped summary back | No repeated exploration |
| Fetching library docs from the web each time | **Doc cache**: `search_docs` / `fetch_doc` serve docs from a local full-text index | No repeated fetches |
| Pasting raw search JSON into the chat | **Code mode**: `execute_code` runs a script over the results and returns only its output | Only the answer |

For example, `internal/selfupdate/selfupdate.go` in this repo costs 1,293 tokens read as a file and 393 as a skeleton.

The four code tools (`get_context_capsule`, `search_semantic`, `get_file_context`, `retrieve`) take `output=text|json|locations`:

````text
get_context_capsule(query="load_model", project_path="/repo")
→ get_context_capsule "load_model" · 2 results · 75 tok
  ### clients.py:2-3 method LlamaCppClient.load_model (full)
  ```python
  def load_model(self, name):
      return 'llama'
  ```
  …

get_context_capsule(query="load_model", project_path="/repo", output="locations")
→ get_context_capsule "load_model" · 2 results · 38 tok
  clients.py:2-3 method LlamaCppClient.load_model 0.0328
  clients.py:7-8 method OMLXClient.load_model 0.0323
````

Responses are byte-stable: timings, pipeline counts and cache hits go in the result's `_meta["ast-context-cache/stats"]` (`debug=true` keeps them in the body), so identical calls return identical text. Stub formats are in [docs/stubs.md](docs/stubs.md).

Every search response reports what it saved (`tokens_saved`, `tokens_used`, and the full-source baseline, in the `output=json` body), and the dashboard totals it, so savings are measured rather than claimed:

```
tokens_saved = max(0, full_source_baseline − tokens_returned) + dedup_skips
```

`tokens_returned` is counted on the text actually sent, after rendering and offload. The dashboard keeps separate ledgers: **compression** (the formula's first term) and **dedup** make up Tokens saved; a **conservative** figure measures against each symbol ± 20 lines instead of the full file context, as a floor; and **virtual** context and memory (tokens stored, fetched and recalled) are tracked apart and never counted as savings. Definitions: [docs/USAGE.md](docs/USAGE.md#token-savings-tracking).

The token benchmark (`make bench-tokens`, `internal/tokenbench`) runs fixed queries against a small fixture repo and fails if any expected hit goes missing. On that fixture the 27 scenarios came to 32,564 tokens in 4.x JSON and 6,666 in 5.0 text with the relevance floor, with no expected hit lost. These are fixture numbers, not a promise for your repo. Floor defaults and how to tune them for your embedder: [docs/USAGE.md](docs/USAGE.md#relevance-floor).

## Benchmarks & Context Efficiency

### 1. Standalone MCP Context Efficiency (`ast-context-cache` Layer)

Rigorous A/B simulation comparing standard LLM coding agent search workflows (whole-file reads, broad regex greps, raw chat context) against the local AST Context Engine across 5-turn complex feature synthesis tasks (Megabonk 2D Survivors and Gary Busey SVG). Measured live against `Qwen3.8-27B-Q4_K_M` (MBP oMLX local inference).

![Context Efficiency Benchmark](docs/images/benchmark-context-efficiency.svg)

| Metric | Baseline (Find + Grep + Read) | ast-context-cache MCP | Improvement |
|--------|-------------------------------|-----------------------|-------------|
| **Total Prompt Tokens** | 146,136 tokens | 36,890 tokens | **-74.8% (-109,246 tok)** |
| **Compression Ratio** | 1.0x (uncompressed) | **3.96x** | **~4x less context window** |
| **Blast Radius / Safety** | 58,628 tokens | 6,791 tokens | **-88.4% (-51,837 tok)** |
| **Compaction & Handoff** | 22,709 tokens | 8,096 tokens | **-64.5% (-14,613 tok)** |
| **Warm Search Latency** | Multi-second OS reads | **&lt; 25ms** | **Sub-millisecond AST lookup** |
| **Local Model TPS** | Constrained by 140k+ prompt | **22.4 tok/s (1.2s TTFT)** | **Fast local generation** |

### 2. Dragonfly + Dragonfly Engine 4-Way DeepSWE Benchmarks (Honest Trade-Offs)

To measure both benefits and real end-to-end costs, we ran a 4-way comparison on **DeepSWE** (`abs-stepped-slices`, `expr-try-catch-errors`, `fastapi-deprecation-response-headers`) using `Qwen4-35B-A3B-oQ4e-mtp` (`--thinking low`, `1,800s` agent cap, `600s` Docker verifier cap, post-VLM fix `461f0670` & post-prewarm fix `66f6c94`).

![4-Way Benchmark Overview](docs/images/benchmark-4way-overview.png)

| Arm | Avg TPS | vs Exp OFF | Avg TTFT | Timeouts | `abs` F2P | `fastapi` F2P (Wall) | Saved Decode Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock oMLX** *(control)* | `59.04` | `-3.9%` | `3.80s` | `1/3` | `5/6` (`83.3%`) | `134/137` (`1,281s`) | `—` |
| **Dragonfly Engine (Exp OFF)** | **`61.41`** | — | **`3.66s`** | **`0/3`** | **`6/6` PASS** | `137/137` (`689s`) | `0` *(off)* |
| **Dragonfly Fresh (`3..8-gram`)** | `54.10` | `-11.9%` | `4.28s` | `1/3` | `2/6` (`66.7%`) | `137/137` (**`660s`**) | `11,502 / 40,121` (`28.7%`) |
| **Dragonfly Indexed (Prewarm)** | `43.37` | `-29.4%` | `7.01s` | `1/3` | **`6/6` PASS** | `134/137` (`1,531s`) | `11,898 / 42,240` (`28.2%`) |

![Per-Order 3..8-Gram Profile](docs/images/benchmark-ngram-orders.png)

| What Works Well | Honest Negatives & Root Causes |
|---|---|
| **Zero overhead standalone:** `dragonfly_exp_off` beat `stock_omlx` (`61.41` vs `59.04` TPS, `0/3` timeouts, `6/6` PASS on `abs`, `137/137` F2P on `fastapi`). | **Net TPS regression today:** Active `3..8-gram` drafting dropped TPS `-11.9%` (`fresh`) and `-29.4%` (`indexed`) vs `exp_off` because `3..5-grams` fired `71–77%` of proposals at `~28%` token accept, burning verify compute. |
| **Real 8-gram upside:** `Fresh` + `Indexed` saved `23,400` decode steps (`58–59%` verify hit rate), `8-gram` averaged `5.7–6.2` tok/hit, and a repeated-pattern VLM test ran **2.1× faster** (`3.23 → 10.5` tok/cycle). | **Indexed TTFT spike (`7.01s` vs `3.66s`):** Per-turn `ast_draft_texts` re-tokenized/re-ingested every chat turn, plus ~`30k`-entry Python dict lookup overhead. |
| **Fast native Go optimizer & task wins:** `dragonfly optimize` scans 1,000 files in `0.81s` (`<1s` prewarm of ~29.5k entries); `fresh` finished `fastapi` fastest (`660s`). | **Harness & test caveats:** `pi` recorded `ast_tool_calls = 0` across all 4 arms; `expr` timed out at `600s` under Docker `linux/amd64` emulation on all 4 arms; the 4-way Creative Bench (`83.8–100.0` auto) ran prior to the VLM fix (`requests_served = 0`). |

→ Full per-task tables, Creative Bench caveat & queued fixes: **[`docs/benchmarks/dragonfly-4way-report.md`](docs/benchmarks/dragonfly-4way-report.md)** · **[`dragonfly-4way-summary.json`](docs/benchmarks/dragonfly-4way-summary.json)** · Live hostit dashboard: **[`llm-bench/deepswe.html`](https://llm-bench.apps.ts.jasondale.me/deepswe.html)** · Demo walkthrough video: **[`dragonfly-demo.mp4`](https://llm-bench.apps.ts.jasondale.me/dragonfly-demo.mp4)**

### 3. Follow-Up: Adaptive DFlash2-Aware N-Gram + `pi-ade` (3-Stage DeepSWE)

To address the fixed `3..8-gram` TPS drop and `7.01s` indexed TTFT spike, we added progressive block-aware adaptive drafting (`3 → 5 → 7 → 11 → 15` with `min_block=7` gating for DFlash2, SHA-256 `ast_draft_texts` dedup, and incremental prompt chunk ingestion) and re-ran DeepSWE (`900s / 1,200s / 900s` 3-stage pipeline) with **`pi-ade`** exposing Dragonfly MCP tools directly.

![Adaptive DFlash2-Aware + pi-ade Benchmark](docs/images/benchmark-adaptive-pi-ade.png)

| Arm | Full Passes | F2P | Avg TPS | Multi-Turn TTFT | Turn-1 TTFT | Wall Time | AST / Std Tools | N-Gram Token Accept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock oMLX (3-Stage)** | `0/3` | `217/222` | **`67.76`** | `2.91s` | **`2.51s`** | `5,514s` | `0 / 450` | `—` |
| **Dragonfly Adaptive Fresh + `pi-ade`** | **`1/3`** (`abs`) | **`220/222`** | `64.62` (`-4.6%`) | `2.93s` | `13.42s` | `5,727s` | **`64 / 394`** | `38.3%` *(hit `72.8%`)* |
| **Dragonfly Adaptive Indexed + `pi-ade`** | **`1/3`** (`abs`) | `218/222` | `63.17` (`-6.8%`) | **`2.90s`** | `6.38s` | **`5,264s`** (`-4.5%`) | `55 / 351` | **`39.3%`** *(hit `73.8%`)* |

| What Improved | Honest Negatives & Remaining Trade-Offs |
|---|---|
| **Strong recovery over fixed `3..8-gram`:** Indexed TPS rose **`+45.7%`** (`43.37 → 63.17`), Fresh rose **`+19.4%`** (`54.10 → 64.62`), multi-turn TTFT dropped `7.01s → 2.90s`, and order `3..4` noise dropped to **`0.0%`**. | **TPS gap vs Stock DFlash2 (`-4.6%` / `-6.8%`):** With `Qwen4-35B` + `DFlash2` (`block=7`), neural drafting remains faster on mixed reasoning/editing turns than `38–39%` repo N-gram acceptance. |
| **Agent quality & context efficiency (`pi-ade`):** Both adaptive arms achieved **`1/3` full Docker pass** vs `0/3` Stock, cut standard tool calls **`-22.0%`** (`450 → 351`), cut uncached input tokens **`-17.3%`**, used **`6/6` `hof_*` handoffs**, and cut Indexed wall time **`-4.5%`** (`-30.6%` on `expr`). | **Cold Turn-1 TTFT & Go `prewarm` gap:** Turn-1 TTFT spiked to `13.42s` Fresh (`26.77s` on `abs`) / `6.38s` Indexed before settling to `~2.9s`; `prewarm` loaded `29,620` Python entries on `fastapi` but **`0`** on Go repos (`abs`, `expr`). |
| **Cross-request code reproduction upside:** In live micro-benchmarks (`verify_adaptive_micro.py`), Adaptive beat Baseline **`+12.8%`** (`83.56` TPS) on Turn 1 and **`+15.2%`** (**`107.01` TPS**, `75.6%` accept) on Turn 2. | **Remaining Stage-2 timeouts:** `expr` still hit the `1,200s` Stage-2 Implementer cap on all 3 arms, and Indexed hit `1,200s` on `fastapi` (`134/137` vs `137/137` Stock). |

→ Full report & isolated telemetry: **[`docs/benchmarks/dragonfly-pi-ade-report.md`](docs/benchmarks/dragonfly-pi-ade-report.md)** · **[`dragonfly-pi-ade-summary.json`](docs/benchmarks/dragonfly-pi-ade-summary.json)** · Live hostit dashboard: **[`llm-bench/deepswe.html`](https://llm-bench.apps.ts.jasondale.me/deepswe.html)**

## Core features

![Capabilities Beyond Token Savings](docs/images/capabilities-beyond-tokens.svg)

| | |
|--|--|
| **Token-efficient code search** | `get_context_capsule`, `search_semantic`, and `get_file_context` over a symbol-level tree-sitter index; modes `auto` / `skeleton` / `summary` / `full` / `edit`; a relevance floor with explicit no-match; per-session dedup; token budgets; filters by path, language, and symbol kind |
| **Virtual context** | `store_context` / `fetch_context` / `search_context` / `edit_context` / `flush_context`: notes, plans, and diffs kept on disk behind stable `ctx_*` refs, so they survive host compaction. Manage them as files — `edit_context` appends, replaces, deletes, or rewrites a note in place and reverts by revision, so an update keeps the ref instead of forcing a re-store and another compaction ([docs](docs/context-edit.md)) |
| **Subagent handoff** | `handoff` / `open_handoff` / `scratchpad`: snapshot-backed briefs for subagents, capped return summaries, and a shared scratchpad with advisory claims for up to 16 parallel children; trees shown on the dashboard ([docs](docs/handoff.md)) |
| **Structured memory** | `store_memory` / `recall_memory` / `forget_memory`: compact temporal facts and procedural rules (`mem_*`), cheaper to recall than notes |
| **Impact and safety checks** | `get_impact_graph`, `diff_impact` (a branch or a GitHub PR), `check_symbol_exists`, `check_deletion_safety`: blast radius before an edit |
| **RAG `retrieve`** | Hybrid search, reranking, and assembly across code, cached docs, and memory in one call |
| **Doc cache** | `fetch_doc` / `search_docs`: library and framework docs cached locally and refreshed weekly |

Around those:

- **Agent installer**: `ast-mcp install` or the dashboard registers the server, skills, rules, and optional hooks for 7 hosts (Claude Code, Cursor, OpenCode, Codex, Claude Desktop, VS Code, JetBrains), with a preview diff, backups, and merge-only edits.
- **Pi integration (`@dragonfly/pi`)**: Optional Pi coding-agent extension in [`integrations/pi-ade`](integrations/pi-ade/README.md) adding symbol codec expansion, automatic tool offload/pruning, byte-stable pinned memory, and Dragonfly Engine request knobs.
- **Operator dashboard** on port **7830**: tokens saved, index and embedding health, memory, handoff trees, settings, and one-click updates from GitHub releases.
- **Local-first**: SQLite under `~/.astcache/`, local ONNX embeddings or your own backend (Ollama, OpenAI-compatible, Docker Model Runner).

## Quick Start

### From a release

Every merge to `main` publishes a [release](https://github.com/coma-toast/dragonfly/releases) for macOS (Apple Silicon) and Linux (amd64, arm64):

```bash
tar -xzf ast-context-cache_<version>_darwin_arm64.tar.gz
./ast-mcp --version
```

The local ONNX embedder also needs ONNX Runtime (`ast-mcp install --target <host> --yes` installs a checksum-verified 1.31.0 under `~/.astcache/lib/`; [details](docs/INSTALL.md#onnx-runtime)) and the model files; [`docs/INSTALL.md`](docs/INSTALL.md#install-from-a-release) has the details. Later releases install from the dashboard: Settings → **Updates** downloads the release, checks it against `checksums.txt`, and swaps it in.

### From source

**Prerequisites:** Go 1.25+ with CGO enabled, and Homebrew on macOS (for onnxruntime).

```bash
git clone https://github.com/coma-toast/dragonfly.git
cd dragonfly
make setup
make run
```

```
MCP: http://127.0.0.1:7821/mcp
Dashboard: http://127.0.0.1:7830
```

`make setup` installs onnxruntime, downloads the embedding model and tokenizer library, and builds the binary (including the React dashboard). Both servers listen on `127.0.0.1` and `[::1]` only; to reach them from another machine, see [remote access](docs/INSTALL.md#remote-access-tailscale). Other embedding backends: [`docs/embedding-backends.md`](docs/embedding-backends.md).

## Configure your editor

Use the installer. It previews a per-file diff, backs up every file it touches, and edits only its own entries, so your other servers, comments, and instructions stay intact:

```bash
ast-mcp install --target cursor --dry-run     # preview
ast-mcp install --target cursor --yes         # apply
ast-mcp verify                                # status for every host
```

Targets: `claude_code`, `cursor`, `opencode`, `codex`, `claude_desktop`, `vscode`, `jetbrains` (or `all`). Components: `mcp`, `skills`, `rules`, `hooks` (the [search-first nudge](docs/host-integration.md#search-first-nudge) for Claude Code, Cursor and OpenCode, on by default behind `feature_search_nudge`; plus opt-in Claude Code subagent-handoff hooks behind `feature_handoff_hooks`, see [`docs/handoff.md`](docs/handoff.md#claude-code-hooks)). The dashboard offers the same under Settings → **Agent integration**. CLI reference, exit codes, and backups: [`docs/INSTALL.md`](docs/INSTALL.md#connect-your-agents). Exact files and keys per host: [`docs/host-integration.md`](docs/host-integration.md).

`ast-mcp` here is the [shell function](#shell-function-optional) from `make install`; `./ast-mcp` takes the same subcommands.

Manual config is a URL entry, for example Cursor's `~/.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "ast-context-cache": { "url": "http://127.0.0.1:7821/mcp" }
  }
}
```

Don't add an `env` block to a URL entry; it has no effect. Set `AST_MCP_TIER` and other server settings on the `ast-mcp` process.

**Agents:** the workflow, tool tiers, virtual context, handoff, and token tips are in **[`AGENTS.md`](AGENTS.md)** and [`skills/usage/SKILL.md`](skills/usage/SKILL.md). The installer ships the same guidance to each host as skills and one usage protocol ([`rules/protocol.md`](rules/protocol.md)) written into `CLAUDE.md` / `AGENTS.md` / the Cursor rule.

## More features

| | |
|--|--|
| **Languages** | Python, JS/JSX, TS/TSX, Go, Bash, Fish, YAML |
| **File watcher** | Incremental re-index with debounce and ignore globs: one FSEvents stream per project on macOS (no descriptor per file), `fsnotify` elsewhere |
| **Spaces and worktrees** | A new worktree copies unchanged files' symbols and vectors from an indexed checkout of the same repo; a wtg space root is indexed as its separate checkouts and searched across them; `ast-mcp index <dir>` and `ast-mcp prune-projects --space-roots` ([docs](docs/spaces-indexing.md)) |
| **Dormant projects** | A project with no activity for its retention (14 days; 90 pinned; never for base clones) loses its index and keeps its notes, memory and handoffs; the next tool call wakes it. Report-first, switched on per instance; `set_project_retention`, `ast-mcp retention`, dashboard Settings → Dormant projects ([docs](docs/spaces-indexing.md#dormant-projects-and-retention), [glossary](GLOSSARY.md)) |
| **Embedding backends** | ONNX, Ollama, HTTP, OpenAI/LiteLLM, Docker Model Runner, plus an auxiliary catch-up pool when the primary is down or slow ([docs](docs/embedding-backends.md)) |
| **Context functions** | `define_context_fn` / `apply_context_fn` / `list_context_fns`: reusable transforms over stored notes, off by default ([docs](docs/context-fn.md)) |
| **KV repair** | `report_kv_repair_event`, golden-text archives, success-rate stats on the dashboard |
| **Tool tiers** | `core` / `extended` / `complete`, plus per-tool overrides in `~/.astcache/tools.json` |
| **Feature flags** | Live switches (Settings → Features, `AST_FEATURE_*` env locks); modern clients get one coalesced `tools/list_changed`, and legacy sessions keep the tool list they started with until they reconnect |
| **Code mode** | `execute_code` sandbox and repo scripts in `scripts/code-mode/` |
| **Pinning and queue** | Bounded embed queue; pinned projects get priority |
| **Analysis** | Dead code, complexity |
| **Instance name and favicon** | Settings → General names the instance (tab title, cookie scope) and picks its favicon: the default icon, the icon in a color with an optional 1–2 character badge, or an uploaded PNG, SVG or ICO up to 64 KB (stored in the settings; SVG with scripts, event handlers or external references is rejected). Open tabs switch icons live; the icon is served at `/dashboard/favicon?v=<hash>` |
| **Host disk health** | In an LXC container or VM, Settings → Host disks takes the hypervisor host's [smartctl_exporter](https://github.com/prometheus-community/smartctl_exporter) URL and the disk card shows the host's disks with SMART status, wear and temperature ([docs](docs/host-disk-health.md)) |
| **Remote access** | Extra listen addresses, trusted hosts, and an optional access token, applied live ([docs](docs/INSTALL.md#remote-access-tailscale)) |
| **Supervise / Docker** | `ast-mcp supervise` or [`docker/ast-mcp`](docker/ast-mcp/README.md) |
| **Metrics** | Prometheus at `http://127.0.0.1:7830/metrics` (`astcache_` prefix) |
| **Structured logs** | `log/slog`; `AST_LOG_FORMAT=text\|json`, `AST_LOG_LEVEL` |

## Screenshots

**Dragonfly Engine telemetry card** *(Connected · dynamic 3..8-gram view; shows a minimal `Standalone` badge when Engine is disabled)*:

![Dragonfly Engine Connected](docs/images/dragonfly-engine-connected.png)

![Dragonfly Engine Standalone](docs/images/dragonfly-engine-standalone.png)

![Index & runtime](docs/images/dashboard-overview-index-runtime.png)

![Memory](docs/images/dashboard-memory.png)

![Embeddings](docs/images/dashboard-embeddings.png)

![Settings](docs/images/dashboard-settings.png)

Screenshots come from Storybook fixtures, so no live index is needed:

```bash
make dashboard-screenshot   # build ui/ Storybook → docs/images/*.png
make verify-stories         # Playwright smoke test of key stories
```

Storybook: `make storybook` (port **6008**).

## Shell function (optional)

```bash
make install
```

```bash
ast-mcp start | supervise | stop | restart | status | health | log | build | dash
```

The function also passes `install`, `uninstall`, `verify`, `backups`, `restore`, `version`, and `hook` to the binary, so `ast-mcp install --target cursor --dry-run` works from any directory.

**Docker keep-alive:** `docker compose -f docker/ast-mcp/compose.yml up -d --build`. See [`docker/ast-mcp/README.md`](docker/ast-mcp/README.md).

For a local supervisor that runs several MCP servers and merges their host config, see **[mcp-local](https://github.com/coma-toast/mcp-local)**.

## Tool tiers and per-tool overrides

| Tier | Typical tools |
|------|----------------|
| **core** | Search, maps, docs, `retrieve`, impact checks (`get_impact_graph`, `diff_impact`, `check_symbol_exists`, `check_deletion_safety`), context **read**, `recall_memory`, and the handoff tools `handoff` / `open_handoff` / `scratchpad` |
| **extended** | + indexing, `set_project_retention`, `store_context` / `edit_context` / memory write, analysis, doc-source management (`define_context_fn` / `apply_context_fn` are extended too, behind `feature_context_fn`) |
| **complete** | + `execute_code` |

The handoff tools are core even though they write, so delegation works at every tier; turn them off with a feature flag instead.

`AST_MCP_TIER` (default `complete`), `AST_MCP_CODE_MODE`, and `AST_MCP_TOOLS_CONFIG` / `~/.astcache/tools.json` are read at startup. Feature flags apply live. A tool is listed only when its flag, `tools.json`, and the tier all allow it. Full tables and examples: [AGENTS.md](AGENTS.md#tool-tiers-server-policy), [`skills/tools.json.example`](skills/tools.json.example), [`docs/handoff.md`](docs/handoff.md#feature-flags).

## Upgrading

Settings → **Updates** installs the latest release in place and keeps the previous binary as `ast-mcp.prev`; **Restart now** quiesces ast-mcp and switches over (on macOS by starting a new process and exiting once it is healthy; set `AST_RESTART_STRATEGY` to `exec`, `spawn` or `exit` to choose: [`docs/INSTALL.md`](docs/INSTALL.md#restarting)). From a source checkout, `git pull && make build`, then restart. Breaking changes and what to do about them, including the 3.0, 4.0 and 5.0 upgrades: [`docs/MIGRATING.md`](docs/MIGRATING.md).

> **Upgrading an existing `≤ v5.0.43` install across the Dragonfly rename:** Builds prior to `v5.0.44` hit `"GitHub releases did not point to a latest release"` in **Settings → Updates** because the old `coma-toast/ast-context-cache` URL now adds a second redirect hop. Bridge once to `v5.0.44+` with [`scripts/update.sh`](scripts/update.sh) (or by temporarily setting `AST_GITHUB_TOKEN`); see [`docs/MIGRATING.md`](docs/MIGRATING.md#upgrading-across-the-dragonfly-rename--v5043--v5044):
>
> ```bash
> curl -fsSL https://raw.githubusercontent.com/coma-toast/dragonfly/main/scripts/update.sh | bash -s -- --target /path/to/ast-mcp
> ```

## Architecture

```
┌──────────────┐   MCP (HTTP)     ┌───────────────────┐
│  AI agents   │ ◄──────────────► │  MCP server :7821 │
│  Claude Code │                  │  tree-sitter AST  │
│  Cursor, …   │                  │  SQLite + FTS5    │
└──────────────┘                  │  embeddings       │
                                  └─────────┬─────────┘
                                            │
                                  ┌─────────┴──────────┐
                                  │  Dashboard :7830   │
                                  │  React + /metrics  │
                                  └────────────────────┘
```

**Databases** (WAL, under `~/.astcache/`): `index.db` (symbols, vectors, edges), `context.db` (docs, virtual context, memory), `usage.db` (queries, sessions, settings).

### Environment (common)

| Variable | Description | Default |
|----------|-------------|---------|
| `ONNXRUNTIME_LIB` | ONNX Runtime library path (1.25+) | Build sidecar, then the managed install from `ast-mcp install`, then the system path ([order](docs/INSTALL.md#onnx-runtime)) |
| `MODEL_DIR` | Model files | `./model` |
| `DB_PATH` | Base path for DBs | `~/.astcache/usage.db` |
| `EMBED_AUX_BACKEND` / `EMBED_AUX_WORKERS` | Aux catch-up pool | `onnx` / `0` |
| `EMBED_AUX_ONNX_PROVIDER` | Device for a local (`onnx`) aux pool: `auto`, `coreml-ane` (Neural Engine, Apple Silicon only), `coreml-gpu`, `coreml` (any unit), `cuda`, `cpu`. The local model loads on the first aux job and unloads after `idle_unload_minutes`, so 0 aux workers runs nothing locally. Where catch-up runs is in `/health` → `aux` and on Overview → Catch-up | Unset (same as `EMBED_ONNX_PROVIDER`) |
| `EMBED_QUEUE_PENDING_CAP` | Embed retry (pending) channel limit, 1–1024; locks Settings → Embed queue | `128` |
| `EMBED_QUEUE_HIGH_CAP` | Embed priority channel limit, 1–1024 (pinned projects, query boost); overflow goes to background | `128` |
| `EMBED_QUEUE_LOW_CAP` | Embed background channel limit, 1–16384; when full, indexing waits for workers | `2048` |
| `AST_CONTEXT_MAX_*` / `AST_CONTEXT_LIMIT_POLICY` | Virtual context quotas | See AGENTS.md / Settings |
| `AST_LISTEN` | Bind address for MCP and dashboard (`--listen`) | `127.0.0.1` |
| `AST_LISTEN_EXTRA` | Extra IPs to listen on beside loopback, e.g. a Tailscale IP ([remote access](docs/INSTALL.md#remote-access-tailscale)); locks Settings → Network access | Unset |
| `AST_TRUSTED_HOSTS` | Extra hostnames (e.g. MagicDNS) accepted in `Host` / `Origin` | Unset |
| `AST_ACCESS_TOKEN` | Bearer token required from non-loopback clients (dashboard: `/login`) | Unset (no token) |
| `AST_INSTANCE_NAME` | Instance name for the tab title and the login cookie / UI state scope (`-name` wins). Read-only in Settings → General unless you check *Override the environment value*, which makes the dashboard name win and persists across restarts | Unset (Settings name, else a data-dir hash scope) |
| `AST_INSTANCE_FAVICON_COLOR` | Favicon color (`#rgb` or `#rrggbb`): the default icon in that color. Setting this or the badge locks Settings → General → Favicon to color mode unless you check *Override the environment favicon*. Invalid values are ignored with a warning | Unset (Settings favicon) |
| `AST_INSTANCE_FAVICON_BADGE` | 1–2 letters or digits drawn on the favicon (with the color above, or the default purple) | Unset |
| `AST_MCP_PORT` / `AST_DASHBOARD_PORT` | MCP and dashboard ports (`--mcp-port` / `--dashboard-port`). `ast-mcp install` and the Claude Code hooks read `AST_MCP_PORT` too | `7821` / `7830` |
| `AST_LOG_FORMAT` / `AST_LOG_LEVEL` | Log format (`text` / `json`) and level | `text` / `info` |
| `AST_GITHUB_TOKEN` (or `GITHUB_TOKEN`) | Token for the Settings → Updates check. Without one, the check reads github.com's releases pages, which have no API rate limit; results are cached for an hour | Unset |
| `AST_MCP_TIER` / `AST_MCP_CODE_MODE` / `AST_MCP_TOOLS_CONFIG` | Tool tier, `execute_code` switch, `tools.json` path | `complete` / on / `~/.astcache/tools.json` |
| `AST_FEATURE_*` | Feature-flag locks (e.g. `AST_FEATURE_HANDOFF=false`) | Unset (dashboard toggle) |
| `AST_HANDOFF_*` | Handoff TTL, caps, summary size ([docs](docs/handoff.md#settings-and-limits)) | See docs |
| `AST_RELEVANCE_MIN_RELATIVE` / `AST_RELEVANCE_VECTOR_MIN` / `AST_RELEVANCE_COVERAGE_MIN` | Relevance floor thresholds ([tuning](docs/USAGE.md#relevance-floor)) | `0.7` / `0.45` with ONNX, `0.30` with other backends / `0.5` |

Embedding backend variables: [`docs/embedding-backends.md`](docs/embedding-backends.md). A non-empty environment variable overrides the matching dashboard setting.

### Linux

Install ONNX Runtime 1.25+ (`libonnxruntime-dev` or [releases](https://github.com/microsoft/onnxruntime/releases)), then `make setup`. The build needs its headers; at run time `ast-mcp install --target <host> --yes` can install the library for you ([ONNX Runtime](docs/INSTALL.md#onnx-runtime)).

### Cross-platform build

`make download-tokenizer-lib` pulls a prebuilt `libtokenizers.a` for your `GOOS`/`GOARCH` from [daulet/tokenizers](https://github.com/daulet/tokenizers/releases).

## License

[MIT](LICENSE) © coma-toast
