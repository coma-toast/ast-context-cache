# Dragonfly + Adaptive N-Gram & `pi-ade` DeepSWE Report (2026-12-15)

Follow-up benchmark evaluating **progressive block-aware adaptive N-gram drafting** (`3 -> 5 -> 7 -> 11 -> 15` with `min_block=7` gating for DFlash2, SHA-256 `ast_draft_texts` dedup, and incremental prompt chunk ingestion) paired with **`pi-ade` + direct Dragonfly MCP tools** across a full **3-stage agentic pipeline** (`Architect 900s -> Implementer 1200s -> Verifier 900s`).

---

## Test Configuration

- **Model & Speculative Drafter:** `Qwen4-35B-A3B-oQ4e-mtp` + `Qwen4-35B-A3B-Dflash2` (`block_size=8`, `drafter.depth=7`) on Apple Silicon MLX
- **Tasks (`CURATED_DEEPSWE_TASKS[:3]`):** `abs-stepped-slices` (Go), `expr-try-catch-errors` (Go), `fastapi-deprecation-response-headers` (Python)
- **Pipeline:** 3 stages per task (`Architect 900s`, `Implementer 1200s`, `Verifier 900s`) using `pi --thinking low` (control) vs `pi-ade` (`AST_MCP_URL`, `AST_ADE_ADAPTIVE_THINKING=true`, `AST_ADE_ENABLE_PRUNE=true`, `AST_ADE_PIN_MEMORY=true`, `AST_ADE_DRAFT_CONTEXT=true`, direct `"ast-context-cache"` MCP exposure)
- **Docker `linux/amd64` Grading Caps:** `600s` (`abs`, `fastapi`), `1,200s` (`expr`)
- **Isolated Engine Telemetry:** Extracted from task-specific timestamps (`*-1797309774` for Fresh, `*-1797315552` for Indexed)

---

## 1. Aggregate Results (3-Arm x 3-Stage Comparison)

| Metric | Stock oMLX (3-Stage) | Dragonfly Adaptive Fresh + `pi-ade` | Dragonfly Adaptive Indexed + `pi-ade` |
|---|---:|---:|---:|
| **Full Docker Passes** | `0 / 3` | **`1 / 3`** (`abs` 100%) | **`1 / 3`** (`abs` 100%) |
| **F2P Passed / Total** | `217 / 222` (`97.7%`) | **`220 / 222`** (`99.1%`) | `218 / 222` (`98.2%`) |
| **P2P Passed / Total** | `69,403 / 69,405` | **`69,404 / 69,405`** | **`69,404 / 69,405`** |
| **Total 3-Task Wall Time** | `5,513.7s` | `5,727.2s` (`+3.9%`) | **`5,264.3s`** (`-4.5%`) |
| **Mean Decode Speed (TPS)** | **`67.76`** | `64.62` (`-4.6%`) | `63.17` (`-6.8%`) |
| **Multi-Turn Mean TTFT (`2..N`)** | `2.907s` | `2.928s` | **`2.895s`** |
| **Turn-1 Cold TTFT** | **`2.510s`** | `13.420s` *(26.77s `abs`)* | `6.377s` |
| **AST / Dragonfly MCP Calls** | `0` | **`64`** | `55` |
| **Standard Tool Calls** | `450` | `394` (`-12.4%`) | **`351`** (`-22.0%`) |
| **Handoffs Used (`hof_*` / md)** | `5 / 6` *(file)* | **`6 / 6`** *(`hof_*`)* | **`6 / 6`** *(`hof_*`)* |
| **Uncached Input Tokens** | `388,422` | `364,743` (`-6.1%`) | **`321,395`** (`-17.3%`) |
| **Cache Read Tokens** | `16,567,119` | `16,508,655` | `14,637,453` |
| **Engine Verify Hit Rate** | `—` | `72.8%` (`5,177 / 7,116`) | **`73.8%`** (`4,775 / 6,471`) |
| **Engine Token Accept Rate** | `—` | `38.3%` (`17,586 / 45,876`) | **`39.3%`** (`16,329 / 41,508`) |
| **`pi-ade` Draft-Context Reqs** | `0` | `246 / 412` | `199 / 371` |

---

## 2. Per-Task Breakdown

### `abs-stepped-slices` (Go · 6 F2P, 6 P2P)
- **Stock oMLX (3-Stage):** Fail `83.3%` (`5/6` F2P, `5/6` P2P), `1,387.6s` (`348s / 805s / 234s`), `112` turns, `0` AST / `131` std calls, `66.34` TPS, `3.01s` TTFT1 / `2.82s` multi-turn TTFT.
- **Dragonfly Adaptive Fresh:** **PASS `100%`** (`6/6` F2P, `6/6` P2P), `1,494.4s` (`438s / 606s / 450s`), `115` turns, **`30` AST** / `99` std calls, `65.19` TPS, `26.77s` TTFT1 / `3.02s` multi-turn TTFT, `6,029 / 16,078` (`37.5%`) N-gram.
- **Dragonfly Adaptive Indexed:** **PASS `100%`** (`6/6` F2P, `6/6` P2P), `1,492.9s` (`379s / 727s / 386s`), `114` turns, **`25` AST** / `99` std calls, `63.52` TPS, `8.34s` TTFT1 / **`2.77s`** multi-turn TTFT, `6,045 / 15,760` (`38.4%`) N-gram.

### `expr-try-catch-errors` (Go · 79 F2P, 66,265 P2P)
- **Stock oMLX (3-Stage):** Fail `99.99%` (`75/79` F2P, `66,265/66,265` P2P), `2,537.0s` (`643s / 1,200s TO / 694s`), `181` turns, `0` AST / `190` std calls, `65.21` TPS, `1.76s` TTFT1 / `3.38s` multi-turn TTFT.
- **Dragonfly Adaptive Fresh:** Fail `100.0%` (`78/79` F2P, `66,265/66,265` P2P), `2,419.4s` (`319s / 1,200s TO / 900s TO`), `144` turns, **`12` AST** / `159` std calls, `61.98` TPS, `7.47s` TTFT1 / `3.42s` multi-turn TTFT, `6,415 / 16,689` (`38.4%`) N-gram.
- **Dragonfly Adaptive Indexed:** Fail `100.0%` (`78/79` F2P, `66,265/66,265` P2P), **`1,760.4s`** (**-30.6% wall**, `276s / 1,200s TO / 285s`), `117` turns, **`17` AST** / `118` std calls, `62.73` TPS, `7.03s` TTFT1 / `3.06s` multi-turn TTFT, `4,815 / 11,825` (**`40.7%`**) N-gram.

### `fastapi-deprecation-response-headers` (Python · 137 F2P, 3,134 P2P)
- **Stock oMLX (3-Stage):** Fail `99.97%` (`137/137` F2P, `3,133/3,134` P2P), **`1,589.2s`** (`511s / 769s / 309s`), `120` turns, `0` AST / `129` std calls, `71.74` TPS, `2.76s` TTFT1 / `2.53s` multi-turn TTFT. *(Left untracked `HANDOFF_3.md` in diff.)*
- **Dragonfly Adaptive Fresh:** Fail `99.94%` (`136/137` F2P, `3,133/3,134` P2P), `1,813.3s` (`417s / 857s / 538s`), `151` turns, **`22` AST** / `136` std calls, `66.70` TPS, `6.02s` TTFT1 / **`2.35s`** multi-turn TTFT, `5,142 / 13,109` (`39.2%`) N-gram.
- **Dragonfly Adaptive Indexed:** Fail `99.88%` (`134/137` F2P, `3,133/3,134` P2P), `2,011.1s` (`428s / 1,200s TO / 383s`), `138` turns, **`13` AST** / `134` std calls, `63.25` TPS, `3.76s` TTFT1 / `2.85s` multi-turn TTFT, `5,469 / 13,923` (`39.3%`) N-gram *(prewarm: `29,620` entries)*.

---

## 3. Comparison vs. Earlier 4-Way Fixed-Wide Run & Live Micro-Benchmark

### Before (`4-Way 3..8-gram`) vs. After (`Adaptive DFlash2-Aware + pi-ade`)

| Dimension | Prior 4-Way (`dragonfly_fresh` / `indexed`) | Now (`adaptive_fresh` / `adaptive_indexed`) | Delta |
|---|---:|---:|---:|
| **Mean Decode TPS** | `54.10` / `43.37` | `64.62` / `63.17` | **`+19.4%` / `+45.7%`** |
| **Multi-Turn TTFT** | `4.28s` / `7.01s` | `2.928s` / `2.895s` | **`-31.6%` / `-58.7%`** |
| **Order `3..4` Proposals** | `58–63%` of all drafts | **`0.0%`** (`0` noisy proposals) | **Eliminated** |
| **Verify Hit Rate** | `59.4%` / `58.1%` | **`72.8%` / `73.8%`** | **`+13.4` / `+15.7 pp`** |
| **Token Accept Rate** | `28.7%` / `28.2%` | **`38.3%` / `39.3%`** | **`+9.6` / `+11.1 pp`** |
| **AST Tool Calls (3 tasks)** | `0` / `0` | **`64` / `55`** | **Active across all 3 stages** |

### Live Micro-Benchmark (Short Turns & Cross-Request Code Generation)
- **Multi-turn short TTFT:** `0.077s` Adaptive vs `0.109s` Baseline vs `0.083s` Fixed-Wide (`ingest_stream_append`: `4.75ms` per `250` tokens).
- **Cross-request code generation (`verify_adaptive_micro.py`):**
  - Turn 1: **`83.56` TPS** Adaptive (`9/20 = 45.0%` accept) vs `74.10` Baseline (**`+12.8%`**) vs `65.36` Fixed-Wide (`26/237 = 11.0%`).
  - Turn 2: **`107.01` TPS** Adaptive (`133/176 = 75.6%` accept, order-8 avg `8.69` tok) vs `92.86` Baseline (**`+15.2%`**) vs `102.25` Fixed-Wide (`176/288 = 61.1%`).

---

## 4. Honest Negatives & Root Causes

1. **DFlash2 block-drafter trade-off (`-4.6%` / `-6.8%` TPS vs Stock):** On `Qwen4-35B-A3B-oQ4e-mtp` paired with `DFlash2` (`block_size=8`, `depth=7`), neural block drafting is already strong (~`68` TPS). Even after fixing the `len(copied) < block` drop bug and raising token acceptance by `+10–11pp`, repo N-grams that accept `~3.4 / 6.4` tokens (`~39%`) still trail DFlash2 on mixed natural-language reasoning + editing turns while shining on high-overlap cross-request code reproduction (`107` TPS, `72.4%` accept).
2. **Cold Turn-1 TTFT (`13.42s` Fresh, `6.38s` Indexed vs `2.51s` Stock):** Initial session prompt chunking, MCP tool definitions, and first `ast_draft_texts` tokenization add startup latency on Turn 1 (notably `26.77s` on Fresh `abs-stepped-slices`) before turns `2..N` drop cleanly to `2.90s`.
3. **Go vs Python `prewarm` coverage:** `dragonfly optimize prewarm` ingested `29,620` Python entries on `fastapi` but `0` entries on the two Go repos (`abs`, `expr`), leaving Go repo drafting reliant on live stream + `pi-ade` read snippets (`ast_draft_texts`).
4. **Remaining Stage-2 timeouts & test notes:** `expr-try-catch-errors` still hit the `1,200s` Stage-2 Implementer cap on all 3 arms (and `900s` Stage-3 cap on Fresh), and `fastapi` hit `1,200s` Stage-2 on Indexed (`134/137` F2P vs `137/137` Stock / `136/137` Fresh). All 3 arms share the same pre-existing `1/3,134` `fastapi` P2P failure.
