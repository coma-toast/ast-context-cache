# Dragonfly + Dragonfly Engine 4-Way Benchmark Report (2026-12-14)

This report presents the complete, unvarnished results of the 4-way evaluation comparing stock oMLX against Dragonfly and Dragonfly Engine — highlighting real wins alongside current regressions and measurement caveats.

## Test Setup

- **Model:** `Qwen4-35B-A3B-oQ4e-mtp` (VLM checkpoint, MLX on Apple Silicon)
- **DeepSWE Harness:** `pi`, `--thinking low`, `1,800s` agent task cap, `600s` Docker `linux/amd64` emulation verifier cap
- **Code revisions:** `omlx` `461f0670` (VLM `repo_ngram` parameter forwarding & canonical model ID fix) and `dragonfly` `66f6c94` (fast `<1s` prewarm path)
- **Isolated telemetry note:** Because Engine statistics accumulate across sequential runs on the same server, all `repo_ngram` metrics below are extracted per isolated task `repo_id` (`ds-fresh-*`, `ds-idx-*`) rather than raw cumulative server totals.

---

## 1. DeepSWE 4-Way Aggregate Results

| Arm | Avg TPS | vs Stock | vs Exp OFF | Avg TTFT | Agent Timeouts | Full Docker Passes | Isolated Saved Decode Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stock oMLX** | `59.04` | — | `-3.9%` | `3.80s` | `1/3` | `0/3` | `—` |
| **Dragonfly Engine (Exp OFF)** | **`61.41`** | **`+4.0%`** | — | **`3.66s`** | **`0/3`** | `1/3` (`abs` 100%) | `0` (feature off) |
| **Dragonfly Fresh (`3..8-gram`)** | `54.10` | `-8.4%` | `-11.9%` | `4.28s` | `1/3` | `0/3` (`fastapi` fastest 660s) | `11,502 / 40,121` (`28.7%`) |
| **Dragonfly Indexed (Prewarm)** | `43.37` | `-26.5%` | `-29.4%` | `7.01s` | `1/3` | `1/3` (`abs` 100%) | `11,898 / 42,240` (`28.2%`) |

### Per-Task Matrix

| Task | Stock oMLX | Dragonfly Engine (Exp OFF) | Dragonfly Fresh | Dragonfly Indexed |
|---|---|---|---|---|
| **`abs-stepped-slices`** *(prewarm: 29,491)* | Fail `83.3%` (`5/6` F2P, `5/6` P2P) · `549.1s`, `42` turns, `65.66` TPS, `2.34s` TTFT | **PASS `100%`** (`6/6` F2P, `6/6` P2P) · `780.3s`, `70` turns, `66.88` TPS, `2.16s` TTFT | Fail `66.7%` (`2/6` F2P, `6/6` P2P) · `740.3s`, `58` turns, `59.13` TPS, `2.67s` TTFT, `ng 4,266/15,682` | **PASS `100%`** (`6/6` F2P, `6/6` P2P) · `1083.5s`, `52` turns, `47.71` TPS, `4.84s` TTFT, `ng 4,691/16,628` |
| **`expr-try-catch-errors`** *(prewarm: 0)* | Agent TO `1800.1s`, `46` turns, `54.24` TPS, `5.40s` TTFT · Docker Grade TO (`600s`) | Completed `1567.6s`, `61` turns, `49.84` TPS, `6.46s` TTFT · Docker Grade TO (`600s`) | Agent TO `1800.1s`, `74` turns, `43.04` TPS, `6.21s` TTFT, `ng 4,448/15,405` · Docker Grade TO (`600s`) | Agent TO `1800.1s`, `53` turns, `40.12` TPS, `8.72s` TTFT, `ng 3,729/13,477` · Docker Grade TO (`600s`) |
| **`fastapi-deprecation-response-headers`** *(prewarm: 29,620)* | Partial `99.9%` (`134/137` F2P, `3133/3134` P2P) · `1280.7s`, `82` turns, `57.21` TPS, `3.67s` TTFT | Partial `100%` (`137/137` F2P, `3133/3134` P2P) · `689.0s`, `56` turns, `67.52` TPS, `2.36s` TTFT | Partial `100%` (`137/137` F2P, `3133/3134` P2P) · **`659.9s`** (fastest), `45` turns, `60.12` TPS, `3.94s` TTFT, `ng 2,788/9,034` | Partial `99.9%` (`134/137` F2P, `3133/3134` P2P) · `1530.8s`, `47` turns, `42.28` TPS, `7.48s` TTFT, `ng 3,430/11,938` |

---

## 2. Isolated Dynamic `3..8-gram` Breakdown

| Order | Fresh Proposal Share | Fresh Accept Rate | Fresh Avg Len | Indexed Proposal Share | Indexed Accept Rate | Indexed Avg Len |
|---|---:|---:|---:|---:|---:|---:|
| `3-gram` | `40.6%` | `32.7%` | `2.84` | `37.5%` | `26.5%` | `2.15` |
| `4-gram` | `22.3%` | `29.7%` | `3.23` | `20.8%` | `32.4%` | `3.27` |
| `5-gram` | `13.7%` | `27.8%` | `3.23` | `12.6%` | `37.7%` | `4.14` |
| `6-gram` | `8.1%` | `21.3%` | `4.82` | `9.0%` | `24.9%` | `5.46` |
| `7-gram` | `7.1%` | `26.8%` | `5.46` | `7.0%` | `24.6%` | `5.26` |
| `8-gram` | `8.1%` | `31.2%` | **`6.17`** | `13.2%` | `26.7%` | **`5.73`** |

**Diagnostic takeaway:** Across both active arms, `3..5-grams` accounted for `71–77%` of all speculative proposals, yet only ~`28%` of proposed tokens survived verification. Meanwhile, `8-grams` delivered `5.73–6.17` accepted tokens per hit — reaching **`11.67` tokens / `2.1×` end-to-end speedup** (`0.597s → 0.285s`, `3.23 → 10.5 tok/cycle`, `88.1%` token share) in the live repeated-pattern VLM smoke test.

---

## 3. Standalone Core & Optimizer Performance

- **AST MCP Context Efficiency (3-stage `pi-ade` / synthesis benchmarks on `Qwen3.8-27B-Q4_K_M`):** `-74.8%` prompt tokens (`146,136 → 36,890`), `3.96×` compression, `<25ms` warm search.
- **Native Go Optimizer (`dragonfly optimize analyze` on 1,000 synthetic files):** `0.81s` cold, `0.18s` warm, `44.7 MiB` RSS; `dragonfly optimize prewarm` ingested ~`29.5k` entries in `<1s`.
- **Note on MCP tool usage in DeepSWE 4-way (`pi` harness):** All 4 arms in the `pi` runner recorded `ast_tool_calls = 0` because deferred `mcp.json` tools were not directly invoked in `pi`, so AST search compression did not compound with Engine in that run.

---

## 4. 4-Way Creative Benchmarks (With Explicit Pre-Fix Caveat)

> **Caveat:** These 4 Creative runs (`busey`, `megabonk-3d`, `megabonk-2d`, `horse`, `--reasoning-effort off`) finished *before* the VLM `repo_ngram` forwarding fix (`omlx` commit `461f0670`) landed (`requests_served = 0`). They reflect baseline VLM variance and server stability rather than active dynamic N-gram drafting.

| Run ID | Arm | Mean Auto Score | Mean TPS | Total Wall |
|---|---|---:|---:|---:|
| `20261214T120829Z-804d` | Stock oMLX | `98.75` | `88.26` | `351.4s` |
| `20261214T121543Z-368a` | Dragonfly (Exp OFF) | `83.75` *(megabonk-3d 40.0)* | `82.74` | `432.2s` |
| `20261214T122420Z-bc43` | Dragonfly Fresh | `100.0` | `83.32` | `372.5s` |
| `20261214T123434Z-6dec` | Dragonfly Indexed | `98.75` | `94.15` | `316.3s` |

---

## 5. Queued Engineering Fixes Directly Motivated by These Results

1. **Order gating & narrow-proposal filtering:** Raise default `min_order` (e.g. `6`–`8`) or suppress wide draft bursts when rolling token acceptance dips below verify payoff (~50%), keeping high-yield 8-gram wins (`5.7–6.2` tok/hit) without paying verify cost on noisy 3-grams.
2. **One-shot session ingestion:** Skip re-tokenizing/re-ingesting unchanged `ast_draft_texts` inside `_bind_repo_ngram_uid` on every chat turn (prewarm once per session/repo) to eliminate the `7.01s` indexed TTFT regression.
3. **Direct AST tool exposure in DeepSWE:** Run the follow-up benchmark with `pi-ade` / direct MCP tools enabled alongside order-gated Engine so AST token reduction (`-74.8%`) and speculative decode compound directly.
