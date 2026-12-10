# Symbol-Space Token Codec (`feature_symbol_codec`)

`ast-context-cache` includes an optional, append-only symbol-space codec (`hybrid_full`) that compresses repeated directory paths and recurring boilerplate/code n-grams across an agent session so the LLM can reason and pass symbol-native paths/code back to `ast-context-cache` tools with **1 encode on the way in, 0 re-translations inside the agent loop, and 1 deterministic decode on the way out**.

## Design & Empirical Rationale

Benchmarked against exact `o200k_base` BPE counts and a live local 8B (`mbp`) coding A/B eval (`scripts/codec_eval.py`):

| Variant | 20-Turn Real Repo Cum Net Save | `tokenbench` Fixture Net Save | Live `mbp` Accuracy | Steady-State Context Tok |
|---|---:|---:|---:|---:|
| `raw` | 0.00% | 0.00% | 5/6 (83.3%) | 2,944 |
| `section_mnemonic_full` (`§cn` paths + `§01` macros) | +5.62% | +10.35% *(up to 13.87%)* | 5/6 (83.3%) | 2,009 (-31.8%) |
| **`hybrid_full` (`§cn` paths + 1-tok non-ASCII macros)** | **+7.03%** | **+11.76%** *(up to 15.37%)* | **5/6 (83.3%)** | **1,987 (-32.5%)** |
| `circled_single_full` (opaque paths + macros) | +7.26% | +12.14% *(up to 15.66%)* | 4/6 (66.7%) | 1,988 (-32.5%) |

Key design choices driven by the data:
- **Hybrid alphabet (`hybrid_full`):** Readable `§<2-char>` path mnemonics (`§cn` = `internal/contextnotes`) prevent opaque-path filename drops (`circled_single_full` dropped filenames on `mbp`), while verified 1-token non-ASCII glyphs (`①`–`⑤`, neutral geometric shapes, non-confusable Greek) maximize compression on multi-line/import/SQL macros.
- **Append-only immutable codebook + `DeltaLegend()`:** Entry IDs and symbols never mutate once assigned (`codec_sessions` + `codec_entries`, SQLite schema v7), and only newly added entries are emitted via `[codec: ...]` so prompt caches stay warm and cold-turn legend bloat is avoided.
- **Prefix-free + lossless escaping:** Literal `§` escapes as `§§` and literal pool glyphs escape as `§<glyph>`, guaranteeing `Decode(Encode(x)) == x` byte-for-byte.
- **Zero-lag `StreamingDecoder`:** Byte-trie decoder passes plain ASCII straight through (`102.3 MB/s`, ~19.8 µs per 2 KB chunk) and handles arbitrary mid-UTF-8 chunk splits.
- **Handoff sharing:** Child sessions (`hof_*.cN`) resolve via `ResolveSessionKey` to their root handoff tree's codebook automatically.

## Enabling

`feature_symbol_codec` is **off by default** (`Default: false`):

```bash
AST_FEATURE_SYMBOL_CODEC=true ast-mcp
```

Or toggle `feature_symbol_codec` in Dashboard → Settings → Features (`POST /api/dashboard/flags`).

Note: `output=json` on code tools stays unencoded so `execute_code` JS scripts continue receiving structured JSON.

## HTTP Codec Endpoints

Mounted on both the MCP listener (`:7821`) and dashboard listener (`:7830`):

- `GET /api/codec/snapshot?session_id=<sid>` — returns `enabled`, `resolved_session_id`, `has_entries`, and the JSON `Snapshot`.
- `POST /api/codec/decode` — accepts `{"session_id": "...", "text": "...", "json": ...}` and returns decoded `text` / `json` (`json` decodes string leaves recursively and preserves valid JSON).
- `GET /api/codec/stats` — returns `enabled`, `alphabet`, `active_sessions`, `total_entries`, and `total_tokens_saved`.

## Host Hook (`PreToolUse`)

When `ast-context-cache` returns symbol-encoded outputs, non-`ast-context-cache` host tools (`Edit`, `Write`, `Bash`) need symbols expanded before touching disk. Run:

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "hooks": [{ "type": "command", "command": "ast-mcp hook pre-tool-use-codec-expand", "timeout": 3 }]
      }
    ]
  }
}
```

- Pure-ASCII payloads and `ast-context-cache` MCP tool calls incur **zero HTTP calls** (instant bypass).
- Payloads containing non-ASCII bytes or `\u` non-ASCII escapes fetch `/api/codec/snapshot` and emit `hookSpecificOutput.updatedInput` with decoded JSON fields (failing open on error).
- `SessionStart` reads `/health` (`symbol_codec`) or `AST_FEATURE_SYMBOL_CODEC` and informs the agent when the codec is active.

## Repo Pattern Manifests (`.ast-codec.yaml`)

Repositories can check in a `.ast-codec.yaml` (or `.ast-codec.yml`) manifest at the project root so the codec encodes recurring idioms (such as HTTP handler headers, guards, and decoders) into compact template runes across both reads and new code generation.

- **Auto-discovery & reload:** `internal/codec.Store` uses an mtime-cached loader (`manifestCache`) to discover `.ast-codec.yaml` / `.ast-codec.yml` per project root automatically and honors `auto_templates` inside `ObserveAndEncode`. When `auto_templates` is enabled, `Store` mines balanced parameterized templates (`DefaultRepoMineOptions()`, `RequireBalancedDelimiters: true`) before falling back to balanced verbatim macros (`MineMacros`).
- **Schema & persistence:** `RepoManifest` configures `version`, `alphabet`, `auto_templates`, and `patterns` (with `$1`/`$2` slot arity). Template entries persist their `arity` column (`arity INTEGER NOT NULL DEFAULT 0` in `codec_entries`, SQLite schema v8 step `symbol_codec_templates`) across restarts.
- **Delimiter-balance validation & escaping:** `HasBalancedDelimiters` and `CheckManifestBestPractices` flag unbalanced constructs as `ManifestWarning` diagnostics — `"unbalanced_quotes"`, `"unbalanced_braces"`, `"unbalanced_parens"`, `"unbalanced_brackets"`, and `"split_identifier"` — because delimiter-balanced expansions with whole-identifier slots (for example `网`/`§hg`: `func $1(w http.ResponseWriter, r *http.Request)` and `返`/`§je`: `json.NewEncoder(w).Encode`) preserve syntactic boundaries for LLM authoring. Custom non-`§` pattern runes and `§<sym>` escaping are decoded symmetrically by Go (`internal/codec`, `internal/hooks`, `internal/mcp`) and Python (`integrations/litellm/symbol_codec_callback.py` `StreamingDecoder` and `parse_inband_legends` via `TEMPLATE_LHS_RE`).

### Empirical Results (`internal/dashboard/api.go` + Live `mbp`)

On `internal/dashboard/api.go` (1,764 lines, `raw = 16476` `o200k_base` tokens) with 100% lossless round-trip across full and 3-byte streamed decoding:

| Variant | Body Tok | Legend Tok | 1-File Net | 1-File Net Save | Body Save |
|---|---:|---:|---:|---:|---:|
| `raw` | 16476 | 0 | 16476 | 0.00% | 0.00% |
| `hybrid_full` | 13531 | 415 | 13946 | 15.36% | 17.87% |
| `auto_repo_decl` | 13148 | 740 | 13888 | 15.71% | 20.20% |
| `auto_repo_balanced` | 12797 | 1001 | 13798 | 16.25% | 22.33% |
| `manifest_section` | 14350 | 295 | 14645 | 11.11% | 12.90% |
| `manifest_cjk` | 14103 | 291 | 14394 | 12.64% | 14.40% |
| `manifest_cjk_plus_auto` | 12386 | 1161 | 13547 | 17.78% | 24.82% |

On head-to-head live `mbp` Go endpoint reading and authoring (`scripts/repo_pattern_eval.py`, 5 tasks = 2 reading + 3 `go build` authoring):

| Mode | Entries | Pass | `go build` | Steady Ctx | Author Compl Tok (Delta) | Sym Err | Avg Lat |
|---|---:|---|---:|---:|---:|---:|---:|
| `raw_go` | 0 | 5/5 (100.0%) | 3/3 | 1425 | 407 (+0.0%) | 0 | 3856ms |
| `manifest_cjk_unbalanced` | 9 | 2/5 (40.0%) | 0/3 | 918 | 155 (-61.9%) | 0 | 3074ms |
| `auto_repo_balanced` | 48 | 2/5 (40.0%) | 0/3 | 905 | 238 (-41.5%) | 2 | 4595ms |
| `manifest_section_balanced` | 9 | 3/5 (60.0%) | 3/3 | 988 | 180 (-55.8%) | 0 | 3354ms |
| `manifest_cjk_balanced` | 9 | 3/5 (60.0%) | 3/3 | 954 | 168 (-58.7%) | 0 | 3215ms |

Key head-to-head findings:
- **`manifest_cjk_unbalanced` vs balanced manifests (`0/3` -> `3/3` `go build`):** Leaving `{` and `(` unclosed inside runes caused `mbp` to drop closing `}`/`)` at EOF on all 3 authoring tasks (`0/3` compile). Enforcing full delimiter balance + whole-identifier slots raised both `manifest_section_balanced` and `manifest_cjk_balanced` to **3/3 (100%) `go build`** with **0 symbol errors**, **-55.8% / -58.7% authoring completion tokens**, and lower latency than `raw_go` (`3354ms` / `3215ms` vs `3856ms`).
- **Rubric note on `E4`/`E5`:** In both balanced manifest arms, all 3 endpoints compiled cleanly (`0` `gofmt`/`go build` errors); the `E4`/`E5` rubric misses occurred only because `mbp` chose the valid `"POST"` guard rune (`帖`/`§hm`) over the `http.MethodPost` rune (`邮`/`§hp`).
- **`auto_repo_balanced`:** Eliminated EOF brace mismatches and compressed `api.go` better than unbalanced auto-mining (`16.25%` vs `15.71%` net), while showing where unlabeled auto-generated macros (`48` entries) can still induce argument-shape slips (`④(...)`, duplicate `ProjectPath` struct field) compared with curated 9-entry repo manifests.

## Template density cap

The per-session codebook is **append-only** and sized by `MineOptions.MaxEntries` (default `64`).
Because mining happens incrementally, auto-mined templates could consume nearly the whole book on
the first observation that produced enough corpus: in the JD-269 DeepSWE A/B the
`ast_codec_templates` arm reached **60-63 templates of 64 entries** on 9 of 10 tasks, leaving
**<= 4 slots** for path prefixes for the remainder of the session. Path compression is the kind the
`ast_codec_on` arm (paths + macros, 0 templates) relies on, and that arm scored higher on 6 of 10
tasks (mean `73.09` vs `60.18`), with the largest losses on the template arm at
`cattrs-partial-structuring-recovery` (`96.1` -> `13.2`), `abs-stepped-slices` (`58.3` -> `33.3`),
and `aiomonitor-task-snapshots-diff` (`100.0` -> `77.0`).

`MineOptions.MaxTemplateEntries` caps how many of the `MaxEntries` slots templates may occupy
(default **21**, one third of 64, clamped to `MaxEntries`):

- `MineTemplates` stops once `Codebook.LenByKind(KindTemplate)` reaches the cap, and a second pass
  adds nothing.
- Freed slots stay usable: `AddPaths` runs on every observation, so later path prefixes still
  register instead of being permanently locked out.
- Repo-manifest patterns (`RegisterPattern`) are curated by the repo and are **not** capped.
- Override per process with `AST_CODEC_MAX_TEMPLATE_ENTRIES=<n>` (positive int; unset or invalid
  falls back to the default).

Template occupancy stays observable through `GET /api/codec/snapshot` (count entries with
`kind == "template"`), which is what the benchmark harness records as `codec_template_entries`.

## LiteLLM Proxy Integration

See [`integrations/litellm/README.md`](../integrations/litellm/README.md) for configuring `symbol_codec_callback.py` to decode streaming SSE responses and external tool calls transparently.
