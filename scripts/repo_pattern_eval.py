#!/usr/bin/env python3
"""Live LLM reading + compilable-Go endpoint authoring eval for repo-level pattern runes.

Tests whether an LLM can:
1. Read compressed handlers from internal/dashboard/api.go accurately (E1..E2).
2. Author new Go HTTP endpoints directly in rune space (E3..E5) that stream-decode
   via StreamingDecoder into valid, gofmt-clean, `go build`-compilable Go code.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from concept_eval import (  # noqa: E402
    ESCAPE_SIGIL,
    POOL_SET,
    StreamingDecoder,
    UNRESOLVED_SECTION_RE,
    call_chat,
    strip_think_and_fences,
)

GO_FENCE_RE = re.compile(r"^```(?:go|golang)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def strip_go_fences(text: str) -> str:
    visible, _ = strip_think_and_fences(text)
    m = GO_FENCE_RE.match(visible)
    if m:
        return m.group(1).strip()
    # Extract fenced block if prose surrounded a single Go code fence.
    m2 = re.search(r"```(?:go|golang)\s*\n(.*?)\n```", visible, re.DOTALL)
    if m2:
        return m2.group(1).strip()
    return visible.strip()


def count_unresolved_symbols(decoded: str, snapshot: Dict[str, Any]) -> int:
    errs = len(UNRESOLVED_SECTION_RE.findall(decoded))
    active_custom = {
        e.get("symbol", "")
        for e in (snapshot.get("entries") or [])
        if e.get("symbol", "") and not e.get("symbol", "").startswith(ESCAPE_SIGIL)
    }
    for sym in active_custom:
        if sym in decoded:
            errs += decoded.count(sym)
    for ch in decoded:
        if ch in POOL_SET and ch in {e.get("symbol", "") for e in (snapshot.get("entries") or [])}:
            errs += 1
    return errs


def verify_go_compiles(decoded_code: str) -> Tuple[bool, str]:
    src = (
        "package epcheck\n\n"
        "import (\n"
        "\t\"encoding/json\"\n"
        "\t\"net/http\"\n"
        ")\n\n"
        "var _ = json.Marshal\n"
        "var _ = http.StatusOK\n\n"
        + decoded_code.strip()
        + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="epcheck_") as td:
        root = Path(td)
        (root / "go.mod").write_text("module epcheck\n\ngo 1.25\n", encoding="utf-8")
        handlers = root / "handlers.go"
        handlers.write_text(src, encoding="utf-8")

        fmt_proc = subprocess.run(
            ["gofmt", "-e", str(handlers)],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if fmt_proc.returncode != 0:
            return False, f"gofmt: {(fmt_proc.stderr or fmt_proc.stdout).strip()[:240]}"

        env = os.environ.copy()
        env["GOWORK"] = "off"
        build_proc = subprocess.run(
            ["go", "build", "./..."],
            cwd=td,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if build_proc.returncode != 0:
            return False, f"go build: {(build_proc.stderr or build_proc.stdout).strip()[:240]}"
        return True, ""


def load_or_dump_dataset(dataset_path: Optional[str]) -> List[Dict[str, Any]]:
    if dataset_path:
        return json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    repo_root = SCRIPT_DIR.parent
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        env = os.environ.copy()
        env["AST_DUMP_REPO_PATTERN_EVAL"] = tmp_path
        env["GOWORK"] = "off"
        proc = subprocess.run(
            ["go", "test", "-tags", "sqlite_fts5", "-run", "TestDumpRepoPatternEvalDataset", "./internal/codec/..."],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"TestDumpRepoPatternEvalDataset failed:\n{proc.stdout}\n{proc.stderr}")
        return json.loads(Path(tmp_path).read_text(encoding="utf-8"))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def verify_dry_run(dataset: List[Dict[str, Any]]) -> None:
    raw_mode = next((m for m in dataset if m["mode"] == "raw_go"), None)
    if raw_mode is None:
        raise RuntimeError("dataset missing 'raw_go' mode")
    raw_by_id = {t["id"]: t["context"] for t in raw_mode["tasks"]}

    for mode_obj in dataset:
        mode = mode_obj["mode"]
        dec = StreamingDecoder(mode_obj["snapshot"])
        for task in mode_obj["tasks"]:
            expected = raw_by_id[task["id"]]
            if dec.decode(task["context"]) != expected:
                raise AssertionError(f"decode parity mismatch mode={mode} task={task['id']}")
            for step in (1, 3):
                s = task["context"]
                dec.reset()
                chunked = "".join(dec.write(s[i : i + step]) for i in range(0, len(s), step)) + dec.flush()
                if chunked != expected:
                    raise AssertionError(f"chunked parity mismatch mode={mode} task={task['id']} step={step}")

    ok, err = verify_go_compiles(
        'func handleSmoke(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set("Content-Type", "application/json")\n\tjson.NewEncoder(w).Encode(map[string]string{"ok": "1"})\n}'
    )
    if not ok:
        raise RuntimeError(f"go build compile verifier failed in dry-run: {err}")

    print(
        f"DRY-RUN OK: verified byte-exact parity ({len(dataset)} modes x {len(raw_by_id)} tasks) "
        f"+ gofmt/go build compile harness OK."
    )


def grade_task(task: Dict[str, Any], raw_content: str, dec: StreamingDecoder, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    raw_clean = strip_go_fences(raw_content)
    decoded = dec.decode(raw_clean)
    passed = True
    reasons: List[str] = []

    for sub in task.get("expected_all") or []:
        if sub not in decoded:
            passed = False
            reasons.append(f"missing {sub!r}")

    unresolved = count_unresolved_symbols(decoded, snapshot)
    if unresolved > 0:
        passed = False
        reasons.append(f"unresolved_symbols={unresolved}")

    compiles: Optional[bool] = None
    compile_err = ""
    if task.get("require_build"):
        compiles, compile_err = verify_go_compiles(decoded)
        if not compiles:
            passed = False
            reasons.append(compile_err)

    syms = [e.get("symbol", "") for e in (snapshot.get("entries") or []) if e.get("symbol")]
    used_runes = [s for s in syms if s in raw_clean]
    return {
        "passed": passed,
        "reasons": reasons,
        "compiles": compiles,
        "compile_error": compile_err,
        "used_pattern_runes": len(used_runes) > 0,
        "runes_used_list": used_runes,
        "unresolved_symbols": unresolved,
        "raw_chars": len(raw_clean),
        "decoded_chars": len(decoded),
        "raw_output": raw_clean,
        "decoded_output": decoded,
    }


def run_eval(dataset: List[Dict[str, Any]], base_url: str, api_key: str, model: str, max_tokens: int, timeout: float) -> Dict[str, Any]:
    rows = []
    raw_author_comp_baseline = 0
    for mode_obj in dataset:
        mode = mode_obj["mode"]
        snap = mode_obj["snapshot"]
        dec = StreamingDecoder(snap)
        runs = []
        for task in mode_obj["tasks"]:
            user_prompt = f"{task['context']}\n\nTask: {task['prompt']}"
            resp = call_chat(base_url, api_key, model, mode_obj["system_prompt"], user_prompt, max_tokens, timeout)
            gr = grade_task(task, resp["content"], dec, snap)
            runs.append({
                "id": task["id"],
                "category": task["category"],
                "context_tokens_est": task["context_tokens"],
                "require_build": bool(task.get("require_build")),
                **resp,
                **gr,
            })

        n = len(runs)
        build_runs = [r for r in runs if r["require_build"]]
        build_pass = sum(1 for r in build_runs if r["compiles"])
        author_compl = sum(r["completion_tokens"] for r in build_runs)
        if mode == "raw_go":
            raw_author_comp_baseline = author_compl
        author_delta_pct = 0.0
        if raw_author_comp_baseline > 0:
            author_delta_pct = 100.0 * (author_compl - raw_author_comp_baseline) / raw_author_comp_baseline

        rows.append({
            "mode": mode,
            "entries": len(snap.get("entries") or []),
            "legend_tokens": mode_obj.get("legend_tokens", 0),
            "passed": sum(1 for r in runs if r["passed"]),
            "total": n,
            "accuracy_pct": 100.0 * sum(1 for r in runs if r["passed"]) / n,
            "build_passed": build_pass,
            "build_total": len(build_runs),
            "avg_prompt_tokens": sum(r["prompt_tokens"] for r in runs) / n,
            "avg_steady_context_tokens": sum(r["context_tokens_est"] for r in runs) / n,
            "author_completion_tokens": author_compl,
            "author_compl_delta_pct": author_delta_pct,
            "author_used_rune_tasks": sum(1 for r in build_runs if r["used_pattern_runes"]),
            "symbol_errors": sum(r["unresolved_symbols"] for r in runs),
            "avg_latency_ms": sum(r["latency_ms"] for r in runs) / n,
            "tasks": runs,
        })
    return {"model": model, "base_url": base_url, "modes": rows}


def print_report(rep: Dict[str, Any]) -> None:
    print(f"\n### Live Repo Pattern & Go Authoring Eval — `{rep['model']}`\n")
    print("| Mode | Entries | Pass | go build | Steady Ctx | Author Compl Tok (Delta) | Author Used Runes | Sym Err | Avg Lat |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in rep["modes"]:
        print(
            f"| `{m['mode']}` | {m['entries']} | {m['passed']}/{m['total']} ({m['accuracy_pct']:.1f}%) "
            f"| {m['build_passed']}/{m['build_total']} | {m['avg_steady_context_tokens']:.0f} "
            f"| {m['author_completion_tokens']} ({m['author_compl_delta_pct']:+.1f}%) "
            f"| {m['author_used_rune_tasks']}/{m['build_total']} | {m['symbol_errors']} | {m['avg_latency_ms']:.0f}ms |"
        )
    print("\nBreakdown:")
    for m in rep["modes"]:
        fails = [f"{t['id']}({'; '.join(t['reasons'])})" for t in m["tasks"] if not t["passed"]]
        print(f"- `{m['mode']}`: {'ALL PASSED' if not fails else 'FAILS: ' + ' | '.join(fails)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live LLM repo pattern & Go build authoring eval")
    parser.add_argument("--dataset")
    parser.add_argument("--base-url", default=os.environ.get("CODEC_EVAL_BASE_URL", "https://ai.jasondale.me/v1"))
    parser.add_argument("--models", default=os.environ.get("CODEC_EVAL_MODEL", "mbp"))
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()

    dataset = load_or_dump_dataset(args.dataset)
    verify_dry_run(dataset)
    if args.dry_run:
        return 0

    api_key = os.environ.get("CODEC_EVAL_API_KEY", "")
    if not api_key:
        print("ERROR: CODEC_EVAL_API_KEY is required when not using --dry-run", file=sys.stderr)
        return 2

    reports = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        rep = run_eval(dataset, args.base_url, api_key, model, args.max_tokens, args.timeout)
        reports.append(rep)
        print_report(rep)

    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
