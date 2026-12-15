#!/usr/bin/env python3
"""Live LLM reasoning, path-tracing, and symbol-native edit A/B eval for ast-context-cache's codec.

Reads the deterministic dataset dumped by TestDumpCodecEvalDataset (or runs it on demand),
verifies lossless Python StreamingDecoder parity with Go's internal/codec, and benchmarks
accuracy, prompt tokens, completion/CoT tokens, symbol leakage, and latency across:
  - raw
  - section_mnemonic_full
  - circled_single_full
  - hybrid_full
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ESCAPE_SIGIL = "§"
SINGLE_TOKEN_POOL = [
    "①", "②", "③", "④", "⑤",
    "◆", "◇", "●", "○", "■", "□", "▲", "△", "▼", "▽", "★", "☆", "◎", "►", "▶", "▪", "▫", "▬",
    "λ", "ψ", "Ω", "δ", "θ", "ξ", "Σ", "Φ", "Λ", "Θ", "Γ", "α", "β", "γ", "ε", "ζ", "η", "κ", "ν", "π", "σ", "τ", "φ", "χ", "ω",
]
POOL_SET = set(SINGLE_TOKEN_POOL)
UNRESOLVED_SECTION_RE = re.compile(r"§[a-zA-Z0-9]{2}")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


class TrieNode:
    __slots__ = ("children", "has_value", "value")

    def __init__(self) -> None:
        self.children: Dict[int, TrieNode] = {}
        self.has_value: bool = False
        self.value: str = ""

    def insert(self, pattern: str, value: str) -> None:
        cur = self
        for b in pattern.encode("utf-8"):
            nxt = cur.children.get(b)
            if nxt is None:
                nxt = TrieNode()
                cur.children[b] = nxt
            cur = nxt
        cur.has_value = True
        cur.value = value


class StreamingDecoder:
    """Byte-trie streaming decoder matching internal/codec/decoder.go."""

    def __init__(self, snapshot: Dict[str, Any]) -> None:
        self.root = TrieNode()
        sigil = snapshot.get("escape_sigil") or ESCAPE_SIGIL
        self.root.insert(sigil + sigil, sigil)
        alphabet = snapshot.get("alphabet") or "section_mnemonic"
        if alphabet != "section_mnemonic":
            for g in SINGLE_TOKEN_POOL:
                self.root.insert(sigil + g, g)
        for entry in snapshot.get("entries") or []:
            sym = entry.get("symbol", "")
            value = entry.get("value", "")
            if sym:
                self.root.insert(sym, value)
        self.cur = self.root
        self.buf = bytearray()

    def reset(self) -> None:
        self.cur = self.root
        self.buf.clear()

    def _feed_byte(self, b: int, out: bytearray) -> None:
        if self.cur is self.root:
            nxt = self.root.children.get(b)
            if nxt is None:
                out.append(b)
                return
            if nxt.has_value and not nxt.children:
                out.extend(nxt.value.encode("utf-8"))
                return
            self.cur = nxt
            self.buf.append(b)
            return

        nxt = self.cur.children.get(b)
        if nxt is not None:
            if nxt.has_value and not nxt.children:
                out.extend(nxt.value.encode("utf-8"))
                self.cur = self.root
                self.buf.clear()
                return
            self.cur = nxt
            self.buf.append(b)
            return

        if self.cur.has_value:
            out.extend(self.cur.value.encode("utf-8"))
            self.cur = self.root
            self.buf.clear()
            self._feed_byte(b, out)
            return

        out.append(self.buf[0])
        replay = bytes(self.buf[1:])
        self.cur = self.root
        self.buf.clear()
        for rb in replay:
            self._feed_byte(rb, out)
        self._feed_byte(b, out)

    def write(self, chunk: str) -> str:
        if not chunk:
            return ""
        out = bytearray()
        for b in chunk.encode("utf-8"):
            self._feed_byte(b, out)
        return out.decode("utf-8", errors="replace")

    def flush(self) -> str:
        if not self.buf:
            return ""
        s = self.buf.decode("utf-8", errors="replace")
        self.reset()
        return s

    def decode(self, text: str) -> str:
        if not text:
            return ""
        self.reset()
        res = self.write(text)
        tail = self.flush()
        return res + tail


def load_or_dump_dataset(dataset_path: Optional[str]) -> List[Dict[str, Any]]:
    if dataset_path:
        return json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    repo_root = Path(__file__).resolve().parent.parent
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        env = os.environ.copy()
        env["AST_DUMP_CODEC_EVAL"] = tmp_path
        env["GOWORK"] = "off"
        cmd = ["go", "test", "-run", "TestDumpCodecEvalDataset", "./internal/codec/..."]
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"TestDumpCodecEvalDataset failed:\n{proc.stdout}\n{proc.stderr}")
        return json.loads(Path(tmp_path).read_text(encoding="utf-8"))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def verify_dry_run(dataset: List[Dict[str, Any]]) -> None:
    raw_mode = next((m for m in dataset if m["mode"] == "raw"), None)
    if raw_mode is None:
        raise RuntimeError("dataset missing 'raw' mode")
    raw_by_id = {t["id"]: t["context"] for t in raw_mode["tasks"]}

    for mode_obj in dataset:
        mode = mode_obj["mode"]
        dec = StreamingDecoder(mode_obj["snapshot"])
        for task in mode_obj["tasks"]:
            decoded = dec.decode(task["context"])
            expected = raw_by_id[task["id"]]
            if decoded != expected:
                raise AssertionError(f"Parity mismatch in mode={mode} task={task['id']}: len {len(decoded)} vs {len(expected)}")
            # Also verify split-chunk streaming equivalence at 1-char, 3-char, and 2-byte splits.
            for step in (1, 3):
                s = task["context"]
                dec.reset()
                out = "".join(dec.write(s[i : i + step]) for i in range(0, len(s), step)) + dec.flush()
                if out != expected:
                    raise AssertionError(f"Chunked decode mismatch in mode={mode} task={task['id']} step={step}")
            dec.reset()
            out_bytes = bytearray()
            for b in task["context"].encode("utf-8"):
                dec._feed_byte(b, out_bytes)
            tail = dec.flush()
            if out_bytes.decode("utf-8") + tail != expected:
                raise AssertionError(f"Byte-level decode mismatch in mode={mode} task={task['id']}")
    print(f"DRY-RUN OK: verified byte-exact parity across {len(dataset)} modes x {len(raw_by_id)} tasks.")


def call_chat(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    timeout: float,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {model}: {err_body[:400]}") from e
    latency_ms = (time.perf_counter() - t0) * 1000.0
    data = json.loads(raw)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "content": content,
        "reasoning_content": reasoning_content,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "latency_ms": latency_ms,
        "finish_reason": choice.get("finish_reason") or "",
    }


def strip_think_and_fences(text: str) -> Tuple[str, str]:
    thinks = THINK_BLOCK_RE.findall(text)
    visible = THINK_BLOCK_RE.sub("", text).strip()
    m = FENCE_RE.match(visible)
    if m:
        visible = m.group(1).strip()
    return visible, "\n".join(thinks)


def decode_json_values(obj: Any, dec: StreamingDecoder) -> Any:
    if isinstance(obj, str):
        return dec.decode(obj)
    if isinstance(obj, list):
        return [decode_json_values(v, dec) for v in obj]
    if isinstance(obj, dict):
        return {dec.decode(k) if isinstance(k, str) else k: decode_json_values(v, dec) for k, v in obj.items()}
    return obj


def try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def count_symbol_errors(decoded_text: str, snapshot: Dict[str, Any]) -> int:
    errs = len(UNRESOLVED_SECTION_RE.findall(decoded_text))
    active_syms = {e.get("symbol", "") for e in (snapshot.get("entries") or [])}
    for ch in decoded_text:
        if ch in POOL_SET and ch in active_syms:
            errs += 1
    return errs


def used_any_symbol(raw_text: str, snapshot: Dict[str, Any]) -> bool:
    for e in snapshot.get("entries") or []:
        sym = e.get("symbol", "")
        if sym and sym in raw_text:
            return True
    return False


def grade_task(task: Dict[str, Any], raw_content: str, dec: StreamingDecoder, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    visible, think_text = strip_think_and_fences(raw_content)
    decoded_text = dec.decode(visible)

    passed = True
    reasons: List[str] = []

    expected_json = task.get("expected_json")
    if expected_json:
        parsed_sym = try_parse_json(visible)
        if parsed_sym is not None:
            parsed = decode_json_values(parsed_sym, dec)
        else:
            parsed = try_parse_json(decoded_text)
        if not isinstance(parsed, dict):
            passed = False
            reasons.append("invalid JSON")
        else:
            for k, want in expected_json.items():
                got = parsed.get(k)
                if isinstance(want, (int, float)) and isinstance(got, (int, float)):
                    if float(got) != float(want):
                        passed = False
                        reasons.append(f"{k}={got!r} != {want!r}")
                elif got != want:
                    passed = False
                    reasons.append(f"{k}={got!r} != {want!r}")
            decoded_text = json.dumps(parsed, ensure_ascii=False)

    for sub in task.get("expected_all") or []:
        if sub not in decoded_text:
            passed = False
            reasons.append(f"missing {sub!r}")

    sym_errors = count_symbol_errors(decoded_text, snapshot)
    if sym_errors > 0 and task.get("expected_json"):
        # Unresolved codec symbol leaked inside JSON payload.
        reasons.append(f"unresolved_symbols={sym_errors}")

    return {
        "passed": passed,
        "reasons": reasons,
        "decoded_preview": decoded_text[:180],
        "stayed_in_symbol_space": used_any_symbol(visible, snapshot),
        "symbol_errors": sym_errors,
        "has_inline_think": bool(think_text),
    }


def run_eval(
    dataset: List[Dict[str, Any]],
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
) -> Dict[str, Any]:
    results_by_mode: List[Dict[str, Any]] = []
    raw_total_tokens_baseline = 0

    for mode_obj in dataset:
        mode = mode_obj["mode"]
        snap = mode_obj["snapshot"]
        dec = StreamingDecoder(snap)
        sys_prompt = mode_obj["system_prompt"]

        task_runs = []
        for task in mode_obj["tasks"]:
            user_prompt = f"{task['context']}\n\nTask: {task['prompt']}"
            resp = call_chat(base_url, api_key, model, sys_prompt, user_prompt, max_tokens, timeout)
            grade = grade_task(task, resp["content"], dec, snap)
            steady_prompt_tok = task["context_tokens"]
            task_runs.append({
                "id": task["id"],
                "category": task["category"],
                "context_tokens_est": task["context_tokens"],
                "legend_tokens_est": task["legend_tokens"],
                "steady_prompt_tokens": steady_prompt_tok,
                **resp,
                **grade,
            })

        n = len(task_runs)
        passed = sum(1 for r in task_runs if r["passed"])
        tot_prompt = sum(r["prompt_tokens"] for r in task_runs)
        tot_comp = sum(r["completion_tokens"] for r in task_runs)
        tot_reason = sum(r["reasoning_tokens"] for r in task_runs)
        tot_all = sum(r["total_tokens"] for r in task_runs)
        tot_steady = sum(r["steady_prompt_tokens"] for r in task_runs)
        avg_lat = sum(r["latency_ms"] for r in task_runs) / n
        sym_space = sum(1 for r in task_runs if r["stayed_in_symbol_space"])
        sym_errs = sum(r["symbol_errors"] for r in task_runs)

        if mode == "raw":
            raw_total_tokens_baseline = tot_all

        delta_pct = 0.0
        if raw_total_tokens_baseline > 0:
            delta_pct = 100.0 * (tot_all - raw_total_tokens_baseline) / raw_total_tokens_baseline

        results_by_mode.append({
            "mode": mode,
            "entries": len(snap.get("entries") or []),
            "passed": passed,
            "total": n,
            "accuracy_pct": 100.0 * passed / n,
            "avg_prompt_tokens": tot_prompt / n,
            "avg_steady_context_tokens": tot_steady / n,
            "avg_completion_tokens": tot_comp / n,
            "avg_reasoning_tokens": tot_reason / n,
            "total_tokens": tot_all,
            "delta_vs_raw_pct": delta_pct,
            "stayed_in_symbol_space": sym_space,
            "symbol_errors": sym_errs,
            "avg_latency_ms": avg_lat,
            "tasks": task_runs,
        })

    return {"model": model, "base_url": base_url, "modes": results_by_mode}


def print_markdown_report(report: Dict[str, Any]) -> None:
    print(f"\n### Live Codec Eval — Model: `{report['model']}`\n")
    print("| Mode | Entries | Accuracy | Avg Prompt Tok | Avg Context Tok (no legend) | Avg Compl (CoT) Tok | Total Tok | Delta vs Raw | Used Symbols | Sym Errors | Avg Latency |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in report["modes"]:
        print(
            f"| `{m['mode']}` | {m['entries']} | {m['passed']}/{m['total']} ({m['accuracy_pct']:.1f}%) "
            f"| {m['avg_prompt_tokens']:.0f} | {m['avg_steady_context_tokens']:.0f} "
            f"| {m['avg_completion_tokens']:.0f} ({m['avg_reasoning_tokens']:.0f}) "
            f"| {m['total_tokens']} | {m['delta_vs_raw_pct']:+.1f}% "
            f"| {m['stayed_in_symbol_space']}/{m['total']} | {m['symbol_errors']} | {m['avg_latency_ms']:.0f}ms |"
        )
    print("\nTask breakdown:")
    for m in report["modes"]:
        fails = [f"{t['id']}({','.join(t['reasons'])})" for t in m["tasks"] if not t["passed"]]
        print(f"- `{m['mode']}`: {'ALL PASSED' if not fails else 'FAILS: ' + '; '.join(fails)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live LLM A/B eval for ast-context-cache symbol codec")
    parser.add_argument("--dataset", help="Path to JSON dataset dumped by TestDumpCodecEvalDataset")
    parser.add_argument("--base-url", default=os.environ.get("CODEC_EVAL_BASE_URL", "https://ai.jasondale.me/v1"))
    parser.add_argument("--models", default=os.environ.get("CODEC_EVAL_MODEL", "mbp"), help="Comma-separated model IDs")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--dry-run", action="store_true", help="Verify dataset & Python StreamingDecoder parity without calling any LLM")
    parser.add_argument("--out", help="Optional path to write full JSON results")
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
        print_markdown_report(rep)

    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
