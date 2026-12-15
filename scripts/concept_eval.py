#!/usr/bin/env python3
"""Live LLM A/B evaluation for parameterized structural templates and semantic concept runes.

Verifies Python/Go byte-exact StreamingDecoder parity across code_suite (raw, hybrid_full,
hybrid_tmpl) and evaluates ONNX-clustered concept_suite across:
  - english_raw
  - greek_opaque (control)
  - logic_mnemonic
  - cjk_ideograph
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
ESCAPE_SIGIL_BYTES = ESCAPE_SIGIL.encode("utf-8")
SINGLE_TOKEN_POOL = [
    "①", "②", "③", "④", "⑤",
    "◆", "◇", "●", "○", "■", "□", "▲", "△", "▼", "▽", "★", "☆", "◎", "►", "▶", "▪", "▫", "▬",
    "λ", "ψ", "Ω", "δ", "θ", "ξ", "Σ", "Φ", "Λ", "Θ", "Γ", "α", "β", "γ", "ε", "ζ", "η", "κ", "ν", "π", "σ", "τ", "φ", "χ", "ω",
]
POOL_SET = set(SINGLE_TOKEN_POOL)
UNRESOLVED_SECTION_RE = re.compile(r"§[a-zA-Z0-9]{2}")
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def expand_template(tmpl: str, args: List[str]) -> str:
    if not args or "$" not in tmpl:
        return tmpl
    out: List[str] = []
    i = 0
    n = len(tmpl)
    while i < n:
        if tmpl[i] == "$" and i + 1 < n and "1" <= tmpl[i + 1] <= "9":
            if i + 2 >= n or not ("0" <= tmpl[i + 2] <= "9"):
                slot = ord(tmpl[i + 1]) - ord("1")
                if 0 <= slot < len(args):
                    out.append(args[slot])
                    i += 2
                    continue
        out.append(tmpl[i])
        i += 1
    return "".join(out)


def has_odd_trailing_sigil(buf: bytearray) -> bool:
    count = 0
    pos = len(buf)
    step = len(ESCAPE_SIGIL_BYTES)
    while pos >= step and bytes(buf[pos - step : pos]) == ESCAPE_SIGIL_BYTES:
        count += 1
        pos -= step
    return (count % 2) == 1


def trim_arg_leading_space(buf: bytearray, trim: bool) -> str:
    s = bytes(buf).decode("utf-8", errors="replace")
    if trim and s.startswith(" "):
        return s[1:]
    return s


class TrieNode:
    __slots__ = ("children", "has_value", "value", "arity")

    def __init__(self) -> None:
        self.children: Dict[int, TrieNode] = {}
        self.has_value: bool = False
        self.value: str = ""
        self.arity: int = 0

    def insert(self, pattern: str, value: str, arity: int = 0) -> None:
        cur = self
        for b in pattern.encode("utf-8"):
            nxt = cur.children.get(b)
            if nxt is None:
                nxt = TrieNode()
                cur.children[b] = nxt
            cur = nxt
        cur.has_value = True
        cur.value = value
        cur.arity = arity


class StreamingDecoder:
    """Byte-trie streaming decoder matching internal/codec/decoder.go (including KindTemplate)."""

    def __init__(self, snapshot: Dict[str, Any], _root_override: Optional[TrieNode] = None) -> None:
        if _root_override is not None:
            self.root = _root_override
            self.sub_root = None
        else:
            self.root = TrieNode()
            self.sub_root = TrieNode()
            sigil = snapshot.get("escape_sigil") or ESCAPE_SIGIL
            self.root.insert(sigil + sigil, sigil)
            self.sub_root.insert(sigil + sigil, sigil)
            self.sub_root.insert(sigil + ",", ",")
            self.sub_root.insert(sigil + ")", ")")

            alphabet = snapshot.get("alphabet") or "section_mnemonic"
            if alphabet != "section_mnemonic":
                for g in SINGLE_TOKEN_POOL:
                    self.root.insert(sigil + g, g)
                    self.sub_root.insert(sigil + g, g)

            has_templates = False
            for entry in snapshot.get("entries") or []:
                sym = entry.get("symbol", "")
                value = entry.get("value", "")
                kind = entry.get("kind", "")
                arity = int(entry.get("arity") or 0)
                if not sym:
                    continue
                if not sym.startswith(sigil) and sym not in POOL_SET:
                    self.root.insert(sigil + sym, sym, 0)
                    self.sub_root.insert(sigil + sym, sym, 0)
                if kind == "template" and arity > 0:
                    self.root.insert(sym, value, arity)
                    has_templates = True
                else:
                    self.root.insert(sym, value, 0)
                    self.sub_root.insert(sym, value, 0)
            if not has_templates:
                self.sub_root = None

        self.cur = self.root
        self.buf = bytearray()
        self.await_open_paren = False
        self.in_call = False
        self.call_tmpl = ""
        self.call_arity = 0
        self.call_raw = bytearray()
        self.call_args: List[str] = []
        self.arg_buf = bytearray()
        self.quote = 0
        self.escaped = False
        self.paren_depth = 0

    def reset_call_state(self) -> None:
        self.await_open_paren = False
        self.in_call = False
        self.call_tmpl = ""
        self.call_arity = 0
        self.call_raw.clear()
        self.call_args.clear()
        self.arg_buf.clear()
        self.quote = 0
        self.escaped = False
        self.paren_depth = 0

    def reset(self) -> None:
        self.cur = self.root
        self.buf.clear()
        self.reset_call_state()

    def _emit_terminal(self, node: TrieNode, matched_raw: bytes, out: bytearray) -> None:
        if node.arity > 0:
            self.await_open_paren = True
            self.call_tmpl = node.value
            self.call_arity = node.arity
            self.call_raw = bytearray(matched_raw)
            return
        out.extend(node.value.encode("utf-8"))

    def _decode_with_subroot(self, text: str) -> str:
        if not text or self.sub_root is None:
            return text
        sub = StreamingDecoder({}, _root_override=self.sub_root)
        return sub.decode(text)

    def _feed_in_call_byte(self, b: int, out: bytearray) -> None:
        self.call_raw.append(b)
        if len(self.call_raw) > 2048 or (self.quote == 0 and b == ord("\n")):
            out.extend(self.call_raw)
            self.reset_call_state()
            return

        if self.quote != 0:
            self.arg_buf.append(b)
            if self.escaped:
                self.escaped = False
                return
            if b == ord("\\") and self.quote in (ord('"'), ord("'")):
                self.escaped = True
                return
            if b == self.quote:
                self.quote = 0
            return

        if b in (ord('"'), ord("'"), ord("`")):
            self.quote = b
            self.escaped = False
            self.arg_buf.append(b)
            return

        if b == ord("("):
            self.paren_depth += 1
            self.arg_buf.append(b)
            return

        escaped_punct = has_odd_trailing_sigil(self.arg_buf)
        if b == ord(",") and not escaped_punct and self.paren_depth == 0 and len(self.call_args) < self.call_arity - 1:
            self.call_args.append(trim_arg_leading_space(self.arg_buf, len(self.call_args) > 0))
            self.arg_buf.clear()
            return

        if b == ord(")") and not escaped_punct:
            if self.paren_depth > 0:
                self.paren_depth -= 1
                self.arg_buf.append(b)
                return
            self.call_args.append(trim_arg_leading_space(self.arg_buf, len(self.call_args) > 0))
            if len(self.call_args) == self.call_arity:
                dec_args = [self._decode_with_subroot(a) for a in self.call_args]
                expanded = expand_template(self.call_tmpl, dec_args)
                out.extend(expanded.encode("utf-8"))
                self.reset_call_state()
                return
            out.extend(self.call_raw)
            self.reset_call_state()
            return

        self.arg_buf.append(b)

    def _feed_byte(self, b: int, out: bytearray) -> None:
        if self.await_open_paren:
            self.await_open_paren = False
            if b == ord("("):
                self.in_call = True
                self.call_raw.append(ord("("))
                self.call_args.clear()
                self.arg_buf.clear()
                self.quote = 0
                self.escaped = False
                self.paren_depth = 0
                return
            out.extend(self.call_raw)
            self.reset_call_state()

        if self.in_call:
            self._feed_in_call_byte(b, out)
            return

        if self.cur is self.root:
            nxt = self.root.children.get(b)
            if nxt is None:
                out.append(b)
                return
            if nxt.has_value and not nxt.children:
                self._emit_terminal(nxt, bytes([b]), out)
                return
            self.cur = nxt
            self.buf.append(b)
            return

        nxt = self.cur.children.get(b)
        if nxt is not None:
            if nxt.has_value and not nxt.children:
                raw = bytes(self.buf) + bytes([b])
                self.cur = self.root
                self.buf.clear()
                self._emit_terminal(nxt, raw, out)
                return
            self.cur = nxt
            self.buf.append(b)
            return

        if self.cur.has_value:
            node = self.cur
            raw = bytes(self.buf)
            self.cur = self.root
            self.buf.clear()
            self._emit_terminal(node, raw, out)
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
        if not self.call_raw and not self.buf:
            self.reset_call_state()
            return ""
        raw = bytes(self.call_raw) + bytes(self.buf)
        self.reset()
        return raw.decode("utf-8", errors="replace")

    def decode(self, text: str) -> str:
        if not text:
            return ""
        self.reset()
        res = self.write(text)
        tail = self.flush()
        return res + tail


class ConceptDecoder:
    def __init__(self, snapshot: Dict[str, Any]) -> None:
        self.entries = list(snapshot.get("entries") or [])
        self.sorted_entries = sorted(
            [e for e in self.entries if e.get("rune")],
            key=lambda e: (-len(e["rune"]), e["rune"]),
        )
        self.active_runes = [e["rune"] for e in self.sorted_entries]

    def decode_canonical(self, text: str) -> str:
        if not text or not self.sorted_entries:
            return text
        pattern = "|".join(re.escape(e["rune"]) for e in self.sorted_entries)
        mapping = {e["rune"]: e["canonical_label"] for e in self.sorted_entries}
        return re.sub(pattern, lambda m: mapping[m.group(0)], text)


def count_cjk_chars(text: str) -> int:
    return sum(1 for ch in text if 0x4E00 <= ord(ch) <= 0x9FFF or 0x3400 <= ord(ch) <= 0x4DBF)


def count_unresolved_concept_runes(text: str, snapshot: Dict[str, Any]) -> int:
    errs = len(UNRESOLVED_SECTION_RE.findall(text))
    for e in snapshot.get("entries") or []:
        r = e.get("rune", "")
        if r and r in text:
            errs += text.count(r)
    return errs


def load_or_dump_dataset(dataset_path: Optional[str]) -> Dict[str, Any]:
    if dataset_path:
        return json.loads(Path(dataset_path).read_text(encoding="utf-8"))

    repo_root = Path(__file__).resolve().parent.parent
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        env = os.environ.copy()
        env["AST_DUMP_CONCEPT_EVAL"] = tmp_path
        proc = subprocess.run(
            ["make", "test", "TEST_PKGS=./internal/tokenbench/...", "TEST_FLAGS=-run TestDumpConceptEvalDataset"],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"TestDumpConceptEvalDataset failed:\n{proc.stdout}\n{proc.stderr}")
        return json.loads(Path(tmp_path).read_text(encoding="utf-8"))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def verify_dry_run(bundle: Dict[str, Any]) -> None:
    code_suite = bundle.get("code_suite") or []
    raw_mode = next((m for m in code_suite if m["mode"] == "raw"), None)
    if raw_mode is None:
        raise RuntimeError("code_suite missing raw mode")
    raw_by_id = {t["id"]: t["context"] for t in raw_mode["tasks"]}

    for mode_obj in code_suite:
        mode = mode_obj["mode"]
        dec = StreamingDecoder(mode_obj["snapshot"])
        for task in mode_obj["tasks"]:
            expected = raw_by_id[task["id"]]
            if dec.decode(task["context"]) != expected:
                raise AssertionError(f"code_suite decode mismatch mode={mode} task={task['id']}")
            for step in (1, 3):
                s = task["context"]
                dec.reset()
                out = "".join(dec.write(s[i : i + step]) for i in range(0, len(s), step)) + dec.flush()
                if out != expected:
                    raise AssertionError(f"code_suite chunk mismatch mode={mode} task={task['id']} step={step}")

    concept_suite = bundle.get("concept_suite") or []
    for mode_obj in concept_suite:
        snap = mode_obj["snapshot"]
        cd = ConceptDecoder(snap)
        for e in snap.get("entries") or []:
            r = e.get("rune", "")
            if r and cd.decode_canonical(r) != e.get("canonical_label"):
                raise AssertionError(f"concept decode mismatch for rune {r!r}")

    print(
        f"DRY-RUN OK: verified byte-exact code_suite ({len(code_suite)} modes x {len(raw_by_id)} tasks) "
        f"and concept_suite ({len(concept_suite)} modes)."
    )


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
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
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
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "content": msg.get("content") or "",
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


def grade_code_task(task: Dict[str, Any], raw_content: str, dec: StreamingDecoder, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    visible, _ = strip_think_and_fences(raw_content)
    decoded_text = dec.decode(visible)
    passed = True
    reasons: List[str] = []

    expected_json = task.get("expected_json")
    if expected_json:
        parsed_sym = try_parse_json(visible)
        parsed = decode_json_values(parsed_sym, dec) if parsed_sym is not None else try_parse_json(decoded_text)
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

    sym_errors = len(UNRESOLVED_SECTION_RE.findall(decoded_text))
    active_syms = {e.get("symbol", "") for e in (snapshot.get("entries") or [])}
    for ch in decoded_text:
        if ch in POOL_SET and ch in active_syms:
            sym_errors += 1

    tmpl_syms = {e.get("symbol", "") for e in (snapshot.get("entries") or []) if e.get("kind") == "template"}
    used_sym = any((e.get("symbol", "") and e.get("symbol", "") in visible) for e in (snapshot.get("entries") or []))
    used_tmpl = any((s and (s + "(") in visible) for s in tmpl_syms)
    return {
        "passed": passed,
        "reasons": reasons,
        "stayed_in_symbol_space": used_sym,
        "used_template": used_tmpl,
        "symbol_errors": sym_errors,
        "decoded_preview": decoded_text[:180],
    }


def grade_concept_task(task: Dict[str, Any], raw_content: str, cd: ConceptDecoder, snapshot: Dict[str, Any]) -> Dict[str, Any]:
    visible, _ = strip_think_and_fences(raw_content)
    decoded_text = cd.decode_canonical(visible)
    target = visible if (task.get("require_no_cjk") or task.get("require_no_sym")) else decoded_text
    target_lower = target.lower()

    passed = True
    reasons: List[str] = []

    for sub in task.get("expected_all") or []:
        if sub.lower() not in target_lower:
            passed = False
            reasons.append(f"missing {sub!r}")

    exp_any = task.get("expected_any") or []
    if exp_any:
        hits = sum(1 for sub in exp_any if sub.lower() in target_lower)
        if hits < min(3, len(exp_any)):
            passed = False
            reasons.append(f"only {hits}/{len(exp_any)} expected concepts in decoded reply")

    for bad in task.get("forbidden_substrings") or []:
        if bad.lower() in target_lower:
            passed = False
            reasons.append(f"forbidden {bad!r} appeared")

    cjk_leaks = count_cjk_chars(visible)
    sym_leaks = count_unresolved_concept_runes(visible, snapshot)
    if task.get("require_no_cjk") and cjk_leaks > 0:
        passed = False
        reasons.append(f"cjk_leaks={cjk_leaks}")
    if task.get("require_no_sym") and sym_leaks > 0:
        passed = False
        reasons.append(f"sym_leaks={sym_leaks}")

    used_rune = any(r in visible for r in cd.active_runes)
    return {
        "passed": passed,
        "reasons": reasons,
        "used_rune": used_rune,
        "cjk_leaks": cjk_leaks,
        "sym_leaks": sym_leaks,
        "raw_preview": visible[:180],
        "decoded_preview": decoded_text[:180],
    }


def run_code_suite(suite: List[Dict[str, Any]], base_url: str, api_key: str, model: str, max_tokens: int, timeout: float) -> List[Dict[str, Any]]:
    rows = []
    raw_tot = 0
    for mode_obj in suite:
        mode = mode_obj["mode"]
        snap = mode_obj["snapshot"]
        dec = StreamingDecoder(snap)
        runs = []
        for task in mode_obj["tasks"]:
            user_prompt = f"{task['context']}\n\nTask: {task['prompt']}"
            resp = call_chat(base_url, api_key, model, mode_obj["system_prompt"], user_prompt, max_tokens, timeout)
            gr = grade_code_task(task, resp["content"], dec, snap)
            runs.append({"id": task["id"], "context_tokens_est": task["context_tokens"], **resp, **gr})
        n = len(runs)
        tot_all = sum(r["total_tokens"] for r in runs)
        if mode == "raw":
            raw_tot = tot_all
        rows.append({
            "mode": mode,
            "entries": len(snap.get("entries") or []),
            "passed": sum(1 for r in runs if r["passed"]),
            "total": n,
            "accuracy_pct": 100.0 * sum(1 for r in runs if r["passed"]) / n,
            "avg_prompt_tokens": sum(r["prompt_tokens"] for r in runs) / n,
            "avg_steady_context_tokens": sum(r["context_tokens_est"] for r in runs) / n,
            "avg_completion_tokens": sum(r["completion_tokens"] for r in runs) / n,
            "total_tokens": tot_all,
            "delta_vs_raw_pct": 100.0 * (tot_all - raw_tot) / raw_tot if raw_tot else 0.0,
            "used_symbols": sum(1 for r in runs if r["stayed_in_symbol_space"]),
            "used_templates": sum(1 for r in runs if r["used_template"]),
            "symbol_errors": sum(r["symbol_errors"] for r in runs),
            "avg_latency_ms": sum(r["latency_ms"] for r in runs) / n,
            "tasks": runs,
        })
    return rows


def run_concept_suite(suite: List[Dict[str, Any]], base_url: str, api_key: str, model: str, max_tokens: int, timeout: float) -> List[Dict[str, Any]]:
    rows = []
    raw_tot = 0
    for mode_obj in suite:
        mode = mode_obj["mode"]
        snap = mode_obj["snapshot"]
        cd = ConceptDecoder(snap)
        runs = []
        for task in mode_obj["tasks"]:
            user_prompt = f"{task['context']}\n\nTask: {task['prompt']}"
            resp = call_chat(base_url, api_key, model, mode_obj["system_prompt"], user_prompt, max_tokens, timeout)
            gr = grade_concept_task(task, resp["content"], cd, snap)
            runs.append({"id": task["id"], "context_tokens_est": task["context_tokens"], **resp, **gr})
        n = len(runs)
        tot_all = sum(r["total_tokens"] for r in runs)
        if mode == "english_raw":
            raw_tot = tot_all
        c6 = next((r for r in runs if r["id"] == "C6_english_user_translation"), {})
        c4 = next((r for r in runs if r["id"] == "C4_concept_space_handoff"), {})
        rows.append({
            "mode": mode,
            "concepts": len(snap.get("entries") or []),
            "passed": sum(1 for r in runs if r["passed"]),
            "total": n,
            "accuracy_pct": 100.0 * sum(1 for r in runs if r["passed"]) / n,
            "avg_prompt_tokens": sum(r["prompt_tokens"] for r in runs) / n,
            "avg_steady_context_tokens": sum(r["context_tokens_est"] for r in runs) / n,
            "avg_completion_tokens": sum(r["completion_tokens"] for r in runs) / n,
            "total_tokens": tot_all,
            "delta_vs_raw_pct": 100.0 * (tot_all - raw_tot) / raw_tot if raw_tot else 0.0,
            "used_runes_tasks": sum(1 for r in runs if r["used_rune"]),
            "c4_used_rune": c4.get("used_rune", False),
            "c4_completion_tok": c4.get("completion_tokens", 0),
            "c6_cjk_leaks": c6.get("cjk_leaks", 0),
            "c6_sym_leaks": c6.get("sym_leaks", 0),
            "avg_latency_ms": sum(r["latency_ms"] for r in runs) / n,
            "tasks": runs,
        })
    return rows


def print_reports(model: str, code_rows: List[Dict[str, Any]], concept_rows: List[Dict[str, Any]]) -> None:
    if code_rows:
        print(f"\n### Live `code_suite` Eval — `{model}`\n")
        print("| Mode | Entries | Accuracy | Avg Prompt | Steady Ctx | Avg Compl | Total Tok | Delta | Used Sym | Used Tmpl | Sym Err | Avg Lat |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in code_rows:
            print(
                f"| `{m['mode']}` | {m['entries']} | {m['passed']}/{m['total']} ({m['accuracy_pct']:.1f}%) "
                f"| {m['avg_prompt_tokens']:.0f} | {m['avg_steady_context_tokens']:.0f} | {m['avg_completion_tokens']:.0f} "
                f"| {m['total_tokens']} | {m['delta_vs_raw_pct']:+.1f}% | {m['used_symbols']}/{m['total']} | {m['used_templates']}/{m['total']} "
                f"| {m['symbol_errors']} | {m['avg_latency_ms']:.0f}ms |"
            )
        for m in code_rows:
            fails = [f"{t['id']}({','.join(t['reasons'])})" for t in m["tasks"] if not t["passed"]]
            print(f"- `{m['mode']}`: {'ALL PASSED' if not fails else 'FAILS: ' + '; '.join(fails)}")

    if concept_rows:
        print(f"\n### Live `concept_suite` Eval — `{model}`\n")
        print("| Mode | Concepts | Accuracy | Avg Prompt | Steady Ctx | Avg Compl | C4 Compl (UsedRune) | C6 CJK/Sym Leaks | Avg Lat |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in concept_rows:
            print(
                f"| `{m['mode']}` | {m['concepts']} | {m['passed']}/{m['total']} ({m['accuracy_pct']:.1f}%) "
                f"| {m['avg_prompt_tokens']:.0f} | {m['avg_steady_context_tokens']:.0f} | {m['avg_completion_tokens']:.0f} "
                f"| {m['c4_completion_tok']} ({m['c4_used_rune']}) | {m['c6_cjk_leaks']}/{m['c6_sym_leaks']} "
                f"| {m['avg_latency_ms']:.0f}ms |"
            )
        for m in concept_rows:
            fails = [f"{t['id']}({','.join(t['reasons'])})" for t in m["tasks"] if not t["passed"]]
            print(f"- `{m['mode']}`: {'ALL PASSED' if not fails else 'FAILS: ' + '; '.join(fails)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live LLM A/B eval for structural templates & concept runes")
    parser.add_argument("--dataset", help="Path to combined JSON dataset from TestDumpConceptEvalDataset")
    parser.add_argument("--base-url", default=os.environ.get("CODEC_EVAL_BASE_URL", "https://ai.jasondale.me/v1"))
    parser.add_argument("--models", default=os.environ.get("CODEC_EVAL_MODEL", "mbp"))
    parser.add_argument("--suites", choices=("all", "code", "concept"), default="all")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", help="Write full JSON results")
    args = parser.parse_args()

    bundle = load_or_dump_dataset(args.dataset)
    verify_dry_run(bundle)
    if args.dry_run:
        return 0

    api_key = os.environ.get("CODEC_EVAL_API_KEY", "")
    if not api_key:
        print("ERROR: CODEC_EVAL_API_KEY is required when not using --dry-run", file=sys.stderr)
        return 2

    reports = []
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        code_rows = []
        concept_rows = []
        if args.suites in ("all", "code"):
            code_rows = run_code_suite(bundle.get("code_suite") or [], args.base_url, api_key, model, args.max_tokens, args.timeout)
        if args.suites in ("all", "concept"):
            concept_rows = run_concept_suite(bundle.get("concept_suite") or [], args.base_url, api_key, model, args.max_tokens, args.timeout)
        reports.append({"model": model, "base_url": args.base_url, "code_suite": code_rows, "concept_suite": concept_rows})
        print_reports(model, code_rows, concept_rows)

    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
