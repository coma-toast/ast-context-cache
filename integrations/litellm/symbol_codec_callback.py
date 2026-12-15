"""LiteLLM proxy CustomLogger callback for ast-context-cache's hybrid_full symbol codec.

Eliminates round-trip re-translation inside the agent loop:
- ast-context-cache emits compressed symbols (plus append-only [codec: ...] delta legends).
- The LLM reasons and emits symbols directly (both prose and tool-call JSON).
- This callback transparently expands symbols ONCE on the outer edge (SSE streams,
  non-streaming responses, and non-ast-context-cache tool-call arguments).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Tuple

try:
    from litellm.integrations.custom_logger import CustomLogger  # type: ignore
except ImportError:  # Allow standalone import and stdlib unit tests without litellm installed.
    class CustomLogger:  # type: ignore
        pass


ESCAPE_SIGIL = "§"
SINGLE_TOKEN_POOL = [
    "①", "②", "③", "④", "⑤",
    "◆", "◇", "●", "○", "■", "□", "▲", "△", "▼", "▽", "★", "☆", "◎", "►", "▶", "▪", "▫", "▬",
    "λ", "ψ", "Ω", "δ", "θ", "ξ", "Σ", "Φ", "Λ", "Θ", "Γ", "α", "β", "γ", "ε", "ζ", "η", "κ", "ν", "π", "σ", "τ", "φ", "χ", "ω",
]
POOL_SET = set(SINGLE_TOKEN_POOL)
ESCAPE_SIGIL_BYTES = ESCAPE_SIGIL.encode("utf-8")
TEMPLATE_LHS_RE = re.compile(r"^(.+?)\((\$1(?:,\$[2-9])*)\)$")

AST_TOOL_NAMES = {
    "get_context_capsule",
    "search_semantic",
    "get_file_context",
    "get_project_map",
    "get_impact_graph",
    "diff_impact",
    "check_symbol_exists",
    "check_deletion_safety",
    "index_files",
    "index_status",
    "retrieve",
    "search_docs",
    "fetch_doc",
    "add_doc_source",
    "remove_doc_source",
    "update_doc_source",
    "list_doc_sources",
    "cache_summary",
    "store_context",
    "fetch_context",
    "list_context",
    "search_context",
    "flush_context",
    "edit_context",
    "define_context_fn",
    "apply_context_fn",
    "list_context_fns",
    "get_pinned_note",
    "store_memory",
    "recall_memory",
    "forget_memory",
    "report_kv_repair_event",
    "handoff",
    "open_handoff",
    "scratchpad",
    "execute_code",
}

CODEC_BLOCK_RE = re.compile(r"\[codec:\s*(.+?)\](?:\n|$)")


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


class _TrieNode:
    __slots__ = ("children", "has_value", "value", "arity")

    def __init__(self) -> None:
        self.children: Dict[int, _TrieNode] = {}
        self.has_value: bool = False
        self.value: str = ""
        self.arity: int = 0

    def insert(self, pattern: str, value: str, arity: int = 0) -> None:
        cur = self
        for b in pattern.encode("utf-8"):
            nxt = cur.children.get(b)
            if nxt is None:
                nxt = _TrieNode()
                cur.children[b] = nxt
            cur = nxt
        cur.has_value = True
        cur.value = value
        cur.arity = arity


class StreamingDecoder:
    """Zero-lag byte-trie streaming decoder matching internal/codec/decoder.go."""

    def __init__(self, snapshot: Optional[Dict[str, Any]] = None, _root_override: Optional[_TrieNode] = None) -> None:
        if _root_override is not None:
            self.root = _root_override
            self.sub_root = None
        else:
            self.root = _TrieNode()
            self.sub_root = _TrieNode()
            snap = snapshot or {}
            sigil = snap.get("escape_sigil") or ESCAPE_SIGIL
            self.root.insert(sigil + sigil, sigil)
            self.sub_root.insert(sigil + sigil, sigil)
            self.sub_root.insert(sigil + ",", ",")
            self.sub_root.insert(sigil + ")", ")")
            alphabet = snap.get("alphabet") or "hybrid"
            if alphabet != "section_mnemonic":
                for g in SINGLE_TOKEN_POOL:
                    self.root.insert(sigil + g, g)
                    self.sub_root.insert(sigil + g, g)
            has_templates = False
            for entry in snap.get("entries") or []:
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

    def _emit_terminal(self, node: _TrieNode, matched_raw: bytes, out: bytearray) -> None:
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
        return self.write(text) + self.flush()


def unescape_legend_value(v: str) -> str:
    """Reverses internal/codec encodeLegendVal escaping (\\\\, \\r, \\n, \\t)."""
    out: List[str] = []
    i = 0
    n = len(v)
    while i < n:
        ch = v[i]
        if ch == "\\" and i + 1 < n:
            nxt = v[i + 1]
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_inband_legends(messages: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extracts ordered symbol->value entries (macros and templates) from [codec: ...] blocks."""
    by_symbol: Dict[str, Dict[str, Any]] = {}
    ordered: List[Dict[str, Any]] = []

    def scan_text(text: str) -> None:
        for match in CODEC_BLOCK_RE.finditer(text):
            body = match.group(1)
            for item in body.split(" | "):
                if "=" not in item:
                    continue
                lhs, raw_val = item.split("=", 1)
                lhs = lhs.strip()
                if not lhs:
                    continue
                val = unescape_legend_value(raw_val)
                tmpl_match = TEMPLATE_LHS_RE.match(lhs)
                if tmpl_match:
                    sym = tmpl_match.group(1).strip()
                    arity = len(tmpl_match.group(2).split(","))
                    entry: Dict[str, Any] = {"symbol": sym, "value": val, "kind": "template", "arity": arity}
                else:
                    sym = lhs
                    entry = {"symbol": sym, "value": val, "kind": "macro"}
                if sym and sym not in by_symbol:
                    by_symbol[sym] = entry
                    ordered.append(entry)

    for msg in messages or []:
        content = msg.get("content")
        if isinstance(content, str):
            scan_text(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    scan_text(part["text"])
    return ordered


def is_ast_context_cache_tool(name: str) -> bool:
    if not name:
        return False
    low = name.lower()
    if "ast-context-cache" in low or "ast_context_cache" in low:
        return True
    bare = name.split("__")[-1].split(":")[-1].split("/")[-1]
    return bare in AST_TOOL_NAMES


def decode_json_values(obj: Any, dec: StreamingDecoder) -> Any:
    if isinstance(obj, str):
        return dec.decode(obj)
    if isinstance(obj, list):
        return [decode_json_values(v, dec) for v in obj]
    if isinstance(obj, dict):
        return {k: decode_json_values(v, dec) for k, v in obj.items()}
    return obj


def decode_tool_arguments(raw_args: str, dec: StreamingDecoder) -> str:
    if not raw_args:
        return raw_args
    try:
        parsed = json.loads(raw_args)
    except Exception:
        return dec.decode(raw_args)
    decoded = decode_json_values(parsed, dec)
    return json.dumps(decoded, ensure_ascii=False)


def extract_session_id(data: Dict[str, Any]) -> str:
    if not isinstance(data, dict):
        return ""
    for key in ("headers", "proxy_server_request", "litellm_params"):
        sub = data.get(key)
        if isinstance(sub, dict):
            hdrs = sub.get("headers") if "headers" in sub and isinstance(sub["headers"], dict) else sub
            for hk, hv in hdrs.items():
                if str(hk).lower() == "x-ast-session-id" and isinstance(hv, str) and hv.strip():
                    return hv.strip()
    meta = data.get("metadata")
    if isinstance(meta, dict):
        for mk in ("session_id", "ast_session_id", "trace_id"):
            value = meta.get(mk)
            if isinstance(value, str) and value.strip():
                return value.strip()
    user = data.get("user")
    if isinstance(user, str) and user.strip():
        return user.strip()
    return ""


class CodebookCache:
    """Thread-safe TTL cache over ast-context-cache's /api/codec/snapshot + in-band legends."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        token: Optional[str] = None,
        ttl_seconds: float = 5.0,
        timeout_seconds: float = 1.5,
    ) -> None:
        self.base_url = (base_url or os.environ.get("AST_CODEC_URL", "http://127.0.0.1:7821")).rstrip("/")
        self.token = token if token is not None else os.environ.get("AST_CODEC_TOKEN", "")
        self.ttl_seconds = ttl_seconds
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._encode_cache: Dict[Tuple[str, str], str] = {}

    def _fetch_http(self, session_id: str) -> Optional[Dict[str, Any]]:
        if not session_id or not self.base_url:
            return None
        url = f"{self.base_url}/api/codec/snapshot?session_id={urllib.parse.quote(session_id)}"
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status != 200:
                    return None
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
        if not payload.get("enabled") or not payload.get("has_entries"):
            return None
        return payload.get("snapshot")

    def encode_tool_result(
        self,
        session_id: str,
        text: str,
        paths: Optional[List[str]] = None,
        templates_only: bool = True,
    ) -> Optional[str]:
        """Compress tool result content via POST /api/codec/encode with hash-based memoization."""
        if not session_id or not text or not self.base_url:
            return None

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = (session_id, digest)
        with self._lock:
            if key in self._encode_cache:
                return self._encode_cache[key]

        url = f"{self.base_url}/api/codec/encode"
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        body: Dict[str, Any] = {
            "session_id": session_id,
            "text": text,
            "templates_only": templates_only,
        }
        if paths:
            body["paths"] = paths

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                if resp.status != 200:
                    return None
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None

        if not payload.get("enabled") or not payload.get("changed") or not payload.get("text"):
            return None

        encoded = payload["text"]
        legend = payload.get("delta_legend")
        if legend:
            encoded = f"{legend}\n\n{encoded}"

        with self._lock:
            self._encode_cache[key] = encoded

        return encoded

    def resolve(self, session_id: str, messages: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        inband = parse_inband_legends(messages or [])
        now = time.monotonic()

        snap: Optional[Dict[str, Any]] = None
        if session_id:
            with self._lock:
                cached = self._cache.get(session_id)
                if cached is not None and (now - cached[0]) < self.ttl_seconds:
                    snap = cached[1]
            # Refresh if cache missed, expired, or in-band messages mention symbols not in cache.
            need_refresh = snap is None
            if snap is not None and inband:
                known = {e.get("symbol") for e in (snap.get("entries") or [])}
                if any(e["symbol"] not in known for e in inband):
                    need_refresh = True
            if need_refresh:
                fetched = self._fetch_http(session_id)
                if fetched is not None:
                    snap = fetched
                    with self._lock:
                        self._cache[session_id] = (now, fetched)

        if snap is None:
            return {
                "alphabet": "hybrid",
                "escape_sigil": ESCAPE_SIGIL,
                "entries": inband,
            }

        if not inband:
            return snap

        merged = copy.deepcopy(snap)
        existing = {e.get("symbol") for e in (merged.get("entries") or [])}
        entries = list(merged.get("entries") or [])
        for e in inband:
            if e["symbol"] not in existing:
                entries.append(e)
                existing.add(e["symbol"])
        merged["entries"] = entries
        return merged


class _ToolCallBuffer:
    def __init__(self, name: str = "", call_id: str = "", call_type: str = "function") -> None:
        self.name = name
        self.call_id = call_id
        self.call_type = call_type
        self.parts: List[str] = []
        self.flushed = False


class StreamDecodeState:
    """Stateful per-stream SSE chunk decoder for content deltas and tool_call arguments."""

    def __init__(self, snapshot: Dict[str, Any]) -> None:
        self.snapshot = snapshot
        self.content_decoders: Dict[int, StreamingDecoder] = {}
        self.tool_buffers: Dict[Tuple[int, int], _ToolCallBuffer] = {}

    def _content_decoder(self, choice_idx: int) -> StreamingDecoder:
        dec = self.content_decoders.get(choice_idx)
        if dec is None:
            dec = StreamingDecoder(self.snapshot)
            self.content_decoders[choice_idx] = dec
        return dec

    def _arg_decoder(self) -> StreamingDecoder:
        return StreamingDecoder(self.snapshot)

    def _clone_chunk(self, chunk: Any) -> Tuple[Any, bool]:
        if isinstance(chunk, dict):
            return copy.deepcopy(chunk), True
        if hasattr(chunk, "model_dump"):
            return chunk.model_dump(), False
        if hasattr(chunk, "dict"):
            return chunk.dict(), False
        return chunk, True

    def _flush_tool_calls(self, choice_idx: int) -> List[Dict[str, Any]]:
        emitted: List[Dict[str, Any]] = []
        dec = self._arg_decoder()
        for (c_idx, tc_idx), buf in sorted(self.tool_buffers.items()):
            if c_idx != choice_idx or buf.flushed:
                continue
            buf.flushed = True
            if is_ast_context_cache_tool(buf.name):
                continue
            raw_args = "".join(buf.parts)
            if not raw_args:
                continue
            decoded_args = decode_tool_arguments(raw_args, dec)
            tc_delta: Dict[str, Any] = {
                "index": tc_idx,
                "function": {"arguments": decoded_args},
            }
            if buf.call_id:
                tc_delta["id"] = buf.call_id
            if buf.call_type:
                tc_delta["type"] = buf.call_type
            emitted.append(tc_delta)
        return emitted

    def process_chunk(self, chunk: Any) -> Any:
        data, was_dict = self._clone_chunk(chunk)
        if not isinstance(data, dict):
            return chunk
        choices = data.get("choices")
        if not isinstance(choices, list):
            return chunk

        for pos, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            c_idx = int(choice.get("index", pos))
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                delta = {}
                choice["delta"] = delta

            content = delta.get("content")
            if isinstance(content, str) and content != "":
                delta["content"] = self._content_decoder(c_idx).write(content)

            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list):
                kept_tcs = []
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        kept_tcs.append(tc)
                        continue
                    tc_idx = int(tc.get("index", 0))
                    key = (c_idx, tc_idx)
                    buf = self.tool_buffers.get(key)
                    if buf is None:
                        buf = _ToolCallBuffer()
                        self.tool_buffers[key] = buf
                    if tc.get("id"):
                        buf.call_id = tc["id"]
                    if tc.get("type"):
                        buf.call_type = tc["type"]
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            buf.name = fn["name"]
                        if is_ast_context_cache_tool(buf.name):
                            kept_tcs.append(tc)
                            continue
                        arg_piece = fn.get("arguments")
                        if isinstance(arg_piece, str) and arg_piece != "":
                            buf.parts.append(arg_piece)
                            fn["arguments"] = ""
                        if fn.get("name") or tc.get("id"):
                            kept_tcs.append(tc)
                    else:
                        kept_tcs.append(tc)
                if kept_tcs:
                    delta["tool_calls"] = kept_tcs
                else:
                    delta.pop("tool_calls", None)

            if choice.get("finish_reason") is not None:
                tail = self._content_decoder(c_idx).flush()
                if tail:
                    delta["content"] = (delta.get("content") or "") + tail
                flushed_tcs = self._flush_tool_calls(c_idx)
                if flushed_tcs:
                    existing = list(delta.get("tool_calls") or [])
                    delta["tool_calls"] = existing + flushed_tcs

        return data if was_dict else data

    def finalize_chunks(self) -> List[Dict[str, Any]]:
        """Emits any buffered tail bytes or un-flushed tool arguments at stream EOF."""
        extras: List[Dict[str, Any]] = []
        for c_idx, dec in sorted(self.content_decoders.items()):
            tail = dec.flush()
            if tail:
                extras.append({"choices": [{"index": c_idx, "delta": {"content": tail}, "finish_reason": None}]})
        choice_indices = sorted({c_idx for (c_idx, _), buf in self.tool_buffers.items() if not buf.flushed})
        for c_idx in choice_indices:
            tcs = self._flush_tool_calls(c_idx)
            if tcs:
                extras.append({"choices": [{"index": c_idx, "delta": {"tool_calls": tcs}, "finish_reason": None}]})
        return extras


class SymbolCodecCallback(CustomLogger):
    """LiteLLM proxy CustomLogger that decodes ast-context-cache symbol-space outputs."""

    def __init__(
        self,
        cache: Optional[CodebookCache] = None,
        compress_tool_results: Optional[bool] = None,
        min_tool_result_chars: int = 400,
    ) -> None:
        super().__init__()
        self.cache = cache or CodebookCache()
        if compress_tool_results is None:
            compress_tool_results = os.environ.get("AST_CODEC_COMPRESS_TOOL_RESULTS", "").strip().lower() in (
                "1", "true", "yes", "on"
            )
        self.compress_tool_results = compress_tool_results
        self.min_tool_result_chars = min_tool_result_chars

    def compress_request_messages(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Opt-in compress of role: tool messages with non-AST tool calls to save context tokens."""
        if not self.compress_tool_results or not isinstance(data, dict):
            return data

        sid = extract_session_id(data)
        if not sid:
            return data

        messages = data.get("messages") or []
        if not isinstance(messages, list):
            return data

        # Build map of tool_call_id -> tool name from assistant tool_calls
        tool_name_map: Dict[str, str] = {}
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("role") != "assistant":
                continue
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tcid = tc.get("id")
                fn = tc.get("function")
                if not tcid or not isinstance(fn, dict):
                    continue
                name = fn.get("name", "")
                if name:
                    tool_name_map[tcid] = name

        changed = False
        out_data = data

        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            if msg.get("role") != "tool":
                continue

            tcid = msg.get("tool_call_id")
            tool_name = tool_name_map.get(tcid, "")
            if is_ast_context_cache_tool(tool_name):
                continue

            content = msg.get("content")
            if not isinstance(content, str):
                continue
            if len(content) < self.min_tool_result_chars:
                continue
            if ESCAPE_SIGIL in content or "[codec:" in content or content.startswith("[ctx_"):
                continue

            encoded = self.cache.encode_tool_result(sid, content, templates_only=True)
            if encoded and encoded != content:
                if not changed:
                    out_data = copy.deepcopy(data)
                    changed = True
                out_data["messages"][idx]["content"] = encoded

        return out_data

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: Any = None,
    ) -> dict:
        return self.compress_request_messages(data)

    def decode_response(self, response: Dict[str, Any], request_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = request_data or {}
        sid = extract_session_id(req)
        snap = self.cache.resolve(sid, req.get("messages"))
        if not snap.get("entries"):
            return response

        dec = StreamingDecoder(snap)
        out = copy.deepcopy(response)
        for choice in out.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message")
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str) and content:
                msg["content"] = dec.decode(content)
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                name = fn.get("name", "")
                if is_ast_context_cache_tool(name):
                    continue
                args = fn.get("arguments")
                if isinstance(args, str) and args:
                    fn["arguments"] = decode_tool_arguments(args, dec)
        return out

    async def async_post_call_success_hook(
        self,
        data: dict,
        user_api_key_dict: Any,
        response: Any,
    ) -> Any:
        if isinstance(response, dict):
            return self.decode_response(response, data)
        if hasattr(response, "model_dump"):
            dumped = response.model_dump()
            decoded = self.decode_response(dumped, data)
            if decoded == dumped:
                return response
            return type(response)(**decoded)
        return response

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: Any,
        response: Any,
        request_data: dict,
    ) -> AsyncIterator[Any]:
        req = request_data or {}
        sid = extract_session_id(req)
        snap = self.cache.resolve(sid, req.get("messages"))
        state = StreamDecodeState(snap) if snap.get("entries") else None

        async for chunk in response:
            if state is None:
                yield chunk
            else:
                yield state.process_chunk(chunk)

        if state is not None:
            for extra in state.finalize_chunks():
                yield extra


proxy_handler_instance = SymbolCodecCallback()
