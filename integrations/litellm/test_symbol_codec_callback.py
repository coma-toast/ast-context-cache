import asyncio
import json
import threading
import unittest
from unittest import mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from symbol_codec_callback import (
    CodebookCache,
    StreamDecodeState,
    StreamingDecoder,
    SymbolCodecCallback,
    parse_inband_legends,
)


FIXTURE_SNAPSHOT = {
    "alphabet": "hybrid",
    "escape_sigil": "§",
    "entries": [
        {"id": 1, "symbol": "§cn", "value": "internal/contextnotes", "kind": "path"},
        {"id": 2, "symbol": "§dc", "value": "internal/dashboard/components", "kind": "path"},
        {"id": 3, "symbol": "①", "value": '\tif err != nil {\n\t\treturn nil, err\n\t}', "kind": "macro"},
        {"id": 4, "symbol": "◆", "value": '"github.com/coma-toast/ast-context-cache/internal/db"', "kind": "macro"},
    ],
}


class TestSymbolCodecCallback(unittest.TestCase):
    def test_streaming_decoder_mid_utf8_and_escapes(self) -> None:
        dec = StreamingDecoder(FIXTURE_SNAPSHOT)
        encoded = "File §cn/offload.go literal §§ and §① plus macro:\n①\nimport ◆"
        want = (
            "File internal/contextnotes/offload.go literal § and ① plus macro:\n"
            "\tif err != nil {\n\t\treturn nil, err\n\t}\n"
            'import "github.com/coma-toast/ast-context-cache/internal/db"'
        )
        self.assertEqual(want, dec.decode(encoded))

        for step in (1, 2, 3, 5):
            dec.reset()
            out = "".join(dec.write(encoded[i : i + step]) for i in range(0, len(encoded), step)) + dec.flush()
            self.assertEqual(want, out, f"failed at step={step}")

        # Verify raw UTF-8 byte boundary splits inside § (0xC2 0xA7) and ① (0xE2 0x91 0xA0).
        dec.reset()
        raw_bytes = encoded.encode("utf-8")
        out_bytes = bytearray()
        for b in raw_bytes:
            dec._feed_byte(b, out_bytes)
        self.assertEqual(want, out_bytes.decode("utf-8") + dec.flush())

    def test_inband_legend_parsing(self) -> None:
        messages = [
            {
                "role": "tool",
                "content": (
                    "[codec: §cn=internal/contextnotes | ①=\\tif err != nil {\\n\\t\\treturn nil, err\\n\\t}]\n"
                    "### §cn/offload.go:1-10\n①"
                ),
            }
        ]
        entries = parse_inband_legends(messages)
        self.assertEqual(2, len(entries))
        self.assertEqual("§cn", entries[0]["symbol"])
        self.assertEqual("internal/contextnotes", entries[0]["value"])
        self.assertEqual("①", entries[1]["symbol"])
        self.assertEqual("\tif err != nil {\n\t\treturn nil, err\n\t}", entries[1]["value"])

    def test_non_streaming_response_and_tool_call_routing(self) -> None:
        cache = CodebookCache(base_url="")  # offline in-band only
        cb = SymbolCodecCallback(cache=cache)
        req = {
            "messages": [
                {
                    "role": "tool",
                    "content": "[codec: §cn=internal/contextnotes | ①=\\tif err != nil {\\n\\t\\treturn nil, err\\n\\t}]",
                }
            ]
        }
        resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Patching §cn/offload.go now.",
                        "tool_calls": [
                            {
                                "id": "call_ast",
                                "type": "function",
                                "function": {
                                    "name": "mcp__ast-context-cache__get_file_context",
                                    "arguments": json.dumps({"file": "§cn/offload.go"}),
                                },
                            },
                            {
                                "id": "call_edit",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps(
                                        {"file_path": "§cn/offload.go", "new_string": "func f() {\n①\n}"}
                                    ),
                                },
                            },
                        ],
                    },
                }
            ]
        }
        out = cb.decode_response(resp, req)
        msg = out["choices"][0]["message"]
        self.assertEqual("Patching internal/contextnotes/offload.go now.", msg["content"])
        # ast-context-cache tool stays in symbol space!
        ast_args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual("§cn/offload.go", ast_args["file"])
        # edit_file tool gets expanded into valid JSON with literal newlines/tabs.
        edit_args = json.loads(msg["tool_calls"][1]["function"]["arguments"])
        self.assertEqual("internal/contextnotes/offload.go", edit_args["file_path"])
        self.assertEqual("func f() {\n\tif err != nil {\n\t\treturn nil, err\n\t}\n}", edit_args["new_string"])

    def test_sse_stream_decoding_split_symbols_and_tool_calls(self) -> None:
        state = StreamDecodeState(FIXTURE_SNAPSHOT)
        chunks = [
            {"choices": [{"index": 0, "delta": {"content": "Check §"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "cn/offload.go and "}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "①"}, "finish_reason": None}]},
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "id": "tc1", "type": "function", "function": {"name": "edit_file", "arguments": '{"file_path": "§'}},
                            ]
                        },
                        "finish_reason": None,
                    }
                ]
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": 'cn/offload.go", "new_string": "①"}'}},
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ]

        text_out = []
        tool_arg_parts = []
        for ch in chunks:
            res = state.process_chunk(ch)
            d = res["choices"][0]["delta"]
            if "content" in d and d["content"]:
                text_out.append(d["content"])
            for tc in d.get("tool_calls") or []:
                args = (tc.get("function") or {}).get("arguments")
                if args:
                    tool_arg_parts.append(args)
        for extra in state.finalize_chunks():
            d = extra["choices"][0]["delta"]
            if "content" in d:
                text_out.append(d["content"])

        self.assertEqual(
            "Check internal/contextnotes/offload.go and \tif err != nil {\n\t\treturn nil, err\n\t}",
            "".join(text_out),
        )
        parsed = json.loads("".join(tool_arg_parts))
        self.assertEqual("internal/contextnotes/offload.go", parsed["file_path"])
        self.assertEqual("\tif err != nil {\n\t\treturn nil, err\n\t}", parsed["new_string"])

    def test_http_snapshot_fetch_and_async_stream_hook(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                sid = parse_qs(parsed.query).get("session_id", [""])[0]
                if parsed.path != "/api/codec/snapshot" or sid != "s-http-1":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps({"enabled": True, "has_entries": True, "snapshot": FIXTURE_SNAPSHOT}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            cache = CodebookCache(base_url=f"http://127.0.0.1:{srv.server_port}")
            cb = SymbolCodecCallback(cache=cache)

            async def fake_stream():
                yield {"choices": [{"index": 0, "delta": {"content": "Look at §dc"}, "finish_reason": None}]}
                yield {"choices": [{"index": 0, "delta": {"content": "/wal_ui.go"}, "finish_reason": "stop"}]}

            async def collect():
                parts = []
                async for ch in cb.async_post_call_streaming_iterator_hook(
                    None,
                    fake_stream(),
                    {"headers": {"X-Ast-Session-Id": "s-http-1"}, "messages": []},
                ):
                    parts.append(ch["choices"][0]["delta"].get("content", ""))
                return "".join(parts)

            got = asyncio.run(collect())
            self.assertEqual("Look at internal/dashboard/components/wal_ui.go", got)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_template_legend_parsing_and_streaming_custom_symbols(self) -> None:
        cache = CodebookCache(base_url="")
        cb = SymbolCodecCallback(cache=cache)
        messages = [
            {
                "role": "tool",
                "content": (
                    "[codec: §cn=internal/contextnotes | "
                    "网($1)=func $1(w http.ResponseWriter, r *http.Request) | "
                    "标=\\tw.Header().Set(\"Content-Type\", \"application/json\") | "
                    "返=json.NewEncoder(w).Encode( | "
                    "误($1)=map[string]string{\"error\": $1}]\n"
                ),
            }
        ]
        entries = parse_inband_legends(messages)
        self.assertEqual(5, len(entries))
        self.assertEqual("template", entries[1]["kind"])
        self.assertEqual(1, entries[1]["arity"])
        self.assertEqual("template", entries[4]["kind"])
        self.assertEqual(1, entries[4]["arity"])

        snap = cache.resolve("", messages)
        state = StreamDecodeState(snap)
        # Split chunks across UTF-8 rune boundaries and template arguments, plus literal §网 escape.
        pieces = [
            "// literal §网\n网(handle",
            "CodecHealth) {\n标\n\t返误(\"§网 failed\"))\n}",
        ]
        out_parts = []
        for idx, p in enumerate(pieces):
            chunk = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": p},
                        "finish_reason": "stop" if idx == len(pieces) - 1 else None,
                    }
                ]
            }
            res = state.process_chunk(chunk)
            out_parts.append(res["choices"][0]["delta"].get("content", ""))
        for extra in state.finalize_chunks():
            out_parts.append(extra["choices"][0]["delta"].get("content", ""))

        want_go = (
            "// literal 网\n"
            "func handleCodecHealth(w http.ResponseWriter, r *http.Request) {\n"
            "\tw.Header().Set(\"Content-Type\", \"application/json\")\n"
            "\tjson.NewEncoder(w).Encode(map[string]string{\"error\": \"网 failed\"})\n"
            "}"
        )
        self.assertEqual(want_go, "".join(out_parts))

        # Non-streaming tool call decoding expands Write tool payloads authored with templates.
        resp = {
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Wrote endpoint.",
                        "tool_calls": [
                            {
                                "id": "tc_write",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": json.dumps(
                                        {
                                            "path": "§cn/health.go",
                                            "content": "网(handleCodecHealth) {\n标\n\t返map[string]string{\"status\": \"ok\"})\n}",
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                }
            ]
        }
        decoded_resp = cb.decode_response(resp, {"messages": messages})
        fn_args = json.loads(decoded_resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual("internal/contextnotes/health.go", fn_args["path"])
        self.assertEqual(
            "func handleCodecHealth(w http.ResponseWriter, r *http.Request) {\n"
            "\tw.Header().Set(\"Content-Type\", \"application/json\")\n"
            "\tjson.NewEncoder(w).Encode(map[string]string{\"status\": \"ok\"})\n"
            "}",
            fn_args["content"],
        )

    def test_compress_tool_results_opt_in(self) -> None:
        # Default opt-in is off
        cb_off = SymbolCodecCallback()
        self.assertFalse(cb_off.compress_tool_results)
        data = {"messages": [{"role": "tool", "content": "x" * 500}]}
        self.assertEqual(data, cb_off.compress_request_messages(data))

        # Explicitly pass False
        cb_false = SymbolCodecCallback(compress_tool_results=False)
        self.assertFalse(cb_false.compress_tool_results)
        self.assertEqual(data, cb_false.compress_request_messages(data))

        # Explicitly pass True
        cb_true = SymbolCodecCallback(compress_tool_results=True)
        self.assertTrue(cb_true.compress_tool_results)

    def test_compress_request_messages_with_mock(self) -> None:
        # Set up mock CodebookCache
        cache = CodebookCache(base_url="http://mock")
        with mock.patch.object(cache, "encode_tool_result") as mock_encode:
            mock_encode.return_value = "[codec: mock] encoded"

            cb = SymbolCodecCallback(cache=cache, compress_tool_results=True, min_tool_result_chars=10)

            data = {
                "user": "mock-session-id",
                "messages": [
                    {"role": "assistant", "tool_calls": [
                        {"id": "call_1", "function": {"name": "some_tool"}},
                        {"id": "call_ast", "function": {"name": "mcp__ast-context-cache__get_file_context"}}
                    ]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "0123456789abc"},
                    {"role": "tool", "tool_call_id": "call_ast", "content": "9876543210zyx"},
                    {"role": "tool", "tool_call_id": "unknown", "content": "short"},
                    {"role": "tool", "tool_call_id": "other", "content": "§already encoded"},
                ]
            }

            out = cb.compress_request_messages(data)

            # Verify mock called exactly once
            mock_encode.assert_called_once()
            args, kwargs = mock_encode.call_args
            self.assertEqual("http://mock", cache.base_url)
            self.assertEqual("0123456789abc", args[1])
            self.assertTrue(kwargs["templates_only"])

            # Verify replacement happened
            self.assertEqual("[codec: mock] encoded", out["messages"][1]["content"])
            self.assertEqual("9876543210zyx", out["messages"][2]["content"])
            self.assertEqual("short", out["messages"][3]["content"])
            self.assertEqual("§already encoded", out["messages"][4]["content"])

    def test_async_pre_call_hook(self) -> None:
        import asyncio
        cb = SymbolCodecCallback(compress_tool_results=True)
        res = asyncio.run(cb.async_pre_call_hook(None, None, {"messages": []}))
        self.assertEqual({"messages": []}, res)


if __name__ == "__main__":
    unittest.main()
