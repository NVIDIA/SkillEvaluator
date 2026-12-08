# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared HTTP retry rules and NVIDIA Build bridge tool aliasing."""

from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
import re
import socket
import socketserver
import ssl
import struct
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from skillevaluator.inference.retry import is_retriable_exception, is_retriable_status_code
from skillevaluator.tier3 import harbor
from skillevaluator.tier3.harbor.nvidia_build_bridge import (
    BridgePayloadError,
    anthropic_to_chat_request,
    chat_completion_to_anthropic_events,
)


def _template():
    path = Path(harbor.__file__).parent / "templates" / "eval.py"
    spec = importlib.util.spec_from_file_location("skilleval_eval_template", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("status", "retriable"),
    [
        (408, True),
        (429, True),
        (500, True),
        (520, True),
        (529, True),
        (501, False),
        (505, False),
        (400, False),
        (404, False),
        (True, False),
    ],
)
def test_engine_and_verifier_share_the_status_rule(status, retriable) -> None:
    assert is_retriable_status_code(status) is retriable
    assert _template()._is_retriable_http_status(status) is retriable


def test_certificate_failures_are_terminal_in_engine_and_verifier(monkeypatch) -> None:
    wrapped = urllib.error.URLError(ssl.SSLCertVerificationError("bad ca"))
    assert _template()._is_certificate_failure(wrapped)
    assert not _template()._is_certificate_failure(urllib.error.URLError(ConnectionResetError()))
    assert not is_retriable_exception(wrapped)

    module = _template()
    opened = []

    def refuse(request, timeout):
        opened.append(request)
        raise wrapped

    monkeypatch.setattr(module.urllib.request, "urlopen", refuse)
    with pytest.raises(urllib.error.URLError):
        module._urlopen_with_retry(urllib.request.Request("https://judge.example/v1", data=b"{}"))
    assert len(opened) == 1


def _tool(name: str) -> dict:
    return {"name": name, "description": "d", "input_schema": {"type": "object"}}


def test_long_tool_names_alias_stably_and_map_back_on_responses() -> None:
    long_name = f"mcp__plugin__{'x' * 70}"
    request = {
        "model": "nvidia/m",
        "messages": [{"role": "user", "content": "go"}],
        "tools": [_tool(long_name)],
        "tool_choice": {"type": "tool", "name": long_name},
    }
    first = anthropic_to_chat_request(request)
    alias = first["tools"][0]["function"]["name"]
    assert len(alias) == 64 and alias == anthropic_to_chat_request(request)["tools"][0]["function"]["name"]
    assert first["tool_choice"]["function"]["name"] == alias
    from skillevaluator.tier3.harbor.nvidia_build_bridge import _anthropic_to_chat_request

    _, names = _anthropic_to_chat_request(request)
    completion = {
        "id": "c",
        "model": "nvidia/m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "t1", "type": "function", "function": {"name": alias, "arguments": "{}"}}],
                },
            }
        ],
    }
    starts = [
        e for e in chat_completion_to_anthropic_events(completion, names) if e.get("type") == "content_block_start"
    ]
    assert [e["content_block"]["name"] for e in starts if e["content_block"]["type"] == "tool_use"] == [long_name]


def test_aliases_that_collide_within_one_request_are_refused() -> None:
    from skillevaluator.tier3.harbor import nvidia_build_bridge as bridge

    long_name = f"mcp_{'y' * 80}"
    alias = bridge._chat_tool_alias(long_name)
    request = {
        "model": "nvidia/m",
        "messages": [{"role": "user", "content": "go"}],
        "tools": [_tool(long_name), _tool(alias)],
    }
    with pytest.raises(BridgePayloadError, match="collision"):
        anthropic_to_chat_request(request)


def test_non_text_tool_results_keep_their_pairing_as_placeholders() -> None:
    request = {
        "model": "nvidia/m",
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {"type": "text", "text": "ok "},
                            {"type": "image", "source": {"type": "base64", "data": "AA=="}},
                        ],
                    }
                ],
            },
        ],
        "tools": [_tool("shot")],
    }
    tool_messages = [m for m in anthropic_to_chat_request(request)["messages"] if m["role"] == "tool"]
    assert tool_messages[0]["tool_call_id"] == "t1"
    assert tool_messages[0]["content"].startswith("ok [image block omitted")


def _loopback(statuses: list[int]):
    import http.server
    import threading

    seen: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            status = statuses[min(len(seen), len(statuses) - 1)]
            seen.append(status)
            self.send_response(status)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


@pytest.mark.parametrize(("statuses", "calls", "ok"), [([503, 408, 200], 3, True), ([501, 200], 1, False)])
def test_verifier_retries_transient_loopback_statuses_only(monkeypatch, statuses, calls, ok) -> None:
    import urllib.request

    monkeypatch.setenv("SKILL_EVAL_LLM_RETRY_BASE_DELAY", "0")
    monkeypatch.setenv("SKILL_EVAL_LLM_RETRY_MAX_DELAY", "0")
    server, seen = _loopback(statuses)
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/")
        module = _template()
        if ok:
            assert module._urlopen_with_retry(request, timeout=10) == b"ok"
        else:
            with pytest.raises(urllib.error.HTTPError):
                module._urlopen_with_retry(request, timeout=10)
    finally:
        server.shutdown()
    assert len(seen) == calls


JUDGE_REPLY = b'{"choices": [{"message": {"content": "judged"}}]}'
CLOSE_DELIMITED = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"


def _length_framed(body: bytes, promised: int | None = None) -> bytes:
    return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % (len(body) if promised is None else promised) + body


def _chunked(body: bytes, promised: int | None = None, finish: bool = True) -> bytes:
    """A chunked reply: one chunk of ``body`` (sized ``promised`` when it should come up short), then the end."""
    chunk = b"%x\r\n" % (len(body) if promised is None else promised) + body + b"\r\n" if body else b""
    return b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + chunk + (b"0\r\n\r\n" if finish else b"")


class _Reset(bytes):
    """A raw reply the server follows by resetting the connection (RST) instead of closing it."""


@contextlib.contextmanager
def _raw_loopback(replies: list[bytes]):
    """Answer the nth request with the nth raw reply (the last one repeats) and close the connection."""
    seen: list[int] = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            length = 0
            while (line := self.rfile.readline()) not in (b"\r\n", b""):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            self.rfile.read(length)
            seen.append(1)
            reply = replies[min(len(seen), len(replies)) - 1]
            self.wfile.write(reply)
            if isinstance(reply, _Reset):
                self.request.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.wfile.close()
                self.rfile.close()
                self.request.close()

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
        server.daemon_threads = True
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        try:
            yield urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/", data=b"{}"), seen
        finally:
            server.shutdown()
            worker.join(timeout=5)


def _close_delimited(body: bytes) -> tuple[bytes, str]:
    """A reply that declares no length and a body that stops where the connection closed.

    The error text is IncompleteRead's, then the JSON parser's own message for the body.
    """
    with pytest.raises(ValueError) as parsed:
        json.loads(body)
    return CLOSE_DELIMITED + body, rf"IncompleteRead\({len(body)} bytes read\): {re.escape(str(parsed.value))}"


def _short(read: int, expected: int) -> str:
    return rf"IncompleteRead\({read} bytes read, {expected} more expected\)"


CUT_OFF_REPLIES = {
    "short-of-content-length": (
        _length_framed(JUDGE_REPLY[:20], len(JUDGE_REPLY)),
        _short(20, len(JUDGE_REPLY) - 20),
    ),
    "complete-json-short-of-content-length": (
        _length_framed(JUDGE_REPLY, len(JUDGE_REPLY) + 8),
        _short(len(JUDGE_REPLY), 8),
    ),
    "one-byte-short-of-content-length": (
        _length_framed(JUDGE_REPLY, len(JUDGE_REPLY) + 1),
        _short(len(JUDGE_REPLY), 1),
    ),
    "chunk-short-of-its-size": (_chunked(JUDGE_REPLY[:20], len(JUDGE_REPLY)), r"IncompleteRead\(0 bytes read\)"),
    "chunked-without-the-last-chunk": (_chunked(JUDGE_REPLY[:20], finish=False), r"IncompleteRead\(20 bytes read\)"),
    "reset-mid-body": (
        _Reset(_length_framed(JUDGE_REPLY[:20], len(JUDGE_REPLY))),
        rf"Connection reset|{_short(20, len(JUDGE_REPLY) - 20)}",
    ),
    "json-cut-in-a-string": _close_delimited(JUDGE_REPLY[:20]),
    "json-cut-between-tokens": _close_delimited(b'{"choices": ['),
    "json-cut-in-a-character": _close_delimited('{"choices": "\u00e9'.encode()[:-1]),
    # Each shorter start of null, true and false; the longest start of each has its own row below.
    **{
        f"json-cut-after-{cut}": _close_delimited(b'{"choices": [], "refusal": ' + cut.encode())
        for cut in ("n", "nu", "t", "tr", "f", "fa", "fal")
    },
    "json-cut-in-null": _close_delimited(b'{"choices": [], "refusal": nul'),
    "json-cut-in-true": _close_delimited(b'{"choices": [], "done": tru'),
    "json-cut-in-false": _close_delimited(b'{"choices": [], "done": fals'),
    "json-cut-after-a-minus": _close_delimited(b'{"choices": [], "cost": -'),
    "json-cut-after-a-decimal-point": _close_delimited(b'{"choices": [], "cost": 12.'),
    "json-cut-in-an-exponent": _close_delimited(b'{"choices": [], "cost": 1.5e'),
    "json-cut-after-an-exponent-sign": _close_delimited(b'{"choices": [], "cost": 1e-'),
    "json-cut-after-a-backslash-u": _close_delimited(b'{"choices": "\\u'),
    "json-cut-in-a-unicode-escape": _close_delimited(b'{"choices": "\\u0aF'),
    "json-cut-after-a-unicode-escape": _close_delimited(b'{"choices": "\\u00e9'),
    "empty-body": _close_delimited(b""),
    "unreadable-status-line": (b"not http\r\n\r\n", "not http"),
}


@pytest.mark.parametrize("persistent", [False, True], ids=["recovers", "persists"])
@pytest.mark.parametrize(("cut_off", "error_text"), CUT_OFF_REPLIES.values(), ids=list(CUT_OFF_REPLIES))
def test_verifier_retries_a_judge_reply_that_is_cut_off(monkeypatch, cut_off, error_text, persistent) -> None:
    monkeypatch.setenv("SKILL_EVAL_LLM_RETRY_BASE_DELAY", "0")
    monkeypatch.setenv("SKILL_EVAL_LLM_RETRY_MAX_DELAY", "0")
    monkeypatch.setenv("SKILL_EVAL_LLM_MAX_RETRIES", "2")
    if isinstance(cut_off, _Reset) and sys.platform == "win32":
        pytest.skip("the SO_LINGER reset is POSIX-only")
    module = _template()
    with _raw_loopback([cut_off] if persistent else [cut_off, _length_framed(JUDGE_REPLY)]) as (request, seen):
        if persistent:
            failure = (http.client.IncompleteRead, http.client.BadStatusLine, ConnectionResetError)
            with pytest.raises(failure, match=error_text):
                module._urlopen_with_retry(request, timeout=10)
        else:
            assert module._urlopen_with_retry(request, timeout=10) == JUDGE_REPLY
    assert len(seen) == (3 if persistent else 2)


def _padded(size: int) -> bytes:
    return b'{"padding": "' + b"x" * (size - 15) + b'"}'


FRAMINGS = {
    "length-framed": _length_framed,
    "chunked": _chunked,
    "close-delimited": lambda body: CLOSE_DELIMITED + body,
}
# Replies that arrive in full and that a retry cannot fix: the caller reports the JSON error.
MALFORMED = {
    "malformed": b'{"choices": }',
    "extra-data": b'{"a": 1} extra',
    "invalid-unicode-escape": rb'{"a": "\u12X4"}',
    "not-json": b"<html>Bad Gateway</html>",
    "invalid-utf8": b'{"a": "\xff"}',
    "control-character": b'{"a": "x\ny"}',
    # Only JSON's own whitespace may follow the document: these are not cut off, whatever they look like.
    "extra-data-then-a-no-break-space": b'{"a": 1}\xc2\xa0',
    "extra-data-then-a-form-feed": b'{"a": 1}\x0c',
    # A syntax error before the end is reported even when the text ends in the start of a literal.
    "extra-data-then-a-literal-start": b'{"a": 1} t',
    "error-before-a-literal-start": b'{"a": }, "b": nu',
    "literal-start-inside-the-document": b'{"a": nul}',
    "decimal-point-without-a-digit": b'{"a": .',
}
# A framed reply that ends inside its JSON is whole; only a close-delimited one can look cut off.
ENDS_INSIDE_ITS_JSON = {"unterminated-string": b'{"a": "x", "b": "y}', "empty": b""}
UNRETRIED_REPLIES = {
    f"{name}-{framing}": (frame(body), body, 200)
    for framing, frame in FRAMINGS.items()
    for name, body in {**MALFORMED, **(ENDS_INSIDE_ITS_JSON if framing != "close-delimited" else {})}.items()
}
UNRETRIED_REPLIES |= {
    "at-the-cap": (_length_framed(_padded(200)), _padded(200), 200),
    "past-the-cap": (_length_framed(_padded(201)), ValueError, 200),
    "far-past-the-cap": (_length_framed(_padded(1000)), ValueError, 200),
    "at-a-cap-the-chunk-divides": (_length_framed(_padded(128)), _padded(128), 128),
    "past-a-cap-the-chunk-divides": (_length_framed(_padded(129)), ValueError, 128),
    "far-past-a-cap-the-chunk-divides": (_length_framed(_padded(300)), ValueError, 128),
    "long-line": (b"HTTP/1.1 200 OK\r\nX-Long: " + b"a" * 65540 + b"\r\n\r\n", http.client.LineTooLong, 200),
}


@pytest.mark.parametrize(("reply", "outcome", "cap"), UNRETRIED_REPLIES.values(), ids=list(UNRETRIED_REPLIES))
def test_verifier_sends_one_request_for_a_reply_a_retry_cannot_fix(monkeypatch, reply, outcome, cap) -> None:
    module = _template()
    monkeypatch.setattr(module, "_JUDGE_BODY_MAX_BYTES", cap)
    monkeypatch.setattr(module, "_JUDGE_BODY_CHUNK_BYTES", 64)
    with _raw_loopback([reply]) as (request, seen):
        if isinstance(outcome, bytes):
            assert module._urlopen_with_retry(request, timeout=10) == outcome
        else:
            with pytest.raises(outcome, match=f"longer than {cap} bytes" if outcome is ValueError else None):
                module._urlopen_with_retry(request, timeout=10)
    assert len(seen) == 1


def test_verifier_reads_a_reply_in_64_kib_pieces_up_to_2_mib_and_one_byte_more() -> None:
    module = _template()
    sizes: list[int] = []

    class Recorder(io.BytesIO):
        def read(self, size=-1):
            sizes.append(size)
            return super().read(size)

    assert len(module._read_capped_body(Recorder(b"x" * (4 * 1024 * 1024)))) == 2097152 + 1
    assert sizes == [65536] * 32 + [1]

    sizes.clear()
    token = module._ACTIVE_JUDGE_DEADLINE.set(-1.0)
    try:
        with pytest.raises(TimeoutError, match="time budget exhausted"):
            module._read_capped_body(Recorder(b"x"), stop_at_deadline=True)
    finally:
        module._ACTIVE_JUDGE_DEADLINE.reset(token)
    assert sizes == []


def test_verifier_cuts_an_error_body_at_the_cap_even_after_the_judge_deadline(monkeypatch) -> None:
    module = _template()
    monkeypatch.setattr(module, "_JUDGE_BODY_MAX_BYTES", 100)

    def failed(body: bytes) -> tuple[urllib.error.HTTPError, io.BytesIO]:
        stream = io.BytesIO(body)
        return urllib.error.HTTPError("https://judge.example/v1", 400, "Bad Request", {}, stream), stream

    error, stream = failed(b"x" * 300)
    token = module._ACTIVE_JUDGE_DEADLINE.set(-1.0)
    try:
        assert module._http_error_body(error) == "x" * 100
    finally:
        module._ACTIVE_JUDGE_DEADLINE.reset(token)
    assert stream.tell() == 101

    error, stream = failed(b"y" * 300)
    module._is_schema_unsupported_http_error(error)
    assert stream.tell() == 101
    assert module._http_error_body(error) == "y" * 100
    assert stream.tell() == 101
