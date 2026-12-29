# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert an Antigravity CLI ``transcript.jsonl`` for ``tier3 import-traces``.

The CLI writes the log to ``.system_generated/logs/transcript.jsonl`` in the
conversation folder. This module follows the record layout of CLI 1.0.16:
``USER_INPUT`` rows hold the request inside a ``<USER_REQUEST>`` envelope,
``PLANNER_RESPONSE`` rows hold the answer text or ``tool_calls`` whose ``args``
values are each JSON-encoded, and result rows such as ``CODE_ACTION`` and
``RUN_COMMAND`` follow.

``import-traces`` reads only the prompt, the tool names and arguments, and the
last answer, so result, checkpoint and system rows are not converted. The
converter lives next to ``trace_import`` rather than in ``eval_core``, because
the Tier 3 verifier never reads this format.
"""

from __future__ import annotations

import json
from typing import Any

from skillevaluator.tier3.eval_core.codex_tool_call_normalizer import atif_content_text
from skillevaluator.tier3.eval_core.log_converters import _iter_jsonl_dicts

# Native tool name -> (canonical function name, canonical key, native key that holds its value).
_TOOLS: dict[str, tuple[str, str, str]] = {
    "view_file": ("read", "path", "AbsolutePath"),
    "run_command": ("bash", "command", "CommandLine"),
    "write_to_file": ("write", "path", "TargetFile"),
    "replace_file_content": ("edit", "path", "TargetFile"),
    "multi_replace_file_content": ("edit", "path", "TargetFile"),
}
_REQUEST_OPEN = "<USER_REQUEST>"
_REQUEST_CLOSE = "</USER_REQUEST>"


def _text(content: Any) -> str:
    """Return the text of a content value; non-text blocks become markers or are dropped."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, list):
        return atif_content_text(content)
    return ""


def _user_request(text: str) -> str:
    """Return the request inside the ``<USER_REQUEST>`` envelope, without the metadata blocks after it."""
    stripped = text.strip()
    if not stripped.startswith(_REQUEST_OPEN):
        return stripped
    body = stripped[len(_REQUEST_OPEN) :]
    end = body.rfind(_REQUEST_CLOSE)
    return (body[:end] if end != -1 else body).strip()


def _decode_argument(value: Any) -> Any:
    """Undo the per-value JSON encoding of a string argument; leave other values as written."""
    if isinstance(value, str) and len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        if isinstance(decoded, str):
            return decoded
    return value


def _tool_calls(raw_calls: Any, step_index: int) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for position, call in enumerate(raw_calls if isinstance(raw_calls, list) else []):
        if not isinstance(call, dict):
            continue
        raw_name = call.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        raw_args = call.get("args")
        if not name and raw_args is None:
            continue
        arguments = (
            {key: _decode_argument(value) for key, value in raw_args.items()} if isinstance(raw_args, dict) else {}
        )
        function_name = name or "unknown"
        if name in _TOOLS:
            function_name, canonical_key, native_key = _TOOLS[name]
            value = arguments.get(native_key)
            if canonical_key not in arguments and isinstance(value, str) and value:
                # First, so the 250-character import summary keeps the path or command.
                arguments = {canonical_key: value, **arguments}
        calls.append(
            {
                "tool_call_id": f"antigravity-step-{step_index}-call-{position}",
                "function_name": function_name,
                "arguments": arguments,
            }
        )
    return calls


def synthetic_trajectory_from_antigravity_jsonl(text: str) -> dict[str, Any] | None:
    """Build the steps ``import-traces`` reads from an Antigravity ``transcript.jsonl``.

    A planner record with status ``ERROR`` is not an answer: its text is
    dropped and its tool calls are kept on a ``system`` step, so it never
    replaces the last answer. Returns ``None`` unless at least one agent step
    was built, as the other agent log converters do. A log of another agent,
    one cut off before the agent answered, or one whose planner records all
    ended in an error or hold neither text nor tool calls therefore gets the
    ``unsupported agent log format`` warning.
    """
    steps: list[dict[str, Any]] = []
    for ordinal, record in enumerate(_iter_jsonl_dicts(text.removeprefix("\ufeff"))):
        kind = record.get("type")
        if kind == "USER_INPUT":
            request = _user_request(_text(record.get("content")))
            if request:
                steps.append({"source": "user", "message": request, "tool_calls": []})
            continue
        if kind != "PLANNER_RESPONSE":
            continue
        index = record.get("step_index")
        calls = _tool_calls(record.get("tool_calls"), index if type(index) is int else ordinal)
        if str(record.get("status") or "").upper() == "ERROR":
            if calls:
                steps.append({"source": "system", "message": "", "tool_calls": calls})
            continue
        message = _text(record.get("content")).strip()
        if message or calls:
            steps.append({"source": "agent", "message": message, "tool_calls": calls})
    if not any(step["source"] == "agent" for step in steps):
        return None
    return {"schema_version": "ATIF-v1.2-synthetic-antigravity-log", "steps": steps, "final_metrics": {}}
