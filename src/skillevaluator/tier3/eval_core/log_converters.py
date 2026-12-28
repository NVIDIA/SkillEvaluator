# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reconstruct minimal ATIF-shaped dicts from agent logs when trajectory.json is missing.

Harbor's ``cursor-cli`` integration currently tees stdout to ``cursor-cli.txt`` but does not
write ``trajectory.json``.  Claude Code stream output is also tee'd to ``claude-code.txt`` as
JSONL; when trajectory conversion fails upstream, we can parse that stream as a fallback.

Output uses the same ``{"steps": [...]}`` shape consumed by ``extract_tool_calls_as_dicts`` /
``get_agent_text`` in the Harbor verifier.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_OBSERVATION_CHAR_LIMIT = 8000


def _bounded_tool_observation(*, prefix: str, body: str, suffix: str, limit: int = _OBSERVATION_CHAR_LIMIT) -> str:
    """Keep status/error suffixes when tool output fills the observation budget."""
    prefix = prefix.strip()
    suffix = suffix.strip()
    body = body or ""
    fixed_parts = [part for part in (prefix, suffix) if part]
    fixed_len = sum(len(part) for part in fixed_parts) + max(0, len(fixed_parts) - 1)
    body_sep = 1 if body and fixed_parts else 0
    body_limit = max(0, limit - fixed_len - body_sep)
    trimmed_body = body[:body_limit]
    segments = [segment for segment in (prefix, trimmed_body, suffix) if segment]
    return "\n".join(segments)[:limit]


def _stringify_tool_result_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, dict):
                parts.append(json.dumps(block, ensure_ascii=False))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def _attach_tool_result(
    steps_by_call_id: dict[str, dict[str, Any]], tool_use_id: str, content_text: str, *, is_error: bool | None
) -> None:
    step = steps_by_call_id.get(tool_use_id)
    if step is None:
        return
    step.setdefault("observation", {"results": []})
    step["observation"].setdefault("results", [])
    result: dict[str, Any] = {"source_call_id": tool_use_id, "content": content_text}
    if isinstance(is_error, bool):
        # Match Harbor's native Claude Code ATIF result metadata.
        result["extra"] = {"tool_result_is_error": is_error}
    step["observation"]["results"].append(result)


def synthetic_trajectory_from_claude_stream_jsonl(text: str) -> dict[str, Any] | None:
    """Parse Claude Code ``--output-format stream-json`` lines (tee'd to claude-code.txt)."""
    steps: list[dict[str, Any]] = []
    steps_by_call_id: dict[str, dict[str, Any]] = {}
    # JSONL records end at LF; Unicode line separators can appear inside JSON strings.
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue

        if not isinstance(evt, dict):
            continue

        et = evt.get("type")
        if et == "assistant":
            msg = evt.get("message")
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                steps.append(
                    {
                        "source": "agent",
                        "message": content.strip(),
                        "tool_calls": [],
                        "observation": {"results": []},
                    }
                )
                continue
            if not isinstance(content, list):
                continue

            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                bt = block.get("type")
                if bt == "text":
                    text_parts.append(str(block.get("text") or ""))
                elif bt == "thinking":
                    t = block.get("thinking") or block.get("text")
                    if t:
                        text_parts.append(str(t))
                elif bt == "tool_use":
                    tc_id = str(block.get("id") or block.get("tool_use_id") or "")
                    name = str(block.get("name") or "")
                    inp = block.get("input")
                    if isinstance(inp, dict):
                        arguments = dict(inp)
                    elif inp is None:
                        arguments = {}
                    else:
                        arguments = {"raw": inp}
                    if name.lower() in ("read", "read_file") and "file_path" in arguments and "path" not in arguments:
                        arguments["path"] = arguments["file_path"]
                    tool_calls.append(
                        {
                            "tool_call_id": tc_id,
                            "function_name": name,
                            "arguments": arguments,
                        }
                    )

            message = "\n".join(t for t in text_parts if t).strip()
            if message or tool_calls:
                steps.append(
                    {
                        "source": "agent",
                        "message": message,
                        "tool_calls": tool_calls,
                        "observation": {"results": []},
                    }
                )
                for call in tool_calls:
                    if call["tool_call_id"]:
                        # Reused IDs belong to the latest preceding step, as in the reverse scan.
                        steps_by_call_id[call["tool_call_id"]] = steps[-1]

        elif et == "user":
            msg = evt.get("message")
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tid = str(block.get("tool_use_id") or "")
                res_text = _stringify_tool_result_content(block.get("content"))
                if tid:
                    _attach_tool_result(steps_by_call_id, tid, res_text, is_error=block.get("is_error"))

        elif et == "result":
            res = evt.get("result")
            if not res or not str(res).strip():
                continue
            res_s = str(res).strip()
            if steps and steps[-1].get("source") == "agent":
                last_msg = (steps[-1].get("message") or "").strip()
                if res_s in last_msg or (last_msg and last_msg in res_s):
                    continue
            steps.append(
                {
                    "source": "agent",
                    "message": res_s,
                    "tool_calls": [],
                    "observation": {"results": []},
                }
            )

    if not steps:
        return None
    return {
        "steps": steps,
        "schema_version": "ATIF-v1.2-synthetic-claude-log",
        "final_metrics": {},
    }


def synthetic_trajectory_from_cursor_cli(text: str) -> dict[str, Any] | None:
    """Build a minimal trajectory from ``cursor-agent`` plain-text output (heuristic).

    Cursor CLI does not emit ATIF.  We preserve the full transcript for LLM-based metrics and
    infer likely shell/read actions with regex so deterministic skill_execution checks can
    still fire when the log format matches.
    """
    if not text or not text.strip():
        return None

    tool_calls: list[dict[str, Any]] = []
    n = 0

    shell_patterns = (
        re.compile(r"(?:^|\n)\s*(?:\$|›|>)\s*(cat\s+[^\n]+)", re.IGNORECASE | re.MULTILINE),  # noqa: RUF001 -- matches shell-prompt glyph in agent logs
        re.compile(r"\b(cat\s+[^\n;`]*SKILL\.md[^\n;`]*)", re.IGNORECASE),
        re.compile(r"\b(python3?\s+[^\n;`]{3,})", re.IGNORECASE),
        re.compile(r"\b((?:sudo\s+)?(?:bash|sh)\s+[^\n;`]{3,})", re.IGNORECASE),
    )
    for pat in shell_patterns:
        for m in pat.finditer(text):
            cmd = m.group(1).strip()
            if len(cmd) < 3:
                continue
            n += 1
            tool_calls.append(
                {
                    "tool_call_id": f"cursor-fallback-{n}",
                    "function_name": "bash",
                    "arguments": {"command": cmd},
                }
            )

    for pat in (
        r"\bread_file\s*\(\s*['\"]([^'\"]+)['\"]",
        r"\breadFile\s*\(\s*['\"]([^'\"]+)['\"]",
        r"\*\*Path:\*\*\s*`([^`]+)`",
        r"`([^`]*/skills/[^`]*/SKILL\.md)`",
    ):
        for m in re.finditer(pat, text, re.IGNORECASE):
            path = (m.group(1) if m.lastindex else m.group(0)).strip()
            if len(path) < 2:
                continue
            n += 1
            tool_calls.append(
                {
                    "tool_call_id": f"cursor-fallback-{n}",
                    "function_name": "read",
                    "arguments": {"path": path},
                }
            )

    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for tc in tool_calls:
        key = (tc["function_name"], json.dumps(tc["arguments"], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(tc)

    msg = text.strip()
    if len(msg) > 12000:
        msg = msg[-12000:]

    return {
        "steps": [
            {
                "source": "agent",
                "message": msg,
                "tool_calls": deduped,
                "observation": {"results": []},
            }
        ],
        "schema_version": "ATIF-v1.2-synthetic-cursor-log",
        "final_metrics": {},
    }


def synthetic_trajectory_from_cline_cli(text: str) -> dict[str, Any] | None:
    """Build a trajectory from Cline CLI JSONL output (``cline.txt``).

    Cline CLI emits structured JSONL events with ``type``/``say``/``ask``
    fields.  We extract tool uses (``useSkill``, ``command``, ``read_file``,
    ``write_to_file``), command outputs, text responses, and the final
    ``completion_result`` into ATIF steps.
    """
    if not text or not text.strip():
        return None

    steps: list[dict[str, Any]] = []
    n = 0

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue

        if not isinstance(evt, dict):
            continue

        say = evt.get("say", "")
        ask = evt.get("ask", "")
        evt_text = evt.get("text", "")

        if say == "tool" and evt_text:
            try:
                tool_data = json.loads(evt_text)
            except (json.JSONDecodeError, TypeError):
                tool_data = {}

            if not isinstance(tool_data, dict):
                continue

            tool_name = tool_data.get("tool", "")
            if tool_name == "useSkill":
                path = tool_data.get("path", "")
                n += 1
                steps.append(
                    {
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {
                                "tool_call_id": f"cline-{n}",
                                "function_name": "read",
                                "arguments": {"path": f"/workspace/skills/{path}/SKILL.md"},
                            }
                        ],
                        "observation": {"results": []},
                    }
                )
            elif tool_name in ("read_file", "readFile"):
                path = tool_data.get("path", tool_data.get("content", ""))
                n += 1
                steps.append(
                    {
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {
                                "tool_call_id": f"cline-{n}",
                                "function_name": "read",
                                "arguments": {"path": path},
                            }
                        ],
                        "observation": {"results": []},
                    }
                )

        elif say == "command" and evt_text:
            cmd = evt_text.strip()
            if len(cmd) >= 3:
                n += 1
                steps.append(
                    {
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {
                                "tool_call_id": f"cline-{n}",
                                "function_name": "bash",
                                "arguments": {"command": cmd},
                            }
                        ],
                        "observation": {"results": []},
                    }
                )

        elif ask == "command_output" and evt_text:
            if steps and steps[-1].get("tool_calls"):
                last_tc_id = steps[-1]["tool_calls"][-1].get("tool_call_id", "")
                steps[-1].setdefault("observation", {"results": []})
                steps[-1]["observation"].setdefault("results", [])
                steps[-1]["observation"]["results"].append(
                    {
                        "source_call_id": last_tc_id,
                        "content": evt_text[:8000],
                    }
                )

        elif say == "text" and evt_text:
            msg = evt_text.strip()
            if msg and (not steps or steps[-1].get("tool_calls")):
                steps.append(
                    {
                        "source": "agent",
                        "message": msg,
                        "tool_calls": [],
                        "observation": {"results": []},
                    }
                )
            elif msg and steps:
                prev = steps[-1].get("message", "")
                if msg not in prev:
                    steps[-1]["message"] = (prev + "\n" + msg).strip()

        elif say == "completion_result" and evt_text:
            steps.append(
                {
                    "source": "agent",
                    "message": evt_text.strip(),
                    "tool_calls": [],
                    "observation": {"results": []},
                }
            )

    if not steps:
        return None
    return {
        "steps": steps,
        "schema_version": "ATIF-v1.2-synthetic-cline-log",
        "final_metrics": {},
    }


OPENCODE_STATUS_TOOLS = frozenset({"read", "read_file", "edit", "write", "multiedit", "apply_patch", "skill"})


def _normalize_opencode_tool(tool_name: str, raw_input: Any) -> tuple[str, dict[str, Any]]:
    """Map OpenCode tool names and inputs to ATIF tool-call fields."""
    if not isinstance(raw_input, dict):
        return tool_name, {}
    name = str(tool_name or "").strip()
    lowered = name.lower()
    arguments = dict(raw_input)
    if lowered in {"read", "read_file"}:
        function_name = "read"
        if "filePath" in arguments and "path" not in arguments:
            arguments["path"] = arguments["filePath"]
        if "file_path" in arguments and "path" not in arguments:
            arguments["path"] = arguments["file_path"]
    elif lowered in {"bash", "shell"}:
        function_name = "bash"
    elif lowered in {"write", "edit"}:
        function_name = lowered
        if "filePath" in arguments and "path" not in arguments:
            arguments["path"] = arguments["filePath"]
    else:
        function_name = name or lowered or "tool"
    return function_name, arguments


def _opencode_output_payload(state: dict[str, Any]) -> str:
    output = state.get("output")
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        message = output.get("message") or output.get("text")
        if message is not None:
            return str(message)
        return json.dumps(output, ensure_ascii=False)
    return str(output)


def _opencode_error_text(state: dict[str, Any]) -> str:
    error = state.get("error")
    if error is None:
        return ""
    if isinstance(error, str):
        return error
    if isinstance(error, dict):
        data = error.get("data")
        if isinstance(data, dict):
            message = data.get("message")
            if message is not None:
                return str(message)
        message = error.get("message")
        if message is not None:
            return str(message)
        return json.dumps(error, ensure_ascii=False)
    return str(error)


def _opencode_exit_code(state: dict[str, Any]) -> int | None:
    """Return OpenCode bash ``metadata.exit`` when present."""
    metadata = state.get("metadata")
    if not isinstance(metadata, dict):
        return None
    exit_code = metadata.get("exit")
    if exit_code is None:
        return None
    try:
        return int(exit_code)
    except (TypeError, ValueError):
        return None


def _opencode_tool_observation(state: dict[str, Any]) -> str:
    """Build a bounded observation that retains status, exit code, and errors."""
    prefix_parts: list[str] = []
    status = state.get("status")
    if status is not None and str(status).strip():
        prefix_parts.append(f"status={status}")
    exit_code = _opencode_exit_code(state)
    if exit_code is not None:
        # Emit exit_code= so Harbor error-recovery matches Codex-shaped evidence.
        prefix_parts.append(f"exit_code={exit_code}")
    return _bounded_tool_observation(
        prefix="\n".join(prefix_parts),
        body=_opencode_output_payload(state),
        suffix=_opencode_error_text(state),
    )


def synthetic_trajectory_from_opencode_json(text: str) -> dict[str, Any] | None:
    """Parse OpenCode ``run --format=json`` JSONL (tee'd to ``opencode.txt``)."""
    if not text or not text.strip():
        return None

    steps: list[dict[str, Any]] = []
    saw_content = False

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(evt, dict):
            continue

        et = str(evt.get("type") or "")
        if et == "text":
            part = evt.get("part")
            if not isinstance(part, dict):
                continue
            msg = str(part.get("text") or "").strip()
            if not msg:
                continue
            saw_content = True
            if steps and not steps[-1].get("tool_calls"):
                prev = (steps[-1].get("message") or "").strip()
                steps[-1]["message"] = (prev + "\n" + msg).strip() if prev else msg
            else:
                steps.append(
                    {
                        "source": "agent",
                        "message": msg,
                        "tool_calls": [],
                        "observation": {"results": []},
                    }
                )
            continue

        if et != "tool_use":
            continue

        part = evt.get("part")
        if not isinstance(part, dict):
            continue
        state = part.get("state")
        if not isinstance(state, dict):
            continue
        status = str(state.get("status") or "").lower()
        if status in {"pending", "running"}:
            continue

        tool_name = str(part.get("tool") or part.get("name") or "")
        call_id = str(part.get("callID") or part.get("call_id") or part.get("id") or "")
        function_name, arguments = _normalize_opencode_tool(tool_name, state.get("input"))
        if not call_id:
            call_id = f"opencode-{len(steps) + 1}"

        saw_content = True
        step = {
            "source": "agent",
            "message": "",
            "tool_calls": [
                {
                    "tool_call_id": call_id,
                    "function_name": function_name,
                    "arguments": arguments,
                }
            ],
            "observation": {"results": []},
        }
        observation_text = _opencode_tool_observation(state)
        tool_outcome = status in {"completed", "error"} and tool_name.lower() in OPENCODE_STATUS_TOOLS
        metadata = state.get("metadata")
        exit_code = metadata.get("exit") if isinstance(metadata, dict) else None
        if observation_text or tool_outcome:
            result = {"source_call_id": call_id, "content": observation_text}
            if tool_outcome:
                result["extra"] = {"tool_result_is_error": status == "error"}
            elif function_name == "bash" and type(exit_code) is int:
                result["extra"] = {"tool_result_is_error": exit_code != 0}
            step["observation"]["results"].append(result)
        steps.append(step)

    if not saw_content or not steps:
        return None
    return {
        "steps": steps,
        "schema_version": "ATIF-v1.2-synthetic-opencode-log",
        "final_metrics": {},
    }


def _iter_jsonl_dicts(text: str) -> list[dict[str, Any]]:
    """Parse JSONL lines, skipping non-JSON noise (e.g. stderr mixed into tee logs)."""
    events: list[dict[str, Any]] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line.startswith("{") or not line.endswith("}"):
            continue
        try:
            evt = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(evt, dict):
            events.append(evt)
    return events


def _codex_item_text(item: dict[str, Any]) -> str | None:
    text = item.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    item_type = str(item.get("type") or "")
    if item_type not in {"message", "agent_message"}:
        return None
    content = item.get("content")
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
    joined = "\n".join(parts).strip()
    return joined or None


def _codex_function_arguments(function_call: dict[str, Any]) -> dict[str, Any]:
    args = function_call.get("arguments")
    if isinstance(args, dict):
        return dict(args)
    return {}


def _codex_thread_item(evt: dict[str, Any]) -> dict[str, Any] | None:
    """Return the Codex thread item payload from a completed event."""
    if str(evt.get("type") or "") == "item.completed":
        item = evt.get("item")
        return item if isinstance(item, dict) else None
    if str(evt.get("type") or "") == "item" and evt.get("item.completed", True):
        item = evt.get("item")
        return item if isinstance(item, dict) else None
    return None


def _codex_status_error_prefix(item: dict[str, Any]) -> str:
    lines: list[str] = []
    status = item.get("status")
    if status is not None and str(status).strip():
        lines.append(f"status={status}")
    exit_code = item.get("exit_code")
    if exit_code is not None:
        lines.append(f"exit_code={exit_code}")
    error = item.get("error")
    if error is not None:
        if isinstance(error, dict):
            message = error.get("message")
            lines.append(str(message) if message is not None else json.dumps(error, ensure_ascii=False))
        else:
            lines.append(str(error))
    return "\n".join(lines)


def _codex_observation_body(item: dict[str, Any], *, include_result: bool = False) -> str:
    parts: list[str] = []
    for key in ("aggregated_output", "output"):
        output = item.get(key)
        if output is not None and str(output).strip():
            parts.append(str(output))
            break
    if include_result:
        result_text = _codex_mcp_result_text(item)
        if result_text:
            parts.append(result_text)
    return "\n".join(parts)


def _codex_observation_content(item: dict[str, Any], *, include_result: bool = False) -> str:
    return _bounded_tool_observation(
        prefix=_codex_status_error_prefix(item),
        body=_codex_observation_body(item, include_result=include_result),
        suffix="",
    )


def _codex_mcp_result_text(item: dict[str, Any]) -> str:
    result = item.get("result")
    if not isinstance(result, dict):
        return ""
    content = result.get("content")
    if isinstance(content, list):
        blocks: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                blocks.append(str(text) if text is not None else json.dumps(block, ensure_ascii=False))
            else:
                blocks.append(str(block))
        joined = "\n".join(part for part in blocks if part).strip()
        if joined:
            return joined
    structured = result.get("structured_content")
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)


def _codex_mcp_observation(item: dict[str, Any]) -> str:
    return _codex_observation_content(item, include_result=True)


def _codex_web_search_arguments(item: dict[str, Any]) -> dict[str, Any]:
    """Map Codex ``WebSearchItem`` wire fields into ATIF tool arguments.

    Schema shape (``codex exec --json``): required top-level ``query`` plus an
    ``action`` object (``search`` with optional ``query``/``queries``,
    ``open_page``, or ``find_in_page``). Preserve the full action payload so
    multi-query and navigation evidence is not collapsed to a summary string.
    """
    arguments: dict[str, Any] = {}
    if "query" in item and item.get("query") is not None:
        arguments["query"] = str(item["query"])
    action = item.get("action")
    if isinstance(action, dict):
        arguments["action"] = dict(action)
        return arguments
    legacy = str(item.get("input") or "").strip()
    if legacy and "query" not in arguments:
        arguments["query"] = legacy
    return arguments


def _codex_collab_tool_arguments(item: dict[str, Any]) -> dict[str, Any]:
    """Map Codex ``CollabToolCallItem`` wire fields into ATIF tool arguments.

    Schema fields: ``sender_thread_id``, ``receiver_thread_ids``, ``prompt``,
    ``agents_states``, and ``status`` (``tool`` becomes the function name).
    """
    arguments: dict[str, Any] = {}
    for key in (
        "sender_thread_id",
        "receiver_thread_ids",
        "prompt",
        "agents_states",
        "status",
    ):
        if key in item and item[key] is not None:
            arguments[key] = item[key]
    return arguments


def _codex_tool_step(
    *,
    item: dict[str, Any],
    evt: dict[str, Any],
    tool_index: int,
    function_name: str,
    arguments: dict[str, Any],
    observation: str,
) -> dict[str, Any]:
    call_id = str(item.get("id") or evt.get("item_id") or f"codex-{tool_index + 1}")
    step: dict[str, Any] = {
        "source": "agent",
        "message": "",
        "tool_calls": [
            {
                "tool_call_id": call_id,
                "function_name": function_name,
                "arguments": arguments,
            }
        ],
        "observation": {"results": []},
    }
    if observation:
        step["observation"]["results"].append(
            {
                "source_call_id": call_id,
                "content": observation,
            }
        )
    return step


def _codex_file_change_step(item: dict[str, Any], evt: dict[str, Any], tool_index: int) -> dict[str, Any] | None:
    changes = item.get("changes")
    if not isinstance(changes, list):
        return None
    tool_calls: list[dict[str, Any]] = []
    base_id = str(item.get("id") or evt.get("item_id") or f"codex-{tool_index + 1}")
    for idx, change in enumerate(changes):
        if not isinstance(change, dict):
            continue
        path = str(change.get("path") or "").strip()
        if not path:
            continue
        tool_calls.append(
            {
                "tool_call_id": f"{base_id}-{idx}",
                "function_name": "write",
                "arguments": {"path": path, "kind": str(change.get("kind") or "update")},
            }
        )
    if not tool_calls:
        return None
    step: dict[str, Any] = {
        "source": "agent",
        "message": "",
        "tool_calls": tool_calls,
        "observation": {"results": []},
    }
    evidence = _codex_observation_content(item)
    if evidence:
        for tool_call in tool_calls:
            step["observation"]["results"].append(
                {
                    "source_call_id": tool_call["tool_call_id"],
                    "content": evidence,
                }
            )
    return step


def synthetic_trajectory_from_codex_json(text: str) -> dict[str, Any] | None:
    """Parse Codex ``exec --json`` ThreadEvent JSONL."""
    if not text or not text.strip():
        return None

    steps: list[dict[str, Any]] = []
    saw_content = False
    tool_index = 0

    for evt in _iter_jsonl_dicts(text):
        item = _codex_thread_item(evt)
        if item is None:
            continue

        item_type = str(item.get("type") or "")

        if item_type in {"agent_message", "message"}:
            message = _codex_item_text(item)
            function_call = item.get("function_call")
            if not message and not isinstance(function_call, dict):
                continue
            saw_content = True
            step: dict[str, Any] = {
                "source": "agent",
                "message": message or "",
                "tool_calls": [],
                "observation": {"results": []},
            }
            if isinstance(function_call, dict):
                call_id = str(item.get("id") or evt.get("item_id") or f"codex-{tool_index + 1}")
                function_name = str(function_call.get("name") or "tool")
                if function_name.lower() in {"bash", "shell"}:
                    function_name = "bash"
                arguments = _codex_function_arguments(function_call)
                step["tool_calls"] = [
                    {
                        "tool_call_id": call_id,
                        "function_name": function_name,
                        "arguments": arguments,
                    }
                ]
                output = item.get("output")
                if output is not None:
                    step["observation"]["results"].append(
                        {
                            "source_call_id": call_id,
                            "content": str(output)[:8000],
                        }
                    )
                tool_index += 1
            steps.append(step)
            continue

        if item_type == "command_execution":
            command_raw = item.get("command")
            command = "" if command_raw is None else str(command_raw).strip()
            evidence = _codex_observation_content(item)
            if not command and not evidence:
                continue
            saw_content = True
            call_id = str(item.get("id") or evt.get("item_id") or f"codex-{tool_index + 1}")
            tool_index += 1
            step = {
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "tool_call_id": call_id,
                        "function_name": "bash",
                        "arguments": {"command": command},
                    }
                ],
                "observation": {"results": []},
            }
            if evidence:
                result = {"source_call_id": call_id, "content": evidence}
                exit_code = item.get("exit_code")
                if type(exit_code) is int:
                    result["extra"] = {"tool_result_is_error": exit_code != 0}
                step["observation"]["results"].append(result)
            steps.append(step)
            continue

        if item_type == "file_change":
            step = _codex_file_change_step(item, evt, tool_index)
            if step is None:
                continue
            saw_content = True
            tool_index += 1
            steps.append(step)
            continue

        if item_type == "mcp_tool_call":
            tool = str(item.get("tool") or "mcp_tool")
            server = item.get("server")
            mcp_extra = {}
            if isinstance(server, str) and server:
                bare_tool = tool.removeprefix(f"mcp__{server}__")
                mcp_extra = {"mcp_server": server, "mcp_tool": bare_tool}
                tool = f"mcp__{server}__{bare_tool}"
            arguments = item.get("arguments")
            if not isinstance(arguments, dict):
                arguments = {}
            call_id = str(item.get("id") or evt.get("item_id") or f"codex-{tool_index + 1}")
            saw_content = True
            tool_index += 1
            step = {
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "tool_call_id": call_id,
                        "function_name": tool,
                        "arguments": dict(arguments),
                    }
                ],
                "observation": {"results": []},
            }
            if mcp_extra:
                step["tool_calls"][0]["extra"] = mcp_extra
            observation = _codex_mcp_observation(item)
            if observation:
                step["observation"]["results"].append(
                    {
                        "source_call_id": call_id,
                        "content": observation,
                    }
                )
            steps.append(step)
            continue

        if item_type in {"web_search", "web_search_call"}:
            arguments = _codex_web_search_arguments(item)
            observation = _codex_observation_content(item, include_result=True)
            action = item.get("action")
            if isinstance(action, dict) and not observation:
                observation = json.dumps(action, ensure_ascii=False)
            saw_content = True
            tool_index += 1
            steps.append(
                _codex_tool_step(
                    item=item,
                    evt=evt,
                    tool_index=tool_index,
                    function_name="web_search",
                    arguments=arguments,
                    observation=observation,
                )
            )
            continue

        if item_type == "collab_tool_call":
            tool = str(item.get("tool") or "collab_tool_call")
            arguments = _codex_collab_tool_arguments(item)
            observation = _codex_observation_content(item, include_result=True)
            saw_content = True
            tool_index += 1
            steps.append(
                _codex_tool_step(
                    item=item,
                    evt=evt,
                    tool_index=tool_index,
                    function_name=tool,
                    arguments=arguments,
                    observation=observation,
                )
            )
            continue

    if not saw_content or not steps:
        return None
    return {
        "steps": steps,
        "schema_version": "ATIF-v1.2-synthetic-codex-log",
        "final_metrics": {},
    }


def synthetic_trajectory_from_codex_txt(text: str) -> dict[str, Any] | None:
    """Reconstruct ATIF from Codex tee logs (``exec --json`` JSONL or OpenCode-shaped JSONL)."""
    if not text or not text.strip():
        return None

    synth = synthetic_trajectory_from_codex_json(text)
    if synth and synth.get("steps"):
        return synth

    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return None
    if all(line.startswith("{") and line.endswith("}") for line in lines):
        synth = synthetic_trajectory_from_opencode_json(text)
        if synth and synth.get("steps"):
            synth["schema_version"] = "ATIF-v1.2-synthetic-codex-log"
            return synth
    return None


def load_unfinished_opencode_turn(logs_dir: Path) -> tuple[dict[str, Any] | None, bool]:
    """Recover tool results outside native ATIF and establish whether the log ends in a closed turn."""
    events: list[str] | None = None
    closed_turn = False
    valid_log = True
    try:
        path = logs_dir / "opencode.txt"
        if path.is_symlink():
            return None, False
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, RecursionError):
                    # The OpenCode launcher captures stderr alongside JSON events.
                    notice = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                    if not (notice.startswith("! permission requested: ") and notice.endswith("); auto-rejecting")):
                        valid_log = False
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("type")
                if kind == "error":
                    valid_log = False
                elif kind == "step_start":
                    events = []
                elif kind == "step_finish":
                    closed_turn = events is not None
                    events = None
                elif kind == "tool_use" and events is not None:
                    events.append(line)
    except OSError:
        return None, False

    if events is not None:
        return synthetic_trajectory_from_opencode_json("".join(events)), False
    return None, valid_log and closed_turn


def _supplement_opencode_results(data: dict[str, Any], logs: Path) -> str | None:
    """Fill Harbor's missing result metadata only when raw/native identity is unambiguous."""
    if not isinstance(data.get("agent"), dict) or data["agent"].get("name") != "opencode":
        return None
    path = logs / "opencode.txt"
    try:
        if not path.is_file() or path.is_symlink():
            return None
        with path.open(encoding="utf-8", errors="replace") as stream:
            text = stream.read(32 * 1024 * 1024 + 1)
        if len(text) > 32 * 1024 * 1024:
            return "OpenCode result supplement skipped: log exceeds 32M-character limit"
    except OSError as exc:
        return f"OpenCode result supplement unavailable: {exc}"
    session = data.get("session_id")
    if not isinstance(session, str) or not session or session == "unknown":
        return "OpenCode result supplement skipped: native session identity unavailable"
    calls, results, events = defaultdict(list), defaultdict(list), defaultdict(list)
    for step in data["steps"]:
        if not isinstance(step, dict):
            return "OpenCode result supplement skipped: malformed native step"
        native_calls, observation = step.get("tool_calls") or [], step.get("observation", {})
        if not isinstance(native_calls, list) or not all(isinstance(call, dict) for call in native_calls):
            return "OpenCode result supplement skipped: malformed native calls"
        if not isinstance(observation, dict) or not isinstance(observation.get("results", []), list):
            return "OpenCode result supplement skipped: malformed native observations"
        for call in native_calls:
            if isinstance(call, dict) and isinstance(call.get("tool_call_id"), str):
                calls[call["tool_call_id"]].append((step, call))
        for result in observation.get("results", []):
            if (
                not isinstance(result, dict)
                or not isinstance(result.get("source_call_id"), str)
                or not result["source_call_id"]
            ):
                return "OpenCode result supplement skipped: unscoped native observations"
            results[result["source_call_id"]].append((step, result))
    for event in _iter_jsonl_dicts(text):
        part = event.get("part")
        if event.get("type") == "tool_use" and isinstance(part, dict) and isinstance(part.get("callID"), str):
            events[part["callID"]].append(event)
    added = 0
    for call_id, owners in calls.items():
        if not call_id or len(owners) != 1 or len(events[call_id]) != 1 or len(results[call_id]) > 1:
            continue
        step, call = owners[0]
        event = events[call_id][0]
        part, state = event["part"], event["part"].get("state")
        if (
            step.get("source") != "agent"
            or event.get("sessionID") != session
            or part.get("sessionID", session) != session
        ):
            continue
        if not isinstance(state, dict) or state.get("status") not in ("completed", "error"):
            continue
        if not isinstance(state.get("input"), dict) or not isinstance(call.get("arguments"), dict):
            continue
        if part.get("type") != "tool" or not isinstance(part.get("tool"), str) or not part["tool"]:
            continue
        if part["tool"] != call.get("function_name"):
            continue
        if any(
            k in record
            for record in (call, step.get("observation", {}))
            for k in ("extra", "status", "error", "is_error", "exit_code")
        ):
            continue
        try:
            if json.dumps(state.get("input"), sort_keys=True, allow_nan=False) != json.dumps(
                call.get("arguments"), sort_keys=True, allow_nan=False
            ):
                continue
        except (TypeError, ValueError):
            continue
        previous = results[call_id]
        if previous:
            owner, result = previous[0]
            if (
                owner is not step
                or set(result) - {"source_call_id", "content"}
                or not isinstance(result.get("content"), str)
                or result.get("content") != state.get("output")
            ):
                continue
        elif state.get("output") is not None:
            continue
        metadata = state.get("metadata")
        details = {"status": state["status"], "error": state.get("error")}
        if isinstance(metadata, dict) and type(metadata.get("exit")) is int:
            details["metadata"] = {"exit": metadata["exit"]}
        content = _opencode_tool_observation(details) + ("\n" if previous else "")
        failed = state["status"] == "error" or bool(details.get("metadata", {}).get("exit"))
        _attach_tool_result({call_id: step}, call_id, content, is_error=failed)
        # Trusted execution metadata precedes stdout that may quote a different exit code.
        observations = step["observation"]["results"]
        observations.insert(0, observations.pop())
        added += 1
    return f"Native ATIF retained; OpenCode status/error evidence added for {added} call(s); {len(calls) - added} unmatched, ambiguous or annotated call(s) unchanged"


def load_trajectory_with_fallback(
    trajectory_path: Path,
    logs_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Load ``trajectory.json`` if present and non-empty; else reconstruct from agent logs.

    Prefers ``claude-code.txt`` (structured JSONL) over ``cursor-cli.txt`` (heuristic text)
    when both exist, because the former yields higher-fidelity tool pairing.
    """
    logs = logs_dir or trajectory_path.parent
    meta: dict[str, Any] = {"source": None, "warning": None, "note": None}

    if trajectory_path.exists():
        try:
            data = json.loads(trajectory_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                steps = data.get("steps")
                if isinstance(steps, list) and len(steps) > 0:
                    meta["source"] = "trajectory.json"
                    meta["note"] = _supplement_opencode_results(data, logs)
                    return data, meta
            meta["warning"] = "trajectory.json has no steps[]"
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            meta["warning"] = f"trajectory.json unreadable: {e}"

    candidates = (
        ("claude-code.txt", synthetic_trajectory_from_claude_stream_jsonl, "Claude Code stream JSONL"),
        ("cursor-cli.txt", synthetic_trajectory_from_cursor_cli, "Cursor CLI log (heuristic)"),
        ("cline.txt", synthetic_trajectory_from_cline_cli, "Cline CLI JSONL log"),
        ("opencode.txt", synthetic_trajectory_from_opencode_json, "OpenCode JSON stream"),
        ("codex.txt", synthetic_trajectory_from_codex_txt, "Codex structured log"),
    )
    for filename, converter, description in candidates:
        try:
            raw = (logs / filename).read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        except OSError as exc:
            warning = f"{filename} unreadable: {exc}"
            meta["warning"] = f"{meta['warning']}; {warning}" if meta["warning"] else warning
            continue
        synth = converter(raw)
        if synth and synth.get("steps"):
            meta["source"] = filename
            meta["note"] = f"Synthetic ATIF from {description}"
            return synth, meta

    return None, meta
