# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The metadata retained for interrupted Codex trials."""

import hashlib
import json
import math

MAX_EVENTS = 256
FILENAME = "codex.partial.jsonl"
EVENT_TYPES = (
    "thread.started",
    "turn.started",
    "turn.completed",
    "turn.failed",
    "error",
    "item.started",
    "item.updated",
    "item.completed",
)
ITEM_TYPES = (
    "command_execution",
    "file_change",
    "agent_message",
    "mcp_tool_call",
    "reasoning",
    "web_search",
)
_FIELDS = {"type", "elapsed_sec", "item_type", "exit_code"}


def receipt_name(text: str) -> str:
    """Name the host's receipt for these canonical timeline bytes."""
    return ".codex-progress-" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_exit_code(value: object) -> bool:
    return type(value) is int and -255 <= value <= 255


def normalize_progress_log(text: str) -> str | None:
    """Return bounded JSONL containing only the recorder's event metadata."""
    lines = text.splitlines()
    if not 0 < len(lines) <= MAX_EVENTS:
        return None
    records = []
    for line in lines:
        if len(line) > 1024:
            return None
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            return None
        if not isinstance(event, dict) or event.keys() - _FIELDS or event.get("type") not in EVENT_TYPES:
            return None
        elapsed = event.get("elapsed_sec")
        if type(elapsed) not in (int, float) or not 0 <= elapsed < math.inf:
            return None
        if "item_type" in event and event["item_type"] not in ITEM_TYPES:
            return None
        if "exit_code" in event and (
            event.get("item_type") != "command_execution" or not is_exit_code(event["exit_code"])
        ):
            return None
        records.append(json.dumps(event) + "\n")
    return "".join(records)
