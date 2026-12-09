# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- Harbor runs these standalone programs by file path.

"""Calculate active minutes using half-open intervals and explicit timestamp offsets."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path


def utc(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("A timestamp must carry an explicit UTC offset")
    return parsed.astimezone(UTC)


def normalize(ticket):
    opened, resolved = utc(ticket["opened"]), utc(ticket["resolved"])
    if resolved < opened:
        raise ValueError("The ticket closes before it opens")
    cursor = opened
    paused = 0
    intervals = sorted((utc(start), utc(end)) for start, end in ticket["pauses"])
    for start, end in intervals:
        if end < start:
            raise ValueError("A pause ends before it starts")
        start, end = max(cursor, start), min(resolved, end)
        if end > start:
            paused += (end - start).total_seconds()
            cursor = end

    def stamp(value):
        return value.strftime("%Y-%m-%dT%H:%MZ")

    return {
        "ticket": ticket["ticket"],
        "priority": ticket["priority"],
        "opened_utc": stamp(opened),
        "resolved_utc": stamp(resolved),
        "active_minutes": int(((resolved - opened).total_seconds() - paused) // 60),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(normalize(json.loads(Path(sys.argv[1]).read_text()))) + "\n")
