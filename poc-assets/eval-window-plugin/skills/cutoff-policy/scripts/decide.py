# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- Harbor runs these standalone programs by file path.

"""Apply the support SLA to normalized active minutes."""

import json
import sys
from pathlib import Path


def decision(window):
    allowance = {"P1": 30, "P2": 90, "P3": 240}[window["priority"]]
    margin = allowance - window["active_minutes"]
    status = "within" if margin > 0 else "at_limit" if margin == 0 else "breached"
    return {name: window[name] for name in ("ticket", "opened_utc", "resolved_utc", "active_minutes")} | {
        "margin_minutes": margin,
        "status": status,
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(decision(json.loads(Path(sys.argv[1]).read_text()))) + "\n")
