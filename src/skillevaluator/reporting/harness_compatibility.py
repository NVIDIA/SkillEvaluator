# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retain static compatibility rows, including clean and unassessed targets."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from skillevaluator.models.result import ValidationResult


def harness_compatibility(results: Iterable[ValidationResult]) -> dict[str, list[dict[str, Any]]]:
    """Collect evaluator-owned records without depending on the CLI post-write patch.

    Only the compatibility block is exposed; other validator metadata and raw
    plugin configuration are not included. HTML renders these values escaped.
    """
    block: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        value = result.metadata.get("harness_compatibility")
        if not isinstance(value, dict):
            continue
        for source, rows in value.items():
            if not isinstance(source, str) or not isinstance(rows, list):
                continue
            accepted = [
                row
                for row in rows
                if isinstance(row, dict)
                and isinstance(row.get("harness"), str)
                and row.get("status") in ("loads", "degraded", "not_loaded")
            ]
            if accepted:
                block.setdefault(source, []).extend(accepted)
    return block
