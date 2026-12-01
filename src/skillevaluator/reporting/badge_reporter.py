# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shields.io endpoint badge for one SkillEvaluator run.

``-r badge`` writes ``<basename>.badge.json`` in the shields.io endpoint schema.
A quality score is ``<score>/100 <grade>`` (the lowest score, plus a skill
count, when several skills were scored), using the same grade thresholds as
the quality check. A run with no score shows the headline ``passed``,
``failed``, or ``incomplete``. Color follows the score, except a failed run is
always red and an incomplete scan is always light grey.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

from skillevaluator.models.quality import score_to_grade
from skillevaluator.reporting.base import ReporterBase
from skillevaluator.reporting.run_status import Status, resolve_run_status

if TYPE_CHECKING:
    from collections.abc import Iterable

    from skillevaluator.models.result import ValidationResult

_CACHE_SECONDS = 3600
_PASSING_COLOR = "green"


def _finite_score(value: object) -> float | None:
    """Return *value* as a finite score, or None when it is not one."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    score = float(value)
    if not math.isfinite(score):
        return None
    return score


def _shown_score(score: float) -> float:
    """Return *score* rounded the way quality metadata stores it."""
    return round(score, 1)


def _score_text(score: float) -> str:
    shown = _shown_score(score)
    if shown == int(shown):
        return str(int(shown))
    return f"{shown:.1f}"


def _quality_scores(results: Iterable[ValidationResult]) -> list[float]:
    """Return one score per skill, preferring per-skill rows over a folder average."""
    scores: list[float] = []
    for result in results:
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        individuals = metadata.get("quality_scores_all")
        parsed: list[float] = []
        if isinstance(individuals, list):
            for item in individuals:
                score = _finite_score(item.get("overall_score")) if isinstance(item, dict) else None
                if score is not None:
                    parsed.append(score)
        if parsed:
            scores.extend(parsed)
            continue
        quality = metadata.get("quality_scores")
        if isinstance(quality, dict):
            score = _finite_score(quality.get("overall_score"))
            if score is not None:
                scores.append(score)
    return scores


def _score_color(score: float) -> str:
    shown = _shown_score(score)
    if shown >= 90:
        return "brightgreen"
    if shown >= 80:
        return "green"
    if shown >= 70:
        return "yellow"
    if shown >= 50:
        return "orange"
    return "red"


def _score_message(scores: list[float]) -> str:
    lowest = min(scores)
    message = f"{_score_text(lowest)}/100 {score_to_grade(_shown_score(lowest))}"
    if len(scores) > 1:
        message += f" ({len(scores)} skills)"
    return message


def badge_payload(results: Iterable[ValidationResult]) -> dict[str, object]:
    """Return one shields.io endpoint object for *results*."""
    recorded = tuple(results)
    scores = _quality_scores(recorded)
    status = resolve_run_status(recorded).headline
    if scores:
        label = "skill quality"
        message = _score_message(scores)
        color = _score_color(min(scores))
    else:
        label = "skillevaluator"
        message = status.value
        color = _PASSING_COLOR
    if status is Status.FAILED:
        color = "red"
    elif status is Status.INCOMPLETE:
        color = "lightgrey"
    return {
        "schemaVersion": 1,
        "label": label,
        "message": message,
        "color": color,
        "cacheSeconds": _CACHE_SECONDS,
    }


class BadgeReporter(ReporterBase):
    """One shields.io endpoint badge for the run."""

    @property
    def name(self) -> str:
        return "badge"

    @property
    def description(self) -> str:
        return "shields.io endpoint badge for the latest run"

    def render(self, result: ValidationResult) -> str:
        return self.render_all([result])

    def render_all(self, results: list[ValidationResult]) -> str:
        return json.dumps(badge_payload(results), indent=2, allow_nan=False) + "\n"
