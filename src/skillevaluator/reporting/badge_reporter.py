# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shields.io endpoint badge for one SkillEvaluator run.

``-r badge`` writes ``<basename>.badge.json`` in the shields.io endpoint schema.
A quality score is ``<score>/100 <grade>`` (the lowest score, plus a skill
count, when several skills were scored), using the same grade thresholds as
the quality check. A run with no score shows the headline ``passed``,
``failed``, or ``incomplete``, or ``not run`` in light grey when no check ran
(no results, or every result was skipped or not applicable). Color follows the
shown score and grade, except a failed run is always red and an incomplete scan
is always light grey.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

from skillevaluator.constants import QUALITY_GRADE_THRESHOLDS
from skillevaluator.models.quality import score_to_grade
from skillevaluator.reporting.base import ReporterBase
from skillevaluator.reporting.presentation import result_execution_status
from skillevaluator.reporting.run_status import Status, resolve_run_status

if TYPE_CHECKING:
    from collections.abc import Iterable

    from skillevaluator.models.result import ValidationResult

_CACHE_SECONDS = 3600
_PASSING_COLOR = "green"
_GRADE_RANK = {grade: rank for rank, (_, grade) in enumerate(reversed(QUALITY_GRADE_THRESHOLDS))}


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


def _recorded_grade(row: dict) -> str | None:
    """Return the grade quality metadata recorded for *row*, or None when it is not one."""
    grade = row.get("grade")
    return grade if isinstance(grade, str) and grade in _GRADE_RANK else None


def _quality_scores(results: Iterable[ValidationResult]) -> list[tuple[float, str | None]]:
    """Return one (score, recorded grade) per skill, preferring per-skill rows over a folder average."""
    scores: list[tuple[float, str | None]] = []
    for result in results:
        metadata = result.metadata if isinstance(result.metadata, dict) else {}
        individuals = metadata.get("quality_scores_all")
        parsed: list[tuple[float, str | None]] = []
        if isinstance(individuals, list):
            for item in individuals:
                score = _finite_score(item.get("overall_score")) if isinstance(item, dict) else None
                if score is not None:
                    parsed.append((score, _recorded_grade(item)))
        if parsed:
            scores.extend(parsed)
            continue
        quality = metadata.get("quality_scores")
        if isinstance(quality, dict):
            score = _finite_score(quality.get("overall_score"))
            if score is not None:
                scores.append((score, _recorded_grade(quality)))
    return scores


_COLOR_BANDS = ((90, "brightgreen"), (80, "green"), (70, "yellow"), (50, "orange"), (0, "red"))
_GRADE_FLOOR = {grade: floor for floor, grade in QUALITY_GRADE_THRESHOLDS}


def _band_color(score: float) -> str:
    return next((color for floor, color in _COLOR_BANDS if score >= floor), "red")


def _score_color(score: float, grade: str) -> str:
    """Return the color for *score*, never above the band of the recorded *grade*."""
    # 89.96 is stored as 90.0 with grade B: color it as a B, not with the A color.
    ceiling = _GRADE_FLOOR[grade]
    for floor, _ in QUALITY_GRADE_THRESHOLDS:
        if floor > ceiling:
            score = min(score, math.nextafter(floor, -math.inf))
    return _band_color(score)


def _resolved_score(entry: tuple[float, str | None]) -> tuple[float, str]:
    score, grade = entry
    shown = _shown_score(score)
    return shown, grade or score_to_grade(shown)


def _lowest_score(scores: list[tuple[float, str | None]]) -> tuple[float, str]:
    # The stored score is rounded but its grade was taken before rounding, so 89.96 is
    # stored as 90.0 with grade B. Show the recorded grade; regrade only when it is missing.
    # When skills tie on the rounded score, pick the lower grade regardless of catalog order.
    return min(
        (_resolved_score(entry) for entry in scores),
        key=lambda entry: (entry[0], _GRADE_RANK[entry[1]]),
    )


def badge_payload(results: Iterable[ValidationResult]) -> dict[str, object]:
    """Return one shields.io endpoint object for *results*."""
    recorded = tuple(results)
    scores = _quality_scores(recorded)
    run = resolve_run_status(recorded)
    status = run.headline
    if scores:
        label = "skill quality"
        lowest, grade = _lowest_score(scores)
        message = f"{_score_text(lowest)}/100 {grade}"
        if len(scores) > 1:
            message += f" ({len(scores)} skills)"
        color = _score_color(lowest, grade)
    else:
        label = "skillevaluator"
        message = status.value
        color = _PASSING_COLOR
        executed = any(
            result_execution_status(result, run.of(result)) not in ("skipped", "not_applicable") for result in recorded
        )
        if status is Status.PASSED and not executed:
            # Nothing was checked: a green "passed" would claim more than the run did.
            message = "not run"
            color = "lightgrey"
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
