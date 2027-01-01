# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal

from skillevaluator.subject_wording import reword

SKILL_LIFT_DEFINITION = (
    "Skill Lift compares Overall on the metrics and cases both arms scored, so it can differ from subtracting the "
    "displayed Overall scores."
)


def format_pass_threshold(threshold: float, *, percent: bool = False) -> str:
    """Preserve the recorded cutoff, keeping at least two decimal places for scores."""
    value = Decimal(str(threshold))
    if percent:
        return f"{value:%}"
    places = max(2, -value.as_tuple().exponent)
    return f"{value:.{places}f}"


def format_attempt_score(score: float, threshold: float) -> str:
    """Show extra digits when the score and cutoff would round to the same two decimals."""
    shown = f"{score:.2f}"
    if shown == f"{threshold:.2f}" and float(shown) != score:
        return str(score)
    return shown


def unresolved_pass_note(lift: Mapping) -> str:
    """Explain missing shared pass rates without counting the same case twice."""
    counts = lift.get("unresolved_cases")
    if not isinstance(counts, Mapping):
        return ""
    parts = []
    for arm in ("with_skill", "without_skill"):
        n = counts.get(arm)
        if type(n) is int and 0 < n <= 2**63 - 1:
            parts.append(f"{n} case{'s' if n != 1 else ''} unresolved on shared metrics {arm.replace('_', ' ')}")
    return ". ".join(parts) + "." if parts else ""


def pass_at_k_summary(pass_at_k: object, attempt_policy: object = None) -> str | None:
    if not isinstance(pass_at_k, Mapping):
        return None

    with_skill = pass_at_k.get("with_skill")
    without_skill = pass_at_k.get("without_skill")
    with_skill = with_skill if isinstance(with_skill, Mapping) else {}
    without_skill = without_skill if isinstance(without_skill, Mapping) else {}
    policy = attempt_policy if isinstance(attempt_policy, Mapping) else {}

    k = next(
        (
            value
            for value in (with_skill.get("k"), without_skill.get("k"), pass_at_k.get("k"), policy.get("max_attempts"))
            if isinstance(value, int) and not isinstance(value, bool) and value > 0
        ),
        None,
    )
    if k is None:
        return None

    threshold = _pass_threshold(with_skill, without_skill, policy)
    threshold_text = (
        f"Overall ≥ {format_pass_threshold(threshold)}" if threshold is not None else "the recorded Overall threshold"
    )

    def rate_value(value: object) -> float | None:
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= 1:
            return float(value)
        return None

    with_rate = rate_value(with_skill.get("rate"))
    without_rate = rate_value(without_skill.get("rate"))
    with_rate_text = f"{with_rate * 100:.1f}%" if with_rate is not None else "N/A"
    without_rate_text = f"{without_rate * 100:.1f}%" if without_rate is not None else "N/A"

    lift = pass_at_k.get("lift")
    lift = lift if isinstance(lift, Mapping) else {}
    arm_delta = with_rate - without_rate if with_rate is not None and without_rate is not None else None
    delta_text = f"{arm_delta * 100:+.1f} percentage points" if arm_delta is not None else "N/A"

    shared_clause = ""
    if lift.get("basis") == "shared_metrics":
        shared_with = rate_value(lift.get("with_skill"))
        shared_without = rate_value(lift.get("without_skill"))
        if shared_with is not None and shared_without is not None:
            shared_delta = (shared_with - shared_without) * 100
            shared_clause = (
                f" Shared-metric pass-rate difference {shared_delta:+.1f} percentage points "
                f"(with skill {shared_with * 100:.1f}%, without skill {shared_without * 100:.1f}%)."
            )
        else:
            shared_clause = " Shared-metric pass-rate difference N/A."
            if note := unresolved_pass_note(lift):
                shared_clause += f" {note}"

    return reword(
        f"Pass@{k} (supporting reliability: share of cases with a passing attempt, "
        f"attempt passes at {threshold_text} when no required goal or security check fails): "
        f"with skill {with_rate_text}, without skill {without_rate_text}; "
        f"Pass-rate difference {delta_text}.{shared_clause}"
    )


def _pass_threshold(*sources: object) -> float | None:
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        value = source.get("pass_threshold")
        if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1:
            return value
    return None


def format_case_score(score: object, arm: object, attempt_policy: object) -> str:
    """Use the case arm's cutoff, falling back to the run policy or the default for older reports."""
    if not isinstance(score, int | float) or isinstance(score, bool):
        return "N/A"
    threshold = _pass_threshold(arm, attempt_policy)
    return format_attempt_score(score, threshold if threshold is not None else 0.5)
