# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize observed skill activation independently of execution scores."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from skillevaluator.tier3.eval_core.checks import _shell_read_outcome, check_negative_case, skill_access_unresolved
from skillevaluator.tier3.eval_core.codex_tool_call_normalizer import _EXEC_OUTPUT_RE, MAPPED_OUTER_EXEC_OBSERVATION
from skillevaluator.tier3.harbor.metrics import (
    DEFAULT_METRIC_SET,
    LEGACY_METRIC_SET,
    NOT_APPLICABLE_STATUS,
    metric_set_for_reward,
    metric_value,
)


def observed_skill_invocation(tool_calls: Iterable[dict[str, Any]], skill_name: str) -> bool | None:
    """A failed attempt can violate a negative control without proving activation."""
    unknown = False
    for call in tool_calls:
        action, args = call["action"], call["action_input"]
        names = None
        if action == "skill_view":
            # Hermes converts confirmed manifest loads to reads. A remaining
            # target lookup is inconclusive, and auxiliary files do not count.
            name = args.get("name")
            if (args.get("file_path") or "SKILL.md") in ("SKILL.md", "./SKILL.md") and (
                not isinstance(name, str) or name.rsplit("/", 1)[-1].strip().casefold() == skill_name.strip().casefold()
            ):
                unknown = True
            continue
        if action.lower() == "skill":
            name = args.get("skill", args.get("name"))
            if not isinstance(name, str) or not name.strip():
                unknown = True
                continue
            names = [name]
        avoided = check_negative_case([call], skill_name, skill_tool_names=names)["passed"]
        if avoided is True:
            continue
        outcome = _shell_read_outcome(call)
        # A mapped command with a recorded exit has its own result. An intact
        # wrapper header only establishes that the outer script finished.
        unresolved_record = (
            action == "exec_command"
            and call.get("observation_status") == MAPPED_OUTER_EXEC_OBSERVATION
            and (outcome is None or _EXEC_OUTPUT_RE.match(call.get("observation", "")) is not None)
        )
        if avoided is None or skill_access_unresolved(call) or outcome is True or unresolved_record:
            unknown = True
            continue
        return True
    return None if unknown else False


def _activation_state(reward: Mapping[str, Any]) -> str:
    details = reward.get("details")
    execution = details.get("skill_execution") if isinstance(details, Mapping) else None
    if not isinstance(execution, Mapping):
        return "unknown"
    message = execution.get("message")
    # The verifier records an N/A skill_execution with ``status``; older rewards
    # used one of the legacy messages below for the same cases.
    if (
        execution.get("should_trigger") is False
        or execution.get("status") == NOT_APPLICABLE_STATUS
        or (
            isinstance(message, str)
            and message
            in {
                "No expected_skill -- skipped",
                "Negative case, no skill identified",
            }
        )
    ):
        return "not_applicable"
    standard_sets = {DEFAULT_METRIC_SET, LEGACY_METRIC_SET}
    declared = reward.get("metric_set") or reward.get("metric_set_version")
    metric_set, metrics = metric_set_for_reward(reward)
    if (
        (declared and str(declared) not in standard_sets)
        or metric_set not in standard_sets
        or "skill_execution" not in metrics
        or metric_value(reward, "skill_execution") is None
    ):
        return "unknown"
    activation = execution.get("activation")
    if not isinstance(activation, Mapping) or activation.get("supported") is False:
        return "unknown"
    score = activation.get("score")
    if isinstance(score, bool) or not isinstance(score, int | float) or not 0 <= score <= 1 or not math.isfinite(score):
        return "unknown"
    if activation.get("passed") is True and score > 0:
        return "activated"
    if activation.get("passed") is False and score == 0:
        return "never_activated"
    return "unknown"


def summarize_skill_activation(rewards: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Count logical trials, preserving uncertainty and excluding negative controls.

    A multi-step trial activated the skill if any step did. Missing or unsupported
    evidence prevents a claim that the skill was *never* activated. Historical
    and custom-only artifacts without activation evidence remain unknown.
    """
    trials: dict[str, set[str]] = {}
    for index, reward in enumerate(rewards):
        trial = str(reward.get("_trial_root_name") or reward.get("_trial_name") or f"__row_{index}")
        trials.setdefault(trial, set()).add(_activation_state(reward))

    positive = activated = unknown = 0
    for states in trials.values():
        if states & {"activated", "never_activated"}:
            positive += 1
        if "activated" in states:
            activated += 1
        elif "unknown" in states:
            unknown += 1

    if activated:
        status, reason = "activated", "Skill activation observed in with-skill trials"
    elif unknown or not trials:
        status, reason = "unknown", "Skill activation evidence is unavailable or incomplete"
    elif positive:
        status, reason = "never_activated", "Inconclusive: skill never activated in with-skill trials"
    else:
        status, reason = "not_applicable", "No positive skill-activation cases were evaluated"
    return {
        "status": status,
        "positive_trials": positive,
        "activated_trials": activated,
        "unknown_trials": unknown,
        "reason": reason,
    }
