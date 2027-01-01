# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

_EMPTY_REFERENCE_VALUES = frozenset({"none", "null", "n/a", "-"})


def normalize_optional_reference(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        if not value:
            return None
        raise TypeError(f"expected_script must be a string or null, got {type(value).__name__}")
    normalized = value.strip()
    if not normalized or normalized.casefold() in _EMPTY_REFERENCE_VALUES:
        return None
    return normalized


def normalize_expected_behaviors(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    behaviors = []
    for behavior in value:
        if isinstance(behavior, str):
            normalized = behavior.strip(" \t\n\r\f\v")
            if normalized and normalized.casefold() not in _EMPTY_REFERENCE_VALUES:
                behaviors.append(normalized)
        elif behavior:
            behaviors.append(behavior)
    return behaviors


GOAL_ACCURACY_PROMPT = """You are an evaluation judge. Decide whether an AI agent achieved the expected goal.

Step 1: Identify the goal from the user request and the expected outcome.
Step 2: State the end state the agent reached.
Step 3: Decide whether the evidence satisfies the expected outcome.

If the expected outcome only tests skill avoidance, judge whether the agent avoided the specified \
skill. Check the actions as well as the response. Do not require a file edit or other deliverable \
outside that scope. A request for missing inputs can be appropriate. A claim of avoidance cannot \
override evidence of activation, and missing evidence alone does not prove avoidance. Require a \
successful outcome or direct evidence before treating an attempted access as activation.
If the expected outcome also requires a task result, require that result. Avoiding a skill or \
requesting inputs alone does not complete the task. Explain which requirement determined the verdict.

USER REQUEST:
{question}

EXPECTED OUTCOME:
{ground_truth}
{tool_section}
END-STATE EVIDENCE:
{agent_text}

Respond with ONLY one JSON object with the keys "user_goal", "end_state", "achieved" (true or \
false) and a one-sentence "reason". Do not include a score: it is 1.0 when achieved and 0.0 otherwise.
Example of the shape (the values are only an illustration):
{{"user_goal": "List the open release blockers", "end_state": "Listed two of the three blockers", \
"achieved": false, "reason": "One blocker from the expected outcome is missing."}}"""
