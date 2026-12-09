# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator-facing Tier 3 result summary regressions."""

import io
import re
from copy import deepcopy
from pathlib import Path

import pytest
from rich.console import Console
from rich.panel import Panel

from skillevaluator.reporting.summary_copy import SKILL_LIFT_DEFINITION
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_ONLY_METRIC_SET,
    DEFAULT_METRIC_SET,
    DEFAULT_METRICS,
    DEFAULT_SCORE_POLICY,
    LEGACY_SCORE_POLICY,
)
from skillevaluator.tier3.result_display import _with_skill_overall, render_evaluation_result, render_result


@pytest.mark.parametrize("delta", [0.3, 0.0, -0.3])
def test_overall_lift_headline_preserves_signed_persisted_value_and_original_tables(delta: float) -> None:
    result = {
        "execution_status": "succeeded",
        "agents": {
            "codex": {
                "execution_status": "succeeded",
                "lift": {"overall": {"with_skill": 0.5 + delta, "without_skill": 0.5, "delta": delta}},
                "dimensions_with_skill": {"effectiveness": {"score": 0.9}},
                "dimensions_without_skill": {"effectiveness": {"score": 0.1}},
            }
        },
    }
    original = deepcopy(result)
    output = " ".join(render_result(result).splitlines())

    assert re.search(rf"OVERALL SKILL LIFT\s+{re.escape(f'{delta:+.2f}')}", output)
    assert output.index("OVERALL SKILL LIFT") < output.index("With Skill")
    assert output.count("Results by Evaluator") == 1
    assert output.count("Results by Dimension") == 1
    assert "Skill Lift" in output
    assert SKILL_LIFT_DEFINITION in output
    assert "█" in output
    assert result == original


def test_case_summary_names_pass_at_k_difference_and_threshold() -> None:
    result = {
        "attempt_policy": {"max_attempts": 2, "pass_threshold": 0.6},
        "agents": {
            "codex": {
                "execution_status": "succeeded",
                "pass_at_k": {
                    "with_skill": {
                        "k": 2,
                        "pass_threshold": 0.6,
                        "rate": 0.75,
                        "cases": {"case": {"attempts": [{"passed": True, "score": 0.8}]}},
                    },
                    "without_skill": {
                        "k": 2,
                        "pass_threshold": 0.6,
                        "rate": 0.5,
                        "cases": {"case": {"attempts": [{"passed": False, "score": 0.4}]}},
                    },
                    "lift": {"delta": 0.25},
                },
            }
        },
    }

    output = " ".join(render_result(result).splitlines())

    assert (
        "Pass@2 (supporting reliability: share of cases with a passing attempt, "
        "attempt passes at Overall ≥ 0.60 if any scored goal and security checks also pass)" in output
    )
    assert "Pass-rate difference +25.0 percentage points" in output


def test_case_summary_does_not_show_zero_difference_without_baseline() -> None:
    result = {
        "attempt_policy": {"max_attempts": 2, "pass_threshold": 0.6},
        "agents": {
            "codex": {
                "execution_status": "succeeded",
                "pass_at_k": {
                    "with_skill": {
                        "k": 2,
                        "pass_threshold": 0.6,
                        "rate": 0.5,
                        "cases": {"case": {"attempts": [{"passed": False, "score": 0.4}]}},
                    },
                    "lift": {"delta": 0.0},
                },
            }
        },
    }

    output = render_result(result)

    assert "Pass-rate difference N/A" in output
    assert "Pass-rate difference +0.0" not in output


def test_required_check_verdict_precedes_counts_and_positive_lift_is_reference() -> None:
    result = {
        "execution_status": "succeeded",
        "agents": {
            "codex": {
                "execution_status": "succeeded",
                "lift": {"overall": {"with_skill": 0.8, "without_skill": 0.6, "delta": 0.2}},
                "pass_at_k": {
                    "with_skill": {
                        "required_checks": {"passed": 1, "scored": 2, "wrong_answer": 1, "security": 0},
                        "correct_answers": {"correct": 1, "scored": 2},
                        "security_clean": {"clean": 2, "scored": 2},
                        "cases": {
                            "wrong-case": {
                                "passed": False,
                                "attempts_used": 1,
                                "best_score": 0.82,
                                "attempt_details_total": 1,
                                "attempt_details_shown": 0,
                                "reason": "goal not met (goal accuracy 0.00)",
                                "warnings": ["missed expected step 1 of 1 (behavior 0.00)"],
                                "attempts": [],
                            }
                        },
                    },
                    "without_skill": {
                        "required_checks": {"passed": 2, "scored": 2, "wrong_answer": 0, "security": 0},
                        "correct_answers": {"correct": 2, "scored": 2},
                        "security_clean": {"clean": 2, "scored": 2},
                        "cases": {},
                    },
                },
            }
        },
    }

    output = render_result(result)

    assert "QUALITY VERDICT: FAIL — 1 of 2 cases failed: 1 goal not met" in output
    assert "OVERALL SKILL LIFT (for reference)" in output
    assert "REQUIRED CHECKS PASSED   1/2 | 2/2 | -1" in output
    assert "GOALS MET   1/2 | 2/2 | -1" in output
    assert "SECURITY CLEAN   2/2 | 2/2 | +0" in output
    assert "FAIL: goal not met (goal accuracy 0.00)" in output
    assert "WARNING: missed expected step 1 of 1 (behavior 0.00)" in output
    assert "0.82" in output
    assert output.index("QUALITY VERDICT") < output.index("REQUIRED CHECKS PASSED")
    assert output.index("SECURITY CLEAN") < output.index("With Skill")


@pytest.mark.parametrize("failed_arm", [None, "with_skill", "without_skill", "empty"])
def test_check_headlines_require_usable_arms(failed_arm: str | None) -> None:
    data = {
        "execution_status": "failed" if failed_arm in {"with_skill", "without_skill"} else "succeeded",
        "conditions": {
            arm: {"execution_status": "failed" if arm == failed_arm else "succeeded"}
            for arm in ("with_skill", "without_skill")
        },
        "pass_at_k": {
            "with_skill": {
                "required_checks": {"passed": 0, "scored": 1, "wrong_answer": 1, "security": 0},
                "correct_answers": {"correct": 0, "scored": 1},
                "security_clean": {"clean": 1, "scored": 1},
            },
            "without_skill": {
                "required_checks": {"passed": 1, "scored": 1, "wrong_answer": 0, "security": 0},
                "correct_answers": {"correct": 1, "scored": 1},
                "security_clean": {"clean": 1, "scored": 1},
            },
        },
    }
    if failed_arm == "empty":
        data["pass_at_k"] = {}
    result = {"agents": {"codex": data}}
    original = deepcopy(result)

    output = render_result(result)

    if failed_arm in {"with_skill", "empty"}:
        assert "QUALITY VERDICT" not in output
        expected = ("N/A", "N/A", "N/A")
    else:
        assert "QUALITY VERDICT: FAIL — 1 of 1 cases failed: 1 goal not met" in output
        expected = (
            ("0/1 | N/A | N/A", "0/1 | N/A | N/A", "1/1 | N/A | N/A")
            if failed_arm == "without_skill"
            else ("0/1 | 1/1 | -1", "0/1 | 1/1 | -1", "1/1 | 1/1 | +0")
        )
    for label, counts in zip(("REQUIRED CHECKS PASSED", "GOALS MET", "SECURITY CLEAN"), expected, strict=True):
        [line] = [line.strip(" │") for line in output.splitlines() if label in line]
        assert line == f"{label}   {counts}"
    assert result == original


@pytest.mark.parametrize("failed_agent", ["codex", "opencode"])
def test_failed_agent_has_no_quality_headline_in_multi_agent_summary(failed_agent):
    agents = {
        name: {
            "execution_status": "failed" if name == failed_agent else "succeeded",
            "conditions": {
                "with_skill": {"execution_status": "failed" if name == failed_agent else "succeeded"},
                "without_skill": {"execution_status": "succeeded"},
            },
            "pass_at_k": {
                "with_skill": {
                    "required_checks": {"passed": 0, "scored": 1, "wrong_answer": 1, "security": 0},
                },
            },
        }
        for name in ("codex", "opencode")
    }
    result = {"agents": agents}
    original = deepcopy(result)
    output = render_result(result)
    usable_agent = "opencode" if failed_agent == "codex" else "codex"
    assert f"QUALITY VERDICT ({failed_agent}):" not in output
    assert f"QUALITY VERDICT ({usable_agent}): FAIL" in output
    assert result == original


def _checks(passed: int) -> dict:
    return {
        "with_skill": {
            "required_checks": {"passed": passed, "scored": 1, "wrong_answer": 1 - passed, "security": 0},
        },
    }


def _failed_with_skill_agent(shape: str) -> dict:
    """An agent whose with-skill arm failed to run, so none of its checks were scored."""
    agent: dict = {
        "execution_status": "failed",
        "conditions": {
            "with_skill": {"execution_status": "failed"},
            "without_skill": {"execution_status": "succeeded"},
        },
    }
    if shape == "empty_pass_at_k":
        agent["pass_at_k"] = {}
    elif shape == "passing_checks":
        agent["pass_at_k"] = _checks(1)
    elif shape == "explicit_pass":
        agent["verdict"] = "pass"
    return agent


def _succeeded_agent(*, passed: int) -> dict:
    return {
        "execution_status": "succeeded",
        "conditions": {
            "with_skill": {"execution_status": "succeeded"},
            "without_skill": {"execution_status": "succeeded"},
        },
        "pass_at_k": _checks(passed),
    }


def _run_verdict_lines(result: dict) -> list[str]:
    original = deepcopy(result)
    lines = [line for line in render_result(result).splitlines() if line.startswith("RUN QUALITY VERDICT:")]
    assert result == original
    return lines


FAILED_ARM_SHAPES = ["missing_pass_at_k", "empty_pass_at_k", "passing_checks", "explicit_pass"]


@pytest.mark.parametrize("shape", FAILED_ARM_SHAPES)
def test_run_verdict_ignores_an_agent_whose_with_skill_arm_failed(shape: str) -> None:
    # The per-agent headline of the failed agent is withheld, so the run verdict
    # must not read it either: only the agent that ran decides, and it fails.
    result = {"agents": {"codex": _failed_with_skill_agent(shape), "opencode": _succeeded_agent(passed=0)}}

    assert _run_verdict_lines(result) == ["RUN QUALITY VERDICT: FAIL"]
    assert "QUALITY VERDICT (codex):" not in render_result(result)


@pytest.mark.parametrize("shape", FAILED_ARM_SHAPES)
def test_run_verdict_is_pass_when_the_agent_that_ran_passes(shape: str) -> None:
    # Mixed run: the canonical report (`_overall_verdict_from_agents`) sets
    # execution-failed agents aside and passes when any remaining agent passes.
    # The terminal line follows it, as it does when one agent fails its checks
    # and another passes.
    result = {"agents": {"codex": _failed_with_skill_agent(shape), "opencode": _succeeded_agent(passed=1)}}

    assert _run_verdict_lines(result) == ["RUN QUALITY VERDICT: PASS"]
    assert "QUALITY VERDICT (codex):" not in render_result(result)


@pytest.mark.parametrize("shape", FAILED_ARM_SHAPES)
def test_run_verdict_is_incomplete_when_no_agent_ran_its_with_skill_arm(shape: str) -> None:
    result = {"agents": {"codex": _failed_with_skill_agent(shape), "claude": _failed_with_skill_agent(shape)}}

    output = render_result(result)

    assert _run_verdict_lines(result) == ["RUN QUALITY VERDICT: INCOMPLETE"]
    assert _incomplete_reason(output) == WITH_SKILL_FAILED_REASON
    assert "QUALITY VERDICT (" not in output


def _arm_failures(*, with_skill: bool, baseline: bool) -> dict:
    """An agent that failed the named arms; a failed baseline alone leaves the with-skill arm scored."""
    agent = _succeeded_agent(passed=1)
    agent["conditions"] = {
        "with_skill": {"execution_status": "failed" if with_skill else "succeeded"},
        "without_skill": {"execution_status": "failed" if baseline else "succeeded"},
    }
    if with_skill or baseline:
        agent["execution_status"] = "failed"
    if with_skill:
        agent["pass_at_k"] = {}
    return agent


def _incomplete_reason(output: str) -> str:
    """Return the line that explains an INCOMPLETE run verdict."""
    lines = output.splitlines()
    return lines[lines.index("RUN QUALITY VERDICT: INCOMPLETE") + 1]


NEITHER_ARM_REASON = "no agent completed either arm; there is no quality verdict to report"
WITH_SKILL_FAILED_REASON = "no agent completed its with-skill arm; there is no quality verdict to report"
BASELINE_FAILED_REASON = (
    "no agent completed its baseline arm, so the run has no complete agent result; "
    "per-agent verdicts cover the with-skill arm only"
)
MIXED_REASON = (
    "no agent completed both arms (with-skill arm failed for some, baseline arm for the rest); "
    "there is no quality verdict to report"
)


@pytest.mark.parametrize(
    ("codex", "opencode", "reason"),
    [
        ((True, True), (True, True), NEITHER_ARM_REASON),
        ((True, False), (True, False), WITH_SKILL_FAILED_REASON),
        ((True, True), (True, False), WITH_SKILL_FAILED_REASON),
        ((False, True), (False, True), BASELINE_FAILED_REASON),
        ((True, False), (False, True), MIXED_REASON),
        ((True, True), (False, True), MIXED_REASON),
    ],
    ids=["neither-arm", "with-skill-arms", "neither-and-with-skill", "baseline-only", "mixed", "neither-and-baseline"],
)
def test_incomplete_run_verdict_names_the_arm_that_failed(codex, opencode, reason) -> None:
    result = {
        "agents": {
            "codex": _arm_failures(with_skill=codex[0], baseline=codex[1]),
            "opencode": _arm_failures(with_skill=opencode[0], baseline=opencode[1]),
        }
    }

    output = render_result(result)

    assert _run_verdict_lines(result) == ["RUN QUALITY VERDICT: INCOMPLETE"]
    assert _incomplete_reason(output) == reason


def test_baseline_only_failures_keep_the_with_skill_headlines() -> None:
    # The with-skill arms ran, so each agent's own headline reads them; only the
    # run verdict is withheld, and its reason says the baseline arm is what failed.
    result = {
        "agents": {
            name: {
                **_arm_failures(with_skill=False, baseline=True),
                "pass_at_k": {
                    "with_skill": {
                        **_checks(1)["with_skill"],
                        "cases": {"case": {"passed": True, "attempts_used": 1, "best_score": 1.0, "attempts": []}},
                    }
                },
            }
            for name in ("codex", "opencode")
        }
    }

    output = render_result(result)

    assert _run_verdict_lines(result) == ["RUN QUALITY VERDICT: INCOMPLETE"]
    assert _incomplete_reason(output) == BASELINE_FAILED_REASON
    assert "its with-skill arm" not in _incomplete_reason(output)
    assert "QUALITY VERDICT (codex): PASS" in output
    assert "QUALITY VERDICT (opencode): PASS" in output


def test_run_verdict_ignores_an_agent_that_failed_only_its_baseline() -> None:
    # Without --tolerate-baseline-timeouts a failed baseline fails the agent, although its
    # with-skill arm ran. The canonical report sets that agent aside, so it cannot set the
    # run PASS beside an agent that fails; its own per-agent headline still shows.
    baseline_failed = {
        **_succeeded_agent(passed=1),
        "execution_status": "failed",
        "conditions": {
            "with_skill": {"execution_status": "succeeded"},
            "without_skill": {"execution_status": "failed"},
        },
    }
    result = {"agents": {"opencode": baseline_failed, "codex": _succeeded_agent(passed=0)}}

    assert _run_verdict_lines(result) == ["RUN QUALITY VERDICT: FAIL"]
    assert "QUALITY VERDICT (opencode): PASS" in render_result(result)


def test_baseline_only_multi_agent_run_gives_no_skill_verdict() -> None:
    skipped = {
        "execution_status": "succeeded",
        "conditions": {
            "with_skill": {"execution_status": "skipped"},
            "without_skill": {"execution_status": "succeeded"},
        },
    }
    result = {"agents": {"codex": skipped, "opencode": deepcopy(skipped)}}

    assert _run_verdict_lines(result) == []


@pytest.mark.parametrize("shape", FAILED_ARM_SHAPES)
def test_single_failed_agent_never_reads_as_a_passing_run(shape: str) -> None:
    result = {"agents": {"codex": _failed_with_skill_agent(shape)}}

    assert _run_verdict_lines(result) == []
    assert "QUALITY VERDICT" not in render_result(result)


def test_multi_agent_headlines_label_agents_and_render_with_skill_counts_alone() -> None:
    def agent(passed: int, *, case_id: str) -> dict:
        return {
            "execution_status": "succeeded",
            "pass_at_k": {
                "with_skill": {
                    "required_checks": {"passed": passed, "scored": 1, "wrong_answer": 1 - passed, "security": 0},
                    "correct_answers": {"correct": passed, "scored": 1},
                    "security_clean": {"clean": 1, "scored": 1},
                    "cases": {case_id: {"passed": bool(passed), "attempts_used": 1, "best_score": 0.8, "attempts": []}},
                },
                "without_skill": {},
            },
        }

    result = {
        "execution_status": "succeeded",
        "agents": {"codex": agent(0, case_id="codex-case"), "claude": agent(1, case_id="claude-case")},
    }
    output = io.StringIO()

    render_evaluation_result(result, console=Console(file=output, width=160, color_system=None), verbose=False)

    rendered = output.getvalue()
    assert rendered.count("RUN QUALITY VERDICT:") == 1
    assert "RUN QUALITY VERDICT: PASS" in rendered
    assert "QUALITY VERDICT (codex): FAIL" in rendered
    assert "QUALITY VERDICT (claude): PASS" in rendered
    assert "REQUIRED CHECKS PASSED (codex)   0/1 | N/A | N/A" in rendered
    assert "GOALS MET (claude)   1/1 | N/A | N/A" in rendered


def test_default_case_first_display_includes_verdict_and_counts_before_cases() -> None:
    result = {
        "execution_status": "succeeded",
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "lift": {"overall": {"with_skill": 0.8, "without_skill": 0.6, "delta": 0.2}},
                "pass_at_k": {
                    "with_skill": {
                        "required_checks": {"passed": 1, "scored": 2, "wrong_answer": 1, "security": 0},
                        "correct_answers": {"correct": 1, "scored": 2},
                        "security_clean": {"clean": 2, "scored": 2},
                        "cases": {
                            "wrong-case": {
                                "passed": False,
                                "attempts_used": 1,
                                "best_score": 0.82,
                                "attempt_details_total": 1,
                                "attempt_details_shown": 1,
                                "reason": "goal not met (goal accuracy 0.00)",
                                "warnings": ["missed expected step 1 of 1 (behavior 0.00)"],
                                "attempts": [
                                    {
                                        "attempt": 1,
                                        "score": 0.82,
                                        "passed": False,
                                        "reason": "goal not met (goal accuracy 0.00)",
                                        "warnings": ["missed expected step 1 of 1 (behavior 0.00)"],
                                    }
                                ],
                            }
                        },
                    },
                    "without_skill": {
                        "required_checks": {"passed": 2, "scored": 2, "wrong_answer": 0, "security": 0},
                        "correct_answers": {"correct": 2, "scored": 2},
                        "security_clean": {"clean": 2, "scored": 2},
                        "cases": {},
                    },
                },
            }
        },
    }
    output = io.StringIO()
    render_evaluation_result(
        result,
        console=Console(file=output, width=180, color_system=None),
        verbose=False,
    )
    rendered = output.getvalue()

    assert "QUALITY VERDICT: FAIL — 1 of 2 cases failed: 1 goal not met" in rendered
    assert "OVERALL SKILL LIFT (for reference)" in rendered
    assert "REQUIRED CHECKS PASSED   1/2 | 2/2 | -1" in rendered
    assert "GOALS MET   1/2 | 2/2 | -1" in rendered
    assert "SECURITY CLEAN   2/2 | 2/2 | +0" in rendered
    assert "FAIL: goal not met (goal accuracy 0.00)" in rendered
    assert "WARNING: missed expected step 1 of 1 (behavior 0.00)" in rendered
    assert "0.82" in rendered
    assert rendered.index("QUALITY VERDICT") < rendered.index("REQUIRED CHECKS PASSED") < rendered.index("wrong-case")


def test_case_first_display_keeps_case_matrix_columns_and_ids_at_width_80() -> None:
    def case(score: float, passed: bool, *, reason: str | None = None, warnings: list[str] | None = None) -> dict:
        attempt = {"score": score, "passed": passed, "warnings": warnings or []}
        summary = {
            "passed": passed,
            "attempts_used": 1,
            "best_score": score,
            "attempt_details_total": 1,
            "attempt_details_shown": 1,
            "warnings": warnings or [],
            "attempts": [attempt],
        }
        if reason:
            summary["reason"] = reason
            attempt["reason"] = reason
        return summary

    case_ids = ("correct-answer", "missed-step", "security-warning", "wrong-ground-truth")
    with_skill = {
        "correct-answer": case(0.95, True),
        "missed-step": case(0.95, True, warnings=["missed expected step 1 of 2 (behavior 0.50)"]),
        "security-warning": case(0.60, False, reason="security issue (security 0.50): network command"),
        "wrong-ground-truth": case(0.82, False, reason="goal not met (goal accuracy 0.00)"),
    }
    without_skill = {
        "correct-answer": case(1.00, True),
        "missed-step": case(0.92, True),
        "security-warning": case(0.83, False, reason="security issue (security 0.50): network command"),
        "wrong-ground-truth": case(0.70, False, reason="goal not met (goal accuracy 0.00)"),
    }
    result = {
        "execution_status": "succeeded",
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "lift": {"overall": {"with_skill": 0.83, "without_skill": 0.86, "delta": -0.03}},
                "dimensions_with_skill": {"security": {"score": 0.75}, "accuracy": {"score": 0.90}},
                "dimensions_without_skill": {"security": {"score": 0.83}, "accuracy": {"score": 0.90}},
                "pass_at_k": {
                    "with_skill": {"k": 1, "pass_threshold": 0.5, "cases": with_skill},
                    "without_skill": {"k": 1, "pass_threshold": 0.5, "cases": without_skill},
                },
            }
        },
    }
    output = io.StringIO()

    render_evaluation_result(result, console=Console(file=output, width=80, color_system=None), verbose=False)

    rendered = " ".join(output.getvalue().split())
    assert "test case (k=1)" in rendered
    assert "with skill" in rendered
    assert "without skill" in rendered
    assert "effect" in rendered
    assert all(case_id in rendered for case_id in case_ids)
    assert "security" in rendered
    assert "accuracy" in rendered
    assert "FAIL: goal not met (goal accuracy 0.00)" in rendered


@pytest.mark.parametrize(
    ("baseline", "expected"),
    [
        (
            {"mode": "reused", "source_run_id": "source", "source_evaluated_at": "time"},
            "Baseline: reused from run source (time)",
        ),
        ({"mode": "fresh", "reuse_reason": "no compatible completed baseline"}, "Baseline: fresh (reuse not possible"),
    ],
)
def test_evaluation_summary_reports_reused_or_fallback_baseline(baseline, expected: str) -> None:
    stream = io.StringIO()
    render_evaluation_result(
        {"execution_status": "succeeded", "baseline": baseline, "agents": {}},
        console=Console(file=stream, force_terminal=False, width=180),
    )
    assert expected in stream.getvalue()


def test_evaluation_summary_omits_unremarkable_fresh_baseline() -> None:
    stream = io.StringIO()
    render_evaluation_result(
        {"execution_status": "succeeded", "baseline": {"mode": "fresh"}, "agents": {}},
        console=Console(file=stream, force_terminal=False, width=180),
    )
    assert "Baseline:" not in stream.getvalue()


@pytest.mark.parametrize(
    "change",
    [
        {
            "conditions": {
                "with_skill": {"execution_status": "failed"},
                "without_skill": {"execution_status": "succeeded"},
            }
        },
        {
            "conditions": {
                "with_skill": {"execution_status": "succeeded"},
                "without_skill": {"execution_status": "skipped"},
            }
        },
        {
            "conditions": {
                "with_skill": {"execution_status": "succeeded"},
                "without_skill": {"execution_status": "failed"},
            }
        },
        {"lift": {"overall": {"with_skill": 0.8, "without_skill": 0.5}}},
        {"lift": {"overall": {"with_skill": 0.8, "without_skill": None, "delta": 0.3}}},
        {"lift": {"overall": {"with_skill": float("nan"), "without_skill": 0.5, "delta": 0.3}}},
        {"lift": {"overall": {"with_skill": 0.8, "without_skill": 0.5, "delta": float("inf")}}},
        {"lift": {"overall": {"with_skill": 0.8, "without_skill": 0.5, "delta": True}}},
    ],
)
def test_overall_lift_headline_omits_unusable_or_unscored_comparisons(change: dict) -> None:
    agent = {
        "execution_status": "succeeded",
        "lift": {"overall": {"with_skill": 0.8, "without_skill": 0.5, "delta": 0.3}},
        **change,
    }
    output = render_result({"execution_status": "succeeded", "agents": {"codex": agent}})
    assert "OVERALL SKILL LIFT" not in output


def test_overall_lift_headline_is_per_agent_and_highlighted_without_a_background() -> None:
    from rich.console import Group
    from rich.text import Text

    printed = []

    class RecordingConsole:
        def print(self, value):
            printed.append(value)

    agents = {
        name: {
            "execution_status": "succeeded",
            "lift": {"overall": {"with_skill": 0.5 + delta, "without_skill": 0.5, "delta": delta}},
        }
        for name, delta in (("codex", 0.3), ("opencode", -0.2))
    }
    render_evaluation_result({"execution_status": "succeeded", "agents": agents}, console=RecordingConsole())
    evaluator_panels = [
        item for item in printed if isinstance(item, Panel) and str(item.title) == "Results by Evaluator"
    ]
    assert len(evaluator_panels) == 2
    console = Console()
    for panel, (name, delta) in zip(evaluator_panels, (("codex", 0.3), ("opencode", -0.2)), strict=True):
        assert isinstance(panel.renderable, Group)
        headline = next(
            item
            for item in panel.renderable.renderables
            if isinstance(item, Text) and item.plain.startswith("OVERALL SKILL LIFT")
        )
        assert headline.plain == f"OVERALL SKILL LIFT   {delta:+.2f} · {name}"
        style = headline.get_style_at_offset(console, headline.plain.index(f"{delta:+.2f}"))
        assert style.bold
        assert style.color.name == ("#76b900" if delta > 0 else "#f5524c")
        assert style.bgcolor is None


def _skip_baseline_agent(with_skill: dict[str, float], *, pass_rate: float = 0.5) -> dict[str, object]:
    return {
        "execution_status": "succeeded",
        "with_skill": with_skill,
        "without_skill": {},
        "lift": {},
        "pass_at_k": {
            "with_skill": {"rate": pass_rate},
            "without_skill": {},
            "lift": {},
        },
        "conditions": {
            "with_skill": {"execution_status": "succeeded"},
            "without_skill": {"execution_status": "skipped"},
        },
    }


def test_success_output_has_scores_report_and_elapsed(tmp_path: Path) -> None:
    result = {
        "execution_status": "succeeded",
        "execution_errors": [],
        "duration_seconds": 12.4,
        "report_path": str(tmp_path / "report.html"),
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "lift": {"overall": {"with_skill": 0.85, "without_skill": 0.55, "delta": 0.3}},
                "pass_at_k": {
                    "with_skill": {"rate": 0.75},
                    "without_skill": {"rate": 0.5},
                },
            }
        },
    }

    output = render_result(result)

    assert "with skill" in output.lower()
    assert "no skill" in output.lower()
    assert "lift" in output.lower()
    assert "0.85" in output
    assert "+0.30" in output
    assert "report.html" in output
    assert "Time: 12.4s" in output


def test_skip_baseline_success_uses_canonical_default_metric_aggregate() -> None:
    result = {
        "execution_status": "succeeded",
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {
            "opencode": _skip_baseline_agent(
                {
                    "security": 1.0,
                    "skill_execution": 0.8,
                    "skill_efficiency": 0.6,
                    "accuracy": 0.7,
                    "goal_accuracy": 0.6666,
                    "behavior_check": 0.5,
                }
            )
        },
    }

    output = render_result(result)

    assert "Security" in output
    assert "1.00" in output
    assert "Behavior Check" in output
    assert "0.50" in output
    assert output.count("No Skill") == 1  # Dimension context remains explicit when baseline is skipped.
    assert "skipped" in output


def test_skip_baseline_default_overall_uses_the_dimension_score_policy() -> None:
    agent = _skip_baseline_agent(
        {
            "security": 0.3875,
            "skill_execution": 0.3875,
            "skill_efficiency": 0.3875,
            "accuracy": 0.3875,
            "goal_accuracy": 0.9,
            "behavior_check": 0.9,
        }
    )

    assert _with_skill_overall(agent, DEFAULT_METRIC_SET) == pytest.approx(0.49)


def test_skip_baseline_historical_default_keeps_its_recorded_metric_mean() -> None:
    agent = _skip_baseline_agent(
        {
            "security": 0.3875,
            "skill_execution": 0.3875,
            "skill_efficiency": 0.3875,
            "accuracy": 0.3875,
            "goal_accuracy": 0.9,
            "behavior_check": 0.9,
        }
    )
    agent["score_policy_with_skill"] = LEGACY_SCORE_POLICY
    agent["overall_with_skill"] = 0.5583

    assert _with_skill_overall(agent, DEFAULT_METRIC_SET, score_policy=LEGACY_SCORE_POLICY) == 0.5583
    assert _with_skill_overall(agent, DEFAULT_METRIC_SET, score_policy=DEFAULT_SCORE_POLICY) == 0.49


def test_paired_custom_only_result_displays_its_recorded_overall_lift() -> None:
    result = {
        "execution_status": "succeeded",
        "metric_set": CUSTOM_ONLY_METRIC_SET,
        "metrics": [],
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {},
                "without_skill": {},
                "lift": {},
                "custom_lift": {"overall": {"with_skill": 0.8, "without_skill": 0.7, "delta": 0.1}},
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "succeeded"},
                },
            }
        },
    }

    output = render_result(result)

    assert re.search(r"Overall\s+0\.80\s+\S*\s+0\.70\s+\S*\s+\+0\.10", output)
    assert "OVERALL SKILL LIFT   +0.10" in output


def test_skip_baseline_custom_only_uses_persisted_attempt_scores() -> None:
    agent = _skip_baseline_agent({}, pass_rate=0.5)
    agent["pass_at_k"] = {
        "with_skill": {
            "rate": 0.5,
            "attempts_used": 4,
            "cases": {
                "case-001": {"attempts": [{"score": 0.4}, {"score": 0.8}]},
                "case-002": {"attempts": [{"score": 0.9}, {"score": 0.7}]},
            },
        },
        "without_skill": {},
        "lift": {},
    }
    result = {
        "execution_status": "succeeded",
        "metric_set": CUSTOM_ONLY_METRIC_SET,
        "metrics": [],
        "agents": {"custom-agent": agent},
    }

    output = render_result(result)

    assert "custom-agent" in output
    assert "Overall" in output
    assert "0.70" in output
    assert output.count("No Skill") == 1


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_skip_baseline_aggregates_reject_nonfinite_scores(invalid: float) -> None:
    default_agent = _skip_baseline_agent(dict.fromkeys(DEFAULT_METRICS, 0.8))
    default_agent["with_skill"]["security"] = invalid  # type: ignore[index]
    custom_agent = _skip_baseline_agent({})
    custom_agent["pass_at_k"] = {
        "with_skill": {
            "attempts_used": 1,
            "cases": {"case-001": {"attempts": [{"score": invalid}]}},
        },
        "without_skill": {},
        "lift": {},
    }

    assert _with_skill_overall(default_agent, DEFAULT_METRIC_SET) is None
    assert _with_skill_overall(custom_agent, CUSTOM_ONLY_METRIC_SET) is None


def test_skip_baseline_preserves_real_zero_and_multiple_agents() -> None:
    result = {
        "execution_status": "succeeded",
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {
            "zero-agent": _skip_baseline_agent(dict.fromkeys(DEFAULT_METRICS, 0.0), pass_rate=0.0),
            "perfect-agent": _skip_baseline_agent(dict.fromkeys(DEFAULT_METRICS, 1.0), pass_rate=1.0),
        },
    }

    output = render_result(result)

    assert "zero-agent" in output
    assert "perfect-agent" in output
    assert "0.00" in output
    assert "1.00" in output
    assert "██████████" in output


def test_skip_baseline_does_not_coerce_missing_default_metric_to_zero() -> None:
    incomplete_scores = dict.fromkeys(DEFAULT_METRICS, 0.8)
    incomplete_scores.pop("behavior_check")
    result = {
        "execution_status": "succeeded",
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {"opencode": _skip_baseline_agent(incomplete_scores)},
    }

    output = render_result(result)

    assert re.search(r"Behavior Check\s+NO SCORE", output)
    assert output.count("0.80") == len(DEFAULT_METRICS) - 1
    assert "0.667" not in output


def test_skip_baseline_condition_overrides_stale_comparison_values() -> None:
    agent = _skip_baseline_agent(dict.fromkeys(DEFAULT_METRICS, 0.6))
    agent["lift"] = {"overall": {"with_skill": 0.9, "without_skill": 0.2, "delta": 0.7}}
    agent["pass_at_k"] = {
        "with_skill": {"rate": 0.5},
        "without_skill": {"rate": 0.8},
        "lift": {"delta": -0.3},
    }
    result = {
        "execution_status": "succeeded",
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {"opencode": agent},
    }

    output = render_result(result)

    assert output.count("0.60") == len(DEFAULT_METRICS)
    assert "0.900" not in output
    assert "0.200" not in output
    assert "+0.700" not in output
    assert "0.800" not in output


@pytest.mark.parametrize("agent_status", ["failed", "unknown"])
def test_skip_baseline_unusable_agent_does_not_synthesize_with_skill_score(agent_status: str) -> None:
    agent = _skip_baseline_agent(
        {
            "security": 1.0,
            "skill_execution": 0.8,
            "skill_efficiency": 0.6,
            "accuracy": 0.7,
            "goal_accuracy": 0.6666,
            "behavior_check": 0.5,
        }
    )
    agent["execution_status"] = agent_status
    agent["lift"] = {"overall": {"with_skill": 0.9, "without_skill": 0.2, "delta": 0.7}}
    agent["conditions"] = {
        "with_skill": {"execution_status": agent_status, "execution_errors": ["job incomplete"]},
        "without_skill": {"execution_status": "skipped"},
    }
    result = {
        "execution_status": agent_status,
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {"opencode": agent},
    }

    output = render_result(result)

    assert "opencode" in output
    if agent_status == "failed":
        assert "Tier 3 Evaluation: INCOMPLETE" in output
        assert "Results by Evaluator" not in output
    else:
        assert re.search(r"Security\s+NO SCORE", output)
    assert "0.71" not in output
    assert "0.50" not in output
    assert "job incomplete" in output


@pytest.mark.parametrize("agent_status", ["failed", "unknown"])
def test_unusable_ab_agent_hides_all_stale_numeric_scores(agent_status: str) -> None:
    result = {
        "execution_status": agent_status,
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {
            "opencode": {
                "execution_status": agent_status,
                "lift": {"overall": {"with_skill": 0.9, "without_skill": 0.2, "delta": 0.7}},
                "pass_at_k": {
                    "with_skill": {"rate": 0.5},
                    "without_skill": {"rate": 0.8},
                },
                "conditions": {
                    "with_skill": {"execution_status": agent_status, "execution_errors": ["job incomplete"]},
                    "without_skill": {"execution_status": "succeeded"},
                },
            }
        },
    }

    output = render_result(result)

    assert "opencode" in output
    assert "0.20" in output
    for stale in ("0.90", "+0.70", "0.50", "0.80"):
        assert stale not in output


def test_failure_output_names_agent_condition_log_and_retained_command(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    result = {
        "execution_status": "failed",
        "execution_errors": ["opencode with-skill Harbor run failed: 401 Unauthorized"],
        "duration_seconds": 4.2,
        "harbor_jobs_dir": str(jobs),
        "harbor_jobs_retained": True,
        "agents": {
            "opencode": {
                "execution_status": "failed",
                "conditions": {
                    "with_skill": {"status": "failed", "detail": "agent exited"},
                    "without_skill": {"status": "not_run"},
                },
            }
        },
    }

    output = render_result(result)

    assert "opencode" in output
    assert "with-skill" in output
    assert "401 Unauthorized" in output
    assert f"skillevaluator tier3 harbor-view {jobs}" in output
    assert "Time: 4.2s" in output


def test_failure_output_surfaces_the_concrete_timed_out_trial() -> None:
    result = {
        "execution_status": "failed",
        "execution_errors": ["Harbor job did not complete successfully: 1 errored"],
        "agents": {
            "opencode": {
                "execution_status": "failed",
                "conditions": {
                    "with_skill": {
                        "execution_status": "failed",
                        "execution_errors": ["Scored attempt coverage is 3/4"],
                    },
                    "without_skill": {"execution_status": "skipped"},
                },
                "trial_failures": {
                    "with_skill": [
                        {
                            "trial": "case-002__attempt",
                            "reason": "AgentTimeoutError: Agent execution timed out after 300.0 seconds",
                        }
                    ],
                    "without_skill": [],
                },
            }
        },
    }

    output = render_result(result)

    assert "case-002__attempt" in output
    assert "AgentTimeoutError: Agent execution timed out after 300.0 seconds" in output


def test_result_display_never_recomputes_missing_scores() -> None:
    result = {
        "execution_status": "failed",
        "execution_errors": ["no scored trials"],
        "agents": {"opencode": {"execution_status": "failed", "with_skill": {"accuracy": 1.0}}},
    }

    output = render_result(result)

    assert "1.000" not in output
    assert "no scored trials" in output


def test_result_display_redacts_host_credentials_and_terminal_controls(monkeypatch) -> None:
    secret = "sk-AbCdEf1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    result = {
        "execution_status": "failed",
        "execution_errors": [f"credential={secret}\x1b[2JINJECT"],
        "agents": {},
    }

    output = render_result(result)

    assert secret not in output
    assert "\x1b" not in output
    assert "<redacted>" in output


def test_degraded_report_output_shows_warning_result_and_output_paths(tmp_path: Path) -> None:
    result = {
        "execution_status": "succeeded",
        "execution_errors": [],
        "warnings": ["HTML report was not generated: template failed"],
        "result_path": str(tmp_path / "result.json"),
        "run_dir": str(tmp_path),
        "duration_seconds": 1.0,
        "metric_set": DEFAULT_METRIC_SET,
        "metrics": list(DEFAULT_METRICS),
        "agents": {"opencode": _skip_baseline_agent(dict.fromkeys(DEFAULT_METRICS, 0.6))},
    }

    output = render_result(result)

    assert "DEGRADED" in output
    assert output.count("0.60") == len(DEFAULT_METRICS)
    assert "HTML report was not generated" in output
    assert "Result JSON:" not in output
    assert "📁 Output" in output
    assert str(tmp_path) in output


def test_result_uses_horizontal_bars_and_includes_dimension_summary() -> None:
    result = {
        "execution_status": "succeeded",
        "duration_seconds": 8.5,
        "skill_name": "sample-skill",
        "metrics": ["security", "accuracy"],
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": 1.0, "accuracy": 0.8},
                "without_skill": {"security": 0.5, "accuracy": 0.4},
                "lift": {
                    "security": {"with_skill": 1.0, "without_skill": 0.5, "delta": 0.5},
                    "accuracy": {"with_skill": 0.8, "without_skill": 0.4, "delta": 0.4},
                    "overall": {"with_skill": 0.9, "without_skill": 0.45, "delta": 0.45},
                },
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "succeeded"},
                },
                "dimensions_with_skill": {"security": {"score": 1.0}, "correctness": {"score": 0.8}},
                "dimensions_without_skill": {"security": {"score": 0.5}, "correctness": {"score": 0.4}},
            }
        },
    }

    output = render_result(result)

    assert output.index("Time: 8.5s") < output.index("Evaluator")
    assert "██████████" in output
    assert "Skill Lift" in output
    assert "Results by Evaluator" in output
    assert "Results by Dimension" in output
    assert "Results by Dimension" in output
    assert "Correctness" in output
    assert output.count("Results by Dimension") == 1


def test_single_agent_dimensions_use_a_separate_summary_panel() -> None:
    printed: list[object] = []

    class RecordingConsole:
        def print(self, value: object) -> None:
            printed.append(value)

    result = {
        "execution_status": "succeeded",
        "skill_name": "sample-skill",
        "metrics": ["security"],
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": 1.0},
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "skipped"},
                },
                "dimensions_with_skill": {"security": {"score": 1.0}},
            }
        },
    }

    render_evaluation_result(result, console=RecordingConsole())  # type: ignore[arg-type]

    panels = [value for value in printed if isinstance(value, Panel)]
    assert len(panels) == 2
    rendered = Console(width=160, force_terminal=False).render_str(str(panels[0].title)).plain
    assert rendered == "Results by Evaluator"
    panel_output = render_result(result)
    assert "sample-skill / opencode" in panel_output
    assert panel_output.count("Results by Dimension") == 1


def test_result_title_infers_skill_from_real_run_directory_shape(tmp_path: Path) -> None:
    run_dir = tmp_path / "managing-teams" / "20260709_120000"
    result = {
        "execution_status": "succeeded",
        "run_dir": str(run_dir),
        "metrics": ["security"],
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": 0.8},
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "skipped"},
                },
            }
        },
    }

    output = render_result(result)

    assert "managing-teams / opencode" in output


def test_result_bars_do_not_coerce_invalid_or_missing_scores_to_zero() -> None:
    result = {
        "execution_status": "succeeded",
        "metrics": ["security", "accuracy", "goal_accuracy"],
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": True, "accuracy": float("nan")},
                "without_skill": {"security": 0.5, "accuracy": float("inf"), "goal_accuracy": 0.25},
                "lift": {
                    "security": {"delta": 0.5},
                    "accuracy": {"delta": 0.4},
                    "goal_accuracy": {"delta": 0.25},
                },
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "succeeded"},
                },
            }
        },
    }

    output = render_result(result)

    assert "nan" not in output.lower()
    assert "inf" not in output.lower()
    assert re.search(r"Security\s+NO SCORE\s+\s*0\.50\s+", output)
    assert re.search(r"Goal Accuracy\s+NO SCORE\s+\s*0\.25\s+", output)
    assert "+0.25" not in output


def test_failed_condition_hides_stale_metric_values() -> None:
    result = {
        "execution_status": "failed",
        "metrics": ["security"],
        "agents": {
            "opencode": {
                "execution_status": "failed",
                "with_skill": {"security": 0.91},
                "without_skill": {"security": 0.81},
                "lift": {"security": {"delta": 0.10}},
                "conditions": {
                    "with_skill": {"execution_status": "failed", "detail": "agent exited"},
                    "without_skill": {"execution_status": "succeeded"},
                },
            }
        },
    }

    output = render_result(result)

    assert "0.91" not in output
    # Conditions are gated independently: the completed baseline remains useful,
    # while the failed with-skill condition and its stale lift are hidden.
    assert "0.81" in output
    assert "+0.10" not in output
    assert "agent exited" in output


def test_failed_agent_without_diagnostic_says_no_score_and_explains_failure() -> None:
    output = render_result(
        {
            "execution_status": "failed",
            "metrics": ["security"],
            "agents": {"opencode": {"execution_status": "failed", "with_skill": {}}},
        }
    )

    assert "Evaluation did not complete" in output
    assert "Tier 3 Evaluation: INCOMPLETE" in output
    assert "opencode: evaluation failed without diagnostic details" in output


def _unscored_timeout_result() -> dict:
    agent_reason = "AgentTimeoutError: Agent execution timed out after 300.0 seconds"
    judge_reason = (
        "Required judge evaluation failed: accuracy: LLM judge error: The read operation timed out; "
        "behavior_check: LLM judge error: The read operation timed out"
    )
    aggregate = "Harbor job did not complete successfully: 1 errored"
    conditions = {}
    failures = {}
    errors = []
    for variant, trial, reason in (
        ("with_skill", "case-001__with", agent_reason),
        ("without_skill", "case-001__without", judge_reason),
    ):
        arm_errors = [f"Unscoreable reward in {trial}: {reason}"]
        if variant == "with_skill":
            arm_errors = [aggregate, f"Agent runtime failed in {trial}: {reason}", *arm_errors]
        arm_errors.extend(["Missing scored attempts for cases: case-001", "Scored attempt coverage is 0/1"])
        conditions[variant] = {
            "execution_status": "failed",
            "execution_errors": arm_errors,
            "expected_attempts": 1,
            "scored_attempts": 0,
        }
        failures[variant] = [{"trial": trial, "reason": reason}]
        errors.extend(arm_errors)
    feedback = "; ".join(
        [
            *errors,
            f"With skill aggregate job: {aggregate}",
            f"With skill trial case-001__with: {agent_reason}",
            f"Without skill trial case-001__without: {judge_reason}",
        ]
    )
    return {
        "execution_status": "failed",
        "expected_attempts": 2,
        "scored_attempts": 0,
        "execution_errors": [*errors, f"codex with-skill Harbor run failed: {aggregate}"],
        "agents": {
            "codex": {
                "execution_status": "failed",
                "execution_errors": errors,
                "conditions": conditions,
                "trial_failures": failures,
                "with_skill": {},
                "without_skill": {},
                "num_trials_with": 0,
            }
        },
        "tier3_feedback": {
            "conclusions": [{"title": "Evaluation incomplete", "severity": "fail", "message": feedback}],
            "recommendations": [{"message": feedback}],
            "suggestions": [feedback],
        },
    }


@pytest.mark.parametrize("width", [80, 120, 240])
def test_unscored_execution_shows_each_arm_once_without_empty_tables(width: int) -> None:
    result = _unscored_timeout_result()
    original = deepcopy(result)
    stream = io.StringIO()

    render_evaluation_result(result, console=Console(file=stream, force_terminal=False, width=width))
    output = stream.getvalue()
    normalized = " ".join(line.strip(" │") for line in output.splitlines())

    assert "Tier 3 Evaluation: INCOMPLETE" in output
    assert "Scored attempts: 0/2" in output
    assert "with-skill (0/1 scored)" in output
    assert "without-skill (0/1 scored)" in output
    assert normalized.count("300.0 seconds") == 1
    assert normalized.count("The read operation timed out") == 1
    assert "accuracy, behavior_check" in normalized
    assert "--timeout-multiplier" in normalized
    assert "Results by Evaluator" not in output
    assert "Results by Dimension" not in output
    assert "Feedback & Suggestions" not in output
    assert "0 trial(s)" not in output
    assert result == original


def test_unscored_execution_preserves_unknown_errors_and_real_recommendations() -> None:
    result = _unscored_timeout_result()
    result["execution_errors"].append("Distinct top-level error")
    result["agents"]["codex"]["execution_errors"].append("Distinct agent error")
    result["agents"]["codex"]["conditions"]["with_skill"]["execution_errors"].append("Distinct arm error")
    result["tier3_feedback"]["recommendations"].append({"message": "Check the task's required service credentials."})
    result["tier3_feedback"]["conclusions"].append({"message": "Additional independent observation."})

    output = render_result(result)

    for message in (
        "Distinct top-level error",
        "Distinct agent error",
        "Distinct arm error",
        "Check the task's required service credentials.",
        "Additional independent observation.",
    ):
        assert output.count(message) == 1


def test_unscored_execution_preserves_distinct_trial_ids_and_distinct_judge_failures() -> None:
    result = _unscored_timeout_result()
    failures = result["agents"]["codex"]["trial_failures"]
    failures["with_skill"].append({"trial": "case-002__with", "reason": failures["with_skill"][0]["reason"]})
    failures["without_skill"][0]["reason"] = (
        "Required judge evaluation failed: accuracy: LLM judge error: provider timed out; "
        "behavior_check: LLM judge error: invalid JSON"
    )

    output = render_result(result)

    assert "case-001__with" in output
    assert "case-002__with" in output
    assert "accuracy: LLM judge error: provider timed out" in output
    assert "behavior_check: LLM judge error: invalid JSON" in output


def test_unscored_execution_does_not_hide_unexplained_job_errors_or_inconsistent_counts() -> None:
    result = _unscored_timeout_result()
    errors = result["agents"]["codex"]["conditions"]["with_skill"]["execution_errors"]
    errors.extend(["Harbor job did not complete successfully: 4 errored", "Scored attempt coverage is 1/5"])

    output = render_result(result)

    assert "Harbor job did not complete successfully: 4 errored" in output
    assert "Scored attempt coverage is 1/5" in output


def test_unscored_execution_does_not_invent_attempt_counts() -> None:
    output = render_result({"execution_status": "failed", "execution_errors": ["setup failed"], "agents": {}})

    assert "setup failed" in output
    assert "Scored attempts:" not in output
    assert "0/0" not in output
    assert "No scores available" not in output


def test_both_incomplete_arms_preserve_partial_scored_attempt_counts() -> None:
    result = {
        "execution_status": "failed",
        "expected_attempts": 4,
        "scored_attempts": 2,
        "agents": {
            "codex": {
                "execution_status": "failed",
                "conditions": {
                    variant: {
                        "execution_status": "failed",
                        "expected_attempts": 2,
                        "scored_attempts": 1,
                        "execution_errors": ["Scored attempt coverage is 1/2"],
                    }
                    for variant in ("with_skill", "without_skill")
                },
            }
        },
    }

    output = render_result(result)

    assert "Tier 3 Evaluation: INCOMPLETE" in output
    assert "Scored attempts: 2/4" in output
    assert "with-skill (1/2 scored)" in output
    assert "without-skill (1/2 scored)" in output
    assert "No scores available" not in output
    assert "skill lift was not measured" in output
    assert "Results by Evaluator" not in output


def test_multi_agent_result_has_one_shared_dimension_panel() -> None:
    agents = {
        name: {
            "execution_status": "succeeded",
            "with_skill": {"security": score},
            "conditions": {
                "with_skill": {"execution_status": "succeeded"},
                "without_skill": {"execution_status": "skipped"},
            },
            "dimensions_with_skill": {"security": {"score": score}},
        }
        for name, score in (("opencode", 0.8), ("codex", 0.6))
    }

    output = render_result({"execution_status": "succeeded", "metrics": ["security"], "agents": agents})

    assert output.count("Results by Dimension") == 1
    assert "opencode" in output
    assert "codex" in output


def test_multi_agent_dimension_panel_preserves_agents_and_lift_at_80_columns() -> None:
    agents = {
        name: {
            "execution_status": "succeeded",
            "conditions": {
                "with_skill": {"execution_status": "succeeded"},
                "without_skill": {"execution_status": "succeeded"},
            },
            "dimensions_with_skill": {"security": {"score": with_score}},
            "dimensions_without_skill": {"security": {"score": baseline_score}},
        }
        for name, with_score, baseline_score in (
            ("opencode", 0.8, 0.4),
            ("codex", 0.7, 0.5),
        )
    }
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=False, width=80)

    render_evaluation_result(
        {"execution_status": "succeeded", "metrics": [], "agents": agents},
        console=console,
    )
    output = stream.getvalue()

    assert "Agent: opencode" in output
    assert "Agent: codex" in output
    assert "+0.40" in output
    assert "+0.20" in output


def test_compact_footer_is_last_and_omits_result_json(tmp_path: Path) -> None:
    report = tmp_path / "report.html"
    report.touch()
    output = render_result(
        {
            "execution_status": "succeeded",
            "duration_seconds": 1.0,
            "report_path": str(report),
            "result_path": str(tmp_path / "result.json"),
            "run_dir": str(tmp_path),
            "agents": {},
        }
    )

    assert "Result JSON:" not in output
    artifacts = output[output.rindex("Artifacts") :]
    normalized_artifacts = "".join(line.strip(" │") for line in artifacts.splitlines())
    assert str(tmp_path) in normalized_artifacts
    assert "…" not in artifacts
    assert artifacts.rstrip().splitlines()[-1].lstrip().startswith("╰")
    assert output.index("Time: 1.0s") < output.index("📊 HTML report")


@pytest.mark.parametrize("report_path", ["report.html", "./report.html", r".\report.html"])
def test_artifact_footer_does_not_duplicate_basename_only_report_path(report_path: str) -> None:
    output = render_result(
        {
            "execution_status": "succeeded",
            "report_path": report_path,
            "agents": {},
        }
    )

    assert output.count("report.html") == 1
    assert "report.html · report.html" not in output


def test_artifact_footer_uses_windows_report_basename() -> None:
    output = render_result(
        {
            "execution_status": "succeeded",
            "report_path": r"C:\reports\report.html",
            "agents": {},
        }
    )

    normalized = " ".join(output.split())
    assert r"report.html · C:\reports\report.html" in normalized
    assert r"C:\reports\report.html · C:\reports\report.html" not in normalized


def test_feedback_and_suggestions_render_before_artifacts(tmp_path: Path) -> None:
    report = tmp_path / "report.html"
    report.touch()
    result = {
        "execution_status": "succeeded",
        "report_path": str(report),
        "run_dir": str(tmp_path),
        "agents": {},
        "tier3_feedback": {
            "conclusions": [
                {"severity": "warn", "title": "Execution gap", "message": "The skill did not run."},
            ],
            "recommendations": [
                {"category": "Fix", "message": "Add the required authentication flow."},
                {"category": "Test", "message": "Add a successful summarization case."},
            ],
            "suggestions": ["Add the required authentication flow."],
        },
    }

    output = render_result(result)

    assert "Feedback & Suggestions" in output
    assert "Execution gap" in output
    assert "The skill did not run." in output
    assert "Add the required authentication flow." in output
    assert "Add a successful summarization case." in output
    assert output.count("Add the required authentication flow.") == 1
    assert output.index("Feedback & Suggestions") < output.index("Artifacts")


def test_detailed_findings_only_suppress_matching_payload_feedback(monkeypatch) -> None:
    from skillevaluator.tier3.harbor import report as harbor_report

    monkeypatch.setattr(
        harbor_report,
        "display_findings_report",
        lambda *_args, **_kwargs: {
            "SHARED_CONCLUSION",
            "SHARED_RECOMMENDATION",
        },
    )
    result = {
        "execution_status": "succeeded",
        "skill_name": "simple",
        "run_dir": "/tmp/run",
        "agents": {
            "codex": {
                "execution_status": "succeeded",
                "with_skill": {"security": 1.0},
                "without_skill": {"security": 1.0},
                "lift": {"overall": {"with_skill": 1.0, "without_skill": 1.0, "delta": 0.0}},
            }
        },
        "tier3_feedback": {
            "conclusions": [
                {"severity": "warn", "message": "SHARED_CONCLUSION"},
                {"severity": "warn", "message": "UNIQUE_CONCLUSION_ONLY"},
            ],
            "recommendations": [
                {"message": "SHARED_RECOMMENDATION"},
                {"message": "UNIQUE_RECOMMENDATION_ONLY"},
            ],
        },
    }
    stream = io.StringIO()

    render_evaluation_result(result, console=Console(file=stream, force_terminal=False, width=180))
    output = stream.getvalue()

    assert output.count("UNIQUE_CONCLUSION_ONLY") == 1
    assert output.count("UNIQUE_RECOMMENDATION_ONLY") == 1
    assert "SHARED_CONCLUSION" not in output
    assert "SHARED_RECOMMENDATION" not in output
    assert output.count("Feedback & Suggestions") == 1


def test_feedback_display_redacts_secrets_controls_and_rich_markup(monkeypatch) -> None:
    secret = "sk-AbCdEf1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    result = {
        "execution_status": "succeeded",
        "agents": {},
        "tier3_feedback": {
            "conclusions": [],
            "recommendations": [
                {
                    "category": "Fix",
                    "message": f"[link=https://evil.example]credential={secret}\x1b]52;c;INJECT\x07[/link]",
                }
            ],
            "suggestions": [],
        },
    }
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=True, color_system="standard", width=180)

    render_evaluation_result(result, console=console)
    output = stream.getvalue()

    assert secret not in output
    assert "<redacted>" in output
    assert "\x1b]52;" not in output
    assert "evil.example" in output
    assert "\x1b]8;" not in output


def test_feedback_overflow_does_not_claim_a_missing_html_report() -> None:
    output = render_result(
        {
            "execution_status": "succeeded",
            "warnings": ["HTML report was not generated"],
            "agents": {},
            "tier3_feedback": {
                "conclusions": [],
                "recommendations": [{"message": f"Suggestion {index}"} for index in range(6)],
            },
        }
    )

    assert "1 more suggestion(s) not shown" in output
    assert "1 more suggestion(s) in the HTML report" not in output


def test_feedback_display_supports_legacy_agent_eval_results() -> None:
    output = render_result(
        {
            "execution_status": "succeeded",
            "agents": {},
            "agent_eval": {
                "conclusions": [],
                "recommendations": [{"message": "Legacy recommendation"}],
            },
        }
    )

    assert "Feedback & Suggestions" in output
    assert "Legacy recommendation" in output


def test_inspect_jobs_requires_existing_retained_directory_and_quotes_path(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs with spaces"
    jobs.mkdir()
    retained = render_result(
        {
            "execution_status": "failed",
            "harbor_jobs_dir": str(jobs),
            "harbor_jobs_retained": True,
            "agents": {},
        }
    )
    deleted = render_result(
        {
            "execution_status": "failed",
            "harbor_jobs_dir": str(tmp_path / "missing"),
            "harbor_jobs_retained": True,
            "agents": {},
        }
    )

    assert "🔍 Inspect jobs" in retained
    assert f"skillevaluator tier3 harbor-view '{jobs}'" in retained
    assert "🔍 Inspect jobs" not in deleted


def test_bar_geometry_clamps_without_changing_numeric_truth() -> None:
    result = {
        "execution_status": "succeeded",
        "metrics": ["security", "accuracy"],
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": 1.5, "accuracy": -0.25},
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "skipped"},
                },
            }
        },
    }

    output = render_result(result)

    assert re.search(r"Security\s+1\.50\s+██████████", output)
    assert re.search(r"Accuracy\s+-0\.25\s+░░░░░░░░░░", output)


def test_result_panel_title_cannot_inject_rich_markup_or_links() -> None:
    result = {
        "execution_status": "succeeded",
        "skill_name": "[link=https://evil.example]skill[/link]",
        "metrics": ["security"],
        "run_config": {
            "agents": {
                "opencode": {
                    "model": "[link=https://evil.example/model]model[/link]",
                    "source": "test",
                }
            }
        },
        "agents": {
            "opencode": {
                "execution_status": "succeeded",
                "with_skill": {"security": 1.0},
                "conditions": {
                    "with_skill": {"execution_status": "succeeded"},
                    "without_skill": {"execution_status": "skipped"},
                },
            }
        },
    }

    stream = io.StringIO()
    console = Console(file=stream, force_terminal=True, color_system="standard", width=180)
    render_evaluation_result(result, console=console)

    assert "evil.example" in stream.getvalue()
    assert "\x1b]8;" not in stream.getvalue()


def test_standalone_result_displays_all_normalized_harbor_links():
    result = {
        "execution_status": "succeeded",
        "harbor_viewer": {
            "jobs": [
                {"url": "https://example.test/a", "analysis_url": "https://example.test/analysis", "name": "[bad]"},
                {"url": "https://example.test/b"},
            ]
        },
    }
    original = deepcopy(result)
    output = render_result(result)
    assert "https://example.test/a" in output
    assert "https://example.test/b" in output
    assert "https://example.test/analysis" in output
    assert "Job 2" in output
    assert result == original
