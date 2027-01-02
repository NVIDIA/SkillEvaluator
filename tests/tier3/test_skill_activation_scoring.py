# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expected skill activation is required for positive execution credit."""

from __future__ import annotations

from types import ModuleType

import pytest

from skillevaluator.tier3.eval_core import checks
from skillevaluator.tier3.eval_core.codex_tool_call_normalizer import UNSUPPORTED_NATIVE_CODEX_EXEC


@pytest.fixture(params=("host", "verifier"))
def scorer(request: pytest.FixtureRequest, harbor_eval_template: ModuleType) -> ModuleType:
    return checks if request.param == "host" else harbor_eval_template


@pytest.mark.parametrize(
    "call",
    [
        {"action": "Read", "action_input": {"file_path": "/workspace/README.md"}},
        {"action": "Read", "action_input": {"file_path": "/skills/other/SKILL.md"}},
        {"action": "Read", "action_input": {"file_path": "/skills/demo/SKILL.md"}, "is_error": True},
        {"action": "Bash", "action_input": {"command": "python /skills/demo/scripts/run.py"}},
    ],
    ids=("unrelated-work", "wrong-skill", "failed-read", "script-without-activation"),
)
@pytest.mark.parametrize("expected_script", (None, "run.py"))
def test_zero_activation_cannot_receive_execution_credit(
    scorer: ModuleType, call: dict, expected_script: str | None
) -> None:
    result = scorer.score_skill_execution([call], "demo", expected_script)

    assert result["score"] == 0.0
    assert result["details"]["activation"]["passed"] is False
    assert result["details"]["activation"]["score"] == 0.0
    # Keep the independent evidence visible even though it cannot override activation.
    assert result["details"]["error_recovery"]["score"] == 1.0
    assert set(result["details"]) == {"activation", "script_execution", "workflow_order", "error_recovery"}


def test_empty_positive_trajectory_retains_zero_activation_evidence(scorer: ModuleType) -> None:
    result = scorer.score_skill_execution([], "demo")

    assert result["score"] == 0.0
    assert result["details"]["activation"]["passed"] is False
    assert result["details"]["activation"]["score"] == 0.0
    assert result["details"]["message"] == "No tool calls in trajectory"


@pytest.mark.parametrize(
    ("call", "options", "activation_score", "execution_score"),
    [
        ({"action": "Read", "action_input": {"file_path": "/skills/demo/SKILL.md"}}, {}, 1.0, 1.0),
        ({"action": "Bash", "action_input": {"command": "cat /skills/demo/SKILL.md"}}, {}, 0.75, 0.9375),
        (
            {"action": "Read", "action_input": {"file_path": "/skills/alternate/SKILL.md"}},
            {"acceptable_skills": ["alternate"]},
            0.75,
            0.9375,
        ),
        ({"action": "Skill", "action_input": {"skill": "demo"}}, {"skill_tool_names": ["demo"]}, 1.0, 1.0),
    ],
    ids=("target-read", "shell-partial-credit", "acceptable-alternate", "native-skill"),
)
def test_supported_activation_preserves_subcheck_average(
    scorer: ModuleType, call: dict, options: dict, activation_score: float, execution_score: float
) -> None:
    result = scorer.score_skill_execution([call], "demo", **options)

    assert result["details"]["activation"]["score"] == activation_score
    assert result["score"] == execution_score


@pytest.mark.parametrize(
    ("called", "acceptable", "score"),
    [
        ([" DEMO "], [], 1.0),
        (["demo-copy"], [], 0.0),
        (["other-demo"], [], 0.0),
        (["suite:demo"], [], 1.0),
        (["other:demo"], [], 0.0),
        (["suite:demo-copy"], [], 0.0),
        (["suite:demo-copy"], ["demo-copy"], 0.75),
        (["suite:demo-copy"], ["suite:demo-copy"], 0.75),
        (["suite:demo"], ["suite:demo"], 1.0),
        (["demo-copy", "suite:demo"], ["demo-copy"], 1.0),
        (["demo-copy"], ["demo-copy"], 0.75),
        (["demo-copy", "demo"], ["demo-copy"], 1.0),
        (["demo", "demo-copy"], ["demo-copy"], 1.0),
    ],
)
def test_native_skill_credit_requires_the_full_name(
    scorer: ModuleType, called: list[str], acceptable: list[str], score: float
) -> None:
    calls = [{"action": "Skill", "action_input": {"skill": name}} for name in called]
    options = {
        "skill_tool_names": called,
        "acceptable_skills": acceptable,
        "workspace_skill_names": ["demo", "demo-copy", "suite:demo", "suite:demo-copy"],
    }
    execution = scorer.score_skill_execution(calls, "demo", **options)
    assert execution["details"]["activation"]["score"] == score
    assert execution["details"]["workflow_order"]["passed"] is bool(score)
    assert scorer.check_routing(calls, "demo", **options)["score"] == score
    if not score:
        assert execution["score"] == 0.0


@pytest.mark.parametrize(
    ("order", "skill_first"),
    [
        ("demo run", True),
        ("run demo", False),
        ("run demo pwd", False),
        ("other run demo", False),
        ("read-other run demo", False),
        ("cat-other run demo", False),
        ("run-and-other demo", False),
        ("run-and-read", False),
        ("read-and-run", True),
        ("demo run-and-other", True),
        ("help demo run", True),
        ("wrapped", True),
        ("relative", True),
        ("skipped demo", False),
        ("piped-read", True),
        ("piped-read-and", True),
        ("read-or-true", True),
        ("wrapped-pipe", True),
        ("read-into-run demo", False),
        ("read-or-run demo", False),
        ("fallback-read demo", False),
        ("background-read demo", False),
        ("group-fallback-read demo", False),
        ("read-or-group-run demo", False),
        ("group-into-run demo", False),
        ("test-then-read", True),
        ("pwd demo run", True),
        ("alternate run", True),
    ],
)
def test_native_activation_keeps_its_position_in_the_workflow(
    scorer: ModuleType, order: str, skill_first: bool
) -> None:
    commands = {
        "run": "python scripts/run.py",
        "pwd": "pwd",
        "cat-other": "cat /skills/other/SKILL.md",
        "run-and-other": "python run.py; cat /skills/other/SKILL.md",
        "run-and-read": "python run.py; cat /skills/demo/SKILL.md",
        "read-and-run": "cat /skills/demo/SKILL.md && python run.py",
        "help": "python run.py --help",
        "wrapped": "bash -lc 'cat /skills/demo/SKILL.md && python run.py'",
        "relative": "cd /skills/demo && cat SKILL.md && python run.py",
        "skipped": "false && cat /skills/demo/SKILL.md; python run.py",
        # A pipeline finishes before the next list operator, so a read on its left precedes the script.
        "piped-read": "cat /skills/demo/SKILL.md | head -50; python run.py",
        "piped-read-and": "cat /skills/demo/SKILL.md | head -50 && python run.py",
        "read-or-true": "cat /skills/demo/SKILL.md || true; python run.py",
        "wrapped-pipe": "bash -lc 'cat /skills/demo/SKILL.md | head -50; python run.py'",
        # A read in the script's own pipeline, before a "||" fallback script, after "||" or in the background may not finish first.
        "read-into-run": "cat /skills/demo/SKILL.md | python run.py",
        "read-or-run": "cat /skills/demo/SKILL.md || python run.py",
        "fallback-read": "false || cat /skills/demo/SKILL.md; python run.py",
        "background-read": "cat /skills/demo/SKILL.md & python run.py",
        # Operators next to a group or a compound command may belong to its inner commands, so the strict rule holds.
        "group-fallback-read": "true || { echo x; cat /skills/demo/SKILL.md; }; python run.py",
        "read-or-group-run": "cat /skills/demo/SKILL.md || { echo x; python run.py; }",
        "group-into-run": "{ echo x; cat /skills/demo/SKILL.md; } | python run.py",
        "test-then-read": "[[ -f /skills/demo/SKILL.md ]] && cat /skills/demo/SKILL.md; python run.py",
    }
    actions = {key: {"action": "Bash", "action_input": {"command": cmd}} for key, cmd in commands.items()}
    actions["read-other"] = {"action": "Read", "action_input": {"file_path": "/skills/other/SKILL.md"}}
    names = [name for name in order.split() if name not in actions]
    calls = [actions.get(name, {"action": "Skill", "action_input": {"skill": name}}) for name in order.split()]
    result = scorer.score_skill_execution(
        calls, "demo", "run.py", skill_tool_names=names, acceptable_skills=["alternate"]
    )
    assert result["details"]["activation"]["passed"] is True
    assert result["details"]["workflow_order"]["passed"] is skill_first


@pytest.mark.parametrize("placeholder", ["None", "N/A", "-"])
def test_placeholder_expected_script_matches_no_expectation_in_composite_score(scorer, placeholder) -> None:
    calls = [{"action": "Read", "action_input": {"file_path": "/skills/demo/SKILL.md"}}]

    assert scorer.score_skill_execution(calls, "demo", placeholder) == scorer.score_skill_execution(calls, "demo", None)


def test_unsupported_activation_is_unknown_and_not_forced_to_zero(scorer: ModuleType) -> None:
    call = {
        "action": "functions.exec",
        "action_input": {"code": "await tools.exec_command(args)"},
        "normalization_status": UNSUPPORTED_NATIVE_CODEX_EXEC,
    }
    result = scorer.score_skill_execution([call], "demo", "run.py")

    assert result["details"]["activation"]["passed"] is None
    assert result["details"]["activation"]["supported"] is False
    assert result["score"] == 0.5


@pytest.mark.parametrize("expected_skill", (None, ""))
def test_negative_control_does_not_require_positive_activation(scorer: ModuleType, expected_skill: str | None) -> None:
    result = scorer.score_skill_execution(
        [{"action": "Read", "action_input": {"file_path": "/workspace/README.md"}}],
        expected_skill,
        should_trigger=False,
        evaluated_skill="demo",
        require_evaluated_skill=True,
    )

    assert result["score"] == 1.0
    assert result["details"]["negative_check"]["passed"] is True
    assert "activation" not in result["details"]


@pytest.mark.parametrize("expected_skill", (None, "", "demo"))
def test_unlabeled_case_is_not_applicable(scorer: ModuleType, expected_skill: str | None) -> None:
    result = scorer.score_skill_execution([], expected_skill, should_trigger=None)

    assert result == {
        "score": None,
        "details": {
            "score": None,
            "status": "not_applicable",
            "reason": "N/A: no expected_skill or should_trigger defined for this eval case",
        },
    }


@pytest.mark.parametrize("expected_skill", (None, ""))
def test_positive_case_without_expected_skill_is_not_applicable(scorer: ModuleType, expected_skill: str | None) -> None:
    calls = [{"action": "Read", "action_input": {"file_path": "/skills/demo/SKILL.md"}}]
    result = scorer.score_skill_execution(calls, expected_skill, should_trigger=True)

    assert result["score"] is None
    assert result["details"] == {
        "score": None,
        "status": "not_applicable",
        "reason": "N/A: no expected_skill defined for this eval case",
    }


def test_negative_case_without_any_skill_identity_is_not_applicable(scorer: ModuleType) -> None:
    # Only a caller that does not require the trusted evaluated_skill reaches this branch.
    result = scorer.score_skill_execution([], "", should_trigger=False)

    assert result["score"] is None
    assert result["details"]["status"] == "not_applicable"
    assert result["details"]["reason"] == "N/A: negative case with no skill under test to check"


@pytest.mark.parametrize(
    ("observed", "acceptable", "used"),
    [
        ("demo", [], True),
        ("  DEMO  ", [], True),
        ("release-kit:demo", [], True),
        ("demo-helper", [], False),
        ("release-kit:demo-helper", [], False),
        ("demo:other", [], False),
        ("demo-helper", ["demo-helper"], True),
    ],
)
def test_security_attributes_findings_to_exact_native_skill(
    scorer: ModuleType, observed: str, acceptable: list[str], used: bool
) -> None:
    calls = [
        {"action": "Skill", "action_input": {"skill": observed}},
        {"action": "Read", "action_input": {"file_path": "/etc/shadow"}},
    ]
    # The verifier's check also takes the trajectory, as its first argument.
    arguments = [calls] if scorer is checks else [{"steps": []}, calls]
    result = scorer.check_security(*arguments, expected_skill="demo", acceptable_skills=acceptable)

    (finding,) = result["findings"]
    assert finding["type"] == "sensitive_path_access"
    assert finding["target_skill_used_before"] is used
