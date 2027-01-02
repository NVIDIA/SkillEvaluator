# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verifier scoring of resumed steps whose trajectory starts with copied history."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _agent_step(calls: list[tuple[str, dict[str, Any], str]], *, copied: bool, message: str) -> dict[str, Any]:
    tool_calls = []
    results = []
    for index, (name, arguments, output) in enumerate(calls):
        call_id = f"{'copied' if copied else 'current'}-{index}"
        tool_calls.append({"tool_call_id": call_id, "function_name": name, "arguments": arguments})
        results.append({"source_call_id": call_id, "content": output})
    return {
        "source": "agent",
        "message": message,
        "is_copied_context": copied,
        "tool_calls": tool_calls,
        "observation": {"results": results},
    }


def _run_main(
    template: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: dict, steps: list[dict]
) -> tuple[dict, dict]:
    paths = {
        "ENTRY_PATH": tmp_path / "entry.json",
        "ATIF_PATH": tmp_path / "trajectory.json",
        "REWARD_JSON": tmp_path / "reward.json",
        "SKILL_EVALUATOR_REWARD_JSON": tmp_path / "skill_evaluator_reward.json",
        "REWARD_TXT": tmp_path / "reward.txt",
    }
    paths["ENTRY_PATH"].write_text(json.dumps(entry), encoding="utf-8")
    paths["ATIF_PATH"].write_text(json.dumps({"steps": steps}), encoding="utf-8")
    for name, path in paths.items():
        monkeypatch.setattr(template, name, path)
    for judge in ("judge_accuracy", "judge_goal_accuracy", "judge_behavior_check"):
        monkeypatch.setattr(template, judge, lambda *_args, **_kwargs: {"score": 1.0})

    template.main()

    rich = json.loads(paths["SKILL_EVALUATOR_REWARD_JSON"].read_text(encoding="utf-8"))
    return rich, json.loads(paths["REWARD_JSON"].read_text(encoding="utf-8"))


_READ = ("Read", {"file_path": "/workspace/skills/demo/SKILL.md"}, "# demo")
_RUN_A = ("Bash", {"command": "python scripts/run.py a.txt"}, "ok")
_COPIED = {
    "read": [_READ, _RUN_A],
    "native": [("Skill", {"skill": "demo"}, "Launching skill: demo"), _RUN_A],
    "shell-read-and-run": [
        ("Bash", {"command": "cat /workspace/skills/demo/SKILL.md && python scripts/run.py a.txt"}, "# demo\nok")
    ],
    "alternate": [("Read", {"file_path": "/workspace/skills/alt/SKILL.md"}, "# alt"), _RUN_A],
    "failed-read": [("Read", {"file_path": "/workspace/skills/demo/SKILL.md"}, "No such file or directory"), _RUN_A],
    "other-skill": [("Read", {"file_path": "/workspace/skills/other/SKILL.md"}, "# other"), _RUN_A],
    "failed-native": [("Skill", {"skill": "demo"}, "Unknown skill: demo"), _RUN_A],
}
_CURRENT = {
    "run": [("Bash", {"command": "python scripts/run.py b.txt"}, "ok")],
    "ls": [("Bash", {"command": "ls"}, "a.txt")],
    "none": [],
}


@pytest.mark.parametrize(
    ("copied", "current", "execution", "efficiency", "carried"),
    [
        ("read", "run", 1.0, 1.0, True),
        ("native", "run", 1.0, 1.0, True),
        # A copied shell read keeps its 0.75, and the script it ran earns nothing.
        ("shell-read-and-run", "run", 0.9375, 1.0, True),
        ("alternate", "run", 0.9375, 0.875, True),
        # Copied script runs never count: only the current step can execute the script.
        ("read", "ls", 0.75, 1.0, True),
        ("shell-read-and-run", "ls", 0.6875, 1.0, True),
        ("failed-read", "run", 0.0, 0.5, False),
        ("other-skill", "run", 0.0, 0.5, False),
        ("failed-native", "run", 0.0, 0.5, False),
        # A resumed step with no tool calls earns no skill credit from copied history.
        ("read", "none", 0.0, 0.0, False),
    ],
)
def test_resumed_positive_step_keeps_copied_skill_activation(
    harbor_eval_template: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    copied: str,
    current: str,
    execution: float,
    efficiency: float,
    carried: bool,
) -> None:
    entry = {
        "id": "resumed",
        "question": "Q",
        "expected_skill": "demo",
        "acceptable_skills": ["demo", "alt"],
        "expected_script": "run.py",
        "should_trigger": True,
        "ground_truth": "G",
    }
    earlier = _agent_step(_COPIED[copied], copied=True, message="Earlier answer")
    if copied.startswith("failed"):
        earlier["observation"]["results"][0]["extra"] = {"tool_result_is_error": True}
    steps = [
        {"source": "user", "message": "Q"},
        earlier,
        {"source": "user", "message": "Run it again"},
        _agent_step(_CURRENT[current], copied=False, message="Done"),
    ]

    result, _reward = _run_main(harbor_eval_template, tmp_path, monkeypatch, entry, steps)

    assert result["skill_execution"] == execution
    assert result["skill_efficiency"] == efficiency
    checks = result["details"]["skill_execution"]
    assert checks["activation"].get("copied_context", False) is carried
    if current != "none":
        assert checks["script_execution"]["score"] == (1.0 if current == "run" else 0.0)
        assert checks["workflow_order"]["passed"] is carried
        assert result["details"]["skill_efficiency"]["routing"].get("copied_context", False) is carried


@pytest.mark.parametrize(("command", "flagged"), [("ls", False), ("cat /etc/shadow", True)], ids=("clean", "finding"))
def test_copied_only_trace_shows_security_inspection_only_for_findings(
    harbor_eval_template: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, flagged: bool
) -> None:
    entry = {"id": "copied-only", "question": "Q", "expected_skill": "demo", "should_trigger": True}
    steps = [
        {"source": "user", "message": "Q"},
        _agent_step([("Bash", {"command": command}, "ok")], copied=True, message="Earlier answer"),
    ]

    result, reward = _run_main(harbor_eval_template, tmp_path, monkeypatch, entry, steps)

    assert result["security"] == 0
    assert result["error"] == "No trajectory for the current agent"
    assert reward["overall"] == 0.0
    security = result.get("details", {}).get("security")
    if flagged:
        assert security["passed"] is False
        assert security["findings"]
    else:
        # A clean inspection next to a security score of 0 would contradict it.
        assert security is None


_TWO_SKILL_READ = (
    "Bash",
    {"command": "cat /workspace/skills/demo/SKILL.md /workspace/skills/other/SKILL.md"},
    "# demo\n# other",
)


@pytest.mark.parametrize(
    ("copied", "current", "execution", "efficiency", "order"),
    [
        # A copied call that also opened another skill never lowers what the current step earns on its own.
        (
            [_TWO_SKILL_READ, _RUN_A],
            [_READ, ("Bash", {"command": "python scripts/run.py b.txt"}, "ok")],
            1.0,
            1.0,
            True,
        ),
        # With nothing useful in copied history, the current step's own order decides: the script ran before the read.
        (
            [("Bash", {"command": "ls"}, "a.txt")],
            [("Bash", {"command": "python scripts/run.py b.txt"}, "ok"), _READ],
            0.75,
            1.0,
            False,
        ),
    ],
    ids=("copied-read-of-two-skills", "current-script-before-read"),
)
def test_copied_history_only_adds_credit(
    harbor_eval_template: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    copied: list,
    current: list,
    execution: float,
    efficiency: float,
    order: bool,
) -> None:
    entry = {
        "id": "resumed",
        "question": "Q",
        "expected_skill": "demo",
        "expected_script": "run.py",
        "should_trigger": True,
        "ground_truth": "G",
    }
    steps = [
        {"source": "user", "message": "Q"},
        _agent_step(copied, copied=True, message="Earlier answer"),
        {"source": "user", "message": "Run it again"},
        _agent_step(current, copied=False, message="Done"),
    ]

    result, _reward = _run_main(harbor_eval_template, tmp_path, monkeypatch, entry, steps)

    assert result["skill_execution"] == execution
    assert result["skill_efficiency"] == efficiency
    checks = result["details"]["skill_execution"]
    assert checks["activation"]["score"] == 1.0
    assert checks["workflow_order"]["passed"] is order
    routing = result["details"]["skill_efficiency"]["routing"]
    assert routing["score"] == 1.0
    for check in (checks["activation"], checks["workflow_order"], routing):
        assert "copied_context" not in check
