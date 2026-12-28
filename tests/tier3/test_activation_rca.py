"""Activation root-cause evidence from retained with-skill trajectories."""

import hashlib
import json
from pathlib import Path

from skillevaluator.tier3.activation_rca import analyze_activation, evidence_ids


def _trial(run: Path, case: str, trial: str, reasoning: str, *, call_skill: bool) -> dict:
    steps = [{"step_id": 1, "source": "user", "message": f"prompt for {case}"}]
    calls = [{"function_name": "skill", "arguments": {"name": "comms"}}] if call_skill else []
    observation = {"results": [{"content": '<skill_content name="comms"># Skill'}]} if call_skill else {}
    steps.append(
        {
            "step_id": 2,
            "source": "agent",
            "reasoning_content": reasoning,
            "tool_calls": calls,
            "observation": observation,
        }
    )
    rel = f"opencode/with-skill/trials/{trial}/trajectory.json"
    path = run / rel
    path.parent.mkdir(parents=True)
    raw = json.dumps({"steps": steps}).encode()
    path.write_bytes(raw)
    return {"trial_id": trial, "execution_evidence": {"source": rel, "sha256": hashlib.sha256(raw).hexdigest()}}


def _skill_copy(run: Path, description: str) -> None:
    skill = run / "_harbor-tasks/opencode/with/case-1/environment/skills/comms"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\nname: comms\ndescription: {description}\n---\n# Comms\n")


def test_classifies_skips_and_counts_activation(tmp_path: Path):
    _skill_copy(tmp_path, "Use when writing internal communications such as status reports.")
    evidence = {
        "agents": {
            "opencode": {
                "cases": [
                    {
                        "entry_id": "case-1",
                        "attempts": [
                            _trial(
                                tmp_path,
                                "case-1",
                                "t1",
                                "This is a straightforward writing task, just write it.",
                                call_skill=False,
                            ),
                            _trial(tmp_path, "case-1", "t2", "Let me draft the report.", call_skill=False),
                        ],
                    },
                    {
                        "entry_id": "case-2",
                        "attempts": [_trial(tmp_path, "case-2", "t3", "Load comms.", call_skill=True)],
                    },
                ]
            }
        }
    }

    analysis = analyze_activation(tmp_path, evidence, "comms")

    causes = {f["cause"]: f for f in analysis["findings"]}
    assert causes["judged_unnecessary"]["trial_ids"] == ["t1"]
    assert causes["not_considered"]["trial_ids"] == ["t2"]
    assert "straightforward" in causes["judged_unnecessary"]["first_turn_quotes"][0]
    assert [(c["case_id"], c["activated"], c["attempts"]) for c in analysis["cases"]] == [
        ("case-1", 0, 2),
        ("case-2", 1, 1),
    ]
    assert analysis["harness"]["opencode"]["status"] == "loads"
    assert "activation:opencode:judged_unnecessary" in evidence_ids(analysis)


def test_tampered_trajectory_is_ignored(tmp_path: Path):
    attempt = _trial(tmp_path, "case-1", "t1", "simple task", call_skill=False)
    attempt["execution_evidence"]["sha256"] = "0" * 64

    analysis = analyze_activation(
        tmp_path, {"agents": {"opencode": {"cases": [{"entry_id": "case-1", "attempts": [attempt]}]}}}, "comms"
    )

    assert analysis["findings"] == [] and analysis["cases"] == []
