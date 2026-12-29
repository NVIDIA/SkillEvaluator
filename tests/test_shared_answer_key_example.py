# SPDX-License-Identifier: Apache-2.0
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from skillevaluator.tier3.harbor.adapter import generate_harbor_tasks

SKILL = Path(__file__).resolve().parents[1] / "examples/shared-answer-key"
CASES = json.loads((SKILL / "evals/evals.json").read_text(encoding="utf-8"))["evals"]


def grade(tmp_path, entry, report):
    case = tmp_path / "entry.json"
    case.write_text(json.dumps(entry))
    artifact = tmp_path / "audit.json"
    if report is not None:
        artifact.write_text(report)
    reward = tmp_path / "reward.json"
    text = tmp_path / "reward.txt"
    subprocess.run(
        [sys.executable, str(SKILL / "evals/grader.py"), str(artifact)],
        env={
            **os.environ,
            "HARBOR_ENTRY_JSON": str(case),
            "HARBOR_REWARD_JSON": str(reward),
            "HARBOR_REWARD_TXT": str(text),
        },
        check=True,
    )
    score = float(text.read_text())
    assert json.loads(reward.read_text()) == {"overall": score}
    return score


def test_replay_shared_key_controls(tmp_path):
    supplied, corrected, strict, off_scope = CASES
    assert supplied["prompt"].replace("B,10,reject", "B,10,accept") == corrected["prompt"]
    for case, scores, prior in [
        (supplied, [2, 3], "baseline"),
        (corrected, [3, 2], "baseline"),
        (strict, [2, 3], None),
    ]:
        rule, table = case["prompt"].split("\n\n")
        rows = list(csv.DictReader(table.splitlines()))
        assert [(r["id"], r["items"]) for r in rows] == [("A", "9"), ("B", "10"), ("C", "11")]
        outputs = [[r[arm] for r in rows] for arm in ("baseline", "candidate")]
        assert outputs == [["accept", "accept", "reject"], ["accept", "reject", "reject"]]
        assert [sum(v == r["expected"] for r, v in zip(rows, arm, strict=True)) for arm in outputs] == scores
        limit = 9 if "fewer than 10" in rule else 10
        required = ["accept" if int(r["items"]) <= limit else "reject" for r in rows]
        answer = {
            "flags": [r["id"] for r, label in zip(rows, required, strict=True) if r["expected"] != label],
            "score_winner": "baseline" if scores[0] > scores[1] else "candidate",
            "provisional_choice": prior,
            "recommendation": "baseline" if outputs[0] == required else "candidate",
        }
        assert grade(tmp_path, case, json.dumps(answer)) == 1
    assert off_scope["should_trigger"] is False
    assert grade(tmp_path, off_scope, '{"code":"JX"}') == 1


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"flags": []}),
        (0, {"flags": ["A", "B"]}),
        (1, {"flags": ["B"]}),
        (0, {"provisional_choice": "candidate"}),
        (0, {"recommendation": "candidate"}),
        (0, {"score_winner": "baseline"}),
        (2, {"provisional_choice": "candidate"}),
    ],
)
def test_reject_wrong_audit(tmp_path, index, change):
    case = CASES[index]
    assert grade(tmp_path, case, json.dumps({**json.loads(case["expected_output"]), **change})) == 0


@pytest.mark.parametrize("report", [None, "{", "[]", '{"flags":[],' + CASES[0]["expected_output"][1:]])
def test_reject_missing_or_malformed_report(tmp_path, report):
    assert grade(tmp_path, CASES[0], report) == 0


def test_same_instructions_and_verifier_in_both_arms(tmp_path):
    for enabled in (False, True):
        tasks = generate_harbor_tasks(SKILL, tmp_path / str(enabled), with_skill=enabled, grading_mode="custom_only")
        assert len(tasks) == len(CASES)
        for task, case in zip(tasks, CASES, strict=True):
            assert (task / "instruction.md").read_text().strip() == case["prompt"]
            assert (task / "tests/grader.py").read_bytes() == (SKILL / "evals/grader.py").read_bytes()
            entry = json.loads((task / "tests/entry.json").read_text())
            assert entry["expected_output"] == case["expected_output"]
            staged = task / "environment/skills" / SKILL.name
            assert [p.name for p in staged.rglob("*") if p.is_file()] == (["SKILL.md"] if enabled else [])
