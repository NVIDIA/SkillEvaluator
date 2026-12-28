# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compass evidence mapping; the Compass model call itself is an integration check."""

import json

import pytest
from test_improve import workspace  # noqa: F401

from skillevaluator.tier3 import compass
from skillevaluator.tier3.improve import _evidence_ids, discovery_packet, prepare_improvement, unseen_evidence_ids


def _compass(run, attempts):
    return {
        "run_dir": str(run),
        "patterns": compass.patterns_from_insights(
            [
                {
                    "name": "Shared cause",
                    "description": "Agents call a missing tool",
                    "severity": "high",
                    "evidence": [{"trace_id": t} for t in attempts],
                }
            ],
            set(attempts) - {"agent/with-skill/unknown/x"},
        ),
    }


def test_insight_evidence_maps_back_to_attempts():
    patterns = compass.patterns_from_insights(
        [
            {
                "name": "n",
                "description": "d",
                "evidence": [{"trace_id": "a/with-skill/case-1/t1"}, {"trace_id": "foreign"}],
            }
        ],
        {"a/with-skill/case-1/t1"},
    )
    assert patterns == [
        {
            "id": "compass:1",
            "name": "n",
            "description": "d",
            "severity": None,
            "attempts": [{"agent": "a", "arm": "with-skill", "entry_id": "case-1", "trial_id": "t1"}],
        }
    ]


def test_only_failed_with_skill_discovery_attempts_make_a_pattern_citable(tmp_path, workspace):  # noqa: F811
    _, run, signals = workspace
    signals["run_dir"] = str(run)
    packet = discovery_packet(signals)
    supported = _compass(run, ["agent/with-skill/discovery/trial", "agent/without-skill/discovery/b"])
    kept, _ = compass.citable_patterns(supported, packet)
    assert [p["supporting_cases"] for p in kept] == [["discovery"]] and kept[0]["without_skill_attempts"] == 1
    baseline_only = _compass(run, ["agent/without-skill/discovery/a", "agent/without-skill/discovery/b"])
    assert compass.citable_patterns(baseline_only, packet)[0] == []
    holdout = _compass(run, ["agent/with-skill/SECRET/h1", "agent/with-skill/SECRET/h2"])
    assert compass.citable_patterns(holdout, packet)[1][0]["reason"].startswith("no failed")
    with pytest.raises(ValueError, match="different run"):
        compass.citable_patterns({**supported, "run_dir": str(tmp_path)}, packet)


def test_improver_can_cite_compass_pattern_only_when_supplied(tmp_path, workspace):  # noqa: F811
    skill, run, signals = workspace
    signals["run_dir"] = str(run.resolve())
    patterns = tmp_path / "patterns.json"
    patterns.write_text(json.dumps(_compass(run, ["agent/with-skill/discovery/trial", "agent/with-skill/unknown/x"])))
    exported = prepare_improvement(skill, run, tmp_path / "export", compass_patterns_path=patterns)
    assert exported["compass_patterns"] == ["compass:1"]
    assert "compass_patterns[] are recurring" in (tmp_path / "export" / "instructions.md").read_text()
    evidence = json.loads((tmp_path / "export" / "evidence.json").read_text())["evaluation"]
    assert "compass:1" in _evidence_ids(evidence)
    proposal = tmp_path / "proposal.json"
    proposal.write_text(
        json.dumps(
            {
                "source_digest": exported["source_digest"],
                "edits": [
                    {
                        "path": "SKILL.md",
                        "old_text": "broken",
                        "new_text": "correct",
                        "reason": "Shared cause confirmed in source",
                        "evidence_ids": ["compass:1"],
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError):
        prepare_improvement(skill, run, tmp_path / "plain", mode="deterministic", edits_path=proposal)
    result = prepare_improvement(
        skill, run, tmp_path / "with", mode="deterministic", edits_path=proposal, compass_patterns_path=patterns
    )
    assert result["status"] == "candidate_created"


def test_pattern_seen_only_in_never_loaded_attempts_limits_edits_to_frontmatter():
    attempts = [
        {"trial_id": "a", "findings": [{"id": "f1"}], "skill_activation": {"status": "never_activated"}},
        {"trial_id": "b", "findings": [{"id": "f2"}], "skill_activation": {"status": "activated"}},
    ]
    packet = {
        "agents": {"agent": {"cases": [{"entry_id": "c", "attempts": attempts}]}},
        "compass_patterns": [
            {
                "id": f"compass:{n}",
                "supporting_attempts": [{"agent": "agent", "entry_id": "c", "trial_id": t} for t in ids],
            }
            for n, ids in ((1, ["a"]), (2, ["a", "b"]))
        ],
    }
    assert unseen_evidence_ids(packet) == {"f1", "compass:1"}


def test_export_labels_arms_and_skips_reserved_cases(tmp_path, monkeypatch):
    run = tmp_path / "run"
    for arm, entry, score in [("with-skill", "c1", 0.0), ("without-skill", "c1", 1.0), ("with-skill", "hold", 0.0)]:
        trial = run / "opencode" / arm / "trials" / f"{entry}-t"
        trial.mkdir(parents=True)
        (trial / "reward.json").write_text(json.dumps({"entry_id": entry, "trial_id": "t", "score": score}))
        (trial / "trajectory.json").write_text(json.dumps({"schema_version": "ATIF-v1.6", "steps": []}))
    monkeypatch.setattr(compass, "_discovery_entries", lambda _: {"c1"})
    assert compass.export_traces(run, tmp_path / "out")["traces"] == 2
    labels = json.loads((tmp_path / "out" / "labels.json").read_text())
    assert set(labels) == {"opencode/with-skill/c1/t", "opencode/without-skill/c1/t"}
    assert labels["opencode/without-skill/c1/t"]["case_id"] == "c1 (without-skill)"
    lines = (tmp_path / "out" / "trajectories.jsonl").read_text().splitlines()
    assert [json.loads(line)["trajectory_id"] for line in lines] == sorted(labels)


@pytest.fixture
def provider(monkeypatch):
    for name in ("COMPASS_API_KEY", "COMPASS_API_BASE", "COMPASS_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://gateway.example.test/v1")
    monkeypatch.setenv("SKILL_EVAL_LLM_API_KEY", "provider-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "vendor/judge")


def test_compass_uses_the_configured_provider(provider):
    env = compass.compass_environment()
    assert env["COMPASS_API_KEY"] == "provider-key"
    assert env["COMPASS_API_BASE"] == "https://gateway.example.test/v1"
    assert env["COMPASS_MODEL"] == "openai/vendor/judge"
    assert compass.compass_environment(provider_model="vendor/editor")["COMPASS_MODEL"] == "openai/vendor/editor"


def test_provider_key_is_not_sent_to_a_separate_compass_endpoint(provider, monkeypatch):
    assert "COMPASS_API_KEY" not in compass.compass_environment(api_base="https://other.example.test/v1")
    monkeypatch.setenv("COMPASS_API_BASE", "https://other.example.test/v1")
    assert "COMPASS_API_KEY" not in compass.compass_environment()
