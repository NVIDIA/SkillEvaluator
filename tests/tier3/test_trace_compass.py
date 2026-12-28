import hashlib
import json

import pytest

from skillevaluator.tier3.trace_compass import export_sessions, patterns_from_insights, select_sessions
from skillevaluator.tier3.trace_import import accept_traces, import_traces


def _session(sid, outcome, prompt="Write a 3P update for the Search team."):
    steps = [
        {"step_id": 1, "source": "user", "message": prompt},
        {"step_id": 2, "source": "agent", "message": f"answer {sid}"},
    ]
    return {"session_id": sid, "prompt": prompt + " " + sid, "outcome": outcome, "trajectory": {"steps": steps}}


@pytest.fixture
def export(tmp_path):
    sessions = [_session(f"s{i}", "failure" if i < 4 else "success") for i in range(8)]
    path = tmp_path / "sessions.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in sessions), encoding="utf-8")
    return path


def _patterns(export, patterns):
    return {
        "format": "skillevaluator.compass-patterns",
        "version": 1,
        "export": {"name": export.name, "sha256": hashlib.sha256(export.read_bytes()).hexdigest()},
        "patterns": patterns,
    }


def test_export_sessions_keys_traces_by_session_id(export, tmp_path):
    out = tmp_path / "compass"
    result = export_sessions(export, out)
    assert result["sessions"] == 8
    lines = [json.loads(line) for line in (out / "trajectories.jsonl").read_text().splitlines()]
    assert [line["trajectory_id"] for line in lines] == [f"s{i}" for i in range(8)]
    assert json.loads((out / "labels.json").read_text())["s0"]["evaluator_results"] == {"outcome": "failure"}


def test_patterns_map_only_known_sessions():
    insights = [
        {"name": "n", "description": "d", "severity": "high", "evidence": [{"trace_id": "s1"}, {"trace_id": "x"}]}
    ]
    assert patterns_from_insights(insights, {"s1"})[0]["sessions"] == ["s1"]


def test_select_sessions_takes_pattern_support_plus_controls(export):
    doc = _patterns(
        export,
        [
            {"id": "compass:1", "name": "a", "description": "skill never read", "sessions": ["s0", "s1", "s2", "s3"]},
            {"id": "compass:2", "name": "b", "description": "single", "sessions": ["s5"]},
        ],
    )
    selected, context, summary = select_sessions(doc, export.read_bytes(), per_pattern=2, controls=1)
    assert selected == {"s0", "s1", "s4"}
    assert summary["patterns_used"] == ["compass:1"]
    assert [c["id"] for c in context["s3"]] == ["compass:1"]


def test_select_sessions_spreads_picks_across_prompts(tmp_path):
    sessions = [_session("a1", "failure", "Same prompt."), _session("b1", "failure", "Other prompt.")]
    sessions[0]["prompt"] = sessions[1]["prompt"] = "same"
    sessions.append(_session("c1", "failure", "Third prompt."))
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(s) + "\n" for s in sessions))
    doc = _patterns(path, [{"id": "compass:1", "name": "a", "description": "d", "sessions": ["a1", "b1", "c1"]}])
    selected, _, _ = select_sessions(doc, path.read_bytes(), per_pattern=2, controls=0)
    assert selected == {"a1", "c1"}


def test_select_sessions_rejects_other_export(export):
    doc = _patterns(export, [])
    doc["export"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="different export"):
        select_sessions(doc, export.read_bytes())


def test_import_with_compass_keeps_patterns_as_context_only(export, tmp_path):
    skill = tmp_path / "internal-comms"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: internal-comms\ndescription: Write internal comms.\n---\n# x\n")
    patterns = tmp_path / "patterns.json"
    doc = _patterns(export, [{"id": "compass:1", "name": "a", "description": "d", "sessions": ["s0", "s1"]}])
    patterns.write_text(json.dumps(doc))
    review = tmp_path / "review"
    document = import_traces(skill, export, review, compass_patterns=patterns, controls=1)
    assert len(document["candidates"]) == 3
    assert document["export"]["sha256"] == doc["export"]["sha256"]
    assert document["compass_selection"]["not_selected"] == 5
    flagged = [c for c in document["candidates"] if c["compass_patterns"]]
    assert len(flagged) == 2
    assert all(c["review"]["expected_output"] == "" and c["review"]["decision"] == "pending" for c in flagged)
    data = json.loads((review / "candidates.json").read_text())
    for candidate in data["candidates"]:
        candidate["review"]["decision"] = "accept"
        candidate["review"]["expected_output"] = "A reviewer-written 3P update."
    (review / "candidates.json").write_text(json.dumps(data))
    accept_traces(skill, review)
    evals = json.loads((skill / "evals" / "evals.json").read_text())["evals"]
    assert len(evals) == 3
    assert all("compass" not in json.dumps(e) for e in evals)
    assert {e["trace_source"]["export_sha256"] for e in evals} == {doc["export"]["sha256"]}
