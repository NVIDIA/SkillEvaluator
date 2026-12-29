# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import re
import shutil
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillevaluator.evaluation.results import DatasetGenerationError
from skillevaluator.tier3 import generate_dataset
from skillevaluator.tier3.generate_dataset import (
    _discover_trajectories,
    _extract_eval_hints,
    _generate_full,
    _run_agent_collect_trajectories,
    _to_agentskills_dataset,
)


def test_discover_trajectories_uses_env_results_root(tmp_path, monkeypatch):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    results_root = tmp_path / "external-results"
    skill_results = results_root / "my-skill"
    run_id = "20260709_120000"
    run_dir = skill_results / run_id
    trial = run_dir / "claude-code" / "with-skill" / "trials" / "case-001"
    trial.mkdir(parents=True)
    trajectory = {"steps": [{"type": "assistant", "content": "done"}]}
    trial.joinpath("trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (skill_results / "latest").symlink_to(run_id)

    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(results_root))

    assert _discover_trajectories(skill) == {"case-001": trajectory}


def test_discover_trajectories_opencode_txt_fallback(tmp_path):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    results_root = tmp_path / "results"
    skill_results = results_root / "my-skill"
    run_id = "20260709_120000"
    run_dir = skill_results / run_id
    trial = run_dir / "opencode" / "with-skill" / "trials" / "case-001"
    trial.mkdir(parents=True)
    (trial / "opencode.txt").write_text(
        '{"type":"tool_use","part":{"type":"tool","tool":"bash","callID":"c1",'
        '"state":{"status":"completed","input":{"command":"echo hi"},"output":"hi"}}}\n',
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (skill_results / "latest").symlink_to(run_id)

    trajectories = _discover_trajectories(skill, results_dir=results_root)
    assert "case-001" in trajectories
    assert trajectories["case-001"].get("steps")


def test_discover_trajectories_finds_hermes_only_run(tmp_path):
    skill = tmp_path / "demo"
    skill.mkdir()
    results_root = tmp_path / "results"
    skill_results = results_root / "demo"
    run_id = "20260709_120000"
    run_dir = skill_results / run_id
    trial = run_dir / "hermes" / "with-skill" / "trials" / "lookup-positive"
    trial.mkdir(parents=True)
    trajectory = {"steps": [{"tool_calls": [{"tool": "Read"}]}]}
    (trial / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (skill_results / "latest").symlink_to(run_id)

    found = _discover_trajectories(skill, results_dir=results_root)

    assert found == {"lookup-positive": trajectory}


def test_discover_trajectories_opencode_maps_harbor_folder_via_result_metadata(tmp_path):
    skill = tmp_path / "demo"
    skill.mkdir()
    results_root = tmp_path / "results"
    run_id = "20260709_120000"
    run_dir = results_root / "demo" / run_id
    trial_folder = "case-001__LRZctSP"
    trial = run_dir / "opencode" / "with-skill" / "trials" / trial_folder
    trial.mkdir(parents=True)
    trajectory = {"steps": [{"tool_calls": [{"tool": "Read"}]}]}
    trial.joinpath("trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    trial.joinpath("result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_folder,
                "config": {"task": {"path": "tasks/case-001"}},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (results_root / "demo" / "latest").symlink_to(run_id)

    found = _discover_trajectories(skill, results_dir=results_root)
    assert list(found) == ["case-001"]
    assert found["case-001"] == trajectory


def test_discover_trajectories_maps_harbor_trial_folder_to_case_id(tmp_path, monkeypatch):
    """Harbor persists trials as ``{case_id}__{suffix}``; refine looks up by case id."""
    skill = tmp_path / "demo"
    skill.mkdir()
    results_root = tmp_path / "results"
    run_id = "20260709_120000"
    run_dir = results_root / "demo" / run_id
    trial = run_dir / "claude-code" / "with-skill" / "trials" / "demo-001__Lmi47iy"
    trial.mkdir(parents=True)
    trajectory = {"steps": [{"tool_calls": [{"tool": "Read"}]}]}
    trial.joinpath("trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    trial.joinpath("result.json").write_text(
        json.dumps(
            {
                "trial_name": "demo-001__Lmi47iy",
                "config": {"task": {"path": "tasks/demo-001"}},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (results_root / "demo" / "latest").symlink_to(run_id)

    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(results_root))

    found = _discover_trajectories(skill)
    assert "demo-001" in found
    assert "demo-001__Lmi47iy" not in found
    assert found["demo-001"] == trajectory


def _write_results_trial(
    tmp_path: Path,
    *,
    skill_name: str,
    trial_folder: str,
    trajectory: dict[str, object],
    reward: dict[str, object] | None = None,
) -> Path:
    skill = tmp_path / skill_name
    skill.mkdir(exist_ok=True)
    results_root = tmp_path / "results"
    run_id = "20260709_120000"
    run_dir = results_root / skill_name / run_id
    trial = run_dir / "claude-code" / "with-skill" / "trials" / trial_folder
    trial.mkdir(parents=True)
    trial.joinpath("trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    if reward is not None:
        trial.joinpath("reward.json").write_text(json.dumps(reward), encoding="utf-8")
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (results_root / skill_name / "latest").symlink_to(run_id)
    return skill


def test_discover_trajectories_prefers_reward_entry_id_over_folder_prefix(tmp_path, monkeypatch):
    """Stop-on-pass folders must not collapse to the job prefix when entry_id is present."""
    trajectory = {"steps": [{"tool_calls": [{"tool": "Read"}]}]}
    skill = _write_results_trial(
        tmp_path,
        skill_name="demo",
        trial_folder="harbor-job__demo-001__Lmi47iy",
        trajectory=trajectory,
        reward={"entry_id": "demo-001", "overall": 1.0},
    )
    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(tmp_path / "results"))

    found = _discover_trajectories(skill)
    assert list(found) == ["demo-001"]
    assert found["demo-001"] == trajectory


def test_discover_trajectories_keeps_distinct_case_ids_with_double_underscore(tmp_path, monkeypatch):
    """Case ids containing ``__`` must not collapse to a shared prefix without metadata."""
    trajectory_a = {"steps": [{"message": "a"}]}
    trajectory_b = {"steps": [{"message": "b"}]}
    skill = tmp_path / "demo"
    skill.mkdir()
    results_root = tmp_path / "results"
    run_id = "20260709_120000"
    run_dir = results_root / "demo" / run_id
    trials_dir = run_dir / "claude-code" / "with-skill" / "trials"
    for folder, traj, entry_id in (
        ("case__one", trajectory_a, "case__one"),
        ("case__two", trajectory_b, "case__two"),
    ):
        trial = trials_dir / folder
        trial.mkdir(parents=True)
        trial.joinpath("trajectory.json").write_text(json.dumps(traj), encoding="utf-8")
        trial.joinpath("reward.json").write_text(json.dumps({"entry_id": entry_id}), encoding="utf-8")
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (results_root / "demo" / "latest").symlink_to(run_id)
    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(results_root))

    found = _discover_trajectories(skill)
    assert set(found) == {"case__one", "case__two"}
    assert found["case__one"] == trajectory_a
    assert found["case__two"] == trajectory_b


def test_discover_trajectories_ambiguous_folder_without_reward_uses_full_name(tmp_path, monkeypatch):
    """Without reward metadata, ambiguous ``__`` folders keep the full directory name."""
    trajectory = {"steps": [{"tool_calls": []}]}
    skill = _write_results_trial(
        tmp_path,
        skill_name="demo",
        trial_folder="case__one",
        trajectory=trajectory,
    )
    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(tmp_path / "results"))

    found = _discover_trajectories(skill)
    assert list(found) == ["case__one"]


def test_discover_trajectories_preserves_versioned_case_id_without_reward(tmp_path, monkeypatch):
    """IDs like ``case__v2`` must not be truncated when only the folder name is present."""
    trajectory = {"steps": [{"tool_calls": []}]}
    skill = _write_results_trial(
        tmp_path,
        skill_name="demo",
        trial_folder="case__v2",
        trajectory=trajectory,
    )
    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(tmp_path / "results"))

    found = _discover_trajectories(skill)
    assert list(found) == ["case__v2"]


def test_discover_trajectories_resolves_shortuuid_folder_from_result_json(tmp_path, monkeypatch):
    """All-letter Harbor tails resolve via result.json task metadata, not suffix guessing."""
    trajectory = {"steps": [{"tool_calls": []}]}
    skill = tmp_path / "demo"
    skill.mkdir()
    results_root = tmp_path / "results"
    run_id = "20260709_120000"
    run_dir = results_root / "demo" / run_id
    trial_folder = "case-001__LRZctSP"
    trial = run_dir / "claude-code" / "with-skill" / "trials" / trial_folder
    trial.mkdir(parents=True)
    trial.joinpath("trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    trial.joinpath("result.json").write_text(
        json.dumps(
            {
                "trial_name": trial_folder,
                "config": {"task": {"path": "tasks/case-001"}},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (results_root / "demo" / "latest").symlink_to(run_id)
    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(results_root))

    found = _discover_trajectories(skill)
    assert list(found) == ["case-001"]


def test_discover_trajectories_results_dir_overrides_env(tmp_path, monkeypatch):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    env_root = tmp_path / "env-results"
    cli_root = tmp_path / "cli-results"
    skill_results = cli_root / "my-skill"
    run_id = "20260709_120000"
    run_dir = skill_results / run_id
    trial = run_dir / "claude-code" / "with-skill" / "trials" / "case-001"
    trial.mkdir(parents=True)
    trajectory = {"steps": [{"type": "assistant", "content": "done"}]}
    trial.joinpath("trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "result.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (skill_results / "latest").symlink_to(run_id)

    monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(env_root))

    assert _discover_trajectories(skill, results_dir=cli_root) == {"case-001": trajectory}


def test_to_agentskills_dataset_preserves_aces_metadata():
    dataset = _to_agentskills_dataset(
        "my-skill",
        [
            {
                "id": "case-001",
                "question": "Use my-skill.",
                "ground_truth": "The agent uses the skill.",
                "expected_behavior": ["The agent reads SKILL.md."],
                "expected_skill": "my-skill",
                "expected_script": "main.py",
            }
        ],
    )

    assert dataset["skill_name"] == "my-skill"
    assert dataset["evals"][0]["prompt"] == "Use my-skill."
    assert dataset["evals"][0]["expected_output"] == "The agent uses the skill."
    assert dataset["evals"][0]["assertions"] == ["The agent reads SKILL.md."]
    assert dataset["evals"][0]["expected_skill"] == "my-skill"
    assert dataset["evals"][0]["expected_script"] == "main.py"


@pytest.fixture
def clean_import_path(monkeypatch):
    # An earlier generator call must not mask a change to the import path.
    package_dir = str(Path(generate_dataset.__file__).resolve().parents[1])
    paths = [entry for entry in sys.path if entry != package_dir]
    monkeypatch.setattr(sys, "path", paths.copy())
    return paths


def test_dry_run_plain_refine_uses_generated_cases_without_a_trajectory(tmp_path, clean_import_path):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    result = generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm", "--dry-run", "--refine"])

    assert sys.path == clean_import_path
    assert result.status == "preview"
    assert result.cases_count == 1
    assert not (skill / "evals" / "evals.json").exists()


def test_plain_refine_keeps_generated_cases_when_collection_is_unavailable(tmp_path, monkeypatch):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(generate_dataset, "_discover_trajectories", lambda *_args, **_kwargs: ({}, {}))
    monkeypatch.setattr(generate_dataset, "_run_agent_collect_trajectories", lambda *_args, **_kwargs: ({}, {}))

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm", "--refine"])

    assert result.status == "created"
    assert result.cases_count == 1
    assert result.dataset["evals"][0]["expected_output"] == "A correct, complete result for: does useful work"


def test_main_invalid_skill_raises_domain_error_without_printing(tmp_path, capsys):
    from skillevaluator.evaluation import DatasetGenerationError

    with pytest.raises(DatasetGenerationError, match=rf"{re.escape(str(tmp_path))} does not contain a SKILL\.md"):
        generate_dataset.main([str(tmp_path)])

    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(("extra_args", "expected_cases"), [([], 1), (["--full"], 3)])
def test_main_reports_created_dataset_with_written_payload(tmp_path, extra_args, expected_cases):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm", *extra_args])

    assert result.status == "created"
    assert result.path == skill / "evals" / "evals.json"
    assert result.cases_count == expected_cases
    assert result.dataset == json.loads(result.path.read_text(encoding="utf-8"))


def test_main_full_with_author_negative_writes_four_cases(tmp_path):
    skill = tmp_path / "my-skill"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (evals / "EVAL.md").write_text("## Negative Cases\n- What is the capital of Peru?\n", encoding="utf-8")
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm", "--full"])

    assert result.cases_count == 4
    assert any(case["id"].endswith("-neg-001") for case in result.dataset["evals"])


@pytest.mark.parametrize(
    ("heading", "section"),
    [
        ("## Questions", "questions"),
        ("## Prompts", "questions"),
        ("## Prompt notes", "notes"),
        ("## Notes on prompts", "notes"),
        ("## Questions about release notes", "questions"),
        ("## Prompt notes:", "notes"),
        ("## Prompt notes ##", "notes"),
        ("## Sign-in prompt notes", "notes"),
        ("## Notes on behaviours", "notes"),
        ("## Notes on negative cases", "notes"),
        ("## Questions from the release notes", "questions"),
        ("## Questions: release notes", "questions"),
        ("## Prompts to summarize meeting notes", "questions"),
        ("## Scenarios - release notes", "questions"),
        ("## Prompt keynote", "questions"),
        ("## Scenario footnotes", "questions"),
        ("## Questions and notes", "questions"),
        ("## Questions & notes", "questions"),
        ("## Notes and questions", "questions"),
        ("## Scenario notes", "notes"),
        ("## Questions about prompt notes", "questions"),
        ("## Behaviors for scenario notes", "questions"),
        ("## Scenario notes and questions", "questions"),
        ("## Notes: questions to ask", "questions"),
        ("## Prompt notes: tone and length", "notes"),
        ("## Scenario notes: read first", "notes"),
        ("## Prompt notes and caveats", "notes"),
        ("## Prompt notes / questions", "questions"),
        ("## Notes \u2013 questions to ask", "questions"),
        ("## Notes + questions", "questions"),
        ("## Prompt notes: questionnaire design", "notes"),
        ("## Prompt notes: avoid negative wording", "notes"),
        ("## Notes: sample prompts", "notes"),
        ("## Notes and example scenarios", "notes"),
        ("## Notes / **Questions**", "questions"),
        ("## Notes & **Behaviors**", "behaviors"),
        ("## Notes and **Negative Cases**", "negatives"),
        ("## _Notes_ and `questions`", "questions"),
        ("## Notes: counter_example formatting", "notes"),
        ("## Notes: `counter_example` formatting", "notes"),
        ("## Behaviors", "behaviors"),
        ("## Behaviours", "behaviors"),
        ("## Negative Cases", "negatives"),
        ("## Edge Cases", "notes"),
    ],
)
def test_eval_heading_selects_section(heading, section):
    hints = _extract_eval_hints(f"{heading}\n- A line.\n")

    assert hints[section] == ["A line."]


def test_notes_heading_after_questions_starts_a_notes_section():
    hints = _extract_eval_hints("## Questions\n- What changed?\n\n## Prompt notes\n- Keep answers short.\n")

    assert hints["questions"] == ["What changed?"]
    assert hints["notes"] == ["Keep answers short."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("## Questions\n- How many words are in\n  this line?\n", {"questions": ["How many words are in this line?"]}),
        ("## Behaviors\n* Reports\n\tone\n\tnumber.\n", {"behaviors": ["Reports one number."]}),
        ("## Questions\nWhat changed?\nHow many words?\n", {"questions": ["What changed?", "How many words?"]}),
        ("## Questions\n- What changed?\n\n  How many words?\n", {"questions": ["What changed?", "How many words?"]}),
        ("## Questions\n- What changed?\n  - How many words?\n", {"questions": ["What changed?", "How many words?"]}),
        ("## Questions\n- What is\n  #1?\n  ### Tips\n  How many?\n", {"questions": ["What is #1?", "How many?"]}),
        ("## Questions\n- What?\n## Behaviors\n  Counts.\n", {"questions": ["What?"], "behaviors": ["Counts."]}),
        ("## Questions\n<!-- One prompt per bullet. -->\n- What changed?\n", {"questions": ["What changed?"]}),
        ("<!--\n## Questions\n- An example?\n-->\n## Questions\n- What? <!-- tip -->\n", {"questions": ["What?"]}),
        (
            "## Questions\n- Scenarios:\n  1. Count words.\n  2) Count lines.\n  + Count bytes.\n  10. Count pages.\n",
            {"questions": ["Scenarios:", "1. Count words.", "2) Count lines.", "+ Count bytes.", "10. Count pages."]},
        ),
        ("## Notes\nKeep answers\n  short.\n", {"notes": ["Keep answers short."]}),
        (
            "## Behaviors\n- No <!-- marks\n## Questions\n- What?\n",
            {"behaviors": ["No <!-- marks"], "questions": ["What?"]},
        ),
        (
            "## Questions\n- Remove every <!-- marker.\n- Draw it: parse --> count.\n## Behaviors\n- Lists them.\n",
            {"questions": ["Remove every <!-- marker.", "Draw it: parse --> count."], "behaviors": ["Lists them."]},
        ),
        (
            "## Questions\n- Q1\n```html\n<!-- open\n```\n## Behaviors\n- B1\n<!-- real -->\n",
            {"questions": ["Q1", "```html", "<!-- open", "```"], "behaviors": ["B1"]},
        ),
        ("## Questions\n  What changed?\n  How many words?\n", {"questions": ["What changed?", "How many words?"]}),
        ("## Questions\n    - Two\n\twords?\n", {"questions": ["Two words?"]}),
        (
            "## Questions\n- <!-- add\n  one -->\n- What? <!-- a\n  b -->\n## Behaviors\n* <!-- add -->\n1. <!-- todo -->\n"
            "- Counts\n  <!-- c -->\n  every\n  <!-- d --> <!-- e -->\n  word.\n",
            {"questions": ["What?"], "behaviors": ["Counts every word."]},
        ),
        ("## Questions\n- A\n  <!--t--> b\n<!--n-->\xa0C\n  - D\n  <!--u--> E", {"questions": ["A b", "C", "D", "E"]}),
        (
            "## Questions\n- Between version 2 and version\n  3.\n## Behaviors\n- At least\n  10.\n42.\n",
            {"questions": ["Between version 2 and version 3."], "behaviors": ["At least 10.", "42."]},
        ),
        ("## Questions\n- Why?\n  1. <!-- todo -->\n-\t<!-- a --> <!-- b -->\n", {"questions": ["Why?"]}),
        (
            "## Questions\n```\n<!-- start\n```\n## Behaviors\n- Closed with `-->` here.\n- Ends -->\n",
            {"questions": ["```", "<!-- start", "```"], "behaviors": ["Closed with `-->` here.", "Ends -->"]},
        ),
        ("- <!-- a\n- Q -->\n<!-- b --> <!-- c\n- D -->\n", {"notes": ["<!-- a", "Q -->", "<!-- c", "D -->"]}),
    ],
    ids=[
        "wrapped",
        "tab-wrapped",
        "unindented",
        "blank-line",
        "nested",
        "deeper-heading-and-hash",
        "after-heading",
        "comment",
        "multi-line-comment",
        "numbered-sub-items",
        "paragraph",
        "unclosed-comment",
        "comment-marker-as-text",
        "comment-marker-in-fence",
        "uniform-indent",
        "tab-after-spaces",
        "comment-only-and-wrapped-comments",
        "comment-keeps-indent",
        "wrapped-number",
        "comment-only-sub-item",
        "comment-marker-in-fence-then-arrow",
        "unclosed-comment-after-marker-or-comment",
    ],
)
def test_eval_hints_join_wrapped_items_and_skip_comments(text, expected):
    assert {section: lines for section, lines in _extract_eval_hints(text).items() if lines} == expected


def test_main_keeps_wrapped_eval_lines_whole(tmp_path):
    skill = tmp_path / "demo"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Count the words in supplied text.\n---\n# Demo\nCount words.\n",
        encoding="utf-8",
    )
    (evals / "EVAL.md").write_text(
        "## Questions\n<!-- One prompt per bullet. -->\n- How many words are in this paragraph about\n"
        "  the printing press?\n\n## Behaviors\n- The response reports one number\n  and no word list.\n",
        encoding="utf-8",
    )

    generate_dataset.main([str(skill), "--no-llm", "--full"])

    cases = json.loads((evals / "evals.json").read_text(encoding="utf-8"))["evals"]
    prompts = [case["prompt"] for case in cases]
    assert prompts[0] == "How many words are in this paragraph about the printing press?"
    assert "the printing press?" not in prompts
    assert "The response reports one number and no word list." in cases[0]["assertions"]


@pytest.mark.parametrize("extra_args", [[], ["--full"]])
@pytest.mark.parametrize(
    ("heading", "line", "field"),
    [
        ("## Prompt notes", "Keep answers short.", "notes"),
        ("## Notes \u2013 questions to ask", "How many words are in the first line?", "prompt"),
        ("## Notes; questions to ask", "How many words are in the first line?", "prompt"),
        ("## Notes + questions", "How many words are in the first line?", "prompt"),
        ("## Notes / **Questions**", "How many words are in the first line?", "prompt"),
        ("## Notes & **Behaviors**", "The response names the first word.", "assertions"),
        ("## Notes and **Negative Cases**", "What is the capital of Peru?", "negative"),
        ("## Notes: counter_example formatting", "Use the house style.", "notes"),
    ],
)
def test_main_saves_the_prompt_and_assertions_from_eval_sections(tmp_path, extra_args, heading, line, field):
    skill = tmp_path / "demo"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Count the words in supplied text.\n---\n# Demo\nCount words.\n",
        encoding="utf-8",
    )
    (evals / "EVAL.md").write_text(
        f"{heading}\n- {line}\n\n## Behaviours\n- The response reports the word count.\n",
        encoding="utf-8",
    )

    generate_dataset.main([str(skill), "--no-llm", *extra_args])

    cases = json.loads((evals / "evals.json").read_text(encoding="utf-8"))["evals"]
    assert "The response reports the word count." in cases[0]["assertions"]
    if field == "prompt":
        assert cases[0]["prompt"] == line
    elif field == "assertions":
        assert line in cases[0]["assertions"]
    elif field == "negative":
        assert [case["prompt"] for case in cases if case["id"].endswith("-neg-001")] == ([line] if extra_args else [])
    else:
        assert cases[0]["prompt"] == "Use demo to count the words in supplied text"
        assert line not in [case["prompt"] for case in cases]


def test_force_write_failure_preserves_existing_dataset(tmp_path, monkeypatch):
    from skillevaluator.evaluation import DatasetGenerationError

    skill = tmp_path / "my-skill"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    output = evals / "evals.json"
    original = b'{"skill_name":"original","evals":[]}\n'
    output.write_bytes(original)

    def _partial_dump(_dataset, stream, **_kwargs):
        stream.write('{"partial":')
        raise OSError("disk full")

    monkeypatch.setattr(generate_dataset.json, "dump", _partial_dump)

    with pytest.raises(DatasetGenerationError, match="Could not write dataset"):
        generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm", "--force"])

    assert output.read_bytes() == original
    assert list(evals.iterdir()) == [output]


def test_force_write_preserves_existing_dataset_permissions(tmp_path):
    skill = tmp_path / "my-skill"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    output = evals / "evals.json"
    output.write_text('{"skill_name":"original","evals":[]}\n', encoding="utf-8")
    output.chmod(0o640)

    generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm", "--force"])

    assert stat.S_IMODE(output.stat().st_mode) == 0o640


def test_main_reports_existing_dataset_as_unchanged(tmp_path):
    skill = tmp_path / "my-skill"
    evals = skill / "evals"
    evals.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    output = evals / "evals.json"
    output.write_text('{"skill_name": "my-skill", "evals": []}', encoding="utf-8")

    result = generate_dataset.main([str(skill), "--grounding", "skill", "--no-llm"])

    assert result.status == "unchanged"
    assert result.path == output
    assert result.dataset is None
    assert output.read_text(encoding="utf-8") == '{"skill_name": "my-skill", "evals": []}'


def test_command_uses_explicit_argv_without_mutating_process_state(tmp_path, monkeypatch):
    from skillevaluator.tier3 import commands

    observed: list[list[str]] = []
    sentinel = object()
    original_argv = sys.argv[:]
    monkeypatch.setattr(generate_dataset, "main", lambda argv=None: observed.append(list(argv or ())) or sentinel)

    result = commands.create_dataset(tmp_path, no_llm=True, dry_run=True, grounding="intent")

    assert result is sentinel
    assert observed == [[str(tmp_path.resolve()), "--no-llm", "--dry-run", "--grounding", "intent"]]
    assert sys.argv == original_argv


def test_concurrent_programmatic_generation_has_no_cross_talk(tmp_path):
    from skillevaluator.evaluation import DatasetOptions, EvaluationService

    skills = []
    for name in ("alpha-skill", "beta-skill"):
        skill = tmp_path / name
        skill.mkdir()
        (skill / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Does useful work\n---\n",
            encoding="utf-8",
        )
        skills.append(skill)

    def _generate(skill):
        return EvaluationService().create_dataset(DatasetOptions(skill_path=skill, no_llm=True, grounding="skill"))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(_generate, skills))

    assert [result.status for result in results] == ["created", "created"]
    assert [result.path.parent.parent for result in results] == skills
    assert [result.dataset["skill_name"] for result in results] == ["alpha-skill", "beta-skill"]


def test_agent_collect_returns_discovered_trajectory_sources(tmp_path, monkeypatch, clean_import_path):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    cases = [{"id": "case-001", "question": "Use my-skill.", "expected_skill": "my-skill"}]
    trajectory = {"steps": [{"source": "agent", "message": "A sufficiently detailed observed response."}]}
    source_path = tmp_path / "trajectory.json"
    source_path.write_text(json.dumps(trajectory), encoding="utf-8")
    discovered = ({"case-001": trajectory}, {"case-001": source_path})

    monkeypatch.setattr("skillevaluator.utils.tool_runner.resolve_tool_path", lambda *_args: "/usr/bin/harbor")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None)
    monkeypatch.setattr(
        "skillevaluator.provider_config.resolve_llm_provider",
        lambda: SimpleNamespace(provider="test", model="test"),
    )
    monkeypatch.setattr(
        "skillevaluator.tier3.harbor.runner.run_harbor_eval",
        lambda **_kwargs: {"agents": {}},
    )
    monkeypatch.setattr(
        "skillevaluator.tier3.generate_dataset._discover_trajectories",
        lambda *_args, **_kwargs: discovered,
    )

    result = _run_agent_collect_trajectories(skill, cases, return_sources=True)

    assert sys.path == clean_import_path
    assert result == discovered


def test_agent_collect_stages_agentskills_dataset(tmp_path, monkeypatch):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    cases = [
        {
            "id": "case-001",
            "question": "Use my-skill.",
            "ground_truth": "The agent uses the skill.",
            "expected_behavior": ["The agent reads SKILL.md."],
            "expected_skill": "my-skill",
            "expected_script": "main.py",
        }
    ]

    monkeypatch.setattr(shutil, "which", lambda _name, *_args, **_kwargs: "/usr/bin/tool")
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "nv_build")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.setattr(
        "skillevaluator.tier3.harbor.runner.run_harbor_eval",
        lambda **_kwargs: {"agents": {}},
    )
    monkeypatch.setattr(
        "skillevaluator.tier3.generate_dataset._discover_trajectories",
        lambda *_args, **_kwargs: {},
    )

    _run_agent_collect_trajectories(skill, cases)

    data = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
    assert data["skill_name"] == "my-skill"
    assert data["evals"][0]["prompt"] == "Use my-skill."
    assert data["evals"][0]["expected_output"] == "The agent uses the skill."


def _parse(tmp_path, frontmatter: str):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n\n# body\n", encoding="utf-8")
    return generate_dataset._parse_skill(skill)


def test_parse_skill_folds_block_scalar_description(tmp_path):
    """``description: >-`` must fold, not be captured as the literal indicator."""
    parsed = _parse(
        tmp_path,
        "name: my-skill\ndescription: >-\n  Writing standards and a checklist.\n  Use when revising docs.",
    )
    assert parsed["description"] == "Writing standards and a checklist. Use when revising docs."
    assert parsed["name"] == "my-skill"


def test_parse_skill_keeps_literal_block_scalar_newlines(tmp_path):
    parsed = _parse(tmp_path, "name: my-skill\ndescription: |-\n  first line\n  second line")
    assert parsed["description"] == "first line\nsecond line"


def test_parse_skill_does_not_truncate_multiline_quoted_description(tmp_path):
    """A quoted scalar spanning lines was silently cut at the first line."""
    parsed = _parse(tmp_path, 'name: my-skill\ndescription: "first part\n  second part"')
    assert parsed["description"] == "first part second part"


def test_parse_skill_falls_back_to_defaults_on_malformed_frontmatter(tmp_path):
    """Unparseable YAML must degrade to the directory name and an empty description."""
    parsed = _parse(tmp_path, "name: [unclosed\ndescription: broken")
    assert parsed["name"] == "my-skill"
    assert parsed["description"] == ""


def test_no_llm_negative_case_does_not_name_the_skill():
    """Author-provided negatives must stay off-skill and must not name the skill."""
    skill = {
        "name": "pdf-extractor",
        "description": "Extracts tables from PDF files",
        "scripts": [],
        "eval_prompt": "## Negative Cases\n- What is the capital of Peru?",
    }
    cases = _generate_full(skill)
    negative = next(c for c in cases if c["id"] == "pdf-extractor-neg-001")
    assert negative["expected_skill"] is None
    assert "pdf-extractor" not in negative["question"]
    assert "pdf-extractor" not in negative["ground_truth"]
    for behavior in negative["expected_behavior"]:
        assert "pdf-extractor" not in behavior
    assert "without reading or applying this skill" in negative["expected_behavior"][0]
    domain = {"pdf", "extractor", "extracts", "tables"}
    question_tokens = set(re.findall(r"[a-z0-9]+", negative["question"].lower()))
    assert not domain & question_tokens


def test_no_llm_negative_case_omits_planning_skills_without_author_negative():
    """Planning skills omit the negative bucket unless eval guidance supplies one."""
    for skill in (
        {
            "name": "errand-planner",
            "description": "Organizes weekend errands efficiently in a new city",
            "scripts": [],
            "eval_prompt": "",
        },
        {
            "name": "day-planner",
            "description": "Plans grocery runs and appointments across a busy week",
            "scripts": [],
            "eval_prompt": "",
        },
    ):
        cases = _generate_full(skill)
        assert all(not c["id"].endswith("-neg-001") for c in cases)
        assert len(cases) == 3


def test_no_llm_negative_case_uses_author_provided_negative_section():
    skill = {
        "name": "errand-planner",
        "description": "Organizes weekend errands efficiently in a new city",
        "scripts": [],
        "eval_prompt": "## Negative Cases\n- What is the capital of Peru?",
    }
    cases = _generate_full(skill)
    negative = next(c for c in cases if c["id"] == "errand-planner-neg-001")
    assert negative["expected_skill"] is None
    assert negative["question"] == "What is the capital of Peru?"


def test_no_llm_negative_case_omits_without_author_negative():
    """Template mode omits the negative bucket unless eval guidance supplies one."""
    for skill in (
        {
            "name": "media-transcoder",
            "description": "Changes sound recordings between lossless formats while retaining tags",
            "scripts": [],
            "eval_prompt": "",
        },
        {
            "name": "music-reencoder",
            "description": "Changes songs between codecs while keeping tags",
            "scripts": [],
            "eval_prompt": "",
        },
    ):
        cases = _generate_full(skill)
        assert all(not c["id"].endswith("-neg-001") for c in cases)
        assert len(cases) == 3


def test_parse_skill_includes_tools_dir_scripts(tmp_path):
    skill = tmp_path / "tools-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: tools-skill\ndescription: Spec-compliant executables live in tools/.\n---\n# x\n",
        encoding="utf-8",
    )
    tools = skill / "tools"
    tools.mkdir()
    (tools / "run.py").write_text("print('hello')\n", encoding="utf-8")
    parsed = generate_dataset._parse_skill(skill)
    assert parsed["scripts"] == ["run.py"]


_BLOCK_HARBOR_AND_RESOLVE_CASE = """
import importlib.abc
import json
import sys
from pathlib import Path


class _BlockHarbor(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "harbor" or name.startswith("harbor."):
            raise ImportError(name)
        return None


sys.meta_path.insert(0, _BlockHarbor())
from skillevaluator.tier3 import generate_dataset

case_id = generate_dataset._case_id_from_trial_dir(Path(sys.argv[1]))
print(json.dumps({"case_id": case_id, "harbor_loaded": "harbor" in sys.modules}))
"""


def test_refine_resolves_result_case_ids_without_the_tier3_extra(tmp_path: Path) -> None:
    import subprocess

    trial = tmp_path / "case-007__abc1234"
    trial.mkdir()
    (trial / "result.json").write_text(
        json.dumps({"task_id": {"path": str(tmp_path / "tasks" / "case-007")}}),
        encoding="utf-8",
    )

    completed = subprocess.run(
        [sys.executable, "-c", _BLOCK_HARBOR_AND_RESOLVE_CASE, str(trial)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {"case_id": "case-007", "harbor_loaded": False}


def test_llm_generation_writes_null_for_placeholder_expected_script(tmp_path, monkeypatch):
    skill = tmp_path / "my-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    response = [
        {
            "id": "case-1",
            "question": "Do useful work.",
            "expected_skill": "my-skill",
            "expected_script": "None",
            "ground_truth": "The work is complete.",
            "expected_behavior": ["None", "  "],
        }
    ]
    monkeypatch.setattr(
        "skillevaluator.provider_config.resolve_llm_provider",
        lambda: SimpleNamespace(provider="test", model="test-model"),
    )

    class FakeLLMClient:
        def __init__(self, **_kwargs):
            pass

        def completions(self, *_args, **_kwargs):
            return json.dumps(response)

    monkeypatch.setattr("skillevaluator.inference.client.LLMClient", FakeLLMClient)

    dataset_path = generate_dataset.generate_one_case(skill, use_llm=True)

    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert payload["evals"][0]["expected_script"] is None
    assert "assertions" not in payload["evals"][0]


def test_llm_generation_falls_back_for_non_string_expected_script(tmp_path, monkeypatch, capsys):
    skill_path = tmp_path / "my-skill"
    skill_path.mkdir()
    (skill_path / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Does useful work\n---\n",
        encoding="utf-8",
    )
    response = [
        {
            "id": "case-1",
            "question": "Do useful work.",
            "expected_skill": "my-skill",
            "expected_script": ["calc.py"],
            "ground_truth": "The work is complete.",
            "expected_behavior": ["The agent completes the work."],
        }
    ]
    monkeypatch.setattr(
        "skillevaluator.provider_config.resolve_llm_provider",
        lambda: SimpleNamespace(provider="test", model="test-model"),
    )

    class FakeLLMClient:
        def __init__(self, **_kwargs):
            pass

        def completions(self, *_args, **_kwargs):
            return json.dumps(response)

    monkeypatch.setattr("skillevaluator.inference.client.LLMClient", FakeLLMClient)

    cases = asyncio.run(
        generate_dataset._generate_with_llm(
            generate_dataset._parse_skill(skill_path),
            fallback_to_template=True,
            announce_provider=False,
        )
    )

    assert cases
    assert cases[0]["expected_script"] is None
    assert "Warning: LLM generation failed: LLM configuration or response was invalid." in capsys.readouterr().out


_REPLY_CASE = {
    "id": "case-1",
    "question": "Do useful work.",
    "expected_skill": "my-skill",
    "expected_script": None,
    "ground_truth": "The work is complete.",
    "expected_behavior": ["The agent reports the completed work."],
}
_REPLY = json.dumps([_REPLY_CASE])
_REPLY_WITH_FENCE = json.dumps([{**_REPLY_CASE, "expected_behavior": ["The agent shows:\n```bash\nls -la\n```"]}])
_OTHER_REPLY = json.dumps([{**_REPLY_CASE, "id": "case-2", "question": "Do other work."}])
_METADATA_THEN_REPLY = f'```text\n[{{"id": "bolt"}}]\n```\n```json\n{_REPLY}\n```'
_TWO_CASE_REPLY = json.dumps([_REPLY_CASE, {**_REPLY_CASE, "id": "case-2"}])
_BLANK_REPLY = json.dumps([{**_REPLY_CASE, "question": " "}])
_INT_SCRIPT_REPLY = json.dumps([{**_REPLY_CASE, "expected_script": 5}])
_DUP_REPLY = json.dumps([_REPLY_CASE, _REPLY_CASE])
_OBJECT_STEP_REPLY = json.dumps([{**_REPLY_CASE, "expected_behavior": [{"step": "ls"}]}])
_STRING_STEPS_REPLY = json.dumps([{**_REPLY_CASE, "expected_behavior": "ls"}])
_EXAMPLE_THEN_REPLY = f"Shape:\n```json\n{{}}\n```\nCases:\n```json\n{_REPLY}\n```"


def _fake_llm_reply(monkeypatch, reply: str) -> None:
    monkeypatch.setattr(
        "skillevaluator.provider_config.resolve_llm_provider",
        lambda: SimpleNamespace(provider="test", model="test-model"),
    )

    class FakeLLMClient:
        def __init__(self, **_kwargs):
            pass

        def completions(self, *_args, **_kwargs):
            return reply

    monkeypatch.setattr("skillevaluator.inference.client.LLMClient", FakeLLMClient)


@pytest.mark.parametrize(
    ("reply", "parsed"),
    [
        pytest.param(_REPLY, True, id="bare-array"),
        pytest.param(f"```json\n{_REPLY}\n```", True, id="json-fence"),
        pytest.param(f"```\n{_REPLY}\n```", True, id="untagged-fence"),
        pytest.param(f"```JSON\n{_REPLY}\n```", True, id="uppercase-fence"),
        pytest.param(f"```jsonc\n{_REPLY}\n```", True, id="jsonc-fence"),
        pytest.param(f"```javascript\n{_REPLY}\n```", True, id="javascript-fence"),
        pytest.param(f"Here are the cases:\n{_REPLY}", True, id="prose-then-array"),
        pytest.param(f"```json\n{_REPLY}\n```\nLet me know!", True, id="fence-then-prose"),
        pytest.param(f"See note [1].\n```json\n{_REPLY}\n```", True, id="citation-before-fence"),
        pytest.param(f"```json\n{_REPLY}\n```\nAlso tried [] first.", True, id="empty-array-after-fence"),
        pytest.param(f"Options [a, b:\n```json\n{_REPLY}\n```", True, id="unclosed-bracket-before-fence"),
        pytest.param('[{"id": "dup", ' + _REPLY[2:], True, id="duplicate-key-stays-lenient"),
        pytest.param(_EXAMPLE_THEN_REPLY, True, id="object-example-then-fenced-array"),
        pytest.param(
            f"Prep:\n```python\nrows = [1, 2]\n```\n```json\n{_REPLY}\n```", True, id="python-list-fence-then-array"
        ),
        pytest.param(f"See note [1].\n```json\n{_REPLY_WITH_FENCE}\n```", True, id="backticks-inside-json-string"),
        pytest.param(f"```json\n[]\n```\n```json\n[1]\n```\n```json\n{_REPLY}\n```", True, id="non-case-lists-skipped"),
        pytest.param(f"{_METADATA_THEN_REPLY}\n```json\n{_TWO_CASE_REPLY}\n```", True, id="non-matching-lists-skipped"),
        pytest.param(
            f"```json\n{_REPLY}\n```\n```json\n{_BLANK_REPLY}\n```\n```json\n{_INT_SCRIPT_REPLY}\n```",
            True,
            id="invalid-case-lists-skipped",
        ),
        pytest.param(f"{_REPLY}\n{_REPLY}", False, id="two-arrays-ambiguous"),
        pytest.param(f"```json\n{_REPLY}\n```\n```json\n{_OTHER_REPLY}\n```", False, id="two-fenced-arrays-ambiguous"),
        pytest.param(f"```json\n{_REPLY}\n```\n```json\n{_REPLY}\n```", False, id="repeated-fenced-array-ambiguous"),
        pytest.param(f"```json\n{_REPLY}\n```\n[a:\n```json\n{_OTHER_REPLY}\n```", False, id="bracket-between-fences"),
        pytest.param(f"Case [1]:\n{_REPLY}", False, id="citation-in-unfenced-prose"),
        pytest.param(json.dumps({"cases": [_REPLY_CASE]}), False, id="object-wrapper"),
        pytest.param("", False, id="empty-reply"),
    ],
)
def test_llm_generation_reads_cases_from_reply_shapes(tmp_path, monkeypatch, reply, parsed):
    skill_path = tmp_path / "my-skill"
    skill_path.mkdir()
    (skill_path / "SKILL.md").write_text("---\nname: my-skill\ndescription: Does useful work\n---\n", encoding="utf-8")
    _fake_llm_reply(monkeypatch, reply)

    def generate():
        skill = generate_dataset._parse_skill(skill_path)
        return asyncio.run(
            generate_dataset._generate_with_llm(skill, fallback_to_template=False, announce_provider=False)
        )

    if parsed:
        assert [case["question"] for case in generate()] == ["Do useful work."]
    else:
        with pytest.raises(DatasetGenerationError):
            generate()


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(f"```JSON\n{_REPLY}\n```", id="uppercase-fence"),
        pytest.param(_EXAMPLE_THEN_REPLY, id="object-example-then-fenced-array"),
        pytest.param(_METADATA_THEN_REPLY, id="metadata-list-then-array"),
        pytest.param(
            f'```json\n{_REPLY}\n```\n```json\n{_DUP_REPLY}\n```\n```json\n[{{"id": ["x"]}}]\n```',
            id="duplicate-or-unhashable-id-lists-skipped",
        ),
        pytest.param(
            f"```json\n{_REPLY}\n```\n```json\n{_OBJECT_STEP_REPLY}\n```\n```json\n{_STRING_STEPS_REPLY}\n```",
            id="non-string-behavior-lists-skipped",
        ),
    ],
)
def test_llm_refinement_reads_cases_from_fenced_reply(monkeypatch, reply):
    _fake_llm_reply(monkeypatch, reply)
    authored = {**_REPLY_CASE, "expected_behavior": []}

    refined = asyncio.run(
        generate_dataset._refine_with_llm({"name": "my-skill"}, [authored], {"case-1": {"steps": []}})
    )

    assert "review" not in refined[0], refined[0].get("review")
    assert refined[0]["expected_behavior"][0] == "The agent reports the completed work."


def test_llm_full_generation_skips_fenced_dataset_with_colliding_ids(tmp_path, monkeypatch):
    cases = [{**_REPLY_CASE, "id": f"case-{number}"} for number in range(4)]
    colliding = [{**case, "id": "CASE-0"} if case["id"] == "case-1" else case for case in cases]
    _fake_llm_reply(monkeypatch, f"```json\n{json.dumps(cases)}\n```\n```json\n{json.dumps(colliding)}\n```")
    skill_path = tmp_path / "my-skill"
    skill_path.mkdir()
    (skill_path / "SKILL.md").write_text("---\nname: my-skill\ndescription: Does useful work\n---\n", encoding="utf-8")

    generated = asyncio.run(
        generate_dataset._generate_with_llm(
            generate_dataset._parse_skill(skill_path), full=True, fallback_to_template=False, announce_provider=False
        )
    )

    assert [case["id"] for case in generated] == ["case-0", "case-1", "case-2", "case-3"]


@pytest.mark.parametrize("rejected_id", ["case-0", "CASE-0", "case-1.", "con"])
def test_llm_full_generation_rejects_a_single_dataset_with_colliding_ids(tmp_path, monkeypatch, rejected_id):
    cases = [{**_REPLY_CASE, "id": f"case-{number}"} for number in range(4)]
    cases[1]["id"] = rejected_id
    _fake_llm_reply(monkeypatch, f"```json\n{json.dumps(cases)}\n```")
    skill_path = tmp_path / "my-skill"
    skill_path.mkdir()
    (skill_path / "SKILL.md").write_text("---\nname: my-skill\ndescription: Does useful work\n---\n", encoding="utf-8")
    skill = generate_dataset._parse_skill(skill_path)

    with pytest.raises(DatasetGenerationError):
        asyncio.run(generate_dataset._generate_with_llm(skill, full=True, fallback_to_template=False))
