# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``create-eval-dataset --require-llm`` fails instead of writing template cases."""

import json
import stat
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.evaluation import DatasetGenerationError, DatasetOptions, EvaluationService
from skillevaluator.provider_config import ProviderConfigurationError
from skillevaluator.tier3 import generate_dataset

_CASE = {
    "id": "sample-skill-001",
    "question": "Reconcile the March invoices.",
    "expected_skill": "sample-skill",
    "expected_script": None,
    "ground_truth": "Every March invoice is reconciled and each mismatch is listed.",
    "expected_behavior": ["The agent lists each mismatched invoice."],
}
_REPLY = json.dumps([_CASE])
_TRAJECTORY = {"steps": [{"source": "agent", "message": "Reconciled 42 invoices; three mismatches were recorded."}]}
_TIMED_OUT = "LLM request timed out. Check provider availability and retry."
_INVALID = "LLM configuration or response was invalid. Check configuration and the model's structured-output support."
# Each failure is the reply that causes it and the reason the run reports.
_FAILURES = {
    "provider-not-configured": (ProviderConfigurationError("no key"), "public LLM provider is not configured"),
    "provider-error": (TimeoutError("upstream response body"), _TIMED_OUT),
    "invalid-reply": ("Sorry, I cannot produce that.", _INVALID),
    "unusable-cases": (json.dumps([{**_CASE, "id": "another-case", "question": " "}]), _INVALID),
}
_ERROR = "Error: LLM dataset {} failed and --require-llm does not allow a template fallback: {}\n"
# Each run is its arguments, the number of authored cases it starts from, and the LLM step it reaches first.
_RUNS = {
    "generation": (["--grounding", "skill"], 0, "generation"),
    "forced-generation": (["--grounding", "skill", "--full", "--force"], 1, "generation"),
    "auto-trace": (["--refine"], 1, "refinement"),
    "explicit-trace": (["--grounding", "trace"], 1, "refinement"),
}


def _skill(tmp_path, monkeypatch, authored=0):
    """Create a skill. ``authored`` cases come with a retained trace, so refining them needs no agent run."""
    skill = tmp_path / "sample-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: sample-skill\ndescription: Reconcile invoices\n---\n", encoding="utf-8")
    output = skill / "evals" / "evals.json"
    if authored:
        ids = [f"sample-skill-00{number + 1}" for number in range(authored)]
        cases = [{"id": case_id, "prompt": "Reconcile", "expected_output": "Authored answer"} for case_id in ids]
        output.parent.mkdir()
        output.write_text(json.dumps({"skill_name": "sample-skill", "evals": cases}), encoding="utf-8")
        output.chmod(0o640)
        run = tmp_path / "results" / skill.name / "20261112_120000"
        trial = run / "claude-code" / "with-skill" / "trials" / ids[0]
        trial.mkdir(parents=True)
        (trial / "trajectory.json").write_text(json.dumps(_TRAJECTORY), encoding="utf-8")
        (run / "run_config.json").write_text("{}", encoding="utf-8")
        (run / "result.json").write_text(json.dumps({"run_id": run.name, "skill_name": skill.name}), encoding="utf-8")
        monkeypatch.setenv("SKILLEVALUATOR_RESULTS_DIR", str(tmp_path / "results"))
        monkeypatch.setattr(
            generate_dataset,
            "_run_agent_collect_trajectories",
            lambda *_args, **_kwargs: pytest.fail("a retained trace must not start an agent run"),
        )
    return skill, output


def _paths(skill, mtime=True):
    """Every path under the skill; a file maps to its bytes, permissions and, by default, modification time."""
    return {
        path.relative_to(skill).as_posix(): path.is_file()
        and (path.read_bytes(), stat.S_IMODE(path.stat().st_mode), mtime and path.stat().st_mtime_ns)
        for path in skill.rglob("*")
    }


def _llm(monkeypatch, *replies):
    """Fake the provider: each LLM call takes the next reply and raises it if it is an exception."""
    pending = list(replies)

    def provider():  # A configuration error is raised here, as it is when no provider is configured.
        if pending and isinstance(pending[0], ProviderConfigurationError):
            raise pending[0]
        return SimpleNamespace(provider="test", model="test-model")

    class FakeLLMClient:
        def __init__(self, **_kwargs):
            pass

        def completions(self, *_args, **_kwargs):
            reply = pending.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

    monkeypatch.setattr("skillevaluator.provider_config.resolve_llm_provider", provider)
    monkeypatch.setattr("skillevaluator.inference.client.LLMClient", FakeLLMClient)


def _run(skill, *args):
    return CliRunner().invoke(cli, ["create-eval-dataset", str(skill), *args])


@pytest.mark.parametrize("failure", list(_FAILURES)[:3])
@pytest.mark.parametrize("run", ["generation", "auto-trace"])
def test_without_the_flag_a_failed_llm_step_still_writes_a_template_fallback(tmp_path, monkeypatch, run, failure):
    args, authored, _step = _RUNS[run]
    skill, output = _skill(tmp_path, monkeypatch, authored)
    reply, reason = _FAILURES[failure]
    _llm(monkeypatch, reply)

    result = _run(skill, *args)

    assert result.exit_code == 0, result.output
    generation = json.loads(output.read_text(encoding="utf-8"))["generation"]
    assert (generation["mode"], generation["fallback_reason"]) == ("template_fallback", reason)


@pytest.mark.parametrize("failure", _FAILURES)
@pytest.mark.parametrize("run", _RUNS)
def test_require_llm_exits_1_with_the_fallback_reason_and_changes_nothing(tmp_path, monkeypatch, run, failure):
    args, authored, step = _RUNS[run]
    skill, _output = _skill(tmp_path, monkeypatch, authored)
    before = _paths(skill)
    reply, reason = _FAILURES[failure]
    _llm(monkeypatch, reply)

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format(step, reason) in result.output
    assert "upstream response body" not in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize("reply", [_REPLY, f"The cases:\n```jsonc\n{_REPLY}\n```\nDone."], ids=["bare", "fenced"])
@pytest.mark.parametrize("run", ["generation", "explicit-trace"])
def test_require_llm_writes_llm_cases_when_the_reply_is_usable(tmp_path, monkeypatch, run, reply):
    args, authored, _step = _RUNS[run]
    skill, output = _skill(tmp_path, monkeypatch, authored * 2)
    _llm(monkeypatch, reply)

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "llm"
    assert "fallback_reason" not in dataset["generation"]
    assert _CASE["expected_behavior"][0] in dataset["evals"][0]["assertions"]
    # A refinement reply that leaves a case out is still usable; that case is flagged, as it is without the flag.
    omitted = [case["review"]["reasons"] for case in dataset["evals"][1:]]
    assert omitted == [["refinement output did not return this case"]] * authored


@pytest.mark.parametrize(
    "reply",
    [
        {"id": _CASE["id"]},
        {**_CASE, "question": " "},
        {**_CASE, "expected_behavior": "The agent lists each mismatch."},
    ],
    ids=["id-only", "blank-question", "invalid-behaviors"],
)
@pytest.mark.parametrize("args", [["--grounding", "trace"], ["--refine"]], ids=["explicit-trace", "auto-trace"])
def test_require_llm_rejects_unusable_matching_cases(tmp_path, monkeypatch, reply, args):
    skill, _output = _skill(tmp_path, monkeypatch, authored=1)
    before = _paths(skill)
    _llm(monkeypatch, json.dumps([reply]))

    result = _run(skill, *args, "--require-llm")

    assert result.exit_code == 1
    assert _ERROR.format("refinement", _INVALID) in result.output
    assert _paths(skill) == before


@pytest.mark.parametrize("legacy", [False, True], ids=["agentskills", "legacy"])
def test_require_llm_keeps_authored_prompt_for_an_unusable_row_in_a_partial_reply(tmp_path, monkeypatch, legacy):
    skill, output = _skill(tmp_path, monkeypatch, authored=2)
    if legacy:
        authored = json.loads(output.read_text(encoding="utf-8"))["evals"]
        cases = [
            {"id": case["id"], "question": case["prompt"], "ground_truth": case["expected_output"]} for case in authored
        ]
        output.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    _llm(monkeypatch, json.dumps([_CASE, {"id": "sample-skill-002"}]))

    result = _run(skill, "--grounding", "trace", "--require-llm")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "llm"
    assert dataset["evals"][1]["prompt"] == "Reconcile"
    assert dataset["evals"][1]["review"]["status"] == "needs_review"


def test_non_strict_refinement_retains_fallback_for_malformed_reply(tmp_path, monkeypatch):
    skill, output = _skill(tmp_path, monkeypatch, authored=1)
    _llm(monkeypatch, json.dumps([_CASE, {"id": "unknown-case", "expected_behavior": [{}]}]))

    result = _run(skill, "--refine")

    assert result.exit_code == 0, result.output
    dataset = json.loads(output.read_text(encoding="utf-8"))
    assert dataset["generation"]["mode"] == "template_fallback"


@pytest.mark.parametrize("authored", [0, 1], ids=["new-dataset", "existing-dataset"])
@pytest.mark.parametrize("valid_trajectory", [True, False], ids=["invalid-llm-reply", "invalid-collected-trace"])
def test_require_llm_refinement_failure_after_collection_restores_the_dataset(
    tmp_path, monkeypatch, authored, valid_trajectory
):
    skill, output = _skill(tmp_path, monkeypatch, authored)
    monkeypatch.undo()  # No retained trace here: this run collects one.
    before = _paths(skill, mtime=False).get("evals/evals.json")
    trajectory = _TRAJECTORY if valid_trajectory else {"steps": ["not a trajectory step"]}
    discoveries = iter([({}, {}), ({_CASE["id"]: trajectory}, {})])
    monkeypatch.setattr(generate_dataset, "_discover_trajectories", lambda *_args, **_kwargs: next(discoveries))
    monkeypatch.setattr("skillevaluator.utils.tool_runner.resolve_tool_path", lambda *_args: "/usr/bin/harbor")
    monkeypatch.setattr("shutil.which", lambda *_args, **_kwargs: "/usr/bin/docker")
    staged: list[bytes] = []
    monkeypatch.setattr(
        "skillevaluator.tier3.harbor.runner.run_harbor_eval",
        lambda **_kwargs: staged.append(output.read_bytes()) or {"agents": {}},
    )
    _llm(monkeypatch, _REPLY, "Sorry, I cannot produce that.")

    result = _run(skill, "--grounding", "skill", "--refine", "--require-llm")

    assert result.exit_code == 1
    if valid_trajectory:
        assert _ERROR.format("refinement", _INVALID) in result.output
    else:
        assert "Cannot refine case sample-skill-001: its trajectory has no usable agent steps." in result.output
    assert _CASE["question"].encode() in staged[0]  # Collection replaced the dataset before refinement failed.
    assert _paths(skill, mtime=False).get("evals/evals.json") == before


def test_require_llm_with_no_llm_is_a_usage_error(tmp_path, monkeypatch):
    skill, _output = _skill(tmp_path, monkeypatch)
    conflict = "--require-llm and --no-llm are mutually exclusive"

    result = _run(skill, "--grounding", "skill", "--require-llm", "--no-llm")

    assert result.exit_code == 2
    assert f"Error: {conflict}" in result.output
    options = DatasetOptions(skill_path=skill, grounding="skill", no_llm=True, require_llm=True)
    with pytest.raises(DatasetGenerationError, match=conflict):
        EvaluationService().create_dataset(options)
    assert list(_paths(skill)) == ["SKILL.md"]
