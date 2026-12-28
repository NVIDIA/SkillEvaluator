# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resuming failed trials of a retained run and re-collecting it in place."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3 import resume


def _retained_run(root: Path, *, baseline: bool = True) -> Path:
    run = root / "skill" / "20260101_000000_1_abc"
    for arm in ("with", "without") if baseline else ("with",):
        for case in ("case-a", "case-b"):
            task = run / "_harbor-tasks" / "opencode" / arm / f"{case}-{arm}"
            task.mkdir(parents=True)
            (task / "task.toml").write_text(f'[metadata]\nentry_id = "{case}"\n')
        job = run / "_harbor-jobs" / f"skill-opencode-{arm}"
        job.mkdir(parents=True)
        (job / "config.json").write_text("{}")
    (run / "_harbor-jobs" / "not-a-job").mkdir()
    run_config = {"harbor": {"environment": {"value": "docker"}}}
    (run / "run_config.json").write_text(json.dumps(run_config))
    (run / "result.json").write_text(
        json.dumps(
            {
                "skill_name": "skill",
                "run_id": "20260101_000000_1_abc",
                "execution_status": "incomplete",
                "dataset_digest": "d1",
                "evaluator_version": "v1",
                "run_config": run_config,
                "attempt_policy": {
                    "max_attempts": 3,
                    "pass_threshold": 0.6,
                    "stop_on_pass": False,
                    "score_policy": "p",
                },
                "agents": {"opencode": {"model_resolution": {"model": "m", "source": "CLI"}}},
            }
        )
    )
    return run


@pytest.fixture
def calls(monkeypatch):
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", "https://gateway.example.test/v1")
    monkeypatch.setenv("SKILL_EVAL_LLM_API_KEY", "test-key")
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "judge-model")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {"commands": [], "envs": [], "collect": None}

    def fake_run(command, **kwargs):
        seen["commands"].append(command)
        seen["envs"].append(kwargs["env"])
        return 0

    def fake_collect(**kwargs):
        seen["collect"] = kwargs
        return {
            "execution_status": "complete",
            "scored_attempts": 12,
            "expected_attempts": 12,
            "agents": {"opencode": {}},
        }

    monkeypatch.setattr(resume, "_run_harbor", fake_run)
    monkeypatch.setattr(resume, "collect_harbor_results", fake_collect)
    monkeypatch.setattr(resume, "_harbor_bin", lambda: "harbor")
    return seen


def test_resumes_each_retained_job_with_requested_error_filters(tmp_path, calls):
    run = _retained_run(tmp_path)

    resume.resume_run(run, retry_error_types=["NetworkConnectionError", "ApiRateLimitError"])

    assert calls["commands"] == [
        [
            "harbor",
            "jobs",
            "resume",
            "-p",
            str(run / "_harbor-jobs" / f"skill-opencode-{arm}"),
            "-f",
            "NetworkConnectionError",
            "-f",
            "ApiRateLimitError",
        ]
        for arm in ("with", "without")
    ]


def test_resume_gives_harbor_the_provider_settings_evaluate_uses(tmp_path, calls):
    resume.resume_run(_retained_run(tmp_path), retry_error_types=[])

    assert calls["envs"]
    for env in calls["envs"]:
        assert env["OPENAI_BASE_URL"] == "https://gateway.example.test/v1"
        assert env["OPENAI_API_KEY"] == "test-key"


def test_recollects_with_the_runs_own_task_identity_and_policy(tmp_path, calls):
    run = _retained_run(tmp_path)

    resume.resume_run(run, retry_error_types=[])

    kwargs = calls["collect"]
    tasks = run / "_harbor-tasks" / "opencode"
    assert kwargs["skill_name"] == "skill"
    assert kwargs["agents"] == ["opencode"]
    assert kwargs["output_dir"] == run and kwargs["jobs_dir"] == run / "_harbor-jobs"
    assert kwargs["expected_case_ids"] == ["case-a", "case-b"]
    assert kwargs["case_id_by_task_selector"] == {"case-a-with": "case-a", "case-b-with": "case-b"}
    assert kwargs["n_attempts"] == 3 and kwargs["expected_trials"] == 6
    assert kwargs["pass_threshold"] == 0.6 and kwargs["stop_on_pass"] is False
    assert kwargs["skip_baseline"] is False and kwargs["env_mode"] == "docker"
    assert kwargs["agent_models"] == {"opencode": {"model": "m", "source": "CLI"}}
    assert kwargs["staged_task_roots"] == {"opencode": (tasks / "with", tasks / "without")}


def test_without_baseline_tasks_recollects_with_skill_only(tmp_path, calls):
    run = _retained_run(tmp_path, baseline=False)

    resume.resume_run(run, retry_error_types=[])

    assert calls["collect"]["skip_baseline"] is True
    assert len(calls["commands"]) == 1


def test_rewrites_result_in_place_keeping_run_identity_and_a_backup(tmp_path, calls):
    run = _retained_run(tmp_path)
    before = (run / "result.json").read_text()

    result = resume.resume_run(run, retry_error_types=[])

    written = json.loads((run / "result.json").read_text())
    assert written["execution_status"] == "complete" and written["scored_attempts"] == 12
    for key in ("run_id", "dataset_digest", "evaluator_version", "run_config", "skill_name"):
        assert written[key] == json.loads(before)[key]
    assert written["attempt_policy"]["max_attempts"] == 3
    assert (run / "result.before-resume.json").read_text() == before
    assert result["execution_status"] == "complete"


def test_failed_resume_leaves_the_result_untouched(tmp_path, calls, monkeypatch):
    run = _retained_run(tmp_path)
    before = (run / "result.json").read_text()
    monkeypatch.setattr(resume, "_run_harbor", lambda *_args, **_kwargs: 1)

    with pytest.raises(ValueError, match="harbor jobs resume failed"):
        resume.resume_run(run, retry_error_types=[])

    assert (run / "result.json").read_text() == before
    assert calls["collect"] is None


def test_run_without_retained_jobs_is_rejected(tmp_path, calls):
    run = _retained_run(tmp_path)
    for job in (run / "_harbor-jobs").iterdir():
        (job / "config.json").unlink(missing_ok=True)

    with pytest.raises(ValueError, match="--harbor-keep-jobs"):
        resume.resume_run(run, retry_error_types=[])


def test_accepts_result_json_path(tmp_path, calls):
    run = _retained_run(tmp_path)

    resume.resume_run(run / "result.json", retry_error_types=[])

    assert calls["collect"]["output_dir"] == run


def test_cli_resume_reports_the_recollected_status(tmp_path, calls):
    run = _retained_run(tmp_path)

    out = CliRunner().invoke(cli, ["tier3", "resume", str(run), "--retry-error-type", "NetworkConnectionError"])

    assert out.exit_code == 0, out.output
    assert "complete" in out.output and "12/12" in out.output
    assert calls["commands"][0][-2:] == ["-f", "NetworkConnectionError"]
