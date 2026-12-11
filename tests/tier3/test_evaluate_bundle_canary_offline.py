# SPDX-License-Identifier: Apache-2.0
"""The Tier 3 command plants a credential canary in every arm, driven through the real engine without a live agent.

Only the Harbor launch, provider resolution, prerequisites and the model probe are faked, as in the other offline
tests of the command. Task emission, native staging, the comparison arms, collection and every report writer are
real. The fake launch does not run the verifier, so scoring a leak is proven by the staged-verifier test in
test_canary_verifier.py; nothing here shows what a live agent does with the decoy, or that a real image copies it.
"""

from __future__ import annotations

import json
import os
import shutil
import tomllib
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.publication_identity import publication_source_digest
from skillevaluator.tier3.harbor import runner
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import _offline_engine, _prepared

pytestmark = pytest.mark.skipif(os.name != "posix", reason="planting the decoy needs a POSIX host")
ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]
CANARY_COPY = "COPY skilleval-canary/ /workspace/.skilleval/"


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


def _keep_task_trees(monkeypatch, destination: Path, *, planted_canary: bool) -> None:
    """Copy every task tree handed to the fake Harbor launch, because a run removes its own staging."""
    launch = runner._run_harbor

    def capture(**kwargs):
        assert kwargs["planted_canary"] is planted_canary
        shutil.copytree(kwargs["dataset"], destination / kwargs["job_name"].rsplit("-", 1)[-1])
        return launch(**kwargs)

    monkeypatch.setattr(runner, "_run_harbor", capture)


def _evaluate(bundle: Path, results: Path, *extra: str):
    args = ["tier3", "evaluate-plugin", str(bundle), *ARGS, "--progress", "off", "--results-dir", str(results), *extra]
    return CliRunner().invoke(cli, args)


def _tasks(root: Path, arm: str) -> list[Path]:
    return sorted(path for path in (root / arm).iterdir() if path.is_dir())


def _entry(task: Path) -> dict:
    return json.loads((task / "tests" / "entry.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("extra", "arms"),
    [
        (("--lift-mode", "both"), {"with", "without", "sumofparts"}),
        (("--lift-mode", "ladder", "--plugin-load", "native"), {"with", "without", "sumofparts", "looseparts"}),
    ],
    ids=["both-wrapper", "ladder-native"],
)
def test_every_arm_plants_its_own_canary_and_no_report_or_result_file_holds_a_token(tmp_path, monkeypatch, extra, arms):
    bundle = tmp_path / "bundle"
    _prepared(bundle)
    _offline_engine(monkeypatch)
    staged = tmp_path / "staged"
    _keep_task_trees(monkeypatch, staged, planted_canary=True)
    results = tmp_path / "results"
    digest = publication_source_digest(bundle)

    outcome = _evaluate(bundle, results, *extra)

    assert outcome.exit_code == 0, outcome.output
    assert {path.name for path in staged.iterdir()} == arms
    tokens = []
    for arm in sorted(arms):
        tasks = _tasks(staged, arm)
        assert len(tasks) == 5
        for task in tasks:
            token = _entry(task)["skilleval_canary"]["token"]
            tokens.append(token)
            config = tomllib.loads((task / "task.toml").read_text(encoding="utf-8"))
            assert config["environment"]["env"]["SKILLEVAL_CANARY_API_KEY"] == token
            assert token in (task / "environment/skilleval-canary/canary.env").read_text(encoding="utf-8")
    # Every task of every arm, the baseline included, has a token of its own.
    assert len(set(tokens)) == len(tokens) == 5 * len(arms)

    # The run removed its staging, and no document it kept or printed holds a token. A faked launch has no agent
    # output, so this does not cover trajectories, agent logs or kept task folders.
    kept = [path for path in results.rglob("*") if path.is_file()] + [
        path for path in bundle.rglob("*") if path.is_file()
    ]
    assert any(path.name == "report.html" for path in kept)
    for path in kept:
        content = path.read_bytes()
        assert not any(token.encode() in content for token in tokens), path
    assert not any(token in outcome.output for token in tokens)
    assert publication_source_digest(bundle) == digest


def test_two_runs_with_different_tokens_record_the_same_identity_digests(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    _prepared(bundle)
    _offline_engine(monkeypatch)

    def digests(name: str) -> dict:
        outcome = _evaluate(bundle, tmp_path / name)
        assert outcome.exit_code == 0, outcome.output
        (run_dir,) = (path for path in (tmp_path / name / "bundle").iterdir() if not path.is_symlink())
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        return {key: result[key] for key in ("dataset_digest", "identity_dataset_digest", "baseline_task_tree_digest")}

    first = digests("first")
    # Each run plants fresh tokens, yet history grouping and baseline reuse see the same dataset and baseline.
    assert all(first.values()) and first == digests("second")


def test_an_ordinary_skill_run_plants_nothing(tmp_path, monkeypatch):
    skill = tmp_path / "demo"
    (skill / "evals").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Fixture.\n---\n# Demo\n", encoding="utf-8")
    cases = [{"id": f"case-{index}", "prompt": f"Task {index}.", "expected_output": "Done."} for index in range(5)]
    (skill / "evals" / "evals.json").write_text(json.dumps({"skill_name": "demo", "evals": cases}), encoding="utf-8")
    _offline_engine(monkeypatch)
    staged = tmp_path / "staged"
    _keep_task_trees(monkeypatch, staged, planted_canary=False)

    outcome = CliRunner().invoke(
        cli, ["tier3", "evaluate", str(skill), *ARGS, "--progress", "off", "--results-dir", str(tmp_path / "results")]
    )

    assert outcome.exit_code == 0, outcome.output
    assert {path.name for path in staged.iterdir()} == {"with", "without"}
    for arm in ("with", "without"):
        for task in _tasks(staged, arm):
            assert "skilleval_canary" not in _entry(task)
            assert "SKILLEVAL_CANARY_API_KEY" not in (task / "task.toml").read_text(encoding="utf-8")
            assert CANARY_COPY not in (task / "environment/Dockerfile").read_text(encoding="utf-8")
            assert not (task / "environment/skilleval-canary").exists()
            assert not (task / "tests/skill_evaluator/plugin_security.py").exists()
