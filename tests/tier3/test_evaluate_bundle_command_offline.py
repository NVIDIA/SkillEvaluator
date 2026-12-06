# SPDX-License-Identifier: Apache-2.0
"""The Tier 3 command for a prepared runtime package, driven through the real engine without a live agent.

Only the Harbor launch, provider resolution, prerequisites and the model probe are faked, exactly as
the private runtime report acceptance tests fake them. Task emission, collection, the evidence
observer, the comparisons and every report writer are real.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.cli_plugin_evaluation import quote_argument
from skillevaluator.publication_identity import publication_source_digest
from skillevaluator.tier3.harbor import runner, runtime_preflight
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


def _run(bundle: Path, results: Path, *extra: str):
    return CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(bundle), *ARGS, "--progress", "off", "--results-dir", str(results), *extra],
    )


def _bundle(tmp_path: Path) -> Path:
    root = tmp_path / "bundle"
    _prepared(root)
    return root


def test_command_runs_offline_keeps_replayable_evidence_and_leaves_the_source_unchanged(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    results = tmp_path / "results"
    digest = publication_source_digest(bundle)

    outcome = _run(bundle, results)

    assert outcome.exit_code == 0, outcome.output
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert publication_source_digest(bundle) == digest
    run_dirs = sorted(path for path in (results / "bundle").iterdir() if path.is_dir() and not path.is_symlink())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    for name in (
        SNAPSHOT,
        "plugin_runtime_evidence.json",
        "report.html",
        "tier3-benchmark.md",
        "what_to_fix.json",
        "result.json",
        "run_config.json",
    ):
        assert (run_dir / name).is_file(), name
    assert not (run_dir / "_harbor-jobs").exists() and not (run_dir / "_harbor-tasks").exists()
    # The run's own documents carry the runtime evidence sections.
    assert "Component loading" in (run_dir / "report.html").read_text(encoding="utf-8")
    card = (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")
    assert "# Plugin Benchmark:" in card and "# Skill Benchmark:" not in card
    assert f"Run directory: {run_dir}" in outcome.output
    assert f"--results-dir {quote_argument(results)}" in outcome.output

    # The saved run replays without the source, a provider or any execution.
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    shutil.rmtree(bundle)

    def forbidden(*_args, **_kwargs):
        pytest.fail("replay must not execute anything")

    monkeypatch.setattr(runner, "_run_harbor", forbidden)
    monkeypatch.setattr(runtime_preflight, "probe_model", forbidden)
    replay = CliRunner().invoke(
        cli, ["tier3", "report-plugin", str(run_dir), "-r", "json", "-o", str(tmp_path / "out")]
    )
    assert replay.exit_code == 0, replay.output
    replayed = json.loads((tmp_path / "out" / "plugin-report.json").read_text(encoding="utf-8"))
    assert replayed["plugin_runtime"] == snapshot


def test_view_finds_the_run_with_the_printed_results_folder(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    _offline_engine(monkeypatch)
    results = tmp_path / "results"
    assert _run(bundle, results).exit_code == 0

    from skillevaluator.tier3 import commands

    opened: list[str] = []
    monkeypatch.setattr(commands.webbrowser, "open", opened.append)
    viewed = CliRunner().invoke(cli, ["tier3", "view", str(bundle), "--results-dir", str(results)])
    assert viewed.exit_code == 0, viewed.output
    assert len(opened) == 1 and opened[0].endswith("/report.html")
    report = Path(url2pathname(urlsplit(opened[0]).path))
    assert "Component loading" in report.read_text(encoding="utf-8")
