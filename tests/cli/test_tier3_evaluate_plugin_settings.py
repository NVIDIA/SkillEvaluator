# SPDX-License-Identifier: Apache-2.0
"""What a bundle run says about the settings its own config chose: the loading mode and the setup retries.

A bundle's ``evals/config.yml`` applies when the command line names no option, so the run announces a loading
mode other than ``wrapper`` and any setup retries with the arm plan, and says whether each value came from the
command line or from that file. A run with the defaults prints exactly the arm plan. The real workflow plans and
announces; only the engine behind it is replaced, and it writes a marker into the same stream, so the order of
the text is observable.
"""

from __future__ import annotations

from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.evaluation import EvaluationService
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_plugin_preflight import CROSS
from tier3.test_plugin_preflight import _bundle as two_skill_bundle
from tier3.test_public_plugin_workflow import _scored_run

ENGINE_MARKER = "ENGINE STARTED"
ARMS = [
    "Lift mode: effectiveness. Arms per agent (trials = 1 cases x 2 x arms):",
    "  opencode: full bundle, baseline (2 arms, 4 trials)",
    "Every arm runs every case and attempt, and --max-attempts-total counts all of them.",
]
CONFIG = "evals/config.yml"
RETRIES_TAIL = "each retry repeats every arm."


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)
    monkeypatch.setattr("skillevaluator.cli._offer_local_runtime_install", lambda _agents: None)


def _bundle(root: Path, *, load: str | None = None, retries: int | None = None) -> Path:
    """A bundle with one cross-component case, whose authored config sets the loading mode and the retries."""
    two_skill_bundle(root, {"a": [{"id": "one", "prompt": "Use a and b.", **CROSS}]})
    config: dict = {"schema_version": 1}
    if load is not None:
        config["plugin"] = {"load": load}
    if retries is not None:
        config["harbor"] = {"trial_retries": retries}
    if len(config) > 1:
        (root / "evals").mkdir(exist_ok=True)
        (root / CONFIG).write_text(yaml.safe_dump(config), encoding="utf-8")
    return root


def _announced(tmp_path: Path, monkeypatch, *args: str, **authored) -> list[str]:
    """The lines the command printed before the engine started, which is everything it announces."""
    run_dir = _scored_run(tmp_path / "results" / "bundle" / "20261110_010001")

    def engine(self, options, *, progress_reporter=None):
        click.echo(ENGINE_MARKER)
        return {
            "execution_status": "succeeded",
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "agents": {"opencode": {"with_skill": {}}},
        }

    monkeypatch.setattr(EvaluationService, "evaluate", engine)
    bundle = _bundle(tmp_path / "bundle", **authored)

    outcome = CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(bundle), "-a", "opencode", "--progress", "off", "--n-attempts", "2", *args],
    )

    assert outcome.exit_code == 0, outcome.output
    assert outcome.output.count(ENGINE_MARKER) == 1
    return [line for line in outcome.output.split(ENGINE_MARKER)[0].splitlines() if line.strip()]


@pytest.mark.parametrize(
    ("authored", "given"),
    [
        ({}, []),
        ({"load": "wrapper", "retries": 0}, []),
        # A value the command line gives is the one that counts, and the defaults are never announced.
        ({"load": "native", "retries": 5}, ["--plugin-load", "wrapper", "--trial-retries", "0"]),
        ({}, ["--plugin-load", "wrapper", "--trial-retries", "0"]),
    ],
    ids=["no-config", "config-defaults", "options-beat-config", "options-defaults"],
)
def test_a_run_with_the_defaults_announces_the_arm_plan_and_nothing_else(tmp_path, monkeypatch, authored, given):
    assert _announced(tmp_path, monkeypatch, *given, **authored) == ARMS


@pytest.mark.parametrize(
    ("authored", "given", "expected"),
    [
        ({"load": "native"}, [], [f"Loading mode: native ({CONFIG})."]),
        ({"load": "auto"}, [], [f"Loading mode: auto ({CONFIG})."]),
        ({"retries": 3}, [], [f"Setup retries: up to 3 ({CONFIG}); {RETRIES_TAIL}"]),
        (
            {"load": "native", "retries": 5},
            [],
            [f"Loading mode: native ({CONFIG}).", f"Setup retries: up to 5 ({CONFIG}); {RETRIES_TAIL}"],
        ),
        ({}, ["--plugin-load", "native"], ["Loading mode: native (--plugin-load)."]),
        ({}, ["--trial-retries", "1"], [f"Setup retries: up to 1 (--trial-retries); {RETRIES_TAIL}"]),
        # The option wins over the config, and the line says which of the two it is.
        ({"load": "native"}, ["--plugin-load", "auto"], ["Loading mode: auto (--plugin-load)."]),
        ({"retries": 5}, ["--trial-retries", "2"], [f"Setup retries: up to 2 (--trial-retries); {RETRIES_TAIL}"]),
        # Each setting names its own source.
        (
            {"load": "native", "retries": 5},
            ["--trial-retries", "1"],
            [f"Loading mode: native ({CONFIG}).", f"Setup retries: up to 1 (--trial-retries); {RETRIES_TAIL}"],
        ),
        (
            {"load": "auto", "retries": 4},
            ["--plugin-load", "native"],
            ["Loading mode: native (--plugin-load).", f"Setup retries: up to 4 ({CONFIG}); {RETRIES_TAIL}"],
        ),
    ],
    ids=[
        "config-native",
        "config-auto",
        "config-retries",
        "config-both",
        "option-native",
        "option-retries",
        "option-beats-config-load",
        "option-beats-config-retries",
        "load-from-config-retries-from-option",
        "load-from-option-retries-from-config",
    ],
)
def test_a_non_default_loading_mode_and_retries_follow_the_arm_plan_with_their_source(
    tmp_path, monkeypatch, authored, given, expected
):
    assert _announced(tmp_path, monkeypatch, *given, **authored) == [*ARMS, *expected]
