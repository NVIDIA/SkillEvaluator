# SPDX-License-Identifier: Apache-2.0
"""The Tier 3 command with native loading, driven through the real engine without a live agent.

Only the Harbor launch, provider resolution, prerequisites and the model probe are faked, as in the
other offline tests of the command. Task emission, native staging, collection, the evidence observer
and every report writer are real. The census wrapper the run stages around each hook is run for real
against the trial folders the fake launch writes, so the hook census rows come from the output that
script emitted, and nothing here proves that a live agent runs a hook.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.publication_identity import publication_source_digest
from skillevaluator.tier3 import plugin_evidence
from skillevaluator.tier3.harbor import runner, runtime_preflight
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]
HOOKS = {
    "hooks": {
        "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo checked"}]}],
        "PostToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "exit 2"}]}],
        "Stop": [{"hooks": [{"type": "command", "command": "echo done"}]}],
    }
}
PRE, POST, STOP = (f"hooks/hooks.json#{event}[0].hooks[0]" for event in ("PreToolUse", "PostToolUse", "Stop"))
# What the fake trials run, per trial: the Stop hook never fires.
RUNS_PER_TRIAL = {"PreToolUse": 2, "PostToolUse": 1}
TRIALS = 10  # five cases, two attempts


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


def _bundle(tmp_path: Path, *, hooks: bool = True) -> Path:
    root = tmp_path / "bundle"
    _prepared(root)
    if hooks:
        (root / "hooks").mkdir()
        (root / "hooks/hooks.json").write_text(json.dumps(HOOKS), encoding="utf-8")
    return root


def _fire_staged_hooks(dataset: Path, job: Path, scratch: Path) -> None:
    """Run the staged census wrapper of each hook, as a harness would, into each with-arm trial's agent folder."""
    scratch.mkdir(exist_ok=True)
    for task in sorted(path for path in dataset.iterdir() if path.is_dir()):
        staged = task / "environment/skilleval"
        config = json.loads((staged / "native/claude-code/plugin/hooks/hooks.json").read_text(encoding="utf-8"))
        template = (staged / "hook_census.sh").read_text(encoding="utf-8")
        for trial in sorted(job.glob(f"{task.name}__attempt-*")):
            # The wrapper writes to /logs/agent in a container; point it at this trial's agent folder.
            script = scratch / f"{trial.name}.sh"
            script.write_text(
                template.replace("/logs/agent/", f"{trial / 'agent'}/"),
                encoding="utf-8",
            )
            for event, count in RUNS_PER_TRIAL.items():
                handler = config["hooks"][event][0]["hooks"][0]
                words = shlex.split(handler["command"])
                assert words[:2] == ["/bin/sh", "/skilleval/hook_census.sh"], words
                for _ in range(count):
                    outcome = subprocess.run(
                        ["/bin/sh", str(script), *words[2:]],
                        env={"PATH": os.environ["PATH"]},
                        capture_output=True,
                        timeout=15,
                        check=False,
                    )
                    assert outcome.returncode == (2 if event == "PostToolUse" else 0)


def _forge_census(job: Path) -> None:
    """What an agent could write itself: a census record in an arm that staged no census wrapper."""
    for trial in job.glob("*__attempt-*"):
        record = {"hook_id": "forged-hook", "event": "Stop", "exit_code": 0, "duration_ms": 1}
        (trial / "agent/skilleval-hook-census.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")


def _native_engine(monkeypatch, scratch: Path, *, fire: bool = True, forge: tuple[str, ...] = ()):
    """The shared offline engine, plus the hooks firing in the with arm and a record of each arm's agent.

    ``forge`` names the arms whose trials also get a census record the staged wrapper did not write.
    """
    launches = _offline_engine(monkeypatch)
    fake_launch = runner._run_harbor
    agents: dict[str, str | None] = {}

    def launch(**kwargs):
        outcome = fake_launch(**kwargs)
        variant = kwargs["job_name"].rsplit("-", 1)[-1]
        agents[variant] = kwargs.get("agent_import_path")
        job = kwargs["jobs_dir"] / kwargs["job_name"]
        if variant == "with" and fire:
            _fire_staged_hooks(kwargs["dataset"], job, scratch)
        if variant in forge:
            _forge_census(job)
        return outcome

    monkeypatch.setattr(runner, "_run_harbor", launch)
    return launches, agents


def _run(bundle: Path, results: Path, *extra: str):
    return CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(bundle), *ARGS, "--progress", "off", "--results-dir", str(results), *extra],
    )


def _run_dir(results: Path) -> Path:
    (run_dir,) = (path for path in (results / "bundle").iterdir() if path.is_dir() and not path.is_symlink())
    return run_dir


def _sections(run_dir: Path) -> dict[str, dict]:
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    return {section["key"]: section for section in snapshot["sections"]}


def test_a_native_run_loads_the_bundle_in_the_with_arm_only_and_counts_the_hooks_that_ran(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches, agents = _native_engine(monkeypatch, tmp_path / "census", forge=("without",))
    results = tmp_path / "results"
    digest = publication_source_digest(bundle)

    outcome = _run(bundle, results, "--plugin-load", "native")

    assert outcome.exit_code == 0, outcome.output
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert publication_source_digest(bundle) == digest
    # The with arm runs the native wrapper agent. The baseline arm stays ordinary.
    assert ":Native" in (agents["with"] or "")
    assert ":Native" not in (agents["without"] or "")
    run_dir = _run_dir(results)

    # The console says how the agent received the bundle.
    assert "Bundle loading (requested: native):" in outcome.output
    assert "  claude-code: native (claude-code-plugin-dir)" in outcome.output

    sections = _sections(run_dir)
    loading = {(row[2], row[3]): row[4] for row in sections["loading"]["rows"]}
    assert loading[("skill", "member")] == "loaded"
    assert loading[("skill", "support")] == "loaded"
    assert loading[("mcp", "fixture")] == "loaded"
    # The harness's startup event does not list hooks: the staged file was found, nothing more is known.
    assert loading[("hook", "hooks/hooks.json")] == "listed"
    assert sections["loading"]["notes"][-1].startswith("Staged is not loaded, and loaded is not behavior verified")
    assert ["claude-code loading", "native"] in sections["run"]["rows"]

    # The hook census rows are what the emitted census wrapper wrote.
    census = {row[2]: row for row in sections["hook_census"]["rows"]}
    assert census[PRE] == ["claude-code", "with_skill", PRE, "PreToolUse", 2 * TRIALS, 0, 0, 0, TRIALS]
    assert census[POST] == ["claude-code", "with_skill", POST, "PostToolUse", TRIALS, 0, TRIALS, 0, TRIALS]
    # A staged hook that never ran is listed with no runs instead of being left out.
    assert census[STOP] == ["claude-code", "with_skill", STOP, None, 0, 0, 0, 0, 0]
    notes = sections["hook_census"]["notes"]
    assert notes[0] == "claude-code/with_skill: 2 of 3 staged hooks ran; census recorded in 10 of 10 trials"
    assert "Best effort, not tamper-proof" in notes[-1]
    evidence = json.loads((run_dir / "plugin_runtime_evidence.json").read_text(encoding="utf-8"))
    persisted = evidence["agents"]["claude-code"]["with_skill"]["summary"]["hook_census"]
    assert persisted["total_runs"] == 3 * TRIALS and persisted["n_staged_hooks"] == 3
    # The baseline arm stages no census wrapper, so a record found there is not read.
    assert "hook_census" not in evidence["agents"]["claude-code"]["without_skill"]["summary"]
    assert "forged-hook" not in json.dumps(sections) and "forged-hook" not in (run_dir / "report.html").read_text(
        encoding="utf-8"
    )

    # The run's own report and card carry it.
    assert "Hook census" in (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Hook census" in (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("load", ["native", "auto"])
def test_native_loading_runs_a_bundle_that_contains_only_hooks(tmp_path, monkeypatch, load):
    bundle = _bundle(tmp_path)
    (bundle / ".claude-plugin/plugin.json").write_text(json.dumps({"name": "acceptance"}), encoding="utf-8")
    (bundle / "evals").mkdir()
    (bundle / "evals/evals.json").write_text(
        json.dumps([{"id": f"case-{index}", "prompt": f"Perform fixture task {index}."} for index in range(1, 6)]),
        encoding="utf-8",
    )
    shutil.rmtree(bundle / "skills")
    launches, agents = _native_engine(monkeypatch, tmp_path / "census")
    results = tmp_path / "results"
    digest = publication_source_digest(bundle)

    outcome = _run(bundle, results, "--plugin-load", load)

    assert outcome.exit_code == 0, outcome.output
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert ":Native" in (agents["with"] or "") and ":Native" not in (agents["without"] or "")
    assert publication_source_digest(bundle) == digest
    census = {row[2]: row for row in _sections(_run_dir(results))["hook_census"]["rows"]}
    assert census[PRE][4] == 2 * TRIALS
    assert census[POST][4] == TRIALS
    assert census[STOP][4] == 0


def test_hook_census_discloses_the_trial_scan_limit(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    _native_engine(monkeypatch, tmp_path / "census")
    monkeypatch.setattr(plugin_evidence, "MAX_TRIALS_PER_ARM", TRIALS - 1)
    results = tmp_path / "results"

    outcome = _run(bundle, results, "--plugin-load", "native")

    assert outcome.exit_code == 0, outcome.output
    run_dir = _run_dir(results)
    note = _sections(run_dir)["hook_census"]["notes"][0]
    assert "census recorded in 9 of 9 inspected trials" in note
    assert "1 expected trial not inspected" in note
    assert "truncated" in note
    evidence = json.loads((run_dir / "plugin_runtime_evidence.json").read_text(encoding="utf-8"))
    census = evidence["agents"]["claude-code"]["with_skill"]["summary"]["hook_census"]
    assert census["truncated"] is True


def test_long_hook_identifiers_link_staged_hooks_to_real_census_records(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, hooks=False)
    hook_path = Path("hooks", "a" * 100, "b" * 100, "c" * 35 + ".json")
    hook_file = bundle / hook_path
    hook_file.parent.mkdir(parents=True)
    hook_file.write_text(json.dumps(HOOKS), encoding="utf-8")
    manifest = bundle / ".claude-plugin/plugin.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["hooks"] = "./" + hook_path.as_posix()
    manifest.write_text(json.dumps(document), encoding="utf-8")
    _native_engine(monkeypatch, tmp_path / "census")
    results = tmp_path / "results"

    outcome = _run(bundle, results, "--plugin-load", "native")

    assert outcome.exit_code == 0, outcome.output
    section = _sections(_run_dir(results))["hook_census"]
    assert section["notes"][0].startswith("claude-code/with_skill: 2 of 3 staged hooks ran")
    assert len({row[2] for row in section["rows"]}) == len(section["rows"]) == 3
    assert sorted(row[4] for row in section["rows"]) == [0, TRIALS, 2 * TRIALS]


def test_the_saved_run_replays_the_hook_census_in_every_report_format(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    _native_engine(monkeypatch, tmp_path / "census")
    results = tmp_path / "results"
    assert _run(bundle, results, "--plugin-load", "native").exit_code == 0
    run_dir = _run_dir(results)
    shutil.rmtree(bundle)

    def forbidden(*_args, **_kwargs):
        pytest.fail("replay must not execute or probe anything")

    monkeypatch.setattr(runner, "_run_harbor", forbidden)
    monkeypatch.setattr(runtime_preflight, "probe_model", forbidden)
    monkeypatch.setattr(plugin_evidence, "probe_mcp_servers", forbidden)
    exports = tmp_path / "exports"
    replay = CliRunner().invoke(
        cli,
        ["tier3", "report-plugin", str(run_dir), "-r", "cli,json,html,markdown,sarif,benchmark", "-o", str(exports)],
    )

    assert replay.exit_code == 0, replay.output
    documents = {"cli": replay.output}
    for path in exports.iterdir():
        documents[path.name] = path.read_text(encoding="utf-8")
    assert len(documents) == 6, sorted(documents)
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    for name, document in documents.items():
        # Markdown formats escape brackets and underscores, so name each hook by the part they leave alone.
        assert "Hook census" in document, name
        assert "hooks/hooks.json#Stop" in document and "hooks/hooks.json#PreToolUse" in document, name
        assert "2 of 3 staged hooks ran" in document and "Best effort" in document, name
    exported = json.loads(next(text for name, text in documents.items() if name == "plugin-report.json"))
    assert exported["plugin_runtime"] == snapshot


def test_a_wrapper_run_of_the_same_bundle_stages_no_hook_and_shows_no_hook_table(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches, agents = _native_engine(monkeypatch, tmp_path / "census", fire=False, forge=("with", "without"))
    results = tmp_path / "results"

    outcome = _run(bundle, results)

    assert outcome.exit_code == 0, outcome.output
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert not any(":Native" in (path or "") for path in agents.values())
    assert "Bundle loading (requested: wrapper):" in outcome.output
    assert "  claude-code: wrapper\n" in outcome.output
    run_dir = _run_dir(results)
    sections = _sections(run_dir)
    # No hook was staged, so a census record in either arm is not read.
    assert "hook_census" not in sections
    assert "Hook census" not in (run_dir / "report.html").read_text(encoding="utf-8")
    assert "Hook census" not in (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")
    assert sections["loading"]["rows"] == []
    assert sections["loading"]["notes"] == ["No retained observations for this section."]


def test_a_native_run_of_a_bundle_without_hooks_has_no_hook_table(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, hooks=False)
    _native_engine(monkeypatch, tmp_path / "census", fire=False)
    results = tmp_path / "results"

    outcome = _run(bundle, results, "--plugin-load", "native")

    assert outcome.exit_code == 0, outcome.output
    run_dir = _run_dir(results)
    assert "hook_census" not in _sections(run_dir)
    assert "Hook census" not in (run_dir / "report.html").read_text(encoding="utf-8")
    evidence = json.loads((run_dir / "plugin_runtime_evidence.json").read_text(encoding="utf-8"))
    assert "hook_census" not in evidence["agents"]["claude-code"]["with_skill"]["summary"]


def test_a_native_run_whose_hooks_never_fire_lists_every_staged_hook_with_no_runs(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    _native_engine(monkeypatch, tmp_path / "census", fire=False)
    results = tmp_path / "results"

    assert _run(bundle, results, "--plugin-load", "native").exit_code == 0

    sections = _sections(_run_dir(results))
    rows = {row[2]: row for row in sections["hook_census"]["rows"]}
    assert set(rows) == {PRE, POST, STOP}
    assert all(row[4:] == [0, 0, 0, 0, 0] for row in rows.values())
    assert sections["hook_census"]["notes"][0] == (
        "claude-code/with_skill: 0 of 3 staged hooks ran; census recorded in 0 of 10 trials"
    )
