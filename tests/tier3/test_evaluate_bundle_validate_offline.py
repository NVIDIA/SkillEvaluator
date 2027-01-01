# SPDX-License-Identifier: Apache-2.0
"""``validate`` asks Tier 3 of a bundle and gets the bundle workflow, driven through the real engine offline.

Only the Harbor launch, provider resolution, prerequisites and the model probe are faked, as the other
``test_evaluate_bundle_*_offline`` modules fake them. Tier 1, task emission, collection, the evidence observer
and every report writer are real. Nothing here shows that a live agent, a live Harbor run or a terminal that
draws the live view behaves the same: the view is not a terminal here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator import cli as cli_module
from skillevaluator.cli import cli
from skillevaluator.cli_plugin_evaluation import NO_DATASET_GUIDANCE
from skillevaluator.evaluation import EvaluationService
from skillevaluator.publication_identity import publication_source_digest
from skillevaluator.reporting.console_ui import ViewProgressReporter
from skillevaluator.tier3 import plugin_execution, results_location
from skillevaluator.tier3.harbor import runner
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--max-cases", "5"]


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)
    # A shell or a runner that forces colour must not change the text read below: Rich draws on a terminal that
    # FORCE_COLOR or TTY_COMPATIBLE declares, and NO_COLOR turns the colour off for good.
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("TTY_COMPATIBLE", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")


def _bundle(tmp_path: Path) -> Path:
    """The offline fixture bundle with a heading in each member skill, so Tier 1 passes."""
    root = tmp_path / "bundle"
    _prepared(root)
    for name in ("member", "support"):
        member = root / "skills" / name / "SKILL.md"
        member.write_text(member.read_text(encoding="utf-8") + "\n# Title\n", encoding="utf-8")
    return root


def _validate(target: Path, out: Path, *extra: str, reports: str = "json", checks: str = "schema"):
    # --checks schema keeps the scanners (and their installs) out of an offline test; the bundle's schema and
    # component checks run whatever --checks selects.
    return CliRunner().invoke(
        cli, ["validate", str(target), "--checks", checks, "--no-llm", *ARGS, "-r", reports, "-o", str(out), *extra]
    )


def _report(out: Path) -> dict:
    [path] = (path for path in out.glob("skillevaluator-output-*.json") if not path.name.endswith(".sarif.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def _run_dirs(results: Path) -> list[Path]:
    return sorted(path for path in (results / "bundle").iterdir() if path.is_dir() and not path.is_symlink())


def _never(*_args, **_kwargs):
    pytest.fail("the latest run was looked up: a bundle report reads the run the engine returned")


def test_validate_runs_the_bundle_workflow_for_tier_3_and_reports_the_exact_run(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    monkeypatch.setattr(results_location, "resolve_latest_results", _never)
    digest = publication_source_digest(bundle)
    out, results = tmp_path / "reports", tmp_path / "results"

    outcome = _validate(
        bundle, out, "--tiers", "1,2,3", "--results-dir", str(results), reports="json,html,markdown,sarif"
    )

    assert outcome.exit_code == 0, outcome.output
    # Both arms of the bundle workflow ran, and the authored tree is as it was.
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert publication_source_digest(bundle) == digest
    (run_dir,) = _run_dirs(results)
    for name in (SNAPSHOT, "plugin_runtime_evidence.json", "report.html", "tier3-benchmark.md", "result.json"):
        assert (run_dir / name).is_file(), name

    report = _report(out)
    tier3 = report["tier3"]
    assert tier3["execution_status"] == "succeeded" and tier3["agents_run"] == ["claude-code"]
    assert tier3["environment"] == "docker"
    assert Path(tier3["provenance"]["run_dir"]).resolve() == run_dir.resolve()
    # The combined report carries the run's own retained runtime evidence next to the Tier 1 inventory.
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    assert snapshot["status"] == "complete" and report["plugin_runtime"] == snapshot
    assert "plugin_static" in report
    assert report["gating"]["tiers"]["3"]["blocking"] is False
    assert report["tier3_applicability"]["source_kind"] == "plugin"
    # One source identity across the tiers: Tier 3 stamps the digest Tier 1 and Tier 2 do.
    targets = {entry["publication_target"]["skill_digest"] for entry in report["results"]}
    assert targets == {f"sha256:{digest}"}
    assert {entry["validator"] for entry in report["results"]} >= {"Tier 2 Deduplication", "AGENT_EVAL"}

    html = next(out.glob("*.html")).read_text(encoding="utf-8")
    assert "Component loading" in html and "With bundle" in html
    assert "With skill" not in html and "Skill Lift" not in html
    [combined] = [path for path in out.glob("*.md") if path.name != "BENCHMARK.md"]
    markdown = combined.read_text(encoding="utf-8")
    assert "Lift over baseline" in markdown and "Skill Lift" not in markdown
    assert "## Plugin runtime evidence" in markdown and "### Component loading" in markdown
    [sarif_path] = out.glob("*.sarif.json")
    sarif = json.loads(sarif_path.read_text(encoding="utf-8"))
    assert sarif["runs"][0]["properties"]["pluginRuntime"] == snapshot
    # validate adds its combined BENCHMARK.md card next to the run directory's own tier3-benchmark.md.
    assert (out / "BENCHMARK.md").is_file()
    # Tier 1 and Tier 2 are on the screen before the Tier 3 run starts.
    text = outcome.output
    assert (
        text.index("Tier 1 · Static & Security") < text.index("Tier 2 · Deduplication") < text.index("Tier 3: running")
    )


def test_a_second_run_with_the_default_results_folder_keeps_one_identity(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    digest = publication_source_digest(bundle)

    first = _validate(bundle, tmp_path / "first", "--tiers", "1,2,3")
    second = _validate(bundle, tmp_path / "second", "--tiers", "1,2,3")

    assert first.exit_code == second.exit_code == 0, (first.output, second.output)
    # The default folder is the bundle's own results/, which holds the first run when the second starts. It is
    # kept out of the tree's identity, so every tier of the second run still names the same source.
    assert len(_run_dirs(bundle / "results")) == 2 and len(launches) == 4
    assert publication_source_digest(bundle) == digest
    targets = {entry["publication_target"]["skill_digest"] for entry in _report(tmp_path / "second")["results"]}
    assert targets == {f"sha256:{digest}"}


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
def test_a_bundle_without_cases_is_dataset_required_and_blocks_only_on_request(tmp_path, monkeypatch, blocking):
    bundle = _bundle(tmp_path)
    shutil.rmtree(bundle / "skills" / "member" / "evals")
    launches = _offline_engine(monkeypatch)
    out = tmp_path / "reports"

    outcome = _validate(
        bundle,
        out,
        "--tiers",
        "1,3",
        "--results-dir",
        str(tmp_path / "results"),
        *(["--block-on-agent-eval"] * blocking),
    )

    assert launches == []
    assert outcome.exit_code == (1 if blocking else 0), outcome.output
    report = _report(out)
    assert report["gating"]["tiers"]["3"]["blocking"] is blocking
    # The console shortens the guidance; the report keeps it whole, in the words a bundle needs.
    assert report["tier3_applicability"]["reason_code"] == "eval_dataset_required"
    assert NO_DATASET_GUIDANCE in json.dumps(report["tier3"])
    assert not (bundle / "evals").exists() and not (bundle / "results").exists()


def test_root_evals_run_through_the_wrapper_not_as_a_skill(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    shutil.rmtree(bundle / "skills" / "member" / "evals")
    (bundle / "evals").mkdir()
    cases = [{"id": f"root-{index}", "prompt": f"Perform root task {index}."} for index in range(1, 6)]
    (bundle / "evals" / "evals.json").write_text(json.dumps(cases), encoding="utf-8")
    launches = _offline_engine(monkeypatch)
    digest = publication_source_digest(bundle)
    results = tmp_path / "results"

    outcome = _validate(bundle, tmp_path / "out", "--tiers", "1,3", "--results-dir", str(results))

    assert outcome.exit_code == 0, outcome.output
    # The root cases replace the member datasets: every task of every arm is one of them.
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert all(task.startswith("root-") for _variant, tasks in launches for task in tasks)
    # A skill-shaped run would have written its results into the authored tree, beside the dataset.
    assert not (bundle / "evals" / "results").exists() and publication_source_digest(bundle) == digest
    (run_dir,) = _run_dirs(results)
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    # The wrapper staged the bundle's parts: the member skills and its MCP server were in the with-bundle arm.
    sections = {section["key"]: section for section in snapshot["sections"]}
    assert {row[2] for row in sections["coverage"]["rows"]} >= {"skill:member", "skill:support", "mcp:fixture"}
    assert [row[0] for row in sections["mcp"]["rows"]] == ["fixture"]


def test_full_runs_the_bundle_workflow_without_autopilot(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    digest = publication_source_digest(bundle)

    def generated(*_args, **_kwargs):
        pytest.fail("a bundle never gets a generated dataset")

    monkeypatch.setattr(cli_module, "_ensure_autopilot_dataset", generated)

    outcome = _validate(bundle, tmp_path / "out", "--full", "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 0, outcome.output
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert not (bundle / "evals").exists() and publication_source_digest(bundle) == digest
    assert "plugin_runtime" in _report(tmp_path / "out")


def test_a_policy_blocked_bundle_skips_tier_3_and_never_reaches_the_engine(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    manifest = bundle / ".claude-plugin/plugin.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["mcpServers"] = {"unsafe": {"command": "npx", "args": ["dangerous@latest"]}}
    manifest.write_text(json.dumps(document), encoding="utf-8")
    launches = _offline_engine(monkeypatch)
    out = tmp_path / "reports"

    outcome = _validate(bundle, out, "--tiers", "1,3", "--results-dir", str(tmp_path / "results"))

    # Tier 1 blocks the gate; Tier 3 is asked anyway, refuses before any trial and says why.
    assert outcome.exit_code == 1, outcome.output
    assert launches == [] and not (tmp_path / "results").exists()
    report = _report(out)
    assert any("policy blocks runtime evaluation" in error for error in report["tier3"]["execution_errors"])
    assert next(entry for entry in report["results"] if entry["validator"] == "AGENT_EVAL")["skipped"] is True
    assert any(entry["validator"].startswith("Plugin Schema") and not entry["passed"] for entry in report["results"])


@pytest.mark.parametrize("tiers", [["--tiers", "1,2"], ["--tiers", "1"], []], ids=["tiers-12", "tiers-1", "default"])
def test_tier_1_and_2_only_and_default_runs_do_not_start_a_bundle_run(tmp_path, monkeypatch, tiers):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    digest = publication_source_digest(bundle)
    out = tmp_path / "reports"

    outcome = _validate(bundle, out, *tiers)

    assert outcome.exit_code == 0, outcome.output
    assert launches == [] and not (bundle / "results").exists()
    assert publication_source_digest(bundle) == digest
    assert "plugin_runtime" not in _report(out) and "tier3" not in _report(out)


def test_a_skill_target_still_runs_the_skill_engine_and_keeps_its_results_in_the_skill(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    skill = bundle / "skills" / "member"
    launches = _offline_engine(monkeypatch)

    def never(*_args, **_kwargs):
        pytest.fail("a skill target reached the bundle workflow")

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", never)
    out = tmp_path / "reports"

    outcome = _validate(skill, out, "--tiers", "1,3", "--no-autopilot")

    assert outcome.exit_code == 0, outcome.output
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert any((skill / "evals" / "results").iterdir()) and not (bundle / "results").exists()
    assert (out / "BENCHMARK.md").is_file() and "plugin_runtime" not in _report(out)


def _goals_met(monkeypatch) -> list[tuple[str, list[str]]]:
    """The offline engine, with every trial meeting its goal and security checks: the verdict of the run is pass."""
    launches = _offline_engine(monkeypatch)
    launch = runner._run_harbor

    def launch_with_goals_met(**kwargs):
        done = launch(**kwargs)
        for trial in (kwargs["jobs_dir"] / kwargs["job_name"]).iterdir():
            if not trial.is_dir():
                continue
            for name, rewards in (
                ("verifier/reward.json", lambda doc: doc),
                ("result.json", lambda doc: doc["verifier_result"]["rewards"]),
            ):
                path = trial / name
                document = json.loads(path.read_text(encoding="utf-8"))
                rewards(document).update(goal_accuracy=1.0, security=1.0)
                path.write_text(json.dumps(document), encoding="utf-8")
        return done

    monkeypatch.setattr(runner, "_run_harbor", launch_with_goals_met)
    return launches


@pytest.mark.parametrize("package", ["complete", "incomplete"])
def test_block_on_agent_eval_passes_a_good_run_and_fails_one_whose_package_is_incomplete(
    tmp_path, monkeypatch, package
):
    bundle = _bundle(tmp_path)
    launches = _goals_met(monkeypatch)
    if package == "incomplete":
        real = EvaluationService.evaluate_plugin

        def incomplete(self, *args, **kwargs):
            result = real(self, *args, **kwargs)
            provenance = {**result["plugin_provenance"], "complete": False}
            provenance["incomplete_reasons"] = ["a referenced rule was not staged"]
            return {**result, "plugin_provenance": provenance}

        monkeypatch.setattr(EvaluationService, "evaluate_plugin", incomplete)
    out = tmp_path / "reports"

    outcome = _validate(
        bundle, out, "--tiers", "1,3", "--results-dir", str(tmp_path / "results"), "--block-on-agent-eval"
    )

    # The same passing run, with the gate on: only what the package lacks makes it fail.
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    report = _report(out)
    assert report["tier3"]["verdict"] == "pass" and report["tier3"]["execution_status"] == "succeeded"
    assert report["gating"]["tiers"]["3"]["blocking"] is True
    assert outcome.exit_code == (0 if package == "complete" else 1), outcome.output


@pytest.mark.parametrize("fail_fast", [False, True], ids=["tier-2-runs", "fail-fast"])
def test_a_tier_1_scanner_finding_does_not_stop_the_paid_run_and_fail_fast_skips_only_tier_2(
    tmp_path, monkeypatch, fail_fast
):
    bundle = _bundle(tmp_path)
    member = bundle / "skills" / "member" / "SKILL.md"
    member.write_text(member.read_text(encoding="utf-8") + "\nSSN 219-09-9999 on file.\n", encoding="utf-8")
    launches = _offline_engine(monkeypatch)
    tier2: list[Path] = []
    monkeypatch.setattr(cli_module, "_run_dedup_or_skip", lambda path, **_kwargs: tier2.append(path) or [])
    out = tmp_path / "reports"

    outcome = _validate(
        bundle,
        out,
        *("--tiers", "1,2,3", "--results-dir", str(tmp_path / "results"), *(["--fail-fast"] * fail_fast)),
        checks="schema,pii",
    )

    # Tier 1 fails on the PII finding and the command exits 1, but the finding is not a policy block of the
    # workflow: both arms still launch and the run is scored. Only Tier 2 is skipped after the failure.
    assert outcome.exit_code == 1, outcome.output
    report = _report(out)
    assert any(entry["validator"] == "PII Scan" and not entry["passed"] for entry in report["results"])
    assert {variant for variant, _tasks in launches} == {"with", "without"}
    assert report["tier3"]["execution_status"] == "succeeded"
    assert len(tier2) == (0 if fail_fast else 1)
    assert ("skipped after Tier 1 failure (fail-fast)" in " ".join(outcome.output.split())) is fail_fast


@pytest.mark.parametrize("blocking", [False, True], ids=["advisory", "blocking"])
def test_an_authored_lift_mode_that_needs_the_baseline_skips_tier_3_and_the_command_line_one_is_refused(
    tmp_path, monkeypatch, blocking
):
    bundle = _bundle(tmp_path)
    (bundle / "evals").mkdir()
    (bundle / "evals/config.yml").write_text("schema_version: 1\nplugin:\n  lift_mode: both\n", encoding="utf-8")
    launches = _offline_engine(monkeypatch)
    out = tmp_path / "reports"
    args = ("--tiers", "1,3", "--skip-baseline", "--results-dir", str(tmp_path / "results"))
    refusal = "--skip-baseline cannot be combined with lift mode 'both'"

    authored = _validate(bundle, out, *args, *(["--block-on-agent-eval"] * blocking))
    flagged = _validate(bundle, tmp_path / "flagged", *args, "--lift-mode", "both")

    # The workflow reads the authored mode, after Tier 1: Tier 3 is a skip, which fails only on request.
    assert authored.exit_code == (1 if blocking else 0), authored.output
    report = _report(out)
    entry = next(entry for entry in report["results"] if entry["validator"] == "AGENT_EVAL")
    assert (entry["status"], entry["skipped"]) == (("failed", False) if blocking else ("skipped", True))
    assert any(
        error.startswith(f"Tier 3 live evaluation skipped: {refusal}") for error in report["tier3"]["execution_errors"]
    )
    # The same request on the command line is a usage error before any tier starts.
    assert flagged.exit_code == 2 and refusal in " ".join(flagged.output.split())
    assert not (tmp_path / "flagged").exists() and launches == []


def test_validate_refuses_non_boolean_should_trigger_before_launching_an_agent(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    dataset = bundle / "skills" / "member" / "evals" / "evals.json"
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    # Even a row outside the five-case selection is authored and is validated before any agent starts.
    cases.append({"id": "case-6", "prompt": "Perform fixture task 6.", "should_trigger": "false"})
    dataset.write_text(json.dumps(cases), encoding="utf-8")
    launches = _offline_engine(monkeypatch)

    outcome = _validate(
        bundle,
        tmp_path / "reports",
        "--tiers",
        "1,3",
        "--block-on-agent-eval",
        "--results-dir",
        str(tmp_path / "results"),
    )

    assert outcome.exit_code == 1, outcome.output
    assert launches == []
    assert "should_trigger must be true or false, got str." in " ".join(outcome.output.split())


def test_a_retry_of_the_run_leaves_the_live_view_polling(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    launches = _offline_engine(monkeypatch)
    asked: list[int] = []

    def setup_only_failure(_result):
        # The first attempt ends in a failure of the agent's setup alone, which --trial-retries runs again.
        asked.append(len(asked) + 1)
        return "the agent setup could not reach the network" if len(asked) == 1 else None

    monkeypatch.setattr(plugin_execution, "setup_only_failure", setup_only_failure)
    # Whether the poller was told to stop, read after each start that gave the reporter a poller.
    stopped: list[bool] = []

    class Recording(ViewProgressReporter):
        def start(self, plan):
            super().start(plan)
            if self._poller is not None:
                stopped.append(self._stop.is_set())

    monkeypatch.setattr(cli_module, "ViewProgressReporter", Recording)

    outcome = _validate(
        bundle,
        tmp_path / "reports",
        "--tiers",
        "1,3",
        "--trial-retries",
        "1",
        "--results-dir",
        str(tmp_path / "results"),
    )

    assert outcome.exit_code == 0, outcome.output
    # Both arms ran twice, and each attempt closed the reporter and started it again: the poller of the second
    # attempt must not be told to stop by the close of the first, or the case rows freeze for the whole retry.
    assert asked == [1, 2] and len(launches) == 4
    assert len(stopped) >= 2 and not any(stopped), stopped
    # The run said what it would retry once, before the first attempt, and the retry did not say it again.
    assert outcome.output.count("Setup retries: up to 1 (--trial-retries); each retry repeats every arm.") == 1
