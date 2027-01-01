# SPDX-License-Identifier: Apache-2.0
"""The Tier 3 command for a prepared runtime package: surface, run, refusals, failure and degradation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from skillevaluator import cli_plugin_evaluation
from skillevaluator.cli import cli
from skillevaluator.cli_plugin_evaluation import quote_argument
from skillevaluator.evaluation import EvaluationService, PluginOptions
from skillevaluator.publication_identity import publication_source_digest
from skillevaluator.tier3 import plugin_execution
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_public_plugin_workflow import _mcp_plugin, _plugin, _scored_run

NOT_OFFERED = (
    "--backend",
    "--skip-with-skill",
    "--autopilot",
    "--skill-workspace-mode",
    "--reuse-baseline",
    "--compare-to",
    "--copy-repo",
    "--include-skills",
)
SHARED = (
    "--agents",
    "--env-mode",
    "--environment-kwarg",
    "--skip-baseline",
    "--n-attempts",
    "--max-agent-tokens",
    "--max-judge-calls",
    "--max-attempts-total",
    "--max-cost-usd",
    "--price-file",
    "--pass-threshold",
    "--stop-on-pass",
    "--n-concurrent",
    "--max-agents",
    "--max-cases",
    "--model",
    "--agent-model",
    "--custom-dockerfile-mode",
    "--grading-mode",
    "--results-dir",
    "--harbor-keep-jobs",
    "--agent-runtime-preflight",
    "--tolerate-baseline-timeouts",
    "--timeout-multiplier",
    "--override-cpus",
    "--override-memory-mb",
    "--override-storage-mb",
    "--evaluated-source-repository",
    "--evaluated-source-revision",
    "--evaluator-container-revision",
    "--progress",
    "--progress-interval",
    "--verbose",
)
ADDED = ("--policy", "--profile", "--repo-root", "--block-on-incomplete", "--trial-retries")


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)


def _invoke(*args: str):
    return CliRunner().invoke(cli, ["tier3", "evaluate-plugin", *args, "-a", "opencode", "--progress", "off"])


def _option_names(output: str) -> set[str]:
    return {word.rstrip(",") for word in output.split() if word.startswith("-")}


def _fake_engine(monkeypatch, run_dir: Path, *, status: str = "succeeded") -> list[dict]:
    """Stand in for the Harbor engine: record what it was given and return a scored run."""
    _scored_run(run_dir)
    seen: list[dict] = []

    def engine(self, options, *, progress_reporter=None):
        seen.append(
            {
                "skill_path": options.skill_path,
                "has_skill_md": (options.skill_path / "SKILL.md").is_file(),
                "runtime": plugin_execution.active_runtime(),
                "results_dir": options.results_dir,
                "agents": options.agents,
            }
        )
        return {
            "execution_status": status,
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "agents": {"opencode": {"with_skill": {}}},
        }

    monkeypatch.setattr(EvaluationService, "evaluate", engine)
    return seen


def _no_engine(monkeypatch) -> None:
    def never(*_args, **_kwargs):
        pytest.fail("A refused run reached the engine")

    monkeypatch.setattr(EvaluationService, "evaluate", never)


def _policy(tmp_path: Path, document: dict) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


# Surface -----------------------------------------------------------------------------------------


def test_help_lists_the_shared_run_options_and_the_bundle_controls_and_omits_the_rest():
    outcome = CliRunner().invoke(cli, ["tier3", "evaluate-plugin", "--help"])

    assert outcome.exit_code == 0, outcome.output
    names = _option_names(outcome.output)
    assert set(SHARED + ADDED) <= names
    assert not names & set(NOT_OFFERED)
    # Tier 3 commands write to the run directory: exports go through report-plugin.
    assert not names & {"-r", "-o", "--report", "--output-dir"}
    assert "Usage: " in outcome.output and " PATH" in outcome.output.splitlines()[0]
    # The agent choices come from the skill command's own option, so its current help arrives with it.
    skill_help = CliRunner().invoke(cli, ["tier3", "evaluate", "--help"]).output
    assert "pi is experimental" in outcome.output and "pi is experimental" in skill_help
    # Hermes and Pi also run on NeMo Gym. Only the commands that take --backend say so, and this one does not.
    doctor_help = CliRunner().invoke(cli, ["tier3", "doctor", "--help"]).output
    plugin, skill, doctor = (" ".join(text.split()) for text in (outcome.output, skill_help, doctor_help))
    agents = "hermes is experimental; pi is experimental). Harbor Hermes requires Docker and NVIDIA Build. "
    gym = "NeMo Gym uses its configured model endpoint. "
    assert agents + gym in skill and agents + gym in doctor
    assert agents + "Default follows the provider" in plugin and "NeMo Gym" not in plugin


@pytest.mark.parametrize(
    ("load", "config", "flags", "install"),
    [
        ("wrapper", "", [], True),
        ("wrapper", "", ["--skip-skill-deps"], False),
        ("native", "plugin:\n  skip_skill_deps: true\n", [], False),
        ("native", "plugin:\n  skip_skill_deps: true\n", ["--install-skill-deps"], True),
    ],
)
def test_plugin_skill_dependencies_in_generated_images(tmp_path, monkeypatch, load, config, flags, install):
    from skillevaluator.tier3.harbor import runner
    from tier3.test_private_comparison_engine_acceptance import _harbor_result
    from tier3.test_private_runtime_report_acceptance import _offline_engine

    _offline_engine(monkeypatch)
    root = _plugin(tmp_path / "plugin")
    if config:
        (root / "evals").mkdir()
        (root / "evals/config.yml").write_text("schema_version: 1\n" + config)
    for version, name in enumerate(("a", "b"), start=1):
        skill = root / "skills" / name
        (skill / "scripts").mkdir(parents=True)
        (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Fixture.\n---\nBody.\n")
        (skill / "scripts/requirements.txt").write_text(f"conflicting=={version}\n")
        (skill / "scripts/apt-packages.txt").write_text("extra-library\n")
    images = {}

    def launch(**kwargs):
        tasks = [path for path in kwargs["dataset"].iterdir() if path.is_dir()]
        arm = kwargs["job_name"].rsplit("-", 1)[-1]
        images[arm] = (tasks[0] / "environment/Dockerfile").read_text()
        _harbor_result(kwargs["jobs_dir"] / kwargs["job_name"], tasks, kwargs["n_attempts"])
        return True, ""

    monkeypatch.setattr(runner, "_run_harbor", launch)
    args = [
        "tier3",
        "evaluate-plugin",
        str(root),
        "--agents",
        "claude-code",
        "--plugin-load",
        load,
        "--no-agent-runtime-preflight",
        "--progress",
        "off",
        *flags,
    ]
    outcome = CliRunner().invoke(cli, args)
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    for requirement in ("conflicting==1", "conflicting==2", "extra-library"):
        assert (requirement in images["with"]) is install
        assert requirement not in images["without"]
    assert all("ragas~=" in image for image in images.values())


def test_the_command_is_listed_under_tier3_only():
    tier3_help = CliRunner().invoke(cli, ["tier3", "--help"]).output
    top_help = CliRunner().invoke(cli, ["--help"]).output

    assert "evaluate-plugin" in tier3_help
    assert "evaluate-plugin" not in top_help
    assert CliRunner().invoke(cli, ["evaluate-plugin", "--help"]).exit_code != 0


def test_the_skill_commands_are_unchanged(tmp_path):
    skill_help = CliRunner().invoke(cli, ["tier3", "evaluate", "--help"])
    assert skill_help.exit_code == 0
    names = _option_names(skill_help.output)
    assert set(NOT_OFFERED) <= names
    assert not names & {"--policy", "--profile", "--repo-root", "--block-on-incomplete", "--trial-retries"}
    # A path still goes to the skill workflow.
    skill = tmp_path / "skill"
    skill.mkdir()
    workflow_help = CliRunner().invoke(cli, ["tier3", str(skill), "--help"])
    assert workflow_help.exit_code == 0
    assert "--skip-with-skill" in workflow_help.output and "--block-on-incomplete" not in workflow_help.output


def test_a_skill_run_does_not_reach_the_bundle_workflow(tmp_path, monkeypatch):
    skill = tmp_path / "skill"
    (skill / "evals").mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: skill\ndescription: Fixture.\n---\nBody.\n", encoding="utf-8")
    _fake_engine(monkeypatch, tmp_path / "results" / "skill" / "20261110_010001")

    def never(*_args, **_kwargs):
        pytest.fail("A skill run reached the bundle workflow")

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", never)
    outcome = CliRunner().invoke(cli, ["tier3", "evaluate", str(skill), "-a", "opencode", "--progress", "off"])

    assert outcome.exit_code == 0, outcome.output
    assert "Run directory:" not in outcome.output and "--results-dir" not in outcome.output


def test_tier3_validate_still_reads_a_bundle_as_a_skill(tmp_path):
    bundle = _plugin(tmp_path / "bundle")

    outcome = CliRunner().invoke(cli, ["tier3", "validate", str(bundle)])

    assert outcome.exit_code == 1
    assert "[MISSING] evals/" in outcome.output


# A run through the fake engine -------------------------------------------------------------------


@pytest.mark.parametrize("given", ["root", "manifest", "dot"])
def test_a_run_prepares_a_private_wrapper_and_leaves_the_authored_tree_unchanged(tmp_path, monkeypatch, given):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / "bundle" / "20261110_010001"
    seen = _fake_engine(monkeypatch, run_dir)
    digest = publication_source_digest(bundle)
    target = {"root": bundle, "manifest": bundle / ".claude-plugin/plugin.json", "dot": Path()}[given]
    if given == "dot":
        monkeypatch.chdir(bundle)

    outcome = _invoke(str(target), "--results-dir", str(results))

    assert outcome.exit_code == 0, outcome.output
    assert len(seen) == 1
    wrapper = seen[0]
    # The engine ran on the temporary wrapper, never on the authored tree, with the private runtime active.
    assert wrapper["skill_path"] != bundle and wrapper["has_skill_md"] and wrapper["runtime"] is not None
    assert not wrapper["skill_path"].exists() and plugin_execution.active_runtime() is None
    assert wrapper["agents"] == "opencode"
    assert (run_dir / "plugin_runtime_report.json").is_file()
    assert publication_source_digest(bundle) == digest
    assert f"Run directory: {run_dir}" in outcome.output
    assert f"--results-dir {quote_argument(results)}" in outcome.output
    for name in ("view", "compare", "history"):
        hint = f"skillevaluator tier3 {name} {quote_argument(bundle)} --results-dir {quote_argument(results)}"
        assert hint in outcome.output
    assert f"skillevaluator tier3 report-plugin {quote_argument(run_dir)} " in outcome.output
    assert f"HTML report: {run_dir / 'report.html'}" in outcome.output


def _report_snapshot(html):
    embedded = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert embedded is not None
    return json.loads(embedded[1])


def test_view_rebuilds_the_same_static_observations_without_the_bundle_source(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, run_dir)
    monkeypatch.setattr("webbrowser.open", lambda _uri: None)

    outcome = _invoke(str(bundle), "--results-dir", str(results))
    assert outcome.exit_code == 0, outcome.output
    report = run_dir / "report.html"
    original = _report_snapshot(report.read_text(encoding="utf-8"))
    assert original["plugin_static"]["status"] == "passed"
    assert {section["key"] for section in original["plugin_static"]["sections"]} >= {"manifests", "inventory"}
    retained = (run_dir / "plugin_static_report.json").read_bytes()
    assert len(retained) <= 256 * 1024
    record = json.loads(retained)
    assert record["snapshot"] == original["plugin_static"]
    assert record["binding"] == {"run_id": run_dir.name, "source": original["plugin_runtime"]["source"]}
    # Leave an empty folder for the CLI's target argument, with no manifest, members or dataset to read.
    bundle.rename(tmp_path / "archived-bundle")
    bundle.mkdir()
    report.unlink()

    outcome = CliRunner().invoke(cli, ["tier3", "view", str(bundle), "--results-dir", str(results)])
    assert outcome.exit_code == 0, outcome.output
    document = report.read_text(encoding="utf-8")
    rebuilt = _report_snapshot(document)
    assert rebuilt["plugin_static"] == original["plugin_static"]
    assert rebuilt["plugin_runtime"] == original["plugin_runtime"]
    assert 'id="plugin-static-inventory"' in document


@pytest.mark.parametrize("linked", [False, True])
def test_static_sidecar_cannot_change_a_saved_skill_into_a_bundle(tmp_path, monkeypatch, linked):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    bundle_run = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, bundle_run)
    monkeypatch.setattr("webbrowser.open", lambda _uri: None)
    outcome = _invoke(str(bundle), "--results-dir", str(results))
    assert outcome.exit_code == 0, outcome.output
    skill = tmp_path / "skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: skill\ndescription: Fixture.\n---\n# Skill\n", encoding="utf-8")
    skill_run = _scored_run(results / skill.name / bundle_run.name)
    retained = bundle_run / "plugin_static_report.json"
    copied = skill_run / retained.name
    if linked:
        try:
            copied.symlink_to(retained)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable")
    else:
        copied.write_bytes(retained.read_bytes())

    outcome = CliRunner().invoke(cli, ["tier3", "view", str(skill), "--results-dir", str(results)])
    assert outcome.exit_code == 0, outcome.output
    document = (skill_run / "report.html").read_text(encoding="utf-8")
    assert ">Skill evaluation<" in document
    assert ">Skill Lift<" in document
    assert ">Lift over baseline<" not in document
    assert "plugin_static" not in _report_snapshot(document)


@pytest.mark.parametrize("other_identity", ["run", "source"])
def test_view_ignores_a_static_snapshot_from_another_bundle_run(tmp_path, monkeypatch, other_identity):
    left = _plugin(tmp_path / "left" / "bundle")
    right = left if other_identity == "run" else _plugin(tmp_path / "right" / "bundle")
    if other_identity == "source":
        (right / "skills/a/SKILL.md").write_text("---\nname: a\ndescription: Right.\n---\nBody.\n", encoding="utf-8")
    results_a = tmp_path / "results-a"
    results_b = tmp_path / "results-b"
    run_a = results_a / left.name / "20261110_010001"
    run_b = results_b / right.name / ("20261110_010002" if other_identity == "run" else run_a.name)
    monkeypatch.setattr("webbrowser.open", lambda _uri: None)
    for bundle, results, run in ((left, results_a, run_a), (right, results_b, run_b)):
        _fake_engine(monkeypatch, run)
        outcome = _invoke(str(bundle), "--results-dir", str(results))
        assert outcome.exit_code == 0, outcome.output
    retained = "plugin_static_report.json"
    (run_b / retained).write_bytes((run_a / retained).read_bytes())
    (run_b / "report.html").unlink()

    outcome = CliRunner().invoke(cli, ["tier3", "view", str(right), "--results-dir", str(results_b)])
    assert outcome.exit_code == 0, outcome.output
    document = (run_b / "report.html").read_text(encoding="utf-8")
    recorded = _report_snapshot(document)
    assert "plugin_static" not in recorded
    assert recorded["plugin_runtime"]["run_id"] == run_b.name
    assert ">Plugin evaluation<" in document
    assert ">Lift over baseline<" in document
    assert "<li>Saved plugin static evidence is unavailable</li>" in document


@pytest.mark.parametrize("artifact", ["malformed", "oversized", "symlink"])
def test_invalid_static_snapshot_keeps_runtime_evidence_on_replay(tmp_path, monkeypatch, artifact):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, run_dir)
    monkeypatch.setattr("webbrowser.open", lambda _uri: None)
    outcome = _invoke(str(bundle), "--results-dir", str(results))
    assert outcome.exit_code == 0, outcome.output
    report = run_dir / "report.html"
    original = _report_snapshot(report.read_text(encoding="utf-8"))
    retained = run_dir / "plugin_static_report.json"
    if artifact == "symlink":
        outside = tmp_path / retained.name
        retained.rename(outside)
        try:
            retained.symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable")
    else:
        retained.write_bytes(b'{"sections":null}' if artifact == "malformed" else b" " * (256 * 1024 + 1))
    report.unlink()

    outcome = CliRunner().invoke(cli, ["tier3", "view", str(bundle), "--results-dir", str(results)])
    assert outcome.exit_code == 0, outcome.output
    document = report.read_text(encoding="utf-8")
    rebuilt = _report_snapshot(document)
    assert "plugin_static" not in rebuilt
    assert rebuilt["plugin_runtime"] == original["plugin_runtime"]
    assert "<li>Saved plugin static evidence is unavailable</li>" in document


def test_replay_sanitizes_static_cells_before_export_and_html(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, run_dir)
    monkeypatch.setattr("webbrowser.open", lambda _uri: None)
    outcome = _invoke(str(bundle), "--results-dir", str(results))
    assert outcome.exit_code == 0, outcome.output
    retained = run_dir / "plugin_static_report.json"
    record = json.loads(retained.read_bytes())
    section = next(item for item in record["snapshot"]["sections"] if item["key"] == "inventory")
    credential = "private-test-secret"
    markup = "<img src=x onerror=alert(1)>"
    section["rows"][0][1] = f'{markup}\x1b[31m API_KEY="{credential}"'
    retained.write_text(json.dumps(record), encoding="utf-8")
    report = run_dir / "report.html"
    report.unlink()

    outcome = CliRunner().invoke(cli, ["tier3", "view", str(bundle), "--results-dir", str(results)])
    assert outcome.exit_code == 0, outcome.output
    document = report.read_text(encoding="utf-8")
    assert markup not in document
    assert "&lt;img src=x onerror=alert(1)&gt;" in document
    assert credential not in document
    assert "\\u001b" not in json.dumps(_report_snapshot(document)["plugin_static"])


def test_policy_demoted_hook_credential_never_reaches_live_or_rebuilt_reports(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    seen = _fake_engine(monkeypatch, run_dir)
    monkeypatch.setattr("webbrowser.open", lambda _uri: None)
    credential = "Aa0" * 8
    command = f"/opt/x/hook.sh --key {credential}"
    hooks = bundle / "hooks" / "hooks.json"
    hooks.parent.mkdir()
    hooks.write_text(
        json.dumps(
            {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": command}]}]}}
        ),
        encoding="utf-8",
    )
    blocked = _invoke(str(bundle), "--results-dir", str(results))
    assert blocked.exit_code == 1 and "plugin_hook_inline_secret" in blocked.output and not seen

    policy = _policy(tmp_path, {"severity_overrides": {"PLUGIN_SCHEMA.plugin_hook_inline_secret": "medium"}})
    outcome = _invoke(str(bundle), "--results-dir", str(results), "--policy", str(policy))
    assert outcome.exit_code == 0, outcome.output
    assert len(seen) == 1
    report = run_dir / "report.html"
    live = report.read_text(encoding="utf-8")
    saved = (run_dir / "plugin_static_report.json").read_text(encoding="utf-8")
    section = next(item for item in json.loads(saved)["snapshot"]["sections"] if item["key"] == "hooks")
    assert "inline_secret" in section["rows"][0][section["columns"].index("Flags")]
    assert credential not in live
    assert credential not in saved
    report.unlink()

    outcome = CliRunner().invoke(cli, ["tier3", "view", str(bundle), "--results-dir", str(results)])
    assert outcome.exit_code == 0, outcome.output
    rebuilt = report.read_text(encoding="utf-8")
    assert 'id="plugin-static-hooks"' in rebuilt
    assert credential not in rebuilt


def test_live_bundle_report_keeps_static_preflight_when_runtime_projection_fails(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, run_dir)

    def missing_runtime(*args, **kwargs):
        raise ValueError("Fixture has no passive runtime observations")

    monkeypatch.setattr("skillevaluator.reporting.plugin_runtime.project_plugin_runtime", missing_runtime)
    outcome = _invoke(str(bundle), "--results-dir", str(results))

    assert outcome.exit_code == 0, outcome.output
    document = (run_dir / "report.html").read_text(encoding="utf-8")
    retained = _report_snapshot(document)
    assert retained["plugin_static"]["status"] == "passed"
    assert "plugin_runtime" not in retained
    assert 'id="tab-tier3" class="tab-content active"' in document
    assert 'id="plugin-static-inventory"' in document


def test_bundle_report_opens_on_the_live_result_and_labels_passive_preflight(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, run_dir)

    outcome = _invoke(str(bundle), "--results-dir", str(results))

    assert outcome.exit_code == 0, outcome.output
    document = (run_dir / "report.html").read_text(encoding="utf-8")
    assert 'id="tab-tier3" class="tab-content active"' in document
    static_panel = document.split('id="tab-tier1"', 1)[1].split('id="tab-tier3"', 1)[0]
    assert 'id="plugin-static-inventory"' in static_panel
    assert "No check evidence was recorded" not in static_panel
    assert "No checks ran" not in document


def test_the_default_results_folder_is_the_bundles_and_the_hint_says_so(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    run_dir = bundle / "results" / "bundle" / "20261110_010001"
    seen = _fake_engine(monkeypatch, run_dir)

    outcome = _invoke(str(bundle))

    assert outcome.exit_code == 0, outcome.output
    assert seen[0]["results_dir"] == bundle / "results"
    assert f"--results-dir {quote_argument(bundle / 'results')}" in outcome.output


def test_manifest_input_selects_that_manifest_in_a_multi_client_bundle(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    manifest = bundle / ".codex-plugin/plugin.json"
    manifest.parent.mkdir()
    manifest.write_text('{"name": "codex-demo"}', encoding="utf-8")
    run_dir = bundle / "results" / "bundle" / "20261110_010001"
    seen = _fake_engine(monkeypatch, run_dir)

    outcome = _invoke(str(manifest))

    assert outcome.exit_code == 0, outcome.output
    assert len(seen) == 1
    snapshot = json.loads((run_dir / "plugin_runtime_report.json").read_text(encoding="utf-8"))
    assert snapshot["source"]["manifest"] == ".codex-plugin/plugin.json"
    assert f"skillevaluator tier3 view {quote_argument(bundle)}" in outcome.output


def test_the_environment_results_folder_is_used_and_named_in_the_hint(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv(ENV_RESULTS_DIR, str(elsewhere))
    seen = _fake_engine(monkeypatch, elsewhere / "bundle" / "20261110_010001")

    outcome = _invoke(str(bundle))

    assert outcome.exit_code == 0, outcome.output
    assert seen[0]["results_dir"] == elsewhere
    assert f"--results-dir {quote_argument(elsewhere)}" in outcome.output


def test_run_controls_reach_the_workflow_options(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    repo = tmp_path / "repo"
    repo.mkdir()
    policy = _policy(
        tmp_path,
        {"mcp": {"allowed_private_hosts": ["localhost"]}, "hooks": {"allowed_urls": ["https://hooks.example.test/"]}},
    )
    captured: list[PluginOptions] = []

    def evaluate_plugin(self, options, *, plugin_options=None, progress_reporter=None):
        captured.append(plugin_options)
        return {"execution_status": "succeeded"}

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", evaluate_plugin)
    outcome = _invoke(str(bundle), "--repo-root", str(repo), "--policy", str(policy), "--profile", "registry")

    assert outcome.exit_code == 0, outcome.output
    (options,) = captured
    assert options.repo_root == repo
    assert options.allowed_private_hosts == ("localhost",)
    assert options.hook_allowed_urls == ("https://hooks.example.test/",)
    assert options.policy is not None
    # Nothing else is decided here: loading, lift and probing stay with the authored config and the defaults.
    assert options.plugin_load is None and options.lift_mode is None and options.probe_mcp is None


def test_repo_root_reaches_the_static_checks(tmp_path, monkeypatch):
    from skillevaluator.validators import private_plugin_schema

    bundle = _plugin(tmp_path / "bundle")
    repo = tmp_path / "repo"
    repo.mkdir()
    roots = []
    original = private_plugin_schema.validate_inventory_schema

    def spy(inventory, **kwargs):
        roots.append(kwargs.get("repo_root"))
        return original(inventory, **kwargs)

    monkeypatch.setattr(private_plugin_schema, "validate_inventory_schema", spy)
    _fake_engine(monkeypatch, tmp_path / "results" / "bundle" / "20261110_010001")

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"), "--repo-root", str(repo))

    assert outcome.exit_code == 0, outcome.output
    assert roots == [repo]


# Refusals before any trial -----------------------------------------------------------------------


def test_a_blocking_static_finding_stops_the_run_before_the_engine(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    (bundle / ".claude-plugin/plugin.json").write_text(
        json.dumps({"name": "demo", "mcpServers": {"unsafe": {"command": "npx", "args": ["dangerous@latest"]}}}),
        encoding="utf-8",
    )
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 1
    assert "policy blocks runtime evaluation" in outcome.output


def test_a_broken_mcp_configuration_file_stops_the_run_before_the_engine(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    (bundle / ".mcp.json").write_text("{ not json", encoding="utf-8")
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 1
    assert "policy blocks runtime evaluation: mcp_config_file_invalid" in outcome.output


def test_a_policy_can_promote_a_finding_to_blocking(tmp_path, monkeypatch):
    # An unpinned package is a MEDIUM finding by default, so only the override makes it blocking.
    bundle = _mcp_plugin(tmp_path / "bundle", "some-package")
    results = tmp_path / "results"
    seen = _fake_engine(monkeypatch, results / "bundle" / "20261110_010001")
    assert _invoke(str(bundle), "--results-dir", str(results)).exit_code == 0 and len(seen) == 1

    policy = _policy(tmp_path, {"severity_overrides": {"MCP_DECLARATION.mcp_unpinned_package": "critical"}})
    outcome = _invoke(str(bundle), "--results-dir", str(results), "--policy", str(policy))

    assert outcome.exit_code == 1
    assert "policy blocks runtime evaluation: mcp_unpinned_package" in outcome.output
    assert len(seen) == 1


def test_a_policy_can_demote_a_blocking_finding(tmp_path, monkeypatch):
    # A floating package version is a HIGH finding by default.
    bundle = _mcp_plugin(tmp_path / "bundle", "some-package@latest")
    results = tmp_path / "results"
    seen = _fake_engine(monkeypatch, results / "bundle" / "20261110_010001")
    blocked = _invoke(str(bundle), "--results-dir", str(results))
    assert blocked.exit_code == 1 and "mcp_command_floating_version" in blocked.output and seen == []

    policy = _policy(tmp_path, {"severity_overrides": {"MCP_DECLARATION.*": "medium"}})
    outcome = _invoke(str(bundle), "--results-dir", str(results), "--policy", str(policy))

    assert outcome.exit_code == 0, outcome.output
    assert len(seen) == 1


def test_an_invalid_policy_is_refused_before_anything_runs(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    policy = _policy(tmp_path, {"mcp": {"allowed_private_hosts": ["169.254.169.254"]}})
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--policy", str(policy))

    assert outcome.exit_code == 1
    assert "cloud metadata" in outcome.output


def test_a_bundle_with_no_dataset_gets_bundle_guidance(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    (bundle / "skills/a/evals/evals.json").unlink()
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 1
    assert "evals/evals.json at the bundle root" in outcome.output
    assert "member skills" in outcome.output
    # The library message names an option this command does not have.
    assert "eval source" not in outcome.output


def test_an_oversized_evals_config_is_refused_before_the_engine(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    (bundle / "evals").mkdir()
    (bundle / "evals/config.yml").write_text("# " + "x" * 300_000 + "\nschema_version: 1\n", encoding="utf-8")
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code != 0
    assert "Cannot read bounded" in outcome.output


def test_a_linked_evals_config_is_refused_before_the_engine(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    (bundle / "evals").mkdir()
    outside = tmp_path / "outside.yml"
    outside.write_text("schema_version: 1\n", encoding="utf-8")
    try:
        (bundle / "evals/config.yml").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code != 0


def test_a_results_folder_inside_the_source_is_refused(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--results-dir", str(bundle / "out"))

    assert outcome.exit_code == 1
    assert "use an external --results-dir" in outcome.output


def test_a_cost_cap_without_a_price_file_is_refused(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    _no_engine(monkeypatch)

    outcome = _invoke(str(bundle), "--max-cost-usd", "1")

    assert outcome.exit_code == 2
    assert "--max-cost-usd requires --price-file" in outcome.output


# Failure and degradation -------------------------------------------------------------------------


def test_a_failed_engine_run_exits_1_and_still_says_where_it_was_kept(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    run_dir = tmp_path / "results" / "bundle" / "20261110_010001"
    _fake_engine(monkeypatch, run_dir, status="failed")

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 1
    assert f"Run directory: {run_dir}" in outcome.output
    snapshot = _report_snapshot((run_dir / "report.html").read_text(encoding="utf-8"))
    assert snapshot["plugin_runtime"]["execution_status"] == "failed"
    assert snapshot["plugin_static"]["status"] == "passed"


def test_a_failed_bundle_arm_is_named_in_the_report(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    results = tmp_path / "results"
    run_dir = results / bundle.name / "20261110_010001"
    _fake_engine(monkeypatch, run_dir, status="failed")
    path = run_dir / "opencode" / "with-skill" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary.update(execution_status="failed", execution_errors=["Agent timed out"], scored_attempts=0, scores={})
    path.write_text(json.dumps(summary), encoding="utf-8")

    outcome = _invoke(str(bundle), "--results-dir", str(results))

    assert outcome.exit_code == 1, outcome.output
    document = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "with-bundle unavailable" in document
    assert "with-skill unavailable" not in document


def test_a_run_that_failed_before_writing_a_run_directory_prints_no_read_later_hints(tmp_path, monkeypatch):
    def failed(self, options, *, plugin_options=None, progress_reporter=None):
        return {"error": ["No provider API key is configured"]}

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", failed)

    outcome = _invoke(str(_plugin(tmp_path / "bundle")))

    assert outcome.exit_code == 1
    assert "Read this run later" not in outcome.output and "tier3 view" not in outcome.output


def test_missing_tier3_dependencies_are_reported_plainly(tmp_path, monkeypatch):
    def missing(self, options, *, plugin_options=None, progress_reporter=None):
        raise ModuleNotFoundError("No module named 'harbor'", name="harbor")

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", missing)

    outcome = _invoke(str(_plugin(tmp_path / "bundle")))

    assert outcome.exit_code == 1
    assert "Tier 3 dependencies are not installed" in outcome.output


@pytest.mark.parametrize(
    ("load", "agent", "with_reference"),
    [
        ("wrapper", "opencode", False),
        ("wrapper", "claude-code", True),
        ("auto", "claude-code", True),
        ("native", "claude-code", True),
    ],
)
def test_a_package_with_nothing_to_run_is_refused_with_its_reasons(tmp_path, monkeypatch, load, agent, with_reference):
    bundle = tmp_path / "bundle"
    if with_reference:
        bundle.mkdir()
        manifest = {
            "name": "demo",
            "author": {"email": "dev@example.com"},
            "rules": {"refs": ["github::other/lib::rules::style.md"]},
        }
        (bundle / "agent_plugin.yaml").write_text(json.dumps(manifest), encoding="utf-8")
    else:
        (bundle / ".claude-plugin").mkdir(parents=True)
        (bundle / ".claude-plugin/plugin.json").write_text(json.dumps({"name": "demo"}), encoding="utf-8")
    _no_engine(monkeypatch)
    monkeypatch.setattr(
        "skillevaluator.tier3.plugin_prepare.stage_wrapper_skill",
        lambda *_args, **_kwargs: pytest.fail("A refused package reached staging"),
    )
    results = tmp_path / "results"

    outcome = CliRunner().invoke(
        cli,
        [
            "tier3",
            "evaluate-plugin",
            str(bundle),
            "--results-dir",
            str(results),
            "--plugin-load",
            load,
            "-a",
            agent,
            "--env-mode",
            "docker",
            "--progress",
            "off",
        ],
    )

    assert outcome.exit_code == 1, outcome.output
    assert not results.exists()
    message = " ".join(outcome.output.split())
    assert "present: none" in message
    if load == "native":
        assert f"--plugin-load native is not supported for {agent}" in message
        assert "no runnable component for this native adapter" in message
    else:
        assert "no runnable component for the selected loading mode and agents" in message
        assert f"load: {load}" in message and f"{agent}=wrapper" in message
    if with_reference:
        assert "rule reference 'github::other/lib::rules::style.md' was not staged (unresolved)" in message


def _incomplete_bundle(root: Path) -> Path:
    # A bundle-reference manifest: its packaged skill runs, but the rule outside the root is never staged.
    root = _plugin(root)
    (root / ".claude-plugin/plugin.json").unlink()
    manifest = {
        "name": "demo",
        "description": "Fixture.",
        "version": "1.0.0",
        "author": {"email": "dev@example.com"},
        "rules": {"refs": ["github::other/lib::rules::style.md"]},
    }
    (root / "agent_plugin.yaml").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_an_incomplete_package_prints_its_reasons_and_exits_0_by_default(tmp_path, monkeypatch):
    bundle = _incomplete_bundle(tmp_path / "bundle")
    _fake_engine(monkeypatch, tmp_path / "results" / "bundle" / "20261110_010001")

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"))

    assert outcome.exit_code == 0, outcome.output
    assert "Package status: INCOMPLETE" in outcome.output
    assert "github::other/lib::rules::style.md" in outcome.output
    assert "Pass --block-on-incomplete" in outcome.output


def test_block_on_incomplete_turns_the_same_run_into_a_failure(tmp_path, monkeypatch):
    bundle = _incomplete_bundle(tmp_path / "bundle")
    _fake_engine(monkeypatch, tmp_path / "results" / "bundle" / "20261110_010001")

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"), "--block-on-incomplete")

    assert outcome.exit_code == 1
    assert "Package status: INCOMPLETE" in outcome.output
    assert "--block-on-incomplete is set" in outcome.output


def test_a_complete_package_prints_no_incomplete_notice_even_with_the_gate(tmp_path, monkeypatch):
    bundle = _plugin(tmp_path / "bundle")
    _fake_engine(monkeypatch, tmp_path / "results" / "bundle" / "20261110_010001")

    outcome = _invoke(str(bundle), "--results-dir", str(tmp_path / "results"), "--block-on-incomplete")

    assert outcome.exit_code == 0, outcome.output
    assert "INCOMPLETE" not in outcome.output


def test_the_summary_never_prints_terminal_controls(tmp_path):
    import io

    from rich.console import Console

    from skillevaluator.cli_plugin_evaluation import print_run_summary

    stream = io.StringIO()
    console = Console(file=stream, force_terminal=False, color_system=None, width=40)
    result = {
        "run_dir": str(tmp_path / "results" / "bundle" / "20261110_010001"),
        "plugin_provenance": {"complete": False, "incomplete_reasons": ["rule \x1b[31mstyle.md\x1b[0m not staged"]},
    }

    print_run_summary(console, result, source=tmp_path / "bundle", block_on_incomplete=False)

    text = stream.getvalue()
    assert "\x1b" not in text
    assert "style.md not staged" in text


def test_windows_read_commands_quote_paths_for_powershell(monkeypatch):
    import io

    from rich.console import Console

    monkeypatch.setattr(cli_plugin_evaluation, "os", SimpleNamespace(name="nt"))
    stream = io.StringIO()
    console = Console(file=stream, force_terminal=False, color_system=None)
    source = Path("bundle&it's-ready")
    run_dir = Path("saved&runs") / "bundle" / "20261110_010001"

    cli_plugin_evaluation.print_run_summary(
        console, {"run_dir": str(run_dir)}, source=source, block_on_incomplete=False
    )

    text = stream.getvalue()
    assert "PowerShell" in text
    assert "skillevaluator tier3 view 'bundle&it''s-ready' --results-dir 'saved&runs'" in text
    assert f"skillevaluator tier3 report-plugin '{run_dir}' -r cli" in text
    assert quote_argument("bundle\u2019s results") == "'bundle\u2019\u2019s results'"
