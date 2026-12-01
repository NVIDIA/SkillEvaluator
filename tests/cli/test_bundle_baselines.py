# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scoped baseline policy follows the exact bundle unit selected by the caller."""

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from skillevaluator import cli as cli_module
from skillevaluator.models.result import ValidationResult
from skillevaluator.tier1 import plugin_checks
from skillevaluator.tier1.commands import run_validation
from skillevaluator.validators.security import SecurityValidator, _inspect_skillspector_baseline


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_module, "_offer_scanner_install", lambda *_args: None)
    root = tmp_path / "bundle"
    manifest = root / ".claude-plugin/plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"name":"bundle"}', encoding="utf-8")
    for unit in (".", "skills/a", "skills/b"):
        directory = root / unit
        script = directory / "scripts/sample.py"
        script.parent.mkdir(parents=True)
        script.write_text("print('sample')\n", encoding="utf-8")
        if unit != ".":
            (directory / "SKILL.md").write_text(
                f"---\nname: {directory.name}\ndescription: Explain sample workflows.\n---\n\n# Sample\n",
                encoding="utf-8",
            )
    return root


def _baseline(path: Path, reason: str) -> Path:
    path.write_text(
        yaml.safe_dump(
            {"version": 2, "rules": [{"id": "PE3", "path": "scripts/sample.py", "reason": reason}]},
        ),
        encoding="utf-8",
    )
    return path


def _validate(path: Path, output: Path, *options: str):
    return CliRunner().invoke(
        cli_module.cli,
        [
            "validate",
            str(path),
            "--tiers",
            "1",
            "--checks",
            "security",
            "--no-llm",
            "-r",
            "json",
            "-o",
            str(output),
            *options,
        ],
    )


def test_bundle_baselines_apply_only_to_their_units_and_report_scope(bundle, tmp_path, monkeypatch):
    root_baseline = _baseline(bundle / "root-policy.yaml", "Reviewed only for the root")
    # A policy file can live in another unit. It is omitted from that unit's
    # scanner input while still used as policy for the unit explicitly selected.
    member_baseline = _baseline(bundle / "skills/b/member-policy.yaml", "Reviewed only for member a")
    scans = {}

    def scanner(validator, view):
        assert (view / "scripts/sample.py").is_file()
        assert not (view / "root-policy.yaml").exists()
        assert not (view / "member-policy.yaml").exists()
        policy = validator.skillspector_baseline
        scans[view.name] = yaml.safe_load(policy.read_text(encoding="utf-8"))["rules"][0]["reason"] if policy else None
        result = ValidationResult()
        if policy:
            result.metadata["skillspector_baseline"] = {"file": policy.name, "suppressed_findings": 1}
        return result

    monkeypatch.setattr(SecurityValidator, "_run_skillspector", scanner)
    output = tmp_path / "reports"
    invocation = _validate(
        bundle,
        output,
        "--skillspector-baseline-for",
        ".",
        str(root_baseline),
        "--skillspector-baseline-for",
        "skills/a",
        str(member_baseline),
    )

    assert invocation.exit_code == 0, invocation.output
    assert scans == {"bundle": "Reviewed only for the root", "a": "Reviewed only for member a", "b": None}
    report = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
    approved = [row["skillspector_baseline"] for row in report["results"] if "skillspector_baseline" in row]
    assert {entry["scan_unit"]: (entry["file"], entry["suppressed_findings"]) for entry in approved} == {
        ".": ("root-policy.yaml", 1),
        "skills/a": ("member-policy.yaml", 1),
    }
    assert root_baseline.is_file() and member_baseline.is_file()


def test_scoped_policy_remains_visible_to_pii_scan(bundle, monkeypatch):
    baseline = _baseline(bundle / "policy.yaml", "Reviewed")
    security_saw_policy, pii_saw_policy = [], []

    def security(_validator, view):
        security_saw_policy.append((view / baseline.name).is_file())
        return ValidationResult()

    def pii(_validator, view):
        pii_saw_policy.append((view / baseline.name).is_file())
        return ValidationResult()

    monkeypatch.setattr(SecurityValidator, "_run_skillspector", security)
    monkeypatch.setattr(SecurityValidator, "_scan_for_pii", pii)
    run_validation(
        bundle,
        checks="security,pii",
        content_type="plugin",
        skillspector_baselines={".": baseline},
        on_check=lambda _check: None,
    )

    assert security_saw_policy == [False, False, False]
    assert pii_saw_policy == [True, False, False]


@pytest.mark.parametrize("location", ["external", "omitted"])
def test_scoped_baseline_bytes_are_pinned_before_any_scan(bundle, tmp_path, monkeypatch, location):
    folder = tmp_path if location == "external" else bundle / "evals"
    folder.mkdir(exist_ok=True)
    original = _baseline(folder / "reviewed.yaml", "Reviewed")
    reviewed = original.read_bytes()
    receipt, error = _inspect_skillspector_baseline(original)
    assert error is None
    seen = {}

    def scanner(validator, view):
        if view.name == "bundle":
            _baseline(original, "Changed after validation started")
        policy = validator.skillspector_baseline
        result = ValidationResult()
        if policy:
            seen[view.name] = (policy.name, policy.read_bytes())
            result.metadata["skillspector_baseline"], _ = _inspect_skillspector_baseline(policy)
        return result

    monkeypatch.setattr(SecurityValidator, "_run_skillspector", scanner)
    results = run_validation(
        bundle,
        checks="security",
        content_type="plugin",
        skillspector_baselines={".": original, "skills/a": original},
        on_check=lambda _check: None,
    )

    assert seen == {"bundle": (original.name, reviewed), "a": (original.name, reviewed)}
    assert original.read_bytes() != reviewed
    assert {
        state["scan_unit"]: state["digest"]
        for result in results
        if (state := result.metadata.get("skillspector_baseline"))
    } == {".": receipt["digest"], "skills/a": receipt["digest"]}


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_scoped_baseline_rejects_a_linked_policy(bundle, tmp_path, monkeypatch, kind):
    original = _baseline(tmp_path / "reviewed.yaml", "Reviewed")
    linked = tmp_path / "linked.yaml"
    if kind == "symlink":
        linked.symlink_to(original)
    else:
        linked.hardlink_to(original)

    def scanner(*_args):
        pytest.fail("The security scanner started despite an unsafe baseline")

    monkeypatch.setattr(SecurityValidator, "_run_skillspector", scanner)
    invocation = _validate(bundle, tmp_path / "reports", "--skillspector-baseline-for", ".", str(linked))

    assert invocation.exit_code == 2, invocation.output
    assert "could not pin scoped skillspector baseline" in invocation.output.lower()
    assert linked.name in invocation.output


@pytest.mark.parametrize(
    ("alias", "reuse"),
    [("SKILLS/a/reviewed.yaml", False), ("skills/a/REVIEWED.YAML", True)],
)
def test_scoped_baseline_case_alias_uses_one_staged_policy(bundle, monkeypatch, alias, reuse):
    original = _baseline(bundle / "skills/a/reviewed.yaml", "Reviewed")
    reviewed = original.read_bytes()
    alternate = bundle / alias
    if not alternate.is_file() or not alternate.samefile(original):
        pytest.skip("This filesystem does not resolve case aliases")
    baselines = {"skills/a": alternate}
    if reuse:
        baselines["."] = original
    scans = {}
    snapshot = plugin_checks._snapshot

    def snapshot_before_source_change(*args, **kwargs):
        staged = snapshot(*args, **kwargs)
        _baseline(original, "Changed after staging")
        return staged

    def scanner(validator, view):
        policy = validator.skillspector_baseline
        scans[view.name] = ((view / original.name).exists(), policy)
        if policy is not None:
            assert policy.read_bytes() == reviewed
        return ValidationResult()

    monkeypatch.setattr(plugin_checks, "_snapshot", snapshot_before_source_change)
    monkeypatch.setattr(SecurityValidator, "_run_skillspector", scanner)
    results = run_validation(
        bundle,
        checks="security",
        content_type="plugin",
        skillspector_baselines=baselines,
        on_check=lambda _check: None,
    )

    assert all(result.passed and not result.is_incomplete for result in results)
    member_saw_policy, member_baseline = scans["a"]
    assert not member_saw_policy
    assert original.read_bytes() != reviewed
    assert member_baseline is not None and member_baseline.name == original.name
    if reuse:
        assert scans["bundle"][1] == member_baseline


@pytest.mark.parametrize(
    ("unit", "extra", "error"),
    [
        ("skills/missing", (), "unknown scan unit"),
        ("./skills/a", (), "unknown scan unit"),
        ("skills/a", ("--skillspector-baseline-for", "skills/a", "{baseline}"), "more than once"),
        ("skills/a", ("--skillspector-baseline", "{baseline}"), "cannot be combined"),
        ("skills/a", ("--hook-waivers", "{baseline}"), "cannot be combined"),
    ],
)
def test_invalid_bundle_baseline_options_do_not_scan(bundle, tmp_path, monkeypatch, *, unit, extra, error):
    baseline = _baseline(tmp_path / "reviewed.yaml", "Reviewed")

    def scanner(*_args):
        pytest.fail("An invalid baseline option reached the security scanner")

    monkeypatch.setattr(SecurityValidator, "_run_skillspector", scanner)
    invocation = _validate(
        bundle,
        tmp_path / "reports",
        "--skillspector-baseline-for",
        unit,
        str(baseline),
        *(value.format(baseline=baseline) for value in extra),
    )

    assert invocation.exit_code == 2, invocation.output
    assert error in invocation.output.lower()


def test_scoped_baseline_is_rejected_for_a_standalone_skill(bundle, tmp_path):
    baseline = _baseline(tmp_path / "reviewed.yaml", "Reviewed")
    invocation = _validate(
        bundle / "skills/a",
        tmp_path / "reports",
        "--skillspector-baseline-for",
        ".",
        str(baseline),
    )

    assert invocation.exit_code == 2, invocation.output
    assert "requires a plugin target" in invocation.output.lower()
