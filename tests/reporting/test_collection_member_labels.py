# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Folder checks must describe the same members in native and retained reports."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.reporting.retained import render_retained_report


def _members(root: Path, *, duplicate: bool) -> list[Path]:
    fixture = (Path(__file__).parents[1] / "fixtures/skills/simple/SKILL.md").read_text()
    members = []
    for install, unique in ((".agents", "writer"), (".claude", "reviewer")):
        name = "sample" if duplicate else unique
        member = root / install / "skills" / name
        member.mkdir(parents=True)
        (member / "SKILL.md").write_text(fixture.replace("name: simple", f"name: {name}"))
        members.append(member)
    return members


def _embedded(html: str) -> dict:
    return json.loads(html.split('<script id="report-data" type="application/json">', 1)[1].split("</script>", 1)[0])


def _validate(root: Path, checks: str, output: Path) -> tuple[int, dict, list[dict]]:
    result = CliRunner().invoke(
        cli,
        [
            "validate",
            str(root),
            "--type",
            "skill",
            "--tiers",
            "1",
            "--checks",
            checks,
            "--harness",
            "codex",
            "--min-score",
            "0",
            "-r",
            "json,html",
            "-o",
            str(output),
        ],
    )
    payload = json.loads(next(output.glob("*.json")).read_text())
    native = next(output.glob("*.html")).read_text()
    retained = render_retained_report(payload, skill_name=root.name)
    return result.exit_code, payload, [_embedded(native), _embedded(retained)]


@pytest.mark.parametrize("duplicate", [False, True], ids=["unique", "duplicate"])
@pytest.mark.parametrize("checks", ["schema,harness", "schema,version,quality,lint,harness"])
def test_checks_share_member_cards_in_native_and_retained_reports(tmp_path, duplicate, checks):
    root = tmp_path / "collection"
    members = _members(root, duplicate=duplicate)
    labels = {member.relative_to(root).as_posix() if duplicate else member.name for member in members}
    exit_code, payload, documents = _validate(root, checks, tmp_path / "reports")
    assert exit_code == 0
    assert len(payload["harness_compatibility"]) == 2
    expected_validators = {"Schema & Repository Governance"}
    if "quality" in checks:
        expected_validators |= {"Semantic Version Validation", "QUALITY", "SCRIPT_LINT"}
    for document in documents:
        assert set(document["skills"]) == labels
        for skill in document["skills"].values():
            assert set(skill["validators"]) == expected_validators
            assert skill["passed"]
        if "quality" in checks:
            assert set(document["quality_scores"]) == labels


def test_mixed_member_findings_keep_their_validator_and_owner(tmp_path):
    root = tmp_path / "collection"
    first, second = _members(root, duplicate=True)
    manifest = first / "SKILL.md"
    manifest.write_text(manifest.read_text().replace("metadata:\n", "metadata:\n  version: not-semver\n"))
    scripts = second / "scripts"
    scripts.mkdir()
    (scripts / "example.py").write_text("print(12345)\n")
    exit_code, payload, documents = _validate(root, "schema,version,quality,lint,harness", tmp_path / "reports")
    assert exit_code == 1
    labels = [member.relative_to(root).as_posix() for member in (first, second)]
    version = next(row for row in payload["results"] if row["validator"] == "Semantic Version Validation")
    lint = next(row for row in payload["results"] if row["validator"] == "SCRIPT_LINT")
    assert not version["passed"] and lint["passed"]
    assert version["findings"] and all(
        finding["file_path"].startswith(f"[{labels[0]}]") for finding in version["findings"]
    )
    assert lint["findings"] and all(finding["file_path"].startswith(f"[{labels[1]}]") for finding in lint["findings"])
    for document in documents:
        assert set(document["skills"]) == set(labels)
        failing, passing = (document["skills"][label] for label in labels)
        assert not failing["passed"] and passing["passed"]
        assert not failing["validators"]["Semantic Version Validation"]["passed"]
        assert not failing["validators"]["SCRIPT_LINT"]["findings"]
        assert passing["validators"]["SCRIPT_LINT"]["passed"]
        assert not passing["validators"]["Semantic Version Validation"]["findings"]


def test_single_member_collection_keeps_member_label_and_direct_skill_keeps_explicit_name(tmp_path):
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.validators.schema import SchemaValidator

    root = tmp_path / "collection"
    member = root / ".agents/skills/only"
    member.mkdir(parents=True)
    fixture = (Path(__file__).parents[1] / "fixtures/skills/simple/SKILL.md").read_text()
    (member / "SKILL.md").write_text(fixture.replace("name: simple", "name: only"))
    exit_code, _, documents = _validate(root, "schema,harness", tmp_path / "reports")
    assert exit_code == 0
    assert all(set(document["skills"]) == {"only"} for document in documents)
    direct = SchemaValidator().validate(member)
    direct_html = HTMLReporter(explicit_skill_name="explicit-name").render_all([direct])
    assert set(_embedded(direct_html)["skills"]) == {"explicit-name"}


@pytest.mark.parametrize("severity", ["high", "low"])
def test_member_lint_verdict_follows_current_policy(tmp_path, severity):
    from skillevaluator.models.result import Severity
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.reporting.json_reporter import JSONReporter
    from skillevaluator.tier1.commands import run_validation
    from skillevaluator.validators.policy import ValidationPolicy, apply_policy

    root = tmp_path / "collection"
    first, second = _members(root, duplicate=True)
    scripts = second / "scripts"
    scripts.mkdir()
    (scripts / "example.py").write_text("print(12345)\n")
    results = run_validation(root, checks="schema,lint", content_type="skill")
    lint = next(result for result in results if result.validator_name == "SCRIPT_LINT")
    assert lint.passed and lint.findings
    apply_policy(
        [lint], ValidationPolicy(source=root / "policy.yaml", severity_overrides={"SCRIPT_LINT.*": Severity.HIGH})
    )
    assert not lint.passed
    if severity == "low":
        apply_policy(
            [lint], ValidationPolicy(source=root / "policy.yaml", severity_overrides={"SCRIPT_LINT.*": Severity.LOW})
        )
        assert lint.passed
    payload = json.loads(JSONReporter(include_timestamp=False).render_all(results))
    documents = [
        HTMLReporter(explicit_skill_name="collection").render_all(results),
        render_retained_report(payload, skill_name="collection"),
    ]
    labels = [member.relative_to(root).as_posix() for member in (first, second)]
    for html in documents:
        skills = _embedded(html)["skills"]
        assert set(skills) == set(labels)
        assert skills[labels[0]]["passed"]
        assert skills[labels[1]]["passed"] is (severity == "low")
        assert skills[labels[1]]["validators"]["SCRIPT_LINT"]["passed"] is (severity == "low")
