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


@pytest.mark.parametrize(
    "root_path",
    [
        r"C:\work\collection",
        "C:/work/collection",
        r"\\server\share\collection",
        r"\work\collection",
        r"C:collection\SKILL.md",
        "/work/collection",
    ],
)
def test_unowned_absolute_paths_remain_evidence_without_creating_member_cards(root_path):
    from skillevaluator.models.result import Finding, ValidationResult
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.reporting.json_reporter import JSONReporter

    labels = {".agents/skills/sample", ".claude/skills/sample"}
    member_path = r"C:\work\collection\.claude\skills\sample\SKILL.md"
    schema = ValidationResult(validator_name="Schema & Repository Governance")
    schema.add_success("skill_discovery", "Found two members", skill_count=2)
    for label in sorted(labels):
        schema.add_success(label, "Member schema checked")
    schema.add_finding(
        Finding(category="SCHEMA", severity="high", check_name="root_rule", message="Root finding", file_path=root_path)
    )
    schema.add_finding(
        Finding(
            category="SCHEMA",
            severity="medium",
            check_name="member_rule",
            message="Member advisory",
            file_path=f"[.claude/skills/sample] {member_path}",
            metadata={"collection_skill": ".claude/skills/sample"},
        )
    )
    block = {
        member_path: [
            {
                "harness": "codex",
                "display_name": "Codex",
                "status": "degraded",
                "artifact_type": "skill",
                "source_path": member_path,
                "coverage": "assessed",
                "discovery_complete": True,
                "findings": [{"id": "CX-ADVISORY", "effect": "advisory", "message": "Harness advisory"}],
                "listed": {},
                "catalog": {},
            }
        ]
    }
    harness = ValidationResult(validator_name="Harness Compatibility", metadata={"harness_compatibility": block})
    harness.add_success("harness_profile_evaluation", "Evaluated members")
    harness.add_finding(
        Finding(
            category="HARNESS",
            severity="low",
            check_name="loader_rule",
            message="Harness advisory",
            file_path=member_path,
        )
    )
    results = [schema, harness]
    payload = json.loads(JSONReporter(include_timestamp=False).render_all(results))
    assert not payload["overall_passed"]
    expected = {finding.finding_id: finding.file_path for result in results for finding in result.findings}
    documents = [
        HTMLReporter(explicit_skill_name="collection").render_all(results),
        render_retained_report(payload, skill_name="collection"),
    ]
    for html in documents:
        embedded = _embedded(html)
        assert set(embedded["skills"]) == labels
        assert embedded["harness_compatibility"] == block
        assert {
            finding["finding_id"]: finding["file_path"]
            for result in embedded["results"]
            for finding in result["findings"]
        } == expected
        owned = embedded["skills"][".claude/skills/sample"]["validators"][schema.validator_name]["findings"]
        assert [finding["check_name"] for finding in owned] == ["member_rule"]


@pytest.mark.parametrize("relative_path", ["sample/scripts/example.py", r"sample\scripts\example.py"])
def test_relative_finding_paths_keep_portable_member_ownership(relative_path):
    from skillevaluator.models.result import Finding, ValidationResult
    from skillevaluator.reporting.html import HTMLReporter
    from skillevaluator.reporting.json_reporter import JSONReporter

    result = ValidationResult(validator_name="Schema & Repository Governance")
    result.add_success("skill_discovery", "Found one member", skill_count=1)
    result.add_finding(
        Finding(
            category="SCHEMA",
            severity="high",
            check_name="member_rule",
            message="Member finding",
            file_path=relative_path,
        )
    )
    payload = json.loads(JSONReporter(include_timestamp=False).render_all([result]))
    documents = [
        HTMLReporter(explicit_skill_name="collection").render_all([result]),
        render_retained_report(payload, skill_name="collection"),
    ]
    for html in documents:
        assert set(_embedded(html)["skills"]) == {"sample"}
        assert not _embedded(html)["skills"]["sample"]["passed"]
