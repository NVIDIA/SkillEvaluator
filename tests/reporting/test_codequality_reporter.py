# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the GitLab Code Quality JSON reporter."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.models import Finding, Severity, ValidationResult
from skillevaluator.reporting.codequality_reporter import CodeQualityReporter
from skillevaluator.tier1.commands import emit_reports

_TEXT_ANALYZER = Path(__file__).resolve().parents[2] / "src/skillevaluator/tier3/reference_skills/text-analyzer"


def _parse(document: str) -> list[dict]:
    payload = json.loads(document)
    assert isinstance(payload, list)
    return payload


def _finding(**kwargs: object) -> Finding:
    data = {
        "category": "QUALITY",
        "severity": Severity.HIGH,
        "check_name": "quality_correctness",
        "message": "Missing name in frontmatter",
        "file_path": "SKILL.md",
        "line_number": 2,
    }
    data.update(kwargs)
    return Finding(**data)  # type: ignore[arg-type]


def test_name_and_extension() -> None:
    reporter = CodeQualityReporter()
    assert reporter.name == "codequality"
    assert reporter.get_file_extension() == ".codequality.json"


def test_passing_quality_result_writes_empty_array() -> None:
    result = ValidationResult(validator_name="QUALITY")
    result.add_success("score_ok", "Quality score 92/100")
    document = CodeQualityReporter().render_all([result])
    assert document == "[]\n"
    assert _parse(document) == []


def test_finding_with_file_and_line_has_required_fields() -> None:
    result = ValidationResult(validator_name="QUALITY")
    finding = _finding(suggestion="Add a name field.")
    result.add_finding(finding)

    [issue] = _parse(CodeQualityReporter().render_all([result]))
    assert issue["description"].startswith("Missing name in frontmatter")
    assert "Add a name field." in issue["description"]
    assert issue["check_name"] == "quality_correctness"
    assert issue["fingerprint"] == finding.occurrence_id
    assert issue["fingerprint"].startswith("SEO-")
    assert issue["severity"] == "critical"
    assert issue["location"]["path"] == "SKILL.md"
    assert not issue["location"]["path"].startswith("./")
    assert issue["location"]["lines"]["begin"] == 2
    assert issue["engine_name"] == "SkillEvaluator"
    assert "\\" not in issue["location"]["path"]


def test_two_occurrences_have_distinct_fingerprints() -> None:
    result = ValidationResult(validator_name="SECRETS")
    first = _finding(check_name="secret", message="token", file_path="a.py", line_number=1)
    second = _finding(check_name="secret", message="token", file_path="b.py", line_number=1)
    result.add_finding(first)
    result.add_finding(second)
    assert first.finding_id == second.finding_id

    issues = _parse(CodeQualityReporter().render_all([result]))
    fingerprints = [issue["fingerprint"] for issue in issues]
    assert fingerprints == [first.occurrence_id, second.occurrence_id]
    assert fingerprints[0] != fingerprints[1]
    assert all(item.startswith("SEO-") for item in fingerprints)


def test_skill_wide_finding_has_location_path(tmp_path: Path) -> None:
    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: demo\n---\n", encoding="utf-8")
    result = ValidationResult(validator_name="DEPENDENCIES")
    result.add_finding(_finding(file_path="", line_number=7, check_name="python-vulnerability"))

    [issue] = _parse(CodeQualityReporter(workspace_root=tmp_path, scan_root=skill).render_all([result]))
    assert issue["location"]["path"] == "demo/SKILL.md"
    assert not issue["location"]["path"].startswith("./")
    assert issue["location"]["lines"]["begin"] == 1


def test_secret_like_message_is_redacted() -> None:
    result = ValidationResult(validator_name="SECRETS")
    result.add_finding(_finding(message="password=hunter2 in config", suggestion=None))
    [issue] = _parse(CodeQualityReporter().render_all([result]))
    assert "hunter2" not in issue["description"]
    assert "<redacted>" in issue["description"]


def test_document_is_utf8_list_without_bom() -> None:
    result = ValidationResult(validator_name="QUALITY")
    result.add_success("ok", "passed")
    raw = CodeQualityReporter().render_all([result]).encode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.endswith(b"\n")
    payload = json.loads(raw.decode("utf-8"))
    assert isinstance(payload, list)
    assert payload == []


def test_incomplete_skillspector_result_is_not_an_empty_pass() -> None:
    result = ValidationResult(validator_name="Security Scan")
    result.mark_scan_incomplete("skillspector")
    result.add_warning("skillspector not installed; install it to run the security scan")
    issues = _parse(CodeQualityReporter().render_all([result]))
    assert issues
    [issue] = issues
    assert issue["check_name"] == "incomplete/skillspector"
    assert issue["severity"] == "major"
    assert "skillspector not installed" in issue["description"]
    assert issue["location"]["path"]
    assert "lines" not in issue["location"]


def test_quality_check_cli_writes_codequality_file(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    result = CliRunner().invoke(cli, ["quality-check", str(_TEXT_ANALYZER), "-r", "codequality", "-o", str(reports)])
    path = reports / "skillevaluator-quality.codequality.json"
    assert path.is_file(), result.output
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, list)
    assert path.read_bytes()[:3] != b"\xef\xbb\xbf"
    assert result.exit_code == 0, result.output


def test_catalog_collision_with_codequality_is_a_usage_error(tmp_path: Path, monkeypatch) -> None:
    skill = tmp_path / "skill"
    skill.mkdir()
    reports = tmp_path / "reports"
    reports.mkdir()
    catalog = reports / "skillevaluator-similarity.codequality.json"
    catalog.write_text("catalog must survive\n", encoding="utf-8")

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("Similarity must not run when its catalog would be overwritten")

    monkeypatch.setattr("skillevaluator.tier2.commands.run_similarity_check", must_not_run)
    result = CliRunner().invoke(
        cli,
        [
            "similarity-check",
            str(skill),
            "--save-catalog",
            str(catalog),
            "-r",
            "codequality",
            "-o",
            str(reports),
        ],
    )
    assert result.exit_code == 2, result.output
    assert "Catalog path conflicts" in result.output
    assert catalog.read_text(encoding="utf-8") == "catalog must survive\n"


def test_blocking_gate_failure_is_critical() -> None:
    result = ValidationResult(validator_name="QUALITY")
    result.metadata["gate_failures"] = ["Quality score 40/100 is below the required 70/100"]
    result.passed = False
    [issue] = _parse(CodeQualityReporter().render_all([result]))
    assert issue["check_name"] == "gate_failure"
    assert issue["severity"] == "critical"
    assert "40/100" in issue["description"]
    assert issue["location"]["path"]


def test_plugin_render_pass_through_does_not_raise() -> None:
    from skillevaluator.reporting.plugin_runtime_render import _augment as augment_runtime
    from skillevaluator.reporting.plugin_static_render import _augment as augment_static

    reporter = CodeQualityReporter()
    document = reporter.render_all([ValidationResult(validator_name="SCHEMA")])
    assert augment_static(reporter, document, [], None, {"name": "plugin"}) == document
    assert augment_runtime(reporter, document, {"run_id": "run"}) == document


def test_windows_style_file_path_becomes_posix_relative(tmp_path: Path) -> None:
    skill = tmp_path / "skill"
    (skill / "scripts").mkdir(parents=True)
    result = ValidationResult(validator_name="QUALITY")
    result.add_finding(_finding(file_path="scripts\\run.py", line_number=4, check_name="lint"))
    [issue] = _parse(CodeQualityReporter(workspace_root=skill, scan_root=skill).render_all([result]))
    assert issue["location"]["path"] == "scripts/run.py"
    assert "\\" not in issue["location"]["path"]
    assert not issue["location"]["path"].startswith("./")
    assert issue["location"]["lines"]["begin"] == 4


def test_emit_reports_writes_codequality_file(tmp_path: Path) -> None:
    result = ValidationResult(validator_name="QUALITY")
    result.add_success("ok", "passed")
    output_dir = tmp_path / "reports"
    emit_reports(
        [result],
        report_formats=("codequality",),
        output_dir=output_dir,
        basename="skillevaluator-quality",
        announce_paths=False,
    )
    path = output_dir / "skillevaluator-quality.codequality.json"
    assert path.is_file()
    assert _parse(path.read_text(encoding="utf-8")) == []
