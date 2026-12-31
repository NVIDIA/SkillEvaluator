# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality thresholds remain binding when policies reclassify findings."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.reporting.console_ui import first_fix, summarize_tier1
from skillevaluator.reporting.json_reporter import JSONReporter
from skillevaluator.utils.rich_markup import strip_terminal_controls
from skillevaluator.validators.policy import ValidationPolicy, apply_policy
from skillevaluator.validators.quality_score import QualityScoreValidator


@pytest.fixture
def below_threshold_skill(tmp_path: Path) -> Path:
    skill = tmp_path / "minimal-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\n"
        "name: minimal-skill\n"
        "description: I can handle various things and stuff for your data documents and projects. "
        "This general tool processes files and helps your workflow.\n"
        "---\n"
        "Short content.\n\n"
        "## Instructions\n\n"
        "The paradigm is synergy and awareness.\n",
        encoding="utf-8",
    )
    return skill


def test_changing_quality_default_updates_library_and_plugin_gates(below_threshold_skill: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
from pathlib import Path
from skillevaluator import constants

constants.QUALITY_DEFAULT_MIN_SCORE = 67

from skillevaluator.tier1.commands import run_quality_check, run_validation
from skillevaluator.tier1.plugin_checks import _skill_checks
from skillevaluator.validators.quality_score import QualityScoreValidator

skill = Path(sys.argv[1])
results = [
    QualityScoreValidator().validate(skill),
    _skill_checks()['quality'].validate(skill),
    run_quality_check(skill)[0],
    run_validation(skill, checks='quality')[0],
]
print(json.dumps({
    'passed': [result.passed for result in results],
    'scores': [result.metadata['quality_scores']['overall_score'] for result in results],
    'explicit_override_passed': QualityScoreValidator(min_score=80).validate(skill).passed,
}))
""",
            str(below_threshold_skill),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "passed": [True, True, True, True],
        "scores": [69.5, 69.5, 69.5, 69.5],
        "explicit_override_passed": False,
    }


def test_raising_efficiency_severity_keeps_cli_minimum_score_failure(
    below_threshold_skill: Path, tmp_path: Path
) -> None:
    result = QualityScoreValidator(min_score=70).validate(below_threshold_skill)
    assert result.metadata["quality_scores"]["overall_score"] == 69.5
    assert not result.passed
    policy = tmp_path / "stricter-policy.yaml"
    policy.write_text("severity_overrides:\n  QUALITY.quality_efficiency: medium\n", encoding="utf-8")
    args = [
        "validate",
        str(below_threshold_skill),
        "--tiers",
        "1",
        "--checks",
        "quality",
        "--no-llm",
        "-r",
        "cli",
        "-o",
        str(tmp_path / "reports"),
    ]

    runner = CliRunner()
    default = runner.invoke(cli, args)
    stricter = runner.invoke(cli, [*args, "--policy", str(policy)])

    assert default.exit_code == 1, default.output
    assert stricter.exit_code == 1, stricter.output
    output = strip_terminal_controls(stricter.output)
    assert "[PASS] All validations passed" not in output
    assert "69.5/100 is below the required 70/100" in output


def test_pipeline_explains_minimum_score_failure(below_threshold_skill: Path) -> None:
    result = QualityScoreValidator(min_score=70).validate(below_threshold_skill)
    passed, rows = summarize_tier1([result])

    assert not passed
    fix_text = " ".join("".join(text for text, _style in row.segments) for row in rows if row.glyph != "✓")
    assert "".join(result.gate_failures[0].split()) in "".join(fix_text.split())
    fix = first_fix([result])
    assert fix is not None
    assert "69.5/100 is below the required 70/100" in fix[0][0]


@pytest.mark.parametrize(
    ("points", "detail"),
    [(3.1, "69.975/100"), (3.0000001, "before rounding"), (3, None)],
)
def test_quality_gate_when_score_rounds_to_minimum(
    below_threshold_skill: Path, tmp_path: Path, points: float, detail: str | None
) -> None:
    # Discoverability has 25% weight. Reducing this deduction from 5 to 3 raises 69.5 to exactly 70.
    config = tmp_path / "quality.yaml"
    config.write_text(f"discoverability:\n  purpose_heading:\n    points: {points}\n", encoding="utf-8")
    result = QualityScoreValidator(min_score=70, quality_config=config).validate(below_threshold_skill)

    assert result.metadata["quality_scores"]["overall_score"] == 70.0
    if detail is None:
        assert result.passed
        assert not result.gate_failures
    else:
        assert not result.passed
        assert result.gate_failures == [
            f"Quality score {detail} is below the required 70/100 in {below_threshold_skill / 'SKILL.md'}"
        ]


def test_json_report_includes_minimum_score_failure(below_threshold_skill: Path) -> None:
    result = QualityScoreValidator(min_score=70).validate(below_threshold_skill)
    data = json.loads(JSONReporter().render_all([result]))

    assert data["results"][0]["gate_failures"] == result.gate_failures


def test_json_report_omits_gate_failures_when_minimum_is_met(below_threshold_skill: Path) -> None:
    result = QualityScoreValidator(min_score=67).validate(below_threshold_skill)
    data = json.loads(JSONReporter().render_all([result]))

    assert "gate_failures" not in data["results"][0]


def test_quality_minimum_survives_recalculation(below_threshold_skill: Path) -> None:
    result = QualityScoreValidator(min_score=70).validate(below_threshold_skill)
    errors = list(result.errors)

    result.recalculate_from_findings()
    result.recalculate_from_findings()

    assert not result.passed
    assert result.errors == errors
    assert result.summary.errors == 1
    assert result.to_dict()["gate_failures"] == result.gate_failures


def test_lowering_all_quality_severities_does_not_disable_minimum(below_threshold_skill: Path) -> None:
    result = QualityScoreValidator(min_score=70).validate(below_threshold_skill)

    apply_policy([result], ValidationPolicy(severity_overrides={"QUALITY.*": Severity.INFO}))

    assert not result.passed


@pytest.mark.parametrize("merge_method", ["merge", "merge_with_prefix"])
def test_quality_minimum_survives_merged_results(below_threshold_skill: Path, merge_method: str) -> None:
    parent = ValidationResult()
    for min_score in (70, 80):
        child = QualityScoreValidator(min_score=min_score).validate(below_threshold_skill)
        if merge_method == "merge_with_prefix":
            parent.merge_with_prefix(child, "minimal-skill")
        else:
            parent.merge(child)

    apply_policy([parent], ValidationPolicy(severity_overrides={"QUALITY.quality_efficiency": Severity.MEDIUM}))

    assert not parent.passed
    assert len(parent.gate_failures) == 2
    assert parent.summary.errors == 2
    assert "required 70/100" in parent.errors[0]
    assert "required 80/100" in parent.errors[1]


def test_folder_average_does_not_hide_a_skill_below_minimum(below_threshold_skill: Path) -> None:
    good_skill = below_threshold_skill.parent / "good-skill"
    good_skill.mkdir()
    (good_skill / "SKILL.md").write_text(
        "---\n"
        "name: good-skill\n"
        "description: Converts CSV documents to JSON. Use when converting tabular files.\n"
        "version: 1.0.0\n"
        "metadata:\n"
        "  author: Test User <test@example.com>\n"
        "  tags: [csv, json]\n"
        "---\n"
        "## Purpose\n\nConvert tabular data.\n\n"
        "## Instructions\n\n1. Read the input file.\n2. Write the JSON output.\n\n"
        "## Examples\n\n```text\ninput.csv -> output.json\n```\n\n"
        "## Prerequisites\n\nNone.\n\n"
        "## Limitations\n\nOnly CSV files are supported.\n\n"
        "## Troubleshooting\n\nReport invalid input errors.\n",
        encoding="utf-8",
    )
    result = QualityScoreValidator(min_score=70).validate(below_threshold_skill.parent)
    assert result.metadata["quality_scores"]["overall_score"] > 70

    apply_policy([result], ValidationPolicy(severity_overrides={"QUALITY.quality_efficiency": Severity.MEDIUM}))

    assert not result.passed
    assert len(result.gate_failures) == 1
    assert result.gate_failures[0].startswith("[minimal-skill]")


def test_minimum_below_score_still_passes_after_policy(below_threshold_skill: Path) -> None:
    result = QualityScoreValidator(min_score=67).validate(below_threshold_skill)

    apply_policy([result], ValidationPolicy(severity_overrides={"QUALITY.quality_efficiency": Severity.MEDIUM}))

    assert result.passed
    assert "gate_failures" not in result.to_dict()


def test_quality_severity_waiver_still_passes_when_score_is_above_minimum(below_threshold_skill: Path) -> None:
    manifest = below_threshold_skill / "SKILL.md"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("name: minimal-skill", "name: Bad_Name"))
    result = QualityScoreValidator(min_score=0).validate(below_threshold_skill)
    assert not result.passed
    assert result.metadata["quality_scores"]["overall_score"] > 0

    apply_policy([result], ValidationPolicy(severity_overrides={"QUALITY.*": Severity.INFO}))

    assert result.passed
    assert result.errors == []


def test_policy_can_still_clear_a_severity_based_failure() -> None:
    result = ValidationResult(validator_name="SCHEMA")
    result.add_finding(
        Finding(
            category="SCHEMA",
            severity=Severity.HIGH,
            check_name="author_missing",
            message="Missing author",
            file_path="SKILL.md",
        )
    )

    apply_policy([result], ValidationPolicy(severity_overrides={"SCHEMA.author_missing": Severity.INFO}))

    assert result.passed
    assert result.errors == []


@pytest.mark.parametrize("resource_name", ["references", "assets"])
@pytest.mark.parametrize("with_script", [False, True])
def test_non_directory_resource_entries_do_not_crash_or_misclassify(
    tmp_path: Path, resource_name: str, with_script: bool
) -> None:
    skill = tmp_path / "demo-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo skill.\n---\n# Demo\n",
        encoding="utf-8",
    )
    if with_script:
        (skill / "scripts").mkdir()
        (skill / "scripts" / "run.py").write_text("print(1)\n", encoding="utf-8")
    (skill / resource_name).write_text("not a directory", encoding="utf-8")

    expected = "script-based" if with_script else "guide-only"
    assert QualityScoreValidator.detect_skill_type(skill) == expected
    result = QualityScoreValidator(min_score=0).validate(skill)
    assert result.metadata["quality_scores"]["skill_type"] == expected


def test_non_directory_resource_entry_skips_lib_resource_doc_check(tmp_path: Path) -> None:
    skill = tmp_path / "lib-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: lib-skill\ndescription: Library skill.\n---\n# Lib\n",
        encoding="utf-8",
    )
    pkg = skill / "mylib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("def helper() -> int:\n    return 1\n", encoding="utf-8")
    (skill / "assets").write_text("regular file named assets", encoding="utf-8")

    assert QualityScoreValidator.detect_skill_type(skill) == "lib-based"
    result = QualityScoreValidator(min_score=0).validate(skill)
    assert not any("assets" in finding.message for finding in result.findings)


def test_reference_checks_ignore_markdown_subdirs_and_unreadable_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    skill = tmp_path / "ref-dir-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: ref-dir-skill\ndescription: Skill with reference subdir.\n---\n# Demo\n",
        encoding="utf-8",
    )
    (skill / "fakepkg" / "__init__.py").mkdir(parents=True)
    refs_dir = skill / "references"
    (refs_dir / "doc.md").mkdir(parents=True)

    assert QualityScoreValidator.detect_skill_type(skill) == "guide-only"
    result = QualityScoreValidator(min_score=0).validate(skill)
    assert not any("Non-descriptive filename" in finding.message for finding in result.findings)

    original_iterdir = Path.iterdir

    def unreadable_refs(path: Path):
        if path == refs_dir:
            raise PermissionError("references not readable")
        return original_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", unreadable_refs)
    unreadable_result = QualityScoreValidator(min_score=0).validate(skill)
    assert unreadable_result.metadata["quality_scores"]["skill_type"] == "guide-only"
