# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Diff two JSON reports by stable finding and occurrence IDs."""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
from io import StringIO
from pathlib import Path

import pytest
from click.testing import CliRunner
from rich.console import Console

from skillevaluator.cli import cli
from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.reporting import JSONReporter
from skillevaluator.reporting.report_diff import (
    ReportDiffError,
    SkillScoreDelta,
    _finding_occurrences,
    _split_label,
    diff_reports,
    load_report,
    reaches_threshold,
    render_json,
    render_text,
)
from skillevaluator.reporting.retained import RetainedReportError, retained_results
from skillevaluator.utils.structured_data import MAX_STRUCTURED_COLLECTION_ITEMS, load_bounded_json

_SKILL = "skills/my-skill/SKILL.md"


def _finding(
    check: str,
    message: str,
    *,
    category: str = "schema",
    severity: Severity = Severity.HIGH,
    path: str = _SKILL,
    line: int = 2,
) -> Finding:
    return Finding(
        category=category,
        severity=severity,
        check_name=check,
        message=message,
        file_path=path,
        line_number=line,
    )


def _stable() -> Finding:
    return _finding("name_consistency", "Directory name 'x' doesn't match the skill name")


def _other(*, line: int = 4) -> Finding:
    return _finding(
        "description_length",
        "Description is shorter than 20 characters",
        severity=Severity.LOW,
        line=line,
    )


def _extra() -> Finding:
    return _finding(
        "license_missing",
        "No license file",
        category="license",
        severity=Severity.MEDIUM,
        path="skills/my-skill/LICENSE",
        line=1,
    )


def _spread() -> Finding:
    return _finding(
        "name_consistency",
        "Directory name 'x' doesn't match the skill name",
        path="skills/my-skill/references/guide.md",
        line=3,
    )


def _findings(variant: str) -> list[Finding]:
    if variant == "remove":
        return [_stable()]
    rows = [_stable(), _other(line=9 if variant == "move" else 4)]
    if variant == "add":
        rows.append(_extra())
    if variant == "spread":
        rows.append(_spread())
    return rows


def _document(
    findings: list[Finding], *, score: float = 78, other_score: float = 90, version: str | None = None
) -> dict:
    """One report from two validator results, the shape ``-r json`` writes."""
    schema = ValidationResult(validator_name="Schema")
    quality = ValidationResult(validator_name="QUALITY")
    if findings:
        schema.add_finding(findings[0])
    for finding in findings[1:]:
        quality.add_finding(finding)
    quality.metadata["quality_scores"] = {
        "overall_score": score,
        "grade": "C",
        "skill_name": "my-skill",
        "skill_type": "instruction",
        "dimensions": {},
    }
    schema.metadata["quality_scores"] = {
        "overall_score": other_score,
        "grade": "A",
        "skill_name": "other-skill",
        "skill_type": "instruction",
        "dimensions": {},
    }
    document = json.loads(JSONReporter(include_timestamp=False).render_all([schema, quality]))
    if version is not None:
        document["version"] = version
    return document


def _text(diff) -> str:
    buffer = StringIO()
    render_text(diff, Console(file=buffer, highlight=False, emoji=False, force_terminal=False, width=200))
    return buffer.getvalue()


def _write(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.mark.parametrize(
    ("variant", "score", "new_count", "fixed_count", "unchanged_count"),
    [
        ("same", 78, 0, 0, 2),
        ("add", 78, 1, 0, 2),
        ("remove", 78, 0, 1, 1),
        ("move", 78, 0, 0, 2),
        ("spread", 78, 1, 0, 2),
        ("score", 84, 0, 0, 2),
    ],
)
def test_new_fixed_and_unchanged_locations(
    variant: str, score: float, new_count: int, fixed_count: int, unchanged_count: int
) -> None:
    diff = diff_reports(_document(_findings("same")), _document(_findings(variant), score=score))

    assert len(diff.new) == new_count
    assert len(diff.fixed) == fixed_count
    assert diff.unchanged_count == unchanged_count
    rendered = _text(diff)
    assert f"Findings: {new_count} new, {fixed_count} fixed, {unchanged_count} unchanged" in rendered
    assert f"Quality: my-skill 78 -> {score:g} ({score - 78:+g})" in rendered
    assert "Quality: other-skill 90 -> 90 (+0)" in rendered
    if variant == "spread":
        assert [(item.check_name, item.file_path, item.line_number) for item in diff.new] == [
            ("name_consistency", "skills/my-skill/references/guide.md", 3)
        ]
    if variant == "add":
        assert diff.new[0].severity == "medium"
        assert "license/license_missing" in rendered
        assert "No license file" in rendered


def test_one_sided_skill_score_is_null_and_omitted_from_the_text() -> None:
    base = _document(_findings("same"))
    new = _document(_findings("same"), score=84)
    for row in new["results"]:
        if isinstance(row.get("quality"), dict) and row["quality"].get("skill_name") == "other-skill":
            row.pop("quality")
    new["quality_summary"] = [item for item in new["quality_summary"] if item.get("skill_name") != "other-skill"]

    diff = diff_reports(base, new)
    payload = json.loads(render_json(diff))
    by_name = {item["name"]: item for item in payload["skills"]}

    assert by_name["my-skill"] == {"name": "my-skill", "base_score": 78, "new_score": 84}
    assert by_name["other-skill"]["base_score"] == 90
    assert by_name["other-skill"]["new_score"] is None
    assert "other-skill" not in _text(diff)
    assert "Quality: my-skill 78 -> 84 (+6)" in _text(diff)


def _catalog_document(alpha: float, beta: float) -> dict:
    """A folder catalog in the shape ``JSONReporter`` writes for ``-r json``.

    The collection average has no ``skill_name``. The reporter copies
    ``metadata["quality_scores_all"]`` onto the result as ``quality_all``, which
    is the per-skill list a saved catalog report actually contains.
    """
    quality = ValidationResult(validator_name="QUALITY")
    quality.metadata["quality_scores"] = {
        "overall_score": round((alpha + beta) / 2, 1),
        "grade": "C",
        "skill_count": 2,
        "dimensions": {},
    }
    quality.metadata["quality_scores_all"] = [
        {"skill_name": "alpha", "overall_score": alpha, "grade": "C"},
        {"skill_name": "beta", "overall_score": beta, "grade": "B"},
    ]
    document = json.loads(JSONReporter(include_timestamp=False).render_all([quality]))
    row = document["results"][0]
    assert "metadata" not in row
    assert "skill_name" not in row["quality"]
    assert [item["skill_name"] for item in row["quality_all"]] == ["alpha", "beta"]
    return document


def test_catalog_scores_pair_by_skill_name() -> None:
    diff = diff_reports(_catalog_document(70, 80.5), _catalog_document(74, 80.5))
    rendered = _text(diff)
    payload = json.loads(render_json(diff))

    assert [line for line in rendered.splitlines() if line.startswith("Quality:")] == [
        "Quality: alpha 70 -> 74 (+4)",
        "Quality: beta 80.5 -> 80.5 (+0)",
    ]
    assert payload["skills"] == [
        {"name": "alpha", "base_score": 70, "new_score": 74},
        {"name": "beta", "base_score": 80.5, "new_score": 80.5},
    ]


def test_duplicate_ids_count_once_and_keep_the_higher_severity() -> None:
    plain = _document(_findings("same"))
    duplicated = copy.deepcopy(plain)
    duplicated["finding_groups"].append(copy.deepcopy(duplicated["finding_groups"][0]))
    assert diff_reports(duplicated, duplicated).unchanged_count == diff_reports(plain, plain).unchanged_count

    base = _document(_findings("remove"))
    new = _document(_findings("add"))
    for group in new["finding_groups"]:
        if group["check_name"] == "license_missing":
            clone = copy.deepcopy(group)
            clone["severity"] = "critical"
            new["finding_groups"].append(clone)
            break
    added = [item for item in diff_reports(base, new).new if item.check_name == "license_missing"]

    assert len(added) == 1
    assert added[0].severity == "critical"
    assert reaches_threshold("weird", "critical") is True


def test_version_mismatch_warns_and_still_compares() -> None:
    base = _document(_findings("same"), version="1.2.0")
    new = _document(_findings("add"), version="1.3.0")
    diff = diff_reports(base, new)

    assert diff.version_warning is not None
    assert "1.2.0" in diff.version_warning
    assert "1.3.0" in diff.version_warning
    assert len(diff.new) == 1
    assert diff_reports(base, _document(_findings("same"), version="1.2.0")).version_warning is None
    assert diff.version_warning in _text(diff)


def test_locationless_group_still_diffs() -> None:
    base = {"version": "1", "finding_groups": []}
    new = {
        "version": "1",
        "finding_groups": [
            {
                "finding_id": "SEF-abc",
                "severity": "high",
                "category": "schema",
                "check_name": "name_consistency",
                "message": "missing location",
                "occurrences": [],
            }
        ],
    }

    diff = diff_reports(base, new)

    assert len(diff.new) == 1
    assert diff.new[0].occurrence_id == "SEF-abc"
    assert diff.unchanged_count == 0


def test_malformed_group_is_rejected() -> None:
    report = _document(_findings("same"))
    report["finding_groups"].append({"severity": "high"})

    with pytest.raises(ReportDiffError, match="finding_id"):
        diff_reports(report, report)


@pytest.mark.parametrize(
    ("payload", "needle"),
    [
        ("{", "cannot read report"),
        ('{"version": "1"}', "not a SkillEvaluator JSON report"),
        ("[]", "not a SkillEvaluator JSON report"),
        ('{"finding_groups": []}', "not a SkillEvaluator JSON report"),
        (
            '{"version": "1", "finding_groups": [], "results": [{"validator": "Schema", "status": []}]}',
            "result status must be a string",
        ),
    ],
)
def test_malformed_input_exits_2_with_one_line(tmp_path: Path, payload: str, needle: str) -> None:
    bad = tmp_path / "bad.json"
    good = tmp_path / "good.json"
    bad.write_text(payload, encoding="utf-8")
    _write(good, {"version": "1", "finding_groups": []})

    result = CliRunner().invoke(cli, ["report-diff", str(bad), str(good)])
    message = result.output.strip()

    assert result.exit_code == 2
    assert message
    assert "\n" not in message
    assert needle in message


def test_missing_and_non_file_input_exits_2(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    _write(good, {"version": "1", "finding_groups": []})

    missing = CliRunner().invoke(cli, ["report-diff", str(tmp_path / "missing.json"), str(good)])
    directory = CliRunner().invoke(cli, ["report-diff", str(tmp_path), str(good)])

    assert missing.exit_code == 2
    assert "\n" not in missing.output.strip()
    assert "cannot read report" in missing.output
    assert directory.exit_code == 2
    assert "\n" not in directory.output.strip()
    assert "not a regular file" in directory.output


def test_oversized_report_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "big.json"
    path.write_text('{"version": "1", "finding_groups": []}', encoding="utf-8")
    monkeypatch.setattr("skillevaluator.reporting.report_diff._MAX_REPORT_BYTES", 8)

    with pytest.raises(ReportDiffError, match="larger than 8 bytes"):
        load_report(path)


def test_read_stops_at_the_cap_when_stat_under_reports_the_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that grows after ``stat`` is still limited to the byte cap."""
    path = tmp_path / "grown.json"
    raw = b'{"version": "1", "finding_groups": []}' + b" " * 64
    path.write_bytes(raw)
    monkeypatch.setattr("skillevaluator.reporting.report_diff._MAX_REPORT_BYTES", 8)
    real_stat = Path.stat
    real_open = Path.open
    requested: list[int] = []

    class _Small:
        def __init__(self, mode: int) -> None:
            self.st_mode = mode
            self.st_size = 1

    class _Limited:
        def read(self, size: int = -1) -> bytes:
            requested.append(size)
            if size is None or size < 0:
                return raw
            return raw[:size]

        def __enter__(self) -> _Limited:
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

    def tiny_stat(self: Path, *args: object, **kwargs: object):
        info = real_stat(self, *args, **kwargs)
        return _Small(info.st_mode) if self == path else info

    def open_spy(self: Path, *args: object, **kwargs: object):
        return _Limited() if self == path else real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", tiny_stat)
    monkeypatch.setattr(Path, "open", open_spy)

    with pytest.raises(ReportDiffError, match="larger than 8 bytes"):
        load_report(path)

    assert requested == [9]


def test_report_string_longer_than_the_manifest_scalar_cap_still_loads(tmp_path: Path) -> None:
    """A Tier 3 report can carry a string past the 64 KiB manifest scalar cap."""
    path = tmp_path / "long.json"
    note = "x" * 70_000
    path.write_text(json.dumps({"version": "1.3.1", "finding_groups": [], "note": note}), encoding="utf-8")

    assert load_report(path)["note"] == note


def test_report_past_the_manifest_parse_defaults_still_loads_and_diffs(tmp_path: Path) -> None:
    """A report too large for the manifest defaults still loads and diffs.

    ``load_report`` raises the token, collection-item, and node limits to the
    16 MiB byte cap; the manifest defaults would reject this report three
    times over: more than 20,000 JSON tokens, more than 20,000 graph nodes,
    and a ``finding_groups`` list longer than 1,024 items.
    """
    count = 1_700
    assert count > MAX_STRUCTURED_COLLECTION_ITEMS
    report = {
        "version": "1",
        "finding_groups": [
            {
                "finding_id": f"SEF-{index:04d}",
                "severity": "low",
                "category": "schema",
                "check_name": "generated_check",
                "message": "generated finding",
                "occurrences": [],
            }
            for index in range(count)
        ],
    }
    path = tmp_path / "large.json"
    _write(path, report)

    with pytest.raises(ValueError):
        load_bounded_json(path.read_text(encoding="utf-8"))

    loaded = load_report(path)

    assert len(loaded["finding_groups"]) == count
    diff = diff_reports(loaded, loaded)
    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), count)


def test_duplicate_json_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text('{"version": "1", "version": "2", "finding_groups": []}', encoding="utf-8")

    with pytest.raises(ReportDiffError, match="cannot read report"):
        load_report(path)


@pytest.mark.parametrize(
    ("threshold", "severity", "exit_code"),
    [
        ("high", Severity.LOW, 0),
        ("high", Severity.HIGH, 1),
        ("high", Severity.CRITICAL, 1),
        (None, Severity.INFO, 0),
        (None, Severity.LOW, 1),
        ("info", Severity.INFO, 1),
        ("medium", Severity.MEDIUM, 1),
    ],
)
def test_fail_on_new_threshold(tmp_path: Path, threshold: str | None, severity: Severity, exit_code: int) -> None:
    base = tmp_path / "before.json"
    new = tmp_path / "after.json"
    _write(base, _document([_stable()]))
    _write(new, _document([_stable(), _finding("added_check", "Added after the baseline", severity=severity, line=8)]))
    args = ["report-diff", str(base), str(new), "--fail-on-new"]
    if threshold is not None:
        args += ["--min-severity", threshold]

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == exit_code, result.output
    assert "Findings: 1 new, 0 fixed, 1 unchanged" in result.output


@pytest.fixture
def diff_args(tmp_path: Path) -> list[str]:
    base, new = tmp_path / "before.json", tmp_path / "after.json"
    for path in (base, new):
        _write(path, {"version": "1", "finding_groups": []})
    return ["report-diff", str(base), str(new), "--json"]


@pytest.mark.parametrize("output", ["before.json", "after.json", "~/before.json", "{}/before.json", "{}/after.json"])
def test_json_preserves_inputs(
    tmp_path: Path, diff_args: list[str], output: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    inputs = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = CliRunner().invoke(cli, [*diff_args, output.format(tmp_path)])
    assert result.exit_code == 2 and "input report" in result.output
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == inputs


def test_json_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, diff_args: list[str]) -> None:
    import skillevaluator.reporting.base as reporting_base

    def refuse_write(descriptor: int, payload: bytes) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(reporting_base, "_write_all", refuse_write)

    destination = tmp_path / "diff.json"
    result = CliRunner().invoke(cli, [*diff_args, str(destination)])
    error_lines = [line for line in result.output.splitlines() if "cannot write diff" in line]

    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert error_lines == [f"Error: cannot write diff {destination}: No space left on device"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["after.json", "before.json"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="os.symlink is unavailable")
def test_json_output_refuses_symlinked_parent_directory(tmp_path: Path, diff_args: list[str]) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "diff.json"
    victim.write_text("keep me\n", encoding="utf-8")
    reports = tmp_path / "checkout" / "reports"
    reports.parent.mkdir()
    try:
        reports.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    result = CliRunner().invoke(cli, [*diff_args, str(reports / "diff.json")])

    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    assert "cannot write diff" in result.output
    assert "Unsafe report output path" in result.output
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert sorted(path.name for path in outside.iterdir()) == ["diff.json"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="os.symlink is unavailable")
def test_json_output_ignores_planted_temp_symlink(tmp_path: Path, diff_args: list[str]) -> None:
    destination = tmp_path / "diff.json"
    victim = tmp_path / "victim.txt"
    planted = tmp_path / ".diff.json.tmp"
    victim.write_text("keep me\n", encoding="utf-8")
    try:
        planted.symlink_to(victim)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    result = CliRunner().invoke(cli, [*diff_args, str(destination)])

    assert result.exit_code == 0, result.output
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert not destination.is_symlink()
    assert destination.is_file()
    expected = {"new": [], "fixed": [], "changed": [], "unchanged_count": 0, "warnings": [], "skills": []}
    assert json.loads(destination.read_text(encoding="utf-8")) == expected
    assert planted.is_symlink()
    assert planted.resolve() == victim.resolve()


def test_fail_on_new_accepts_options_before_report_paths(tmp_path: Path) -> None:
    base = tmp_path / "before.json"
    new = tmp_path / "after.json"
    _write(base, _document([_stable()]))
    _write(
        new, _document([_stable(), _finding("added_check", "Added after the baseline", severity=Severity.HIGH, line=8)])
    )

    bare = CliRunner().invoke(cli, ["report-diff", "--fail-on-new", str(base), str(new)])
    above = CliRunner().invoke(cli, ["report-diff", "--fail-on-new", "--min-severity", "critical", str(base), str(new)])

    assert bare.exit_code == 1, bare.output
    assert above.exit_code == 0, above.output


def test_min_severity_without_fail_on_new_is_a_usage_error(tmp_path: Path) -> None:
    base = tmp_path / "before.json"
    _write(base, _document([_stable()]))

    result = CliRunner().invoke(cli, ["report-diff", str(base), str(base), "--min-severity", "high"])

    assert result.exit_code == 2
    assert "--min-severity needs --fail-on-new" in result.output


@pytest.mark.parametrize(
    ("fixed_severity", "gate"),
    [
        (Severity.LOW, ["--fail-on-new"]),
        (Severity.HIGH, ["--fail-on-new", "--min-severity", "high"]),
    ],
)
def test_fixed_findings_do_not_fail_the_gate(tmp_path: Path, fixed_severity: Severity, gate: list[str]) -> None:
    """A fixed finding at or above the threshold must not trip the gate."""
    base = tmp_path / "before.json"
    new = tmp_path / "after.json"
    fixed = _finding("description_length", "Description is shorter than 20 characters", severity=fixed_severity, line=4)
    _write(base, _document([_stable(), fixed]))
    _write(new, _document([_stable()]))

    result = CliRunner().invoke(cli, ["report-diff", str(base), str(new), *gate])

    assert result.exit_code == 0, result.output
    assert "Findings: 0 new, 1 fixed, 1 unchanged" in result.output
    assert "Fixed" in result.output
    assert "New" not in result.output


def test_moved_line_stays_unchanged_and_an_extra_line_in_that_file_is_new() -> None:
    base = _document([_stable(), _other(line=4)])
    new = _document([_stable(), _other(line=9), _other(line=30)])

    diff = diff_reports(base, new)

    assert diff.unchanged_count == 2
    assert [item.line_number for item in diff.new] == [30]
    assert diff.fixed == ()


def _checkout(root: str, *, extra: bool = False) -> dict:
    skill = f"{root}/team-a/helper/SKILL.md"
    rows = [
        _stable_at(skill, 2),
        _finding("description_length", "Short", severity=Severity.LOW, path=f"{root}/team-a/helper/SKILL.md", line=4),
        _finding("license_missing", "No license file", path=f"{root}/team-b/helper/SKILL.md", line=1),
    ]
    if extra:
        rows.append(_finding("license_missing", "No license file", path=f"{root}/team-a/helper/LICENSE", line=1))
    return _document(rows)


def _stable_at(path: str, line: int) -> Finding:
    return _finding("name_consistency", "Directory name 'x' doesn't match the skill name", path=path, line=line)


def test_same_scan_from_two_checkout_directories_is_unchanged() -> None:
    diff = diff_reports(_checkout("/work/base"), _checkout("/work/new"))

    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 3)

    spread = diff_reports(_checkout("/work/base"), _checkout("C:\\work\\new", extra=True))
    assert [(item.check_name, item.file_path) for item in spread.new] == [
        ("license_missing", "C:\\work\\new/team-a/helper/LICENSE")
    ]
    assert spread.fixed == ()


def test_cross_checkout_diff_keeps_lines_that_did_not_move() -> None:
    def scan(root: str, lines: list[int]) -> dict:
        skill = f"{root}/my-skill/SKILL.md"
        return _document([_finding("description_length", "Short", path=skill, line=line) for line in lines])

    same = diff_reports(scan("/work/base", [30]), scan("/work/base", [4, 30]))
    moved = diff_reports(scan("/work/base", [30]), scan("/work/new", [4, 30]))

    assert [item.line_number for item in same.new] == [4]
    assert [item.line_number for item in moved.new] == [4]
    assert (moved.fixed, moved.unchanged_count) == ((), 1)


def test_checkout_rewrite_is_not_inferred_when_the_reports_share_a_path() -> None:
    base = _document([_stable_at("/repo/skills/a/SKILL.md", 2), _stable_at("/repo/skills/b/SKILL.md", 2)])
    new = _document([_stable_at("/repo/skills/a/SKILL.md", 2), _stable_at("/repo/skills/c/SKILL.md", 2)])

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == ["/repo/skills/c/SKILL.md"]
    assert [item.file_path for item in diff.fixed] == ["/repo/skills/b/SKILL.md"]


def test_shared_absolute_path_on_any_file_cancels_the_checkout_vote() -> None:
    """One shared path cancels the vote, even when only the skill file moved root.

    The SKILL.md paths alone would carry a winning vote for the prefix change
    ``/work/base`` to ``/work/new``, but the two reports also share the same
    absolute ``notes.md`` path, so no rewrite is inferred and the skill file's
    finding is new in one report and fixed in the other.
    """
    shared = "/work/base/shared/notes.md"
    base = _document(
        [
            _stable_at("/work/base/my-skill/SKILL.md", 2),
            _finding("description_length", "Short", severity=Severity.LOW, path=shared, line=5),
        ]
    )
    new = _document(
        [
            _stable_at("/work/new/my-skill/SKILL.md", 2),
            _finding("description_length", "Short", severity=Severity.LOW, path=shared, line=5),
        ]
    )

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == ["/work/new/my-skill/SKILL.md"]
    assert [item.file_path for item in diff.fixed] == ["/work/base/my-skill/SKILL.md"]
    assert diff.unchanged_count == 1


def test_large_cross_checkout_diff_indexes_skill_suffixes() -> None:
    def scan(root: str, tag: str) -> dict:
        return {
            "version": "1",
            "finding_groups": [
                {
                    "finding_id": "SEF-name",
                    "severity": "high",
                    "category": "schema",
                    "check_name": "name_consistency",
                    "message": "Directory name 'x' doesn't match the skill name",
                    "occurrences": [
                        {"occurrence_id": f"{tag}-{i}", "file_path": f"{root}/skills/s{i}/SKILL.md", "line_number": 2}
                        for i in range(2_000)
                    ],
                }
            ],
        }

    diff = diff_reports(scan("/work/base", "base"), scan("/work/new", "new"))

    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 2_000)


def test_deep_skill_paths_pair_across_checkouts_in_linear_work() -> None:
    """Suffix matching walks a trie, so a very deep path costs one step per part."""
    deep = "/".join(f"d{i}" for i in range(60_000))

    def scan(root: str, tag: str) -> dict:
        return {
            "version": "1",
            "finding_groups": [
                {
                    "finding_id": "SEF-name",
                    "severity": "high",
                    "category": "schema",
                    "check_name": "name_consistency",
                    "message": "Directory name 'x' doesn't match the skill name",
                    "occurrences": [
                        {"occurrence_id": f"{tag}-0", "file_path": f"{root}/{deep}/SKILL.md", "line_number": 2}
                    ],
                }
            ],
        }

    started = time.monotonic()
    diff = diff_reports(scan("/work/base", "base"), scan("/work/new", "new"))

    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 1)
    assert time.monotonic() - started < 10


def test_unmatched_or_ambiguous_skill_folder_casts_no_checkout_vote() -> None:
    base = _document([_stable_at("/work/base/a/SKILL.md", 2), _stable_at("/work/base/b/SKILL.md", 2)])
    new = _document([_stable_at("/work/new/a/SKILL.md", 2), _stable_at("/work/new/c/SKILL.md", 2)])

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.fixed] == ["/work/base/b/SKILL.md"]
    assert [item.file_path for item in diff.new] == ["/work/new/c/SKILL.md"]
    assert diff.unchanged_count == 1

    ambiguous_base = _document(
        [_stable_at("/work/base/alpha/SKILL.md", 2), _stable_at("/work/base/team-c/helper/SKILL.md", 2)]
    )
    ambiguous_new = _document(
        [
            _stable_at("/work/new/alpha/SKILL.md", 2),
            _stable_at("/work/new/team-a/helper/SKILL.md", 2),
            _stable_at("/work/new/team-b/helper/SKILL.md", 2),
        ]
    )

    ambiguous = diff_reports(ambiguous_base, ambiguous_new)

    assert [item.file_path for item in ambiguous.fixed] == ["/work/base/team-c/helper/SKILL.md"]
    assert [item.file_path for item in ambiguous.new] == [
        "/work/new/team-a/helper/SKILL.md",
        "/work/new/team-b/helper/SKILL.md",
    ]
    assert ambiguous.unchanged_count == 1


def test_tied_checkout_votes_infer_no_rewrite() -> None:
    """Two skill folders carry two different prefix changes, one vote each.

    Neither prefix pair outranks the other, so the tie means no rewrite and
    every location is new in one report and fixed in the other.
    """
    base = _document([_stable_at("/work/one/a/SKILL.md", 2), _stable_at("/work/two/b/SKILL.md", 2)])
    new = _document([_stable_at("/work/one/x/a/SKILL.md", 2), _stable_at("/work/two/y/b/SKILL.md", 2)])

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == [
        "/work/one/x/a/SKILL.md",
        "/work/two/y/b/SKILL.md",
    ]
    assert [item.file_path for item in diff.fixed] == [
        "/work/one/a/SKILL.md",
        "/work/two/b/SKILL.md",
    ]
    assert diff.unchanged_count == 0


def test_finding_moved_between_two_files_of_one_checkout_is_new_and_fixed() -> None:
    base = _document([_stable_at("/repo/my-skill/references/a/guide.md", 3)])
    new = _document([_stable_at("/repo/my-skill/references/b/guide.md", 3)])

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == ["/repo/my-skill/references/b/guide.md"]
    assert [item.file_path for item in diff.fixed] == ["/repo/my-skill/references/a/guide.md"]
    assert diff.unchanged_count == 0


def test_target_path_sets_the_checkout_prefix() -> None:
    def scan(root: str, folder: str) -> dict:
        document = _document(
            [_stable_at(f"{root}/my-skill/SKILL.md", 2), _stable_at(f"{root}/my-skill/references/{folder}/guide.md", 3)]
        )
        document["target_path"] = f"{root}/my-skill"
        return document

    diff = diff_reports(scan("/work/base", "a"), scan("/work/new", "b"))

    assert [item.file_path for item in diff.new] == ["/work/new/my-skill/references/b/guide.md"]
    assert [item.file_path for item in diff.fixed] == ["/work/base/my-skill/references/a/guide.md"]
    assert diff.unchanged_count == 1

    same_root = diff_reports(scan("/work/base", "a"), scan("/work/base", "b"))
    assert (len(same_root.new), len(same_root.fixed), same_root.unchanged_count) == (1, 1, 1)


def test_file_target_path_keeps_the_filename() -> None:
    """A standalone scan of one file maps its parent directory, not the filename."""

    def scan(target: str) -> dict:
        document = _document([_stable_at(target, 2)])
        document["target_path"] = target
        return document

    moved = diff_reports(scan("/repo/a.md"), scan("/repo/b.md"))
    assert [item.file_path for item in moved.new] == ["/repo/b.md"]
    assert [item.file_path for item in moved.fixed] == ["/repo/a.md"]
    assert moved.unchanged_count == 0

    checkout = diff_reports(scan("/work/base/a.md"), scan("/work/new/a.md"))
    assert (len(checkout.new), len(checkout.fixed), checkout.unchanged_count) == (0, 0, 1)


def test_directory_target_can_be_its_own_finding_location() -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(root, 2), _stable_at(f"{root}/scripts/run.py", 3)])
        document["target_path"] = root
        return document

    diff = diff_reports(scan("/work/base.v1"), scan("/work/head.v2"))
    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 2)


@pytest.mark.parametrize(("record_target_kind", "child_finding"), [(False, True), (True, True), (True, False)])
def test_catalog_location_stays_paired_after_fixing_last_child_finding(
    tmp_path: Path, record_target_kind: bool, child_finding: bool
) -> None:
    def scan(root: str, *, child_finding: bool) -> dict:
        duplicate_metadata_id = _finding(
            "metadata_id_duplicate",
            "metadata.id 'duplicate-id' is declared by 2 skills in this collection: alpha, beta",
            category="SCHEMA",
            path=root,
        )
        findings = [duplicate_metadata_id]
        if child_finding:
            findings.append(_stable_at(f"{root}/alpha/SKILL.md", 3))
        document = _document(findings)
        document["target_path"] = root
        if record_target_kind:
            document["target_kind"] = "directory"
        return document

    base_path, new_path = tmp_path / "base.json", tmp_path / "head.json"
    _write(base_path, scan("/work/baseline/catalog.old", child_finding=child_finding))
    _write(new_path, scan("/work/feature/catalog.new", child_finding=False))

    runner = CliRunner()
    forward = runner.invoke(cli, ["report-diff", str(base_path), str(new_path), "--fail-on-new"])
    assert forward.exit_code == 0, forward.output
    assert f"0 new, {int(child_finding)} fixed, 1 unchanged" in forward.output
    reverse = runner.invoke(cli, ["report-diff", str(new_path), str(base_path), "--fail-on-new"])
    assert reverse.exit_code == int(child_finding), reverse.output
    assert f"{int(child_finding)} new, 0 fixed, 1 unchanged" in reverse.output


@pytest.mark.parametrize(
    ("base_target", "new_target"),
    [
        ("https://example.com/org/repo/tree/main/skills/alpha", "https://example.com/org/repo/tree/fix/typo/skills/alpha"),
        ("alpha", "skills/alpha"),
        ("alpha", "/work/head/skills/alpha"),
    ],
)
def test_targets_with_shared_trailing_folders_locate_the_checkout(base_target: str, new_target: str) -> None:
    base = _document([_stable_at("/work/base/skills/alpha/scripts/run.py", 3)])
    new = _document([_stable_at("/work/head/skills/alpha/scripts/run.py", 3)])
    base["target_path"], new["target_path"] = base_target, new_target

    diff = diff_reports(base, new)
    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 1)


def test_differing_quality_config_digests_warn_in_terminal_and_json() -> None:
    base = _document([_stable()])
    new = _document([_stable(), _extra()])
    base["quality_config"] = {"digest": "old-digest"}
    new["quality_config"] = {"digest": "new-digest"}

    diff = diff_reports(base, new)
    assert len(diff.new) == 1
    assert "quality configuration differs" in _text(diff)
    assert any("quality configuration differs" in warning for warning in json.loads(render_json(diff))["warnings"])
    assert json.loads(render_json(diff_reports(base, base)))["warnings"] == []


@pytest.mark.parametrize("bad_value", ["alpha", 42, {"x": "alpha"}, True, None, [], ["alpha", 42]])
def test_report_diff_rejects_malformed_quality_unscored(tmp_path: Path, bad_value: object) -> None:
    path = tmp_path / "quality.json"
    report = _document([_stable()])
    report["results"][1]["quality_unscored"] = bad_value
    _write(path, report)

    with pytest.raises(ReportDiffError, match="quality_unscored must be a non-empty list of strings"):
        load_report(path)


def _member_report(member_path: str, label: str, *, line: int = 2, root: str = "") -> dict:
    member = ValidationResult(validator_name="PII")
    skill_file, notes = f"{root}SKILL.md", f"{root}notes.md"
    finding = _stable_at(skill_file, line)
    finding.metadata = {"occurrences": [{"file": skill_file, "line": line}, {"file": notes, "line": 7}]}
    member.add_finding(finding)
    catalog = ValidationResult(validator_name="PII")
    if member_path:
        catalog.merge_with_prefix(member, label, skill_path=member_path)
    else:
        catalog.merge_with_prefix(member, label)
    return json.loads(JSONReporter(include_timestamp=False).render_all([catalog]))


def test_relative_catalog_finding_and_folded_location_survive_member_relabel() -> None:
    base = _member_report("team-a/helper", "helper")
    new = _member_report("team-a/helper", "team-a/helper")

    diff = diff_reports(base, new)
    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 2)


def test_relative_catalog_finding_and_folded_location_do_not_pair_between_members() -> None:
    base = _member_report("team-a/helper", "helper")
    new = _member_report("team-b/helper", "helper", line=3)

    diff = diff_reports(base, new)
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (2, 2, 0)


def test_catalog_label_does_not_match_a_literal_bracket_prefixed_file() -> None:
    base = _member_report("team-a/helper", "helper")
    literal = ValidationResult(validator_name="PII")
    literal.add_finding(_stable_at("[helper] SKILL.md", 2))
    new = json.loads(JSONReporter(include_timestamp=False).render_all([literal]))

    diff = diff_reports(base, new)
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 2, 0)


def test_catalog_legacy_absolute_locations_pair_with_member_metadata() -> None:
    base = _member_report("", "helper", root="/work/base/team-a/helper/")
    new = _member_report("team-a/helper", "team-a/helper", root="/work/head/team-a/helper/")

    for diff in (diff_reports(base, new), diff_reports(new, base)):
        assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 2)


@pytest.mark.parametrize("new_label", ["helper", "team-a/helper"])
def test_catalog_legacy_relative_locations_pair_with_member_metadata(tmp_path: Path, new_label: str) -> None:
    base, new = tmp_path / "old.json", tmp_path / "new.json"
    _write(base, _member_report("", "helper"))
    _write(new, _member_report("team-a/helper", new_label))

    for old_path, new_path in ((base, new), (new, base)):
        cli_result = CliRunner().invoke(cli, ["report-diff", str(old_path), str(new_path), "--fail-on-new"])
        assert cli_result.exit_code == 0, cli_result.output
        assert "0 new, 0 fixed, 2 unchanged" in cli_result.output


def test_catalog_legacy_relative_location_does_not_pair_with_literal_bracket_filename() -> None:
    base = _member_report("", "helper")
    literal = ValidationResult(validator_name="PII")
    literal.add_finding(_stable_at("[helper] SKILL.md", 2))
    new = json.loads(JSONReporter(include_timestamp=False).render_all([literal]))

    diff = diff_reports(base, new)
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 2, 0)


def test_catalog_legacy_relative_short_label_does_not_pair_with_multiple_members() -> None:
    base = _member_report("", "helper")
    members = [
        *retained_results(_member_report("team-a/helper", "team-a/helper")),
        *retained_results(_member_report("team-b/helper", "team-b/helper")),
    ]
    new = json.loads(JSONReporter(include_timestamp=False).render_all(members))

    diff = diff_reports(base, new)
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (4, 2, 0)


def test_standalone_single_file_scans_record_the_file_at_dot(tmp_path: Path) -> None:
    """A real ``pii-scan`` of one file records its findings at ``.``; renaming the file is new and fixed."""
    text = "# Notes\nCall Jane Doe at +1 415 555 0142 or jane.doe@northwind-mail.com.\n"

    def scan(path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        out = tmp_path / "reports" / f"{path.parent.name}-{path.stem}"
        result = CliRunner().invoke(cli, ["pii-scan", str(path), "-r", "json", "-o", str(out)])
        assert result.exit_code in (0, 1), result.output
        report = out / "skillevaluator-pii.json"
        document = json.loads(report.read_text(encoding="utf-8"))
        assert document["target_kind"] == "file"
        paths = {row.get("file_path") for group in document["finding_groups"] for row in group["occurrences"]}
        assert paths == {"."}
        return report

    renamed = CliRunner().invoke(
        cli,
        ["report-diff", str(scan(tmp_path / "repo" / "a.md")), str(scan(tmp_path / "repo" / "b.md")), "--fail-on-new"],
    )
    assert renamed.exit_code == 1, renamed.output
    assert "2 new, 2 fixed, 0 unchanged" in renamed.output

    relocated = CliRunner().invoke(
        cli,
        ["report-diff", str(scan(tmp_path / "one" / "a.md")), str(scan(tmp_path / "two" / "a.md")), "--fail-on-new"],
    )
    assert relocated.exit_code == 0, relocated.output
    assert "0 new, 0 fixed, 2 unchanged" in relocated.output


def _security_document(findings: list[Finding], *, llm: bool) -> dict:
    security = ValidationResult(validator_name="SECURITY")
    for finding in findings:
        security.add_finding(finding)
    document = json.loads(JSONReporter(include_timestamp=False).render_all([security]))
    if llm:
        document["results"][0]["skillspector_llm_stage"] = True
    return document


def test_llm_enriched_security_run_is_not_compared_with_a_static_only_run(tmp_path: Path) -> None:
    static = _finding("unsafe_exec", "Unsafe exec", category="security", path="skills/my-skill/run.py", line=3)
    llm_only = _finding("semantic_intent", "Hidden intent", category="security", line=5)
    enriched = _security_document([static, llm_only], llm=True)
    plain = _security_document([static], llm=False)

    for base, new in ((enriched, plain), (plain, enriched)):
        diff = diff_reports(base, new)
        assert (diff.new, diff.fixed) == ((), ())
        assert diff.coverage_warning is not None
        assert "SECURITY+llm" in diff.coverage_warning

    before, after = tmp_path / "before.json", tmp_path / "after.json"
    _write(before, plain)
    _write(after, enriched)
    result = CliRunner().invoke(cli, ["report-diff", str(before), str(after), "--fail-on-new"])
    assert result.exit_code == 2, result.output
    assert "Findings: 0 new, 0 fixed" in result.output

    same = diff_reports(enriched, _security_document([static], llm=True))
    assert [item.check_name for item in same.fixed] == ["semantic_intent"]
    assert same.coverage_warning is None


@pytest.mark.parametrize("static_metadata", [None, {"skillspector_stage": "static"}])
def test_attributed_llm_report_keeps_common_static_findings(tmp_path: Path, static_metadata: dict | None) -> None:
    static = _finding("unsafe_exec", "Unsafe exec", category="security", path="skills/my-skill/run.py", line=3)
    llm_only = _finding("semantic_intent", "Hidden intent", category="security", line=5)
    enriched = _security_document([static, llm_only], llm=True)
    plain = _security_document([static], llm=False)
    enriched["results"][0]["skillspector_finding_stages"] = True
    raw_by_name = {row["check_name"]: row for row in enriched["results"][0]["findings"]}
    raw_by_name["semantic_intent"]["metadata"] = {"skillspector_stage": "llm"}
    if static_metadata is not None:
        raw_by_name["unsafe_exec"]["metadata"] = static_metadata

    before, after = tmp_path / "before.json", tmp_path / "after.json"
    _write(before, plain)
    _write(after, enriched)
    for base_path, new_path in ((before, after), (after, before)):
        result = CliRunner().invoke(cli, ["report-diff", str(base_path), str(new_path), "--fail-on-new"])
        assert result.exit_code == 0, result.output
        assert "SECURITY+llm" in result.output
        assert "Findings: 0 new, 0 fixed, 1 unchanged" in result.output

    legacy = _security_document([static, llm_only], llm=True)
    for base, new in ((enriched, legacy), (legacy, enriched)):
        diff = diff_reports(base, new)
        assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 2)


@pytest.mark.parametrize("legacy", [False, True])
def test_marker_only_matches_llm_provenance(tmp_path: Path, legacy: bool) -> None:
    finding = _finding("semantic_intent", "Hidden intent", category="security", line=5)
    base = _security_document([finding], llm=True)
    new = _security_document([finding], llm=not legacy)
    fixture = Path(__file__).parents[1] / "fixtures" / "skillspector-2.12.0-llm-provenance.json"
    new["results"][0]["skillspector_llm_provenance"] = json.loads(fixture.read_text(encoding="utf-8"))
    assert diff_reports(base, new).unchanged_count == 1
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    _write(before, base)
    _write(after, new)
    result = CliRunner().invoke(cli, ["report-diff", str(before), str(after), "--fail-on-new"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("invalid", ["invalid", [], {}])
def test_invalid_provenance_preserves_static_coverage(invalid: object) -> None:
    base = _security_document([], llm=False)
    new = _security_document([], llm=False)
    new["results"][0]["skillspector_llm_provenance"] = invalid
    assert diff_reports(base, new).coverage_warning is None


def test_skipped_llm_row_preserves_static_coverage() -> None:
    base = _security_document([], llm=False)
    new = _security_document([], llm=False)
    new["results"].append(dict(new["results"][0], skipped=True, skillspector_llm_stage=True))
    assert diff_reports(base, new).coverage_warning is None


@pytest.mark.parametrize("root", ["skills/my-skill", "/repo/skills/my-skill"])
@pytest.mark.parametrize("new_line", [2, 7])
def test_posix_backslash_in_a_filename_is_not_a_separator(tmp_path: Path, root: str, new_line: int) -> None:
    """On POSIX a backslash in a folder name is distinct from a directory separator."""
    base = tmp_path / "before.json"
    new = tmp_path / "after.json"
    _write(base, _document([_stable_at(f"{root}/a\\b/guide.md", 2)]))
    _write(new, _document([_stable_at(f"{root}/a/b/guide.md", new_line)]))

    diff = diff_reports(load_report(base), load_report(new))
    assert [item.file_path for item in diff.new] == [f"{root}/a/b/guide.md"]
    assert [item.file_path for item in diff.fixed] == [f"{root}/a\\b/guide.md"]
    assert diff.unchanged_count == 0

    result = CliRunner().invoke(cli, ["report-diff", str(base), str(new), "--fail-on-new"])
    assert result.exit_code == 1, result.output


def test_windows_paths_still_use_backslash_separators() -> None:
    base = _document([_stable_at("C:\\work\\my-skill\\SKILL.md", 2)])
    new = _document([_stable_at("C:/work/my-skill/SKILL.md", 2)])

    diff = diff_reports(base, new)
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 1)


def test_windows_relative_finding_paths_pair_with_posix_reports(tmp_path: Path) -> None:
    base = _document([_stable_at("references\\guide.md", 2)])
    new = _document([_stable_at("references/guide.md", 2)])
    base["target_path"] = "C:\\work\\skill"
    new["target_path"] = "/work/skill"
    base_path, new_path = tmp_path / "base.json", tmp_path / "new.json"
    _write(base_path, base)
    _write(new_path, new)

    result = CliRunner().invoke(cli, ["report-diff", str(base_path), str(new_path), "--fail-on-new"])
    assert result.exit_code == 0, result.output
    assert "0 new, 0 fixed, 1 unchanged" in result.output


def test_windows_relative_catalog_artifacts_pair_with_posix_reports() -> None:
    base = _member_report("team-a/helper", "helper", root="references\\")
    new = _member_report("team-a/helper", "helper", root="references/")
    base["target_path"] = "\\\\server\\share\\catalog"
    new["target_path"] = "/work/catalog"

    diff = diff_reports(base, new)
    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 2)


@pytest.mark.parametrize(
    ("base_root", "new_root"),
    [
        ("C:\\work\\base", "C:\\work\\new"),
        ("\\\\server\\share\\base", "\\\\server\\share\\new"),
    ],
)
@pytest.mark.parametrize("label", ["", "[my-skill] "])
def test_windows_relative_target_path_locates_the_checkout_prefix(base_root: str, new_root: str, label: str) -> None:
    """``tier1`` on Windows records ``skills\\my-skill`` for a two-part relative target."""

    def scan(root: str, target: str = "skills\\my-skill") -> dict:
        document = _document([_stable_at(f"{label}{root}\\skills\\my-skill\\scripts\\run.py", 3)])
        document["target_path"] = target
        return document

    diff = diff_reports(scan(base_root), scan(new_root))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 1)

    moved = diff_reports(scan(base_root), scan(new_root, "skills\\other-skill"))
    assert (len(moved.new), len(moved.fixed), moved.unchanged_count) == (1, 1, 0)


def test_posix_relative_target_path_keeps_a_literal_backslash() -> None:
    """A backslash in a POSIX report's relative target is part of the folder name."""

    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/skills/my-skill/scripts/run.py", 3)])
        document["target_path"] = "skills\\my-skill"
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 1, 0)


@pytest.mark.parametrize("target", ["skills/my-skill", "https://github.com/org/repo/tree/main/skills/my-skill"])
def test_shared_relative_target_path_locates_the_checkout_prefix(target: str) -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/skills/my-skill/scripts/run.py", 3)])
        document["target_path"] = target
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 1)

    other = dict(scan("/work/new"), target_path="skills/other-skill")
    assert (
        len(diff_reports(scan("/work/base"), other).new),
        diff_reports(scan("/work/base"), other).unchanged_count,
    ) == (
        1,
        0,
    )


def test_relative_target_path_root_must_hold_for_every_finding_path() -> None:
    def scan(root: str, *, outside: bool = False) -> dict:
        skill = f"{root}/skills/my-skill"
        rows = [
            _stable_at(f"{skill}/scripts/run.py", 3),
            _stable_at(f"{skill}/references/guide.md", 5),
            _stable_at(f"{skill}/examples/skills/my-skill/notes.md", 7),
        ]
        if outside:
            rows.append(_stable_at(f"{root}/vendor/run.py", 9))
        document = _document(rows)
        document["target_path"] = "skills/my-skill"
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 3)

    cancelled = diff_reports(scan("/work/base", outside=True), scan("/work/new", outside=True))
    assert (len(cancelled.new), len(cancelled.fixed), cancelled.unchanged_count) == (4, 4, 0)


def test_deep_relative_target_path_tries_only_suffixes_the_finding_paths_can_hold() -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/skills/my-skill/scripts/run.py", 3)])
        document["target_path"] = "a/" * 100_000 + "skills/my-skill"
        return document

    started = time.perf_counter()
    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert time.perf_counter() - started < 1.0
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 1)


def test_repeated_folder_names_locate_roots_in_linear_work() -> None:
    """Every suffix size is tried across thousands of matches without cubic work or memory.

    The skill folder sits above the repeated folders, so no suffix longer than
    ``skill`` alone matches and all 3,001 sizes are tried before the located
    root pairs both findings across checkouts.
    """
    depth = 3_000
    target = "a/" * depth + "skill"
    nested = "skill/" + "a/" * depth

    def scan(root: str, tag: str) -> dict:
        return {
            "version": "1",
            "target_path": target,
            "finding_groups": [
                {
                    "finding_id": "SEF-name",
                    "severity": "high",
                    "category": "schema",
                    "check_name": "name_consistency",
                    "message": "Directory name 'x' doesn't match the skill name",
                    "occurrences": [
                        {
                            "occurrence_id": f"{tag}-0",
                            "file_path": f"{root}/{nested}run.py",
                            "line_number": 3,
                        },
                        {
                            "occurrence_id": f"{tag}-1",
                            "file_path": f"{root}/{nested}guide.md",
                            "line_number": 4,
                        },
                    ],
                }
            ],
        }

    base, new = scan("/work/base", "base"), scan("/work/new", "new")
    started = time.perf_counter()
    diff = diff_reports(base, new)
    assert time.perf_counter() - started < 2.0
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 2)


def test_parent_relative_target_path_sets_no_checkout_prefix() -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/skills/my-skill/scripts/run.py", 3)])
        document["target_path"] = "../skills/my-skill"
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 1, 0)


def test_same_located_root_keeps_a_moved_skill_file_new_and_fixed() -> None:
    """One checkout root in both reports means no prefix change, so a moved SKILL.md is not paired back."""

    def scan(folder: str) -> dict:
        document = _document([_stable_at(f"/work/skills/my-skill/{folder}/nested/SKILL.md", 2)])
        document["target_path"] = "skills/my-skill"
        return document

    diff = diff_reports(scan("a"), scan("b"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 1, 0)


def test_same_located_root_reports_a_skill_moved_between_teams() -> None:
    def scan(team: str) -> dict:
        document = _document([_stable_at(f"/repo/skills/{team}/helper/SKILL.md", 2)])
        document["target_path"] = "skills"
        return document

    diff = diff_reports(scan("team-a"), scan("team-b"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 1, 0)


def test_percent_encoded_url_target_path_locates_the_checkout_prefix() -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/skills/my skill/scripts/run.py", 3)])
        document["target_path"] = "https://github.com/org/repo/tree/main/skills/my%20skill"
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 1)


def test_malformed_url_target_path_sets_no_checkout_prefix() -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/skills/alpha/scripts/run.py", 3)])
        document["target_path"] = "https://[x/skills/alpha"
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 1, 0)


def test_ambiguous_relative_target_path_sets_no_checkout_prefix() -> None:
    def scan(root: str) -> dict:
        document = _document([_stable_at(f"{root}/alpha/alpha/scripts/run.py", 3)])
        document["target_path"] = "alpha"
        return document

    diff = diff_reports(scan("/work/base"), scan("/work/new"))
    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (1, 1, 0)


def test_tier1_from_two_directories_pairs_by_relative_target_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Path(__file__).parents[1] / "fixtures/skills/lookup-code"
    runner = CliRunner()
    paths = []
    for name in ("checkout-a", "checkout-b"):
        shutil.copytree(fixture, tmp_path / name / "lookup-code")
        monkeypatch.chdir(tmp_path / name)
        reports = tmp_path / f"reports-{name}"
        scan = runner.invoke(cli, ["tier1", "lookup-code", "--checks", "lint", "-r", "json", "-o", str(reports)])
        assert scan.exit_code in (0, 1), scan.output
        (path,) = reports.glob("*.json")
        paths.append(path)

    base_report, new_report = load_report(paths[0]), load_report(paths[1])
    assert base_report["target_path"] == new_report["target_path"] == "lookup-code"
    occurrences = [occ for group in base_report["finding_groups"] for occ in group["occurrences"]]
    assert occurrences
    assert not any(Path(occ["file_path"]).name == "SKILL.md" for occ in occurrences)

    cli_diff = runner.invoke(cli, ["report-diff", str(paths[0]), str(paths[1]), "--fail-on-new"])
    assert cli_diff.exit_code == 0, cli_diff.output
    assert f"Findings: 0 new, 0 fixed, {len(occurrences)} unchanged" in cli_diff.output


def _catalog(root: str, members: dict[str, list[Finding]]) -> dict:
    """A catalog report: one result per member folded in with ``merge_with_prefix``."""
    quality = ValidationResult(validator_name="QUALITY")
    for name, findings in members.items():
        member = ValidationResult(validator_name="QUALITY")
        for finding in findings:
            member.add_finding(finding)
        quality.merge_with_prefix(member, name)
    return json.loads(JSONReporter(include_timestamp=False).render_all([quality]))


def _nested_catalog(catalog: str, member: str, findings: list[Finding]) -> dict:
    """A member of a nested catalog: two stacked member labels on each path."""
    result = ValidationResult(validator_name="QUALITY")
    for finding in findings:
        result.add_finding(finding)
    inner = ValidationResult(validator_name="QUALITY")
    inner.merge_with_prefix(result, member)
    outer = ValidationResult(validator_name="QUALITY")
    outer.merge_with_prefix(inner, catalog)
    return json.loads(JSONReporter(include_timestamp=False).render_all([outer]))


def test_catalog_scanned_from_two_checkout_directories_is_unchanged() -> None:
    def scan(root: str) -> dict:
        return _catalog(
            root,
            {
                "alpha": [_stable_at(f"{root}/alpha/SKILL.md", 2), _other_at(f"{root}/alpha/SKILL.md")],
                "beta": [_stable_at(f"{root}/beta/SKILL.md", 2)],
            },
        )

    base = scan("/work/base")
    assert base["finding_groups"][0]["occurrences"][0]["file_path"].startswith("[")

    diff = diff_reports(base, scan("/work/new"))

    assert (len(diff.new), len(diff.fixed), diff.unchanged_count) == (0, 0, 3)


def test_catalog_member_label_is_kept_when_pairing() -> None:
    base = _catalog("/work/base", {"alpha": [_stable_at("/work/base/alpha/SKILL.md", 2)]})
    new = _catalog(
        "/work/new",
        {
            "alpha": [_stable_at("/work/new/alpha/SKILL.md", 2)],
            "beta": [_stable_at("/work/new/alpha/SKILL.md", 2)],
        },
    )

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == ["[beta] /work/new/alpha/SKILL.md"]
    assert diff.fixed == ()
    assert diff.unchanged_count == 1


def test_catalog_member_relabelled_by_a_duplicate_name_is_unchanged() -> None:
    # A second member named ``helper`` qualifies the existing member's label
    # from ``[helper]`` to ``[team-a/helper]``; its findings did not change.
    alone = _catalog(
        "/work",
        {"helper": [_stable_at("/work/team-a/helper/SKILL.md", 2), _other_at("/work/team-a/helper/SKILL.md")]},
    )
    paired = _catalog(
        "/work",
        {
            "team-a/helper": [_stable_at("/work/team-a/helper/SKILL.md", 2), _other_at("/work/team-a/helper/SKILL.md")],
            "team-b/helper": [],
        },
    )

    added = diff_reports(alone, paired)
    removed = diff_reports(paired, alone)

    assert (added.new, added.fixed, added.unchanged_count) == ((), (), 2)
    assert (removed.new, removed.fixed, removed.unchanged_count) == ((), (), 2)


def test_catalog_unrelated_member_label_on_the_same_path_is_not_paired() -> None:
    # Only a short label and its qualified form name the same member; an
    # unrelated label on the same path is a different member's location.
    base = _catalog("/work", {"alpha": [_stable_at("/work/alpha/SKILL.md", 2)]})
    new = _catalog("/work", {"beta": [_stable_at("/work/alpha/SKILL.md", 2)]})

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == ["[beta] /work/alpha/SKILL.md"]
    assert [item.file_path for item in diff.fixed] == ["[alpha] /work/alpha/SKILL.md"]
    assert diff.unchanged_count == 0


def test_catalog_duplicate_name_member_with_findings_is_new_only_for_itself() -> None:
    alone = _catalog("/work", {"helper": [_stable_at("/work/team-a/helper/SKILL.md", 2)]})
    paired = _catalog(
        "/work",
        {
            "team-a/helper": [_stable_at("/work/team-a/helper/SKILL.md", 2)],
            "team-b/helper": [_stable_at("/work/team-b/helper/SKILL.md", 2)],
        },
    )

    diff = diff_reports(alone, paired)

    assert [item.file_path for item in diff.new] == ["[team-b/helper] /work/team-b/helper/SKILL.md"]
    assert diff.fixed == ()
    assert diff.unchanged_count == 1


def test_skill_md_vote_does_not_pair_two_members_with_one_folder_name() -> None:
    # Neither report records a target_path, so the SKILL.md vote maps
    # ``/work/team-a`` onto ``/work/team-b``; the labels still keep the two
    # members apart, whether a member is added, removed or only moved.
    base = _catalog("/work", {"team-a/helper": [_stable_at("/work/team-a/helper/SKILL.md", 2)], "team-b/helper": []})
    new = _catalog("/work", {"team-a/helper": [], "team-b/helper": [_stable_at("/work/team-b/helper/SKILL.md", 2)]})
    for document in (base, new):
        document["target_path"] = None

    diff = diff_reports(base, new)

    assert [item.file_path for item in diff.new] == ["[team-b/helper] /work/team-b/helper/SKILL.md"]
    assert [item.file_path for item in diff.fixed] == ["[team-a/helper] /work/team-a/helper/SKILL.md"]
    assert diff.unchanged_count == 0

    alone = _catalog("/work", {"helper": [_stable_at("/work/team-a/helper/SKILL.md", 2)]})
    added = _catalog("/work", {"team-a/helper": [], "team-b/helper": [_stable_at("/work/team-b/helper/SKILL.md", 2)]})
    alone["target_path"] = added["target_path"] = None

    moved = diff_reports(alone, added)

    assert [item.file_path for item in moved.new] == ["[team-b/helper] /work/team-b/helper/SKILL.md"]
    assert [item.file_path for item in moved.fixed] == ["[helper] /work/team-a/helper/SKILL.md"]
    assert moved.unchanged_count == 0

    remaining = _catalog("/work", {"helper": [_stable_at("/work/team-b/helper/SKILL.md", 2)]})
    remaining["target_path"] = None

    removed = diff_reports(base, remaining)

    assert [item.file_path for item in removed.new] == ["[helper] /work/team-b/helper/SKILL.md"]
    assert [item.file_path for item in removed.fixed] == ["[team-a/helper] /work/team-a/helper/SKILL.md"]
    assert removed.unchanged_count == 0


def test_relabelled_member_pairs_across_two_checkouts() -> None:
    alone = _catalog("/work/base", {"helper": [_stable_at("/work/base/team-a/helper/SKILL.md", 2)]})
    paired = _catalog(
        "/work/new",
        {"team-a/helper": [_stable_at("/work/new/team-a/helper/SKILL.md", 2)], "team-b/helper": []},
    )
    alone["target_path"] = paired["target_path"] = None

    for diff in (diff_reports(alone, paired), diff_reports(paired, alone)):
        assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), 1)


def test_nested_catalog_labels_pair_by_short_name_and_exact_label_first() -> None:
    """The pairing key keeps the member label as written, then falls back to its short names.

    Each check runs three ways over stacked labels: a relabelled member still
    pairs by the short names of its labels, another member's label on the same
    path never pairs, and a report carrying both the short and the qualified
    form of one label pairs the exact label before the short-name fallback.
    """
    skill = "/work/team-a/helper/SKILL.md"
    helper = _nested_catalog("alpha", "helper", [_stable_at(skill, 2)])
    assert helper["finding_groups"][0]["occurrences"][0]["file_path"] == f"[alpha] [helper] {skill}"

    relabelled = diff_reports(helper, _nested_catalog("alpha", "team-a/helper", [_stable_at(skill, 2)]))

    assert (relabelled.new, relabelled.fixed, relabelled.unchanged_count) == ((), (), 1)

    unrelated = diff_reports(helper, _nested_catalog("alpha", "beta", [_stable_at(skill, 2)]))

    assert [item.file_path for item in unrelated.new] == [f"[alpha] [beta] {skill}"]
    assert [item.file_path for item in unrelated.fixed] == [f"[alpha] [helper] {skill}"]
    assert unrelated.unchanged_count == 0

    both_forms = _catalog(
        "/work",
        {
            "helper": [_stable_at("/work/x/SKILL.md", 9)],
            "team-a/helper": [_stable_at("/work/x/SKILL.md", 2)],
        },
    )
    only_qualified = _catalog("/work", {"team-a/helper": [_stable_at("/work/x/SKILL.md", 9)]})

    exact_first = diff_reports(both_forms, only_qualified)

    assert exact_first.new == ()
    assert [item.file_path for item in exact_first.fixed] == ["[helper] /work/x/SKILL.md"]
    assert exact_first.unchanged_count == 1


def _other_at(path: str) -> Finding:
    return _finding("description_length", "Short", severity=Severity.LOW, path=path, line=4)


def test_terminal_controls_in_report_text_are_not_printed() -> None:
    base = _document([_stable()], version="1.0\x1b]0;title\x07")
    new = _document([_stable(), _finding("evil", "red \x1b[31malert\x1b[0m\rgone", path="a\x1bc.md")])

    rendered = _text(diff_reports(base, new))

    assert "\x1b" not in rendered
    assert "\x07" not in rendered
    assert "\r" not in rendered
    assert "red alert gone" in rendered


def _member_scores(members: list[tuple[str, str, float]]) -> dict:
    """A catalog report whose ``quality_all`` records carry ``collection_skill_path``."""
    quality = ValidationResult(validator_name="QUALITY")
    quality.metadata["quality_scores"] = {
        "overall_score": round(sum(score for _, _, score in members) / len(members), 1),
        "grade": "C",
        "skill_count": len(members),
        "dimensions": {},
    }
    quality.metadata["quality_scores_all"] = [
        {"skill_name": name, "collection_skill_path": path, "overall_score": score, "grade": "C"}
        for name, path, score in members
    ]
    return json.loads(JSONReporter(include_timestamp=False).render_all([quality]))


def test_catalog_score_pairs_when_a_duplicate_name_qualifies_the_label() -> None:
    # Adding ``team-b/helper`` qualifies the existing member's label from
    # ``helper`` to ``team-a/helper``; its catalog path did not change.
    alone = _member_scores([("helper", "team-a/helper", 80)])
    paired = _member_scores([("team-a/helper", "team-a/helper", 75), ("team-b/helper", "team-b/helper", 90)])

    diff = diff_reports(alone, paired)

    assert diff.skills == (
        SkillScoreDelta("team-a/helper", 80, 75),
        SkillScoreDelta("team-b/helper", None, 90),
    )
    assert "Quality: team-a/helper 80 -> 75 (-5)" in _text(diff)
    assert diff.score_warning is None


def test_catalog_scores_without_paths_still_pair_by_name() -> None:
    # Reports written before ``collection_skill_path`` existed pair on the label.
    base = _member_scores([("helper", "team-a/helper", 80)])
    del base["results"][0]["quality_all"][0]["collection_skill_path"]
    new = _member_scores([("helper", "team-a/helper", 75)])

    assert diff_reports(base, new).skills == (SkillScoreDelta("helper", 80, 75),)


def test_catalog_score_paths_keep_significant_whitespace_and_distinct_labels() -> None:
    base = _member_scores([("helper", " team/helper", 80), ("helper", "team/helper", 80)])
    new = _member_scores([("helper", " team/helper", 75), ("helper", "team/helper", 80)])

    diff = diff_reports(base, new)
    rendered_lines = [line for line in _text(diff).splitlines() if line.startswith("Quality:")]
    payload = json.loads(render_json(diff))

    assert diff.score_warning is None
    assert diff.skills == (
        SkillScoreDelta(" team/helper", 80, 75),
        SkillScoreDelta("team/helper", 80, 80),
    )
    assert len({skill.name for skill in diff.skills}) == 2
    assert rendered_lines == [
        "Quality:  team/helper 80 -> 75 (-5)",
        "Quality: team/helper 80 -> 80 (+0)",
    ]
    assert payload["skills"] == [
        {"name": " team/helper", "base_score": 80, "new_score": 75},
        {"name": "team/helper", "base_score": 80, "new_score": 80},
    ]


def test_blank_catalog_score_path_is_treated_as_absent() -> None:
    # A whitespace-only path is treated as no path, so scoring falls back to pairing by name.
    base = _member_scores([("helper", "   ", 80)])
    new = _member_scores([("helper", "team/helper", 75)])
    paired = diff_reports(base, new)
    assert paired.score_warning is None
    assert paired.skills == (SkillScoreDelta("helper", 80, 75),)

    dup_base = _member_scores([("helper", "   ", 80), ("helper", "team/helper", 80)])
    dup_new = _member_scores([("helper", "   ", 75), ("helper", "team/helper", 80)])
    ambiguous = diff_reports(dup_base, dup_new)
    assert ambiguous.skills == ()
    assert ambiguous.score_warning is not None
    assert "helper" in ambiguous.score_warning


def test_duplicate_catalog_skill_names_are_not_compared() -> None:
    base = _catalog_document(70, 80)
    new = _catalog_document(74, 80)
    for document in (base, new):
        document["results"][0]["quality_all"][1]["skill_name"] = "alpha"

    diff = diff_reports(base, new)
    payload = json.loads(render_json(diff))

    assert diff.skills == ()
    assert diff.score_warning is not None
    assert "alpha" in diff.score_warning
    assert "Quality:" not in _text(diff)
    assert payload["warnings"] == [diff.score_warning]


def _plugin_document(first: float, second: float) -> dict:
    """A plugin report: one QUALITY result per member, each with its own ``quality``."""
    results = []
    for member, score in (("team-a/helper", first), ("team-b/helper", second)):
        quality = ValidationResult(validator_name="QUALITY")
        quality.metadata.update(plugin_check="quality", plugin_member=member)
        quality.metadata["quality_scores"] = {
            "overall_score": score,
            "grade": "C",
            "skill_name": "helper",
            "dimensions": {},
        }
        results.append(quality)
    document = json.loads(JSONReporter(include_timestamp=False).render_all(results))
    assert [row["quality"]["skill_name"] for row in document["results"]] == ["helper", "helper"]
    assert len(document["quality_summary"]) == 2
    return document


def test_plugin_members_sharing_a_skill_name_are_not_compared() -> None:
    diff = diff_reports(_plugin_document(70, 80), _plugin_document(50, 80))

    assert diff.skills == ()
    assert diff.score_warning is not None
    assert "helper" in diff.score_warning
    assert "Quality:" not in _text(diff)


def test_single_skill_mirrored_in_quality_summary_is_still_compared() -> None:
    diff = diff_reports(_document(_findings("same")), _document(_findings("same"), score=84))

    assert diff.score_warning is None
    assert {skill.name: (skill.base_score, skill.new_score) for skill in diff.skills} == {
        "my-skill": (78, 84),
        "other-skill": (90, 90),
    }


def test_scores_pair_when_only_quality_summary_carries_them() -> None:
    """A report whose result rows carry no score dicts still compares by ``quality_summary``."""
    base = _document([_stable()])
    new = _document([_stable()], score=84)
    for document in (base, new):
        for row in document["results"]:
            del row["quality"]
        assert {item["skill_name"] for item in document["quality_summary"]} == {"my-skill", "other-skill"}

    diff = diff_reports(base, new)

    assert diff.skills == (
        SkillScoreDelta("my-skill", 78, 84),
        SkillScoreDelta("other-skill", 90, 90),
    )
    assert "Quality: my-skill 78 -> 84 (+6)" in _text(diff)


def test_huge_integer_score_is_ignored() -> None:
    base = _catalog_document(70, 80)
    new = _catalog_document(74, 80)
    new["results"][0]["quality_all"][0]["overall_score"] = 10**400

    by_name = {skill.name: skill for skill in diff_reports(base, new).skills}

    assert by_name["alpha"].new_score is None
    assert by_name["beta"].new_score == 80


def test_incomplete_report_exits_2(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    incomplete = tmp_path / "incomplete.json"
    unscored = tmp_path / "unscored.json"
    _write(good, _document([_stable()]))
    report = _document([_stable()])
    report["incomplete_scans"] = ["quality"]
    _write(incomplete, report)
    report = _document([_stable()])
    for row in report["results"]:
        if row["validator"] == "QUALITY":
            row.pop("quality")
    _write(unscored, report)
    empty = tmp_path / "empty.json"
    null_score = tmp_path / "null_score.json"
    for path, quality in ((empty, {}), (null_score, {"overall_score": None})):
        report = _document([_stable()])
        for row in report["results"]:
            if row["validator"] == "QUALITY":
                row["quality"] = quality
        _write(path, report)

    for bad, needle in (
        (incomplete, "scan did not finish: quality"),
        (unscored, "did not produce a score"),
        (empty, "did not produce a score"),
        (null_score, "did not produce a score"),
    ):
        for args in ((good, bad), (bad, good)):
            result = CliRunner().invoke(cli, ["report-diff", *map(str, args), "--fail-on-new"])
            assert result.exit_code == 2, result.output
            assert "is incomplete" in result.output
            assert needle in result.output


def test_plugin_named_quality_result_without_a_score_is_incomplete(tmp_path: Path) -> None:
    """Plugin validation renames QUALITY results to the validator's display name."""
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    report = _document([_stable()])
    for row in report["results"]:
        if row["validator"] == "QUALITY":
            row["validator"] = "Quality Score (4-Dimension Analysis)"
    scored = tmp_path / "scored.json"
    _write(scored, report)
    assert load_report(scored)
    for row in report["results"]:
        if row["validator"] == "Quality Score (4-Dimension Analysis)":
            row.pop("quality")
    unscored = tmp_path / "unscored.json"
    _write(unscored, report)
    with pytest.raises(ReportDiffError, match="did not produce a score"):
        load_report(unscored)
    result = CliRunner().invoke(cli, ["report-diff", str(good), str(unscored), "--fail-on-new"])
    assert result.exit_code == 2, result.output


def _plugin_named_quality(document: dict) -> dict:
    """Rename QUALITY the way plugin validation does, in results and finding groups."""
    plugin_name = "Quality Score (4-Dimension Analysis)"

    def rename(names: object) -> object:
        return [plugin_name if name == "QUALITY" else name for name in names] if isinstance(names, list) else names

    for row in document["results"]:
        if row["validator"] == "QUALITY":
            row["validator"] = plugin_name
    for group in document.get("finding_groups") or []:
        group["validators"] = rename(group.get("validators"))
        for occurrence in group.get("occurrences") or []:
            occurrence["validators"] = rename(occurrence.get("validators"))
            if occurrence.get("validator") == "QUALITY":
                occurrence["validator"] = plugin_name
    return document


def test_plugin_named_quality_results_compare_with_quality_results(tmp_path: Path) -> None:
    """A new quality finding counts when only one report renamed QUALITY to its plugin name."""
    base = _document([_stable(), _other()])
    new = _plugin_named_quality(_document([_stable(), _other(), _extra()]))

    diff = diff_reports(base, new)
    assert diff.coverage_warning is None
    assert [item.check_name for item in diff.new] == ["license_missing"]
    assert diff.unchanged_count == 2

    reverse = diff_reports(new, base)
    assert reverse.coverage_warning is None
    assert [item.check_name for item in reverse.fixed] == ["license_missing"]

    base_path = tmp_path / "base.json"
    new_path = tmp_path / "new.json"
    _write(base_path, base)
    _write(new_path, new)
    result = CliRunner().invoke(cli, ["report-diff", str(base_path), str(new_path), "--fail-on-new"])
    assert result.exit_code == 1, result.output


def test_incomplete_report_error_strips_terminal_controls(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    _write(good, _document([_stable()]))
    report = _document([_stable()])
    report["incomplete_scans"] = ["qual\x1b[2Kity\x1b]0;title\x07", "sec\r\nurity"]
    _write(bad, report)

    result = CliRunner().invoke(cli, ["report-diff", str(good), str(bad)])

    assert result.exit_code == 2, result.output
    assert "\x1b" not in result.output
    assert "\x07" not in result.output
    assert "scan did not finish: quality, sec urity" in result.output


def test_incomplete_scan_listed_on_one_result_row_refuses_the_report(tmp_path: Path) -> None:
    """A scan that did not finish can be listed on the ``results[]`` row alone."""
    report = _document([_stable()])
    assert report["incomplete_scans"] == []
    for row in report["results"]:
        if row["validator"] == "Schema":
            row["incomplete_scans"] = ["schema"]
    row_scan = tmp_path / "row-scan.json"
    _write(row_scan, report)

    with pytest.raises(ReportDiffError, match="scan did not finish: schema"):
        load_report(row_scan)


def test_failed_rubric_run_makes_the_report_incomplete(tmp_path: Path) -> None:
    """A failed rubric run drops its criterion findings, so diffing it would show them as fixed."""
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    failed = {"execution_status": "failed", "overall_score": None, "overall_pass": False, "checks": []}
    top = _document([_stable()])
    top["rubric_eval"] = dict(failed)
    catalog = _document([_stable()])
    catalog["results"][0]["rubric_eval"] = {**failed, "skill_count": 2, "successful_skill_count": 1}
    for name, report in (("top", top), ("catalog", catalog)):
        bad = tmp_path / f"{name}.json"
        _write(bad, report)
        for args in ((good, bad), (bad, good)):
            result = CliRunner().invoke(
                cli, ["report-diff", *map(str, args), "--fail-on-new", "--min-severity", "critical"]
            )
            assert result.exit_code == 2, result.output
            assert "rubric evaluation did not finish" in result.output

    ok = _document([_stable()])
    ok["rubric_eval"] = {**failed, "execution_status": "succeeded", "overall_score": 90}
    passed = tmp_path / "passed.json"
    _write(passed, ok)
    assert load_report(passed)["rubric_eval"]["execution_status"] == "succeeded"


@pytest.mark.parametrize("status", ["failed", "incomplete", "unknown", None])
def test_tier3_run_that_did_not_succeed_makes_the_report_incomplete(tmp_path: Path, status: str | None) -> None:
    """A failed Tier 3 run need not list itself in incomplete_scans, and its findings are missing."""
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    payload = {"execution_status": status} if status is not None else {"verdict": None}
    top = _document([_stable()])
    top["tier3"] = dict(payload)
    row = _document([_stable()])
    row["results"][0]["tier3"] = dict(payload)
    for name, report in (("top", top), ("row", row)):
        assert report["incomplete_scans"] == []
        bad = tmp_path / f"{name}.json"
        _write(bad, report)
        with pytest.raises(ReportDiffError, match="Tier 3 evaluation did not finish"):
            load_report(bad)
        for args in ((good, bad), (bad, good)):
            result = CliRunner().invoke(
                cli, ["report-diff", *map(str, args), "--fail-on-new", "--min-severity", "critical"]
            )
            assert result.exit_code == 2, result.output
            assert "Tier 3 evaluation did not finish" in result.output


@pytest.mark.parametrize("key", ["reason_code", "execution_status"])
@pytest.mark.parametrize("value", [["failed"], {"status": "failed"}])
def test_non_string_tier3_status_is_a_malformed_report(tmp_path: Path, key: str, value: object) -> None:
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    for level in ("top", "row"):
        report = _document([_stable()])
        payload = {"execution_status": "succeeded", key: value}
        if level == "top":
            report["tier3"] = payload
        else:
            report["results"][0]["tier3"] = payload
        bad = tmp_path / f"{level}.json"
        _write(bad, report)
        with pytest.raises(ReportDiffError, match=f"tier3 {key} must be a string"):
            load_report(bad)
        result = CliRunner().invoke(cli, ["report-diff", str(good), str(bad), "--fail-on-new"])
        assert result.exit_code == 2, result.output
        assert "Traceback" not in result.output


@pytest.mark.parametrize("validator", [[], {}])
def test_non_string_result_validator_is_a_malformed_report(tmp_path: Path, validator: object) -> None:
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    report = _document([_stable()])
    report["results"][0]["validator"] = validator
    bad = tmp_path / "bad.json"
    _write(bad, report)
    with pytest.raises(ReportDiffError, match="validator must be a string"):
        load_report(bad)
    result = CliRunner().invoke(cli, ["report-diff", str(good), str(bad), "--fail-on-new"])
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("file_path", [[], {}])
def test_non_string_occurrence_file_path_is_a_malformed_report(tmp_path: Path, file_path: object) -> None:
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    report = _document([_stable()])
    report["finding_groups"][0]["occurrences"][0]["file_path"] = file_path
    bad = tmp_path / "bad.json"
    _write(bad, report)
    for args in ((good, bad), (bad, good)):
        result = CliRunner().invoke(cli, ["report-diff", *map(str, args), "--fail-on-new"])
        assert result.exit_code == 2, result.output
        assert "file_path must be a string or null" in result.output
        assert "Traceback" not in result.output


def test_incomplete_status_makes_the_report_incomplete(tmp_path: Path) -> None:
    """An inconclusive Tier 3 verdict writes status incomplete and names no scan in incomplete_scans."""
    good = tmp_path / "good.json"
    _write(good, _document([_stable()]))
    overall = _document([_stable()])
    overall["overall_status"] = "incomplete"
    row = _document([_stable()])
    row["results"][0]["status"] = "incomplete"
    row["results"][0]["tier3"] = {"execution_status": "succeeded", "verdict": "inconclusive"}
    for name, report in (("overall", overall), ("row", row)):
        assert report["incomplete_scans"] == []
        bad = tmp_path / f"{name}.json"
        _write(bad, report)
        with pytest.raises(ReportDiffError, match="a result is incomplete"):
            load_report(bad)
        for args in ((good, bad), (bad, good)):
            result = CliRunner().invoke(
                cli, ["report-diff", *map(str, args), "--fail-on-new", "--min-severity", "critical"]
            )
            assert result.exit_code == 2, result.output
            assert "a result is incomplete" in result.output


@pytest.mark.parametrize(
    "payload",
    [
        {"execution_status": "succeeded", "verdict": "fail"},
        {"execution_status": "skipped"},
        {"execution_status": "not_applicable", "reason_code": "eval_dataset_required", "verdict": "neutral"},
        {"execution_status": "failed", "reason_code": "eval_dataset_required", "verdict": "fail"},
    ],
)
def test_finished_tier3_results_load(tmp_path: Path, payload: dict[str, str]) -> None:
    """A completed verdict, a skip and a task-source finding are complete results."""
    report = _document([_stable()])
    report["tier3"] = dict(payload)
    report["results"][0]["tier3"] = dict(payload)
    path = tmp_path / "report.json"
    _write(path, report)
    assert load_report(path)["tier3"] == payload


def _big_skill(parent: Path, name: str) -> Path:
    skill = parent / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(f'---\nname: {name}\ndescription: "{"a" * 70_000}"\n---\n# Big\n', encoding="utf-8")
    return skill


def test_unscorable_frontmatter_keeps_failed_status_and_is_refused(tmp_path: Path) -> None:
    skill = _big_skill(tmp_path, "big-skill")
    reports = tmp_path / "reports"

    scan = CliRunner().invoke(cli, ["quality-check", str(skill), "-r", "json", "-o", str(reports)])
    report = reports / "skillevaluator-quality.json"

    assert scan.exit_code == 1, scan.output
    data = json.loads(report.read_text(encoding="utf-8"))
    assert (data["overall_status"], data["publication_status"]) == ("failed", "fail")
    assert "quality" not in data.get("incomplete_scans", [])
    with pytest.raises(ReportDiffError, match="quality scoring did not produce a score"):
        load_report(report)


def test_catalog_with_an_unscorable_member_is_refused(tmp_path: Path) -> None:
    catalog = tmp_path / "catalog"
    _write_minimal_skill(catalog / "healthy", "healthy")
    _big_skill(catalog, "big-skill")
    reports = tmp_path / "reports"

    scan = CliRunner().invoke(cli, ["quality-check", str(catalog), "-r", "json", "-o", str(reports)])
    report = reports / "skillevaluator-quality.json"

    assert scan.exit_code == 1, scan.output
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["overall_status"] == "failed"
    quality = next(row for row in data["results"] if row.get("quality_all"))
    assert quality["quality_unscored"] == ["big-skill"]
    with pytest.raises(ReportDiffError, match="did not produce a score for: big-skill"):
        load_report(report)

    # Reloading and rewriting the report keeps the marker, so the rewrite is
    # refused too instead of reading big-skill's missing findings as fixed.
    rewritten = json.loads(JSONReporter(include_timestamp=False).render_all(retained_results(data)))
    row = next(row for row in rewritten["results"] if row.get("quality_all"))
    assert row["quality_unscored"] == ["big-skill"]
    _write(tmp_path / "rewritten.json", rewritten)
    with pytest.raises(ReportDiffError, match="did not produce a score for: big-skill"):
        load_report(tmp_path / "rewritten.json")

    for bad in ([], "big-skill", [3]):
        malformed = copy.deepcopy(data)
        next(row for row in malformed["results"] if row.get("quality_all"))["quality_unscored"] = bad
        with pytest.raises(RetainedReportError, match="quality_unscored"):
            retained_results(malformed)


def test_ci_docs_describe_unscorable_frontmatter_as_failed() -> None:
    docs = (Path(__file__).resolve().parents[2] / "docs" / "ci-integration.mdx").read_text(encoding="utf-8")
    rows = {line.split(" | ", 1)[0]: line for line in docs.splitlines() if line.startswith("| `")}

    assert "| `results[].quality_unscored`" in rows
    assert "`report-diff` exits 2" in rows["| `results[].quality_unscored`"]
    assert "frontmatter is too large to score, the result has status `failed` and no score." in docs


def test_json_output_escapes_a_surrogate_file_name(tmp_path: Path) -> None:
    base = tmp_path / "before.json"
    new = tmp_path / "after.json"
    destination = tmp_path / "diff.json"
    _write(base, _document([_stable()]))
    _write(new, _document([_stable(), _finding("odd_name", "Odd file name", path="skills/bad\udcff.md")]))

    result = CliRunner().invoke(cli, ["report-diff", str(base), str(new), "--json", str(destination)])

    assert result.exit_code == 0, result.output
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["new"][0]["file_path"] == "skills/bad\udcff.md"


def _run_validate_json(runner: CliRunner, skill: Path, checks: str, out_dir: Path) -> Path:
    scan = runner.invoke(
        cli, ["validate", str(skill), "--tiers", "1", "--checks", checks, "-r", "json", "-o", str(out_dir)]
    )
    assert scan.exit_code == 0, scan.output
    reports = sorted(out_dir.glob("*.json"))
    assert len(reports) == 1, reports
    return reports[0]


def test_mismatched_checks_exclude_uncovered_findings_and_warn(tmp_path: Path) -> None:
    """Different --checks selections on the same unchanged skill report no new or fixed findings."""
    skill = Path(__file__).parents[1] / "fixtures/skills/simple"
    runner = CliRunner()
    both_report = _run_validate_json(runner, skill, "schema,quality", tmp_path / "both")
    schema_report = _run_validate_json(runner, skill, "schema", tmp_path / "schema")
    quality_report = _run_validate_json(runner, skill, "quality", tmp_path / "quality")

    both_data = json.loads(both_report.read_text(encoding="utf-8"))
    schema_data = json.loads(schema_report.read_text(encoding="utf-8"))
    quality_data = json.loads(quality_report.read_text(encoding="utf-8"))
    schema_occurrences = sum(len(group["occurrences"]) for group in schema_data["finding_groups"])
    quality_occurrences = sum(len(group["occurrences"]) for group in quality_data["finding_groups"])
    assert schema_occurrences > 0
    assert quality_occurrences > 0
    assert sum(len(group["occurrences"]) for group in both_data["finding_groups"]) == (
        schema_occurrences + quality_occurrences
    )

    # schema,quality -> schema: quality findings must not appear as fixed.
    drop_quality_json = tmp_path / "drop-quality.json"
    drop_quality = runner.invoke(
        cli, ["report-diff", str(both_report), str(schema_report), "--fail-on-new", "--json", str(drop_quality_json)]
    )
    assert drop_quality.exit_code == 0, drop_quality.output
    drop_payload = json.loads(drop_quality_json.read_text(encoding="utf-8"))
    assert drop_payload["new"] == []
    assert drop_payload["fixed"] == []
    assert drop_payload["unchanged_count"] == schema_occurrences
    assert len(drop_payload["warnings"]) == 1
    assert "new report did not run QUALITY" in drop_payload["warnings"][0]
    assert drop_payload["warnings"][0] in drop_quality.output
    assert "Fixed" not in drop_quality.output

    # schema -> schema,quality: quality findings must not appear as new or fail --fail-on-new.
    add_quality_json = tmp_path / "add-quality.json"
    add_quality = runner.invoke(
        cli, ["report-diff", str(schema_report), str(both_report), "--fail-on-new", "--json", str(add_quality_json)]
    )
    assert add_quality.exit_code == 0, add_quality.output
    add_payload = json.loads(add_quality_json.read_text(encoding="utf-8"))
    assert add_payload["new"] == []
    assert add_payload["fixed"] == []
    assert add_payload["unchanged_count"] == schema_occurrences
    assert len(add_payload["warnings"]) == 1
    assert "base report did not run QUALITY" in add_payload["warnings"][0]
    assert add_payload["warnings"][0] in add_quality.output
    assert "New" not in add_quality.output

    # quality -> schema: neither quality findings (fixed) nor schema findings (new) are reported,
    # and --fail-on-new exits 2 because no validator ran in both reports.
    disjoint_json = tmp_path / "disjoint.json"
    disjoint = runner.invoke(
        cli, ["report-diff", str(quality_report), str(schema_report), "--fail-on-new", "--json", str(disjoint_json)]
    )
    assert disjoint.exit_code == 2, disjoint.output
    assert "no validator ran in both reports" in disjoint.output
    disjoint_payload = json.loads(disjoint_json.read_text(encoding="utf-8"))
    assert disjoint_payload["new"] == []
    assert disjoint_payload["fixed"] == []
    assert disjoint_payload["unchanged_count"] == 0
    assert len(disjoint_payload["warnings"]) == 1
    assert "base report did not run Schema & Repository Governance" in disjoint_payload["warnings"][0]
    assert "new report did not run QUALITY" in disjoint_payload["warnings"][0]
    assert disjoint_payload["warnings"][0] in disjoint.output


def test_cleanly_skipped_validator_does_not_count_as_coverage_while_covered_findings_diff() -> None:
    def report(*, schema_findings: list[Finding], quality_findings: list[Finding], skip_quality: bool) -> dict:
        schema = ValidationResult(validator_name="Schema")
        for finding in schema_findings:
            schema.add_finding(finding)
        quality = ValidationResult(validator_name="QUALITY")
        if skip_quality:
            quality.metadata["skipped"] = True
            quality.metadata["skip_reason"] = "skipped with --skip"
        else:
            for finding in quality_findings:
                quality.add_finding(finding)
            quality.metadata["quality_scores"] = {
                "overall_score": 80,
                "grade": "B",
                "skill_name": "my-skill",
                "skill_type": "instruction",
                "dimensions": {},
            }
        return json.loads(
            JSONReporter(include_timestamp=False, explicit_skill_name="my-skill").render_all([schema, quality])
        )

    added_schema = _finding("added_schema", "Added schema issue", severity=Severity.HIGH, line=12)
    base = report(schema_findings=[_stable(), _other(line=4)], quality_findings=[_extra()], skip_quality=False)
    new = report(schema_findings=[_stable(), added_schema], quality_findings=[], skip_quality=True)

    diff = diff_reports(base, new)
    payload = json.loads(render_json(diff))
    rendered = _text(diff)

    assert [item.check_name for item in diff.new] == ["added_schema"]
    assert [item.check_name for item in diff.fixed] == ["description_length"]
    assert diff.unchanged_count == 1
    assert diff.coverage_warning is not None
    assert "new report did not run QUALITY" in diff.coverage_warning
    assert "Schema" not in diff.coverage_warning
    assert diff.coverage_warning in rendered
    assert payload["warnings"] == [diff.coverage_warning]

    reverse = diff_reports(new, base)
    assert [item.check_name for item in reverse.new] == ["description_length"]
    assert [item.check_name for item in reverse.fixed] == ["added_schema"]
    assert reverse.unchanged_count == 1
    assert reverse.coverage_warning is not None
    assert "base report did not run QUALITY" in reverse.coverage_warning


@pytest.mark.parametrize("status", ["skipped", "not_run"])
def test_result_row_skipped_by_status_alone_is_not_coverage(status: str) -> None:
    """A result row can record its clean skip in ``status`` with no ``skipped`` bool.

    The QUALITY row below is rendered from a skipped result, then its
    ``skipped`` bool is removed so only the status marks the skip; the
    validator must still not count as coverage, or the baseline's QUALITY
    findings would show up as fixed.
    """
    schema = ValidationResult(validator_name="Schema")
    schema.add_finding(_stable())
    quality = ValidationResult(validator_name="QUALITY")
    quality.metadata["skipped"] = True
    quality.metadata["skip_reason"] = "skipped with --skip"
    new = json.loads(JSONReporter(include_timestamp=False).render_all([schema, quality]))
    [row] = [item for item in new["results"] if item["validator"] == "QUALITY"]
    assert row["status"] == "skipped"
    assert row.pop("skipped") is True
    row["status"] = status

    diff = diff_reports(_document([_stable(), _other(line=4), _extra()]), new)

    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count == 1
    assert diff.coverage_warning is not None
    assert "new report did not run QUALITY" in diff.coverage_warning


@pytest.mark.parametrize("status", ["skipped", "not_run"])
def test_saved_reports_with_status_only_skipped_quality_compare(tmp_path: Path, status: str) -> None:
    """The saved-report CLI treats a status-only skipped QUALITY row as skipped, not unscored."""

    def report(*, schema_findings: list[Finding]) -> dict:
        schema = ValidationResult(validator_name="Schema")
        for finding in schema_findings:
            schema.add_finding(finding)
        quality = ValidationResult(validator_name="QUALITY")
        quality.metadata["skipped"] = True
        quality.metadata["skip_reason"] = "skipped with --skip"
        document = json.loads(JSONReporter(include_timestamp=False).render_all([schema, quality]))
        [row] = [item for item in document["results"] if item["validator"] == "QUALITY"]
        assert row.pop("skipped") is True
        row["status"] = status
        row.pop("quality", None)
        return document

    added = _finding("added_schema", "Added schema issue", severity=Severity.HIGH, line=12)
    base = tmp_path / "base.json"
    new = tmp_path / "new.json"
    _write(base, report(schema_findings=[_stable()]))
    _write(new, report(schema_findings=[_stable(), added]))

    assert load_report(new)
    destination = tmp_path / "diff.json"
    result = CliRunner().invoke(cli, ["report-diff", str(base), str(new), "--json", str(destination)])

    assert result.exit_code == 0, result.output
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert [item["check_name"] for item in payload["new"]] == ["added_schema"]
    assert payload["fixed"] == []


def test_mixed_validator_group_keeps_covered_occurrence_and_deduplicated_contributors(tmp_path: Path) -> None:
    def unsafe(line: int) -> Finding:
        return _finding(
            "unsafe_command",
            "Unsafe command execution",
            category="SECURITY",
            severity=Severity.HIGH,
            path="skills/my-skill/scripts/run.py",
            line=line,
        )

    base_security = ValidationResult(validator_name="SECURITY")
    base_security.add_finding(unsafe(4))
    base = json.loads(JSONReporter(include_timestamp=False).render_all([base_security]))

    # CODE_RISK comes first so the shared location at line 20 keeps CODE_RISK as
    # its compatibility validator field while recording both contributors.
    new_code_risk = ValidationResult(validator_name="CODE_RISK")
    new_code_risk.add_finding(unsafe(15))
    new_code_risk.add_finding(unsafe(20))
    new_security = ValidationResult(validator_name="SECURITY")
    new_security.add_finding(unsafe(4))
    new_security.add_finding(unsafe(10))
    new_security.add_finding(unsafe(20))
    new = json.loads(JSONReporter(include_timestamp=False).render_all([new_code_risk, new_security]))

    [group] = new["finding_groups"]
    assert group["validators"] == ["CODE_RISK", "SECURITY"]
    by_line = {item["line_number"]: item for item in group["occurrences"]}
    assert by_line[10]["validator"] == "SECURITY"
    assert by_line[15]["validator"] == "CODE_RISK"
    assert by_line[20]["validator"] == "CODE_RISK"
    assert by_line[20]["validators"] == ["CODE_RISK", "SECURITY"]

    diff = diff_reports(base, new)
    assert [item.line_number for item in diff.new] == [10, 20]
    assert diff.fixed == ()
    assert diff.unchanged_count == 1
    assert diff.coverage_warning is not None
    assert "base report did not run CODE_RISK" in diff.coverage_warning

    base_file = tmp_path / "base.json"
    new_file = tmp_path / "new.json"
    _write(base_file, base)
    _write(new_file, new)
    result = CliRunner().invoke(cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new"])
    assert result.exit_code == 1, result.output
    assert "Findings: 2 new, 0 fixed, 1 unchanged" in result.output

    reverse = diff_reports(new, base)
    assert reverse.new == ()
    assert [item.line_number for item in reverse.fixed] == [10, 20]
    assert reverse.unchanged_count == 1


def test_older_report_recovers_shared_occurrence_contributors_from_results(tmp_path: Path) -> None:
    def unsafe(line: int) -> Finding:
        return _finding(
            "unsafe_command",
            "Unsafe command execution",
            category="SECURITY",
            severity=Severity.HIGH,
            path="skills/my-skill/scripts/run.py",
            line=line,
        )

    base_code_risk = ValidationResult(validator_name="CODE_RISK")
    base_code_risk.add_finding(unsafe(20))
    base_security = ValidationResult(validator_name="SECURITY")
    base_security.add_finding(unsafe(20))
    base = json.loads(JSONReporter(include_timestamp=False).render_all([base_code_risk, base_security]))
    # An older saved report keeps only the first validator on a shared occurrence.
    for group in base["finding_groups"]:
        group["validators"] = ["CODE_RISK"]
        for occurrence in group["occurrences"]:
            occurrence.pop("validators", None)
            occurrence["validator"] = "CODE_RISK"

    new_security = ValidationResult(validator_name="SECURITY")
    new_security.add_finding(unsafe(20))
    new = json.loads(JSONReporter(include_timestamp=False).render_all([new_security]))

    diff = diff_reports(base, new)
    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count == 1

    base_file = tmp_path / "base.json"
    new_file = tmp_path / "new.json"
    _write(base_file, base)
    _write(new_file, new)
    result = CliRunner().invoke(cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new"])
    assert result.exit_code == 0, result.output

    reverse = diff_reports(new, base)
    assert reverse.new == ()
    assert reverse.fixed == ()
    assert reverse.unchanged_count == 1


def test_uncovered_occurrence_does_not_steal_pairing_from_moved_covered_occurrence(tmp_path: Path) -> None:
    def unsafe(line: int) -> Finding:
        return _finding(
            "unsafe_command",
            "Unsafe command execution",
            category="SECURITY",
            severity=Severity.HIGH,
            path="skills/my-skill/scripts/run.py",
            line=line,
        )

    base_security = ValidationResult(validator_name="SECURITY")
    base_security.add_finding(unsafe(4))
    base = json.loads(JSONReporter(include_timestamp=False).render_all([base_security]))

    new_security = ValidationResult(validator_name="SECURITY")
    new_security.add_finding(unsafe(10))
    new_code_risk = ValidationResult(validator_name="CODE_RISK")
    new_code_risk.add_finding(unsafe(6))
    new = json.loads(JSONReporter(include_timestamp=False).render_all([new_security, new_code_risk]))

    diff = diff_reports(base, new)
    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count == 1
    assert diff.coverage_warning is not None
    assert "base report did not run CODE_RISK" in diff.coverage_warning

    base_file = tmp_path / "base.json"
    new_file = tmp_path / "new.json"
    _write(base_file, base)
    _write(new_file, new)
    result = CliRunner().invoke(cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new"])
    assert result.exit_code == 0, result.output
    assert "Findings: 0 new, 0 fixed, 1 unchanged" in result.output

    reverse = diff_reports(new, base)
    assert reverse.new == ()
    assert reverse.fixed == ()
    assert reverse.unchanged_count == 1
    assert reverse.coverage_warning is not None
    assert "new report did not run CODE_RISK" in reverse.coverage_warning

    code_risk_only_result = ValidationResult(validator_name="CODE_RISK")
    code_risk_only_result.add_finding(unsafe(4))
    code_risk_only = json.loads(JSONReporter(include_timestamp=False).render_all([code_risk_only_result]))
    disjoint = diff_reports(base, code_risk_only)
    assert disjoint.new == ()
    assert disjoint.fixed == ()
    assert disjoint.unchanged_count == 0
    assert disjoint.coverage_warning is not None
    assert "base report did not run CODE_RISK" in disjoint.coverage_warning
    assert "new report did not run SECURITY" in disjoint.coverage_warning
    assert disjoint.comparable is False
    assert diff.comparable is True

    disjoint_file = tmp_path / "code_risk_only.json"
    _write(disjoint_file, code_risk_only)
    gated = CliRunner().invoke(cli, ["report-diff", str(base_file), str(disjoint_file), "--fail-on-new"])
    assert gated.exit_code == 2, gated.output
    assert "no validator ran in both reports" in gated.output
    ungated = CliRunner().invoke(cli, ["report-diff", str(base_file), str(disjoint_file)])
    assert ungated.exit_code == 0, ungated.output
    assert "Findings: 0 new, 0 fixed, 0 unchanged" in ungated.output


def test_uncovered_high_sibling_does_not_raise_covered_low_severity_gate(tmp_path: Path) -> None:
    def doc_issue(severity: Severity, line: int) -> Finding:
        return _finding(
            "ambiguous_instruction",
            "Instruction wording is ambiguous",
            category="DOCUMENTATION",
            severity=severity,
            path=_SKILL,
            line=line,
        )

    def render(*results: ValidationResult) -> dict:
        return json.loads(JSONReporter(include_timestamp=False).render_all(list(results)))

    base = render(ValidationResult(validator_name="DOCUMENTATION"))
    base_both = render(
        ValidationResult(validator_name="DOCUMENTATION"),
        ValidationResult(validator_name="OPTIONAL_REVIEW"),
    )

    # Without an uncovered sibling, a new LOW occurrence passes --min-severity high.
    low_only_docs = ValidationResult(validator_name="DOCUMENTATION")
    low_only_docs.add_finding(doc_issue(Severity.LOW, 4))
    low_only = render(low_only_docs)

    low_diff = diff_reports(base, low_only)
    assert [(item.line_number, item.severity) for item in low_diff.new] == [(4, "low")]
    assert low_diff.coverage_warning is None

    # Adding an uncovered HIGH sibling at another line raises the JSON group's
    # maximum severity to HIGH, but the covered LOW location must stay LOW.
    docs_with_sibling = ValidationResult(validator_name="DOCUMENTATION")
    docs_with_sibling.add_finding(doc_issue(Severity.LOW, 4))
    optional_high = ValidationResult(validator_name="OPTIONAL_REVIEW")
    optional_high.add_finding(doc_issue(Severity.HIGH, 20))
    with_uncovered_high = render(docs_with_sibling, optional_high)

    [group] = with_uncovered_high["finding_groups"]
    assert group["severity"] == "high"
    assert len(group["occurrences"]) == 2

    sibling_diff = diff_reports(base, with_uncovered_high)
    assert [(item.line_number, item.severity) for item in sibling_diff.new] == [(4, "low")]
    assert sibling_diff.fixed == ()
    assert sibling_diff.unchanged_count == 0
    assert sibling_diff.coverage_warning is not None
    assert "base report did not run OPTIONAL_REVIEW" in sibling_diff.coverage_warning

    reverse_diff = diff_reports(with_uncovered_high, base)
    assert reverse_diff.new == ()
    assert [(item.line_number, item.severity) for item in reverse_diff.fixed] == [(4, "low")]

    # Even when the uncovered HIGH lands on the exact same line, the covered
    # validator's LOW severity is preserved.
    docs_same_line = ValidationResult(validator_name="DOCUMENTATION")
    docs_same_line.add_finding(doc_issue(Severity.LOW, 4))
    optional_same_line = ValidationResult(validator_name="OPTIONAL_REVIEW")
    optional_same_line.add_finding(doc_issue(Severity.HIGH, 4))
    with_uncovered_same_line = render(docs_same_line, optional_same_line)

    same_line_diff = diff_reports(base, with_uncovered_same_line)
    assert [(item.line_number, item.severity) for item in same_line_diff.new] == [(4, "low")]
    assert same_line_diff.coverage_warning is not None
    assert "base report did not run OPTIONAL_REVIEW" in same_line_diff.coverage_warning

    # A genuinely comparable HIGH (from a validator that ran in the baseline)
    # preserves LOW on line 4, reports HIGH on line 20, and trips the gate.
    comparable_docs = ValidationResult(validator_name="DOCUMENTATION")
    comparable_docs.add_finding(doc_issue(Severity.LOW, 4))
    comparable_docs.add_finding(doc_issue(Severity.HIGH, 20))
    with_comparable_high = render(comparable_docs)

    comparable_diff = diff_reports(base, with_comparable_high)
    assert [(item.line_number, item.severity) for item in comparable_diff.new] == [(20, "high"), (4, "low")]
    assert comparable_diff.coverage_warning is None

    covered_both_diff = diff_reports(base_both, with_uncovered_high)
    assert [(item.line_number, item.severity) for item in covered_both_diff.new] == [(20, "high"), (4, "low")]
    assert covered_both_diff.coverage_warning is None

    runner = CliRunner()
    base_file = tmp_path / "base.json"
    base_both_file = tmp_path / "base-both.json"
    low_only_file = tmp_path / "low-only.json"
    uncovered_high_file = tmp_path / "uncovered-high.json"
    uncovered_same_line_file = tmp_path / "uncovered-same-line.json"
    comparable_high_file = tmp_path / "comparable-high.json"
    _write(base_file, base)
    _write(base_both_file, base_both)
    _write(low_only_file, low_only)
    _write(uncovered_high_file, with_uncovered_high)
    _write(uncovered_same_line_file, with_uncovered_same_line)
    _write(comparable_high_file, with_comparable_high)

    for tag, target_file in (
        ("low-only", low_only_file),
        ("uncovered-high", uncovered_high_file),
        ("uncovered-same-line", uncovered_same_line_file),
    ):
        diff_json = tmp_path / f"{tag}-diff.json"
        res = runner.invoke(
            cli,
            [
                "report-diff",
                str(base_file),
                str(target_file),
                "--fail-on-new",
                "--min-severity=high",
                "--json",
                str(diff_json),
            ],
        )
        assert res.exit_code == 0, res.output
        payload = json.loads(diff_json.read_text(encoding="utf-8"))
        assert [(item["line_number"], item["severity"]) for item in payload["new"]] == [(4, "low")]
        assert "  LOW       " in res.output
        assert "  HIGH      " not in res.output

    for base_path, target_file in (
        (base_file, comparable_high_file),
        (base_both_file, uncovered_high_file),
    ):
        res = runner.invoke(
            cli, ["report-diff", str(base_path), str(target_file), "--fail-on-new", "--min-severity=high"]
        )
        assert res.exit_code == 1, res.output
        assert "  HIGH      " in res.output
        assert "  LOW       " in res.output


def test_folded_occurrences_preserve_per_validator_severity(tmp_path: Path) -> None:
    base = json.loads(JSONReporter(include_timestamp=False).render_all([ValidationResult(validator_name="PII")]))

    pii = ValidationResult(validator_name="PII")
    pii.add_finding(
        Finding(
            category="PII",
            severity=Severity.LOW,
            check_name="email_address",
            message="Email address found",
            file_path=_SKILL,
            line_number=4,
            metadata={"occurrences": [{"file": _SKILL, "line": 4}, {"file": _SKILL, "line": 10}]},
        )
    )
    optional = ValidationResult(validator_name="OPTIONAL_PII")
    optional.add_finding(
        Finding(
            category="PII",
            severity=Severity.HIGH,
            check_name="email_address",
            message="Email address found",
            file_path=_SKILL,
            line_number=20,
        )
    )
    new = json.loads(JSONReporter(include_timestamp=False).render_all([pii, optional]))

    [group] = new["finding_groups"]
    assert group["severity"] == "high"
    assert len(group["occurrences"]) == 3

    diff = diff_reports(base, new)
    assert [(item.line_number, item.severity) for item in diff.new] == [(4, "low"), (10, "low")]
    assert diff.coverage_warning is not None
    assert "base report did not run OPTIONAL_PII" in diff.coverage_warning

    base_file = tmp_path / "base.json"
    new_file = tmp_path / "new.json"
    _write(base_file, base)
    _write(new_file, new)
    result = CliRunner().invoke(
        cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new", "--min-severity=high"]
    )
    assert result.exit_code == 0, result.output


def test_folded_occurrences_of_a_folder_report_keep_per_validator_severity(tmp_path: Path) -> None:
    # A folder report records each skill's folder path on its findings, and the
    # occurrence ID includes it; folded locations must use the same identity.
    skill_path = "skills/my-skill"
    metadata = {
        "collection_skill_path": skill_path,
        "occurrences": [{"file": _SKILL, "line": 4}, {"file": _SKILL, "line": 10}],
    }
    base = json.loads(JSONReporter(include_timestamp=False).render_all([ValidationResult(validator_name="PII")]))

    folded = Finding(
        category="PII",
        severity=Severity.LOW,
        check_name="email_address",
        message="Email address found",
        file_path=_SKILL,
        line_number=4,
        metadata=metadata,
    )
    pii = ValidationResult(validator_name="PII")
    pii.add_finding(folded)
    optional = ValidationResult(validator_name="OPTIONAL_PII")
    optional.add_finding(
        Finding(
            category="PII",
            severity=Severity.HIGH,
            check_name="email_address",
            message="Email address found",
            file_path=_SKILL,
            line_number=20,
            metadata={"collection_skill_path": skill_path},
        )
    )
    new = json.loads(JSONReporter(include_timestamp=False).render_all([pii, optional]))

    [raw] = next(result for result in new["results"] if result["validator"] == "PII")["findings"]
    folded_ids = [occurrence_id for occurrence_id, _ in _finding_occurrences(raw, raw["finding_id"])]
    assert folded_ids[1:] == [folded.location_occurrence_id(_SKILL, 10)]
    assert folded.location_occurrence_id(_SKILL, 10) != Finding.occurrence_id_for(raw["finding_id"], _SKILL, 10)

    [group] = new["finding_groups"]
    assert group["severity"] == "high"
    assert len(group["occurrences"]) == 3
    assert folded.location_occurrence_id(_SKILL, 10) in {occ["occurrence_id"] for occ in group["occurrences"]}

    diff = diff_reports(base, new)
    assert [(item.line_number, item.severity) for item in diff.new] == [(4, "low"), (10, "low")]
    assert diff.coverage_warning is not None
    assert "base report did not run OPTIONAL_PII" in diff.coverage_warning

    base_file = tmp_path / "base.json"
    new_file = tmp_path / "new.json"
    _write(base_file, base)
    _write(new_file, new)
    result = CliRunner().invoke(
        cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new", "--min-severity=high"]
    )
    assert result.exit_code == 0, result.output


def test_group_provenance_fallback_when_occurrence_has_no_validator() -> None:
    base = {
        "version": "1",
        "results": [{"validator": "SECURITY", "findings": []}],
        "finding_groups": [],
    }
    new = {
        "version": "1",
        "results": [
            {"validator": "SECURITY", "findings": []},
            {"validator": "CODE_RISK", "findings": []},
        ],
        "finding_groups": [
            {
                "finding_id": "SEF-code-only",
                "severity": "high",
                "category": "SECURITY",
                "check_name": "code_only",
                "message": "Reported only by CODE_RISK",
                "validators": ["CODE_RISK"],
                "occurrences": [{"occurrence_id": "occ-code", "file_path": _SKILL, "line_number": 5}],
            },
            {
                "finding_id": "SEF-sec-only",
                "severity": "high",
                "category": "SECURITY",
                "check_name": "sec_only",
                "message": "Reported by SECURITY",
                "validators": ["SECURITY"],
                "occurrences": [{"occurrence_id": "occ-sec", "file_path": _SKILL, "line_number": 6}],
            },
            {
                "finding_id": "SEF-both",
                "severity": "high",
                "category": "SECURITY",
                "check_name": "both_validators",
                "message": "Reported by SECURITY and CODE_RISK",
                "validators": ["CODE_RISK", "SECURITY"],
                "occurrences": [{"occurrence_id": "occ-both", "file_path": _SKILL, "line_number": 7}],
            },
        ],
    }

    diff = diff_reports(base, new)
    assert [item.finding_id for item in diff.new] == ["SEF-sec-only", "SEF-both"]
    assert diff.fixed == ()
    assert diff.coverage_warning is not None
    assert "base report did not run CODE_RISK" in diff.coverage_warning

    # Without results metadata, baseline coverage is unknown and every group counts as covered.
    unknown_base = {"version": "1", "finding_groups": []}
    unknown_diff = diff_reports(unknown_base, new)
    assert [item.finding_id for item in unknown_diff.new] == ["SEF-code-only", "SEF-sec-only", "SEF-both"]
    assert unknown_diff.coverage_warning is None


def test_lint_scripts_records_target_path_and_pairs_across_checkouts(tmp_path: Path) -> None:
    fixture = Path(__file__).parents[1] / "fixtures/skills/lookup-code"
    checkout_a = tmp_path / "checkout-a" / "lookup-code"
    checkout_b = tmp_path / "checkout-b" / "lookup-code"
    shutil.copytree(fixture, checkout_a)
    shutil.copytree(fixture, checkout_b)

    runner = CliRunner()
    reports_a = tmp_path / "reports-a"
    reports_b = tmp_path / "reports-b"
    scan_a = runner.invoke(cli, ["lint-scripts", str(checkout_a), "-r", "json", "-o", str(reports_a)])
    scan_b = runner.invoke(cli, ["lint-scripts", str(checkout_b), "-r", "json", "-o", str(reports_b)])

    assert scan_a.exit_code == 0, scan_a.output
    assert scan_b.exit_code == 0, scan_b.output
    report_a_path = reports_a / "skillevaluator-script-lint.json"
    report_b_path = reports_b / "skillevaluator-script-lint.json"
    base_report = load_report(report_a_path)
    new_report = load_report(report_b_path)

    assert base_report["target_path"] == str(checkout_a.resolve())
    assert new_report["target_path"] == str(checkout_b.resolve())
    assert base_report["target_kind"] == new_report["target_kind"] == "directory"
    occurrences = [occ for group in base_report["finding_groups"] for occ in group["occurrences"]]
    assert occurrences
    assert all(Path(occ["file_path"]).suffix == ".py" for occ in occurrences)

    diff = diff_reports(base_report, new_report)
    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count == len(occurrences)

    legacy_diff = diff_reports(dict(base_report, target_path=None), dict(new_report, target_path=None))
    assert len(legacy_diff.new) == len(legacy_diff.fixed) == len(occurrences)
    assert legacy_diff.unchanged_count == 0

    cli_diff = runner.invoke(cli, ["report-diff", str(report_a_path), str(report_b_path), "--fail-on-new"])
    assert cli_diff.exit_code == 0, cli_diff.output
    assert f"Findings: 0 new, 0 fixed, {len(occurrences)} unchanged" in cli_diff.output


@pytest.mark.parametrize(
    ("command", "runner_name", "report_file"),
    [
        ("quality-check", "run_quality_check", "skillevaluator-quality.json"),
        ("rubric-eval", "run_rubric_eval", "skillevaluator-rubric.json"),
        ("security-scan", "run_security_scan", "skillevaluator-security.json"),
        ("pii-scan", "run_pii_scan", "skillevaluator-pii.json"),
        ("lint-scripts", "run_lint_scripts", "skillevaluator-script-lint.json"),
    ],
)
def test_standalone_tier1_commands_record_absolute_target_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    runner_name: str,
    report_file: str,
) -> None:
    from skillevaluator import cli as cli_module

    skill = tmp_path / "checkout" / "sample-skill"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: sample-skill\ndescription: Sample skill.\n---\n# Sample\n", encoding="utf-8"
    )
    reports = tmp_path / "reports"
    monkeypatch.setattr(cli_module, runner_name, lambda *_args, **_kwargs: [ValidationResult(validator_name="CHECK")])
    monkeypatch.chdir(skill.parent)

    invocation = CliRunner().invoke(cli, [command, "sample-skill", "-r", "json", "-o", str(reports)])

    assert invocation.exit_code == 0, invocation.output
    payload = json.loads((reports / report_file).read_text(encoding="utf-8"))
    assert payload["target_path"] == str(skill.resolve())


def test_split_label_handles_stacked_labels() -> None:
    assert _split_label("[alpha] [beta] /work/alpha/SKILL.md") == ("[alpha] [beta] ", "/work/alpha/SKILL.md")
    assert _split_label("[alpha] relative/SKILL.md") == ("", "[alpha] relative/SKILL.md")
    assert _split_label("[alpha /work/SKILL.md") == ("", "[alpha /work/SKILL.md")


def test_split_label_stays_linear_in_label_count() -> None:
    # Two million labels split in well under a second; the old split-per-label
    # loop copied the remaining string each time and needs minutes here.
    labels = "[] " * 2_000_000

    started = time.monotonic()
    result = _split_label(labels + "/work/SKILL.md")

    assert result == (labels, "/work/SKILL.md")
    assert time.monotonic() - started < 10


def test_raised_severity_lands_in_changed_not_new_and_does_not_fail_gate(tmp_path: Path) -> None:
    base_finding = _finding(
        "description_length",
        "Description is shorter than 20 characters",
        severity=Severity.LOW,
        line=4,
    )
    new_finding = _finding(
        "description_length",
        "Description is shorter than 20 characters",
        severity=Severity.CRITICAL,
        line=4,
    )
    assert base_finding.finding_id == new_finding.finding_id
    assert base_finding.occurrence_id == new_finding.occurrence_id

    base_doc = _document([base_finding])
    new_doc = _document([new_finding])
    diff = diff_reports(base_doc, new_doc)

    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count == 1
    assert len(diff.changed) == 1
    change = diff.changed[0]
    assert change.finding_id == new_finding.finding_id
    assert change.occurrence_id == new_finding.occurrence_id
    assert change.file_path == _SKILL
    assert change.line_number == 4
    assert change.base_severity == "low"
    assert change.new_severity == "critical"

    base_file = tmp_path / "base.json"
    new_file = tmp_path / "new.json"
    diff_json = tmp_path / "diff.json"
    _write(base_file, base_doc)
    _write(new_file, new_doc)

    result = CliRunner().invoke(
        cli,
        [
            "report-diff",
            str(base_file),
            str(new_file),
            "--fail-on-new",
            "--min-severity",
            "high",
            "--json",
            str(diff_json),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Findings: 0 new, 0 fixed, 1 unchanged (1 severity raised)" in result.output
    assert "Severity raised" in result.output
    assert "LOW -> CRITICAL" in result.output
    assert "New" not in result.output

    payload = json.loads(diff_json.read_text(encoding="utf-8"))
    assert payload["new"] == []
    assert payload["fixed"] == []
    assert payload["unchanged_count"] == 1
    assert payload["changed"] == [
        {
            "finding_id": new_finding.finding_id,
            "occurrence_id": new_finding.occurrence_id,
            "base_severity": "low",
            "new_severity": "critical",
            "category": "schema",
            "check_name": "description_length",
            "message": "Description is shorter than 20 characters",
            "file_path": _SKILL,
            "line_number": 4,
            "suggestion": None,
        }
    ]


def test_lowered_or_same_severity_is_not_in_changed() -> None:
    base_doc = _document(
        [
            _finding("description_length", "Short description", severity=Severity.CRITICAL, line=4),
            _finding("name_consistency", "Name mismatch", severity=Severity.HIGH, line=2),
        ]
    )
    new_doc = _document(
        [
            _finding("description_length", "Short description", severity=Severity.LOW, line=4),
            _finding("name_consistency", "Name mismatch", severity=Severity.HIGH, line=2),
        ]
    )

    diff = diff_reports(base_doc, new_doc)

    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.changed == ()
    assert diff.unchanged_count == 2
    assert "Severity raised" not in _text(diff)
    assert json.loads(render_json(diff))["changed"] == []


def test_moved_line_with_raised_severity_lands_in_changed() -> None:
    base_doc = _document([_finding("description_length", "Short description", severity=Severity.LOW, line=4)])
    new_doc = _document([_finding("description_length", "Short description", severity=Severity.HIGH, line=12)])

    diff = diff_reports(base_doc, new_doc)

    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count == 1
    assert len(diff.changed) == 1
    assert diff.changed[0].base_severity == "low"
    assert diff.changed[0].new_severity == "high"
    assert diff.changed[0].line_number == 12
    assert diff.changed[0].file_path == _SKILL


def _write_minimal_skill(directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Short.\n---\n# {name}\n",
        encoding="utf-8",
    )
    return directory


def _run_quality_json(runner: CliRunner, skill_dir: Path, out_dir: Path) -> Path:
    scan = runner.invoke(cli, ["quality-check", str(skill_dir), "-r", "json", "-o", str(out_dir)])
    assert scan.exit_code in (0, 1), scan.output
    report = out_dir / "skillevaluator-quality.json"
    assert report.is_file(), scan.output
    return report


def test_different_skills_warn_and_still_compare_under_fail_on_new(tmp_path: Path) -> None:
    runner = CliRunner()
    alpha_dir = _write_minimal_skill(tmp_path / "alpha", "alpha")
    beta_dir = _write_minimal_skill(tmp_path / "beta", "beta")
    alpha_path = _run_quality_json(runner, alpha_dir, tmp_path / "reports-alpha")
    beta_path = _run_quality_json(runner, beta_dir, tmp_path / "reports-beta")

    alpha_report = load_report(alpha_path)
    beta_report = load_report(beta_path)
    assert alpha_report["target_path"] == str(alpha_dir.resolve())
    assert beta_report["target_path"] == str(beta_dir.resolve())
    assert [item["name"] for item in alpha_report["skills"]] == ["alpha"]
    assert [item["name"] for item in beta_report["skills"]] == ["beta"]

    diff = diff_reports(alpha_report, beta_report)
    assert diff.same_skills is False
    assert diff.skills_warning is not None
    assert "reports describe different skills (alpha and beta)" in diff.skills_warning
    assert diff.skills_warning in _text(diff)
    assert diff.skills_warning in json.loads(render_json(diff))["warnings"]

    diff_json = tmp_path / "diff.json"
    gated = runner.invoke(
        cli,
        [
            "report-diff",
            str(alpha_path),
            str(beta_path),
            "--fail-on-new",
            "--min-severity",
            "high",
            "--json",
            str(diff_json),
        ],
    )
    assert gated.exit_code == 0, gated.output
    assert "--fail-on-new needs reports of the same skill" not in gated.output
    assert diff.skills_warning in gated.output
    assert diff.skills_warning in json.loads(diff_json.read_text(encoding="utf-8"))["warnings"]

    ungated = runner.invoke(cli, ["report-diff", str(alpha_path), str(beta_path)])
    assert ungated.exit_code == 0, ungated.output
    assert diff.skills_warning in ungated.output


def test_same_skill_across_different_checkout_roots_pairs_with_no_skills_warning(tmp_path: Path) -> None:
    runner = CliRunner()
    checkout_a = _write_minimal_skill(tmp_path / "checkout-a" / "alpha", "alpha")
    checkout_b = _write_minimal_skill(tmp_path / "checkout-b" / "alpha", "alpha")
    report_a_path = _run_quality_json(runner, checkout_a, tmp_path / "reports-a")
    report_b_path = _run_quality_json(runner, checkout_b, tmp_path / "reports-b")

    report_a = load_report(report_a_path)
    report_b = load_report(report_b_path)
    assert report_a["target_path"] == str(checkout_a.resolve())
    assert report_b["target_path"] == str(checkout_b.resolve())
    assert [item["name"] for item in report_a["skills"]] == ["alpha"]
    assert [item["name"] for item in report_b["skills"]] == ["alpha"]

    diff = diff_reports(report_a, report_b)
    assert diff.same_skills is True
    assert diff.skills_warning is None
    assert diff.new == ()
    assert diff.fixed == ()
    assert diff.unchanged_count > 0
    assert json.loads(render_json(diff))["warnings"] == []

    gated = runner.invoke(
        cli, ["report-diff", str(report_a_path), str(report_b_path), "--fail-on-new", "--min-severity", "high"]
    )
    assert gated.exit_code == 0, gated.output
    assert "different skills" not in gated.output


def test_plain_folder_rescanned_in_place_preserves_remaining_folded_finding(tmp_path: Path) -> None:
    """Removing a folded PII occurrence leaves the remaining occurrence unchanged."""
    runner = CliRunner()
    docs = tmp_path / "docs"
    docs.mkdir()
    email = "Contact jane.doe@northwind-mail.com for access.\n"
    (docs / "a.md").write_text("# A\n" + email, encoding="utf-8")
    (docs / "b.md").write_text("# B\n" + email, encoding="utf-8")

    def scan(out: Path) -> Path:
        result = runner.invoke(cli, ["pii-scan", str(docs), "-r", "json", "-o", str(out)])
        assert result.exit_code in (0, 1), result.output
        return out / "skillevaluator-pii.json"

    base_path = scan(tmp_path / "reports-base")
    (docs / "b.md").write_text("# B\nNo contact details here.\n", encoding="utf-8")
    new_path = scan(tmp_path / "reports-new")

    gated = runner.invoke(cli, ["report-diff", str(base_path), str(new_path), "--fail-on-new"])
    assert gated.exit_code == 0, gated.output
    assert "0 new, 1 fixed, 1 unchanged" in gated.output


@pytest.mark.parametrize(
    ("command", "report_file"),
    [
        ("pii-scan", "skillevaluator-pii.json"),
        ("lint-scripts", "skillevaluator-script-lint.json"),
    ],
)
def test_one_skill_checked_out_under_two_folder_names_compares(tmp_path: Path, command: str, report_file: str) -> None:
    """A single-skill report is named after its folder, so ``base/`` and ``head/`` differ in name only."""
    fixture = Path(__file__).parents[1] / "fixtures/skills/lookup-code"
    if command == "pii-scan":
        fixture = tmp_path / "source"
        fixture.mkdir()
        (fixture / "SKILL.md").write_text(
            "---\nname: lookup\ndescription: Short.\n---\n# Lookup\nMail jane.doe@northwind-mail.com.\n",
            encoding="utf-8",
        )
    base_dir = tmp_path / "base"
    head_dir = tmp_path / "head"
    shutil.copytree(fixture, base_dir)
    shutil.copytree(fixture, head_dir)

    runner = CliRunner()
    reports: list[Path] = []
    for checkout in (base_dir, head_dir):
        out = tmp_path / f"reports-{checkout.name}"
        scan = runner.invoke(cli, [command, str(checkout), "-r", "json", "-o", str(out)])
        assert scan.exit_code in (0, 1), scan.output
        reports.append(out / report_file)

    base_report, head_report = (load_report(path) for path in reports)
    occurrences = [occ for group in base_report["finding_groups"] for occ in group["occurrences"]]
    assert occurrences

    diff = diff_reports(base_report, head_report)
    assert (diff.new, diff.fixed, diff.unchanged_count) == ((), (), len(occurrences))

    gated = runner.invoke(cli, ["report-diff", str(reports[0]), str(reports[1]), "--fail-on-new"])
    assert gated.exit_code == 0, gated.output
    assert f"0 new, 0 fixed, {len(occurrences)} unchanged" in gated.output


def test_missing_or_empty_skills_list_keeps_old_behavior(tmp_path: Path) -> None:
    alpha_root = str(tmp_path / "alpha")
    beta_root = str(tmp_path / "beta")
    base_result = ValidationResult(validator_name="Schema")
    base_result.add_finding(_stable_at(f"{alpha_root}/SKILL.md", 2))
    new_result = ValidationResult(validator_name="Schema")
    new_result.add_finding(_stable_at(f"{beta_root}/SKILL.md", 2))

    base = json.loads(
        JSONReporter(include_timestamp=False, target_path=alpha_root, explicit_skill_name="alpha").render_all(
            [base_result]
        )
    )
    new = json.loads(
        JSONReporter(include_timestamp=False, target_path=beta_root, explicit_skill_name="beta").render_all(
            [new_result]
        )
    )
    assert diff_reports(base, new).same_skills is False

    base_missing = dict(base)
    base_missing.pop("skills")
    new_empty = dict(new, skills=[])
    new_blank = dict(new, skills=[{"name": "   ", "passed": True, "issue_count": 0}])

    for left, right in ((base_missing, new), (base, new_empty), (base, new_blank)):
        diff = diff_reports(left, right)
        assert diff.same_skills is True
        assert diff.skills_warning is None
        assert diff.new == ()
        assert diff.fixed == ()
        assert diff.unchanged_count == 1
        assert json.loads(render_json(diff))["warnings"] == []

    base_file = tmp_path / "base-missing.json"
    new_file = tmp_path / "new.json"
    _write(base_file, base_missing)
    _write(new_file, new)
    result = CliRunner().invoke(
        cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new", "--min-severity", "high"]
    )
    assert result.exit_code == 0, result.output
    assert "different skills" not in result.output


def test_overlapping_catalog_skills_do_not_warn_and_disjoint_names_are_bounded(tmp_path: Path) -> None:
    def schema_catalog(members: dict[str, list[Finding]]) -> dict:
        schema = ValidationResult(validator_name="Schema")
        for name, findings in members.items():
            member = ValidationResult(validator_name="Schema")
            for finding in findings:
                member.add_finding(finding)
            schema.merge_with_prefix(member, name)
        return json.loads(JSONReporter(include_timestamp=False).render_all([schema]))

    base = schema_catalog(
        {
            "alpha": [_stable_at("/work/base/alpha/SKILL.md", 2)],
            "beta": [_stable_at("/work/base/beta/SKILL.md", 2)],
        }
    )
    new = schema_catalog(
        {
            "beta": [_stable_at("/work/new/beta/SKILL.md", 2)],
            "gamma": [_stable_at("/work/new/gamma/SKILL.md", 2)],
        }
    )
    assert {item["name"] for item in base["skills"]} == {"alpha", "beta"}
    assert {item["name"] for item in new["skills"]} == {"beta", "gamma"}

    overlap = diff_reports(base, new)
    assert overlap.same_skills is True
    assert overlap.skills_warning is None
    assert json.loads(render_json(overlap))["warnings"] == []

    base_file = tmp_path / "cat-base.json"
    new_file = tmp_path / "cat-new.json"
    _write(base_file, base)
    _write(new_file, new)
    gated = CliRunner().invoke(
        cli, ["report-diff", str(base_file), str(new_file), "--fail-on-new", "--min-severity", "critical"]
    )
    assert gated.exit_code == 0, gated.output
    assert "different skills" not in gated.output

    many_base = {
        "version": "1",
        "finding_groups": [],
        "skills": [{"name": f"skill-{index}", "passed": True, "issue_count": 0} for index in range(1, 8)],
    }
    dirty_new = {
        "version": "1",
        "finding_groups": [],
        "skills": [{"name": "evil\x1b[31m\nname", "passed": True, "issue_count": 0}],
    }
    disjoint = diff_reports(many_base, dirty_new)
    assert disjoint.same_skills is False
    assert disjoint.skills_warning is not None
    assert "skill-1, skill-2, skill-3, skill-4, skill-5 (+2 more)" in disjoint.skills_warning
    assert "evil name" in disjoint.skills_warning
    assert "\x1b" not in disjoint.skills_warning
    assert "\n" not in disjoint.skills_warning
