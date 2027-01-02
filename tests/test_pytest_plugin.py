# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in pytest items for the offline skill checks."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from skillevaluator import pytest_plugin
from skillevaluator.constants import QUALITY_DEFAULT_MIN_SCORE
from skillevaluator.precommit import CHECKS, run_precommit, skill_root_for
from skillevaluator.testing import assert_skill, nearest_skill_root, skill_roots_from_paths, skipped_skills

REFERENCE_SKILLS = Path(__file__).resolve().parents[1] / "src" / "skillevaluator" / "tier3" / "reference_skills"
_PLUGIN = ("-p", "no:skillevaluator", "-p", "skillevaluator.pytest_plugin")

_VALID_SKILL_MD = """\
---
name: {name}
description: A {name} skill used to test pre-commit path mapping. Use when checking offline Tier 1 hooks.
metadata:
  author: Test Author <author@example.com>
---

# {title}

## Instructions

1. Run the documented command.

## Examples

Example of {name}.
"""
_BROKEN_SKILL_MD = "# Broken\n\nNo frontmatter.\n"
_UTF16_OVERFLOW_DESCRIPTION = "Use when testing emoji. " + "\U0001f600" * 600


def _formatted_skill_md(name: str) -> str:
    return _VALID_SKILL_MD.format(name=name, title=name.replace("-", " ").title())


def _overflow_skill_md(name: str) -> str:
    return _formatted_skill_md(name).replace(
        f"A {name} skill used to test pre-commit path mapping. Use when checking offline Tier 1 hooks.",
        _UTF16_OVERFLOW_DESCRIPTION,
        1,
    )


def _duplicate_yaml_skill_md(name: str) -> str:
    return _formatted_skill_md(name).replace(
        "metadata:\n",
        "description: Use when a second value is given.\nmetadata:\n",
        1,
    )


def _write_skill(parent: Path, name: str, *, body: str | None = None) -> Path:
    skill = parent / name
    skill.mkdir(parents=True)
    text = body if body is not None else _VALID_SKILL_MD.format(name=name, title=name.replace("-", " ").title())
    (skill / "SKILL.md").write_text(text, encoding="utf-8")
    return skill


def _run(pytester: pytest.Pytester, *args: str):
    """Run pytest in a subprocess so the plugin loads the way a user's session does."""
    return pytester.runpytest_subprocess(*_PLUGIN, *args)


def _hook_lines(skill: Path, cwd: Path, *, min_score: int = QUALITY_DEFAULT_MIN_SCORE) -> str:
    lines: list[str] = []
    for check in CHECKS:
        _code, check_lines = run_precommit(check, [skill / "SKILL.md"], min_score=min_score, cwd=cwd)
        lines.extend(check_lines)
    return "\n".join(lines)


def test_plugin_is_inert_without_flag_or_ini(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_plain():\n    assert True\n")
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)

    result = _run(pytester, "-v")

    result.assert_outcomes(passed=1)
    assert "skill::" not in result.stdout.str()


def test_flag_collects_one_passing_item_per_skill(pytester: pytest.Pytester) -> None:
    alpha = _write_skill(pytester.path / "skills", "alpha")
    _write_skill(pytester.path / "skills", "beta")
    _write_skill(alpha / "evals" / "fixtures", "bad-fixture", body="not a manifest\n")

    result = _run(pytester, "--skillevaluator", "skills", "-v")

    result.assert_outcomes(passed=2)
    output = result.stdout.str()
    assert "skill::alpha" in output
    assert "skill::beta" in output
    assert "skill::alpha::harness" not in output
    assert "skill::beta::harness" not in output
    assert "bad-fixture" not in output


def test_broken_skill_fails_with_the_precommit_message(pytester: pytest.Pytester) -> None:
    skill = _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)
    expected = _hook_lines(skill, pytester.path)

    result = _run(pytester, "--skillevaluator", "skills", "-v")

    result.assert_outcomes(failed=1)
    output = result.stdout.str()
    schema_line = next(line for line in expected.splitlines() if "  schema" in line)
    assert schema_line.startswith("FAIL  broken-skill  schema  ")
    assert "skill::broken-skill" in output
    assert expected in output


def test_failure_summary_names_the_failing_checks(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)

    result = _run(pytester, "--skillevaluator", "skills", "-rf")

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["FAILED *skill::broken-skill - skill checks failed: *schema*"])


def test_failure_summary_names_the_check_when_the_skill_path_has_spaces(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "has space", body=_BROKEN_SKILL_MD)

    result = _run(pytester, "--skillevaluator", "skills", "-rf")

    result.assert_outcomes(failed=1)
    summary = next(line for line in result.stdout.lines if line.startswith("FAILED"))
    assert "skill checks failed: schema" in summary
    assert "skill checks failed: space" not in summary


def test_repeated_flag_checks_every_path(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)
    _write_skill(pytester.path / "skills", "good-skill")

    result = _run(
        pytester,
        "--skillevaluator",
        "skills/broken-skill",
        "--skillevaluator",
        "skills/good-skill",
        "-v",
    )

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*skill::broken-skill FAILED*", "*skill::good-skill PASSED*"])


def test_unresolved_alias_of_one_skill_collects_once(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "alpha")
    pytester.makeconftest(
        """
        from skillevaluator import pytest_plugin

        scan_path = pytest_plugin._scan_path

        def scan_with_alias(config, path):
            roots, lines = scan_path(config, path)
            if path.name == "alpha":
                roots = [path / ".." / "alpha"]
            return roots, lines

        pytest_plugin._scan_path = scan_with_alias
        """
    )

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator", "skills/alpha", "-v")

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*skill::alpha PASSED*"])


def test_case_aliases_of_one_skill_collect_once(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "alpha")
    if not (pytester.path / "skills" / "ALPHA").exists():
        pytest.skip("needs a case-insensitive filesystem")

    result = _run(pytester, "--skillevaluator", "skills/alpha", "--skillevaluator", "skills/ALPHA", "-v")

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*skill::alpha PASSED*"])
    result.stdout.no_fnmatch_line("*skill::ALPHA*")


def test_collector_deduplicates_case_aliases_and_uses_stored_spelling(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator import testing

    alpha = _write_skill(pytester.path, "alpha")
    alias = alpha.with_name("ALPHA")
    manifest = alpha / "SKILL.md"

    def scan(path: Path, _cwd: Path) -> tuple[list[Path], list[testing.SkippedSkill]]:
        # Return a typed alias first, as a scanner may on a case-insensitive volume.
        return [alias if path == manifest else alpha], []

    stat = Path.stat

    def case_alias_stat(path: Path, *, follow_symlinks: bool = True):
        return stat(alpha if path == alias else path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(testing, "scan_skill_path", scan)
    monkeypatch.setattr(Path, "stat", case_alias_stat)
    result = pytester.runpytest_inprocess(
        *_PLUGIN, "--skillevaluator=alpha/SKILL.md", "--skillevaluator=alpha", "--collect-only", "-q"
    )

    assert result.ret == pytest.ExitCode.OK
    assert [line for line in result.stdout.lines if line.startswith("skill::")] == ["skill::alpha"]


def test_uppercase_alias_first_collects_the_stored_spelling(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "alpha")
    if not (pytester.path / "skills" / "ALPHA").exists():
        pytest.skip("needs a case-insensitive filesystem")

    result = _run(pytester, "--skillevaluator", "skills/ALPHA", "--skillevaluator", "skills/alpha", "-v")

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*skill::alpha PASSED*"])
    result.stdout.no_fnmatch_line("*skill::ALPHA*")


def test_uppercase_alias_alone_collects_the_stored_spelling(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "alpha")
    if not (pytester.path / "skills" / "ALPHA").exists():
        pytest.skip("needs a case-insensitive filesystem")

    result = _run(pytester, "--skillevaluator", "skills/ALPHA", "-v")

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*skill::alpha PASSED*"])
    result.stdout.no_fnmatch_line("*skill::ALPHA*")


def test_stored_spelling_matches_the_directory_listing(tmp_path: Path) -> None:
    alpha = _write_skill(tmp_path / "skills", "alpha")
    assert pytest_plugin._stored_spelling(alpha) == alpha
    if not (tmp_path / "skills" / "ALPHA").exists():
        pytest.skip("needs a case-insensitive filesystem")

    assert pytest_plugin._stored_spelling(tmp_path / "SKILLS" / "ALPHA").parts[-2:] == ("skills", "alpha")


def test_symlink_aliases_of_one_skill_collect_once(pytester: pytest.Pytester) -> None:
    alpha = _write_skill(pytester.path / "skills", "alpha")
    alias = alpha.with_name("alias")
    try:
        alias.symlink_to(alpha, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    result = _run(pytester, "--skillevaluator=skills/alias", "--skillevaluator=skills/alpha", "--collect-only", "-q")

    assert result.ret == pytest.ExitCode.OK
    assert result.stdout.lines.count("skill::alpha") == 1
    assert "1 test collected" in result.stdout.str()


def test_stored_spelling_indexes_shared_parent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent = tmp_path.resolve() / "skills"
    parent.mkdir()
    calls = 0
    iterdir = Path.iterdir

    def list_directory(path: Path):
        nonlocal calls
        if path == parent:
            calls += 1
            return iter(path / name for name in ("alpha", "beta", "Demo", "demo"))
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", list_directory)
    index = {}

    assert pytest_plugin._stored_spelling(parent / "ALPHA", index=index) == parent / "alpha"
    assert pytest_plugin._stored_spelling(parent / "beta", index=index) == parent / "beta"
    assert pytest_plugin._stored_spelling(parent / "Demo", index=index) == parent / "Demo"
    assert pytest_plugin._stored_spelling(parent / "DEMO", index=index) == parent / "DEMO"
    assert calls == 1


def test_empty_equals_path_is_a_usage_error(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "inventory")
    _write_skill(pytester.path / "sibling", "scheduling")
    pytester.makeini("[pytest]\nskillevaluator_paths = skills\n")

    result = _run(pytester, "--skillevaluator=", "--collect-only", "-q")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "empty path" in result.stderr.str()
    assert "skill::scheduling" not in result.stdout.str()


def test_missing_path_is_a_usage_error(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_plain():\n    assert True\n")

    result = _run(pytester, "--skillevaluator", "skilz")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "path not found" in result.stderr.str()


def test_flag_without_paths_or_ini_is_a_usage_error(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_plain():\n    assert True\n")

    result = _run(pytester, "--skillevaluator")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "needs at least one PATH" in result.stderr.str()


@pytest.mark.parametrize(
    ("version", "expected"),
    [("6.2.5", (6, 2)), ("7.1.3", (7, 1)), ("7.2.0rc1", (7, 2)), ("8.4.0", (8, 4)), ("dev", (0, 0))],
)
def test_pytest_version_reads_major_and_minor(version: str, expected: tuple[int, int]) -> None:
    assert pytest_plugin._pytest_version(version) == expected


def test_old_pytest_runs_plain_tests_and_refuses_to_enable_checks(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pytest_plugin, "_SUPPORTED", False)
    pytester.makepyfile("def test_plain():\n    assert True\n")
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)

    plain = pytester.runpytest_inprocess(*_PLUGIN, "-v")
    plain.assert_outcomes(passed=1)
    assert "skill::" not in plain.stdout.str()

    flagged = pytester.runpytest_inprocess(*_PLUGIN, "--skillevaluator", "skills")
    assert flagged.ret == pytest.ExitCode.USAGE_ERROR
    assert "needs pytest>=7.2" in flagged.stderr.str()

    pytester.makeini("[pytest]\nskillevaluator_paths = skills\n")
    configured = pytester.runpytest_inprocess(*_PLUGIN)
    assert configured.ret == pytest.ExitCode.USAGE_ERROR
    assert "needs pytest>=7.2" in configured.stderr.str()


def test_path_without_skills_is_a_usage_error(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_plain():\n    assert True\n")
    (pytester.path / "empty").mkdir()

    result = _run(pytester, "--skillevaluator", "empty")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "no skills found" in result.stderr.str()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--skillevaluator", "empty"), "no skills found"),
        (("--skillevaluator", "skilz"), "path not found"),
        (("--skillevaluator", "skills", "--skillevaluator-min-score=101"), "101 is not in the range 0<=x<=100"),
        (("--skillevaluator-harness",), "--skillevaluator-harness needs --skillevaluator or skillevaluator_paths."),
    ],
)
def test_usage_errors_reach_the_user_under_xdist(
    pytester: pytest.Pytester, args: tuple[str, ...], message: str
) -> None:
    pytest.importorskip("xdist")
    pytester.makepyfile("def test_plain():\n    assert True\n")
    (pytester.path / "empty").mkdir()
    _write_skill(pytester.path / "skills", "sample-skill")

    result = _run(pytester, "-n", "2", *args)

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert message in result.stderr.str()


def test_skill_items_run_under_xdist(pytester: pytest.Pytester) -> None:
    pytest.importorskip("xdist")
    pytester.makepyfile("def test_plain():\n    assert True\n")
    _write_skill(pytester.path / "skills", "sample-skill")
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)

    result = _run(pytester, "-n", "2", "--skillevaluator", "skills")

    result.assert_outcomes(passed=2, failed=1)


def test_ini_paths_enable_the_plugin_without_the_flag(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        """
    )

    result = _run(pytester, "-v")

    result.assert_outcomes(passed=1)
    assert "skill::sample-skill" in result.stdout.str()


def test_ini_paths_do_not_add_skills_to_a_node_id_run(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        """
    )
    pytester.makepyfile(test_plain="def test_one():\n    assert True\n\ndef test_two():\n    assert True\n")

    result = _run(pytester, "test_plain.py::test_one", "-v")

    result.assert_outcomes(passed=1)
    assert "skill::" not in result.stdout.str()

    result = _run(pytester, "test_plain.py", "-v")

    result.assert_outcomes(passed=2)
    assert "skill::" not in result.stdout.str()


def test_flag_adds_skills_to_a_node_id_run(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        """
    )
    pytester.makepyfile(test_plain="def test_one():\n    assert True\n")

    result = _run(pytester, "test_plain.py::test_one", "--skillevaluator", "-v")

    result.assert_outcomes(passed=2)
    assert "skill::sample-skill" in result.stdout.str()


def test_flag_without_paths_uses_ini_paths(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        """
    )

    result = _run(pytester, "--skillevaluator", "-v")

    result.assert_outcomes(passed=1)
    assert "skill::sample-skill" in result.stdout.str()


def test_cli_paths_replace_ini_paths(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "from-ini", body=_BROKEN_SKILL_MD)
    _write_skill(pytester.path / "other", "from-cli")
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        """
    )

    result = _run(pytester, "--skillevaluator", "other", "-v")

    result.assert_outcomes(passed=1)
    output = result.stdout.str()
    assert "skill::from-cli" in output
    assert "from-ini" not in output


def test_min_score_uses_the_precommit_quality_line(pytester: pytest.Pytester) -> None:
    skill = _write_skill(pytester.path / "skills", "sample-skill")
    expected = _hook_lines(skill, pytester.path, min_score=100)

    result = _run(
        pytester,
        "--skillevaluator",
        "skills",
        "--skillevaluator-min-score",
        "100",
        "-v",
    )

    result.assert_outcomes(failed=1)
    output = result.stdout.str()
    assert "skill::sample-skill" in output
    assert expected in output
    assert "(min 100)" in output


@pytest.mark.parametrize("score", ["-1", "101"])
def test_min_score_outside_0_to_100_is_a_usage_error(pytester: pytest.Pytester, score: str) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")

    result = _run(pytester, "--skillevaluator", "skills", f"--skillevaluator-min-score={score}")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert f"{score} is not in the range 0<=x<=100" in result.stderr.str()
    assert "skill::" not in result.stdout.str()


def test_duplicate_skill_directory_names_get_distinct_ids(pytester: pytest.Pytester) -> None:
    pytester.makeini("[pytest]\n")
    _write_skill(pytester.path / "a", "demo")
    _write_skill(pytester.path / "b", "demo")

    result = _run(pytester, "--skillevaluator", "a", "b", "--collect-only", "-q")

    assert result.ret == 0
    output = result.stdout.str()
    assert "skill::a__demo" in output
    assert "skill::b__demo" in output


def test_case_alias_of_rootdir_keeps_short_ids_for_duplicate_names(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "a", "demo")
    _write_skill(pytester.path / "b", "demo")
    root_alias = pytester.path.with_name(pytester.path.name.upper())
    if not root_alias.exists():
        pytest.skip("needs a case-insensitive filesystem")

    result = _run(
        pytester,
        "--rootdir",
        str(root_alias),
        "--skillevaluator=a",
        "--skillevaluator=b",
        "--collect-only",
        "-q",
    )

    assert result.ret == pytest.ExitCode.OK
    assert "skill::a__demo" in result.stdout.lines
    assert "skill::b__demo" in result.stdout.lines


def test_skill_roots_from_a_directory_skip_eval_fixtures(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path / "skills", "demo")
    _write_skill(skill / "evals" / "fixtures", "bad-fixture", body="not a manifest\n")
    other = _write_skill(tmp_path / "skills", "other")

    assert skill_roots_from_paths([tmp_path / "skills"], cwd=tmp_path) == [skill.resolve(), other.resolve()]


def _mixed_skill_folder(root: Path) -> Path:
    skills = root / "skills"
    _write_skill(skills, "good-skill")
    _write_skill(root / "real", "linked-bad", body=_BROKEN_SKILL_MD)
    try:
        (skills / "linked-bad").symlink_to(root / "real" / "linked-bad", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    _write_skill(skills / "evals", "eval-bad", body=_BROKEN_SKILL_MD)
    _write_skill(skills / "results", "results-bad", body=_BROKEN_SKILL_MD)
    return skills


def test_directory_scan_warns_about_linked_and_excluded_skills(pytester: pytest.Pytester) -> None:
    _mixed_skill_folder(pytester.path)

    result = _run(pytester, "--skillevaluator", "skills", "-v")

    result.assert_outcomes(passed=1, warnings=3)
    output = result.stdout.str()
    assert "skill::good-skill" in output
    result.stdout.fnmatch_lines(
        [
            "*PytestWarning: --skillevaluator skipped *linked-bad: linked skill not followed*",
            "*PytestWarning: --skillevaluator skipped *evals: skills under a folder named 'evals' are not checked*",
            "*PytestWarning: --skillevaluator skipped *results: skills under a folder named 'results'*",
        ],
        consecutive=False,
    )


def test_explicit_linked_manifest_checks_its_owning_skill(pytester: pytest.Pytester) -> None:
    target = _write_skill(pytester.path, "target")
    owner = pytester.path / "owner"
    owner.mkdir()
    manifest = owner / "SKILL.md"
    try:
        manifest.symlink_to(target / "SKILL.md")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    assert skill_root_for(manifest, cwd=pytester.path) == owner.resolve()
    assert skill_roots_from_paths([manifest], cwd=pytester.path) == [owner.resolve()]
    with pytest.raises(AssertionError, match="FAIL  owner  schema"):
        assert_skill(manifest)

    result = _run(pytester, "--skillevaluator=owner/SKILL.md", "-v")

    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*skill::owner FAILED*"])
    result.stdout.no_fnmatch_line("*skill::target*")


def test_directory_scan_warns_about_linked_folder_holding_skills(pytester: pytest.Pytester) -> None:
    skills = pytester.path / "skills"
    _write_skill(skills, "good-skill")
    _write_skill(pytester.path / "vendor", "bad", body=_BROKEN_SKILL_MD)
    link = skills / "vendor"
    link.symlink_to("../vendor", target_is_directory=True)

    assert skipped_skills([skills], cwd=pytester.path) == [
        f"{link}: linked folder holding skills not followed in a directory scan; pass the link path to check it"
    ]
    result = _run(pytester, "--skillevaluator", "skills", "-v")
    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(["*PytestWarning: --skillevaluator skipped *vendor: linked folder holding skills*"])


@pytest.mark.parametrize(
    "alias",
    [
        "vendor",
        pytest.param("vendor: copy", marks=pytest.mark.skipif(os.name == "nt", reason="POSIX filename")),
    ],
)
def test_linked_folder_selected_in_the_same_run_is_not_reported(pytester: pytest.Pytester, alias: str) -> None:
    skills = pytester.path / "skills"
    _write_skill(skills, "good-skill")
    _write_skill(pytester.path / "vendor", "bad", body=_BROKEN_SKILL_MD)
    (skills / alias).symlink_to("../vendor", target_is_directory=True)

    result = _run(pytester, "--skillevaluator=skills", f"--skillevaluator=skills/{alias}", "-W", "error", "-v")

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*skill::bad FAILED*"])
    result.stdout.no_fnmatch_line("*linked folder holding skills*")


@pytest.mark.skipif(os.name == "nt", reason="POSIX filename")
def test_selected_path_prefix_does_not_hide_an_unselected_link_warning(pytester: pytest.Pytester) -> None:
    skills = pytester.path / "skills"
    _write_skill(skills, "vendor")
    _write_skill(pytester.path / "vendor", "skipped")
    (skills / "vendor: copy").symlink_to("../vendor", target_is_directory=True)

    result = _run(pytester, "--skillevaluator=skills", "--skillevaluator=skills/vendor", "-v")

    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(["*vendor: copy: linked folder holding skills*"])


def test_linked_manifest_warning_depends_on_its_owning_skill_being_collected(pytester: pytest.Pytester) -> None:
    owner = pytester.path / "skills" / "owner"
    _write_skill(owner, "nested")
    target = _write_skill(pytester.path / "other", "target")
    try:
        (owner / "SKILL.md").symlink_to(target / "SKILL.md")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    link = owner / "SKILL.md"
    message = f"{link}: linked skill not followed in a directory scan; pass the link path to check it"
    assert skipped_skills([owner], cwd=pytester.path) == [message]
    nested = _run(pytester, "--skillevaluator=skills", "--skillevaluator=skills/owner", "-v")
    nested.assert_outcomes(passed=1, warnings=1)
    nested.stdout.fnmatch_lines([f"*{message}*"])

    explicit = _run(pytester, "--skillevaluator=skills", "--skillevaluator=skills/owner/SKILL.md", "-W", "error", "-v")
    explicit.assert_outcomes(passed=1, failed=1)
    explicit.stdout.fnmatch_lines(["*skill::owner FAILED*"])


def test_linked_skill_selected_in_the_same_run_is_not_reported(pytester: pytest.Pytester) -> None:
    _mixed_skill_folder(pytester.path)

    result = _run(pytester, "--skillevaluator=skills", "--skillevaluator=skills/linked-bad", "-v")

    result.assert_outcomes(failed=1, passed=1, warnings=2)
    result.stdout.no_fnmatch_line("*linked skill not followed*")


@pytest.mark.parametrize("shared_holds_skill", [False, True])
def test_directory_scan_walks_each_linked_target_once(tmp_path: Path, monkeypatch, shared_holds_skill: bool) -> None:
    from skillevaluator import testing

    skills = tmp_path / "skills"
    shared = tmp_path / "shared"
    (shared / "data").mkdir(parents=True)
    if shared_holds_skill:
        _write_skill(shared, "vendored")
    links = []
    for name in ("alpha", "beta", "gamma"):
        link = _write_skill(skills, name) / "shared"
        link.symlink_to(shared, target_is_directory=True)
        links.append(link)
    walks = []
    contains_manifest = testing._contains_manifest

    def count_walk(directory):
        walks.append(directory)
        return contains_manifest(directory)

    monkeypatch.setattr(testing, "_contains_manifest", count_walk)
    expected = [
        f"{link}: linked folder holding skills not followed in a directory scan; pass the link path to check it"
        for link in links
    ]

    assert skipped_skills([skills], cwd=tmp_path) == (expected if shared_holds_skill else [])
    assert len(walks) == 1


def test_skipped_skills_ignores_empty_and_in_tree_linked_folders(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    _write_skill(skills / "vendor", "good-skill")
    (tmp_path / "empty").mkdir()
    (skills / "empty").symlink_to("../empty", target_is_directory=True)
    (skills / "alias").symlink_to("vendor", target_is_directory=True)

    assert skipped_skills([skills], cwd=tmp_path) == []


@pytest.mark.parametrize("folder", [".venv", "node_modules", ".git", "__pycache__"])
def test_skipped_skills_does_not_report_dependency_or_vcs_folders(tmp_path: Path, folder: str) -> None:
    # A wheel install in an in-tree .venv ships the reference skills; they are not the user's skills.
    _write_skill(tmp_path, "good-skill")
    _write_skill(tmp_path / folder / "lib" / "site-packages", "bundled", body=_BROKEN_SKILL_MD)

    assert skipped_skills([tmp_path], cwd=tmp_path) == []
    assert skill_roots_from_paths([tmp_path], cwd=tmp_path) == [tmp_path / "good-skill"]


def test_directory_scan_does_not_warn_about_a_venv_under_filterwarnings_error(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "good-skill")
    _write_skill(pytester.path / ".venv" / "lib" / "site-packages", "bundled", body=_BROKEN_SKILL_MD)

    result = _run(pytester, "--skillevaluator", ".", "-W", "error", "-v")

    result.assert_outcomes(passed=1)


def test_skipped_skills_ignores_a_skills_own_fixture_folder(tmp_path: Path) -> None:
    skills = _mixed_skill_folder(tmp_path)
    alpha = _write_skill(skills, "alpha")
    _write_skill(alpha / "evals" / "fixtures", "bad-fixture", body=_BROKEN_SKILL_MD)
    (skills / "alias").symlink_to(alpha, target_is_directory=True)

    lines = skipped_skills([skills], cwd=tmp_path)

    assert [line.split(":", 1)[0] for line in lines] == [
        str(skills / "linked-bad"),
        str(skills / "evals"),
        str(skills / "results"),
    ]
    assert skipped_skills([alpha], cwd=tmp_path) == []
    assert skipped_skills([skills / "linked-bad"], cwd=tmp_path) == []


@pytest.mark.parametrize("excluded", ["evals", ".versions"])
def test_nearest_skill_root_skips_nested_manifests_under_an_excluded_folder(tmp_path: Path, excluded: str) -> None:
    (tmp_path / ".git").mkdir()
    outer = _write_skill(tmp_path, "outer", body=_BROKEN_SKILL_MD)
    fixture = _write_skill(outer / excluded, "fixture")
    nested = _write_skill(fixture, "nested")

    assert nearest_skill_root(nested) == outer.resolve()
    assert nearest_skill_root(fixture / "notes.md") == outer.resolve()
    with pytest.raises(AssertionError):
        assert_skill(nested)


def test_nearest_skill_root_returns_the_innermost_skill_outside_excluded_folders(tmp_path: Path) -> None:
    outer = _write_skill(tmp_path, "outer")
    inner = _write_skill(outer / "parts", "inner")

    assert nearest_skill_root(inner / "SKILL.md") == inner.resolve()


def test_assert_skill_passes_a_valid_skill_and_matches_precommit_on_failure(tmp_path: Path) -> None:
    valid = _write_skill(tmp_path, "sample-skill")
    assert_skill(valid)
    assert_skill(valid / "SKILL.md")

    broken = _write_skill(tmp_path, "broken-skill", body=_BROKEN_SKILL_MD)
    with pytest.raises(AssertionError) as caught:
        assert_skill(broken)
    assert str(caught.value) == _hook_lines(broken, tmp_path)


def test_assert_skill_accepts_a_relative_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_skill(tmp_path, "sample-skill")
    monkeypatch.chdir(tmp_path)

    assert_skill(Path("sample-skill"))


def test_assert_skill_reports_a_missing_skill(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="No skill found") as caught:
        assert_skill(tmp_path / "missing")
    assert "missing" in str(caught.value)


def test_assert_skill_rejects_a_missing_path_inside_a_valid_skill(tmp_path: Path) -> None:
    valid = _write_skill(tmp_path, "sample-skill")

    for missing in (valid / "missing-skill", valid / "scripts" / "missing.py"):
        with pytest.raises(AssertionError, match="does not exist") as caught:
            assert_skill(missing)
        assert str(missing) in str(caught.value)


def test_assert_skill_passes_bundled_reference_skills() -> None:
    roots = sorted(path for path in REFERENCE_SKILLS.iterdir() if (path / "SKILL.md").is_file())

    assert roots
    for root in roots:
        assert_skill(root)


def test_assert_skill_min_score_matches_the_quality_hook(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path, "sample-skill")

    with pytest.raises(AssertionError) as caught:
        assert_skill(skill, min_score=100)

    assert str(caught.value) == _hook_lines(skill, tmp_path, min_score=100)
    assert "(min 100)" in str(caught.value)


def test_flag_checks_skills_outside_the_rootdir(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    project = pytester.mkdir("project")
    _write_skill(pytester.path / "shared-skills", "shared")
    (project / "test_plain.py").write_text("def test_plain():\n    assert True\n", encoding="utf-8")
    (project / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    monkeypatch.chdir(project)

    result = _run(pytester, "--rootdir", str(project), "--skillevaluator", "../shared-skills", "-v")

    result.assert_outcomes(passed=2)
    assert "skill::shared" in result.stdout.str()


def test_equals_form_keeps_the_projects_test_selection_for_an_external_skill(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pytest picks its rootdir and config from the positional-looking arguments
    # before plugins load, so a spaced ``--skillevaluator ../path`` would widen
    # it to the common parent. The equals form keeps the project's own config.
    project = pytester.mkdir("project")
    _write_skill(pytester.path / "shared-skills", "shared")
    (project / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    (project / "tests").mkdir()
    (project / "tests" / "test_selected.py").write_text("def test_selected():\n    assert True\n", encoding="utf-8")
    (project / "scratch").mkdir()
    (project / "scratch" / "test_stray.py").write_text("def test_stray():\n    assert True\n", encoding="utf-8")
    monkeypatch.chdir(project)

    result = _run(pytester, "--skillevaluator=../shared-skills", "-v")

    result.assert_outcomes(passed=2)
    output = result.stdout.str()
    assert "test_selected PASSED" in output
    assert "skill::shared PASSED" in output
    assert "test_stray" not in output
    assert f"rootdir: {project}" in output


def test_skill_roots_outside_cwd_are_kept(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    shared = _write_skill(tmp_path / "shared-skills", "shared")

    assert skill_roots_from_paths([tmp_path / "shared-skills"], cwd=project) == [shared.resolve()]
    assert skill_roots_from_paths([shared / "SKILL.md"], cwd=project) == [shared.resolve()]


def test_assert_skill_finds_a_skill_under_an_excluded_folder_name(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path / "results" / "repo" / "skills", "demo")
    (skill / "scripts").mkdir()

    assert_skill(skill)
    assert_skill(skill / "scripts")


def test_assert_skill_checks_the_requested_skill_not_a_nested_one(tmp_path: Path) -> None:
    outer = _write_skill(tmp_path, "outer", body=_BROKEN_SKILL_MD)
    # A lowercase manifest sorts after ``inner/SKILL.md`` in a recursive scan.
    (outer / "SKILL.md").rename(outer / "skill.md")
    _write_skill(outer, "inner")

    with pytest.raises(AssertionError) as caught:
        assert_skill(outer)
    assert "FAIL  outer  schema" in str(caught.value)


@pytest.mark.parametrize("excluded", ["results", "evals"])
def test_assert_skill_checks_broken_skill_under_excluded_ancestor_not_outer_manifest(
    tmp_path: Path, excluded: str
) -> None:
    _write_skill(tmp_path, "x")
    proj = tmp_path / "x" / excluded / "proj"
    (proj / ".git").mkdir(parents=True)
    demo = _write_skill(proj / "skills", "demo", body=_BROKEN_SKILL_MD)

    with pytest.raises(AssertionError) as caught:
        assert_skill(demo)
    message = str(caught.value)
    assert "FAIL  demo  schema" in message
    assert "  x  " not in message


@pytest.mark.parametrize("excluded", ["results", "evals"])
def test_assert_skill_passes_valid_skill_under_excluded_ancestor_with_broken_outer_manifest(
    tmp_path: Path, excluded: str
) -> None:
    _write_skill(tmp_path, "x", body=_BROKEN_SKILL_MD)
    proj = tmp_path / "x" / excluded / "proj"
    (proj / ".git").mkdir(parents=True)
    demo = _write_skill(proj / "skills", "demo")

    assert_skill(demo)
    assert_skill(demo / "SKILL.md")


def test_assert_skill_bounds_lookup_at_cwd_and_without_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_skill(tmp_path, "x")
    proj = tmp_path / "x" / "results" / "proj"
    demo = _write_skill(proj / "skills", "demo", body=_BROKEN_SKILL_MD)

    # Inside cwd (no .git): boundary is cwd (proj), so ancestor x is ignored.
    monkeypatch.chdir(proj)
    with pytest.raises(AssertionError) as caught:
        assert_skill(demo)
    assert "FAIL  demo  schema" in str(caught.value)
    assert "  x  " not in str(caught.value)

    # Outside cwd and with no .git ancestor: boundary falls back to demo itself.
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    monkeypatch.setattr("skillevaluator.testing._nearest_git_root", lambda _directory: None)
    with pytest.raises(AssertionError) as caught:
        assert_skill(demo)
    assert "FAIL  demo  schema" in str(caught.value)
    assert "  x  " not in str(caught.value)
    assert skill_roots_from_paths([demo / "SKILL.md"], cwd=other) == [demo.resolve()]


def test_assert_skill_resolves_evals_file_outside_cwd_and_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    skill = _write_skill(tmp_path, "sample-skill")
    evals_file = skill / "evals" / "evals.json"
    evals_file.parent.mkdir()
    evals_file.write_text("{}\n", encoding="utf-8")
    script_file = skill / "scripts" / "a.py"
    script_file.parent.mkdir()
    script_file.write_text("# sample\n", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    monkeypatch.setattr("skillevaluator.testing._nearest_git_root", lambda _directory: None)

    assert nearest_skill_root(script_file) == skill.resolve()
    assert nearest_skill_root(evals_file) == skill.resolve()
    assert_skill(script_file)
    assert_skill(evals_file)


@pytest.mark.parametrize("excluded", ["results", "evals"])
def test_skill_roots_from_paths_outside_rootdir_ignores_ancestor_manifest(tmp_path: Path, excluded: str) -> None:
    _write_skill(tmp_path, "x")
    proj = tmp_path / "x" / excluded / "proj"
    (proj / ".git").mkdir(parents=True)
    demo = _write_skill(proj / "skills", "demo", body=_BROKEN_SKILL_MD)
    scripts = demo / "scripts"
    scripts.mkdir()
    rootdir = tmp_path / "other-project"
    rootdir.mkdir()

    assert skill_roots_from_paths([demo / "SKILL.md"], cwd=rootdir) == [demo.resolve()]
    assert skill_roots_from_paths([scripts], cwd=rootdir) == [demo.resolve()]
    assert skill_roots_from_paths([demo], cwd=rootdir) == [demo.resolve()]


def test_skill_roots_inside_rootdir_respect_a_nested_git_project(tmp_path: Path) -> None:
    x = _write_skill(tmp_path, "x")
    proj = x / "results" / "proj"
    (proj / ".git").mkdir(parents=True)
    demo = _write_skill(proj / "skills", "demo", body=_BROKEN_SKILL_MD)

    assert skill_roots_from_paths([demo], cwd=x) == [demo.resolve()]
    assert skill_roots_from_paths([demo / "SKILL.md"], cwd=x) == [demo.resolve()]
    assert skill_roots_from_paths([demo / "notes.md"], cwd=x) == [demo.resolve()]


def test_external_fixture_directory_resolves_like_its_manifest(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    outer = _write_skill(repo, "outer")
    fixture = _write_skill(outer / "evals", "fixture", body=_BROKEN_SKILL_MD)
    rootdir = tmp_path / "other-project"
    rootdir.mkdir()

    assert skill_roots_from_paths([fixture / "SKILL.md"], cwd=rootdir) == [outer.resolve()]
    assert skill_roots_from_paths([fixture], cwd=rootdir) == [outer.resolve()]


def test_nested_checkout_falls_back_to_the_enclosing_skill_when_needed(tmp_path: Path) -> None:
    skill = _write_skill(tmp_path / "skills", "alpha")
    vendor = skill / "vendor"
    (vendor / ".git").mkdir(parents=True)
    target = vendor / "notes.md"
    target.write_text("Notes", encoding="utf-8")

    assert skill_roots_from_paths([vendor], cwd=tmp_path) == [skill.resolve()]
    assert skill_roots_from_paths([target], cwd=tmp_path) == [skill.resolve()]
    assert nearest_skill_root(target, cwd=vendor) is None
    nested = _write_skill(vendor, "demo")
    assert skill_roots_from_paths([vendor], cwd=tmp_path) == [nested.resolve()]


def test_checkout_outside_rootdir_does_not_fall_back_to_an_unrelated_ancestor(tmp_path: Path) -> None:
    ancestor = _write_skill(tmp_path, "anc")
    checkout = ancestor / "work" / "repo"
    (checkout / ".git").mkdir(parents=True)
    target = checkout / "README.md"
    target.write_text("Readme", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()

    assert nearest_skill_root(target, cwd=project) is None
    assert skill_roots_from_paths([target], cwd=project) == []


def test_collection_reuses_scan_and_bounds_artifact_search(pytester: pytest.Pytester, monkeypatch) -> None:
    from skillevaluator import testing

    selected = pytester.path / "skills"
    _write_skill(selected, "alpha")
    artifact = _write_skill(selected, "evals")
    untouched = artifact / "nested"
    untouched.mkdir()
    scans = []
    scan = testing._scan_manifests
    iterdir = Path.iterdir

    def count_scan(path):
        scans.append(path)
        return scan(path)

    def guard_iterdir(path):
        assert path != untouched
        return iterdir(path)

    monkeypatch.setattr(testing, "_scan_manifests", count_scan)
    monkeypatch.setattr(Path, "iterdir", guard_iterdir)
    result = pytester.runpytest_inprocess(*_PLUGIN, f"--skillevaluator={selected}", "--collect-only")
    assert result.ret == 0
    result.stdout.fnmatch_lines(["*skills under a folder named 'evals' are not checked*"])
    assert scans == [selected]


def test_directory_scan_warns_about_nested_artifact_skill(pytester: pytest.Pytester) -> None:
    skills = pytester.path / "skills"
    _write_skill(skills, "good")
    _write_skill(skills / "evals" / "results", "demo", body=_BROKEN_SKILL_MD)

    result = _run(pytester, "--skillevaluator", "skills", "-v")

    result.assert_outcomes(passed=1, warnings=1)
    assert "skill::good" in result.stdout.str()
    excluded = Path("skills") / "evals"
    result.stdout.fnmatch_lines([f"*PytestWarning: --skillevaluator skipped *{excluded}:*"])


def test_harness_flag_without_skill_paths_is_a_usage_error(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_plain():\n    assert True\n")

    result = _run(pytester, "--skillevaluator-harness")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "--skillevaluator-harness needs --skillevaluator or skillevaluator_paths." in result.stderr.str()


def test_harness_flag_collects_a_passing_item_per_skill(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator-harness", "-v")

    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*skill::sample-skill PASSED*", "*skill::sample-skill::harness PASSED*"])


def test_utf16_overflow_fails_only_the_harness_item(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "overflow", body=_overflow_skill_md("overflow"))

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator-harness", "-v")

    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*skill::overflow PASSED*", "*skill::overflow::harness FAILED*"])
    output = result.stdout.str()
    assert "harness check failed: copilot-cli" in output
    assert "copilot-cli  not loaded  " in output
    assert _UTF16_OVERFLOW_DESCRIPTION not in output


def test_duplicate_yaml_fails_schema_and_harness_separately(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "dup", body=_duplicate_yaml_skill_md("dup"))

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator-harness", "-v")

    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(["*skill::dup FAILED*", "*skill::dup::harness FAILED*"])
    output = result.stdout.str()
    assert "skill checks failed:" in output
    assert "harness check failed:" in output
    assert "codex" in output


def test_ini_harness_enables_items_on_a_bare_pytest(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        skillevaluator_harness = true
        """
    )

    result = _run(pytester, "-v")

    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*skill::sample-skill PASSED*", "*skill::sample-skill::harness PASSED*"])


def test_ini_harness_does_not_add_skills_to_a_targeted_run(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "broken-skill", body=_BROKEN_SKILL_MD)
    pytester.makepyprojecttoml(
        """
        [tool.pytest.ini_options]
        skillevaluator_paths = ["skills"]
        skillevaluator_harness = true
        """
    )
    tests = pytester.path / "tests"
    tests.mkdir()
    (tests / "test_api.py").write_text("def test_one():\n    assert True\n", encoding="utf-8")

    result = _run(pytester, "tests/test_api.py", "-v")

    result.assert_outcomes(passed=1)
    assert "skill::" not in result.stdout.str()


def test_k_harness_runs_only_harness_items(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "sample-skill")

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator-harness", "-k", "harness", "-v")

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*skill::sample-skill::harness PASSED*"])
    result.stdout.no_fnmatch_line("*skill::sample-skill PASSED*")


def test_two_skills_one_overflow_is_three_passed_and_one_failed(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "ok")
    _write_skill(pytester.path / "skills", "overflow", body=_overflow_skill_md("overflow"))

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator-harness", "-v")

    result.assert_outcomes(passed=3, failed=1)
    result.stdout.fnmatch_lines(
        [
            "*skill::ok PASSED*",
            "*skill::ok::harness PASSED*",
            "*skill::overflow PASSED*",
            "*skill::overflow::harness FAILED*",
        ]
    )


def test_harness_overflow_fails_under_xdist(pytester: pytest.Pytester) -> None:
    pytest.importorskip("xdist")
    _write_skill(pytester.path / "skills", "overflow", body=_overflow_skill_md("overflow"))

    result = _run(pytester, "-n", "2", "--skillevaluator", "skills", "--skillevaluator-harness")

    result.assert_outcomes(passed=1, failed=1)


def test_harness_flag_with_empty_path_keeps_no_skills_usage_error(pytester: pytest.Pytester) -> None:
    (pytester.path / "empty").mkdir()

    result = _run(pytester, "--skillevaluator", "empty", "--skillevaluator-harness")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "no skills found" in result.stderr.str()


def test_unreadable_packaged_profiles_are_a_usage_error(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    from skillevaluator.harness.overlay import ProfileError

    _write_skill(pytester.path / "skills", "sample-skill")

    def boom(names="all", profiles_dir=None):
        raise ProfileError("copilot-cli.yaml: cannot read the file")

    monkeypatch.setattr("skillevaluator.harness.overlay.load_profiles", boom)
    result = pytester.runpytest_inprocess(*_PLUGIN, "--skillevaluator=skills", "--skillevaluator-harness")

    assert result.ret == pytest.ExitCode.USAGE_ERROR
    assert "cannot load packaged harness profiles" in result.stderr.str()
    assert "skill::" not in result.stdout.str()


def test_evaluate_target_error_fails_only_that_harness_item(pytester: pytest.Pytester) -> None:
    _write_skill(pytester.path / "skills", "ok")
    _write_skill(pytester.path / "skills", "boom")
    pytester.makeconftest(
        """
        from pathlib import Path
        from skillevaluator.harness import evaluation

        real = evaluation.evaluate_target

        def wrapped(target, profiles, config=None, **kwargs):
            if Path(target).name == "boom":
                raise RuntimeError("evaluate failed")
            return real(target, profiles, config, **kwargs)

        evaluation.evaluate_target = wrapped
        """
    )

    result = _run(pytester, "--skillevaluator", "skills", "--skillevaluator-harness", "-v")

    result.assert_outcomes(passed=3, failed=1)
    output = result.stdout.str()
    assert "skill::ok::harness PASSED" in output
    assert "skill::boom::harness FAILED" in output
