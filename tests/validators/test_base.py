# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the refactored ValidatorBase class."""

import contextlib
import copy
import os
from pathlib import Path

import pytest
from rich.cells import cell_len

from skillevaluator.reporting import HTMLReporter
from skillevaluator.reporting.console_ui import _fit_row, summarize_tier1
from skillevaluator.validators.base import (
    Finding,
    Severity,
    ValidationResult,
    ValidatorBase,
    continue_on_failure_scope,
    iter_outside_symlinks,
    iter_scannable_files,
    path_resolves_inside,
)
from skillevaluator.validators.policy import ValidationPolicy, apply_policy

# A folder name long enough that five of them overflow the 300-character "unchecked" row.
_LONG = "-".join(["long-skill-folder-name"] * 3)
# A folder name of wide characters: 42 terminal cells in 21 characters.
_WIDE = "技能目录名称很长的例子一二三四五六七八九十"


class TestValidationResult:
    """Tests for ValidationResult dataclass."""

    def test_default_state(self):
        """Test default ValidationResult is passing."""
        result = ValidationResult()
        assert result.passed is True
        assert result.errors == []
        assert result.warnings == []
        assert result.messages == []

    def test_add_error_fails_result(self):
        """Test that adding an error marks result as failed."""
        result = ValidationResult()
        result.add_error("Test error")

        assert result.passed is False
        assert "Test error" in result.errors

    def test_add_warning_does_not_fail(self):
        """Test that warnings don't fail the result."""
        result = ValidationResult()
        result.add_warning("Test warning")

        assert result.passed is True
        assert "Test warning" in result.warnings

    def test_add_message(self):
        """Test adding informational messages."""
        result = ValidationResult()
        result.add_message("Info message")

        assert result.passed is True
        assert "Info message" in result.messages

    def test_merge_results(self):
        """Test merging two ValidationResults."""
        result1 = ValidationResult()
        result1.add_message("Message 1")
        result1.add_warning("Warning 1")

        result2 = ValidationResult()
        result2.add_error("Error from result2")
        result2.add_message("Message 2")

        result1.merge(result2)

        assert result1.passed is False
        assert "Message 1" in result1.messages
        assert "Message 2" in result1.messages
        assert "Warning 1" in result1.warnings
        assert "Error from result2" in result1.errors

    def test_merge_with_prefix(self):
        """Test merge_with_prefix prefixes errors/warnings."""
        result1 = ValidationResult()

        result2 = ValidationResult()
        result2.add_error("Some error")
        result2.add_warning("Some warning")

        result1.merge_with_prefix(result2, "skill-name")

        assert "[skill-name] Some error" in result1.errors
        assert "[skill-name] Some warning" in result1.warnings
        assert result1.passed is False


class ConcreteValidator(ValidatorBase):
    """Concrete implementation of ValidatorBase for testing."""

    @property
    def name(self) -> str:
        return "Test Validator"

    @property
    def description(self) -> str:
        return "A test validator"

    def validate(self, skill_path):
        return self._validate_folder_or_skill(
            skill_path,
            self._validate_single,
            action_description="Testing",
        )

    def _validate_single(self, skill_path):
        result = ValidationResult()
        if self._find_skill_manifest(skill_path):
            result.add_message(f"Found skill at {skill_path.name}")
        else:
            result.add_error(f"No SKILL.md in {skill_path.name}")
        return result


class TestValidatorBase:
    """Tests for ValidatorBase functionality."""

    def test_find_skill_manifest_uppercase(self, tmp_path):
        """Test finding SKILL.md (uppercase)."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: test\n---")

        validator = ConcreteValidator()
        manifest = validator._find_skill_manifest(skill_dir)

        assert manifest is not None
        assert manifest.name == "SKILL.md"

    def test_find_skill_manifest_lowercase(self, tmp_path):
        """Test finding skill.md (lowercase)."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "skill.md").write_text("---\nname: test\n---")

        validator = ConcreteValidator()
        manifest = validator._find_skill_manifest(skill_dir)

        assert manifest is not None
        # macOS APFS is case-insensitive: _find_skill_manifest iterates
        # SKILL_MANIFEST_VARIANTS in order, so "SKILL.md" matches first
        assert manifest.name.lower() == "skill.md"

    def test_find_skill_manifest_not_found(self, tmp_path):
        """Test when no SKILL.md exists."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        validator = ConcreteValidator()
        manifest = validator._find_skill_manifest(skill_dir)

        assert manifest is None

    def test_is_skill_directory_true(self, tmp_path):
        """Test _is_skill_directory returns True when SKILL.md exists."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("test")

        validator = ConcreteValidator()
        assert validator._is_skill_directory(skill_dir) is True

    def test_is_skill_directory_false(self, tmp_path):
        """Test _is_skill_directory returns False when no SKILL.md."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()

        validator = ConcreteValidator()
        assert validator._is_skill_directory(skill_dir) is False

    def test_find_all_skills(self, tmp_path):
        """Test finding multiple skills in a directory tree."""
        root = tmp_path / "project"
        root.mkdir()

        # Create multiple skills
        for name in ["skill-a", "skill-b", "skill-c"]:
            skill_dir = root / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\n---")

        validator = ConcreteValidator()
        skills = validator._find_all_skills(root)

        assert len(skills) == 3
        names = [s.name for s in skills]
        assert "skill-a" in names
        assert "skill-b" in names
        assert "skill-c" in names

    @pytest.mark.parametrize("excluded_name", ["results", "evals", ".versions"])
    @pytest.mark.parametrize("at_root", [False, True], ids=["ancestor", "scan-root"])
    def test_find_all_skills_scopes_exclusions_below_the_root(self, tmp_path, excluded_name, at_root):
        root = tmp_path / excluded_name
        if not at_root:
            root /= "checkout"
        live = root / "live-skill"
        live.mkdir(parents=True)
        (live / "SKILL.md").write_text("---\nname: live-skill\n---", encoding="utf-8")
        snapshot = root / "evals" / "snapshot"
        snapshot.mkdir(parents=True)
        (snapshot / "SKILL.md").write_text("---\nname: snapshot\n---", encoding="utf-8")

        validator = ConcreteValidator()

        assert validator._find_all_skills(root) == [live]
        result = validator.validate(root)
        assert result.passed
        assert any(detail.metadata.get("skill_count") == 1 for detail in result.success_details)

    def test_find_all_skills_nested(self, tmp_path):
        """Test finding skills in nested directory structure."""
        root = tmp_path / "project"
        root.mkdir()

        # Create nested skills
        (root / "skills").mkdir()
        (root / "skills" / "skill-one").mkdir(parents=True)
        (root / "skills" / "skill-one" / "SKILL.md").write_text("---\nname: skill-one\n---")

        (root / "team-skills" / "team-a" / "skill-two").mkdir(parents=True)
        (root / "team-skills" / "team-a" / "skill-two" / "SKILL.md").write_text("---\nname: skill-two\n---")

        validator = ConcreteValidator()
        skills = validator._find_all_skills(root)

        assert len(skills) == 2

    def test_find_all_skills_skips_evals_artifacts(self, tmp_path):
        """Eval artifacts under ``evals/`` must not be re-validated as skills.

        Tier 3 evaluation runs drop their per-trial output (including, in
        some agents, full skill snapshots) under ``evals/results/<run-id>/``.
        Without this exclusion, ``_find_all_skills`` would re-discover the
        snapshot copy of every skill and re-run the entire Tier 1 pipeline
        on the LLM transcripts, surfacing PII / credit-card / phone-number
        false positives that the user already filed feedback on.
        """
        root = tmp_path / "project"
        root.mkdir()
        live = root / "skill-a"
        live.mkdir()
        (live / "SKILL.md").write_text("---\nname: skill-a\n---")

        # Synthetic evals/results/.../trials/.../SKILL.md snapshot.
        snap = live / "evals" / "results" / "20260520_113343" / "trial-001" / "skill-a"
        snap.mkdir(parents=True)
        (snap / "SKILL.md").write_text("---\nname: skill-a\nversion: snapshot\n---")

        validator = ConcreteValidator()
        skills = validator._find_all_skills(root)

        assert [s.name for s in skills] == ["skill-a"]
        assert all("evals" not in s.parts for s in skills)
        assert all("results" not in s.parts for s in skills)

    def test_find_all_skills_skips_versions_snapshots(self, tmp_path):
        """Historical snapshots under ``.versions/`` must not be re-validated.

        The resource versioning proposal (SkillEvaluator) lets contributors keep
        immutable per-commit snapshots of a skill alongside the live
        ``SKILL.md`` (e.g. ``my-skill/.versions/v1.0.0/SKILL.md``).
        ``_find_all_skills`` must treat anything under a ``.versions``
        directory as historical and exclude it, so pre-submit checks only
        run against the live skill the contributor is editing — otherwise
        every snapshot would re-run validation, surface duplicate findings,
        and (worst case) fail CI for snapshots authored on older
        rules. Regression test for the ``.versions`` filter in
        ``skillevaluator/validators/base.py``.
        """
        root = tmp_path / "project"
        root.mkdir()

        live = root / "skill-a"
        live.mkdir()
        (live / "SKILL.md").write_text("---\nname: skill-a\n---")

        # Direct snapshot: my-skill/.versions/<commit>/SKILL.md
        flat_snapshot = live / ".versions" / "abc123"
        flat_snapshot.mkdir(parents=True)
        (flat_snapshot / "SKILL.md").write_text("---\nname: skill-a\nversion: 0.9.0\n---")

        # Deeper snapshot in case the layout nests multiple historical commits.
        nested_snapshot = root / "team-skills" / "team-a" / "skill-b"
        nested_snapshot.mkdir(parents=True)
        (nested_snapshot / "SKILL.md").write_text("---\nname: skill-b\n---")

        nested_history = nested_snapshot / ".versions" / "v1.0.0" / "deep"
        nested_history.mkdir(parents=True)
        (nested_history / "SKILL.md").write_text("---\nname: skill-b\nversion: 1.0.0\n---")

        validator = ConcreteValidator()
        skills = validator._find_all_skills(root)

        names = sorted(s.name for s in skills)
        assert names == ["skill-a", "skill-b"], f"_find_all_skills must skip .versions snapshots, got {names}"
        assert all(".versions" not in skill.parts for skill in skills)

    def test_validate_folder_or_skill_single(self, tmp_path):
        """Test template method with single skill."""
        skill_dir = tmp_path / "test-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: test\n---")

        validator = ConcreteValidator()
        result = validator.validate(skill_dir)

        assert result.passed
        assert "Found skill at test-skill" in result.messages

    def test_validate_folder_or_skill_multiple(self, tmp_path):
        """Test template method with folder containing multiple skills."""
        root = tmp_path / "skills"
        root.mkdir()

        for name in ["skill-a", "skill-b"]:
            skill_dir = root / name
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\n---")

        validator = ConcreteValidator()
        result = validator.validate(root)

        assert result.passed
        assert "Testing 2 skill(s)" in result.messages[0]
        assert any("skill-a" in m for m in result.messages)
        assert any("skill-b" in m for m in result.messages)

    @pytest.mark.parametrize(
        ("check_name", "continue_on_failure", "critical_member", "visited"),
        [
            ("configuration", False, "skill-a", ["skill-a"]),
            # No scope: the command, such as pii-scan, has no --continue-on-failure to suggest.
            ("configuration", None, "skill-a", ["skill-a"]),
            ("configuration", False, "skill-b", ["skill-a", "skill-b"]),
            ("configuration", True, "skill-a", ["skill-a", "skill-b"]),
            ("per-skill", False, "skill-a", ["skill-a", "skill-b"]),
        ],
    )
    def test_validate_folder_or_skill_stops_at_a_critical_unless_its_check_is_exempt(
        self, tmp_path, check_name, continue_on_failure, critical_member, visited
    ):
        """A CRITICAL stops the walk, except for checks in _FAIL_FAST_EXEMPT_CHECKS."""
        root = tmp_path / "skills"
        for name in ["skill-a", "skill-b"]:
            (root / name).mkdir(parents=True)
            (root / name / "SKILL.md").write_text(f"---\nname: {name}\n---", encoding="utf-8")
        seen = []

        def validate_single(path):
            seen.append(path.name)
            result = ValidationResult()
            if path.name == critical_member:
                result.add_structured_finding(
                    Finding(
                        category="SECURITY",
                        severity=Severity.CRITICAL,
                        check_name=check_name,
                        message="Critical",
                        file_path="SKILL.md",
                    )
                )
            return result

        class PerSkillValidator(ConcreteValidator):
            _FAIL_FAST_EXEMPT_CHECKS = frozenset({"per-skill"})

        with contextlib.ExitStack() as stack:
            if continue_on_failure is not None:
                stack.enter_context(continue_on_failure_scope(continue_on_failure))
            result = PerSkillValidator()._validate_folder_or_skill(root, validate_single, action_description="Testing")

        assert seen == visited
        assert not result.passed
        stopped = visited == ["skill-a"]
        stop = (
            "Catalog traversal stopped at a finding the check raised as CRITICAL in skill-a; "
            "1 more skill(s) not checked: skill-b."
        )
        if continue_on_failure is False:
            stop += " Use --continue-on-failure to check every skill."
        assert result.independent_errors() == ([stop] if stopped else [])
        assert result.incomplete_scans == (["catalog traversal"] if stopped else [])
        assert result.gate_failures == []
        # The default console names the unchecked skill on one row for checks that stopped alike, and gives the
        # flag once, only where it exists.
        pii, unicode = copy.deepcopy(result), copy.deepcopy(result)
        pii.validator_name, unicode.validator_name = "PII Scan", "Unicode Smuggling Detection"
        shown = ["".join(text for text, _ in row.segments) for row in summarize_tier1([pii, unicode])[1]]
        assert shown.count("pii, unicode stopped in skill-a; 1 more skill(s) not checked: skill-b.") == stopped
        assert shown.count("→ check every skill: --continue-on-failure") == (stopped and continue_on_failure is False)
        # A policy that lowers the CRITICAL leaves the unchecked skill failing the result, and names it.
        (overlaid,) = apply_policy([result], ValidationPolicy(severity_overrides={"SECURITY.*": Severity.LOW}))
        assert overlaid.passed is not stopped
        assert overlaid.status == ("incomplete" if stopped else "passed")
        assert overlaid.errors == ([stop] if stopped else [])
        # Its "incomplete" item then quotes the whole error, so the row is not repeated.
        assert all(row.label != "unchecked" for row in summarize_tier1([overlaid])[1])

    @pytest.mark.parametrize(
        ("members", "critical", "stop"),
        [
            pytest.param(
                [f"skill-{n}" for n in range(1, 9)],
                "skill-1",
                "Catalog traversal stopped at a finding the check raised as CRITICAL in skill-1; 7 more skill(s) "
                "not checked: skill-2, skill-3, skill-4, skill-5, skill-6 and 2 more.",
                id="five-names-and-the-rest-counted",
            ),
            pytest.param(
                [f"skill-{n}" for n in range(1, 7)],
                "skill-1",
                "Catalog traversal stopped at a finding the check raised as CRITICAL in skill-1; 5 more skill(s) "
                "not checked: skill-2, skill-3, skill-4, skill-5, skill-6.",
                id="five-names-and-no-count",
            ),
            pytest.param(["skill-a", "skill-b", "skill-c"], "skill-c", None, id="stop-at-the-last-skill"),
            pytest.param(
                ["one/skill", "two/skill"],
                "one/skill",
                "Catalog traversal stopped at a finding the check raised as CRITICAL in one/skill; "
                "1 more skill(s) not checked: two/skill.",
                id="same-folder-name",
            ),
            pytest.param(
                [f"{letter}-{_LONG}" for letter in "abcdefg"],
                f"a-{_LONG}",
                f"Catalog traversal stopped at a finding the check raised as CRITICAL in a-{_LONG}; 6 more skill(s) "
                f"not checked: {', '.join(f'{letter}-{_LONG}' for letter in 'bcdef')} and 1 more.",
                id="long-names",
            ),
            pytest.param(
                [f"{letter}-{_WIDE}" for letter in "abcd"],
                f"a-{_WIDE}",
                f"Catalog traversal stopped at a finding the check raised as CRITICAL in a-{_WIDE}; 3 more skill(s) "
                f"not checked: b-{_WIDE}, c-{_WIDE}, d-{_WIDE}.",
                id="wide-names",
            ),
        ],
    )
    def test_validate_folder_or_skill_names_the_skills_a_stop_leaves_unchecked(self, tmp_path, members, critical, stop):
        """The stop names at most five unchecked skills by their collision-safe labels, and only when one is left."""
        root = tmp_path / "skills"
        for member in members:
            (root / member).mkdir(parents=True)
            (root / member / "SKILL.md").write_text(f"---\nname: {Path(member).name}\n---", encoding="utf-8")

        def validate_single(path):
            result = ValidationResult()
            if path.relative_to(root).as_posix() == critical:
                result.add_structured_finding(
                    Finding(
                        category="SECURITY",
                        severity=Severity.CRITICAL,
                        check_name="configuration",
                        message="Critical",
                        file_path="SKILL.md",
                    )
                )
            return result

        result = ConcreteValidator()._validate_folder_or_skill(root, validate_single, action_description="Testing")

        assert not result.passed
        assert result.independent_errors() == ([stop] if stop else [])
        assert result.incomplete_scans == (["catalog traversal"] if stop else [])
        # The default console names them on their own row, even when an earlier check fills "what to fix".
        busy = ValidationResult(validator_name="Security Scan")
        for number in (1, 2, 3):
            busy.add_finding(Finding("SECURITY", Severity.HIGH, "busy", str(number), file_path="SKILL.md"))
        result.validator_name = "Unicode Smuggling Detection"
        result.add_error("Another error")
        rows = summarize_tier1([busy, result])[1]
        unchecked = [row for row in rows if row.label == "unchecked"]
        named = "unicode stopped in " + stop.split(" in ", 1)[1] if stop else ""
        # The row is cut at 300 characters and wraps inside the box, never under its label column.
        cut = named if len(named) <= 300 else named[:299] + "…"
        assert ["".join(text for text, _ in row.segments) for row in unchecked] == ([cut] if stop else [])
        for room in (40, 60):  # 60: the value column of an 80-column box
            assert all(
                cell_len("".join(c for c, _ in line)) <= room for row in unchecked for line in _fit_row(row, room)
            )
        labels = [row.label for row in rows]
        assert not stop or labels.index("unchecked") < labels.index("what to fix")

    @pytest.mark.parametrize("failing_neighbor", [False, True])
    def test_validate_folder_or_skill_keeps_advisories_of_passing_skills(self, tmp_path, failing_neighbor):
        """A passing skill's advisories join the folder report once, under its name, without failing it."""
        root = tmp_path / "skills"
        # The failing neighbor sorts first: the folder has failed before the skills after it merge.
        for rel in ("a-neighbor", "group/skill-a", "skill-b"):
            (root / rel).mkdir(parents=True)
            (root / rel / "SKILL.md").write_text("---\nname: example\n---", encoding="utf-8")

        def finding(severity, path):
            return Finding(category="PII", severity=severity, check_name="example", message="Example", file_path=path)

        def validate_single(path):
            result = ValidationResult()
            result.summary.files_scanned = 1
            if path.name == "skill-a":
                result.add_finding(finding(Severity.MEDIUM, "SKILL.md"))
                result.add_finding(finding(Severity.LOW, "notes.md"))
                result.add_success("skillspector_baseline", "1 finding(s) suppressed by the requested baseline")
            elif path.name == "skill-b":
                result.add_warning("Legacy advisory")
            elif failing_neighbor and path.name == "a-neighbor":
                result.add_finding(finding(Severity.MEDIUM, "SKILL.md"))
                result.add_error("Scanner crashed")
            return result

        result = ConcreteValidator()._validate_folder_or_skill(root, validate_single, action_description="Testing")

        # A finding records its skill's folder under the scanned root, even when its skill failed.
        expected = [("[a-neighbor] SKILL.md", "a-neighbor", Severity.MEDIUM)] * failing_neighbor
        expected += [("[skill-a] SKILL.md", "group/skill-a", Severity.MEDIUM)]
        expected += [("[skill-a] notes.md", "group/skill-a", Severity.LOW)]
        assert [(f.file_path, f.metadata.get("collection_skill_path"), f.severity) for f in result.findings] == expected
        assert result.passed is not failing_neighbor
        summary = result.summary
        assert (summary.medium_count, summary.low_count, summary.high_count) == (1 + failing_neighbor, 1, 0)
        assert (summary.warnings, summary.errors, summary.files_scanned) == (
            3 + failing_neighbor,
            int(failing_neighbor),
            3,
        )
        assert "[skill-b] Legacy advisory" in result.warnings and len(result.warnings) == 3 + failing_neighbor
        rows = ["skill_discovery"] + ["a-neighbor"] * (not failing_neighbor) + ["skill-a", "skill-b"]
        assert [detail.check_name for detail in result.success_details] == rows
        # A skill with findings states only its pre-policy outcome, then its baseline note; one with a legacy warning
        # alone passed outright.
        messages = {detail.check_name: detail.message for detail in result.success_details}
        assert messages["skill-a"] == (
            "No blocking findings before policy (2 advisory finding(s) listed separately); "
            "1 finding(s) suppressed by the requested baseline"
        )
        assert messages["skill-b"] == "All checks passed"
        # In the HTML report a skill's advisories leave its card passing; a skill that failed fails its card even when
        # all its findings are advisory-level.
        cards = HTMLReporter(include_timestamp=False)._reorganize_by_skill([result])
        assert {name: card["passed"] for name, card in cards.items()} == {
            "a-neighbor": not failing_neighbor,
            "skill-a": True,
            "skill-b": True,
        }
        assert all(v["passed"] == card["passed"] for card in cards.values() for v in card["validators"].values())

    def test_validate_folder_or_skill_no_fallback(self, tmp_path):
        """Test template method without fallback for empty folders."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        def validate_single(path):
            result = ValidationResult()
            result.add_message("Validated single")
            return result

        validator = ConcreteValidator()
        result = validator._validate_folder_or_skill(
            empty_dir,
            validate_single,
            action_description="Testing",
            no_skills_fallback=False,  # Don't fall back to single validation
        )

        assert not result.passed
        assert "No skills found" in result.errors[0]


class TestIterScannableFiles:
    """Tests for the shared ``iter_scannable_files`` Tier 1 file walker.

    The Tier 1 PII / unicode / hygiene / code-risk / license validators all
    delegate file collection to this helper so they consistently skip
    evaluation artifacts (``evals/``, ``results/``, ``versions/`` and
    dot-prefixed variants). These tests pin the contract.
    """

    def test_returns_files_with_matching_extensions(self, tmp_path: Path):
        (tmp_path / "a.md").write_text("x")
        (tmp_path / "b.py").write_text("x")
        (tmp_path / "c.bin").write_text("x")

        out = iter_scannable_files(tmp_path, {".md", ".py"})
        names = sorted(p.name for p in out)
        assert names == ["a.md", "b.py"]

    def test_skips_evals_results_versions_dirs(self, tmp_path: Path):
        (tmp_path / "live.md").write_text("x")
        for excluded in ("evals", "results", "versions", ".evals", ".results", ".versions"):
            sub = tmp_path / excluded / "deep"
            sub.mkdir(parents=True)
            (sub / "snap.md").write_text("x")

        out = iter_scannable_files(tmp_path, {".md"})
        rel_paths = sorted(p.relative_to(tmp_path).as_posix() for p in out)
        assert rel_paths == ["live.md"]

    def test_excluded_directory_case_alias_follows_filesystem_semantics(self, tmp_path: Path):
        alias = tmp_path / ".VENV"
        alias.mkdir()
        scanned = alias / "evil.py"
        scanned.write_text("print('scanned')\n")
        canonical = tmp_path / ".venv"

        out = iter_scannable_files(tmp_path, {".py"})

        if canonical.exists() and alias.samefile(canonical):
            assert scanned not in out
        else:
            assert scanned in out

    def test_skips_generated_skill_artifacts_by_default(self, tmp_path: Path):
        (tmp_path / "SKILL.md").write_text("x")
        (tmp_path / "notes.md").write_text("x")
        (tmp_path / "skill-card.md").write_text("generated card")
        (tmp_path / "BENCHMARK.md").write_text("generated benchmark")
        (tmp_path / "benchmarks.md").write_text("author-owned benchmark notes")
        (tmp_path / "skill.oms.sig").write_text("generated signature")

        out = iter_scannable_files(tmp_path, {".md", ".sig"})
        rel_paths = sorted(p.relative_to(tmp_path).as_posix() for p in out)
        assert rel_paths == ["SKILL.md", "benchmarks.md", "notes.md"]

    def test_generated_file_case_alias_follows_filesystem_semantics(self, tmp_path: Path):
        alias = tmp_path / "BENCHMARK.MD"
        alias.write_text("case-sensitive authored content")
        canonical = tmp_path / "BENCHMARK.md"

        out = iter_scannable_files(tmp_path, {".MD"})

        if canonical.exists() and alias.samefile(canonical):
            assert alias not in out
        else:
            assert alias in out

    def test_single_generated_artifact_file_returns_empty(self, tmp_path: Path):
        f = tmp_path / "skill-card.md"
        f.write_text("generated")
        assert iter_scannable_files(f, {".md"}) == []

    def test_skips_excluded_dirs_at_any_depth(self, tmp_path: Path):
        """Re-occurrence of an excluded name at depth must also be skipped."""
        nested = tmp_path / "references" / "evals" / "deep"
        nested.mkdir(parents=True)
        (nested / "stale.md").write_text("x")
        (tmp_path / "live.md").write_text("x")

        out = iter_scannable_files(tmp_path, {".md"})
        rel_paths = sorted(p.relative_to(tmp_path).as_posix() for p in out)
        assert rel_paths == ["live.md"]

    def test_custom_exclusion_overrides_default(self, tmp_path: Path):
        """Callers can opt out of the default filter for diagnostic dumps."""
        evals = tmp_path / "evals"
        evals.mkdir()
        (evals / "snap.md").write_text("x")

        out = iter_scannable_files(tmp_path, {".md"}, excluded_dirs=())
        rel_paths = sorted(p.relative_to(tmp_path).as_posix() for p in out)
        assert rel_paths == ["evals/snap.md"]

    def test_custom_exclusion_extends_filter(self, tmp_path: Path):
        """Callers can pass a different excluded-set when scanning non-skill trees."""
        cache = tmp_path / "build_cache"
        cache.mkdir()
        (cache / "stale.md").write_text("x")
        (tmp_path / "live.md").write_text("x")

        out = iter_scannable_files(tmp_path, {".md"}, excluded_dirs={"build_cache"})
        rel_paths = sorted(str(p.relative_to(tmp_path)) for p in out)
        assert rel_paths == ["live.md"]

    def test_single_file_returns_self_when_extension_matches(self, tmp_path: Path):
        f = tmp_path / "x.md"
        f.write_text("x")
        assert iter_scannable_files(f, {".md"}) == [f]

    def test_single_file_returns_empty_when_extension_mismatch(self, tmp_path: Path):
        f = tmp_path / "x.bin"
        f.write_text("x")
        assert iter_scannable_files(f, {".md"}) == []

    @staticmethod
    def _symlink(link: Path, target: Path, *, directory: bool = False) -> None:
        try:
            link.symlink_to(target, target_is_directory=directory)
        except OSError as exc:  # pragma: no cover - platform without symlink support
            pytest.skip(f"symlinks unavailable: {exc}")

    def test_symlinked_file_outside_root_is_not_returned(self, tmp_path: Path):
        skill = tmp_path / "skill"
        (skill / "references").mkdir(parents=True)
        (skill / "SKILL.md").write_text("x")
        host_file = tmp_path / "host_file.md"
        host_file.write_text("outside")
        self._symlink(skill / "references" / "notes.md", host_file)

        out = iter_scannable_files(skill, {".md"})

        assert [p.relative_to(skill).as_posix() for p in out] == ["SKILL.md"]
        assert iter_outside_symlinks(skill) == [skill / "references" / "notes.md"]

    def test_shebang_scripts_are_opt_in_and_never_opened_unsafely(self, tmp_path: Path, monkeypatch):
        skill = tmp_path / "skill"
        for name, first_line in {
            "bin/py": "#!/usr/bin/env python3",
            "bin/sh": "#!/bin/sh",
            "bin/node": "#!/usr/bin/env node",
            "bin/plain": "echo hi",
            "bin/data.bin": "#!/bin/sh",
            "node_modules/pkg/tool": "#!/bin/sh",
            "run.py": "x",
        }.items():
            (skill / name).parent.mkdir(parents=True, exist_ok=True)
            (skill / name).write_text(first_line + "\n", encoding="utf-8")
        # A binary file without an extension is not a script, and bytes that are not UTF-8 never raise.
        (skill / "bin" / "binary").write_bytes(b"\xcf\xfa\xed\xfe\x07\x00\x00\x01\x80\x80\xc3")
        (skill / "bin" / "mixed").write_bytes(b"#!/bin/sh\n\xff\xfe\x80\n")

        assert [p.name for p in iter_scannable_files(skill, {".py"})] == ["run.py"]
        found = iter_scannable_files(skill, {".py"}, include_shebang_scripts=True)
        assert sorted(p.relative_to(skill).as_posix() for p in found) == ["bin/mixed", "bin/py", "bin/sh", "run.py"]
        script = skill / "bin" / "py"
        assert iter_scannable_files(script, {".md"}, include_shebang_scripts=True) == [script]
        assert iter_scannable_files(script, {".md"}) == []
        assert iter_scannable_files(skill / "bin" / "data.bin", {".md"}, include_shebang_scripts=True) == []
        assert iter_scannable_files(skill / "bin" / "node", {".md"}, include_shebang_scripts=True) == []
        assert iter_scannable_files(skill / "bin" / "binary", {".md"}, include_shebang_scripts=True) == []

        (skill / "locked").write_text("#!/bin/sh\n", encoding="utf-8")
        if hasattr(os, "mkfifo"):
            os.mkfifo(skill / "pipe")
        opened: list[str] = []
        real_open = Path.open

        def recording_open(self, *args, **kwargs):
            opened.append(self.name)
            assert self.name != "pipe", "a pipe must never be opened"
            if self.name == "locked":
                raise PermissionError(self.name)
            return real_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", recording_open)

        assert sorted(iter_scannable_files(skill, {".py"}, include_shebang_scripts=True)) == sorted(found)
        assert {"py", "sh"} <= set(opened)

        # The symlinks come last: where they are unavailable the test ends skipped, after the checks above ran.
        outside = tmp_path / "outside-tool"
        outside.write_text("#!/bin/sh\n", encoding="utf-8")
        self._symlink(skill / "linked", outside)
        self._symlink(skill / "bin" / "alias", script)
        opened.clear()
        linked = iter_scannable_files(skill, {".py"}, include_shebang_scripts=True)
        assert sorted(p.relative_to(skill).as_posix() for p in linked) == [
            "bin/alias",
            "bin/mixed",
            "bin/py",
            "bin/sh",
            "run.py",
        ]
        assert "linked" not in opened

    def test_symlinked_file_inside_root_is_still_returned(self, tmp_path: Path):
        skill = tmp_path / "skill"
        (skill / "references").mkdir(parents=True)
        (skill / "SKILL.md").write_text("x")
        (skill / "references" / "real.md").write_text("inside")
        self._symlink(skill / "alias.md", skill / "references" / "real.md")

        out = iter_scannable_files(skill, {".md"})

        assert sorted(p.relative_to(skill).as_posix() for p in out) == ["SKILL.md", "alias.md", "references/real.md"]
        assert iter_outside_symlinks(skill) == []

    def test_dangling_symlink_is_not_returned(self, tmp_path: Path):
        skill = tmp_path / "skill"
        skill.mkdir()
        self._symlink(skill / "missing.md", tmp_path / "does-not-exist.md")

        assert iter_scannable_files(skill, {".md"}) == []
        assert iter_outside_symlinks(skill) == [skill / "missing.md"]

    def test_symlinked_directory_is_not_descended_and_is_reported(self, tmp_path: Path):
        skill = tmp_path / "skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("x")
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        (outside_dir / "secret.md").write_text("outside")
        self._symlink(skill / "linked", outside_dir, directory=True)

        out = iter_scannable_files(skill, {".md"})

        assert [p.relative_to(skill).as_posix() for p in out] == ["SKILL.md"]
        assert iter_outside_symlinks(skill) == [skill / "linked"]

    def test_junction_to_outside_directory_is_not_descended_and_is_reported(self, tmp_path: Path, make_junction):
        skill = tmp_path / "skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("x")
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        (outside_dir / "secret.md").write_text("outside")
        make_junction(skill / "linked", outside_dir)

        out = iter_scannable_files(skill, {".md"})

        assert [p.relative_to(skill).as_posix() for p in out] == ["SKILL.md"]
        assert iter_outside_symlinks(skill) == [skill / "linked"]

    def test_junction_to_directory_inside_root_is_not_descended_or_reported(self, tmp_path: Path, make_junction):
        skill = tmp_path / "skill"
        (skill / "references").mkdir(parents=True)
        (skill / "SKILL.md").write_text("x")
        (skill / "references" / "real.md").write_text("inside")
        make_junction(skill / "alias", skill / "references")

        out = iter_scannable_files(skill, {".md"})

        assert sorted(p.relative_to(skill).as_posix() for p in out) == ["SKILL.md", "references/real.md"]
        assert iter_outside_symlinks(skill) == []

    def test_path_resolves_inside(self, tmp_path: Path):
        skill = tmp_path / "skill"
        (skill / "sub").mkdir(parents=True)
        (skill / "sub" / "a.md").write_text("x")
        outside = tmp_path / "outside.md"
        outside.write_text("y")

        assert path_resolves_inside(skill / "sub" / "a.md", skill)
        assert path_resolves_inside(skill, skill)
        assert not path_resolves_inside(outside, skill)
        assert not path_resolves_inside(skill / "nope.md", skill)
