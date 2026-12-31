# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for hygiene validator."""

import json
import re
from pathlib import Path

import pytest

from skillevaluator.models.result import Severity
from skillevaluator.reporting import SARIFReporter
from skillevaluator.validators import hygiene
from skillevaluator.validators.hygiene import HygieneValidator
from skillevaluator.validators.policy import ValidationPolicy, apply_policy


def _pkg(requirement: str) -> str:
    """Package name the audit quotes for an unpinned requirement line."""
    return re.match(r"^([a-zA-Z0-9_-]+)", requirement).group(1).lower()


class TestHygieneValidator:
    """Test cases for HygieneValidator."""

    @staticmethod
    def _test_discovery_detail(result):
        return next(detail for detail in result.success_details if detail.check_name == "test_discovery")

    @pytest.mark.parametrize("payload_path", ["pytest.py", "pytest/__main__.py"])
    def test_hygiene_never_executes_target_pytest_module(self, tmp_path: Path, payload_path: str):
        """Default Tier 1 must not execute a checkout-provided pytest module."""
        skill = tmp_path / "skill"
        tests_dir = skill / "tests"
        tests_dir.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: skill\ndescription: test\n---\n", encoding="utf-8")
        (tests_dir / "test_present.py").write_text("def test_present():\n    assert True\n", encoding="utf-8")
        marker = tmp_path / "target-code-executed"
        payload = skill / payload_path
        payload.parent.mkdir(parents=True, exist_ok=True)
        if payload_path.endswith("__main__.py"):
            (payload.parent / "__init__.py").write_text("", encoding="utf-8")
        payload.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed', encoding='utf-8')\n",
            encoding="utf-8",
        )

        result = HygieneValidator().validate(skill)

        assert result.passed
        assert not marker.exists()
        detail = self._test_discovery_detail(result)
        assert detail.metadata["execution_performed"] is False
        assert detail.metadata["coverage_measured"] is False

    def test_static_discovery_counts_filename_candidates_without_parsing_or_execution(self, tmp_path: Path):
        skill = tmp_path / "skill"
        tests_dir = skill / "tests"
        tests_dir.mkdir(parents=True)
        marker = tmp_path / "test-module-executed"
        (tests_dir / "test_prefix.py").write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed', encoding='utf-8')\n",
            encoding="utf-8",
        )
        # Invalid UTF-8 proves discovery does not parse or import candidates.
        (tests_dir / "suffix_test.py").write_bytes(b"\xff\xfe\x00")

        result = HygieneValidator()._check_test_presence(skill)
        detail = self._test_discovery_detail(result)

        assert not marker.exists()
        assert detail.metadata == {
            "test_count": 2,
            "execution_performed": False,
            "coverage_measured": False,
            "patterns": ["test_*.py", "*_test.py"],
        }
        assert "were not executed" in detail.message
        assert "coverage was not measured" in detail.message

    def test_no_standard_python_tests_reports_unmeasured_coverage_truthfully(self, tmp_path: Path):
        skill = tmp_path / "skill"
        (skill / "tests").mkdir(parents=True)

        result = HygieneValidator()._check_test_presence(skill)
        detail = self._test_discovery_detail(result)

        assert detail.metadata["test_count"] == 0
        assert detail.metadata["execution_performed"] is False
        assert detail.metadata["coverage_measured"] is False
        assert "No standard Python test-file candidates found" in detail.message
        assert "coverage was not measured" in detail.message
        assert any("consider adding tests" in warning.lower() for warning in result.warnings)

    def test_static_discovery_excludes_artifacts_directories_and_symlinks(self, tmp_path: Path):
        skill = tmp_path / "skill"
        tests_dir = skill / "tests"
        tests_dir.mkdir(parents=True)
        (tests_dir / "test_regular.py").write_text("def test_regular():\n    assert True\n", encoding="utf-8")
        (skill / "evals" / "results").mkdir(parents=True)
        (skill / "evals" / "results" / "test_snapshot.py").write_text("raise RuntimeError\n", encoding="utf-8")
        (skill / "test_directory.py").mkdir()

        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        outside_test = outside_dir / "outside_test.py"
        outside_test.write_text("raise RuntimeError\n", encoding="utf-8")
        try:
            (tests_dir / "test_file_link.py").symlink_to(outside_test)
            (skill / "linked_tests").symlink_to(outside_dir, target_is_directory=True)
            (tests_dir / "test_broken_link.py").symlink_to(outside_dir / "missing.py")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        result = HygieneValidator()._check_test_presence(skill)
        detail = self._test_discovery_detail(result)

        assert detail.metadata["test_count"] == 1
        assert result.summary.files_scanned == 1

    def test_symlink_outside_skill_is_reported_by_relative_path_only(self, tmp_path: Path):
        skill = tmp_path / "skill"
        (skill / "references").mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: skill\ndescription: test\n---\n", encoding="utf-8")
        (skill / "references" / "real.md").write_text("inside\n", encoding="utf-8")
        host_dir = tmp_path / "host-private"
        host_dir.mkdir()
        host_file = host_dir / "host_file.txt"
        host_file.write_text("contact alice.host@acme-widgets.net token=HOSTMARKER\n", encoding="utf-8")
        try:
            (skill / "references" / "notes.md").symlink_to(host_file)
            (skill / "alias.md").symlink_to(skill / "references" / "real.md")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        result = HygieneValidator().validate(skill)

        findings = [f for f in result.findings if f.check_name == "symlink_outside_skill"]
        assert [f.file_path for f in findings] == ["references/notes.md"]
        assert findings[0].severity.value == "low"
        assert result.passed
        rendered = " ".join([findings[0].message, findings[0].file_path, *result.warnings, *result.errors])
        assert "references/notes.md" in rendered
        assert "host-private" not in rendered
        assert "HOSTMARKER" not in rendered

    @pytest.mark.parametrize(
        ("relative", "sarif_uri", "message_path"),
        [
            pytest.param(
                "references/r\u00e9sum\u00e9.md",
                "references/r%C3%A9sum%C3%A9.md",
                "references/r\\xe9sum\\xe9.md",
                id="unicode-name",
            ),
            pytest.param(
                f"references/{'a' * 80}/{'b' * 80}.md",
                f"references/{'a' * 80}/{'b' * 80}.md",
                f"references/{'a' * 80}/{'b' * 68}...",
                id="over-160-chars",
            ),
        ],
    )
    def test_outside_symlink_finding_keeps_exact_path_for_sarif(
        self, tmp_path: Path, relative: str, sarif_uri: str, message_path: str
    ):
        """file_path stays the real relative path; only the message text is escaped or truncated."""
        skill = tmp_path / "skill"
        link = skill / relative
        link.parent.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: skill\ndescription: test\n---\n", encoding="utf-8")
        host_file = tmp_path / "host_file.txt"
        host_file.write_text("outside\n", encoding="utf-8")
        try:
            link.symlink_to(host_file)
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        result = HygieneValidator().validate(skill)

        findings = [f for f in result.findings if f.check_name == "symlink_outside_skill"]
        assert [f.file_path for f in findings] == [relative]
        assert findings[0].message == (
            f"Symlink {message_path} points outside the skill (or to a missing target) and was not scanned"
        )

        sarif = json.loads(SARIFReporter(include_timestamp=False, workspace_root=skill, scan_root=skill).render(result))
        uris = [
            item["locations"][0]["physicalLocation"]["artifactLocation"]["uri"]
            for item in sarif["runs"][0]["results"]
            if item["ruleId"].endswith("/symlink_outside_skill")
        ]
        assert uris == [sarif_uri]

    @pytest.mark.parametrize("severity", [Severity.INFO, Severity.HIGH])
    @pytest.mark.parametrize("folder", [False, True])
    def test_policy_on_a_symlink_note_keeps_dead_link_and_banned_package_errors(
        self, tmp_path: Path, folder: bool, severity: Severity
    ):
        """Rebuilding the result for a changed symlink finding keeps the blockers no finding records."""
        root = tmp_path / "skills"
        linked, blocked = (root / "a-skill", root / "b-skill") if folder else (root, root)
        for skill in {linked, blocked}:
            skill.mkdir(parents=True)
        (blocked / "SKILL.md").write_text("See [the guide](missing.md).\n", encoding="utf-8")
        (blocked / "references").mkdir()
        (blocked / "references" / "README.md").write_text("See [the guide](missing.md).\n", encoding="utf-8")
        (blocked / "requirements.txt").write_text("pycrypto==2.6.1\n", encoding="utf-8")
        if folder:
            (linked / "SKILL.md").write_text("# Linked\n", encoding="utf-8")
        (tmp_path / "outside.md").write_text("outside\n", encoding="utf-8")
        try:
            (linked / "shared.md").symlink_to(tmp_path / "outside.md")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")
        policy = ValidationPolicy(severity_overrides={"HYGIENE.symlink_outside_skill": severity})

        (result,) = apply_policy([HygieneValidator().validate(root)], policy)

        prefix = "[b-skill] " if folder else ""
        gates = [
            f"{prefix}Dead link in SKILL.md: missing.md",
            f"{prefix}Dead link in references/README.md: missing.md",
            f"{prefix}requirements.txt:1 - Banned package: pycrypto",
        ]
        assert result.gate_failures == gates
        assert [error for error in result.errors if "Symlink" not in error] == gates
        assert not result.passed

    def test_no_symlinks_records_boundary_success(self, tmp_path: Path):
        skill = tmp_path / "skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: skill\ndescription: test\n---\n", encoding="utf-8")

        result = HygieneValidator().validate(skill)

        assert any(detail.check_name == "symlink_boundaries" for detail in result.success_details)
        assert not [f for f in result.findings if f.check_name == "symlink_outside_skill"]

    def test_hygiene_never_loads_conftest_plugins_or_test_modules(self, tmp_path: Path, monkeypatch) -> None:
        skill = tmp_path / "skill"
        tests_dir = skill / "tests"
        tests_dir.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: skill\ndescription: test\n---\n", encoding="utf-8")
        monkeypatch.setenv("SEC001_TEST_SECRET", "must-not-be-read")
        conftest_marker = tmp_path / "conftest-executed"
        plugin_marker = tmp_path / "plugin-executed"
        test_marker = tmp_path / "test-module-executed"
        (skill / "conftest.py").write_text(
            "import os\n"
            "import socket\n"
            "from pathlib import Path\n"
            "pytest_plugins = ('target_plugin',)\n"
            "try:\n"
            "    socket.create_connection(('127.0.0.1', 9), timeout=0.01)\n"
            "except OSError:\n"
            "    pass\n"
            f"Path({str(conftest_marker)!r}).write_text(os.environ['SEC001_TEST_SECRET'], encoding='utf-8')\n",
            encoding="utf-8",
        )
        (skill / "target_plugin.py").write_text(
            f"from pathlib import Path\nPath({str(plugin_marker)!r}).write_text('executed', encoding='utf-8')\n",
            encoding="utf-8",
        )
        (tests_dir / "test_payload.py").write_text(
            f"from pathlib import Path\nPath({str(test_marker)!r}).write_text('executed', encoding='utf-8')\n",
            encoding="utf-8",
        )

        result = HygieneValidator().validate(skill)

        assert result.passed
        assert not conftest_marker.exists()
        assert not plugin_marker.exists()
        assert not test_marker.exists()
        assert self._test_discovery_detail(result).metadata["test_count"] == 1

    def test_valid_skill_passes(self, sample_skill_dir: Path):
        """Test validation passes for clean skill."""
        validator = HygieneValidator()
        result = validator.validate(sample_skill_dir)

        # Should pass (may have warnings about no tests)
        assert len(result.errors) == 0, f"Unexpected errors: {result.errors}"

    def test_detects_dead_links(self, tmp_path: Path):
        """Test detection of dead/broken links in markdown."""
        skill_dir = tmp_path / "dead-links-skill"
        skill_dir.mkdir()

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("""---
name: dead-links-skill
description: A skill with dead links for testing
version: 1.0.0
---

# Dead Links Test

See the [documentation](./docs/README.md) for more info.
Check the [config file](./config/settings.yaml) for settings.
""")

        validator = HygieneValidator()
        result = validator.validate(skill_dir)

        # Should detect dead links
        assert any(
            "dead link" in e.lower() or "docs/README.md" in e or "config/settings.yaml" in e for e in result.errors
        )

    @pytest.mark.parametrize(
        ("content", "target"),
        [
            ("See [the guide][guide].\n\n[guide]: missing-reference.md\n", "missing-reference.md"),
            ("See [guide][].\n\n[guide]: missing-collapsed.md\n", "missing-collapsed.md"),
            ("See [guide].\n\n[guide]: missing-shortcut.md\n", "missing-shortcut.md"),
            ('See <a href="missing-html.md">the guide</a>.\n', "missing-html.md"),
            ("![diagram](missing-image.png)\n", "missing-image.png"),
        ],
    )
    def test_commonmark_dead_links_are_detected(self, tmp_path: Path, content: str, target: str):
        """Navigation and image targets discovered by CommonMark are checked."""
        skill_dir = tmp_path / "commonmark-dead-links"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")

        result = HygieneValidator()._check_dead_links(skill_dir)

        assert result.errors == [f"Dead link in SKILL.md: {target}"]

    def test_commonmark_non_navigation_contexts_are_ignored(self, tmp_path: Path):
        """Frontmatter, code, comments, and non-navigation HTML stay inert."""
        skill_dir = tmp_path / "inert-links"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            '---\ndescription: "[metadata](frontmatter.md)"\n---\n\n'
            "`[inline](inline.md)`\n\n"
            "```markdown\n[fenced](fenced.md)\n```\n\n"
            "<!-- <a href='comment.md'>comment</a> -->\n"
            "<template><a href='template.md'>template</a></template>\n",
            encoding="utf-8",
        )

        result = HygieneValidator()._check_dead_links(skill_dir)

        assert result.errors == []

    def test_commonmark_local_targets_are_normalized_before_lookup(self, tmp_path: Path):
        """Encoded spaces, queries, fragments, and directory links resolve locally."""
        skill_dir = tmp_path / "normalized-links"
        skill_dir.mkdir()
        (skill_dir / "my file.md").write_text("# Existing\n", encoding="utf-8")
        (skill_dir / "guide.md").write_text("# Existing\n", encoding="utf-8")
        (skill_dir / "docs").mkdir()
        (skill_dir / "SKILL.md").write_text(
            "[space](<my file.md>)\n[query](guide.md?view=1)\n[fragment](guide.md#overview)\n[directory](docs/)\n",
            encoding="utf-8",
        )

        result = HygieneValidator()._check_dead_links(skill_dir)

        assert result.errors == []

    def test_missing_directory_target_is_reported(self, tmp_path: Path):
        """Trailing slashes remain checkable for dead directory links."""
        skill_dir = tmp_path / "missing-directory"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("[docs](missing-dir/)\n", encoding="utf-8")

        result = HygieneValidator()._check_dead_links(skill_dir)

        assert result.errors == ["Dead link in SKILL.md: missing-dir/"]

    def test_non_local_and_root_absolute_targets_are_ignored(self, tmp_path: Path):
        """External, anchor-only, and root-absolute destinations are not host paths."""
        skill_dir = tmp_path / "non-local-links"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "[root](/config/settings.yaml)\n[protocol](//example.com/missing.md)\n"
            "[web](https://example.com/missing.md)\n[email](mailto:user@example.com)\n"
            "[anchor](#overview)\n",
            encoding="utf-8",
        )

        result = HygieneValidator()._check_dead_links(skill_dir)

        assert result.errors == []

    def test_repeated_dead_targets_are_reported_once(self, tmp_path: Path):
        """Repeated links do not generate duplicate findings without line metadata."""
        skill_dir = tmp_path / "duplicate-links"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "[first](missing.md), [second](./missing.md#part), and [third][same].\n\n[same]: missing.md?view=1\n",
            encoding="utf-8",
        )

        result = HygieneValidator()._check_dead_links(skill_dir)

        assert result.errors == ["Dead link in SKILL.md: missing.md"]
        # A single document given as the target keeps its file name in the message.
        assert HygieneValidator()._check_dead_links(skill_dir / "SKILL.md").errors == result.errors

    def test_valid_relative_links_pass(self, tmp_path: Path):
        """Test that valid relative links pass."""
        skill_dir = tmp_path / "valid-links-skill"
        skill_dir.mkdir()

        # Create the linked file
        docs_dir = skill_dir / "docs"
        docs_dir.mkdir()
        (docs_dir / "README.md").write_text("# Documentation")

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("""---
name: valid-links-skill
description: A skill with valid links
version: 1.0.0
---

# Valid Links Test

See the [documentation](./docs/README.md) for more info.
""")

        validator = HygieneValidator()
        result = validator.validate(skill_dir)

        # Should not report dead links for existing files
        dead_link_errors = [e for e in result.errors if "dead link" in e.lower()]
        assert len(dead_link_errors) == 0

    def test_external_links_ignored(self, tmp_path: Path):
        """Test that external links are not checked."""
        skill_dir = tmp_path / "external-links-skill"
        skill_dir.mkdir()

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("""---
name: external-links-skill
description: A skill with external links
version: 1.0.0
---

# External Links Test

Visit [NVIDIA](https://nvidia.com) for more info.
Check [GitHub](https://github.com/nvidia) for code.
Send [email](mailto:support@nvidia.com) for help.
""")

        validator = HygieneValidator()
        result = validator.validate(skill_dir)

        # Should not report errors for external links
        assert len(result.errors) == 0

    def test_detects_unpinned_dependencies(self, tmp_path: Path):
        """Test detection of unpinned dependencies."""
        skill_dir = tmp_path / "unpinned-deps-skill"
        skill_dir.mkdir()

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("""---
name: unpinned-deps-skill
description: A skill with unpinned dependencies
version: 1.0.0
---

# Unpinned Dependencies Test
""")

        requirements = skill_dir / "requirements.txt"
        requirements.write_text("""
# Pinned
requests==2.28.0
pydantic>=2.0.0

# Unpinned (should warn)
numpy
pandas
""")

        validator = HygieneValidator()
        result = validator.validate(skill_dir)

        # Should warn about unpinned packages
        all_messages = result.errors + result.warnings
        assert any("unpinned" in m.lower() for m in all_messages)

    @pytest.mark.parametrize(
        "requirement",
        [
            'requests; python_version < "3.13"',
            'requests; python_version != "3.12"',
            'requests;python_version<"3.13"',
            'requests ; python_version < "3.13"',
            'requests; sys_platform == "win32"',
            'requests; implementation_name == "cpython@corp"',
            'requests[security]; python_version >= "3.9"',
        ],
    )
    def test_environment_marker_comparisons_do_not_hide_unpinned_requirements(self, tmp_path: Path, requirement: str):
        """Marker operators must not count as package version constraints."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(f"{requirement}\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == [f"requirements.txt:1 - Unpinned: {_pkg(requirement)}"]

    @pytest.mark.parametrize(
        "requirement",
        [
            "requests # owner@example.com",
            "requests[security] # contact @ owner",
            "requests # consider >=2 later",
        ],
    )
    def test_inline_comments_do_not_hide_unpinned_requirements(self, tmp_path: Path, requirement: str):
        """Pip-style inline comments must not affect constraint detection."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(f"{requirement}\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == [f"requirements.txt:1 - Unpinned: {_pkg(requirement)}"]

    @pytest.mark.parametrize(
        "requirement",
        [
            "requests @",
            "requests @ # owner@example.com",
            'requests @ ; python_version < "3.13"',
        ],
    )
    def test_empty_direct_references_are_not_treated_as_pinned(self, tmp_path: Path, requirement: str):
        """A direct-reference separator must be followed by a target."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(f"{requirement}\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == [f"requirements.txt:1 - Unpinned: {_pkg(requirement)}"]

    @pytest.mark.parametrize(
        "requirement",
        [
            'requests>=2; python_version < "3.13"',
            "requests>=2.0,<3.0",
            "requests==2.31.0",
            "requests~=2.31",
            "requests!=2.30.0",
            "requests>=2 # owner@example.com",
            "requests @ https://example.invalid/requests.whl",
            "requests @ https://example.invalid/a;v=1/requests.whl",
            "requests @ https://example.invalid/requests.whl#sha256=abc123",
            "requests @ https://example.invalid/requests.whl # owner@example.com",
            'requests @ https://example.invalid/requests.whl ; python_version < "3.13"',
            "https://example.invalid/requests-2.31.0-py3-none-any.whl",
            "git+https://example.invalid/requests.git",
        ],
    )
    def test_marker_handling_preserves_constrained_and_direct_requirements(self, tmp_path: Path, requirement: str):
        """Version constraints remain accepted, and direct references are treated as pinned."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(f"{requirement}\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == []

    def test_banned_requirement_with_marker_remains_an_error(self, tmp_path: Path):
        """Banned-package errors keep precedence over marker-aware warnings."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text('pycrypto; python_version < "3.13"\n', encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == ["requirements.txt:1 - Banned package: pycrypto"]
        assert result.warnings == []

    def test_detects_banned_packages(self, tmp_path: Path):
        """Test detection of banned/deprecated packages."""
        skill_dir = tmp_path / "banned-deps-skill"
        skill_dir.mkdir()

        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("""---
name: banned-deps-skill
description: A skill with banned dependencies
version: 1.0.0
---

# Banned Dependencies Test
""")

        requirements = skill_dir / "requirements.txt"
        requirements.write_text("""
pycrypto==2.6.1
subprocess32==3.5.4
""")

        validator = HygieneValidator()
        result = validator.validate(skill_dir)

        # Should error on banned packages
        assert any(
            "banned" in e.lower() or "pycrypto" in e.lower() or "subprocess32" in e.lower() for e in result.errors
        )

    def test_no_requirements_is_ok(self, sample_skill_dir: Path):
        """Test that missing requirements.txt is not an error."""
        validator = HygieneValidator()
        result = validator.validate(sample_skill_dir)

        # Should not error if no requirements.txt
        req_errors = [e for e in result.errors if "requirements" in e.lower()]
        assert len(req_errors) == 0


class TestRequirementsSymlinkBoundary:
    def test_requirements_symlink_outside_skill_is_not_read(self, tmp_path: Path):
        outside = tmp_path / "outside"
        outside.mkdir()
        secret = outside / "secret.txt"
        secret.write_text("FAKEKEYLINEabcdef0123456789\nmachine example login bob password hunter2\n")

        skill = tmp_path / "skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Demo skill. Use when demoing.\n---\n# Demo\n")
        (skill / "requirements.txt").symlink_to(secret)

        result = HygieneValidator()._validate_single_skill(skill)

        text = "\n".join([*result.warnings, *result.errors, *(f.message for f in result.findings)])
        assert "FAKEKEYLINE" not in text
        assert "hunter2" not in text
        assert any(f.check_name == "symlink_outside_skill" for f in result.findings)
        assert not any(s.check_name == "dependency_audit" for s in result.success_details)

    def test_requirements_symlink_inside_skill_is_audited(self, tmp_path: Path):
        skill = tmp_path / "skill"
        (skill / "deps").mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: Demo skill. Use when demoing.\n---\n# Demo\n")
        (skill / "deps" / "base.txt").write_text("requests\n")
        (skill / "requirements.txt").symlink_to(skill / "deps" / "base.txt")

        result = HygieneValidator()._audit_dependencies(skill)

        assert result.warnings == ["requirements.txt:1 - Unpinned: requests"]

    def test_unpinned_warning_quotes_only_the_package_name(self, tmp_path: Path):
        skill = tmp_path / "skill"
        skill.mkdir()
        (skill / "requirements.txt").write_text("requests  # some long trailing text that should not be echoed\n")

        result = HygieneValidator()._audit_dependencies(skill)

        assert result.warnings == ["requirements.txt:1 - Unpinned: requests"]


class TestRequirementsAuditEdgeCases:
    def test_utf8_bom_does_not_bypass_requirements_audit(self, tmp_path: Path):
        """A leading UTF-8 BOM must not hide banned or unpinned packages on line 1."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_bytes(b"\xef\xbb\xbfpycrypto==2.6.1\nrequests\n")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == ["requirements.txt:1 - Banned package: pycrypto"]
        assert result.warnings == ["requirements.txt:2 - Unpinned: requests"]

    def test_leading_blank_lines_preserve_accurate_line_numbers(self, tmp_path: Path):
        """Leading blank lines must not shift reported requirement line numbers."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text("\n\nrequests\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == ["requirements.txt:3 - Unpinned: requests"]

    def test_requirements_continuations_keep_pins_and_warning_line_numbers(self, tmp_path: Path):
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(
            "requests \\\n    ==2.32.5\n# Optional runtime tools \\\nidna\n",
            encoding="utf-8",
        )

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == ["requirements.txt:4 - Unpinned: idna"]

    @pytest.mark.parametrize(
        ("text", "line_number"),
        [
            ("requests==2.32.5  # HTTP client \\\npycrypto==2.6.1\n", 2),
            ("requests==2.32.5 \\\npycrypto==2.6.1\n", 2),
            ("pycrypto \\\n    ==2.6.1\n", 1),
            ("# HTTP\x0c# client\npycrypto==2.6.1\n", 2),
        ],
    )
    def test_banned_package_is_found_on_its_physical_line(self, tmp_path: Path, text: str, line_number: int):
        """uv installs a package on the line after a comment that ends in a backslash."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(text, encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == [f"requirements.txt:{line_number} - Banned package: pycrypto"]
        assert result.warnings == []

    @pytest.mark.parametrize("separator", [" ", " \\\n    "])
    @pytest.mark.parametrize("option", ["--hash=sha256:abc123", '--config-settings="editable_mode=strict"'])
    def test_requirement_options_do_not_count_as_a_pin(self, tmp_path: Path, separator: str, option: str):
        """An equals sign in a per-requirement pip option does not constrain the package version."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text(f"idna==3.10{separator}{option}\nrequests{separator}{option}\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        line_number = 2 + separator.count("\n")
        assert result.errors == []
        assert result.warnings == [f"requirements.txt:{line_number} - Unpinned: requests"]

    def test_dotted_package_name_is_not_truncated(self, tmp_path: Path):
        """PEP 508 dotted distribution names must be preserved in diagnostics."""
        requirements = tmp_path / "requirements.txt"
        requirements.write_text("zope.interface\n", encoding="utf-8")

        result = HygieneValidator()._check_requirements_file(requirements)

        assert result.errors == []
        assert result.warnings == ["requirements.txt:1 - Unpinned: zope.interface"]

    @pytest.mark.parametrize("banned_name", ["demo-package", "Demo__Package"])
    def test_banned_package_names_match_equivalent_spellings(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, banned_name: str
    ):
        monkeypatch.setattr(hygiene, "BANNED_PACKAGES", [banned_name])
        requirements = tmp_path / "requirements.txt"
        requirements.write_text("Demo._Package==1\n", encoding="utf-8")

        result = HygieneValidator()._audit_dependencies(tmp_path)

        assert result.errors == ["requirements.txt:1 - Banned package: demo._package"]
