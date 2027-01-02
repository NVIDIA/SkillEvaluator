# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency Security Validator using pip-audit and Safety.

Scans Python dependencies for known CVE vulnerabilities by querying
the PyPI Advisory Database, OSV, and PyUp.io Safety DB.

Each advisory is a structured ``DEPENDENCY`` finding named by its advisory ID
and located at the requirements line, or the ``pyproject.toml``, that pins the
vulnerable version. Its metadata binds the scanned (resolved) version to the
declared exact pin.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import tempfile
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from skillevaluator.constants import EXECUTABLE_SKILL_DIRS
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot
from skillevaluator.utils.tool_runner import Severity, ToolResult, Tools, cvss_to_severity, parse_json_output
from skillevaluator.validators.base import Finding, ValidationResult, ValidatorBase, continue_on_failure_scope

_PIP_AUDIT_COMPLETED_EXIT_CODES = frozenset({0, 1})
_PIP_AUDIT_SEVERITIES = frozenset(severity.value for severity in Severity)
# Name tokens of a requirements file stem (``requirements-dev``) or an optional
# dependency group (``docs``) that mark a non-runtime dependency. Whole tokens
# only, so ``requirements-latest`` stays runtime and ``requirements-docker``
# is not docs.
_DEPENDENCY_ROLE_TOKENS = {
    "dev": "dev",
    "devel": "dev",
    "develop": "dev",
    "development": "dev",
    "devtools": "dev",
    "lint": "dev",
    "linting": "dev",
    "test": "test",
    "tests": "test",
    "testing": "test",
    "testutils": "test",
    "pytest": "test",
    "unittest": "test",
    "doc": "docs",
    "docs": "docs",
    "documentation": "docs",
    "build": "build",
}
# pip's COMMENT_RE as ``join_lines`` matches it: a line that starts with ``#``
# after optional whitespace is a comment, and pip never continues it.
_COMMENT_LINE = re.compile(r"\s*#")
# Safety prints severity as a level word, null without an API key, or a CVSS
# object such as {"cvssv3": {"base_severity": "CRITICAL", "base_score": 9.8}}.
_SAFETY_CVSS_KEYS = (("cvssv3", "cvss_v3"), ("cvssv2", "cvss_v2"))


@dataclass(frozen=True)
class DependencyDeclaration:
    """Where the audited target declared one exact pin.

    Holds the declared package name and version as parsed, never the raw
    declaration text, which may carry markers, pip options or URL credentials.
    """

    name: str
    exact_version: str
    line_number: int | None
    declaration: str
    role: str

    @property
    def declared_constraint(self) -> str:
        """The exact pin as the target spelled it, e.g. ``PyYAML==5.3``."""
        return f"{self.name}=={self.exact_version}"


# Declared pins keyed by (PEP 503 name, version), as pip-audit reports them.
_DeclaredPins = Mapping[tuple[str, Version], DependencyDeclaration]
# An advisory pip-audit reported: (PEP 503 name, version, advisory ID or alias).
_AdvisoryKey = tuple[str, Version | str, str]


def _batch_pins(pins: Collection[str]) -> list[list[str]]:
    """Partition pins so no single pip-audit requirements file repeats a package name."""
    batches: list[list[str]] = []
    batch_counts: dict[str, int] = {}
    for pin in sorted(pins):
        name = canonicalize_name(Requirement(pin).name)
        index = batch_counts.get(name, 0)
        batch_counts[name] = index + 1
        if index == len(batches):
            batches.append([])
        batches[index].append(pin)
    return batches


def requirement_lines(text: str, *, pip_install: bool = False) -> list[tuple[int, str]]:
    """Join backslash continuations into ``(first physical line, text)`` pairs.

    For pip installs, join without inserting a space and strip comments
    after joining. For audit output, preserve comments and the historical
    space between continued lines. In both modes the text is split
    where ``str.splitlines`` splits it, as before. A comment line never
    continues, as in pip's ``join_lines``: ``# note \\`` ends the
    declaration, so the pin on the next line, which ``pip install -r``
    installs, is audited too. The number is the line an editor or SARIF
    viewer shows where the declaration starts: only ``\\n``, ``\\r\\n``
    and ``\\r`` end a line, so a form feed or ``\\u2028`` does not shift
    it, and a pip-compile pin followed by ``--hash`` lines keeps its own
    line.
    """
    lines: list[tuple[int, str]] = []
    pending = ""
    start = line = 1
    for physical in text.splitlines(keepends=True):
        if not pending:
            start = line
        if physical.endswith(("\n", "\r")):
            line += 1
        content = physical.splitlines()[0]
        if _COMMENT_LINE.match(content):
            # Keep a full-line comment separate even after a split token.
            if pip_install:
                content = ""
        elif content.endswith("\\") and (pip_install or physical.endswith("\n")):
            pending += content[:-1] + ("" if pip_install else " ")
            continue
        lines.append((start, pending + content))
        pending = ""
    if pending:
        lines.append((start, pending))
    if pip_install:
        return [(number, re.split(r"(?:^|\s)#", value, maxsplit=1)[0].strip()) for number, value in lines]
    return lines


class DependencySecurityValidator(ValidatorBase):
    """Scan dependencies for CVE vulnerabilities.

    Uses pip-audit (primary) and Safety (secondary) to detect known
    security issues in Python dependencies from requirements.txt,
    and static PEP 621 pyproject.toml declarations. Pyproject coverage is
    limited to directly declared exact versions; transitive packages require
    a separately supplied requirements file.
    """

    def __init__(self, use_safety: bool = True, fail_on_medium: bool = False):
        """Initialize dependency validator.

        Args:
            use_safety: Run Safety check for additional coverage
            fail_on_medium: Treat MEDIUM pip-audit advisories as errors. Safety
                advisories stay supplementary. Each pip-audit finding records
                ``fail_on_medium`` in its metadata, so a policy overlay that
                rebuilds the result keeps this gate.
        """
        self.use_safety = use_safety
        self.fail_on_medium = fail_on_medium

    @property
    def name(self) -> str:
        return "Dependency Vulnerability Audit"

    @property
    def description(self) -> str:
        return "Scan dependencies for CVE vulnerabilities using pip-audit and Safety"

    def validate(self, skill_path: Path) -> ValidationResult:
        """Run dependency audit on skill(s) at path."""
        coverages = []

        def audit_target(target: Path) -> ValidationResult:
            result = self._validate_single_skill(target)
            coverage = result.metadata.get("dependency_coverage")
            if isinstance(coverage, dict):
                relative_target = target.relative_to(skill_path).as_posix()
                coverages.append({"target": relative_target, **coverage})
                result.add_message(
                    f"{relative_target}/pyproject.toml coverage: "
                    f"{len(coverage['requested_pins'])} requested pin(s), "
                    f"{len(coverage['audited_pins'])} audited pin(s); "
                    "direct declarations only, transitive dependencies not audited"
                )
            return result

        # A critical advisory is about one skill's pins, not a configuration
        # error that affects every skill, so a folder run never stops early on it.
        with continue_on_failure_scope(True):
            result = self._validate_folder_or_skill(
                skill_path,
                audit_target,
                action_description="Auditing dependencies for",
            )
        if coverages:
            result.metadata["dependency_coverage"] = coverages
        return result

    def _validate_single_skill(self, skill_path: Path) -> ValidationResult:
        """Audit dependencies for a single skill directory."""
        result = ValidationResult()

        # Find dependency files
        dep_files = self._find_dependency_files(skill_path)
        for folder in dep_files["linked_folders"]:
            result.add_warning(
                f"{folder}/ is a symlink and was not searched for requirements files; use a regular folder instead"
            )
            result.mark_scan_incomplete("pip-audit")
        if not any(dep_files.values()):
            result.add_success(
                check_name="dependency_file_discovery",
                message=(
                    "No requirements*.txt in the skill folder, scripts/ or tools/, and no pyproject.toml - "
                    "vulnerability audit is not applicable"
                ),
            )
            return result

        # Audit requirements.txt files
        for req_file in dep_files["requirements"]:
            result.merge(self._audit_requirements(req_file, skill_path))

        # Audit pyproject.toml
        if dep_files["pyproject"]:
            result.merge(self._audit_pyproject(dep_files["pyproject"]))

        return result

    def _find_dependency_files(self, skill_path: Path) -> dict:
        """Locate dependency files in the skill folder, ``scripts/`` and ``tools/``.

        A linked folder is named, never listed, so no file name behind the link
        reaches a report. A link to a requirements file that is already in the
        list is left out, so its pins are audited once.
        """
        linked_folders = [
            name
            for name in EXECUTABLE_SKILL_DIRS
            if (skill_path / name).is_symlink() or (skill_path / name).is_junction()
        ]
        searched = [skill_path, *(skill_path / name for name in EXECUTABLE_SKILL_DIRS if name not in linked_folders)]
        # Sorted, so findings and SARIF results keep one order on every filesystem.
        candidates = [req_file for directory in searched for req_file in sorted(directory.glob("requirements*.txt"))]
        regular = {os.path.realpath(req_file) for req_file in candidates if not req_file.is_symlink()}
        return {
            "requirements": [
                req_file
                for req_file in candidates
                if not req_file.is_symlink() or os.path.realpath(req_file) not in regular
            ],
            "linked_folders": linked_folders,
            "pyproject": skill_path / "pyproject.toml"
            if (skill_path / "pyproject.toml").exists() or (skill_path / "pyproject.toml").is_symlink()
            else None,
        }

    def _audit_requirements(self, req_file: Path, skill_path: Path) -> ValidationResult:
        """Audit a requirements.txt file and report it by its path inside the skill."""
        result = ValidationResult()
        result.add_message(f"Auditing {req_file.relative_to(skill_path).as_posix()}")

        declared: dict[tuple[str, Version], DependencyDeclaration] = {}
        audit_result = self._run_pip_audit_on_file(req_file, declared=declared, root_dir=skill_path)
        result.merge(audit_result)

        if self.use_safety and not audit_result.is_incomplete and Tools.safety.is_available:
            reported = self._reported_advisories(audit_result)
            result.merge(self._run_safety(req_file, declared, reported=reported, root_dir=skill_path))

        return result

    def _audit_pyproject(self, pyproject: Path) -> ValidationResult:
        """Audit declared pins without installing the target or running build code."""
        result = ValidationResult()
        result.metadata["dependency_coverage"] = {
            "source": "pyproject.toml",
            "scope": "direct declared pins (all optional groups), scanner-platform markers",
            "declarations": None,
            "requested_pins": [],
            "audited_pins": [],
            "transitive_dependencies": "not audited",
        }
        result.add_message(
            "Auditing pyproject.toml: direct declared pins, including optional groups; no transitive audit"
        )

        def incomplete(message: str) -> None:
            result.mark_scan_incomplete("pip-audit")
            result.add_warning(f"pyproject.toml: {message}")

        try:
            with SecureRoot(pyproject.parent) as root:
                raw, _ = root.read_bytes(Path(pyproject.name), 1024 * 1024)
            data = tomllib.loads(raw.decode("utf-8"))
        except (OSError, SecurePathError, UnicodeError, tomllib.TOMLDecodeError, RecursionError):
            incomplete("cannot read a bounded regular TOML file")
            return result

        project = data.get("project")
        if not isinstance(project, dict):
            incomplete("no static PEP 621 project metadata; supply pinned requirements.txt")
            return result
        dynamic = project.get("dynamic", [])
        if not isinstance(dynamic, list) or any(name in dynamic for name in ("dependencies", "optional-dependencies")):
            incomplete("dynamic dependency metadata is unsupported; supply pinned requirements.txt")
        tool = data.get("tool", {})
        if isinstance(tool, dict) and "poetry" in tool:
            incomplete("Poetry dependency metadata is not audited; supply pinned requirements.txt")

        groups = {"dependencies": project.get("dependencies", [])}
        optional = project.get("optional-dependencies", {})
        if not isinstance(optional, dict):
            incomplete("optional-dependencies must be a table of requirement lists")
        else:
            groups.update({f"optional group {name}": values for name, values in optional.items()})
        pins_by_key: dict[tuple[str, Version], str] = {}
        declared: dict[tuple[str, Version], DependencyDeclaration] = {}
        declaration_count = 0
        for group, declarations in groups.items():
            if not isinstance(declarations, list):
                incomplete(f"{group} must be a list")
                continue
            for index, declaration in enumerate(declarations):
                declaration_count += 1
                if declaration_count > 4096:
                    incomplete("dependency declaration limit (4096) exceeded")
                    return result
                # Never include arbitrary declaration text (e.g. URL credentials) in diagnostics.
                label = f"{group}, declaration {index + 1}"
                try:
                    if not isinstance(declaration, str) or "\n" in declaration or "\r" in declaration:
                        raise InvalidRequirement("invalid declaration")
                    requirement = Requirement(declaration)
                except (InvalidRequirement, RecursionError):
                    incomplete(f"{label}: invalid requirement")
                    continue
                if requirement.url:
                    incomplete(f"{label}: URL/path dependencies are unsupported")
                    continue
                if requirement.marker:
                    # Audit every optional group, evaluating `extra` in its group context.
                    extra = group.removeprefix("optional group ") if group.startswith("optional group ") else ""
                    try:
                        # Unevaluable markers raise ValueError subclasses such as UndefinedComparison.
                        marker_matches = requirement.marker.evaluate({"extra": extra})
                    except (KeyError, TypeError, ValueError, RecursionError):
                        incomplete(f"{label}: environment marker cannot be evaluated")
                        continue
                    if not marker_matches:
                        result.add_message(f"pyproject.toml: {label} skipped (marker does not match scanner platform)")
                        continue
                specifiers = list(requirement.specifier)
                if len(specifiers) != 1 or specifiers[0].operator != "==" or "*" in specifiers[0].version:
                    incomplete(f"{label}: an exact version pin is required; supply resolved requirements.txt")
                    continue
                canonical = canonicalize_name(requirement.name)
                with contextlib.suppress(InvalidVersion):
                    parsed_version = Version(specifiers[0].version)
                    pins_by_key.setdefault((canonical, parsed_version), f"{requirement.name}=={specifiers[0].version}")
                    # Runtime dependencies are read first, so a pin an optional group
                    # repeats keeps its runtime role.
                    declared.setdefault(
                        (canonical, parsed_version),
                        DependencyDeclaration(
                            name=requirement.name,
                            exact_version=specifiers[0].version,
                            line_number=None,
                            declaration=label,
                            role=self._role_from_name(group.removeprefix("optional group "))
                            if group.startswith("optional group ")
                            else "runtime",
                        ),
                    )

        result.metadata["dependency_coverage"].update(
            {"declarations": declaration_count, "requested_pins": sorted(pins_by_key.values())}
        )
        if not pins_by_key:
            message = "pyproject.toml: no applicable exact pins to audit"
            if result.is_incomplete:
                result.add_message(message)
            else:
                # Like a target without dependency files, fully parsed static metadata
                # with nothing to audit is completed Tier 1 work, not missing evidence.
                result.add_success(check_name="pyproject_dependency_discovery", message=message)
            return result

        if not Tools.pip_audit.is_available:
            incomplete(f"pip-audit not installed. {Tools.pip_audit.get_install_hint()}")
            return result

        # pip-audit rejects a requirements file that names one package twice, and
        # optional groups may pin different versions of one package. Audit each
        # version of a package in its own batch so neither pin is dropped.
        audited: list[str] = []
        for batch in _batch_pins(pins_by_key.values()):
            with tempfile.TemporaryDirectory(prefix="skillevaluator-dependencies-") as temporary_dir:
                requirements = Path(temporary_dir) / "requirements.txt"
                requirements.write_text("\n".join(batch) + "\n", encoding="utf-8")
                tool_result = Tools.pip_audit.run(
                    [
                        "-r",
                        str(requirements),
                        "--no-deps",
                        "--disable-pip",
                        "--format",
                        "json",
                        "--progress-spinner",
                        "off",
                    ],
                    timeout=180,
                )

            exit_code = tool_result.exit_code
            if (
                tool_result.success is not True
                or tool_result.error_message
                or isinstance(exit_code, bool)
                or not isinstance(exit_code, int)
                or exit_code not in _PIP_AUDIT_COMPLETED_EXIT_CODES
            ):
                incomplete("pip-audit did not complete successfully")
                return result
            try:
                report = self._validated_pip_audit_report(tool_result.stdout)
                if report is None:
                    raise ValueError("invalid inventory")
                dependencies, _skipped = report
                returned_pins = {(canonicalize_name(dep["name"]), Version(dep["version"])) for dep in dependencies}
                expected_pins = {
                    (canonicalize_name(requirement.name), Version(next(iter(requirement.specifier)).version))
                    for pin in batch
                    for requirement in [Requirement(pin)]
                }
                if returned_pins != expected_pins:
                    raise ValueError("incomplete inventory")
                if exit_code == 1 and not any(dep["vulns"] for dep in dependencies):
                    raise ValueError("unexpected finding exit")
            except (KeyError, TypeError, ValueError, RecursionError):
                incomplete("pip-audit returned incomplete or invalid target evidence")
                return result
            batch_result = ValidationResult()
            self._process_pip_audit(
                tool_result.stdout, batch_result, pyproject.name, exit_code=exit_code, declared=declared
            )
            result.merge(batch_result)
            if batch_result.is_incomplete:
                return result
            audited.extend(batch)
            result.metadata["dependency_coverage"]["audited_pins"] = sorted(audited)

        return result

    def _run_pip_audit_on_file(
        self,
        req_file: Path,
        *,
        declared: dict[tuple[str, Version], DependencyDeclaration] | None = None,
        root_dir: Path | None = None,
    ) -> ValidationResult:
        """Audit only explicit pins, without installing packages or running build code.

        Parse the untrusted file ourselves so pip cannot follow includes, URLs,
        local projects, index options, or environment substitutions. Unsupported
        declarations make coverage incomplete; valid pins are still audited.
        Each accepted pin is recorded in ``declared`` (a new mapping when none
        is given), so advisories can name the line that declared the version.
        The file is read and reported by its path below ``root_dir``, its own
        folder by default, so a linked folder on that path is not followed.
        """
        if declared is None:
            declared = {}
        root_dir = root_dir or req_file.parent
        relative = req_file.relative_to(root_dir)
        source = relative.as_posix()
        result = ValidationResult()
        result.add_message(f"{source}: auditing explicit pins only; dependencies are not resolved or installed")
        try:
            with SecureRoot(root_dir) as root:
                raw, _ = root.read_bytes(relative, 1024 * 1024)
            text = raw.decode("utf-8-sig")
        except (OSError, SecurePathError, UnicodeError):
            result.add_warning(f"{source}: cannot read a bounded regular requirements file")
            result.mark_scan_incomplete("pip-audit")
            return result

        pins_by_key: dict[tuple[str, Version], str] = {}
        # Accept pip-compile's hash continuations, but pass only parsed package
        # names and versions to the scanner. Never forward arbitrary pip syntax.
        declarations = requirement_lines(text)
        if len(declarations) > 4096:
            result.add_warning(f"{source}: dependency declaration limit (4096) exceeded")
            result.mark_scan_incomplete("pip-audit")
            return result
        role = self._role_from_name(req_file.stem)
        for index, declaration in declarations:
            declaration = re.split(r"\s+#", declaration, maxsplit=1)[0].strip()
            if not declaration or declaration.startswith("#"):
                continue
            declaration = re.sub(r"\s+--hash=sha(?:256|384|512):[0-9a-fA-F]+(?=\s|$)", "", declaration)
            try:
                requirement = Requirement(declaration)
                specifiers = list(requirement.specifier)
                if (
                    requirement.url
                    or len(specifiers) != 1
                    or specifiers[0].operator != "=="
                    or "*" in specifiers[0].version
                ):
                    raise InvalidRequirement("unsupported requirement")
                if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
                    result.add_message(f"{source}: line {index} skipped (marker does not match scanner platform)")
                    continue
                name, version = canonicalize_name(requirement.name), Version(specifiers[0].version)
                pins_by_key.setdefault((name, version), f"{name}=={version}")
                declared.setdefault(
                    (name, version),
                    DependencyDeclaration(
                        name=requirement.name,
                        exact_version=specifiers[0].version,
                        line_number=index,
                        declaration=f"line {index}",
                        role=role,
                    ),
                )
            except (InvalidRequirement, KeyError, TypeError, ValueError, RecursionError):
                # Do not leak URL credentials or arbitrary source text in diagnostics.
                result.add_warning(
                    f"{source}: line {index} requires an exact package version; "
                    "URLs, local paths, includes and pip options are not audited"
                )
                result.mark_scan_incomplete("pip-audit")
        if not pins_by_key:
            if not result.is_incomplete:
                result.add_success(check_name="pip_audit", message=f"{source}: no applicable pins to audit")
            return result
        if not Tools.pip_audit.is_available:
            result.add_warning(f"pip-audit not installed. {Tools.pip_audit.get_install_hint()}")
            result.mark_scan_incomplete("pip-audit")
            return result

        # pip-audit rejects a requirements file that names one package twice, so
        # audit distinct versions of the same package in separate batches.
        unaccounted = False
        for batch in _batch_pins(pins_by_key.values()):
            with tempfile.TemporaryDirectory(prefix="skillevaluator-requirements-") as temporary:
                sanitized = Path(temporary) / "requirements.txt"
                sanitized.write_text("\n".join(batch) + "\n", encoding="utf-8")
                tool_result = Tools.pip_audit.run(
                    [
                        "-r",
                        str(sanitized),
                        "--no-deps",
                        "--disable-pip",
                        "--format",
                        "json",
                        "--progress-spinner",
                        "off",
                    ],
                    timeout=180,
                )
            self._process_pip_audit_result(tool_result, result, source, declared=declared)
            inventory = self._validated_pip_audit_report(tool_result.stdout)
            try:
                returned = (
                    {(canonicalize_name(dep["name"]), Version(dep["version"])) for dep in inventory[0]}
                    if inventory is not None
                    else set()
                )
            except (ValueError, TypeError):
                inventory = None
                returned = set()
            expected = {
                (canonicalize_name(Requirement(pin).name), Version(next(iter(Requirement(pin).specifier)).version))
                for pin in batch
            }
            skipped = inventory[1] if inventory is not None else []
            missing = expected - returned
            missing_names = {name for name, _ in missing}
            accounted_for = (
                returned <= expected
                and len(missing) == len(missing_names) == len(skipped)
                and missing_names == set(skipped)
            )
            if not accounted_for:
                unaccounted = True
                result.add_warning(f"{source}: pip-audit did not return evidence for every requested pin")
                result.mark_scan_incomplete("pip-audit")
        if unaccounted:
            result.success_details = [detail for detail in result.success_details if detail.check_name != "pip_audit"]

        return result

    def _process_pip_audit_result(
        self,
        tool_result: ToolResult,
        result: ValidationResult,
        source: str,
        *,
        declared: _DeclaredPins | None = None,
    ) -> None:
        """Accept a pip-audit run only when its process state can be trusted."""
        if tool_result.success is not True or tool_result.error_message:
            detail = tool_result.error_message or "pip-audit did not complete"
            result.add_warning(f"{source}: {detail}")
            result.mark_scan_incomplete("pip-audit")
            return

        exit_code = tool_result.exit_code
        if (
            isinstance(exit_code, bool)
            or not isinstance(exit_code, int)
            or exit_code not in _PIP_AUDIT_COMPLETED_EXIT_CODES
        ):
            result.add_warning(f"{source}: pip-audit exited with unexpected code {exit_code}; scan did not complete")
            result.mark_scan_incomplete("pip-audit")
            return

        self._process_pip_audit(tool_result.stdout, result, source, exit_code=exit_code, declared=declared)

    def _process_pip_audit(
        self,
        output: str,
        result: ValidationResult,
        source: str,
        *,
        exit_code: int,
        declared: _DeclaredPins | None = None,
    ) -> None:
        """Parse a completed pip-audit process and report trustworthy evidence."""
        report = self._validated_pip_audit_report(output)
        if report is None:
            result.add_warning(f"{source}: pip-audit returned a malformed JSON report; scan did not complete")
            result.mark_scan_incomplete("pip-audit")
            return
        # Only a report that could be read shows that pip-audit ran.
        result.record_scanner("pip-audit", Tools.pip_audit.version)

        dependencies, skipped = report

        vuln_count = 0
        for dep in dependencies:
            pkg_name = dep["name"]
            pkg_version = dep["version"]

            for vuln in dep["vulns"]:
                vuln_count += 1
                self._report_vulnerability(
                    result,
                    source=source,
                    pkg_name=pkg_name,
                    pkg_version=pkg_version,
                    vuln_id=vuln["id"],
                    fix_versions=vuln["fix_versions"],
                    aliases=[alias for alias in vuln.get("aliases", []) if isinstance(alias, str)],
                    severity=self._get_vuln_severity(vuln),
                    declared=declared,
                )

        expected_exit_code = 1 if vuln_count else 0
        if exit_code != expected_exit_code:
            result.add_warning(
                f"{source}: pip-audit exit code {exit_code} contradicts its JSON report; scan did not complete"
            )
            result.mark_scan_incomplete("pip-audit")
            return

        if skipped:
            result.add_warning(
                f"{source}: pip-audit skipped {len(skipped)} dependency(ies); scan coverage is incomplete"
            )
            result.mark_scan_incomplete("pip-audit", reported=True)
            return

        status = f"Found {vuln_count} vulnerability(ies)" if vuln_count else "No vulnerabilities found"
        result.add_success(
            check_name="pip_audit",
            message=f"{source}: {status} (pip-audit)",
            source=source,
            vulnerability_count=vuln_count,
        )

    @staticmethod
    def _validated_pip_audit_report(output: str) -> tuple[list[dict], list[str]] | None:
        """Return resolved dependencies and skipped names for canonical pip-audit JSON."""
        try:
            data = parse_json_output(output)
        except (RecursionError, ValueError):
            return None
        if not isinstance(data, dict):
            return None

        dependencies = data.get("dependencies")
        if not isinstance(dependencies, list):
            return None
        if "fixes" in data and not isinstance(data["fixes"], list):
            return None

        resolved: list[dict] = []
        skipped: list[str] = []
        for dependency in dependencies:
            if not isinstance(dependency, dict):
                return None

            name = dependency.get("name")
            if not isinstance(name, str) or not name.strip():
                return None

            if "skip_reason" in dependency:
                skip_reason = dependency["skip_reason"]
                if not isinstance(skip_reason, str) or not skip_reason.strip():
                    return None
                skipped.append(canonicalize_name(name))
                continue

            version = dependency.get("version")
            vulnerabilities = dependency.get("vulns")
            if not isinstance(version, str) or not version.strip() or not isinstance(vulnerabilities, list):
                return None

            for vulnerability in vulnerabilities:
                if not DependencySecurityValidator._valid_pip_audit_vulnerability(vulnerability):
                    return None
            resolved.append(dependency)

        return resolved, skipped

    @staticmethod
    def _valid_pip_audit_vulnerability(vulnerability: object) -> bool:
        """Validate fields consumed from one pip-audit vulnerability entry."""
        if not isinstance(vulnerability, dict):
            return False

        vuln_id = vulnerability.get("id")
        fix_versions = vulnerability.get("fix_versions")
        if not isinstance(vuln_id, str) or not vuln_id.strip() or not isinstance(fix_versions, list):
            return False
        if any(not isinstance(version, str) or not version.strip() for version in fix_versions):
            return False

        severity = vulnerability.get("severity")
        if severity is not None and (
            not isinstance(severity, str) or severity.strip().casefold() not in _PIP_AUDIT_SEVERITIES
        ):
            return False
        aliases = vulnerability.get("aliases", [])
        if not isinstance(aliases, list):
            return False
        for alias in aliases:
            if isinstance(alias, str):
                if not alias.strip():
                    return False
                continue
            if not isinstance(alias, dict):
                return False
            cvss = alias.get("cvss")
            score = cvss.get("score") if isinstance(cvss, dict) else None
            if (
                isinstance(score, bool)
                or not isinstance(score, int | float)
                or (isinstance(score, float) and not math.isfinite(score))
                or not 0.0 <= score <= 10.0
            ):
                return False

        description = vulnerability.get("description")
        return description is None or isinstance(description, str)

    def _run_safety(
        self,
        req_file: Path,
        declared: _DeclaredPins | None = None,
        *,
        reported: Collection[_AdvisoryKey] = (),
        root_dir: Path | None = None,
    ) -> ValidationResult:
        """Run Safety check for supplementary coverage."""
        result = ValidationResult()

        tool_result = Tools.safety.run(
            ["check", "-r", str(req_file), "--output", "json"],
            timeout=60,
        )

        # Safety errors are non-critical (pip-audit is primary)
        if tool_result.success:
            source = req_file.relative_to(root_dir or req_file.parent).as_posix()
            self._process_safety(tool_result.stdout, result, source, declared=declared, reported=reported)

        return result

    @classmethod
    def _reported_advisories(cls, result: ValidationResult) -> set[_AdvisoryKey]:
        """Return ``(package, version, ID or alias)`` keys of the pip-audit advisories in ``result``."""
        reported: set[_AdvisoryKey] = set()
        for finding in result.findings:
            metadata = finding.metadata
            if finding.category != "DEPENDENCY" or metadata.get("advisory_source") != "pip-audit":
                continue
            package = cls._advisory_package_key(metadata.get("package_name"), metadata.get("resolved_version"))
            if package is not None:
                aliases = metadata.get("aliases")
                identifiers = [metadata.get("advisory_id"), *(aliases if isinstance(aliases, list) else [])]
                reported.update((*package, item) for item in identifiers if isinstance(item, str))
        return reported

    @staticmethod
    def _advisory_package_key(name: object, version: object) -> tuple[str, Version | str] | None:
        """Return a PEP 503 name and parsed version, so both scanners' spellings compare equal."""
        if not isinstance(name, str) or not isinstance(version, str):
            return None
        try:
            return canonicalize_name(name), Version(version)
        except InvalidVersion:
            return canonicalize_name(name), version

    def _process_safety(
        self,
        output: str,
        result: ValidationResult,
        source: str = "requirements.txt",
        *,
        declared: _DeclaredPins | None = None,
        reported: Collection[_AdvisoryKey] = (),
    ) -> None:
        """Parse Safety output and report additional findings.

        ``reported`` holds the pip-audit advisories of the same file as
        ``(package, version, ID or alias)`` keys. A Safety advisory whose ID or
        CVE pip-audit already reported for that package version is not repeated.
        """
        try:
            data = parse_json_output(output)
        except (RecursionError, ValueError):
            return

        # Safety reports a {"vulnerabilities": [...]} object; older releases a bare list.
        vulnerabilities = data.get("vulnerabilities") if isinstance(data, dict) else data
        if not isinstance(vulnerabilities, list):
            return

        for vuln in vulnerabilities:
            if not isinstance(vuln, dict):
                continue

            pkg_name = self._text_field(vuln, "package_name", "name") or "unknown"
            severity = self._safety_severity(vuln.get("severity"))

            vuln_id = self._identifier_field(vuln, "vulnerability_id", "id") or "Unknown"
            # Safety database IDs are bare numbers; name the source in the check.
            advisory_id = f"SAFETY-{vuln_id}" if vuln_id.isdigit() else vuln_id
            advisory = (self._text_field(vuln, "advisory") or "")[:100]
            pkg_version = self._text_field(vuln, "analyzed_version")
            declaration = self._declared_pin(declared, pkg_name, pkg_version)
            if pkg_version is None and declaration is not None:
                pkg_version = declaration.exact_version
            fix_versions = self._text_list_field(
                vuln, "fixed_versions", "closest_versions_without_known_vulnerabilities"
            )
            aliases = self._text_list_field(vuln, "aliases")
            cve = self._text_field(vuln, "CVE", "cve")
            if cve and cve != advisory_id and cve not in aliases:
                aliases.append(cve)
            package = self._advisory_package_key(pkg_name, pkg_version)
            if package is not None and any((*package, item) in reported for item in (vuln_id, advisory_id, *aliases)):
                # pip-audit is the primary scanner; one vulnerability is one finding.
                continue
            affected_range = self._text_field(vuln, "affected_range", "specifier", "vulnerable_spec") or ", ".join(
                self._text_list_field(vuln, "vulnerable_spec")
            )

            # Safety findings are supplementary: fail_on_medium does not apply.
            result.add_finding(
                Finding(
                    category="DEPENDENCY",
                    severity=severity,
                    check_name=advisory_id,
                    message=f"{pkg_name}: {advisory_id} - {advisory}" if advisory else f"{pkg_name}: {advisory_id}",
                    file_path=source,
                    line_number=declaration.line_number if declaration else None,
                    suggestion=self._upgrade_suggestion(pkg_name, fix_versions),
                    metadata=self._advisory_metadata(
                        pkg_name=pkg_name,
                        pkg_version=pkg_version,
                        advisory_id=advisory_id,
                        advisory_source="Safety",
                        affected_range=affected_range or None,
                        fix_versions=fix_versions,
                        aliases=aliases,
                        declaration=declaration,
                        source=source,
                    ),
                ),
                fail_on_medium=False,
            )

    def _report_vulnerability(
        self,
        result: ValidationResult,
        *,
        source: str,
        pkg_name: str,
        pkg_version: str,
        vuln_id: str,
        fix_versions: list[str],
        aliases: list[str],
        severity: Severity,
        declared: _DeclaredPins | None = None,
    ) -> None:
        """Report one pip-audit advisory as a ``DEPENDENCY`` finding at its declaration.

        ``declared`` is ``None`` only for a caller that audited pins it collected
        itself and builds its own findings from the tagged ``CVE`` message.
        """
        fix_hint = f" -> upgrade to {fix_versions[0]}" if fix_versions else ""
        message = f"{pkg_name}=={pkg_version}: {vuln_id}{fix_hint}"
        if declared is None:
            result.add_finding(tag="CVE", severity=severity, message=message, fail_on_medium=self.fail_on_medium)
            return

        declaration = self._declared_pin(declared, pkg_name, pkg_version)
        metadata = self._advisory_metadata(
            pkg_name=pkg_name,
            pkg_version=pkg_version,
            advisory_id=vuln_id,
            advisory_source="pip-audit",
            # pip-audit JSON names fixed versions, not the affected range.
            affected_range=None,
            fix_versions=fix_versions,
            aliases=aliases,
            declaration=declaration,
            source=source,
        )
        if self.fail_on_medium:
            # Recorded on the finding, so a policy overlay that rebuilds the
            # result (recalculate_from_findings) still fails a medium advisory.
            metadata["fail_on_medium"] = True
        result.add_finding(
            Finding(
                category="DEPENDENCY",
                severity=severity,
                check_name=vuln_id,
                message=message,
                file_path=source,
                line_number=declaration.line_number if declaration else None,
                suggestion=self._upgrade_suggestion(pkg_name, fix_versions),
                metadata=metadata,
            ),
            fail_on_medium=self.fail_on_medium,
        )

    def _advisory_metadata(
        self,
        *,
        pkg_name: str,
        pkg_version: str | None,
        advisory_id: str,
        advisory_source: str,
        affected_range: str | None,
        fix_versions: list[str],
        aliases: list[str],
        declaration: DependencyDeclaration | None,
        source: str,
    ) -> dict:
        """Bind an advisory to the scanned version and the exact pin that declared it."""
        return {
            "package_name": pkg_name,
            "resolved_version": pkg_version,
            "declared_constraint": declaration.declared_constraint if declaration else None,
            "declaration": declaration.declaration if declaration else None,
            # Only exact pins are audited, so a bound advisory applies to the
            # version the target declares, not to one pip resolved at scan time.
            # Safety reads the raw file, so it can report a version no audited
            # pin declares, such as a pin skipped for its platform marker.
            "resolution_status": "resolved" if declaration else "unbound",
            "dependency_role": declaration.role if declaration else self._role_from_name(Path(source).stem),
            # pip-audit runs with --no-deps, so every audited package is a pin
            # the file declares directly.
            "dependency_relationship": "direct" if declaration else None,
            "advisory_id": advisory_id,
            "advisory_source": advisory_source,
            "affected_range": affected_range,
            "fixed_versions": list(fix_versions),
            "aliases": list(aliases),
        }

    @staticmethod
    def _declared_pin(declared: _DeclaredPins | None, name: str, version: str | None) -> DependencyDeclaration | None:
        """Return the declaration of a scanned package version, matching PEP 503 names."""
        if not declared:
            return None
        canonical = canonicalize_name(name)
        if version is None:
            # Without a scanned version, bind only a package pinned once.
            matches = [item for (key, _version), item in declared.items() if key == canonical]
            return matches[0] if len(matches) == 1 else None
        try:
            return declared.get((canonical, Version(version)))
        except InvalidVersion:
            return None

    @staticmethod
    def _upgrade_suggestion(pkg_name: str, fix_versions: list[str]) -> str:
        if fix_versions:
            listed = ", ".join(fix_versions[:3]) + (", ..." if len(fix_versions) > 3 else "")
            return f"Upgrade {pkg_name} to a fixed version ({listed}) and update the pin."
        return f"No fixed version of {pkg_name} is listed; review the advisory before shipping this dependency."

    @staticmethod
    def _role_from_name(name: str) -> str:
        """Classify a requirements file stem or optional group name as runtime, dev, test, docs or build."""
        for token in name.casefold().replace("_", "-").replace(".", "-").split("-"):
            if token in _DEPENDENCY_ROLE_TOKENS:
                return _DEPENDENCY_ROLE_TOKENS[token]
        return "runtime"

    @staticmethod
    def _safety_severity(value: object) -> Severity:
        """Return Safety's severity: a level word, else its CVSS object, else medium.

        Safety prints null without an API key and, with one, an object such as
        ``{"cvssv3": {"base_severity": "CRITICAL", "base_score": 9.8}}``. The
        CVSS v3 level wins, then the v3 score, then the v2 score and level.
        """
        if isinstance(value, str):
            level = value.strip().casefold()
            return Severity(level) if level in Severity else Severity.MEDIUM
        if not isinstance(value, dict):
            return Severity.MEDIUM
        v3, v2 = (
            next((value[key] for key in keys if isinstance(value.get(key), dict)), {}) for keys in _SAFETY_CVSS_KEYS
        )
        level = v3.get("base_severity")
        if isinstance(level, str) and level.strip().casefold() in Severity:
            return Severity(level.strip().casefold())
        for block in (v3, v2):
            score = block.get("base_score")
            # The range check alone rejects NaN, infinity and huge JSON integers;
            # math.isfinite would raise OverflowError on an integer past float range.
            if not isinstance(score, bool) and isinstance(score, int | float) and 0.0 <= score <= 10.0:
                return cvss_to_severity(score)
        level = v2.get("base_severity")
        if isinstance(level, str) and level.strip().casefold() in Severity:
            return Severity(level.strip().casefold())
        return Severity.MEDIUM

    @staticmethod
    def _identifier_field(data: dict, *keys: str) -> str | None:
        """Return the first non-empty string or integer ID among ``keys``, as text."""
        for key in keys:
            value = data.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return str(value)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _text_field(data: dict, *keys: str) -> str | None:
        """Return the first non-empty string value among ``keys``."""
        for key in keys:
            value = data.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _text_list_field(data: dict, *keys: str) -> list[str]:
        """Return the first non-empty list of strings among ``keys``."""
        for key in keys:
            value = data.get(key)
            if isinstance(value, list):
                items = [item.strip() for item in value if isinstance(item, str) and item.strip()]
                if items:
                    return items
        return []

    def _get_vuln_severity(self, vuln: dict) -> Severity:
        """Extract severity from vulnerability data."""
        # Explicit severity field (the report validator allows null)
        if isinstance(vuln.get("severity"), str):
            sev = vuln["severity"].strip().casefold()
            try:
                return Severity(sev)
            except ValueError:
                pass

        # CVSS score from aliases
        for alias in vuln.get("aliases", []):
            if isinstance(alias, dict) and "cvss" in alias:
                score = alias.get("cvss", {}).get("score", 0)
                return cvss_to_severity(score)

        # Default based on ID prefix (PYSEC/GHSA are usually important)
        vuln_id = vuln.get("id", "")
        if vuln_id.startswith(("PYSEC", "GHSA")):
            return Severity.HIGH

        return Severity.MEDIUM
