# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Code Integrity and Hygiene Validator.

Validates code hygiene: dead links, dependency auditing, test-file discovery.
"""

import re
from fnmatch import fnmatchcase
from pathlib import Path

from skillevaluator.constants import BANNED_PACKAGES
from skillevaluator.logging_config import get_logger
from skillevaluator.validators.base import (
    Finding,
    Severity,
    ValidationResult,
    ValidatorBase,
    iter_outside_symlinks,
    iter_scannable_files,
    path_resolves_inside,
)
from skillevaluator.validators.dependencies import requirement_lines
from skillevaluator.validators.markdown import markdown_link_targets, normalized_local_destination

logger = get_logger(__name__)

_TEST_FILE_PATTERNS = ("test_*.py", "*_test.py")
_CLAUDE_PLUGIN_ROOT = "${CLAUDE_PLUGIN_ROOT}"
_CLAUDE_SKILL_DIR = "${CLAUDE_SKILL_DIR}"


def _link_display(value: str) -> str:
    """Keep untrusted link diagnostics bounded and on one physical line."""
    escaped = ascii(value[:160])[1:-1]
    return escaped[:160] + ("..." if len(value) > 160 or len(escaped) > 160 else "")


class HygieneValidator(ValidatorBase):
    """Validates code integrity: dead links, dependencies, and test-file presence."""

    @property
    def name(self) -> str:
        return "Code Integrity & Hygiene"

    @property
    def description(self) -> str:
        return "Validate dead links, dependencies, and static Python test-file discovery"

    def validate(self, skill_path: Path) -> ValidationResult:
        """Run hygiene checks on skill(s) at path."""
        return self._validate_folder_or_skill(
            skill_path,
            self._validate_single_skill,
            action_description="Checking code integrity for",
        )

    def _validate_single_skill(self, skill_path: Path) -> ValidationResult:
        """Run all hygiene checks on a single skill directory."""
        result = ValidationResult()
        result.merge(self._check_symlink_boundaries(skill_path))
        result.merge(self._check_dead_links(skill_path))
        result.merge(self._audit_dependencies(skill_path))
        result.merge(self._check_test_presence(skill_path))
        return result

    def _check_symlink_boundaries(self, skill_path: Path) -> ValidationResult:
        """Report symlinks that leave the skill directory.

        Tier 1 file walkers skip a symlink whose target resolves outside the
        skill (or is missing), so nothing outside the skill is read or quoted
        in reports. This check names each skipped link by its path inside the
        skill, never by its target, so authors know the content was not scanned.
        """
        result = ValidationResult()
        outside_links = iter_outside_symlinks(skill_path)
        if not outside_links:
            result.add_success(
                check_name="symlink_boundaries",
                message="No symlinks point outside the skill directory",
            )
            return result

        for link in outside_links:
            # file_path keeps the exact path because reporters resolve it on disk;
            # only the message text is escaped and truncated.
            relative = link.relative_to(skill_path).as_posix()
            result.add_finding(
                Finding(
                    category="HYGIENE",
                    severity=Severity.LOW,
                    check_name="symlink_outside_skill",
                    message=(
                        f"Symlink {_link_display(relative)} points outside the skill "
                        "(or to a missing target) and was not scanned"
                    ),
                    file_path=relative,
                    suggestion="Copy the content into the skill instead of symlinking it so Tier 1 checks can scan it",
                    metadata={"symlink_count": len(outside_links)},
                )
            )
        return result

    def _check_dead_links(self, skill_path: Path, *, plugin_root: Path | None = None) -> ValidationResult:
        """Verify all relative markdown links point to existing files.

        Markdown files under Tier 1 artifact directories (``evals/``,
        ``results/``, ``versions/`` and dot-prefixed variants) are skipped
        via :func:`iter_scannable_files` so that snapshot copies of the
        live skill do not produce duplicate dead-link reports.
        """
        from skillevaluator.plugin_paths import PluginRootReader, normalize_declared_path

        result = ValidationResult()
        md_files = iter_scannable_files(skill_path, {".md"})

        if not md_files:
            result.add_success(
                check_name="dead_links",
                message="No markdown files found to check for links",
            )
            return result

        result.summary.files_scanned += len(md_files)
        result.add_success(
            check_name="dead_links_scan",
            message=f"Checking {len(md_files)} markdown files for dead links",
            file_count=len(md_files),
        )
        root_reader = PluginRootReader(plugin_root) if plugin_root is not None else None
        for md_file in md_files:
            try:
                content = md_file.read_text(encoding="utf-8")
            except Exception as e:
                result.add_warning(f"Could not read {md_file}: {e}")
                continue

            seen_targets: set[tuple[str, bool, bool]] = set()
            seen_invalid: set[str] = set()
            for link_href in markdown_link_targets(content, include_images=True):
                try:
                    local_path, rooted = normalized_local_destination(
                        link_href,
                        allow_directory=True,
                        reject_anchors=True,
                        root_prefix=_CLAUDE_PLUGIN_ROOT if plugin_root is not None else None,
                    )
                    skill_rel, skill_rooted = normalized_local_destination(
                        link_href, allow_directory=True, reject_anchors=True, root_prefix=_CLAUDE_SKILL_DIR
                    )
                except ValueError:
                    if link_href in seen_invalid:
                        continue
                    seen_invalid.add(link_href)
                    self._record_link_error(
                        result, md_file, link_href, skill_path, plugin_root, invalid="absolute or drive-relative path"
                    )
                    continue
                if local_path is None or (local_path, rooted, skill_rooted) in seen_targets:
                    continue
                seen_targets.add((local_path, rooted, skill_rooted))
                if skill_rooted:
                    # ${CLAUDE_SKILL_DIR} is the folder of the skill that holds the document.
                    if skill_rel is None or skill_rel.startswith(("/", "../")) or skill_rel == "..":
                        self._record_link_error(
                            result,
                            md_file,
                            link_href,
                            skill_path,
                            plugin_root,
                            invalid="unsafe path relative to the skill folder",
                        )
                        continue
                    try:
                        # The deepest folder with a manifest wins; the scan scope is the fallback.
                        scope = skill_path if skill_path.is_dir() else skill_path.parent
                        folder = next((f for f in md_file.parents if f == scope or self._is_skill_directory(f)), scope)
                        target = folder / skill_rel
                        found = target.exists() and path_resolves_inside(target, folder)
                    except (OSError, ValueError):
                        found = False
                    if not found:
                        self._record_link_error(result, md_file, link_href, skill_path, plugin_root)
                    continue
                try:
                    if rooted and root_reader is not None:
                        # The marker already anchors the path. Preserve literal names such as ~overview.md.
                        target = normalize_declared_path(f"./{local_path}", ())
                        if target.rel is None:
                            self._record_link_error(
                                result,
                                md_file,
                                link_href,
                                skill_path,
                                plugin_root,
                                invalid="unsafe path relative to the plugin root",
                            )
                            continue
                        exists = root_reader.kind(target.rel) in {"file", "dir"}
                    else:
                        exists = (md_file.parent / local_path).exists()
                except (OSError, ValueError):
                    exists = False
                if not exists:
                    self._record_link_error(result, md_file, link_href, skill_path, plugin_root)

        if not result.errors:
            result.add_success(
                check_name="dead_links",
                message=f"All relative links valid in {len(md_files)} markdown file(s)",
                files_checked=len(md_files),
            )

        return result

    @staticmethod
    def _record_link_error(
        result: ValidationResult,
        document: Path,
        href: str,
        skill_path: Path,
        plugin_root: Path | None,
        *,
        invalid: str = "",
    ) -> None:
        label = "Invalid local link" if invalid else "Dead link"
        target = _link_display(href) + (f" ({invalid})" if invalid else "")
        if plugin_root is None:
            # A gate failure, unlike a plain error, stays when a policy rebuilds the result. The path
            # keeps two documents with the same name apart, since fail_gate drops a repeated message.
            # A single document given as the target is its own skill_path, so it keeps its file name.
            relative = document.relative_to(skill_path).as_posix()
            where = _link_display(document.name if relative == "." else relative)
            result.fail_gate(f"{label} in {where}: {target}")
            return
        result.add_structured_finding(
            Finding(
                category="HYGIENE",
                severity=Severity.MEDIUM,
                check_name="invalid_local_link" if invalid else "dead_link",
                message=f"{label}: {target}",
                file_path=document.relative_to(plugin_root).as_posix(),
                metadata={"fail_on_medium": True, "severity_locked": True},
            )
        )

    def _audit_dependencies(self, skill_path: Path) -> ValidationResult:
        """Check for unpinned or banned packages in dependency files."""
        result = ValidationResult()
        found_any = False

        for req_name in ("requirements.txt", "requirements-dev.txt"):
            req_file = skill_path / req_name
            if not req_file.exists():
                continue
            if req_file.is_symlink() and not path_resolves_inside(req_file, skill_path):
                # Reported by _check_symlink_boundaries; never read or quote
                # a file that lives outside the skill.
                continue
            found_any = True
            result.merge(self._check_requirements_file(req_file))

        pyproject = skill_path / "pyproject.toml"
        if pyproject.exists():
            found_any = True
            result.add_success(
                check_name="pyproject_toml",
                message="Found pyproject.toml - dependencies managed by uv/pip",
            )

        if not found_any:
            result.add_success(
                check_name="dependencies",
                message="No dependency files found (requirements.txt, pyproject.toml)",
            )

        return result

    def _check_requirements_file(self, req_file: Path) -> ValidationResult:
        """Audit a single requirements.txt for banned/unpinned packages."""
        result = ValidationResult()

        try:
            text = req_file.read_text(encoding="utf-8-sig")
        except Exception as e:
            result.add_warning(f"Could not read {req_file}: {e}")
            return result

        result.add_success(
            check_name="dependency_audit",
            message=f"Auditing {req_file.name}",
        )
        pkg_pattern = re.compile(r"^([a-zA-Z0-9][a-zA-Z0-9._-]*)")
        # A bare archive or VCS URL is a direct reference without a package name.
        bare_url_pattern = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
        banned_normalized = {re.sub(r"[-_.]+", "-", p.lower()) for p in BANNED_PACKAGES}

        # Each physical line counts for a banned package: pip drops the line after
        # an inline comment that ends in a backslash, but uv installs it. Lines are
        # numbered as in requirement_lines, so a form feed does not shift them.
        next_line = 1
        for physical in text.splitlines(keepends=True):
            line_num = next_line
            next_line += physical.endswith(("\n", "\r"))
            line = physical.strip()
            match = pkg_pattern.match(line)
            if not match or bare_url_pattern.match(line):
                continue

            pkg_name = match.group(1).lower()
            if re.sub(r"[-_.]+", "-", pkg_name) in banned_normalized:
                result.fail_gate(f"{req_file.name}:{line_num} - Banned package: {pkg_name}")

        for line_num, line in requirement_lines(text):
            line = line.strip()
            if not line or line.startswith(("#", "-")):
                continue

            match = pkg_pattern.match(line)
            if not match or bare_url_pattern.match(line):
                continue

            pkg_name = match.group(1).lower()
            pkg_normalized = re.sub(r"[-_.]+", "-", pkg_name)
            # Pip strips inline comments introduced by whitespace before it
            # parses a requirement. Remove them here as well so an "@" in a
            # comment cannot be mistaken for a direct-reference separator;
            # URL fragments remain intact because their "#" is not preceded
            # by whitespace.
            logical_line = re.split(r"\s+#", line, maxsplit=1)[0]

            # Marker comparisons do not constrain the package version. Detect
            # direct references before the marker so an "@" inside a marker
            # value cannot hide an otherwise unpinned requirement. As in pip,
            # options such as ``--hash=sha256:...`` start at the first token
            # with a leading "-" and do not constrain the version either.
            requirement_part = re.split(r"\s+-", logical_line.partition(";")[0], maxsplit=1)[0]
            _, direct_reference_separator, direct_reference_target = requirement_part.partition("@")
            is_direct_reference = bool(direct_reference_separator and direct_reference_target.strip())

            if is_direct_reference or pkg_normalized in banned_normalized:
                continue
            if not re.search(r"[=<>!]", requirement_part):
                result.add_warning(f"{req_file.name}:{line_num} - Unpinned: {pkg_name}")

        if not result.errors and not result.warnings:
            result.add_success(
                check_name="dependency_audit",
                message=f"{req_file.name} passed dependency audit",
            )

        return result

    def _check_test_presence(self, skill_path: Path) -> ValidationResult:
        """Discover conventional Python test filenames without reading or executing them."""
        result = ValidationResult()
        try:
            skill_root = skill_path.resolve(strict=True)
        except OSError:
            skill_root = skill_path.resolve()

        test_files: list[Path] = []
        for candidate in iter_scannable_files(skill_path, {".py"}):
            if candidate.is_symlink():
                continue
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue
            if not resolved.is_file() or not resolved.is_relative_to(skill_root):
                continue
            if any(fnmatchcase(candidate.name, pattern) for pattern in _TEST_FILE_PATTERNS):
                test_files.append(candidate)

        result.summary.files_scanned += len(test_files)
        metadata = {
            "test_count": len(test_files),
            "execution_performed": False,
            "coverage_measured": False,
            "patterns": list(_TEST_FILE_PATTERNS),
        }
        if test_files:
            message = (
                f"Found {len(test_files)} standard Python test-file candidate(s); "
                "target tests were not executed and coverage was not measured"
            )
        else:
            message = (
                "No standard Python test-file candidates found; target tests were not executed "
                "and coverage was not measured. Consider adding tests."
            )
            result.add_warning("No standard Python test-file candidates found; consider adding tests")
        result.add_success(check_name="test_discovery", message=message, **metadata)
        return result
