# SPDX-License-Identifier: Apache-2.0
"""Public static options over the shared bounded plugin composition."""

from __future__ import annotations

import os
import re
import stat
import tempfile
import time
from collections.abc import Mapping
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import click

from skillevaluator.models.result import ValidationResult
from skillevaluator.utils.secure_fs import SecureFile, SecurePathError, SecureRoot, stat_is_link_or_reparse

_PLUGIN_ROOT_MARKER = "${CLAUDE_PLUGIN_ROOT}"
_ROOTED_INLINE_LINK = re.compile(
    r"(?<![!\\])\[[^\[\]\\]{1,256}\]\((?P<destination>\$\{CLAUDE_PLUGIN_ROOT\}/(?P<target>[A-Za-z0-9._/-]{1,512}))\)"
)
_WEB_LINK = re.compile(r"https?://|mailto:|#", re.IGNORECASE)
_COMPONENT_SOURCE_FIELDS = ("source_identity", "source_url", "source_digest")


def _report_is_from_unit(data: dict, view: Path) -> bool:
    skill = data.get("skill")
    return isinstance(skill, dict) and skill.get("source") == str(view)


def _report_reference_has_no_gap(row: object) -> bool:
    if not isinstance(row, dict):
        return False
    match row.get("status"):
        case "resolved":
            return row.get("disposition") == "analyzed" and isinstance(row.get("target_path"), str)
        case "rejected":
            return row.get("disposition") == "out_of_scope" and row.get("target_path") is None
        case _:
            return False


def _verified_root_reference_notes(data: dict, view: Path, root_components: set[str]) -> list[str] | None:
    """Prove each missing row from exact source evidence and inspected root paths."""
    from skillevaluator.validators.markdown import markdown_single_line_link_targets, normalized_local_destination
    from skillevaluator.validators.security import _skillspector_bundled_file_bytes

    if not _report_is_from_unit(data, view):
        return None
    completeness = data["analysis_completeness"]
    if completeness.get("scope_exclusions") != []:
        return None
    rows = completeness["ledger_exceptions"]
    references = completeness["references"]
    expected = {(row["path"], row["start_line"]) for row in rows}
    if len(expected) != len(rows) or len({path for path, _ in expected}) != 1:
        return None
    source_path = next(iter(expected))[0]
    if source_path not in {"SKILL.md", "skill.md"}:
        return None
    components = data.get("components")
    if not isinstance(components, list) or any(not isinstance(row, dict) for row in components):
        return None
    component = next((row for row in components if row.get("path") == source_path), None)
    source = _skillspector_bundled_file_bytes(source_path, components, view)
    if component is None or source is None:
        return None
    size = component.get("size_bytes")
    if (
        type(size) is not int
        or size != len(source)
        or any(component.get(field) is not None for field in _COMPONENT_SOURCE_FIELDS)
    ):
        return None
    try:
        text = source.decode("utf-8")
    except UnicodeError:
        return None
    lines = text.replace("\r\n", "\n").split("\n")
    destinations = markdown_single_line_link_targets(text)
    probe_href = "skillevaluator-cross-unit-reference-proof"
    probed_lines = lines.copy()
    verified: dict[tuple[str, int], str] = {}
    for reference in references:
        if _report_reference_has_no_gap(reference):
            continue
        line = reference.get("line")
        if (
            reference.get("status") != "missing"
            or reference.get("target_path") is not None
            or reference.get("disposition") != "partial"
            or reference.get("reference_kind") != "markdown_link"
            or reference.get("source_path") != source_path
            or any(reference.get(field) is not None for field in _COMPONENT_SOURCE_FIELDS)
            or type(line) is not int
            or not 1 <= line <= len(lines)
            or (source_path, line) not in expected
            or (source_path, line) in verified
        ):
            return None
        source_line = lines[line - 1]
        if reference.get("evidence") != source_line:
            return None
        matches = list(_ROOTED_INLINE_LINK.finditer(source_line))
        parsed = destinations.get(line, [])
        if len(matches) != 1 or len(parsed) != 1:
            return None
        match = matches[0]
        target = match["target"]
        if (
            type(column := reference.get("column")) is not int
            or column != match.start("destination") + 1
            or target not in root_components
            or normalized_local_destination(parsed[0], root_prefix=_PLUGIN_ROOT_MARKER) != (target, True)
        ):
            return None
        start, end = match.span("destination")
        probed_lines[line - 1] = source_line[:start] + probe_href + source_line[end:]
        verified[source_path, line] = target
    if verified.keys() != expected:
        return None
    # Reparse with only the exact recorded destinations replaced. This binds
    # the parser's active links to the scanner's columns, including when the
    # same destination also appears in an inert code span or link title.
    probed_destinations = markdown_single_line_link_targets("\n".join(probed_lines))
    if any(probed_destinations.get(line) != [probe_href] for _, line in verified):
        return None
    return [
        f"Verified SkillSpector reference from {source}:{line} to inspected plugin-root file {target}."
        for (source, line), target in sorted(verified.items())
    ]


def _is_web_link(reference: dict, source: bytes | None) -> bool:
    """Whether *reference* starts, at its reported column, with a web or mail address or an anchor."""
    lines = (source or b"").decode("utf-8", errors="replace").split("\n")
    line, column = reference.get("line"), reference.get("column")
    return (
        type(line) is type(column) is int
        and 1 <= line <= len(lines)
        and column >= 1
        and _WEB_LINK.match(lines[line - 1], column - 1) is not None
    )


def _plugin_reference_notes(
    data: dict, view: Path, unit: str, trees: tuple[Path, ...], root_components: set[str]
) -> list[str] | None:
    """Account for every missing reference of a nested skill whose own files pass the standalone rules.

    A reference is to a file the plugin does not have, such as one the skill
    writes at run time, only when its line names neither the plugin nor its
    folder, nor an entry of the plugin that this skill's scan did not inspect.
    That includes files another unit inspected and files left out of staging.
    *trees* are the plugin's source and its staged copy, so a file that either
    one holds counts. No line with a reference that SkillSpector rejected, such
    as a path that leaves the skill, may name one either, web links aside.
    Every other missing reference needs the proof of
    :func:`_verified_root_reference_notes`.
    """
    from skillevaluator.plugin_formats import manifest_identity
    from skillevaluator.plugin_inventory import _ALL_ROOT_VARIABLES
    from skillevaluator.plugin_manifest import locate_plugin_manifest
    from skillevaluator.validators.security import (
        _skillspector_bundled_file_bytes,
        _skillspector_missing_reference_warning,
        _skillspector_name_keys,
        _skillspector_reference_line_avoids,
        _skillspector_unscanned_paths,
        _SkillspectorMatchBudget,
    )

    completeness, components = data["analysis_completeness"], data["components"]
    references = completeness["references"]
    if not _report_is_from_unit(data, view) or any(
        reference.get("status") != "missing" and not _report_reference_has_no_gap(reference) for reference in references
    ):
        return None
    inspected = [
        {"path": f"{unit}/{row['path']}"}
        for row in components
        if isinstance(row, dict) and isinstance(row.get("path"), str)
    ]
    # A tree too large to list proves no file absent, but links can still be verified.
    uninspected = [_skillspector_unscanned_paths(tree, inspected) for tree in trees]
    names = {part for paths in uninspected for path in paths or () for part in path.split("/")}
    names |= {trees[0].name, "CODEX_PLUGIN_ROOT", *(variable.strip("${}") for variable in _ALL_ROOT_VARIABLES)}
    selected = locate_plugin_manifest(trees[-1])
    for manifest in (selected, *selected.additional):
        name = manifest_identity(manifest.manifest_type, manifest.parse_for_audit())
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
        else:
            # A line could use a name that is not known here, so no file is taken as absent.
            uninspected.append(None)
    keys, parent = _skillspector_name_keys(names), _skillspector_name_keys([".."])
    budget = _SkillspectorMatchBudget()
    rejected = [dict(reference, status="missing") for reference in references if reference["status"] == "rejected"]

    def read(path: object) -> bytes | None:
        return _skillspector_bundled_file_bytes(path, components, view)

    def names_plugin_entry(path: object, line: object, evidence: list[dict]) -> bool:
        source, row = read(path), {"path": path, "start_line": line}
        if (
            None in uninspected
            or source is None
            or not _skillspector_reference_line_avoids(source, row, evidence, keys, budget)
        ):
            return True
        # Look for ".." apart, with "…" for any "...", which the matcher reads as "..". A line with a brace,
        # or with an encoded character that could be one, keeps its "...", which a shell may expand. A single
        # "." is not looked for: it is the skill's own folder, and often ends a sentence right after a path.
        text = source.decode("utf-8", errors="replace").split("\n")[line - 1]
        if not re.search(r"[{&%]", text):
            text = text.replace("...", "…")
        text = " ".join(text.split())
        row, quoted = {"path": path, "start_line": 1}, {"source_path": path, "line": 1, "status": "missing"}
        return not _skillspector_reference_line_avoids(
            text.encode(), row, [{**quoted, "evidence": text}], parent, budget
        )

    absent, named = [], []
    for row in completeness["ledger_exceptions"]:
        (named if names_plugin_entry(row["path"], row["start_line"], references) else absent).append(row)
    if absent and any(
        not _is_web_link(reference, read(reference.get("source_path")))
        and names_plugin_entry(reference.get("source_path"), reference.get("line"), rejected)
        for reference in rejected
    ):
        return None
    notes = [_skillspector_missing_reference_warning(absent)] if absent else []
    if named:
        lines = {(row["path"], row["start_line"]) for row in named}
        rest = [
            reference
            for reference in references
            if reference.get("status") != "missing" or (reference["source_path"], reference["line"]) in lines
        ]
        named_data = {**data, "analysis_completeness": {**completeness, "ledger_exceptions": named, "references": rest}}
        verified = _verified_root_reference_notes(named_data, view, root_components)
        if verified is None:
            return None
        notes += verified
    return notes


def _baseline_identity(metadata: os.stat_result) -> tuple[int, int, int, int, int]:
    return (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)


def _baseline_usage_error(unit: str, path: Path, exc: Exception) -> click.UsageError:
    detail = exc.code.replace("_", " ") if isinstance(exc, SecurePathError) else type(exc).__name__
    return click.UsageError(
        f"Could not pin scoped SkillSpector baseline {path.name!r} for scan unit {unit!r} ({detail})."
    )


class _SourceWaivers:
    """Match immutable scan-view paths against their original logical paths.

    Coverage is recorded for the whole target, so a waiver review row names
    its file relative to the target (``skills/a/SKILL.md``), as the PII
    findings do, rather than relative to the member skill's scan unit.
    """

    def __init__(self, waivers, view: Path, source: Path, root: Path):
        self.waivers, self.view, self.source, self.root = waivers, view, source, root

    def cover(self, _path: Path) -> None:
        self.waivers.cover(self.root)

    def matcher(self, path: Path):
        return self.waivers.matcher(self.source / path.relative_to(self.view))


def run_public_plugin_validation(
    target_path: Path,
    *,
    checks=None,
    skip=None,
    use_llm=False,
    llm_verify=False,
    min_score=70,
    quality_config=None,
    plugin_quality_config=None,
    pii_waivers=None,
    previous_version=None,
    policy=None,
    fail_fast=False,
    continue_on_failure=False,
    on_check=None,
    harness=None,
    harness_profiles=None,
    harness_target=None,
    skillspector_baseline=None,
    skillspector_baselines: Mapping[str, Path] | None = None,
    hook_waivers=None,
    repo_root=None,
    resolve_endpoints=False,
    claude_validate=False,
    target_root=None,
) -> list[ValidationResult]:
    """Run the bounded plugin checks with the options of a Tier 1 skill run.

    The ``security`` check scans the root of the plugin and each nested skill
    as separate units. The root unit, which holds every file that no nested
    skill owns, accepts SkillSpector missing references as a skill scan does:
    it is judged against the plugin's source tree, whose listing marks a file
    left out of the staged copy, or a file of a nested skill, as not inspected,
    so a line that names one stays incomplete. Once the root unit's own scan is
    complete, a nested skill's missing references are accepted the same way,
    and it can prove an explicit plugin-root link against its source and the
    root scan inventory.

    An explicit *hook_waivers* file binds the entire packaged plugin to a
    single security scan of the reviewed snapshot. The other tree checks
    still operate on their usual scan units.

    *skillspector_baselines* applies each baseline only to its named scan unit.

    *target_root* is the folder that the plugin belongs to when a caller
    validates that folder one skill at a time, as ``validate`` does for a
    folder of skills. The ``security`` check then accepts no SkillSpector
    missing reference, because the plugin's instructions may name a file
    elsewhere in the folder.

    ``schema`` cannot be skipped: the manifest and component check always
    runs and is reported under it.

    When the ``quality`` check runs, the plugin's own quality score is recorded
    on the schema result as ``metadata["plugin_quality"]``, with the
    rules of *plugin_quality_config* merged over the packaged ones. It is
    report-only and never changes a result's pass or fail.
    """
    from skillevaluator.cli_core import resolve_plugin_path
    from skillevaluator.constants import PLUGIN_CONTAINED_MODE, PLUGIN_MANIFEST_TYPE, PLUGIN_MODE
    from skillevaluator.tier1 import commands as public
    from skillevaluator.tier1.plugin_checks import PrivatePluginChecks, run_plugin_validation
    from skillevaluator.validators.base import continue_on_failure_scope
    from skillevaluator.validators.pii_waivers import PIIWaiverSet, configured_pii_categories
    from skillevaluator.validators.policy import fails_under_policy, under_policy

    root = resolve_plugin_path(target_path)
    enabled, skipped = public._enabled_checks(checks), public.skipped_checks(skip)
    unknown = (enabled - public.RECOGNIZED_CHECKS) | (skipped - public.SKIPPABLE_CHECKS)
    if unknown:
        result = ValidationResult(validator_name="Tier 1 option validation")
        result.add_error(f"Unknown Tier 1 check(s): {', '.join(sorted(unknown))}")
        return [result]
    if "schema" in skipped:
        result = ValidationResult(validator_name="Tier 1 option validation")
        result.add_error("The schema check cannot be skipped: the manifest and component check always runs.")
        return [result]
    active = enabled - skipped
    scoped_baselines = skillspector_baselines or {}
    baseline_sources: dict[str, SecureFile] = {}
    if scoped_baselines:
        if "security" not in active:
            raise click.UsageError("--skillspector-baseline-for requires the security check.")
        if skillspector_baseline is not None or hook_waivers is not None:
            raise click.UsageError(
                "Scoped baselines cannot be combined with --skillspector-baseline or --hook-waivers."
            )
        for unit, path in scoped_baselines.items():
            try:
                requested = path.expanduser()
                parent = requested.parent.resolve(strict=True)
                absolute = parent / requested.name
                metadata = absolute.lstat()
                if stat_is_link_or_reparse(metadata) or not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                    raise SecurePathError("unsafe_path", "select a regular, unlinked baseline file")
                baseline_sources[unit] = SecureFile(parent, absolute, Path(requested.name), metadata)
            except (OSError, RuntimeError, ValueError) as exc:
                raise _baseline_usage_error(unit, path, exc) from exc
    selected = active - {"dependency", "harness"}
    if "code-integrity" in active:
        selected |= {"hygiene", "secrets"} - skipped
    selected = frozenset(selected)
    initial_target = public.publication_target_from_path(root)
    loaded_waivers = None

    def tree_factory(source_root, snapshot, views, staged_sources):
        nonlocal loaded_waivers
        from skillevaluator.validators.security import (
            _SKILLSPECTOR_BASELINE_MAX_BYTES,
            _rewrite_path_prefix,
            _skillspector_report_confirms_llm,
            _skillspector_report_path_key,
        )

        if unknown_units := scoped_baselines.keys() - views.keys():
            names = ", ".join(repr(unit) for unit in sorted(unknown_units))
            raise click.UsageError(f"--skillspector-baseline-for names an unknown scan unit: {names}.")
        units_by_view = {view: unit for unit, view in views.items()}
        snapshot_by_view = {view.resolve(): (snapshot / unit).resolve() for unit, view in views.items()}
        # The root scan unit holds every file that no nested skill owns.
        root_view = views["."].resolve() if "." in views else None
        plugin_root = Path(source_root).resolve()

        staged_sizes = {file.rel_path: file.metadata.st_size for file in staged_sources}
        inspected_root_components: set[str] = set()

        class SnapshotSecurityValidator(public.SecurityValidator):
            def _scanned_roots(self, scan_root: Path, original_root: Path | None) -> list[Path]:
                roots = super()._scanned_roots(scan_root, original_root)
                # The scan receives staged paths, but CLI lookup must also exclude
                # the source plugin that supplied those files.
                if plugin_root not in roots:
                    roots.append(plugin_root)
                return roots

            def _skillspector_issue_scopes(self, issues, components, *, source_root, report_truncated):
                # Scanner inputs are partitioned, but reachability must include
                # references from every component in the immutable full tree.
                if source_root is not None and (scope_root := snapshot_by_view.get(source_root.resolve())) is not None:
                    issues = _rewrite_path_prefix(issues, str(source_root), str(scope_root))
                    components = _rewrite_path_prefix(components, str(source_root), str(scope_root))
                    source_root = scope_root
                return super()._skillspector_issue_scopes(
                    issues, components, source_root=source_root, report_truncated=report_truncated
                )

            def _validate_skillspector_report(
                self,
                data,
                process_exit_code,
                use_llm,
                stage_name,
                result,
                *,
                scanned_root=None,
                reference_root=None,
                **kwargs,
            ):
                # Root-unit omissions, including nested skills and pruned files,
                # stay visible to the existing standalone caveat checks.
                root_scan = scanned_root is not None and scanned_root == root_view
                view = scanned_root
                reconciler = None
                if root_scan:
                    scanned_root, reference_root = plugin_root, self.target_root or plugin_root
                elif view in snapshot_by_view and self.target_root in (None, plugin_root) and inspected_root_components:
                    reconciler = partial(
                        _plugin_reference_notes,
                        view=view,
                        unit=snapshot_by_view[view].relative_to(snapshot.resolve()).as_posix(),
                        trees=(plugin_root, snapshot),
                        root_components=inspected_root_components,
                    )

                accepted = super()._validate_skillspector_report(
                    data,
                    process_exit_code,
                    use_llm,
                    stage_name,
                    result,
                    scanned_root=scanned_root,
                    reference_root=reference_root,
                    reconcile_references=reconciler,
                    **kwargs,
                )
                if (
                    root_scan
                    and accepted
                    and not result.is_incomplete
                    and _report_is_from_unit(data, view)
                    and (not use_llm or _skillspector_report_confirms_llm(data))
                ):
                    completeness = data.get("analysis_completeness") or {}
                    references = completeness.get("references")
                    if (
                        completeness.get("status") == "complete"
                        and completeness.get("scope_exclusions") == []
                        and isinstance(references, list)
                        and all(_report_reference_has_no_gap(row) for row in references)
                    ):
                        for component in data.get("components") or []:
                            path = _skillspector_report_path_key(component.get("path"))
                            size = component.get("size_bytes")
                            if (
                                path is not None
                                and type(size) is int
                                and staged_sizes.get(path) == size
                                and all(component.get(field) is None for field in _COMPONENT_SOURCE_FIELDS)
                                and (root_view / path).is_file()
                            ):
                                inspected_root_components.add(path)
                return accepted

        deepest_units = sorted(views, key=lambda unit: len(Path(unit).parts), reverse=True)

        def staged_option(absolute: Path) -> tuple[Path, Path] | None:
            for unit in deepest_units:
                source = plugin_root / unit
                if absolute.is_relative_to(source):
                    candidate = views[unit] / absolute.relative_to(source)
                    return (views[unit], candidate) if candidate.is_file() else None
            return None

        def mapped_option(path):
            # The single-baseline option uses the staged file that SkillSpector
            # excludes by exact path. Keep the original path when it was not staged.
            if path is None:
                return None
            absolute = Path(path).expanduser().resolve()
            selected_copy = staged_option(absolute)
            return selected_copy[1] if selected_copy else absolute

        policy_files_by_view: dict[Path, list[Path]] = {}
        pinned_baselines: dict[str, Path] = {}
        if scoped_baselines:
            # This directory lives beside the snapshot inside the existing
            # task-owned staging area. Neither scanner nor reports need the
            # original path after the bounded reads finish.
            policies = Path(tempfile.mkdtemp(prefix="approved-baselines-", dir=snapshot.parent))
            # The staging inventory keeps the recorded spelling and verified
            # identity, so aliases resolve without walking the package again.
            staged_by_identity = {_baseline_identity(file.metadata): file for file in staged_sources}
            copies: dict[tuple[int, int, int, int, int], Path] = {}
            for unit, policy_source in baseline_sources.items():
                try:
                    identity = _baseline_identity(policy_source.metadata)
                    if identity not in copies:
                        source = policy_source.path
                        expected = policy_source.metadata
                        if staged := staged_by_identity.get(identity):
                            placement = staged_option(plugin_root / staged.relative_path)
                            if placement is None:
                                raise SecurePathError("unsafe_path", "selected baseline is absent from its scan view")
                            view, candidate = placement
                            policy_files_by_view.setdefault(view, []).append(candidate)
                            source = snapshot / staged.relative_path
                            expected = None
                        with SecureRoot(source.parent) as reader:
                            content, _ = reader.read_bytes(
                                Path(source.name), _SKILLSPECTOR_BASELINE_MAX_BYTES, expected=expected
                            )
                        destination = policies / str(len(copies)) / source.name
                        destination.parent.mkdir()
                        destination.write_bytes(content)
                        destination.chmod(0o400)
                        copies[identity] = destination
                    pinned_baselines[unit] = copies[identity]
                except (OSError, RuntimeError, ValueError) as exc:
                    raise _baseline_usage_error(unit, policy_source.path, exc) from exc

        reviewed = hook_waivers is not None
        security_validator = public.SecurityValidator if reviewed else SnapshotSecurityValidator

        def make_security(baseline):
            return security_validator(
                use_llm=use_llm,
                verify_llm=llm_verify,
                content_type="plugin",
                skillspector_reference_root=plugin_root if reviewed else snapshot,
                skillspector_baseline=baseline,
                hook_waivers=hook_waivers,
                target_root=target_root,
            )

        security = make_security(skillspector_baseline if reviewed else mapped_option(skillspector_baseline))
        pii = SnapshotSecurityValidator(use_llm=False, verify_llm=llm_verify, target_root=target_root)
        if pii_waivers is not None and "pii" in selected:
            loaded_waivers = PIIWaiverSet.load(pii_waivers, configured_pii_categories(pii.pii_patterns))
        source_by_view = {view: source_root / unit for unit, view in views.items()}

        def verify(result, validator, view):
            if llm_verify and result.findings:
                try:
                    validator._verify_findings_with_llm(result, view)
                except Exception as exc:
                    result.mark_scan_incomplete("llm-verification")
                    result.add_warning(
                        f"Optional verification unavailable ({type(exc).__name__}); static findings retained."
                    )
            return result

        def security_scan(view):
            if reviewed:
                # Waiver review stages the complete package, including files
                # pruned from the regular scanner views.
                return security._run_skillspector(
                    root, verify_reviewed=lambda result, snapshot: verify(result, security, snapshot)
                )
            unit = units_by_view[view]
            validator = security
            if baseline := pinned_baselines.get(unit):
                validator = make_security(baseline)
            # Preserve selected baselines in other checks and read them as policy
            # from their pinned copies. During this scan, the view must not
            # expose policy files belonging to any unit as SkillSpector content.
            with ExitStack() as restore:
                if selected_files := policy_files_by_view.get(view):
                    parked_dir = Path(restore.enter_context(tempfile.TemporaryDirectory(dir=view.parent)))
                    for index, selected_file in enumerate(selected_files):
                        parked = selected_file.rename(parked_dir / str(index))
                        restore.callback(parked.rename, selected_file)
                result = verify(validator._run_skillspector(view), validator, view)
            if baseline is not None and "skillspector_baseline" in result.metadata:
                result.metadata["skillspector_baseline"]["scan_unit"] = unit
            return result

        def pii_scan(view):
            if loaded_waivers is not None:
                pii._pii_waivers = _SourceWaivers(loaded_waivers, view, source_by_view[view], plugin_root)
            try:
                return verify(pii._scan_for_pii(view), pii, view)
            finally:
                pii._pii_waivers = None

        return {
            "security": (security, security_scan),
            "pii": (pii, pii_scan),
            "secrets": (public.SecretsValidator(), None),
            "code-integrity": (public.CodeRiskValidator(), None),
            "hygiene": (public.HygieneValidator(), None),
            "unicode": (public.UnicodeSmuggleValidator(), None),
            "license": (public.LicenseValidator(), None),
        }

    def skill_factory():
        return {
            "schema": public.SchemaValidator(policy=policy),
            "quality": public.QualityScoreValidator(min_score=min_score, quality_config=quality_config),
            "lint": public.ScriptLintValidator(),
            "version": public.VersionValidator(previous_version=previous_version),
        }

    progress_checks = active | {"schema", "endpoint-resolution", "claude-validate"}
    notified = set()
    progress_total, progress_step, progress_started = 0, 0, 0.0

    def plan_progress(total):
        nonlocal progress_total
        progress_total = total + ("harness" in active)

    def notify(check):
        nonlocal progress_step, progress_started
        canonical = "code-integrity" if check in {"hygiene", "secrets"} else check
        if on_check is None:
            progress_step += 1
            progress_started = time.monotonic()
            public.progress_console.print(
                f"[{progress_step}/{progress_total}] {canonical} ...", markup=False, highlight=False
            )
            return
        if canonical in progress_checks and canonical not in notified:
            notified.add(canonical)
            on_check(canonical)

    def complete_progress(check, result):
        if on_check is not None:
            return
        canonical = "code-integrity" if check in {"hygiene", "secrets"} else check
        # Report the verdict under the policy, which is what --fail-fast stops on.
        result = under_policy(result, policy)
        outcome = (
            f"incomplete: {', '.join(result.incomplete_scans)}"
            if result.is_incomplete
            else "ok"
            if result.passed
            else f"{result.summary.errors} error(s)"
        )
        if result.summary.warnings:
            outcome += f", {result.summary.warnings} warning(s)"
        public.progress_console.print(
            f"[{progress_step}/{progress_total}] {canonical} done in {time.monotonic() - progress_started:.1f}s ({outcome})",
            markup=False,
            highlight=False,
        )

    with continue_on_failure_scope(continue_on_failure):
        results = run_plugin_validation(
            target_path,
            options=PrivatePluginChecks(
                checks=selected,
                audit_dependencies="dependency" in active,
                resolve_endpoints=resolve_endpoints or bool(policy and policy.resolve_endpoints),
                claude_validate=claude_validate,
                allowed_private_hosts=policy.mcp_allowed_private_hosts if policy else (),
                hook_allowed_urls=policy.hook_allowed_urls if policy else (),
                repo_root=repo_root,
                min_score=min_score,
                plugin_quality_config=plugin_quality_config,
            ),
            tree_checks_factory=tree_factory,
            skill_checks_factory=skill_factory,
            whole_tree_checks=frozenset({"security"}) if hook_waivers is not None else frozenset(),
            fail_fast=fail_fast and not continue_on_failure,
            policy=policy,
            on_check=notify,
            on_check_plan=plan_progress,
            on_check_complete=complete_progress,
        )
    if loaded_waivers is not None:
        waiver_result = ValidationResult(validator_name="PII Waiver Review", metadata={"plugin_check": "pii"})
        for finding, is_error in loaded_waivers.findings(root):
            waiver_result.add_structured_finding(finding, is_error=is_error)
        if loaded_waivers.applied:
            waiver_result.add_message(f"PII waivers suppressed {len(loaded_waivers.applied)} reviewed PII value(s)")
        results.append(waiver_result)
    if "harness" in active and not (
        fail_fast and not continue_on_failure and any(fails_under_policy(result, policy) for result in results)
    ):
        notify("harness")
        validator = public.HarnessValidator(harness, harness_profiles)
        harness_result = validator.validate(harness_target if harness_target is not None else target_path)
        harness_result.metadata["plugin_check"] = "harness"
        results.append(harness_result)
        complete_progress("harness", harness_result)
    public_names = {
        "Private Manifest and Component Checks": "Plugin Schema & Component Checks",
        "Private Tree Coverage": "Plugin Tree Coverage",
        "Private Endpoint Checks": "Plugin Endpoint Checks",
    }
    # Both tree scans run on SecurityValidator instances, so they share its name.
    # Report each under its skill-run and --skip name; the panel maps checks by name.
    scan_names = {
        "security": ("Security Scan", None),
        "pii": ("PII Scan", "Detect PII and local identifiers"),
    }
    skill_members_present = any(
        member.get("type") == "skill" and member.get("path") and not member.get("problem")
        for result in results
        for member in result.metadata.get("plugin", {}).get("component_inventory", {}).get("components", [])
    )
    for result in results:
        result.validator_name = public_names.get(result.validator_name, result.validator_name)
        if result.metadata.get("plugin_check") == "dependency":
            result.validator_name = "Dependency Vulnerability Audit"
        scan = scan_names.get(result.metadata.get("plugin_check"))
        if scan is not None and result.validator_name == "Security & PII Scanning":
            result.validator_name = scan[0]
            result.validator_description = scan[1] or result.validator_description
        if result.validator_name == "Plugin Schema & Component Checks" and result.passed and not result.is_incomplete:
            result.add_success("plugin_schema", "Completed bounded plugin manifest and component checks")
        if plugin := result.metadata.get("plugin"):
            chosen = next((row for row in plugin.get("manifest_declarations", []) if row.get("selected")), None)
            if chosen:
                result.metadata["manifest_type"] = chosen["manifest_type"]
                result.metadata["plugin_mode"] = (
                    PLUGIN_MODE if chosen["manifest_type"] == PLUGIN_MANIFEST_TYPE else PLUGIN_CONTAINED_MODE
                )
                plugin.update({key: chosen[key] for key in ("name", "version") if chosen.get(key) is not None})
        check = result.metadata.get("plugin_check", "schema")
        check = "code-integrity" if check in {"hygiene", "secrets"} else check
        if "endpoint_resolution" in result.metadata:
            check = "schema"
        public.stamp_publication_evidence([result], tier=1, check_id=check)
        public.stamp_tier1_required_checks([result], skill_like=skill_members_present)
    omitted = [(check, name) for check in enabled & skipped for name in public._SKIPPED_VALIDATORS[check]]
    if "code-integrity" in active and "secrets" in skipped:
        omitted.append(("code-integrity", "Secrets Detection"))
    for check, name in omitted:
        result = ValidationResult(
            validator_name=name,
            metadata={
                "skipped": True,
                "skipped_by_user": True,
                "skip_reason": public.SKIP_REASON,
            },
        )
        public.stamp_publication_evidence([result], tier=1, check_id=check)
        public.stamp_tier1_required_checks([result], skill_like=skill_members_present)
        results.append(result)
    public._stamp_tier1_scan_scope(results, root)
    public.finalize_publication_target(results, root, initial_target)
    return results
