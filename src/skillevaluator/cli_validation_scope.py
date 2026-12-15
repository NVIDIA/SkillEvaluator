# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Target intent and catalog routing for combined static and live validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import click

from skillevaluator.cli_core import detect_content_type, resolve_plugin_path
from skillevaluator.constants import (
    CONTENT_TYPE_PLUGIN,
    CONTENT_TYPE_SKILL,
    CONTENT_TYPE_UNKNOWN,
    CONTENT_TYPE_WORKFLOWS,
    SKILL_MANIFEST_VARIANTS,
    WORKFLOWS_MANIFEST_FILE,
)
from skillevaluator.harness.plugin import ROOT_MANIFESTS, plugin_root_for, resolve_plugin_root
from skillevaluator.tier1.member_scope import SkillMemberScope
from skillevaluator.utils.helpers import find_skills_in_directory

_PACKAGE_TIERS_ERROR = (
    "Skill catalog validation cannot preserve the parent plugin context of this target. "
    "Use --tiers 1 for static plugin compatibility, or validate supported public plugin "
    "packages individually for live bundle evaluation."
)
_PREVIOUS_VERSION_ERROR = (
    "--previous-version applies to one skill and cannot be reused for a catalog; "
    "validate each skill separately with its own previous version"
)


def harness_usage_error(error: ValueError, profiles: Path | None) -> click.BadParameter:
    """The usage error for a harness selection or a harness profile, naming the option the problem belongs to."""
    from skillevaluator.harness import ProfileError

    option = "--harness-profiles" if profiles is not None and isinstance(error, ProfileError) else "--harness"
    return click.BadParameter(str(error), param_hint=option)


def validate_harness_profiles(harness: str | None, profiles: Path | None) -> None:
    if harness or profiles:
        from skillevaluator.harness import load_profiles

        try:
            load_profiles(harness or "all", profiles)
        except ValueError as exc:
            raise harness_usage_error(exc, profiles) from exc


def _skill_manifest(path: Path) -> Path | None:
    return next(
        (path / name for name in SKILL_MANIFEST_VARIANTS if (path / name).exists() or (path / name).is_symlink()), None
    )


@dataclass
class ValidationTarget:
    path: Path
    content_type: str
    scan_source: Path
    tier3_target: Path
    harness_target: Path | None
    native_package: bool
    tier2_roots: tuple[Path, ...] = ()


def select_validation_target(requested: Path, content_type: str) -> ValidationTarget:
    """Preserve explicit artifact inputs and lexical plugin admission paths.

    Native package intent does not depend on the schema detector: a package
    may also contain a root skill, rules, or workflows. Public plugin formats
    continue through the existing mandatory schema and runtime dispatcher.
    """
    lexical, resolved = requested.absolute(), requested.resolve()
    manifest_type = None
    if resolved.is_file():
        if requested.name.casefold() == "skill.md":
            manifest_type = CONTENT_TYPE_SKILL
        elif requested.name == WORKFLOWS_MANIFEST_FILE:
            manifest_type = CONTENT_TYPE_WORKFLOWS
    implicit = content_type == "auto" and manifest_type is None
    forced_skill_package = (
        content_type == CONTENT_TYPE_SKILL and manifest_type != CONTENT_TYPE_SKILL and _skill_manifest(resolved) is None
    )
    package_root = (
        resolve_plugin_root(lexical)
        if implicit or content_type == CONTENT_TYPE_PLUGIN or forced_skill_package
        else None
    )
    scan_source = lexical
    if content_type != "auto":
        detected = content_type
    elif manifest_type is not None:
        detected = manifest_type
    else:
        detected = detect_content_type(lexical)
        if detected != CONTENT_TYPE_PLUGIN and package_root is not None:
            scan_source = package_root
            detected = detect_content_type(package_root)
        elif requested.is_symlink() and detected != CONTENT_TYPE_PLUGIN:
            detected = detect_content_type(resolved)
    target = resolved
    tier2_roots: list[Path] = []
    harness_target = lexical if package_root is not None else None
    if manifest_type is not None and detected == manifest_type:
        tier2_roots.append(lexical.parent)
        target = lexical.parent.resolve()
        if manifest_type == CONTENT_TYPE_SKILL:
            harness_target = lexical
    native_package = package_root is not None and detected != CONTENT_TYPE_PLUGIN
    if native_package:
        target = package_root.resolve()
    elif content_type == CONTENT_TYPE_SKILL:
        # An explicitly selected root skill stays a skill even beside a native
        # manifest. Passing its file retains that intent in HarnessValidator.
        harness_target = _skill_manifest(target)
    tier3_target = target
    if detected == CONTENT_TYPE_PLUGIN:
        target = resolve_plugin_path(scan_source)
        tier2_roots.append(target)
    else:
        scan_source = target
    return ValidationTarget(
        target, detected, scan_source, tier3_target, harness_target, native_package, tuple(tier2_roots)
    )


@dataclass
class ValidationScope:
    catalog_skills: list[Path] = field(default_factory=list)
    discovery_problems: dict[Path, str] = field(default_factory=dict)
    member_scope: SkillMemberScope | None = None


def _plugin_members_below_root_skill(package: Path, problems: dict[Path, str]) -> set[Path]:
    """Recover packaged members hidden by the generic walk's root-skill boundary."""
    from skillevaluator.plugin_discovery import discover_plugin_members

    if detect_content_type(package) != CONTENT_TYPE_PLUGIN:
        return set()
    inventory = discover_plugin_members(package)
    if inventory is None or not inventory.complete:
        problems.setdefault(package, f"Packaged skill discovery did not complete: {package}")
    if inventory is None:
        return set()
    candidates = [
        (package / member.path, member.problem)
        for member in inventory.components
        if member.type == "skill" and member.path and member.path != "." and member.effective
    ]
    paths = {path for path, _ in candidates}
    members = set()
    # An individual member still owns its nested templates.
    for path, problem in candidates:
        if not paths.isdisjoint(path.parents):
            continue
        if problem:
            problems.setdefault(path, f"Packaged skill could not be assessed ({problem}): {path}")
        else:
            members.add(path)
    return members - problems.keys()


def plan_validation_scope(
    selection: ValidationTarget,
    *,
    checks: str | None,
    skip: str | None,
    dedup: bool,
    agent_eval: bool,
    previous_version: str | None,
) -> ValidationScope:
    """Choose per-skill jobs or one static scope before any dataset work."""
    from skillevaluator.harness.evaluation import discover_targets
    from skillevaluator.harness.overlay import _install_root
    from skillevaluator.tier1.commands import enabled_check_lineup, skipped_checks

    target = selection.path
    later_tiers = dedup or agent_eval
    if selection.native_package and later_tiers:
        raise click.ClickException(_PACKAGE_TIERS_ERROR)
    if selection.content_type == CONTENT_TYPE_PLUGIN or not target.is_dir():
        return ValidationScope()
    root_manifest = _skill_manifest(target)
    catalog_candidate = selection.content_type in (CONTENT_TYPE_SKILL, CONTENT_TYPE_UNKNOWN) and root_manifest is None
    effective = set(enabled_check_lineup(checks)) - skipped_checks(skip)
    harness_active = "harness" in effective
    # --type skill selects a root skill when one exists; a rootless collection
    # still needs its package and installed-skill boundaries before fanout.
    inspect_packages = harness_active and (catalog_candidate or selection.native_package)
    harness_targets = discover_targets(selection.harness_target or target) if inspect_packages else None
    package_collection = bool(harness_targets and harness_targets.plugins)
    refused_harness = bool(harness_targets and harness_targets.problem)
    installed_collection = bool(
        harness_targets and any(_install_root(skill)[0] is not None for skill in harness_targets.skills)
    )
    if later_tiers and (package_collection or refused_harness):
        raise click.ClickException(harness_targets.problem or _PACKAGE_TIERS_ERROR)
    aggregate = selection.native_package or (
        not later_tiers and (package_collection or refused_harness or installed_collection or effective == {"harness"})
    )
    if not catalog_candidate and not selection.native_package:
        return ValidationScope()
    problems: dict[Path, str] = {}
    discovered = find_skills_in_directory(target, problems=problems)
    if previous_version and discovered and root_manifest is None:
        raise click.ClickException(_PREVIOUS_VERSION_ERROR)
    if aggregate:
        members = set(discovered) - problems.keys()
        if harness_targets is not None:
            for package in sorted(members):
                members.update(_plugin_members_below_root_skill(package, problems))
        return ValidationScope(member_scope=SkillMemberScope(sorted(members), problems))
    return ValidationScope(catalog_skills=discovered, discovery_problems=problems)


def standalone_harness_target(path: Path) -> tuple[Path, Path | None]:
    """Normalize standalone aliases without resolving plugin-owned paths."""
    manifest = None
    if path.name.casefold() not in ROOT_MANIFESTS and path.is_file():
        resolved = path.resolve()
        if resolved.name.casefold() == "skill.md":
            manifest = resolved
    root = resolve_plugin_root(path.absolute())
    if manifest is not None:
        return manifest.parent, manifest
    if root is not None:
        # An explicit plugin.json owns this request even beside a standalone
        # SKILL.md that would own a directory request instead.
        return (root if path.is_dir() else path.absolute()), None
    return plugin_root_for(path, resolve_path=True), None
