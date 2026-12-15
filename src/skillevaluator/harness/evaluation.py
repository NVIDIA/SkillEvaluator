# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared, typed skill and plugin evaluation for standalone and Tier 1 callers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from skillevaluator.constants import (
    CONTENT_DEDUP_MAX_FILE_BYTES,
    CONTENT_DEDUP_MAX_TOTAL_BYTES,
    PLUGIN_TREE_MAX_DISCOVERED_PATHS,
    SCAN_EXCLUDED_DIRS,
    SKILL_MANIFEST_VARIANTS,
    SKILL_NOT_SHIPPED_DIRS,
)
from skillevaluator.harness.overlay import Catalog, _install_root, evaluate_profile, facts_for, skill_facts
from skillevaluator.harness.plugin import evaluate_plugin, plugin_facts
from skillevaluator.harness.plugin_discovery import MANIFESTS, resolve_plugin_root
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot, discover_secure_files

Block = dict[str, list[dict[str, Any]]]


def artifact_identity(source: str, row: dict[str, Any]) -> tuple[str, str]:
    """Count one package even when profiles select different source paths."""
    kind = row.get("artifact_type", "skill")
    if kind == "plugin":
        source = row.get("plugin_root") or source
    return kind, source


@dataclass
class HarnessTargets:
    plugins: list[Path] = field(default_factory=list)
    skills: list[Path] = field(default_factory=list)
    problem: str | None = None


def discover_targets(target: Path) -> HarnessTargets:
    """Find packages before skills, without treating package members as loose skills."""
    target = target.absolute()
    if root := resolve_plugin_root(target):
        return HarnessTargets(plugins=[root])
    if target.is_file():
        target = target.parent
    if any((target / name).is_file() for name in SKILL_MANIFEST_VARIANTS):
        return HarnessTargets(skills=[target])
    names = {Path(value).name.casefold() for value in MANIFESTS.values()} | {
        name.casefold() for name in SKILL_MANIFEST_VARIANTS
    }
    try:
        files = discover_secure_files(
            target,
            selected=lambda relative: relative.name.casefold() in names,
            excluded_dirs=SCAN_EXCLUDED_DIRS,
            max_paths=PLUGIN_TREE_MAX_DISCOVERED_PATHS,
            allow_context_alias=True,
        )
    except (SecurePathError, OSError) as exc:
        return HarnessTargets(problem=f"Target discovery is incomplete: {exc}")
    plugins = sorted(
        {
            root
            for file in files
            if (root := resolve_plugin_root(target / file.relative_path)) is not None
            and resolve_plugin_root(root) is not None
        }
    )
    skill_dirs = {
        (target / file.relative_path).parent for file in files if file.relative_path.name in SKILL_MANIFEST_VARIANTS
    }
    # Each artifact owns its nested layout, including skill templates that
    # contain package manifests. A plugin takes precedence at the same root.
    # Conventional manifest resolution may canonicalize trusted system aliases
    # such as /var. Compare identities while preserving the source spelling.
    owners = {root.resolve() for root in set(plugins) | skill_dirs}
    plugin_roots = {root.resolve() for root in plugins}
    # Installed roots may load nested skills as separate entries. Preserve all
    # such candidates for each profile's depth and discovery rules, while
    # distributed skills and plugin trees retain their package boundaries.
    skill_boundaries = plugin_roots | {root.resolve() for root in skill_dirs if _install_root(root)[0] is None}
    plugins = [root for root in plugins if not any(parent in owners for parent in root.resolve().parents)]
    skills = sorted(
        root
        for root in skill_dirs
        if root.resolve() not in plugin_roots
        and not any(parent in skill_boundaries for parent in root.resolve().parents)
    )
    return HarnessTargets(plugins=plugins, skills=skills)


def _coverage_row(profile: dict[str, Any], source: Path, problem: str, *, artifact_type: str) -> dict[str, Any]:
    verified = profile.get("verified") or {}
    return {
        "harness": profile["harness"],
        "display_name": profile.get("display_name", profile["harness"]),
        "status": "degraded",
        "verified_version": str(verified.get("version", "")),
        "verified_date": str(verified.get("date", "")),
        "artifact_type": artifact_type,
        "source_path": str(source),
        "coverage": "unassessed",
        "discovery_complete": False,
        "findings": [{"id": "HARNESS-COVERAGE", "effect": "degraded", "message": problem}],
        "listed": {},
        "catalog": {},
    }


def _snapshot_skills(root: Path, destination: Path, skills: list[Path]) -> None:
    """Copy only selected skill trees through bounded, inode-pinned no-follow reads."""
    remaining_bytes = CONTENT_DEDUP_MAX_TOTAL_BYTES
    remaining_paths = PLUGIN_TREE_MAX_DISCOVERED_PATHS
    with SecureRoot(root) as reader:
        for skill in skills:
            relative_skill = skill.relative_to(root)
            directories = 0

            def directory_seen(_relative: Path, _metadata: Any) -> None:
                nonlocal directories
                directories += 1

            # Walk only the selected tree. Redirects in another harness's
            # unselected component must not erase this target's assessment.
            files = discover_secure_files(
                skill,
                selected=lambda _relative: True,
                excluded_dirs=SKILL_NOT_SHIPPED_DIRS,
                max_paths=remaining_paths,
                allow_context_alias=False,
                refuse_selected_dirs=False,
                on_directory=directory_seen,
            )
            remaining_paths -= len(files) + directories + 1
            for file in files:
                relative = relative_skill / file.relative_path
                raw, _ = reader.read_bytes(
                    relative, min(CONTENT_DEDUP_MAX_FILE_BYTES, remaining_bytes), expected=file.metadata
                )
                remaining_bytes -= len(raw)
                output = destination / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(raw)


def _plugin_rows(root: Path, profiles: list[dict[str, Any]], config: dict[str, Any] | None) -> Block:
    block: Block = {}
    views = [(profile, plugin_facts(root, harness=profile["harness"])) for profile in profiles]
    # Each target has its own effective component set. A refused Claude-only
    # member must not erase the assessment of a clean Codex-selected view.
    for profile, facts in views:
        skills = [Path(path).parent for path in facts["child_skill_paths"]]
        with TemporaryDirectory(prefix="skillevaluator-harness-") as directory:
            snapshot = Path(directory) / root.name
            snapshot.mkdir()
            snapshot_problem = None
            if skills:
                try:
                    _snapshot_skills(root, snapshot, skills)
                except (SecurePathError, OSError, ValueError) as exc:
                    snapshot_problem = f"Plugin skill content was not assessed: {exc}"
            parent = evaluate_plugin(profile, facts, config).to_dict()
            source = str(facts.get("manifest_path") or root)
            parent.update(
                artifact_type="plugin",
                source_path=source,
                plugin_root=str(root),
                plugin_name=facts["plugin_name"],
                manifest_format=facts.get("manifest_format"),
                coverage=parent.get("catalog", {}).get("coverage", facts.get("coverage", "assessed")),
                discovery_complete=parent.get("catalog", {}).get(
                    "discovery_complete", facts.get("discovery_complete", True)
                ),
                component_inventory=facts.get("component_inventory", []),
            )
            block.setdefault(source, []).append(parent)
            child_paths = [Path(path).parent for path in facts["child_skill_paths"]]
            snapshot_paths = [snapshot / path.relative_to(root) for path in child_paths]
            catalog = Catalog.of(snapshot_paths, snapshot) if not snapshot_problem else None
            for child, copied in zip(child_paths, snapshot_paths, strict=True):
                manifest = next(
                    (child / name for name in SKILL_MANIFEST_VARIANTS if (copied / name).is_file()), child / "SKILL.md"
                )
                if snapshot_problem:
                    row = _coverage_row(profile, manifest, snapshot_problem, artifact_type="skill")
                    content_status = "unassessed"
                else:
                    facts_for_child = skill_facts(copied, catalog)
                    # Plugin discovery already selected this member. Installed
                    # skill roots, user copies and grouping are a different path.
                    facts_for_child.update(install_root=None, workspace_skills=False, grouping_depth=0)
                    row = evaluate_profile(
                        profile, facts_for_child, {**(config or {}), "native_root": True, "plugin_skill": True}
                    ).to_dict()
                    row["catalog"]["folder"] = str(root)
                    content_status = row["status"]
                    row.update(artifact_type="skill", source_path=str(manifest), coverage="assessed")
                row.update(
                    skill_content_status=content_status,
                    parent_plugin=str(root),
                    parent_plugin_status=parent["status"],
                    parent_plugin_coverage=parent["coverage"],
                    requires_plugin_load=True,
                    skill_namespace=facts.get("skill_namespace"),
                    delivery_status="blocked" if row["status"] == "not_loaded" else row["status"],
                )
                if parent["status"] == "not_loaded":
                    row["status"] = "not_loaded"
                    row["delivery_status"] = "blocked"
                    row["findings"].append(
                        {
                            "id": "HARNESS-PLUGIN-PREREQUISITE",
                            "effect": "not_loaded",
                            "message": "The parent plugin is not loaded; this skill's content assessment does not "
                            "mean it is delivered by the plugin.",
                        }
                    )
                elif row["status"] != "not_loaded" and (
                    parent["coverage"] != "assessed" or parent["status"] == "degraded"
                ):
                    if row["status"] == "loads":
                        row["status"] = "degraded"
                    row["delivery_status"] = "conditional"
                    row["findings"].append(
                        {
                            "id": "HARNESS-PLUGIN-PREREQUISITE",
                            "effect": "advisory",
                            "message": "The parent plugin has compatibility or coverage limitations; "
                            "skill delivery remains conditional. The separate skill content status does not "
                            "assess those plugin limitations.",
                        }
                    )
                block.setdefault(str(child), []).append(row)
    return block


def evaluate_target(
    target: Path,
    profiles: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    *,
    skill_manifest: Path | None = None,
) -> Block:
    """Return the identical typed compatibility records used by both public entry points."""
    if not profiles:
        raise ValueError("No harness profiles found in the selected profiles directory")
    # An explicitly selected mixed-case skill manifest keeps its identity,
    # including pi's Skill.md support and aliases normalized by the CLI.
    targets = HarnessTargets(skills=[target]) if skill_manifest is not None else discover_targets(target)
    if targets.problem:
        return {
            str(target.absolute()): [
                _coverage_row(profile, target.absolute(), targets.problem, artifact_type="collection")
                for profile in profiles
            ]
        }
    block: Block = {}
    for root in targets.plugins:
        for source, rows in _plugin_rows(root, profiles, config).items():
            block.setdefault(source, []).extend(rows)
    manifests = {target: skill_manifest} if skill_manifest is not None else None
    unreadable: dict[Path, OSError] = {}
    facts = facts_for(targets.skills, profiles, manifests, unreadable)
    for skill in dict.fromkeys(targets.skills):
        manifest = skill_manifest or next(
            (skill / n for n in SKILL_MANIFEST_VARIANTS if (skill / n).is_file()), skill / "SKILL.md"
        )
        if (error := unreadable.get(skill)) is None:
            rows = [evaluate_profile(profile, facts[skill], config).to_dict() for profile in profiles]
            for row in rows:
                row.update(artifact_type="skill", source_path=str(manifest), coverage="assessed")
        else:
            # The skills next to it keep their rows; this one is a coverage row, like any other refused read.
            name = Path(error.filename).name if isinstance(error.filename, str) else manifest.name
            # An error without a system reason is named by its type: its own text can spell a full path.
            problem = f"Skill content was not assessed: {error.strerror or type(error).__name__}: {name}"
            rows = [_coverage_row(profile, manifest, problem, artifact_type="skill") for profile in profiles]
            for row in rows:
                row["skill_content_status"] = "unassessed"
        block[str(skill)] = rows
    return block
