# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plugin quality score: the skill score's four dimensions applied to a plugin's own parts.

Scores the manifest and marketplace entry, command and agent descriptions, Claude Code hook
wiring and the README with the weights, 100-point dimensions and grade cut-offs of the skill
quality score. It reads the static plugin inventory and the findings of the schema check, so no
LLM, network or API key is involved. Bundled skills keep their own skill score.

The score is report-only: it adds no finding and never changes whether a check passes.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from skillevaluator.constants import (
    CONTENT_DEDUP_MAX_FILE_BYTES,
    PLUGIN_CONTAINED_MANIFEST_TYPE,
    PLUGIN_OPENCLAW_MANIFEST_TYPE,
    QUALITY_DEFAULT_MIN_SCORE,
    SKILL_MANIFEST_VARIANTS,
)
from skillevaluator.models.quality import PluginQualityScoreResult
from skillevaluator.models.result import Finding, Severity
from skillevaluator.plugin_component_risk import _command_text, _relative_run_paths, iter_hook_handlers
from skillevaluator.plugin_dependency_records import claude_marketplace_for
from skillevaluator.plugin_formats import manifest_identity
from skillevaluator.plugin_quality_config import load_plugin_quality_config_with_provenance
from skillevaluator.utils.secure_fs import SecurePathError
from skillevaluator.validators.quality_score import (
    _contains_any_term,
    _contains_canonical_heading,
    _without_quoted_text,
)
from skillevaluator.validators.url_policy import report_text

if TYPE_CHECKING:
    from skillevaluator.plugin_inventory import PluginInventory

# Rules for what a client refuses or does not load. They are recorded under ``error_rules``.
_ERROR_RULES = frozenset({"manifest_invalid", "component_path_missing", "hooks_file_unwrapped"})
_INFO_RULES = frozenset(
    {"author_missing", "version_missing", "description_long", "hook_timeout_missing", "readme_limitations_missing"}
)
# Rules that read Claude Code hooks; not applicable to a manifest of another client.
HOOK_RULES = ("hooks_file_unwrapped", "hook_without_plugin_root", "hook_timeout_missing", "hook_matcher_broad")
# Rules that need the listing of the plugin's source tree.
README_RULES = ("readme_missing", "readme_limitations_missing")
# Matchers that select every tool, besides a missing one.
_MATCH_ALL = frozenset({"", "*", ".*"})
_BLOCKING = (Severity.CRITICAL, Severity.HIGH)
# Schema check findings about the manifest itself that carry no "schema:" prefix. A blocking one counts as
# manifest_invalid: the manifest cannot be read, is spelled differently from the client path, or declares a
# component path in a form the client rejects.
_MANIFEST_STRUCTURE_CHECKS = frozenset(
    {
        "manifest_unreadable",
        "plugin_manifest_unreadable",
        "manifest_case_variant",
        "plugin_component_path_style",
        "plugin_component_path_invalid",
    }
)
_MAX_LISTED = 3


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _listed(items: Iterable[str]) -> str:
    """The first few items in sorted order, with a count of the rest."""
    ordered = sorted(items)
    more = f" (+{len(ordered) - _MAX_LISTED} more)" if len(ordered) > _MAX_LISTED else ""
    return ", ".join(ordered[:_MAX_LISTED]) + more


def _has_author(data: dict[str, Any]) -> bool:
    author = data.get("author")
    return any(_text(value) for value in author.values()) if isinstance(author, dict) else bool(_text(author))


def _has_version(data: dict[str, Any]) -> bool:
    version = data.get("version")
    return bool(_text(version)) or (isinstance(version, int | float) and not isinstance(version, bool))


class PluginQualityScorer:
    """Score one plugin inventory against the plugin quality rules."""

    def __init__(self, min_score: int = QUALITY_DEFAULT_MIN_SCORE, config_path: Path | None = None) -> None:
        self.min_score = min_score
        self.config, self.provenance = load_plugin_quality_config_with_provenance(config_path)
        self._dimension_of = {rule: dimension for dimension, rules in self.config.items() for rule in rules}

    def score(
        self, inventory: PluginInventory, schema_findings: Iterable[Finding], *, repo_root: Path | None = None
    ) -> dict[str, Any]:
        """Return the plugin's score block: dimensions, grade, fired rules and config provenance."""
        manifest = inventory.selected_manifest
        data = manifest.parse_for_audit() or {}
        name = _text(manifest_identity(manifest.manifest_type, data))
        result = PluginQualityScoreResult(
            plugin_name=report_text(name, 80), manifest=manifest.manifest_filename, manifest_type=manifest.manifest_type
        )
        claude = manifest.manifest_type == PLUGIN_CONTAINED_MANIFEST_TYPE
        entry: dict[str, Any] = {}
        if claude and not (_has_author(data) and _has_version(data) and _text(data.get("description"))):
            marketplace = claude_marketplace_for(inventory, data, repo_root)
            entry = marketplace.entry if marketplace is not None else {}

        # The schema check names the manifest as it was located; the path checks name it under the plugin root.
        manifest_paths = {str(manifest.declared_path), inventory._reader.display(manifest.manifest_filename)}
        findings = [finding for finding in schema_findings if str(finding.file_path or "") in manifest_paths]
        self._manifest_rules(result, findings, data, entry, name)
        self._description_rules(result, _text(data.get("description")) or _text(entry.get("description")))
        self._component_rules(result, inventory)
        if inventory.tree_complete:
            self._readme_rules(result, inventory)
        else:
            result.not_applicable.extend(README_RULES)
        excluded_hooks = self._hook_rules(result, inventory) if claude else set()
        if not claude:
            result.not_applicable.extend(HOOK_RULES)
        budget = self.config["efficiency"]["context_cost_high"]
        # Keep the package-wide estimate intact. This score excludes bundled skills and their own hooks.
        excluded_hooks.update(
            f"{PurePosixPath(member.path, filename)}#hooks"
            for member in inventory.selected_skills
            if member.path is not None
            for filename in SKILL_MANIFEST_VARIANTS
        )
        tokens = sum(
            row["always_on_tokens"]
            for row in inventory.context_cost()["by_component"]
            if row["type"] != "skill" and not (row["type"] == "hook" and row["name"] in excluded_hooks)
        )
        if tokens > budget["max_tokens"]:
            self._deduct(result, "context_cost_high", f"~{tokens} estimated tokens, maximum {budget['max_tokens']}")
        return {
            **result.to_dict(),
            "gating": "report_only",
            "min_score": self.min_score,
            "meets_min_score": result.overall_score >= self.min_score,
            "config": dict(self.provenance),
        }

    def _deduct(
        self, result: PluginQualityScoreResult, rule_id: str, detail: str = "", *, points: float | None = None
    ) -> None:
        """Subtract a rule's points from its dimension; a rule with points 0 is off."""
        dimension = self._dimension_of[rule_id]
        rule = self.config[dimension][rule_id]
        if not rule["points"]:
            return
        severity = "error" if rule_id in _ERROR_RULES else "info" if rule_id in _INFO_RULES else "warning"
        message = f"{rule['message']}: {detail}" if detail else rule["message"]
        getattr(result, dimension).deduct(
            rule["points"] if points is None else points, severity, message, rule["suggestion"], rule=rule_id
        )

    def _manifest_rules(
        self,
        result: PluginQualityScoreResult,
        findings: list[Finding],
        data: dict[str, Any],
        entry: dict[str, Any],
        name: str,
    ) -> None:
        schema = [
            f for f in findings if f.check_name.startswith("schema:") or f.check_name in _MANIFEST_STRUCTURE_CHECKS
        ]
        refused = {f.check_name for f in schema if f.severity in _BLOCKING}
        if refused:
            self._deduct(result, "manifest_invalid", _listed(refused))
        if any(f.metadata.get("field") in {"name", "id"} and f.severity not in _BLOCKING for f in schema):
            self._deduct(result, "name_format", f"'{report_text(name, 80)}'")
        for rule_id, check in (
            ("component_path_missing", "plugin_component_path_missing"),
            ("component_path_outside_root", "plugin_component_path_escape"),
        ):
            refs = {str(f.metadata.get("plugin_component_ref", "")) for f in findings if f.check_name == check}
            if refs:
                self._deduct(result, rule_id, _listed(refs))
        reserved = self.config["correctness"]["name_reserved"]["terms"]
        matched = [term for term in reserved if name and _contains_any_term(name, [term])]
        if matched:
            self._deduct(result, "name_reserved", ", ".join(matched))
        if result.manifest_type == PLUGIN_OPENCLAW_MANIFEST_TYPE:
            result.not_applicable.append("author_missing")  # the OpenClaw manifest has no author field
        elif not (_has_author(data) or _has_author(entry)):
            self._deduct(result, "author_missing")
        if not (_has_version(data) or _has_version(entry)):
            self._deduct(result, "version_missing")

    def _description_rules(self, result: PluginQualityScoreResult, description: str) -> None:
        rules = self.config["discoverability"]
        length = len(description)
        if length < rules["description_short"]["min_chars"]:
            detail = f"{length} chars, minimum {rules['description_short']['min_chars']}" if length else "missing"
            self._deduct(result, "description_short", detail)
        if length > rules["description_long"]["max_chars"]:
            self._deduct(
                result, "description_long", f"{length} chars, maximum {rules['description_long']['max_chars']}"
            )
        if _contains_any_term(description, rules["description_vague"]["terms"]):
            self._deduct(result, "description_vague")
        person_terms = rules["description_person"]["terms"]
        if _contains_any_term(_without_quoted_text(description), person_terms, flexible_spacing=False):
            self._deduct(result, "description_person")

    def _component_rules(self, result: PluginQualityScoreResult, inventory: PluginInventory) -> None:
        missing = [
            f"{member.type} '{report_text(member.name, 60)}'"
            for member in inventory.selected_components
            if member.type in {"agent", "command"}
            and not member.problem
            and not member.frontmatter_error
            and not _text(member.frontmatter.get("description"))
            and not (isinstance(member.config, dict) and _text(member.config.get("description")))
        ]
        if missing:
            rule = self.config["discoverability"]["component_description_missing"]
            points = min(rule["points"] * len(missing), rule["max_points"])
            self._deduct(result, "component_description_missing", _listed(missing), points=points)

    def _readme_rules(self, result: PluginQualityScoreResult, inventory: PluginInventory) -> None:
        readmes = sorted(
            path
            for path in inventory.source_files
            if len(path.parts) == 1 and path.name.casefold().partition(".")[0] == "readme"
        )
        if not readmes:
            self._deduct(result, "readme_missing")
            return
        markdown = next((path for path in readmes if path.suffix.casefold() in {".md", ".markdown"}), None)
        if markdown is None:
            return
        try:
            text = inventory._reader.read_text(PurePosixPath(markdown), CONTENT_DEDUP_MAX_FILE_BYTES)
        except (SecurePathError, OSError):
            return
        if not _contains_canonical_heading(text, self.config["reliability"]["readme_limitations_missing"]["headings"]):
            self._deduct(result, "readme_limitations_missing", report_text(markdown.name, 60))

    def _hook_rules(self, result: PluginQualityScoreResult, inventory: PluginInventory) -> set[str]:
        """Score loadable hooks and return the sources rejected by the manifest format."""
        manifest = inventory.selected_manifest.manifest_filename
        broad_events = set(self.config["efficiency"]["hook_matcher_broad"]["events"])
        unwrapped: set[str] = set()
        rejected_sources: set[str] = set()
        relative: set[str] = set()
        no_timeout: set[str] = set()
        broad: set[str] = set()
        for member in inventory.selected_components:
            # Frontmatter hooks ('<file>#hooks') belong to their skill or command and are not scored here.
            if member.type != "hook" or member.problem or not isinstance(member.config, dict) or not member.path:
                continue
            if member.path.endswith("#hooks"):
                continue
            if member.path != manifest and "hooks" not in member.config:
                # A mod's hooks file names its hooks module under "modules"; that list is not an event.
                if any(isinstance(value, list) for key, value in member.config.items() if key != "modules"):
                    unwrapped.add(report_text(member.path, 120))
                    rejected_sources.add(member.name)
                continue
            for event, group, matcher, index, handler in iter_hook_handlers(member.config):
                if not isinstance(handler, dict):
                    continue
                where = report_text(f"{member.name}#{event}[{group}].hooks[{index}]", 120)
                if handler.get("type") == "command":
                    if _relative_run_paths(_command_text(handler), ignore_rooted_script_arguments=True):
                        relative.add(where)
                    timeout = handler.get("timeout")
                    if isinstance(timeout, bool) or not isinstance(timeout, int | float):
                        no_timeout.add(where)
                narrowed = isinstance(handler.get("if"), str) and handler["if"].strip()
                if event in broad_events and (matcher is None or matcher.strip() in _MATCH_ALL) and not narrowed:
                    broad.add(where)
        for rule_id, places in (
            ("hooks_file_unwrapped", unwrapped),
            ("hook_without_plugin_root", relative),
            ("hook_timeout_missing", no_timeout),
            ("hook_matcher_broad", broad),
        ):
            if places:
                self._deduct(result, rule_id, _listed(places))
        return rejected_sources
