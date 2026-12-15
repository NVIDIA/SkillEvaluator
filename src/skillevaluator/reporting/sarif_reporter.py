# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SARIF reporter for CI security integrations.

Produces SARIF 2.1.0 output suitable for GitHub Code Scanning and other SARIF
consumers. Tier 1 findings with file locations are mapped to ``results``;
validators without structured findings are omitted.

Existing POSIX file names keep literal backslashes; Windows-style separators
are normalized when no such native file exists, matching GitHub annotations.
"""

from __future__ import annotations

import errno
import json
import os
import re
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from skillevaluator import __version__
from skillevaluator.constants import SKILL_MANIFEST_VARIANTS
from skillevaluator.reporting.base import ReporterBase
from skillevaluator.reporting.harness_compatibility import harness_compatibility
from skillevaluator.reporting.markdown import _markdown_inline_text
from skillevaluator.reporting.run_status import resolve_run_status

if TYPE_CHECKING:
    from collections.abc import Callable

    from skillevaluator.models import Finding, ValidationResult

    _ArtifactResolution = tuple[str | None, tuple[dict[str, Any], bool] | None]
    _ArtifactResolver = Callable[[str | None, Path | None], _ArtifactResolution]

_SARIF_SCHEMA = "https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json"
_TOOL_URI = "https://github.com/NVIDIA/SkillEvaluator"
_RULE_ID_PATTERN = re.compile(r"[^A-Za-z0-9._/-]+")
_SKILL_WIDE_NOTE = "This finding applies to the whole skill and is reported at its manifest."


def _sanitize_rule_component(value: str) -> str:
    """Return a SARIF-safe rule identifier fragment."""
    cleaned = _RULE_ID_PATTERN.sub("-", value.strip())
    return cleaned.strip("-") or "finding"


def _rule_id(validator_name: str, check_name: str) -> str:
    validator = _sanitize_rule_component(validator_name)
    check = _sanitize_rule_component(check_name)
    if check and check != validator:
        return f"{validator}/{check}"
    return validator


def _severity_to_level(severity: str) -> str:
    if severity in {"critical", "high"}:
        return "error"
    if severity == "medium":
        return "warning"
    return "note"


def _finding_severity_value(finding: Finding) -> str:
    severity = finding.severity
    if hasattr(severity, "value"):
        return str(severity.value).lower()
    return str(severity).lower()


def _rule_descriptor(finding: Finding, validator_name: str) -> dict[str, Any]:
    """Return a rule descriptor that is independent of any one finding.

    One descriptor is kept per rule ID, so it must not carry a finding's
    message: GitHub shows the rule description next to every result for the
    rule, and the last finding would describe all of them. Each result keeps
    its own ``message``.
    """
    rule_id = _rule_id(validator_name, finding.check_name)
    severity = _finding_severity_value(finding)
    return {
        "id": rule_id,
        "name": finding.check_name,
        "shortDescription": {"text": finding.check_name},
        "defaultConfiguration": {"level": _severity_to_level(severity)},
    }


def _positive_start_line(line_number: Any) -> int | None:
    """Return a SARIF-valid positive integer line number, else ``None``."""
    if isinstance(line_number, bool):
        return None
    if isinstance(line_number, str):
        stripped = line_number.strip()
        if not stripped:
            return None
        try:
            line_number = int(stripped)
        except ValueError:
            return None
    if isinstance(line_number, int) and line_number > 0:
        return line_number
    return None


def _resolve_for_reporting(path: Path) -> Path:
    """Resolve accessible paths while retaining the name of a cyclic artifact.

    Python 3.12's non-strict ``Path.resolve()`` still raises for link loops.
    Non-strict ``realpath`` can instead expand their suffix on each call, so
    detect loops strictly before falling back for missing path components.
    """
    suffix: list[str] = []
    while True:
        try:
            resolved = Path(os.path.realpath(path, strict=True))
        except OSError as exc:
            is_loop = exc.errno == errno.ELOOP or getattr(exc, "winerror", None) == 1921
            if is_loop and path.parent != path:
                suffix.append(path.name)
                path = path.parent
                continue
            resolved = path.absolute() if is_loop else Path(os.path.realpath(path))
        return Path(os.path.normpath(resolved.joinpath(*reversed(suffix))))


def _native_posix_path(file_path: str, scan_root: Path | None) -> Path | None:
    """Return *file_path* as given when its backslash is part of an existing POSIX file name.

    On POSIX a backslash is an ordinary file name character, so a tracked
    ``design\\notes.md`` must not be rewritten to ``design/notes.md``.
    """
    if os.sep != "/" or "\\" not in file_path:
        return None
    path = Path(file_path)
    if not path.is_absolute():
        if scan_root is None:
            return None
        candidate = scan_root / path
    else:
        candidate = path
    try:
        exists = os.path.lexists(candidate)
    except (OSError, ValueError):
        return None
    return path if exists else None


def _resolve_artifact_path(file_path: str, scan_root: Path | None) -> Path:
    """Resolve a validator file path against the scanned skill directory."""
    path = _native_posix_path(file_path, scan_root) or Path(file_path.replace("\\", "/"))
    if scan_root is not None and not path.is_absolute():
        return _resolve_for_reporting(scan_root / path)
    if path.is_absolute():
        return _resolve_for_reporting(path)
    return path


def _quote_uri_path(text: str, safe: str = "/:@") -> str:
    """Percent-encode a POSIX-style path for use in a URI.

    A file name that is not valid UTF-8 arrives with surrogate escapes; its
    original bytes are encoded (``caf\\udce9.md`` becomes ``caf%E9.md``).
    """
    try:
        octets = text.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        octets = text.encode("utf-8", "surrogatepass")
    return quote(octets, safe=safe)


def _relative_reference(normalized: str) -> str:
    """Return a relative URI reference whose first segment cannot read as a scheme."""
    uri = _quote_uri_path(normalized)
    # RFC 3986 section 4.2: a colon in the first segment would make
    # ``notes:v2.md`` parse as scheme ``notes``; a dot segment keeps it a path.
    if ":" in uri.split("/", 1)[0]:
        return f"./{uri}"
    return uri


def _file_uri(path: Path) -> str:
    """Return an absolute ``file:`` URI for a path outside the workspace."""
    posix = path.as_posix()
    if posix.startswith("//"):  # UNC: //server/share/...
        host, _, rest = posix[2:].partition("/")
        return f"file://{_quote_uri_path(host, safe='')}/{_quote_uri_path(rest)}"
    if posix.startswith("/"):
        return f"file://{_quote_uri_path(posix)}"
    return f"file:///{_quote_uri_path(posix)}"  # drive letter: C:/...


def _unresolved_artifact_path(file_path: str, scan_root: Path | None) -> Path | None:
    """Return the absolute path a finding names, without following its symlinks.

    ``None`` when the path has a ``..`` segment: after a symlinked directory
    that names a different file than the lexically normalized path would.
    """
    path = _native_posix_path(file_path, scan_root) or Path(file_path.replace("\\", "/"))
    if ".." in path.parts:
        return None
    if not path.is_absolute():
        if scan_root is None:
            return None
        path = _resolve_for_reporting(scan_root) / path
    return Path(os.path.normpath(path))


def _workspace_relative_path(
    path: Path,
    file_path: str,
    workspace_root: Path,
    scan_root: Path | None,
) -> Path | None:
    """Return the artifact path relative to the workspace root, or ``None``.

    The resolved path is tried first. A symlink inside the workspace whose
    target is outside it keeps the path of the link, which is what the
    finding is about.
    """
    root = _resolve_for_reporting(workspace_root)
    candidates = [_resolve_for_reporting(path)]
    unresolved = _unresolved_artifact_path(file_path, scan_root)
    if unresolved is not None:
        candidates.append(unresolved)
    for candidate in candidates:
        try:
            return candidate.relative_to(root)
        except ValueError:
            continue
    return None


def _normalize_artifact_uri(
    file_path: str,
    workspace_root: Path | None,
    scan_root: Path | None = None,
) -> str:
    """Return a URI-encoded SARIF artifact location.

    Paths inside the workspace become repository-relative references; other
    absolute paths become ``file:`` URIs.
    """
    path = _resolve_artifact_path(file_path, scan_root)
    # Windows paths can be rooted (``\\workspace\\...``) without a drive, in
    # which case ``is_absolute()`` is false until resolved.
    if workspace_root is not None and (path.is_absolute() or path.root):
        relative = _workspace_relative_path(path, file_path, workspace_root, scan_root)
        if relative is not None:
            return _relative_reference(relative.as_posix())
        return _file_uri(_resolve_for_reporting(path))
    if path.is_absolute():
        return _file_uri(path)
    return _relative_reference(path.as_posix())


def _skill_manifest(scan_root: Path) -> Path | None:
    """Return the scanned skill's manifest file, if it has one.

    Directory entries are matched by exact name so that a case-insensitive
    file system does not report ``SKILL.md`` for a checkout that has
    ``skill.md``; the URI must name the file as the repository stores it.
    """
    try:
        names = {entry.name for entry in os.scandir(scan_root) if entry.is_file()}
    except OSError:
        return None
    for variant in SKILL_MANIFEST_VARIANTS:
        if variant in names:
            return scan_root / variant
    return None


def _names_skill_root(file_path: str, scan_root: Path) -> bool:
    """Return whether *file_path* is the scanned skill directory itself."""
    try:
        path = _resolve_artifact_path(file_path, scan_root)
        return path.is_dir() and _resolve_for_reporting(path) == _resolve_for_reporting(scan_root)
    except OSError:
        return False


def _skill_wide_location(
    workspace_root: Path | None,
    scan_root: Path,
) -> tuple[dict[str, Any], bool]:
    """Return the location for a finding about the skill as a whole.

    GitHub annotates and fingerprints a result only at a file and line, so the
    finding is reported at line 1 of the skill manifest when the skill has
    one. The second value says whether that anchor was used, so the result's
    message can keep the finding's wider scope visible.
    """
    manifest = _skill_manifest(scan_root)
    if manifest is None:
        uri = _normalize_artifact_uri(".", workspace_root, scan_root)
        return {"physicalLocation": {"artifactLocation": {"uri": uri}}}, False
    uri = _normalize_artifact_uri(manifest.name, workspace_root, scan_root)
    return {"physicalLocation": {"artifactLocation": {"uri": uri}, "region": {"startLine": 1}}}, True


def _locating_path(finding: Finding, scan_root: Path | None) -> tuple[str, Path | None]:
    """Return the path and the scan root a finding's file is located from.

    A finding carried from one skill of a folder names its file by a ``[skill]``
    label. It also records the skill's folder under the scan root and its own
    file under that skill, so it is located as if that skill had been scanned
    alone.
    """
    metadata = finding.metadata if isinstance(finding.metadata, dict) else {}
    skill_path = metadata.get("collection_skill_path")
    if scan_root is None or not isinstance(skill_path, str):
        return finding.file_path, scan_root
    return metadata.get("artifact_path") or "", scan_root / skill_path


def _physical_location(
    finding: Finding,
    resolve_artifact: _ArtifactResolver,
    scan_root: Path | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Return the result location and whether it is a skill-manifest anchor.

    GitHub Code Scanning displays a result only when it has a location. A
    finding without a file, or one that names the skill directory itself,
    describes the scanned skill as a whole, so it is reported at the skill
    when that is known.
    """
    file_path, scan_root = _locating_path(finding, scan_root)
    artifact_uri, skill_wide_location = resolve_artifact(file_path, scan_root)
    if skill_wide_location is not None:
        return skill_wide_location
    if artifact_uri is None:
        return None, False
    location: dict[str, Any] = {
        "artifactLocation": {
            "uri": artifact_uri,
        },
    }
    start_line = _positive_start_line(finding.line_number)
    if start_line is not None:
        region: dict[str, Any] = {"startLine": start_line}
        if finding.line_content:
            region["snippet"] = {"text": finding.line_content}
        location["region"] = region
    return {"physicalLocation": location}, False


def _result_from_finding(
    finding: Finding,
    validator_name: str,
    resolve_artifact: _ArtifactResolver,
    scan_root: Path | None = None,
) -> dict[str, Any]:
    severity = _finding_severity_value(finding)
    location, skill_wide = _physical_location(finding, resolve_artifact, scan_root)
    message = f"{finding.message} {_SKILL_WIDE_NOTE}" if skill_wide else finding.message
    result: dict[str, Any] = {
        "ruleId": _rule_id(validator_name, finding.check_name),
        "level": _severity_to_level(severity),
        "message": {"text": message},
    }
    if finding.suggestion:
        suggestion = finding.suggestion
        if finding.check_name.startswith("quality_"):
            message = _markdown_inline_text(message)
            suggestion = _markdown_inline_text(suggestion)
        result["message"]["markdown"] = f"{message}\n\n**Suggestion:** {suggestion}"
    if location is not None:
        result["locations"] = [location]
    properties: dict[str, Any] = {
        "category": finding.category,
        "validator": validator_name,
        "checkName": finding.check_name,
        "severity": severity,
    }
    if finding.metadata:
        properties["metadata"] = finding.metadata
    result["properties"] = properties
    return result


def _collect_incomplete_scans(results: list[ValidationResult]) -> list[str]:
    scans: list[str] = []
    for result in results:
        for tool in result.incomplete_scans:
            if tool not in scans:
                scans.append(tool)
    return scans


def _build_invocation(results: list[ValidationResult]) -> dict[str, Any]:
    incomplete_scans = _collect_incomplete_scans(results)
    invocation: dict[str, Any] = {
        "executionSuccessful": not incomplete_scans,
        "endTimeUtc": datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }
    if incomplete_scans:
        invocation["toolExecutionNotifications"] = [
            {
                "descriptor": {"id": f"incomplete/{tool}"},
                "level": "error",
                "message": {"text": f"{tool} scan did not complete"},
            }
            for tool in incomplete_scans
        ]
    return invocation


def merge_catalog_sarif_documents(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-skill SARIF payloads into one upload-ready document.

    GitHub Code Scanning rejects SARIF with more than 20 runs, so child reports
    are folded into a single run with combined rules and results.
    """
    rules: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    invocations: list[dict[str, Any]] = []
    driver: dict[str, Any] = {
        "name": "SkillEvaluator",
        "informationUri": _TOOL_URI,
    }

    for payload in documents:
        for run in payload.get("runs", []):
            run_driver = run.get("tool", {}).get("driver", {})
            if run_driver.get("name"):
                driver["name"] = run_driver["name"]
            if run_driver.get("informationUri"):
                driver["informationUri"] = run_driver["informationUri"]
            if run_driver.get("version"):
                driver["version"] = run_driver["version"]
            for rule in run_driver.get("rules", []):
                rules[rule["id"]] = rule
            results.extend(run.get("results", []))
            invocations.extend(run.get("invocations", []))

    merged_run: dict[str, Any] = {
        "tool": {
            "driver": {
                **driver,
                "rules": sorted(rules.values(), key=lambda item: item["id"]),
            }
        },
        "results": results,
        "automationDetails": {"id": "/skillevaluator/catalog"},
    }
    if invocations:
        merged_run["invocations"] = invocations
    return {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [merged_run],
    }


class SARIFReporter(ReporterBase):
    """SARIF 2.1.0 export for security scanning integrations."""

    def __init__(
        self,
        *,
        indent: int | None = 2,
        include_timestamp: bool = True,
        workspace_root: Path | None = None,
        scan_root: Path | None = None,
    ) -> None:
        self.indent = indent
        self.include_timestamp = include_timestamp
        self.workspace_root = workspace_root
        self.scan_root = scan_root

    @property
    def name(self) -> str:
        return "sarif"

    @property
    def description(self) -> str:
        return "SARIF 2.1.0 for GitHub Code Scanning and SARIF consumers"

    def render(self, result: ValidationResult) -> str:
        return self.render_all([result])

    def render_all(self, results: list[ValidationResult]) -> str:
        rules: dict[str, dict[str, Any]] = {}
        sarif_results: list[dict[str, Any]] = []
        workspace_root = self.workspace_root
        scan_root = self.scan_root

        @cache
        def resolve_artifact(file_path: str | None, finding_scan_root: Path | None) -> _ArtifactResolution:
            if finding_scan_root is not None and (not file_path or _names_skill_root(file_path, finding_scan_root)):
                return None, _skill_wide_location(workspace_root, finding_scan_root)
            if not file_path:
                return None, None
            return _normalize_artifact_uri(file_path, workspace_root, finding_scan_root), None

        for result in results:
            validator_name = result.validator_name or "UNKNOWN"
            for finding in result.findings:
                rule = _rule_descriptor(finding, validator_name)
                rules[rule["id"]] = rule
                sarif_results.append(_result_from_finding(finding, validator_name, resolve_artifact, scan_root))

        run: dict[str, Any] = {
            "tool": {
                "driver": {
                    "name": "SkillEvaluator",
                    "informationUri": _TOOL_URI,
                    "version": __version__,
                    "rules": sorted(rules.values(), key=lambda item: item["id"]),
                }
            },
            "results": sarif_results,
            "properties": {"status": resolve_run_status(results).headline.value},
        }
        if compatibility := harness_compatibility(results):
            run["properties"]["harness_compatibility"] = compatibility
        if self.include_timestamp or _collect_incomplete_scans(results):
            run["invocations"] = [_build_invocation(results)]

        document: dict[str, Any] = {
            "$schema": _SARIF_SCHEMA,
            "version": "2.1.0",
            "runs": [run],
        }
        return json.dumps(document, indent=self.indent, default=str, allow_nan=False)

    def get_file_extension(self) -> str:
        return ".sarif.json"
