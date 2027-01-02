# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GitLab Code Quality JSON reporter.

Writes a Code Climate-compatible JSON array that GitLab imports with
``artifacts:reports:codequality``. Each structured finding is one object;
incomplete scanners and blocking gate failures are objects too. Passing
successes and clean skips are omitted. An empty run still writes ``[]``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from skillevaluator.reporting.base import ReporterBase, get_skip_reason, is_cleanly_skipped, passes_required_gate
from skillevaluator.reporting.run_status import Status, result_status
from skillevaluator.reporting.sarif_reporter import (
    _finding_severity_value,
    _locating_path,
    _names_skill_root,
    _positive_start_line,
    _resolve_artifact_path,
    _resolve_for_reporting,
    _skill_manifest,
    _workspace_relative_path,
)
from skillevaluator.utils.redaction import redact_printable_text

if TYPE_CHECKING:
    from skillevaluator.models import Finding, ValidationResult

_ENGINE_NAME = "SkillEvaluator"
_DESCRIPTION_MAX = 4000
_FALLBACK_PATH = "SKILL.md"
_SEVERITY_MAP = {
    "critical": "blocker",
    "high": "critical",
    "medium": "major",
    "low": "minor",
    "info": "info",
}


def _utf8_text(value: object) -> str:
    """Return *value* as text, writing lone surrogates as backslash escapes."""
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value
    else:
        text = str(value)
    try:
        return text.encode("utf-8", "surrogateescape").decode("utf-8", "backslashreplace")
    except UnicodeEncodeError:
        return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _clean_text(value: object, *, max_len: int = _DESCRIPTION_MAX) -> str:
    return redact_printable_text(_utf8_text(value), max_len=max_len)


def _strip_dot_slash(path: str) -> str:
    while path.startswith("./"):
        path = path[2:]
    return "" if path in {".", ""} else path


def _plain_posix(path: Path) -> str:
    return _strip_dot_slash(path.as_posix())


def _relative_file_path(
    file_path: object,
    workspace_root: Path | None,
    scan_root: Path | None,
) -> str:
    """Return a repository-relative POSIX path with no ``./`` prefix."""
    if not isinstance(file_path, str) or not file_path:
        return ""
    path = _resolve_artifact_path(file_path, scan_root)
    if workspace_root is not None and (path.is_absolute() or path.root):
        relative = _workspace_relative_path(path, file_path, workspace_root, scan_root)
        if relative is not None:
            return _plain_posix(relative)
    if scan_root is not None:
        try:
            return _plain_posix(_resolve_for_reporting(path).relative_to(_resolve_for_reporting(scan_root)))
        except ValueError:
            pass
    replaced = _strip_dot_slash(file_path.replace("\\", "/"))
    if path.is_absolute() or path.root:
        if replaced and not Path(replaced).is_absolute() and not Path(replaced).root:
            return replaced
        return path.name
    return replaced


def _anchor_path(workspace_root: Path | None, scan_root: Path | None) -> tuple[str, bool]:
    """Return ``(path, anchored_at_manifest)`` for skill-wide and synthetic issues."""
    if scan_root is None:
        return _FALLBACK_PATH, False
    manifest = _skill_manifest(scan_root)
    if manifest is not None:
        relative = _relative_file_path(manifest.name, workspace_root, scan_root)
        return relative or manifest.name, True
    relative = _relative_file_path(str(scan_root), workspace_root, scan_root)
    if relative:
        return relative, False
    if workspace_root is not None:
        workspace_relative = _workspace_relative_path(
            _resolve_for_reporting(scan_root), str(scan_root), workspace_root, scan_root
        )
        if workspace_relative is not None:
            text = _plain_posix(workspace_relative)
            if text:
                return text, False
    return scan_root.name or _FALLBACK_PATH, False


def _finding_location(
    finding: Finding,
    workspace_root: Path | None,
    scan_root: Path | None,
) -> tuple[str, int | None]:
    located_path, located_root = _locating_path(finding, scan_root)
    skill_wide = (not located_path) or (located_root is not None and _names_skill_root(located_path, located_root))
    if skill_wide:
        path, anchored = _anchor_path(workspace_root, located_root or scan_root)
        return path or _FALLBACK_PATH, (1 if anchored else None)
    path = _relative_file_path(located_path, workspace_root, located_root)
    if not path:
        path, anchored = _anchor_path(workspace_root, located_root or scan_root)
        return path or _FALLBACK_PATH, (1 if anchored else _positive_start_line(finding.line_number))
    return path, _positive_start_line(finding.line_number)


def _fingerprint(*parts: object) -> str:
    identity = "\x1f".join("" if part is None else str(part) for part in parts)
    digest = hashlib.sha256(identity.encode("utf-8", "surrogatepass"), usedforsecurity=False).hexdigest()[:20]
    return f"SEO-{digest}"


def _mapped_severity(finding: Finding) -> str:
    return _SEVERITY_MAP.get(_finding_severity_value(finding), "major")


def _issue(
    *,
    description: str,
    check_name: str,
    fingerprint: str,
    severity: str,
    path: str,
    begin: int | None,
) -> dict[str, Any]:
    location: dict[str, Any] = {"path": path or _FALLBACK_PATH}
    if begin is not None:
        location["lines"] = {"begin": begin}
    return {
        "description": _clean_text(description),
        "check_name": _clean_text(check_name, max_len=256) or "finding",
        "fingerprint": fingerprint,
        "severity": severity,
        "location": location,
        "engine_name": _ENGINE_NAME,
    }


def _finding_description(finding: Finding) -> str:
    message = finding.message or ""
    if finding.suggestion:
        return f"{message}\nSuggestion: {finding.suggestion}"
    return message


def _incomplete_reason(result: ValidationResult, tool: str) -> str:
    needle = tool.casefold()
    for text in (*result.warnings, *result.errors):
        if isinstance(text, str) and needle in text.casefold():
            return text
    return f"{tool} scan did not complete"


def _failure_reason(result: ValidationResult) -> str:
    if result.errors:
        return result.errors[0]
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    payload = metadata.get("agent_eval")
    if isinstance(payload, dict) and payload.get("execution_status") == "succeeded" and payload.get("verdict"):
        return f"Tier 3 verdict {str(payload['verdict']).upper()} does not pass the required gate"
    provenance = payload.get("provenance") if isinstance(payload, dict) else None
    if metadata.get("skip_reason") or result.warnings or (isinstance(provenance, dict) and provenance.get("message")):
        return get_skip_reason(result)
    return "failed"


def _gating(result: ValidationResult) -> dict | None:
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    gating = metadata.get("gating")
    return gating if isinstance(gating, dict) else None


def _issues_for_result(
    result: ValidationResult,
    workspace_root: Path | None,
    scan_root: Path | None,
) -> list[dict[str, Any]]:
    if is_cleanly_skipped(result) and result_status(result) == Status.SKIPPED:
        return []

    issues: list[dict[str, Any]] = []
    validator = result.validator_name or "check"
    for finding in result.findings:
        path, begin = _finding_location(finding, workspace_root, scan_root)
        issues.append(
            _issue(
                description=_finding_description(finding),
                check_name=finding.check_name or validator,
                fingerprint=finding.occurrence_id,
                severity=_mapped_severity(finding),
                path=path,
                begin=begin,
            )
        )

    anchor, _anchored = _anchor_path(workspace_root, scan_root)
    for tool in result.incomplete_scans:
        reason = _incomplete_reason(result, tool)
        check_name = f"incomplete/{tool}"
        issues.append(
            _issue(
                description=reason,
                check_name=check_name,
                fingerprint=_fingerprint(check_name, reason, anchor, validator),
                severity="major",
                path=anchor,
                begin=None,
            )
        )

    gating = _gating(result)
    advisory = gating is not None and not gating.get("blocking", True)
    if not advisory:
        for index, message in enumerate(result.gate_failures):
            issues.append(
                _issue(
                    description=message,
                    check_name="gate_failure",
                    fingerprint=_fingerprint("gate_failure", message, anchor, validator, index),
                    severity="critical",
                    path=anchor,
                    begin=None,
                )
            )
        if (
            not passes_required_gate(result)
            and not result.gate_failures
            and not result.incomplete_scans
            and not result.findings
        ):
            reason = _failure_reason(result)
            issues.append(
                _issue(
                    description=reason,
                    check_name="gate_failure",
                    fingerprint=_fingerprint("gate_failure", reason, anchor, validator),
                    severity="critical",
                    path=anchor,
                    begin=None,
                )
            )
    return issues


class CodeQualityReporter(ReporterBase):
    """GitLab Code Quality JSON export."""

    def __init__(
        self,
        *,
        workspace_root: Path | None = None,
        scan_root: Path | None = None,
    ) -> None:
        self.workspace_root = workspace_root
        self.scan_root = scan_root

    @property
    def name(self) -> str:
        return "codequality"

    @property
    def description(self) -> str:
        return "GitLab Code Quality JSON for merge-request code quality reports"

    def render(self, result: ValidationResult) -> str:
        return self.render_all([result])

    def render_all(self, results: list[ValidationResult]) -> str:
        issues = [
            issue for result in results for issue in _issues_for_result(result, self.workspace_root, self.scan_root)
        ]
        return json.dumps(issues, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    def get_file_extension(self) -> str:
        return ".codequality.json"
