# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load and draft content-pinned hook review waivers."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType

import yaml

from skillevaluator.utils.path_security import canonicalize_trusted_root_alias
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot, lstat_walk, stat_is_link_or_reparse
from skillevaluator.utils.structured_data import StructuredDataError, load_bounded_json, load_bounded_yaml

SKILLSPECTOR_HOOK_UNVERIFIED_CHECK = "skillspector_hook_payload_unverified"
_MAX_WAIVER_BYTES = 1024 * 1024
_MAX_REPORT_BYTES = 32 * 1024 * 1024
_MAX_REPORT_ITEMS = 200_000
_MAX_WAIVERS = 32
_MAX_PAYLOAD_FILES = 512
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_WAIVER_FIELDS = frozenset(
    {"id", "manifest", "manifest_sha256", "artifact_sha256", "payload", "reason", "owner", "created", "expires"}
)


@dataclass(frozen=True)
class HookWaiver:
    """A review bound to a manifest and exact packaged artifact contents."""

    id: str
    manifest: str
    manifest_sha256: str
    artifact_sha256: str
    payload: Mapping[str, str]
    reason: str
    owner: str
    created: date
    expires: date


def _text_field(value: object, label: str, *, minimum_length: int = 1) -> str:
    if isinstance(value, str) and len(value.strip()) >= minimum_length:
        return value.strip()
    raise ValueError(f"{label} must be a string with at least {minimum_length} non-padding characters")


def _path_field(value: object, label: str) -> str:
    if not isinstance(value, str) or value != value.strip() or any(marker in value for marker in ("\\", ":", "!/")):
        raise ValueError(f"{label} must be a canonical relative POSIX path")
    path = PurePosixPath(value)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != value
        or any(unicodedata.category(character) == "Cc" for character in value)
    ):
        raise ValueError(f"{label} must be a canonical relative POSIX path")
    return value


def _sha256_field(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{label} must be 64 lowercase hexadecimal characters")
    return value


def _date_field(value: object, label: str) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{label} must be a date (YYYY-MM-DD)") from exc
        if parsed.isoformat() == value:
            return parsed
    raise ValueError(f"{label} must be a date (YYYY-MM-DD)")


def _payload_field(value: object, manifest: str, label: str) -> Mapping[str, str]:
    if not isinstance(value, list) or len(value) > _MAX_PAYLOAD_FILES:
        raise ValueError(f"{label} must be a list of at most {_MAX_PAYLOAD_FILES} files")
    payload: dict[str, str] = {}
    for index, entry in enumerate(value):
        location = f"{label}[{index}]"
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise ValueError(f"{location} must contain only path and sha256")
        path = _path_field(entry["path"], f"{location}.path")
        if path == manifest or path in payload:
            raise ValueError(f"{location}.path duplicates a manifest or payload path")
        payload[path] = _sha256_field(entry["sha256"], f"{location}.sha256")
    return MappingProxyType(dict(sorted(payload.items())))


def _parse_waiver(entry: object, index: int, today: date) -> HookWaiver:
    label = f"waivers[{index}]"
    if not isinstance(entry, dict):
        raise ValueError(f"{label} must be a mapping")
    missing = _WAIVER_FIELDS - entry.keys()
    if missing:
        raise ValueError(f"{label} is missing: {', '.join(sorted(missing))}")
    if entry.keys() - _WAIVER_FIELDS:
        raise ValueError(f"{label} contains unsupported fields")

    created = _date_field(entry["created"], f"{label}.created")
    expires = _date_field(entry["expires"], f"{label}.expires")
    if created > today or expires < created:
        raise ValueError(f"{label}.created cannot be in the future, and expires cannot be before created")
    manifest = _path_field(entry["manifest"], f"{label}.manifest path")
    return HookWaiver(
        id=_text_field(entry["id"], f"{label}.id"),
        manifest=manifest,
        manifest_sha256=_sha256_field(entry["manifest_sha256"], f"{label}.manifest_sha256"),
        artifact_sha256=_sha256_field(entry["artifact_sha256"], f"{label}.artifact_sha256"),
        payload=_payload_field(entry["payload"], manifest, f"{label}.payload"),
        reason=_text_field(entry["reason"], f"{label}.reason", minimum_length=8),
        owner=_text_field(entry["owner"], f"{label}.owner", minimum_length=2),
        created=created,
        expires=expires,
    )


def _read_review_file(path: Path, *, label: str, max_bytes: int) -> bytes:
    try:
        absolute = canonicalize_trusted_root_alias(path.absolute())
        normalized = Path(os.path.normpath(absolute))
        anchor = Path(normalized.anchor)
        relative = normalized.relative_to(anchor)
        linked_component = None
        if ".." in absolute.parts:
            # Inspect only real ancestors before checking a path with canceled segments.
            linked_component = next(
                (parent.name for parent in reversed(absolute.parents) if stat_is_link_or_reparse(parent.lstat())), None
            )
        if linked_component is None:
            walk = lstat_walk(anchor, relative)
            if walk.outcome == "link" and walk.failing_index is not None:
                linked_component = relative.parts[walk.failing_index]
        if linked_component is not None:
            raise ValueError(
                f"cannot securely read the {label} because path component {linked_component!r} "
                "is a symlink or reparse point. Use a direct path."
            )
        with SecureRoot(anchor) as root:
            data, _ = root.read_bytes(relative, max_bytes)
    except (OSError, SecurePathError) as exc:
        raise ValueError(
            f"cannot securely read the {label} as a regular file of at most {max_bytes // 2**20} MiB"
        ) from exc
    return data


def load_hook_waivers(path: Path) -> tuple[HookWaiver, ...]:
    """Read one explicitly supplied approval file or raise ValueError.

    Expired waivers still load for reporting. A consumer may apply a matching
    waiver through its expiry date in UTC.
    """
    data = _read_review_file(path, label="hook waiver file", max_bytes=_MAX_WAIVER_BYTES)
    try:
        document = load_bounded_yaml(data.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError("hook waiver file must be valid UTF-8") from exc
    except StructuredDataError as exc:
        raise ValueError(f"invalid hook waiver YAML: {exc}") from exc

    if not isinstance(document, dict) or set(document) != {"version", "waivers"}:
        raise ValueError("hook waiver file must contain only version and waivers")
    if type(document["version"]) is not int or document["version"] != 1:
        raise ValueError("hook waiver file version must be 1")
    entries = document["waivers"]
    if not isinstance(entries, list) or len(entries) > _MAX_WAIVERS:
        raise ValueError(f"waivers must be a list of at most {_MAX_WAIVERS} entries")

    today = datetime.now(UTC).date()
    waivers = tuple(_parse_waiver(entry, index, today) for index, entry in enumerate(entries))
    if len({waiver.id for waiver in waivers}) != len(waivers):
        raise ValueError("waivers contain a duplicate id")
    return waivers


def render_hook_waiver_draft(report_path: Path) -> str:
    """Copy verified package pins from a saved report into an unapproved draft."""
    raw = _read_review_file(report_path, label="JSON report", max_bytes=_MAX_REPORT_BYTES)
    try:
        # One validator's findings can exceed the default collection limit.
        # Bound report collections by the same budget as the full document.
        report = load_bounded_json(
            raw.decode("utf-8"),
            max_tokens=_MAX_REPORT_ITEMS,
            max_collection_items=_MAX_REPORT_ITEMS,
            max_nodes=_MAX_REPORT_ITEMS,
            unique_keys=True,
        )
    except UnicodeDecodeError as exc:
        raise ValueError("JSON report must be valid UTF-8") from exc
    if not isinstance(report, dict) or not isinstance(results := report.get("results"), list):
        raise ValueError("Expected a SkillEvaluator JSON report with a results list.")

    drafts: list[dict] = []
    manifests: set[str] = set()
    for result in results:
        if not isinstance(result, dict) or not isinstance(findings := result.get("findings"), list):
            raise ValueError("Expected a findings list on each report result.")
        for finding in findings:
            if not isinstance(finding, dict):
                raise ValueError("Expected a mapping for each report finding.")
            if finding.get("check_name") != SKILLSPECTOR_HOOK_UNVERIFIED_CHECK:
                continue
            if len(drafts) >= _MAX_WAIVERS:
                raise ValueError(f"A waiver file supports at most {_MAX_WAIVERS} manifests.")
            waiver_id = f"hook-review-{len(drafts) + 1}"
            manifest = _path_field(finding.get("file_path"), f"{waiver_id}.manifest")
            if manifest in manifests or re.match(r"^\[[^\]]+\] ", manifest):
                raise ValueError("Use a JSON report with one unambiguous packaged-root finding per hook manifest.")
            metadata = finding.get("metadata")
            if not isinstance(metadata, dict) or metadata.get("coverage_problems", []) != []:
                raise ValueError(f"Fix the coverage problems for {manifest!r} before drafting a waiver.")
            payload = _payload_field(metadata.get("payload"), manifest, f"{waiver_id}.payload")
            if not payload:
                raise ValueError(f"Drafting a waiver for {manifest!r} requires at least one pinned hook script.")
            manifests.add(manifest)
            drafts.append(
                {
                    "id": waiver_id,
                    "manifest": manifest,
                    "manifest_sha256": _sha256_field(metadata.get("manifest_sha256"), f"{waiver_id}.manifest_sha256"),
                    "artifact_sha256": _sha256_field(metadata.get("artifact_sha256"), f"{waiver_id}.artifact_sha256"),
                    "payload": [{"path": path, "sha256": digest} for path, digest in payload.items()],
                    "reason": "",
                    "owner": "",
                    "created": "",
                    "expires": "",
                }
            )
    if not drafts:
        raise ValueError("The report contains no hook review findings.")

    draft = yaml.safe_dump({"version": 1, "waivers": drafts}, sort_keys=False)
    # Keep the generated document within the approval reader's original limits.
    limit_message = "The draft exceeds the hook waiver file limits"
    if len(draft.encode("utf-8")) > _MAX_WAIVER_BYTES:
        raise ValueError(f"{limit_message}: output is larger than 1 MiB.")
    try:
        load_bounded_yaml(draft)
    except StructuredDataError as exc:
        raise ValueError(f"{limit_message}: {exc}") from exc
    return draft
