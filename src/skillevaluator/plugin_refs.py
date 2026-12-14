# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic normalization for public plugin dependency references."""

from __future__ import annotations

import re
import site
import sys
from dataclasses import dataclass
from functools import cache
from importlib.metadata import distributions
from typing import Any

DEFAULT_MANIFEST_REF_SOURCES = ("github", "git")
PLUGIN_REF_SOURCES = ("github", "gitlab", "git")
MCP_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"
_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"


def _installed_names(group: str) -> set[str]:
    """Read entry-point names from distributions installed in active Python site directories."""
    sites = set(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        sites.add(site.getusersitepackages())
    # Default discovery also searches the current checkout and arbitrary PYTHONPATH entries.
    installed: set[str] = set()
    for distribution in distributions(path=sorted(sites.intersection(sys.path))):
        try:
            points = distribution.entry_points.select(group=group)
        except (OSError, TypeError, ValueError):
            # Ignore unreadable or malformed metadata from this distribution.
            continue
        installed.update(point.name for point in points)
    return installed


@cache
def manifest_ref_sources() -> tuple[str, ...]:
    names = _installed_names("skillevaluator.plugin_ref_sources")
    installed = {name for name in names if re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name)}
    return (*DEFAULT_MANIFEST_REF_SOURCES, *sorted(installed.difference(DEFAULT_MANIFEST_REF_SOURCES)))


@cache
def gitlab_ref_host() -> str | None:
    """Return the single trusted host for GitLab references, or None for conflicting or malformed declarations."""
    hosts = {name.lower() for name in _installed_names("skillevaluator.plugin_ref_hosts.gitlab")}
    if not hosts:
        return "gitlab.com"
    if len(hosts) != 1:
        return None
    host = hosts.pop()
    return host if re.fullmatch(rf"{_HOST_LABEL}(?:\.{_HOST_LABEL})*", host) else None


@dataclass(frozen=True)
class DuplicateRefGroup:
    """References that identify the same plugin dependency."""

    canonical_id: str
    occurrences: list[Any]


def _canonical_repo(source: str, repo: str) -> str:
    # An extension's repository identifier can be case-sensitive and may literally end in ".git".
    if source not in PLUGIN_REF_SOURCES and source in manifest_ref_sources():
        return repo
    return repo.lower().removesuffix(".git")


def normalize_ref(ref: Any) -> str | None:
    """Normalize string and selector refs without fetching remote content."""
    if isinstance(ref, str):
        value = ref.strip()
        if not value:
            return None
        segments = [segment.strip() for segment in value.split("::")]
        if len(segments) == 4 and all(segments):
            source, repo, dependency_type, name = segments
            # Drop empty name segments ("shared/", "t//shared") as the selector form does,
            # so both spellings of one dependency share one canonical id.
            name = "/".join(part for part in name.split("/") if part) or name
            source = source.lower()
            return f"{source}::{_canonical_repo(source, repo)}::{dependency_type.lower()}::{name}"
        return value

    if isinstance(ref, dict):
        source, repo, ref_path = ref.get("source"), ref.get("repo"), ref.get("path")
    else:
        source, repo, ref_path = (
            getattr(ref, "source", None),
            getattr(ref, "repo", None),
            getattr(ref, "path", None),
        )
    if not all(isinstance(value, str) for value in (source, repo, ref_path)):
        return None
    source = source.strip().lower()
    repo = _canonical_repo(source, repo.strip())
    segments = [segment for segment in ref_path.strip().split("/") if segment]
    if not source or not repo or not segments:
        return None
    dependency_type = segments[0].lower()
    name = "/".join(segments[1:])
    return f"{source}::{repo}::{dependency_type}::{name}"


def find_duplicate_refs(refs: list[Any] | None) -> list[DuplicateRefGroup]:
    """Return duplicate groups in stable first-appearance order."""
    groups: dict[str, list[Any]] = {}
    order: list[str] = []
    for ref in refs or []:
        canonical = normalize_ref(ref)
        if canonical is None:
            continue
        if canonical not in groups:
            groups[canonical] = []
            order.append(canonical)
        groups[canonical].append(ref)
    return [DuplicateRefGroup(value, groups[value]) for value in order if len(groups[value]) > 1]
