# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate explicit contact fields: ownership contacts, which get no exemption, and a plugin's author email."""

from __future__ import annotations

import re
from collections.abc import Set as AbstractSet
from pathlib import Path

import yaml
from yaml.events import AliasEvent
from yaml.nodes import MappingNode, ScalarNode

from skillevaluator.constants import (
    PLUGIN_AGENT_PLUGINS_V1_MANIFEST_TYPE,
    PLUGIN_OPENCLAW_MANIFEST_TYPE,
    SKILL_MANIFEST_VARIANTS,
)
from skillevaluator.plugin_formats import declares_agent_plugins_schema, parse_manifest_text
from skillevaluator.plugin_manifest import (
    manifest_relative_path,
    manifest_root_for,
    manifest_type_for_relative_path,
)
from skillevaluator.utils.structured_data import StructuredDataError, load_bounded_yaml
from skillevaluator.validators.frontmatter_parser import FRONTMATTER_PATTERN

_EMAIL = r"[^<>@\s]+@[^<>@\s]+\.[A-Za-z]{2,}"
_CONTACT = re.compile(rf"(?P<email>{_EMAIL})|[^<>\n]+ <(?P<named_email>{_EMAIL})>", re.ASCII)


def ownership_email_spans(file_path: Path, content: str) -> dict[int, list[tuple[int, int]]]:
    """Return source spans for single-line metadata.pic/email contact values.

    Only literal, unambiguous YAML scalars qualify. Invalid or oversized YAML,
    aliases, merged keys, block scalars and prose retain ordinary email policy.
    Spans, rather than whole lines or values, keep adjacent fields independent.
    """
    if file_path.name not in SKILL_MANIFEST_VARIANTS:
        return {}
    match = FRONTMATTER_PATTERN.match(content)
    # YAML source begins on file line 2.
    return _contact_spans(match[1], "metadata", {"pic", "email"}, first_line=2) if match else {}


def plugin_author_email_spans(file_path: Path, content: str, scan_root: Path) -> dict[int, list[tuple[int, int]]]:
    """Return the source span of ``author.email`` in the plugin manifest at *scan_root*.

    The field attributes the plugin to its author, as ``metadata.author`` does for
    a skill, and ``agent_plugin.yaml`` requires it. An OpenClaw manifest has no
    author, and a ``plugin.json`` without an Agent Plugins ``$schema`` may be anything.
    """
    relative = manifest_relative_path(file_path)
    manifest_type = manifest_type_for_relative_path(relative) if relative else None
    if manifest_type in (None, PLUGIN_OPENCLAW_MANIFEST_TYPE) or (
        scan_root not in (manifest_root_for(file_path), file_path)
    ):
        return {}
    try:
        data = parse_manifest_text(manifest_type, content)
    except StructuredDataError:
        return {}
    if manifest_type == PLUGIN_AGENT_PLUGINS_V1_MANIFEST_TYPE and not declares_agent_plugins_schema(data):
        return {}
    # JSON is read as YAML, which reports positions but rejects JSON's tabs.
    return _contact_spans(content.replace("\t", " "), "author", {"email"}, first_line=1)


def _contact_spans(
    raw: str, section: str, fields: AbstractSet[str], *, first_line: int
) -> dict[int, list[tuple[int, int]]]:
    """Return the spans of the literal addresses in *fields* of the top-level mapping *section*."""
    if len(raw) > 65_536:
        return {}
    try:
        load_bounded_yaml(raw)
        if any(isinstance(event, AliasEvent) or getattr(event, "anchor", None) for event in yaml.parse(raw)):
            return {}
        root = yaml.compose(raw, Loader=yaml.SafeLoader)
    except (StructuredDataError, yaml.YAMLError, RecursionError):
        return {}
    if not isinstance(root, MappingNode):
        return {}
    spans: dict[int, list[tuple[int, int]]] = {}
    for key, mapping in root.value:
        if not isinstance(key, ScalarNode) or key.value != section or not isinstance(mapping, MappingNode):
            continue
        for field, value in mapping.value:
            if (
                not isinstance(field, ScalarNode)
                or field.value not in fields
                or not isinstance(value, ScalarNode)
                or value.tag != "tag:yaml.org,2002:str"
                or value.style in {"|", ">"}
                or value.start_mark.line != value.end_mark.line
                or not _CONTACT.fullmatch(value.value)
            ):
                continue
            # Escaped/multiline contacts remain ordinary PII unless the
            # literal email is present here.
            contact = _CONTACT.fullmatch(value.value)
            assert contact is not None
            source = raw[value.start_mark.index : value.end_mark.index]
            email = contact["email"] or contact["named_email"]
            offset = source.find(email)
            if offset >= 0:
                # Count lines as the scan does: to YAML, U+2028 also ends one.
                before = raw[: value.start_mark.index + offset]
                start = len(before) - (before.rfind("\n") + 1)
                spans.setdefault(before.count("\n") + first_line, []).append((start, start + len(email)))
    return spans
