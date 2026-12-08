# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the deterministic plugin quality score.

The file has the format of ``quality-default.yaml``: one section per dimension, and in each
section named rules with ``points``, ``message``, ``suggestion`` and their own settings. A custom
file is merged over the packaged ``plugin-quality-default.yaml`` with the same loader helpers.
"""

from __future__ import annotations

from functools import partial
from importlib.resources import files
from pathlib import Path

from skillevaluator.quality_config import (
    _TERMS,
    QualityConfigError,
    QualityConfigProvenance,
    _declared_rules,
    _parse_rule_section,
    _read_config,
    _reject_unknown_keys,
    _RuleSettings,
    _validate_entries,
    _validate_headings,
    _validate_positive_int,
    quality_config_digest,
)

DEFAULT_PLUGIN_QUALITY_CONFIG = files("skillevaluator.config").joinpath("plugin-quality-default.yaml")

_NO_SETTINGS: _RuleSettings = {}
# Dimension -> rule -> the settings it takes besides points, message and suggestion.
PLUGIN_RULE_SECTIONS: dict[str, dict[str, _RuleSettings]] = {
    "correctness": {
        "manifest_invalid": _NO_SETTINGS,
        "component_path_missing": _NO_SETTINGS,
        "component_path_outside_root": _NO_SETTINGS,
        "name_format": _NO_SETTINGS,
        "name_reserved": _TERMS,
        "author_missing": _NO_SETTINGS,
        "version_missing": _NO_SETTINGS,
        "hooks_file_unwrapped": _NO_SETTINGS,
        "hook_without_plugin_root": _NO_SETTINGS,
    },
    "discoverability": {
        "description_short": {"min_chars": _validate_positive_int},
        "description_long": {"max_chars": _validate_positive_int},
        "description_vague": _TERMS,
        "description_person": _TERMS,
        "component_description_missing": {"max_points": _validate_positive_int},
        "readme_missing": _NO_SETTINGS,
    },
    "reliability": {
        "hook_timeout_missing": _NO_SETTINGS,
        "readme_limitations_missing": {"headings": _validate_headings},
    },
    "efficiency": {
        "context_cost_high": {"max_tokens": _validate_positive_int},
        "hook_matcher_broad": {"events": partial(_validate_entries, matching="literal")},
    },
}


def load_plugin_quality_config(path: Path | None = None) -> dict:
    """Load and validate the packaged plugin config, or a custom file merged over it."""
    return load_plugin_quality_config_with_provenance(path)[0]


def load_plugin_quality_config_with_provenance(path: Path | None = None) -> tuple[dict, QualityConfigProvenance]:
    """Load the config and describe it, like ``load_quality_config_with_provenance``.

    Only the file name is kept. The digest of a custom file covers the values it sets itself.
    """
    source = str(path) if path else "packaged plugin-quality-default.yaml"
    raw = _read_config(path, DEFAULT_PLUGIN_QUALITY_CONFIG, source)
    if not isinstance(raw, dict):
        raise QualityConfigError(f"{source}: top level must be a mapping")
    _reject_unknown_keys(raw, frozenset(PLUGIN_RULE_SECTIONS), source, "top level")
    packaged = load_plugin_quality_config() if path else None
    config: dict = {}
    declared: dict = {}
    for name, rules in PLUGIN_RULE_SECTIONS.items():
        raw_section = raw.get(name) if packaged is None else raw.get(name, {})
        base = packaged[name] if packaged is not None else None
        config[name] = _parse_rule_section(name, raw_section, source, base, rules)
        if packaged is not None and (declared_rules := _declared_rules(config[name], raw_section)):
            declared[name] = declared_rules
    provenance: QualityConfigProvenance = {
        "source": "custom" if path else "packaged",
        "file": path.name if path else None,
        "digest": quality_config_digest(config if packaged is None else declared),
    }
    return config, provenance
