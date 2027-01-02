# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for deterministic quality scoring."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from functools import partial
from importlib.resources import files
from importlib.resources.abc import Traversable
from math import isfinite
from pathlib import Path
from typing import Literal, TypedDict
from unicodedata import normalize

import yaml

from skillevaluator.utils.structured_data import (
    StructuredDataLimitError,
    StructuredDataSyntaxError,
    load_bounded_yaml,
)

DEFAULT_QUALITY_CONFIG = files("skillevaluator.config").joinpath("quality-default.yaml")
_ATX_HEADING_RE = re.compile(r"^(#{1,6})(?![ \t]+#+[ \t]*$)[ \t]+([^\r\n\x00]+?)(?:[ \t]+#+)?[ \t]*$")
_EXPECTED_HEADER_KEYS = frozenset({"heading", "alternatives", "points", "message", "suggestion"})


class QualityConfigError(ValueError):
    """Raised when a quality configuration is invalid."""


class ExpectedHeader(TypedDict):
    """A Markdown heading expected by the quality validator."""

    heading: str
    alternatives: list[str]
    points: int | float
    message: str
    suggestion: str


class MentionedRule(TypedDict):
    """Deduction when SKILL.md mentions none of the error-handling terms (whole word, any case)."""

    points: int | float
    message: str
    suggestion: str
    terms: list[str]


class CodeErrorHandlingRule(TypedDict):
    """Deduction for Python files with neither try/except nor any marker (case-sensitive substring)."""

    points: int | float
    message: str
    suggestion: str
    markers: list[str]


class UnboundedRetryRule(TypedDict):
    """Deduction when an instruction repeats an action without a bound; packaged with points 0 (off).

    A sentence is reported when it holds an action and an unbounded term, no negation governs
    them, and neither it nor the next sentence holds a bound (all whole words or phrases, any case).
    """

    points: int | float
    message: str
    suggestion: str
    actions: list[str]
    terms: list[str]
    bounds: list[str]
    negations: list[str]


class ErrorHandlingConfig(TypedDict):
    """Reliability error-handling rules; a rule with points 0 is skipped."""

    mentioned: MentionedRule
    scripts: CodeErrorHandlingRule
    lib: CodeErrorHandlingRule
    unbounded_retry: UnboundedRetryRule


class TokenBudgetRule(TypedDict):
    """Deduction when the estimated SKILL.md token count is above max_tokens."""

    points: int | float
    message: str
    suggestion: str
    max_tokens: int


class LineRepetitionRule(TypedDict):
    """Deduction when fewer than min_unique_ratio of the non-empty SKILL.md lines are unique."""

    points: int | float
    message: str
    suggestion: str
    min_unique_ratio: int | float


class TermsRule(TypedDict):
    """Deduction decided by whether the text contains any of the terms (whole word or phrase, any case)."""

    points: int | float
    message: str
    suggestion: str
    terms: list[str]


class HeadingsRule(TypedDict):
    """Deduction when SKILL.md contains none of the headings (exact text)."""

    points: int | float
    message: str
    suggestion: str
    headings: list[str]


class SectionTermsRule(TermsRule):
    headings: list[str]


class MarkedSectionRule(HeadingsRule):
    markers: list[str]


class MarkersRule(TypedDict):
    """Deduction when SKILL.md contains none of the markers (case-sensitive substring)."""

    points: int | float
    message: str
    suggestion: str
    markers: list[str]


class ReferenceNameRule(TermsRule):
    min_chars: int
    min_unspaced_chars: int


class BroadDescriptionRule(TypedDict):
    """Deduction when a description longer than longer_than chars has a term but no negative phrase."""

    points: int | float
    message: str
    suggestion: str
    terms: list[str]
    negatives: list[str]
    longer_than: int


class NestedReferencesRule(TypedDict):
    """Deduction when a reference document links to another local Markdown document."""

    points: int | float
    message: str
    suggestion: str


class NonDocReferenceRule(TypedDict):
    """Deduction when a file in references/ ends in one of the suffixes (case-sensitive)."""

    points: int | float
    message: str
    suggestion: str
    suffixes: list[str]


class EfficiencyConfig(TypedDict):
    """Efficiency rules; a rule with points 0 is skipped."""

    token_budget: TokenBudgetRule
    line_repetition: LineRepetitionRule
    action_verbs: SectionTermsRule
    list_format: HeadingsRule
    buzzwords: TermsRule
    reference_names: ReferenceNameRule
    nested_references: NestedReferencesRule
    non_doc_reference: NonDocReferenceRule


class DescriptionTooShortRule(TypedDict):
    """Deduction when the frontmatter description is shorter than min_chars."""

    points: int | float
    message: str
    suggestion: str
    min_chars: int


class DescriptionTooLongRule(TypedDict):
    """Deduction when the frontmatter description is longer than max_chars."""

    points: int | float
    message: str
    suggestion: str
    max_chars: int


class NameTooShortRule(TypedDict):
    """Deduction when the skill's folder name is shorter than min_chars."""

    points: int | float
    message: str
    suggestion: str
    min_chars: int


class FixedCheckRule(TypedDict):
    """Deduction for a check whose trigger is fixed in code."""

    points: int | float
    message: str
    suggestion: str


class GuideLengthRule(FixedCheckRule):
    """Deduction for a guide-only skill with fewer than min_lines non-blank manifest lines."""

    min_lines: int


class DiscoverabilityConfig(TypedDict):
    """Discoverability rules; a rule with points 0 is skipped."""

    description_too_short: DescriptionTooShortRule
    description_too_long: DescriptionTooLongRule
    trigger_words: TermsRule
    vague_words: TermsRule
    person_phrases: TermsRule
    broad_description: BroadDescriptionRule
    purpose_heading: HeadingsRule
    name_too_short: NameTooShortRule
    name_convention: FixedCheckRule


class ReservedNameRule(TypedDict):
    """Deduction when the frontmatter name contains one of the terms (whole word, any case)."""

    points: int | float
    message: str
    suggestion: str
    terms: list[str]


class CorrectnessConfig(TypedDict):
    """Correctness rules; a rule with points 0 is skipped."""

    name_format: FixedCheckRule
    reserved_name: ReservedNameRule
    readme_link: FixedCheckRule
    windows_paths: FixedCheckRule
    competing_output_formats: FixedCheckRule
    resource_docs: TermsRule
    lib_resource_docs: TermsRule
    examples: MarkedSectionRule
    script_docs: MarkedSectionRule
    run_script: MarkersRule
    lib_pyproject: FixedCheckRule
    api_docs: TermsRule
    guide_length: GuideLengthRule
    metadata_author: FixedCheckRule
    metadata_tags: FixedCheckRule


class QualityConfig(TypedDict):
    """Validated deterministic quality configuration."""

    expected_headers: list[ExpectedHeader]
    error_handling: ErrorHandlingConfig
    efficiency: EfficiencyConfig
    discoverability: DiscoverabilityConfig
    correctness: CorrectnessConfig


class QualityConfigProvenance(TypedDict):
    """Which quality configuration produced a score, as recorded in reports."""

    source: Literal["packaged", "custom"]
    file: str | None
    digest: str


def _normalize_heading(value: object, source: str, location: str) -> str:
    heading_match = _ATX_HEADING_RE.fullmatch(value) if isinstance(value, str) else None
    heading_title = heading_match.group(2).strip() if heading_match else ""
    if heading_match is None or not heading_title:
        raise QualityConfigError(f"{source}: {location} must be a single ATX Markdown heading")
    return f"{heading_match.group(1)} {heading_title}"


def _reject_unknown_keys(mapping: dict, allowed: frozenset[str], source: str, location: str) -> None:
    unknown = sorted(str(key) for key in mapping if key not in allowed)
    if unknown:
        raise QualityConfigError(
            f"{source}: unknown key(s) in {location}: {', '.join(unknown)} (allowed: {', '.join(sorted(allowed))})"
        )


def _validate_points(points: object, source: str, location: str) -> int | float:
    try:
        valid_points = (
            not isinstance(points, bool) and isinstance(points, (int, float)) and isfinite(points) and points >= 0
        )
    except OverflowError:  # isfinite() on an int too large for a float
        valid_points = False
    if not valid_points:
        raise QualityConfigError(f"{source}: {location}.points must be a non-negative number")
    return points


def _validate_text(value: object, source: str, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QualityConfigError(f"{source}: {location} must be a non-empty string when set")
    return value


def _validate_entries(
    value: object, source: str, location: str, *, matching: Literal["literal", "regex", "casefold"]
) -> list[str]:
    if not isinstance(value, list) or not value:
        raise QualityConfigError(f"{source}: {location} must be a non-empty list")
    seen: set[str] = set()
    seen_by_fold: dict[int, list[str]] = {}
    for index, entry in enumerate(value):
        if not isinstance(entry, str) or not entry.strip():
            raise QualityConfigError(f"{source}: {location}[{index}] must be a non-blank string")
        if matching == "regex":
            term = normalize("NFC", entry)
            # Fold each character separately to retain the boundaries used by re.IGNORECASE.
            # That mode also equates dotted and dotless I with ASCII I.
            folded = hash(tuple("i" if char in "İı" else char.casefold() for char in term))
            candidates = seen_by_fold.setdefault(folded, [])
            duplicate = any(re.fullmatch(re.escape(term), candidate, re.IGNORECASE) for candidate in candidates)
            candidates.append(term)
        else:
            key = normalize("NFC", entry).casefold() if matching == "casefold" else entry
            duplicate = key in seen
            seen.add(key)
        if duplicate:
            raise QualityConfigError(f"{source}: duplicate entry '{entry}' in {location}")
    return list(value)


def _validate_headings(value: object, source: str, location: str) -> list[str]:
    """Validate a list of ATX headings, each normalized like an expected heading."""
    if not isinstance(value, list) or not value:
        raise QualityConfigError(f"{source}: {location} must be a non-empty list")
    headings: dict[str, str] = {}
    for index, entry in enumerate(value):
        heading = _normalize_heading(entry, source, f"{location}[{index}]")
        canonical = normalize("NFC", heading)
        if canonical in headings:
            raise QualityConfigError(f"{source}: duplicate entry '{heading}' in {location}")
        headings[canonical] = heading
    return list(headings.values())


# A reserved word is matched against a skill name, which allows only letters, digits and hyphens.
_RESERVED_TERM_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


def _validate_reserved_terms(value: object, source: str, location: str) -> list[str]:
    """Validate reserved name words, stored without surrounding whitespace.

    Unlike the generic entry lists, these are echoed in the finding and matched against a
    constrained name format, so padded duplicates and words that can never match are rejected.
    """
    if not isinstance(value, list) or not value:
        raise QualityConfigError(f"{source}: {location} must be a non-empty list")
    terms: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(value):
        if not isinstance(entry, str) or not entry.strip():
            raise QualityConfigError(f"{source}: {location}[{index}] must be a non-blank string")
        term = entry.strip()
        if not _RESERVED_TERM_RE.fullmatch(term):
            raise QualityConfigError(
                f"{source}: {location}[{index}] '{term}' can never match a skill name; "
                "use only letters, digits and single hyphens between them"
            )
        if term.casefold() in seen:
            raise QualityConfigError(f"{source}: duplicate entry '{term}' in {location}")
        seen.add(term.casefold())
        terms.append(term)
    return terms


# Upper bound for integer settings. YAML builds hex, octal and binary integers of any size, and
# one past Python's int-to-str digit limit would crash the digest instead of failing as a usage error.
_MAX_INT_SETTING = 10**9


def _validate_positive_int(value: object, source: str, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_INT_SETTING:
        raise QualityConfigError(f"{source}: {location} must be a positive integer no greater than {_MAX_INT_SETTING}")
    return value


def _validate_ratio(value: object, source: str, location: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise QualityConfigError(f"{source}: {location} must be a number above 0 and at most 1")
    return value


def _validate_suffixes(value: object, source: str, location: str) -> list[str]:
    """Validate file suffixes, compared case-sensitively with the last suffix of a file name."""
    suffixes = _validate_entries(value, source, location, matching="literal")
    for index, suffix in enumerate(suffixes):
        # Values that no file's last suffix can equal are rejected, so a typo is not silently inert.
        if (
            not suffix.startswith(".")
            or len(suffix) < 2
            or "." in suffix[1:]
            or any(char.isspace() or char in "/\\" for char in suffix)
        ):
            raise QualityConfigError(
                f"{source}: {location}[{index}] '{suffix}' must be one file suffix such as '.py': "
                "a dot followed by at least one character, with no other dot, whitespace or path separator"
            )
    return suffixes


# Sections made of named rules. Every rule takes points, message and suggestion, plus the
# rule-specific keys listed here, each with the function that validates it.
_RuleSettings = dict[str, Callable[[object, str, str], object]]
_TERMS: _RuleSettings = {"terms": partial(_validate_entries, matching="regex")}
_MARKERS: _RuleSettings = {"markers": partial(_validate_entries, matching="literal")}
_RULE_SECTIONS: dict[str, dict[str, _RuleSettings]] = {
    "error_handling": {
        "mentioned": _TERMS,
        "scripts": _MARKERS,
        "lib": _MARKERS,
        "unbounded_retry": {
            **_TERMS,
            "actions": partial(_validate_entries, matching="regex"),
            "bounds": partial(_validate_entries, matching="regex"),
            "negations": partial(_validate_entries, matching="regex"),
        },
    },
    "efficiency": {
        "token_budget": {"max_tokens": _validate_positive_int},
        "line_repetition": {"min_unique_ratio": _validate_ratio},
        "action_verbs": {**_TERMS, "headings": _validate_headings},
        "list_format": {"headings": _validate_headings},
        "buzzwords": _TERMS,
        "reference_names": {
            "terms": partial(_validate_entries, matching="casefold"),
            "min_chars": _validate_positive_int,
            "min_unspaced_chars": _validate_positive_int,
        },
        "nested_references": {},
        "non_doc_reference": {"suffixes": _validate_suffixes},
    },
    "discoverability": {
        "description_too_short": {"min_chars": _validate_positive_int},
        "description_too_long": {"max_chars": _validate_positive_int},
        "trigger_words": _TERMS,
        "vague_words": _TERMS,
        "person_phrases": _TERMS,
        "broad_description": {
            **_TERMS,
            "negatives": partial(_validate_entries, matching="regex"),
            "longer_than": _validate_positive_int,
        },
        "purpose_heading": {"headings": _validate_headings},
        "name_too_short": {"min_chars": _validate_positive_int},
        "name_convention": {},
    },
    "correctness": {
        "name_format": {},
        "reserved_name": {"terms": _validate_reserved_terms},
        "readme_link": {},
        "windows_paths": {},
        "competing_output_formats": {},
        "resource_docs": _TERMS,
        "lib_resource_docs": _TERMS,
        "examples": {**_MARKERS, "headings": _validate_headings},
        "script_docs": {**_MARKERS, "headings": _validate_headings},
        "run_script": _MARKERS,
        "lib_pyproject": {},
        "api_docs": _TERMS,
        "guide_length": {"min_lines": _validate_positive_int},
        "metadata_author": {},
        "metadata_tags": {},
    },
}
_TOP_LEVEL_KEYS = frozenset({"expected_headers", *_RULE_SECTIONS})


def _parse_rule_section(
    section: str, raw: object, source: str, base: dict | None, rules: dict[str, _RuleSettings] | None = None
) -> dict:
    """Validate one rule section. With a base, keys the section omits keep the base value.

    ``rules`` names the section's rules and their settings; the skill sections are the default.
    """
    rules = _RULE_SECTIONS[section] if rules is None else rules
    if not isinstance(raw, dict):
        raise QualityConfigError(f"{source}: {section} must be a mapping")
    _reject_unknown_keys(raw, frozenset(rules), source, section)
    parsed = {}
    for name, settings in rules.items():
        location = f"{section}.{name}"
        block = raw.get(name) if base is None else raw.get(name, {})
        if not isinstance(block, dict):
            raise QualityConfigError(f"{source}: {location} must be a mapping")
        allowed = frozenset({"points", "message", "suggestion", *settings})
        _reject_unknown_keys(block, allowed, source, location)
        if base is None:
            missing = sorted(allowed - block.keys())
            if missing:
                raise QualityConfigError(f"{source}: {location} is missing key(s): {', '.join(missing)}")
        merged = block if base is None else {**base[name], **block}
        parsed[name] = {
            "points": _validate_points(merged["points"], source, location),
            "message": _validate_text(merged["message"], source, f"{location}.message"),
            "suggestion": _validate_text(merged["suggestion"], source, f"{location}.suggestion"),
            **{
                setting: validate_setting(merged[setting], source, f"{location}.{setting}")
                for setting, validate_setting in settings.items()
            },
        }
    return parsed


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """SafeLoader that rejects repeated mapping keys instead of keeping the last value.

    It only reports a syntax error after the bounded loader has refused the text: the bounded
    loader names neither the key nor the position, and this one does.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen: set[object] = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:
                continue  # unhashable keys are rejected by the base constructor
            if duplicate:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _yaml_error_detail(exc: yaml.YAMLError) -> str:
    mark = getattr(exc, "problem_mark", None)
    problem = getattr(exc, "problem", None)
    if mark is None or problem is None:
        return str(exc)
    return f"line {mark.line + 1}, column {mark.column + 1}: {problem}"


def load_quality_config(path: Path | None = None) -> QualityConfig:
    """Load and validate the packaged config, or a custom file merged over it."""
    return _load(path)[0]


def load_quality_config_with_provenance(path: Path | None = None) -> tuple[QualityConfig, QualityConfigProvenance]:
    """Load the config and describe it. Only the file name is kept, so reports do not leak local paths.

    The digest covers the rules the file itself defines. For a custom file, packaged values it
    omits are left out, so its digest changes only when its own rules change.
    """
    config, declared = _load(path)
    provenance: QualityConfigProvenance = {
        "source": "custom" if path else "packaged",
        "file": path.name if path else None,
        "digest": quality_config_digest(declared),
    }
    return config, provenance


def _declared_rules(parsed: dict, raw_section: dict) -> dict:
    """The validated values of only the keys a custom file sets, so its digest ignores inherited ones."""
    return {rule: {key: parsed[rule][key] for key in block} for rule, block in raw_section.items() if block}


def _read_config(path: Path | None, packaged: Traversable, source: str) -> object:
    """Parse a custom config file, or the packaged one, as bounded YAML with unique keys."""
    try:
        text = path.read_text(encoding="utf-8") if path else packaged.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise QualityConfigError(f"{source}: file is not valid UTF-8") from exc
    except OSError as exc:
        raise QualityConfigError(f"{source}: cannot read file: {exc.strerror or exc}") from exc
    try:
        # Bounded: the file may sit in the repository under test, and a merge-key chain expands
        # inside plain ``yaml.load``. A repeated key is a syntax error, as with the local loader.
        raw = load_bounded_yaml(text)
    except StructuredDataLimitError as exc:
        raise QualityConfigError(f"{source}: invalid YAML: {exc}") from exc
    except StructuredDataSyntaxError as bounded:
        # The text was refused as a syntax error, so this parse stops early; it only words the error.
        try:
            yaml.load(text, Loader=_UniqueKeySafeLoader)  # nosec B506
        except yaml.YAMLError as exc:
            raise QualityConfigError(f"{source}: invalid YAML: {_yaml_error_detail(exc)}") from exc
        except RecursionError as exc:
            raise QualityConfigError(f"{source}: invalid YAML: nesting is too deep") from exc
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise QualityConfigError(f"{source}: invalid YAML: cannot parse a value: {exc}") from exc
        raise QualityConfigError(f"{source}: invalid YAML") from bounded
    return raw


def _load(path: Path | None) -> tuple[QualityConfig, dict]:
    source = str(path) if path else "packaged quality-default.yaml"
    raw = _read_config(path, DEFAULT_QUALITY_CONFIG, source)
    if not isinstance(raw, dict):
        raise QualityConfigError(f"{source}: expected_headers must be a list")
    # A custom file may omit expected_headers and inherit the packaged list; the packaged file may not.
    headers_declared = path is None or "expected_headers" in raw
    if headers_declared and not isinstance(raw.get("expected_headers"), list):
        raise QualityConfigError(f"{source}: expected_headers must be a list")
    _reject_unknown_keys(raw, _TOP_LEVEL_KEYS, source, "top level")
    if not headers_declared:
        raw = {**raw, "expected_headers": []}

    expected_headers: list[ExpectedHeader] = []
    seen_headings: dict[str, str] = {}
    for index, rule in enumerate(raw["expected_headers"]):
        location = f"expected_headers[{index}]"
        if not isinstance(rule, dict):
            raise QualityConfigError(f"{source}: {location} must be a mapping")
        _reject_unknown_keys(rule, _EXPECTED_HEADER_KEYS, source, location)

        heading = _normalize_heading(rule.get("heading"), source, f"{location}.heading")
        raw_alternatives = rule.get("alternatives", [])
        if not isinstance(raw_alternatives, list):
            raise QualityConfigError(f"{source}: {location}.alternatives must be a list")
        alternatives = [
            _normalize_heading(value, source, f"{location}.alternatives[{alternative_index}]")
            for alternative_index, value in enumerate(raw_alternatives)
        ]
        points = _validate_points(rule.get("points", 5), source, location)
        # message and suggestion are optional; omitted ones get generic text naming the headings.
        accepted_display = " or ".join(f"'{accepted}'" for accepted in (heading, *alternatives))
        message = rule.get("message", f"Missing expected heading: {accepted_display}")
        suggestion = rule.get(
            "suggestion",
            f"Add a {accepted_display} section"
            if not alternatives
            else f"Add one of these sections: {accepted_display}",
        )
        for field, value in (("message", message), ("suggestion", suggestion)):
            _validate_text(value, source, f"{location}.{field}")

        for accepted in (heading, *alternatives):
            canonical = normalize("NFC", accepted)
            if canonical in seen_headings:
                raise QualityConfigError(
                    f"{source}: duplicate heading '{accepted}' in {location} "
                    f"(already listed in {seen_headings[canonical]})"
                )
            seen_headings[canonical] = location

        expected_headers.append(
            {
                "heading": heading,
                "alternatives": alternatives,
                "points": points,
                "message": message,
                "suggestion": suggestion,
            }
        )

    if path is None:
        sections = {name: _parse_rule_section(name, raw.get(name), source, base=None) for name in _RULE_SECTIONS}
        config: QualityConfig = {"expected_headers": expected_headers, **sections}  # type: ignore[typeddict-item]
        return config, dict(config)
    packaged = load_quality_config()
    if not headers_declared:
        expected_headers = [dict(rule) for rule in packaged["expected_headers"]]  # type: ignore[misc]
    declared: dict = {"expected_headers": expected_headers} if headers_declared else {}
    sections = {}
    for name in _RULE_SECTIONS:
        raw_section = raw.get(name, {})
        sections[name] = _parse_rule_section(name, raw_section, source, base=packaged[name])  # type: ignore[literal-required]
        declared_rules = _declared_rules(sections[name], raw_section)
        if declared_rules:
            declared[name] = declared_rules
    return {"expected_headers": expected_headers, **sections}, declared  # type: ignore[typeddict-item]


def quality_config_digest(config: QualityConfig | dict) -> str:
    """Return a stable digest of the normalized rules, independent of file formatting."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"
