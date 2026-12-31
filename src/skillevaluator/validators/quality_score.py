# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality Score Validator — 4-dimension skill quality analysis.

Ported from SkillEvaluator SkillQualityAnalyzer (quality_analyzer.py). Evaluates
SKILL.md files across four weighted dimensions:
  - Correctness  (0.35): structure, frontmatter, type-specific rules
  - Discoverability (0.25): description quality, naming, purpose clarity
  - Reliability  (0.25): error handling, prerequisites, troubleshooting
  - Efficiency   (0.15): token budget, repetition, instruction clarity

Produces a composite 0-100 score with A-F letter grades.

Sources: Anthropic Agent Skills best practices, Anthropic Complete Guide
gap analysis (H1-H4, M1-M5, L1, L4), OpenAI Skill Evals.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path
from unicodedata import normalize
from urllib.parse import unquote, urlsplit

from skillevaluator.constants import (
    EXECUTABLE_SCRIPT_PATTERNS,
    EXECUTABLE_SKILL_DIRS,
    NODE_SCRIPT_PATTERNS,
    PYTHON_SCRIPT_PATTERNS,
    QUALITY_CHARS_PER_TOKEN,
    QUALITY_DEFAULT_MIN_SCORE,
    QUALITY_EXCLUDED_DIRS,
    QUALITY_RESOURCE_DIRS,
)
from skillevaluator.logging_config import get_logger
from skillevaluator.models.quality import QualityScoreResult
from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.models.skill import XML_TAG_RE
from skillevaluator.quality_config import (
    CodeErrorHandlingRule,
    TermsRule,
    load_quality_config_with_provenance,
)
from skillevaluator.utils.structured_data import (
    StructuredDataError,
    StructuredDataLimitError,
    load_bounded_yaml,
)
from skillevaluator.validators.base import ValidatorBase
from skillevaluator.validators.frontmatter_parser import FRONTMATTER_PATTERN
from skillevaluator.validators.markdown import markdown_atx_sections, markdown_has_list, markdown_link_targets
from skillevaluator.validators.unbounded_retry import (
    UnboundedRetryPatterns,
    describe_unbounded_retries,
    find_unbounded_retries,
    unbounded_retry_lines,
)

logger = get_logger(__name__)

_LEGACY_ENGLISH_INSTRUCTION_HEADINGS = ("## Instructions", "## Usage")

# Scripts written without spaces between words: CJK ideographs (with their extensions and
# compatibility forms), kana, and the CJK radicals. A term that starts or ends with one of
# these characters has no word boundary to check on that side, so it matches as a substring.
_UNSPACED_SCRIPT_CHARS = "\u2e80-\u2fdf\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"
_UNSPACED_SCRIPT_RE = re.compile(f"[{_UNSPACED_SCRIPT_CHARS}]")
# Word characters from an unspaced script can delimit a term written in a spaced script.
_SPACED_SCRIPT_WORD_CHAR = rf"[^\W{_UNSPACED_SCRIPT_CHARS}]"
# Role and control tags that stay reportable in ``argument-hint`` even when they
# look like a CLI placeholder, including nested forms (``<system<payload>>``) and a
# role word with a message-part suffix (``<system_prompt>``, ``<toolCall>``,
# ``<user_message>``, ``<tool_results>``). Other suffixes name an ordinary value
# (``<tool_name>``, ``<user_id>``, ``<prompt_file>``, ``<toolchain>``,
# ``<systemd-unit>``) and may be masked. ``<script>`` takes no suffix.
_ARGUMENT_CONTROL_TAG_RE = re.compile(
    r"<(?:(?:system|developer|assistant|user|tool|context|instructions?|prompt|override|rules|policy)"
    r"(?:[_-]?(?:prompt|message|call|use|result|instruction)s?)?|script)(?=[\s<>:])",
    re.IGNORECASE,
)
# The text before a nested placeholder in its outer group: a plain name such as the
# ``R`` in ``<R<NNN>>``. Anything else (``<curl;sh<x>>``, ``<$(curl x|sh)<x>>``) is not
# a placeholder.
_ARGUMENT_NESTED_PREFIX_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
# A complete group that may be a CLI placeholder such as ``<file>``, ``<plan|apply>`` or
# ``<codec e.g. av1|h264>``: no attribute, line break, nested tag or self-closing slash.
# ``_is_argument_placeholder`` then bounds the body before the group is masked.
_ARGUMENT_PLACEHOLDER_RE = re.compile(r"<(?![^<>]*/\s*>)([A-Za-z][^<>=\r\n]*)>")
# Placeholders name one value; a longer group reads as free text and stays visible.
_ARGUMENT_PLACEHOLDER_MAX_WORDS = 4
# Shell command syntax that never appears in a placeholder: ``;``, ``&``, backticks,
# ``$(...)`` and ``${...}``.
_ARGUMENT_COMMAND_SYNTAX_RE = re.compile(r"[;&`]|\$[({]")
# Optional label before the first choice of a ``|`` list: ``stage: a | b``, ``codec e.g. av1|h264``.
_ARGUMENT_CHOICE_LABEL_RE = re.compile(r"^(?:[^|:]+:|\S+\s+(?:e\.g\.|i\.e\.),?)\s+", re.IGNORECASE)
# One choice in a ``|`` list: a single word or a quoted literal.
_ARGUMENT_CHOICE_RE = re.compile(r"\S+|\"[^\"]*\"|'[^']*'")
# A ``>`` between groups that is an arrow or a comparison, not a redirect: a
# space-delimited ``->``, ``=>`` or ``>=`` (``<old> -> <new>``, ``<n> >= <m>``), or ``>``
# or ``>=`` before a number after a space or bracket (``<n> > 0``, ``<count> (>0)``).
_ARGUMENT_ARROW_OR_COMPARISON_RE = re.compile(r"(?<!\S)(?:->|=>|>=)(?!\S)|(?<![^\s(\[])>=? ?\d+(?:\.\d+)?(?![^\s)\],])")
# A straight quote after a digit is an inch mark, not the start of a quotation. A curly,
# guillemet or corner quotation may hold others of its own kind that hold none themselves
# (``«a «b» c»``). An opening mark that is never closed hides nothing, and the scan stays linear.
# A ``«`` opens a quotation only at the start, after a space or after ``(`` or ``[``. After a
# word or punctuation it closes a ``»…«`` quotation (Danish, German), as in ``»why?« and I``,
# and the text up to the next ``»`` is not a quotation.
_QUOTED_TEXT_RE = re.compile(
    r'(?<!\d)"[^"]*"|“(?:[^“”]|“[^“”]*”)*”|(?<![^\s(\[])«(?:[^«»]|«[^«»]*»)*»|「(?:[^「」]|「[^「」]*」)*」'
)
_URL_EDGE_C0_OR_SPACE_RE = re.compile(r"^[\x00-\x20]+|[\x00-\x20]+$")


def _is_argument_placeholder(body: str) -> bool:
    """Return whether an ``argument-hint`` group body is a short CLI placeholder.

    A placeholder has at most four words (tokens with a letter or digit, so ``|``
    and ``...`` do not count), no shell command syntax, and no space before the
    closing ``>`` (``<cmd > file>`` is a redirect). ``|`` separates choices, and
    each choice is one word or a quoted literal, so ``<plan|apply>`` and
    ``<issue_id | symptom>`` pass while a pipeline such as ``<curl x | sh>`` does not.
    """
    if body[-1].isspace() or _ARGUMENT_COMMAND_SYNTAX_RE.search(body):
        return False
    words = [token for token in body.split() if any(char.isalnum() for char in token)]
    if len(words) > _ARGUMENT_PLACEHOLDER_MAX_WORDS:
        return False
    if "|" not in body:
        return True
    choices = body.split("|")
    choices[0] = _ARGUMENT_CHOICE_LABEL_RE.sub("", choices[0].strip(), count=1)
    return all(_ARGUMENT_CHOICE_RE.fullmatch(choice.strip()) for choice in choices)


def _mask_argument_placeholder(match: re.Match[str]) -> str:
    """Mask a short CLI placeholder; leave free text and command syntax for the tag check."""
    # "[]" cannot form a new tag when masking nested syntax such as ``<R<NNN>>``.
    return "[]" if _is_argument_placeholder(match.group(1)) else match.group(0)


def _masking_hides_text(masked: str) -> bool:
    """Return whether masking left a ``>`` that could hide text inside a group.

    A ``>`` that closes no group (``<cmd>file>``) reads as a redirect. Inside a group,
    a masked placeholder must be followed directly by the group's own closing ``>``
    (``<R<NNN>>`` masks to ``<R[]>``), and the group must open with a plain name
    before it. Any other text after it (``<<cmd>file>``, ``<<x><y>>``,
    ``<<x>[y] free text>``) or before it (``<curl;sh<x>>``, ``<$(curl x|sh)<x>>``)
    means the outer group is not a placeholder. An arrow or comparison between
    groups (``<old> -> <new>``, ``<n> >= 1``) is not a redirect.
    """
    operators = {
        match.start() + match.group().index(">") for match in _ARGUMENT_ARROW_OR_COMPARISON_RE.finditer(masked)
    }
    opened: list[int] = []
    after_mask = False
    index = 0
    while index < len(masked):
        char = masked[index]
        if after_mask and char != ">":
            return True
        after_mask = False
        if char == "<":
            opened.append(index)
        elif char == ">":
            if not opened:
                if index not in operators:
                    return True
            else:
                opened.pop()
        elif opened and masked.startswith("[]", index):
            if not _ARGUMENT_NESTED_PREFIX_RE.fullmatch(masked, opened[-1] + 1, index):
                return True
            after_mask = True
            index += 1
        index += 1
    return after_mask


def _mask_argument_hint(hint: str) -> str:
    """Mask the short CLI placeholders in a string ``argument-hint`` for the XML tag check.

    Control tags are checked on the raw value first: masking an inner placeholder
    could otherwise erase an enclosing tag such as ``<system<payload>>``. A ``>``
    left after masking reads as a redirect when it closes no group (``<cmd>file>``,
    ``<cmd 2>file>``, ``<curl x> /tmp/y>``), and a group that holds anything after a
    masked placeholder other than its own closing ``>`` (``<<cmd>file>``,
    ``<<x><y>>``) is not a placeholder. The raw hint is then returned, so every
    group in it stays visible to the tag check.
    """
    if _ARGUMENT_CONTROL_TAG_RE.search(hint):
        return hint
    masked = _ARGUMENT_PLACEHOLDER_RE.sub(_mask_argument_placeholder, hint)
    if _masking_hides_text(masked):
        return hint
    return masked


def _term_pattern(term: str, *, flexible_spacing: bool = True) -> str:
    """Regex for one word or phrase that does not match inside another word.

    Whitespace inside a multi-word term matches any run of whitespace, so wrapped text
    still matches. Unicode word boundaries include accented letters, digits, and underscores.
    A side of the term written in an unspaced script matches within running text, so ``错误``
    matches inside ``报告错误信息``. Unspaced script characters can also delimit terms
    from other scripts, so ``error`` matches inside ``处理error时``.
    """
    words = term.split()
    body = r"\s+".join(map(re.escape, words)) if flexible_spacing else re.escape(term.strip())
    left = "" if _UNSPACED_SCRIPT_RE.match(words[0][0]) else f"(?<!{_SPACED_SCRIPT_WORD_CHAR})"
    right = "" if _UNSPACED_SCRIPT_RE.match(words[-1][-1]) else f"(?!{_SPACED_SCRIPT_WORD_CHAR})"
    return f"{left}{body}{right}"


def _contains_term(text: str, term: str) -> bool:
    """Return whether the text contains the word or phrase (any case), not inside another word."""
    return bool(term.strip()) and re.search(_term_pattern(term), text, re.IGNORECASE) is not None


def _contains_any_term(text: str, terms: Iterable[str], *, flexible_spacing: bool = True) -> bool:
    """Return whether the text contains any of the terms (whole word or phrase, any case)."""
    patterns = [
        _term_pattern(normalize("NFC", term), flexible_spacing=flexible_spacing) for term in terms if term.strip()
    ]
    if not patterns:
        return False
    return re.search("|".join(patterns), normalize("NFC", text), re.IGNORECASE) is not None


def _without_quoted_text(text: str) -> str:
    """Empty each quotation, such as the user request in ``Use when the user says "fix my build"``."""
    return _QUOTED_TEXT_RE.sub('""', text)


def _terms_regex(terms: Iterable[str]) -> re.Pattern[str]:
    """Compile a word list into one pattern that matches any of its terms (whole word or phrase, any case).

    It matches exactly what the alternation of each term's pattern matches. The terms are split by
    whether their first character belongs to an unspaced script, which only one of the two groups can
    match at any position, so the terms keep their order where it matters. A group is then tried only
    where a term of it can start: the check that the text before is not a word is made once instead
    of once for each term, and most positions of a long text try no term at all.
    """
    not_inside_a_word = f"(?<!{_SPACED_SCRIPT_WORD_CHAR})"
    spaced: list[str] = []
    unspaced: list[str] = []
    for term in terms:
        if term.strip():
            # Match the apostrophe normalization applied to the retry prose.
            pattern = _term_pattern(normalize("NFC", term).replace("\u2019", "'"))
            if pattern.startswith(not_inside_a_word):
                spaced.append(pattern.removeprefix(not_inside_a_word))
            else:
                unspaced.append(pattern)
    groups = []
    if spaced:
        groups.append(f"{not_inside_a_word}(?![{_UNSPACED_SCRIPT_CHARS}])(?:{'|'.join(spaced)})")
    if unspaced:
        groups.append(f"(?=[{_UNSPACED_SCRIPT_CHARS}])(?:{'|'.join(unspaced)})")
    return re.compile("|".join(groups), re.IGNORECASE)


def _contains_canonical_heading(content: str, headings: list[str]) -> bool:
    """Keep literal substring credit and recognize canonically equivalent headings."""
    if any(heading in content for heading in headings):
        return True
    canonical_content = normalize("NFC", content)
    return any(normalize("NFC", heading) in canonical_content for heading in headings)


def _has_api_documentation(content: str, terms: Iterable[str]) -> bool:
    import_pattern = r"\b(?:import\s+[A-Za-z_][A-Za-z0-9_.]*|from\s+[A-Za-z_][A-Za-z0-9_.]*\s+import\b)"
    return re.search(import_pattern, content, re.IGNORECASE) is not None or _contains_any_term(content, terms)


def _normalized_quality_local_path(href: str) -> str | None:
    """Normalize a local path using Quality Score's legacy classification order.

    This intentionally remains separate from Hygiene's stricter path policy:
    issue #108 requires this PR to leave existing Quality scores unchanged.
    """
    href = _URL_EDGE_C0_OR_SPACE_RE.sub("", href)
    try:
        parsed = urlsplit(href)
    except ValueError:
        return None
    if parsed.scheme or parsed.netloc:
        return None

    path = unquote(parsed.path).replace("\\", "/")
    if path.startswith("/"):
        return None
    try:
        if urlsplit(path).scheme:
            return None
    except ValueError:
        return None
    if path.endswith(("/", "/.", "/..")):
        return None
    return posixpath.normpath(path)


def _has_nested_markdown_reference(content: str) -> bool:
    """Return whether a reference document links to another local Markdown document."""
    for target in markdown_link_targets(content):
        path = _normalized_quality_local_path(target)
        if path is None or not path.casefold().endswith(".md"):
            continue
        if path.casefold() == "../skill.md":
            continue
        return True
    return False


class QualityScoreValidator(ValidatorBase):
    """Evaluates skill quality across 4 weighted dimensions.

    Produces a 0-100 composite score with A-F letter grades. Designed to
    be compatible with SkillEvaluator Tier 1 scoring while composing with
    existing SkillEvaluator SchemaValidator checks.
    """

    def __init__(self, min_score: int = QUALITY_DEFAULT_MIN_SCORE, quality_config: Path | None = None) -> None:
        self.min_score = min_score
        self.quality_config, self.quality_config_provenance = load_quality_config_with_provenance(quality_config)

    @property
    def name(self) -> str:
        return "Quality Score (4-Dimension Analysis)"

    @property
    def description(self) -> str:
        return (
            "Skill quality scoring across Correctness (35%), Discoverability (25%),"
            " Reliability (25%), and Efficiency (15%)"
        )

    # -----------------------------------------------------------------
    # Skill type detection
    # -----------------------------------------------------------------

    @staticmethod
    def _executable_files(skill_path: Path, patterns: tuple[str, ...] = EXECUTABLE_SCRIPT_PATTERNS) -> list[Path]:
        files: list[Path] = []
        for dirname in EXECUTABLE_SKILL_DIRS:
            directory = skill_path / dirname
            if directory.is_dir():
                for pattern in patterns:
                    files.extend(sorted(directory.glob(pattern)))
        return files

    @staticmethod
    def _runs_only_node_scripts(script_files: list[Path]) -> bool:
        """Whether every bundled script is a Node script.

        ``run_script`` is the call the script checks look for in the instructions. It names a
        runner this skill does not use when all its scripts are Node scripts, so such a skill is
        not asked for it. Skills that also bundle Python or shell scripts keep the check.
        """
        return bool(script_files) and all(
            any(script.match(pattern) for pattern in NODE_SCRIPT_PATTERNS) for script in script_files
        )

    @staticmethod
    def _has_executable_directory(skill_path: Path) -> bool:
        return any((skill_path / dirname).is_dir() for dirname in EXECUTABLE_SKILL_DIRS)

    @staticmethod
    def detect_skill_type(skill_path: Path) -> str:
        """Auto-detect skill type from directory structure.

        Returns one of: script-based, lib-based, resource-based, guide-only, hybrid.
        """
        has_scripts = bool(QualityScoreValidator._executable_files(skill_path))

        has_lib = False
        for d in skill_path.iterdir():
            if (
                d.is_dir()
                and d.name not in QUALITY_EXCLUDED_DIRS
                and not d.name.startswith(".")
                and (d / "__init__.py").exists()
            ):
                has_lib = True
                break

        has_resources = any((skill_path / d).exists() for d in QUALITY_RESOURCE_DIRS)

        if has_scripts and (has_lib or has_resources):
            return "hybrid"
        if has_scripts:
            return "script-based"
        if has_lib:
            return "lib-based"
        if has_resources:
            return "resource-based"
        return "guide-only"

    @staticmethod
    def find_lib_module(skill_path: Path) -> Path | None:
        """Find the Python library module directory within a skill."""
        for d in skill_path.iterdir():
            if (
                d.is_dir()
                and d.name not in QUALITY_EXCLUDED_DIRS
                and not d.name.startswith(".")
                and (d / "__init__.py").exists()
            ):
                return d
        return None

    # -----------------------------------------------------------------
    # Main validate entry point
    # -----------------------------------------------------------------

    def validate(self, skill_path: Path) -> ValidationResult:
        """Validate a skill directory and produce quality scores."""
        if self._is_skill_directory(skill_path):
            result = self._validate_single_skill(skill_path)
        else:
            result = self._validate_folder(skill_path)
        # min_score sits beside the digest rather than in it: the digest names the rules, min_score the pass bar.
        result.metadata["quality_config"] = {**self.quality_config_provenance, "min_score": self.min_score}
        return result

    def _validate_folder(self, root: Path) -> ValidationResult:
        """Validate all skills in a folder, aggregating quality results."""
        skill_dirs = self._find_all_skills(root)
        if not skill_dirs:
            result = ValidationResult(validator_name="QUALITY")
            result.add_finding(
                Finding(
                    category="QUALITY",
                    severity=Severity.HIGH,
                    check_name="skill_discovery",
                    message="No skills found in target directory",
                    file_path=str(root),
                )
            )
            return result

        result = ValidationResult(validator_name="QUALITY", validator_description=self.description)
        all_quality: list[dict] = []
        unscored: list[str] = []
        labels = self._member_labels(root, skill_dirs)
        for skill_dir in skill_dirs:
            sub = self._validate_single_skill(skill_dir)
            name = labels[skill_dir]
            member_path = skill_dir.resolve().relative_to(root.resolve()).as_posix()
            if not sub.gate_failures:
                # Policy can raise or lower these findings after aggregation.
                # Independent score/parse gates must keep their failing member.
                for finding in sub.findings:
                    finding.metadata.update(
                        collection_skill=name,
                        collection_skill_path=member_path,
                    )
            result.merge_with_prefix(sub, name)
            if sub.metadata.get("quality_scores"):
                # The label gains a parent folder once another member shares its
                # name; the path stays put, so a report diff pairs scores on it.
                all_quality.append(
                    {**sub.metadata["quality_scores"], "skill_name": name, "collection_skill_path": member_path}
                )
            else:
                unscored.append(member_path)

        if unscored:
            # A member that could not be scored (unreadable manifest, frontmatter
            # over the YAML limits) keeps its failed status; this list lets
            # report-diff refuse the catalog instead of reading that member's
            # missing quality findings as fixed.
            result.metadata["quality_unscored"] = unscored

        if all_quality:
            result.metadata["quality_scores_all"] = all_quality
            avg_score = sum(q["overall_score"] for q in all_quality) / len(all_quality)
            dim_names = ["correctness", "discoverability", "reliability", "efficiency"]
            avg_dims: dict[str, dict] = {}
            for dname in dim_names:
                dim_scores = [q["dimensions"][dname] for q in all_quality if "dimensions" in q]
                if dim_scores:
                    avg_dims[dname] = {
                        "score": round(sum(d["score"] for d in dim_scores) / len(dim_scores), 1),
                        "weight": dim_scores[0]["weight"],
                        "issues_count": sum(d["issues_count"] for d in dim_scores),
                    }
            result.metadata["quality_scores"] = {
                "overall_score": round(avg_score, 1),
                "grade": _score_to_grade(avg_score),
                "skill_count": len(all_quality),
                "dimensions": avg_dims,
            }
        return result

    def _validate_single_skill(self, skill_path: Path) -> ValidationResult:
        """Run the full 4-dimension quality analysis on one skill."""
        result = ValidationResult(
            validator_name="QUALITY",
            validator_description=self.description,
        )
        qs = QualityScoreResult(
            skill_name=skill_path.name,
            recommended_max_tokens=self.quality_config["efficiency"]["token_budget"]["max_tokens"],
        )

        manifest = self._find_skill_manifest(skill_path)
        if not manifest:
            result.add_finding(
                Finding(
                    category="QUALITY",
                    severity=Severity.HIGH,
                    check_name="skill_manifest",
                    message="SKILL.md not found",
                    file_path=str(skill_path),
                    metadata={"severity_locked": True},
                )
            )
            return result

        try:
            content = manifest.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            result.fail_gate(
                f"Cannot compute quality score for {manifest}: could not read the manifest as UTF-8 text ({exc})"
            )
            return result
        lines = content.split("\n")

        try:
            frontmatter_data = self._parse_frontmatter(content)
        except StructuredDataLimitError as exc:
            result.fail_gate(
                f"Cannot compute quality score for {manifest}: frontmatter exceeds the YAML complexity limits ({exc})"
            )
            return result
        if frontmatter_data:
            qs.has_frontmatter = True

        qs.skill_type = self.detect_skill_type(skill_path)
        logger.debug(f"Detected skill type for '{qs.skill_name}': {qs.skill_type}")

        instruction_headings = self.quality_config["efficiency"]["action_verbs"]["headings"]
        example_headings = self.quality_config["correctness"]["examples"]["headings"]
        list_format = self.quality_config["efficiency"]["list_format"]
        # Parse the list-format headings even when the rule is off, so the sections the other
        # rules see do not depend on its points.
        sections, literal_sections = markdown_atx_sections(
            content, (*instruction_headings, *list_format["headings"], *example_headings)
        )
        qs.has_instructions = any(heading in sections for heading in instruction_headings)

        nonlegacy_sections = sections.keys() - _LEGACY_ENGLISH_INSTRUCTION_HEADINGS

        def first_instruction_section(headings: list[str]) -> tuple[str, bool]:
            has_nonlegacy_section = bool(nonlegacy_sections.intersection(headings))
            for heading in headings:
                if heading in _LEGACY_ENGLISH_INSTRUCTION_HEADINGS:
                    if has_nonlegacy_section:
                        body = literal_sections.get(heading)
                        if body is None:
                            continue
                        return body if body.strip() else "", True
                    if heading in content:
                        # Keep the original literal lookup when no nonlegacy section applies.
                        body = content.partition(f"\n{heading}\n")[2]
                        return "" if body.startswith("## ") else body.partition("\n## ")[0], False
                elif bodies := sections.get(heading):
                    body = bodies[0]
                    return body if body.strip() else "", True
            return "", False

        instructions, _ = first_instruction_section(instruction_headings)
        list_section = first_instruction_section(list_format["headings"]) if list_format["points"] else ("", False)
        self._check_correctness(qs, content, skill_path, frontmatter_data, sections)
        self._check_discoverability(qs, content, frontmatter_data)
        self._check_reliability(qs, content, skill_path)
        self._check_efficiency(qs, content, lines, skill_path, frontmatter_data, instructions, list_section)
        self._check_spec_fields(qs, frontmatter_data)

        # Convert quality issues into SkillEvaluator Findings
        for qi in qs.all_issues:
            sev_map = {"error": Severity.HIGH, "warning": Severity.MEDIUM, "info": Severity.LOW}
            metadata: dict = {"dimension": qi.dimension, "deduction": qi.deduction}
            if len(qi.occurrence_lines) > 1:
                # The form in which the PII check lists the places of one finding: reports give
                # each place its own occurrence id, and the finding id leaves all of them out.
                metadata["occurrences"] = [{"file": str(manifest), "line": line} for line in qi.occurrence_lines]
            result.add_finding(
                Finding(
                    category="QUALITY",
                    severity=sev_map.get(qi.severity, Severity.LOW),
                    check_name=f"quality_{qi.dimension}",
                    message=qi.message,
                    file_path=str(manifest),
                    line_number=qi.line_number,
                    suggestion=qi.suggestion,
                    metadata=metadata,
                )
            )

        score = qs.overall_score
        if score < self.min_score:
            # A failing score can round up to the minimum shown in the report.
            shown = round(score, 1)
            if shown == self.min_score:
                shown = round(score, 6)
            detail = f"{shown}/100" if shown < self.min_score else "before rounding"
            result.fail_gate(f"Quality score {detail} is below the required {self.min_score}/100 in {manifest}")

        result.metadata["quality_scores"] = qs.to_dict()

        result.add_success(
            check_name="quality_score",
            message=f"Score: {score:.1f}/100 (Grade: {qs.grade})",
            overall_score=round(score, 1),
            grade=qs.grade,
            skill_type=qs.skill_type,
        )
        return result

    # -----------------------------------------------------------------
    # Frontmatter parsing
    # -----------------------------------------------------------------

    @staticmethod
    def _parse_frontmatter(content: str) -> dict | None:
        fm_match = FRONTMATTER_PATTERN.match(content)
        if not fm_match:
            return None
        try:
            # Bounded: a frontmatter block whose aliases expand far beyond its
            # size is rejected here instead of being stringified field by field.
            data = load_bounded_yaml(fm_match.group(1), last_key_wins=True)
            return data if isinstance(data, dict) else None
        except StructuredDataLimitError:
            raise
        except StructuredDataError:
            return None

    # -----------------------------------------------------------------
    # Correctness dimension (weight: 0.35)
    # -----------------------------------------------------------------

    def _check_correctness(
        self,
        qs: QualityScoreResult,
        content: str,
        skill_path: Path,
        frontmatter: dict | None,
        sections: dict[str, list[str]],
    ) -> None:
        dim = qs.correctness

        if frontmatter:
            self._check_frontmatter_correctness(dim, qs, frontmatter)

        # Type-specific checks
        self._check_type_specific(dim, qs, content, skill_path)

        # Examples — presence of ## Examples heading is enforced by SchemaValidator
        # at MEDIUM. Quality checks for actual example *content* (code fences, etc.).
        examples = self.quality_config["correctness"]["examples"]
        example_sections = [body for heading in examples["headings"] for body in sections.get(heading, ())]
        qs.has_examples = (
            "```" in content
            or any(marker in content for marker in examples["markers"])
            or any(section.strip() for section in example_sections)
        )
        legacy_heading = "## Examples" in examples["headings"] and "## Examples" in content
        if examples["points"] and not qs.has_examples and not example_sections and not legacy_heading:
            dim.deduct(examples["points"], "info", examples["message"], examples["suggestion"])

        # Windows-style paths
        if re.search(r"(?:scripts|references|assets)\\[\w\\]+", content):
            dim.deduct(
                10,
                "warning",
                "Windows-style paths detected",
                "Use forward slashes for cross-platform compatibility",
            )

        # README.md is an allowed, human-facing supporting file per SkillEvaluator
        # HOW_TO_CONTRIBUTE_SKILLS.md ("Optional Supporting Directories") and is
        # listed as a valid optional file in docs/TIER1.md. Under progressive
        # disclosure, agents only load a supporting file when SKILL.md references
        # it, so an unreferenced README.md costs zero agent context and must not
        # be penalized. The only genuine risk (Anthropic H2 / Codex skill-creator
        # guidance) is when SKILL.md links to README.md, which pulls human-facing
        # docs into the agent context window — flag just that case.
        if (skill_path / "README.md").exists() and self._references_readme(content):
            dim.deduct(
                5,
                "warning",
                "SKILL.md references README.md (pulls human-facing docs into agent context)",
                "Keep README.md human-facing and unreferenced; move any agent-facing "
                "content into SKILL.md or a references/ file",
            )

    @staticmethod
    def _references_readme(content: str) -> bool:
        """Return whether SKILL.md contains a parsed Markdown link to README.md."""
        for link_target in markdown_link_targets(content):
            path = _normalized_quality_local_path(link_target)
            if path is not None and path.casefold() == "readme.md":
                return True
        return False

    def _check_frontmatter_correctness(
        self,
        dim,
        _qs: QualityScoreResult,
        fm: dict,
    ) -> None:
        """Validate frontmatter fields that go beyond basic SchemaValidator checks."""
        # XML tags in non-name/description fields (Anthropic H3)
        for key, val in fm.items():
            if key in ("name", "description"):
                continue
            values = [str(val)]
            # A string argument-hint documents CLI placeholders (``<file> [--strict]``).
            if key == "argument-hint" and isinstance(val, str):
                values = [_mask_argument_hint(val)]
            elif key == "argument-hint" and isinstance(val, list) and val and all(isinstance(i, str) for i in val):
                # YAML reads an unquoted ``[<file>]`` hint as a list. Check every item and
                # the joined hint on its own, so a group split across items stays visible
                # and no tag forms across the boundary between two checked values.
                values = [*map(_mask_argument_hint, val), _mask_argument_hint(" ".join(val))]
            if any(XML_TAG_RE.search(checked) for checked in values):
                dim.deduct(
                    15,
                    "error",
                    f"XML tags in frontmatter field '{key}' (potential prompt injection)",
                    "Remove XML angle brackets from all frontmatter fields",
                )
                break

        name = str(fm.get("name", "")).strip()
        desc = str(fm.get("description", "")).strip()

        if name:
            if not re.match(r"^[a-z0-9-]+$", name):
                dim.deduct(
                    15,
                    "error",
                    f"Invalid name format: '{name}' (lowercase/numbers/hyphens only)",
                    "Use only lowercase letters, numbers, and hyphens",
                )
            reserved = self.quality_config["correctness"]["reserved_name"]
            matched = [term for term in reserved["terms"] if _contains_term(name, term)]
            if matched and reserved["points"]:
                dim.deduct(
                    reserved["points"],
                    "error",
                    f"{reserved['message']}: {', '.join(matched)}",
                    reserved["suggestion"],
                )
            if XML_TAG_RE.search(name):
                dim.deduct(15, "error", "Name contains XML tags", "Remove XML tags from skill name")

        if desc and XML_TAG_RE.search(desc):
            dim.deduct(15, "error", "Description contains XML tags", "Remove XML tags from description")

    def _check_type_specific(
        self,
        dim,
        qs: QualityScoreResult,
        content: str,
        skill_path: Path,
    ) -> None:
        """Apply type-specific correctness checks."""
        skill_type = qs.skill_type

        if skill_type in ("script-based", "hybrid"):
            script_files = self._executable_files(skill_path)
            if self._has_executable_directory(skill_path):
                qs.has_scripts = True
                qs.script_count = len(script_files)
                if qs.script_count == 0:
                    dim.deduct(
                        10, "warning", "scripts/ or tools/ exists but contains no .py, .sh, .mjs, .cjs or .js files"
                    )
            else:
                dim.deduct(
                    25,
                    "error",
                    "No scripts/ or tools/ directory found (detected as script-based skill)",
                    "Create scripts/ or tools/ with at least one executable script",
                )

            docs = self.quality_config["correctness"]["script_docs"]
            if docs["points"] and not (
                any(marker in content for marker in docs["markers"])
                or _contains_canonical_heading(content, docs["headings"])
            ):
                dim.deduct(docs["points"], "warning", docs["message"], docs["suggestion"])
            if "run_script" not in content and not self._runs_only_node_scripts(script_files):
                dim.deduct(
                    10,
                    "warning",
                    "Instructions don't mention 'run_script'",
                    "Add explicit run_script() call examples",
                )

        elif skill_type == "lib-based":
            lib_dir = self.find_lib_module(skill_path)
            if lib_dir:
                qs.has_lib_module = True
                if not (skill_path / "pyproject.toml").exists():
                    dim.deduct(
                        10,
                        "warning",
                        "Lib-based skill missing pyproject.toml",
                        "Add pyproject.toml with package metadata and dependencies",
                    )
                docs = self.quality_config["correctness"]["api_docs"]
                if docs["points"] and not _has_api_documentation(content, docs["terms"]):
                    dim.deduct(docs["points"], "warning", docs["message"], docs["suggestion"])
            else:
                dim.deduct(
                    15,
                    "warning",
                    "Detected as lib-based but no Python module found",
                    "Ensure module directory has __init__.py",
                )

            present_res = [d for d in QUALITY_RESOURCE_DIRS if (skill_path / d).exists()]
            if present_res:
                rule = self.quality_config["correctness"]["lib_resource_docs"]
                if rule["points"] and not _contains_any_term(content, rule["terms"]):
                    dim.deduct(
                        rule["points"],
                        "info",
                        f"{rule['message']}: {', '.join(present_res)}",
                        rule["suggestion"],
                    )

        elif skill_type == "resource-based":
            rule = self.quality_config["correctness"]["resource_docs"]
            if rule["points"] and not _contains_any_term(content, rule["terms"]):
                dim.deduct(rule["points"], "warning", rule["message"], rule["suggestion"])

        elif skill_type == "guide-only":
            body_lines = len([ln for ln in content.split("\n") if ln.strip()])
            if body_lines < 20:
                dim.deduct(
                    15,
                    "warning",
                    f"Guide-only skill has very little content ({body_lines} lines)",
                    "Guide skills should have detailed instructions since they have no code",
                )

    # -----------------------------------------------------------------
    # Discoverability dimension (weight: 0.25)
    # -----------------------------------------------------------------

    def _check_discoverability(
        self,
        qs: QualityScoreResult,
        content: str,
        frontmatter: dict | None,
    ) -> None:
        dim = qs.discoverability

        desc = ""
        if frontmatter:
            desc = str(frontmatter.get("description", "")).strip()

        if desc:
            too_short = self.quality_config["discoverability"]["description_too_short"]
            if too_short["points"] and len(desc) < too_short["min_chars"]:
                dim.deduct(
                    too_short["points"],
                    "warning",
                    f"{too_short['message']}: {len(desc)} chars, minimum {too_short['min_chars']}",
                    too_short["suggestion"],
                )
            # Checked independently of the minimum, so neither limit can hide the other rule.
            too_long = self.quality_config["discoverability"]["description_too_long"]
            if too_long["points"] and len(desc) > too_long["max_chars"]:
                dim.deduct(
                    too_long["points"],
                    "info",
                    f"{too_long['message']}: {len(desc)} chars, maximum {too_long['max_chars']}",
                    too_long["suggestion"],
                )

            rules = self.quality_config["discoverability"]
            self._deduct_unless_any_term(dim, desc, rules["trigger_words"], "info")
            self._deduct_if_any_term(dim, desc, rules["vague_words"], "warning")
            self._deduct_if_any_term(
                dim, _without_quoted_text(desc), rules["person_phrases"], "warning", flexible_spacing=False
            )

            # Broad description without negative triggers (M1)
            broad = rules["broad_description"]
            if (
                broad["points"]
                and len(desc) > broad["longer_than"]
                and _contains_any_term(desc, broad["terms"])
                and not _contains_any_term(desc, broad["negatives"], flexible_spacing=False)
            ):
                dim.deduct(broad["points"], "info", broad["message"], broad["suggestion"])

        purpose = self.quality_config["discoverability"]["purpose_heading"]
        if purpose["points"] and not _contains_canonical_heading(content, purpose["headings"]):
            dim.deduct(purpose["points"], "info", purpose["message"], purpose["suggestion"])

        sn = qs.skill_name
        name_short = self.quality_config["discoverability"]["name_too_short"]
        if name_short["points"] and len(sn) < name_short["min_chars"]:
            dim.deduct(name_short["points"], "warning", f"{name_short['message']}: '{sn}'", name_short["suggestion"])
        convention = self.quality_config["discoverability"]["name_convention"]
        if convention["points"] and not re.match(r"^[a-z][a-z0-9_-]*$", sn):
            dim.deduct(convention["points"], "warning", f"{convention['message']}: '{sn}'", convention["suggestion"])

    # -----------------------------------------------------------------
    # Reliability dimension (weight: 0.25)
    # -----------------------------------------------------------------

    def _check_reliability(
        self,
        qs: QualityScoreResult,
        content: str,
        skill_path: Path,
    ) -> None:
        dim = qs.reliability
        error_handling = self.quality_config["error_handling"]

        mentioned = error_handling["mentioned"]
        qs.has_error_handling = _contains_any_term(content, mentioned["terms"])
        if not qs.has_error_handling and mentioned["points"]:
            dim.deduct(mentioned["points"], "info", mentioned["message"], mentioned["suggestion"])

        # Type-aware code quality
        if qs.skill_type in ("script-based", "hybrid"):
            python_files = self._executable_files(skill_path, patterns=PYTHON_SCRIPT_PATTERNS)
            scripts = [py for py in python_files if py.name != "__init__.py"]
            self._check_code_error_handling(dim, scripts, error_handling["scripts"])
        elif qs.skill_type == "lib-based":
            lib_dir = QualityScoreValidator.find_lib_module(skill_path)
            if lib_dir:
                modules = [py for py in lib_dir.rglob("*.py") if py.name != "__init__.py"]
                self._check_code_error_handling(dim, modules, error_handling["lib"])

        for expected in self.quality_config["expected_headers"]:
            accepted_headings = [expected["heading"], *expected["alternatives"]]
            if not _contains_canonical_heading(content, accepted_headings):
                dim.deduct(expected["points"], "info", expected["message"], expected["suggestion"])

        # Opt-in: the packaged points are 0, so the body is read only when a custom file turns the
        # rule on. It is advisory: one info finding per skill, however many instructions it finds.
        unbounded = error_handling["unbounded_retry"]
        if unbounded["points"]:
            patterns = UnboundedRetryPatterns(
                *(_terms_regex(unbounded[setting]) for setting in ("actions", "terms", "bounds", "negations"))
            )
            found = find_unbounded_retries(content, patterns)
            if found:
                dim.deduct(
                    unbounded["points"],
                    "info",
                    f"{unbounded['message']}: {describe_unbounded_retries(found)}",
                    unbounded["suggestion"],
                    line_number=found[0].line,
                    occurrence_lines=unbounded_retry_lines(found),
                )

    @staticmethod
    def _deduct_if_any_term(dim, text: str, rule: TermsRule, severity: str, *, flexible_spacing: bool = True) -> None:
        """Deduct when the text contains one of the rule's terms; points 0 turns the rule off."""
        if rule["points"] and _contains_any_term(text, rule["terms"], flexible_spacing=flexible_spacing):
            dim.deduct(rule["points"], severity, rule["message"], rule["suggestion"])

    @staticmethod
    def _deduct_unless_any_term(dim, text: str, rule: TermsRule, severity: str) -> None:
        """Deduct when the text contains none of the rule's terms; points 0 turns the rule off."""
        if rule["points"] and not _contains_any_term(text, rule["terms"]):
            dim.deduct(rule["points"], severity, rule["message"], rule["suggestion"])

    @staticmethod
    def _check_code_error_handling(dim, files: list[Path], rule: CodeErrorHandlingRule) -> None:
        if not rule["points"]:
            return
        unhandled = []
        for path in files:
            try:
                code = path.read_text(encoding="utf-8")
            except Exception:
                continue
            has_try = "try:" in code and "except" in code
            if not (has_try or any(marker in code for marker in rule["markers"])):
                unhandled.append(path.name)
        if unhandled:
            dim.deduct(rule["points"], "info", f"{rule['message']}: {', '.join(unhandled[:3])}", rule["suggestion"])

    # -----------------------------------------------------------------
    # Efficiency dimension (weight: 0.15)
    # -----------------------------------------------------------------

    def _check_efficiency(
        self,
        qs: QualityScoreResult,
        content: str,
        lines: list[str],
        skill_path: Path,
        _frontmatter: dict | None,
        instructions: str | None,
        list_section: tuple[str, bool],
    ) -> None:
        dim = qs.efficiency

        # Token estimates (characters / QUALITY_CHARS_PER_TOKEN); not a tokenizer count
        qs.total_tokens = len(content) // QUALITY_CHARS_PER_TOKEN
        fm_match = FRONTMATTER_PATTERN.match(content)
        if fm_match and _frontmatter:
            qs.frontmatter_tokens = len(fm_match.group(1)) // QUALITY_CHARS_PER_TOKEN
            qs.instructions_tokens = len(fm_match.group(2)) // QUALITY_CHARS_PER_TOKEN

        # The token budget is a recommendation: exceeding it is advisory (MEDIUM),
        # and the deduction still counts toward the --min-score gate.
        budget = self.quality_config["efficiency"]["token_budget"]
        if budget["points"] and qs.total_tokens > budget["max_tokens"]:
            dim.deduct(
                budget["points"],
                "warning",
                (
                    f"{budget['message']}: ~{qs.total_tokens} estimated tokens at {QUALITY_CHARS_PER_TOKEN} "
                    f"characters per token, recommended max <{budget['max_tokens']}; a real tokenizer may count more"
                ),
                budget["suggestion"],
            )

        # Repetition (compare against non-empty lines to avoid false positives from blank lines)
        repetition = self.quality_config["efficiency"]["line_repetition"]
        non_empty = [ln for ln in lines if ln.strip()]
        stripped = {ln.strip() for ln in non_empty}
        ratio = repetition["min_unique_ratio"]
        # Compare the share itself: multiplying the line count by the ratio can round a file
        # that sits exactly at the minimum (7 of 25 at 0.28) below it.
        if repetition["points"] and stripped and len(stripped) / len(non_empty) < ratio:
            # Round the measured share down and print the minimum from its shortest decimal form,
            # so a finding never prints a share equal to the minimum.
            unique_percent = 100 * len(stripped) // len(non_empty)
            minimum_percent = format((Decimal(repr(ratio)) * 100).normalize(), "f")
            dim.deduct(
                repetition["points"],
                "info",
                f"{repetition['message']}: {unique_percent}% unique lines, minimum {minimum_percent}%",
                repetition["suggestion"],
            )

        # Instruction clarity
        action_verbs = self.quality_config["efficiency"]["action_verbs"]
        if instructions:
            self._deduct_unless_any_term(dim, instructions, action_verbs, "warning")
        # The list-format rule reads its own headings, independently of action verbs.
        list_format = self.quality_config["efficiency"]["list_format"]
        list_instructions, is_markdown_section = list_section
        if list_instructions:
            uses_list = (
                markdown_has_list(list_instructions)
                if is_markdown_section
                else any(marker in list_instructions for marker in ("- ", "1.", "* "))
            )
            if not uses_list:
                dim.deduct(list_format["points"], "info", list_format["message"], list_format["suggestion"])

        # Corporate buzzwords
        self._deduct_if_any_term(dim, content, self.quality_config["efficiency"]["buzzwords"], "info")

        # Reference file naming
        refs_dir = skill_path / "references"
        if refs_dir.exists():
            reference_names = self.quality_config["efficiency"]["reference_names"]
            if reference_names["points"]:
                vague = {normalize("NFC", term).casefold() for term in reference_names["terms"]}
                for ref in refs_dir.glob("*.md"):
                    stem = normalize("NFC", ref.stem)
                    minimum = (
                        reference_names["min_unspaced_chars"]
                        if _UNSPACED_SCRIPT_RE.search(stem)
                        else reference_names["min_chars"]
                    )
                    if stem.isdigit() or stem.casefold() in vague or len(stem) < minimum:
                        dim.deduct(
                            reference_names["points"],
                            "info",
                            f"{reference_names['message']}: {ref.name}",
                            reference_names["suggestion"],
                        )
                        break

            # Deeply nested references. Files are read in name order, so the file named in the
            # message (and with it the finding_id) does not depend on the directory listing order.
            nested = self.quality_config["efficiency"]["nested_references"]
            if nested["points"]:
                for ref in sorted(refs_dir.glob("*.md"), key=lambda path: path.name):
                    try:
                        rc = ref.read_text(encoding="utf-8")
                        if _has_nested_markdown_reference(rc):
                            dim.deduct(
                                nested["points"], "warning", f"{nested['message']} in {ref.name}", nested["suggestion"]
                            )
                            break
                    except Exception:
                        pass

            # Non-doc files in references/, in name order like the nested-reference check
            non_doc = self.quality_config["efficiency"]["non_doc_reference"]
            if non_doc["points"]:
                suffixes = set(non_doc["suffixes"])
                for ref in sorted(refs_dir.iterdir(), key=lambda path: path.name):
                    if ref.is_file() and ref.suffix in suffixes:
                        dim.deduct(
                            non_doc["points"], "info", f"{non_doc['message']}: {ref.name}", non_doc["suggestion"]
                        )
                        break

    # -----------------------------------------------------------------
    # SKILL_SPEC field checks (adds to correctness)
    # -----------------------------------------------------------------

    def _check_spec_fields(self, qs: QualityScoreResult, frontmatter: dict | None) -> None:
        if not frontmatter:
            return
        metadata = frontmatter.get("metadata")
        if not isinstance(metadata, dict):
            # A list, string, or scalar is invalid metadata per the schema; score it
            # as absent metadata rather than indexing into it.
            metadata = {}

        nested_fields = {
            "author": "Author name or team (under metadata:)",
            "tags": "Categorization tags (under metadata:, list of 1-5 items)",
        }
        for field_name, desc in nested_fields.items():
            if field_name not in metadata or metadata[field_name] is None:
                qs.correctness.deduct(
                    5,
                    "warning",
                    f"SKILL_SPEC recommended field missing: 'metadata.{field_name}'",
                    f"Add '{field_name}' under metadata: — {desc}",
                )


def _score_to_grade(score: float) -> str:
    """Convert numeric score to letter grade (module-level helper for folder aggregation)."""
    from skillevaluator.models.quality import score_to_grade

    return score_to_grade(score)
