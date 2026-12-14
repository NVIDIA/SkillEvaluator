# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Quality score models for SkillEvaluator-compatible 4-dimension skill evaluation.

Ported from SkillEvaluator SkillQualityAnalyzer scoring system. Provides:
- QualityDimension: individual dimension score (0-100) with weight and issues
- QualityScoreResult: composite result with overall score, grade, and metadata
- PluginQualityScoreResult: the same four dimensions for a plugin's own parts
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial

from skillevaluator.constants import (
    QUALITY_CHARS_PER_TOKEN,
    QUALITY_GRADE_THRESHOLDS,
    QUALITY_SCORE_WEIGHTS,
)


@dataclass
class QualityIssue:
    """A quality issue found during dimension analysis."""

    severity: str  # "error", "warning", "info"
    dimension: str  # "correctness", "discoverability", "reliability", "efficiency"
    message: str
    suggestion: str | None = None
    deduction: float = 0.0
    line_number: int | None = None  # line of SKILL.md the issue points at, when it has one
    occurrence_lines: tuple[int, ...] = ()  # every line of SKILL.md it was found on, when on several
    rule: str | None = None  # config rule id; the skill score leaves it unset


@dataclass
class QualityDimension:
    """Score for a single quality dimension."""

    name: str
    score: float = 100.0
    weight: float = 0.0
    issues: list[QualityIssue] = field(default_factory=list)

    @property
    def weighted_score(self) -> float:
        return self.score * self.weight

    @property
    def issues_count(self) -> int:
        return len(self.issues)

    def deduct(
        self,
        amount: float,
        severity: str,
        message: str,
        suggestion: str | None = None,
        *,
        line_number: int | None = None,
        occurrence_lines: Iterable[int] = (),
        rule: str | None = None,
    ) -> None:
        """Deduct from score and record the issue."""
        self.issues.append(
            QualityIssue(
                severity=severity,
                dimension=self.name,
                message=message,
                suggestion=suggestion,
                deduction=amount,
                line_number=line_number,
                occurrence_lines=tuple(occurrence_lines),
                rule=rule,
            )
        )
        self.score = max(0.0, self.score - amount)

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 1),
            "weight": self.weight,
            "issues_count": self.issues_count,
            "issues": [
                {
                    "severity": i.severity,
                    "message": i.message,
                    "suggestion": i.suggestion,
                    "deduction": i.deduction,
                    **({"line_number": i.line_number} if i.line_number is not None else {}),
                    **({"rule": i.rule} if i.rule is not None else {}),
                }
                for i in self.issues
            ],
        }


def score_to_grade(score: float) -> str:
    """Convert numeric score to letter grade."""
    for threshold, grade in QUALITY_GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


def _new_dimension(name: str) -> QualityDimension:
    """One weighted dimension that starts at 100."""
    return QualityDimension(name=name, weight=QUALITY_SCORE_WEIGHTS[name])


class _DimensionScores:
    """Composite score, grade and issues over the four weighted dimensions of a score result."""

    correctness: QualityDimension
    discoverability: QualityDimension
    reliability: QualityDimension
    efficiency: QualityDimension

    @property
    def overall_score(self) -> float:
        return (
            self.correctness.weighted_score
            + self.discoverability.weighted_score
            + self.reliability.weighted_score
            + self.efficiency.weighted_score
        )

    @property
    def grade(self) -> str:
        return score_to_grade(self.overall_score)

    @property
    def all_issues(self) -> list[QualityIssue]:
        return self.correctness.issues + self.discoverability.issues + self.reliability.issues + self.efficiency.issues

    @property
    def dimensions(self) -> list[QualityDimension]:
        return [self.correctness, self.discoverability, self.reliability, self.efficiency]

    def dimensions_dict(self) -> dict:
        return {dimension.name: dimension.to_dict() for dimension in self.dimensions}


@dataclass
class QualityScoreResult(_DimensionScores):
    """Complete quality score result for a skill.

    Carries the 4-dimension scores, overall composite, grade, skill type,
    and metadata. Designed to be serialized into result.metadata["quality_scores"]
    for consumption by all reporters.
    """

    skill_name: str = ""
    skill_type: str = "unknown"

    correctness: QualityDimension = field(default_factory=partial(_new_dimension, "correctness"))
    discoverability: QualityDimension = field(default_factory=partial(_new_dimension, "discoverability"))
    reliability: QualityDimension = field(default_factory=partial(_new_dimension, "reliability"))
    efficiency: QualityDimension = field(default_factory=partial(_new_dimension, "efficiency"))

    # Metrics
    total_tokens: int = 0
    recommended_max_tokens: int | None = None  # token budget in force; None when no config was applied
    frontmatter_tokens: int = 0
    instructions_tokens: int = 0
    script_count: int = 0
    has_examples: bool = False
    has_error_handling: bool = False
    has_frontmatter: bool = False
    has_instructions: bool = False
    has_scripts: bool = False
    has_lib_module: bool = False

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 1),
            "grade": self.grade,
            "skill_type": self.skill_type,
            "skill_name": self.skill_name,
            "dimensions": self.dimensions_dict(),
            "metrics": {
                "total_tokens": self.total_tokens,
                "estimated_tokens": self.total_tokens,
                "estimate_method": f"characters/{QUALITY_CHARS_PER_TOKEN}",
                **(
                    {"recommended_max_tokens": self.recommended_max_tokens}
                    if self.recommended_max_tokens is not None
                    else {}
                ),
                "frontmatter_tokens": self.frontmatter_tokens,
                "instructions_tokens": self.instructions_tokens,
                "script_count": self.script_count,
                "has_examples": self.has_examples,
                "has_error_handling": self.has_error_handling,
                "has_frontmatter": self.has_frontmatter,
                "has_instructions": self.has_instructions,
                "has_scripts": self.has_scripts,
                "has_lib_module": self.has_lib_module,
            },
        }


@dataclass
class PluginQualityScoreResult(_DimensionScores):
    """Quality score of a plugin's own parts: its manifest, commands, agents, hooks and README.

    Bundled skills keep their own :class:`QualityScoreResult`; they are not averaged into this score.
    """

    plugin_name: str = ""
    manifest: str = ""
    manifest_type: str = ""
    correctness: QualityDimension = field(default_factory=partial(_new_dimension, "correctness"))
    discoverability: QualityDimension = field(default_factory=partial(_new_dimension, "discoverability"))
    reliability: QualityDimension = field(default_factory=partial(_new_dimension, "reliability"))
    efficiency: QualityDimension = field(default_factory=partial(_new_dimension, "efficiency"))
    # Rules that were not evaluated for this plugin, such as hook rules for a manifest of another client.
    not_applicable: list[str] = field(default_factory=list)

    @property
    def overall_score(self) -> float:
        """Use the same one-decimal score for display, grade and the advisory minimum."""
        return round(super().overall_score, 1)

    def to_dict(self) -> dict:
        return {
            "scope": "plugin",
            "plugin_name": self.plugin_name,
            "manifest": self.manifest,
            "manifest_type": self.manifest_type,
            "overall_score": self.overall_score,
            "grade": self.grade,
            "error_rules": sorted(
                {issue.rule for issue in self.all_issues if issue.severity == "error" and issue.rule}
            ),
            "dimensions": self.dimensions_dict(),
            "not_applicable": list(self.not_applicable),
        }
