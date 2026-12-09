# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run member-oriented checks against an explicit, boundary-aware inventory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.validators.base import ValidatorBase


@dataclass
class SkillMemberScope:
    """Members and refused paths discovered independently of harness coverage."""

    members: list[Path] = field(default_factory=list)
    problems: dict[Path, str] = field(default_factory=dict)

    def validator[Validator: ValidatorBase](self, validator_type: type[Validator], **options: Any) -> Validator:
        """Keep each validator's rollup, restricting its folder-discovery seam.

        The override belongs to this instance's local subclass; other callers
        retain normal discovery. Single-skill validation still owns everything
        inside its skill, including templates and script resources.
        """
        members = tuple(self.members)

        class SelectedMembers(validator_type):
            def _find_all_skills(self, _root_path: Path) -> list[Path]:
                return list(members)

        return SelectedMembers(**options)

    def discovery_result(self) -> ValidationResult | None:
        if not self.problems:
            return None
        result = ValidationResult(
            validator_name="Skill Discovery",
            validator_description="Discover live skill members without following links",
        )
        for path, problem in self.problems.items():
            result.add_finding(
                Finding(
                    category="SCHEMA",
                    severity=Severity.HIGH,
                    check_name="skill_discovery",
                    message=problem,
                    file_path=str(path),
                )
            )
        result.mark_scan_incomplete("skill-discovery")
        return result


def member_validator[Validator: ValidatorBase](
    validator_type: type[Validator], scope: SkillMemberScope | None, **options: Any
) -> Validator:
    return validator_type(**options) if scope is None else scope.validator(validator_type, **options)
