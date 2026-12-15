# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared command and report status, retaining the stricter publication assessment.

A confirmed failure outranks incomplete evidence; incomplete evidence outranks a
pass. Advisory results retain their own status without changing the recorded exit
gate. Publication continues to use the existing provenance and coverage contract.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING

from skillevaluator.models.result import Severity

if TYPE_CHECKING:
    from skillevaluator.models.result import Finding, ValidationResult
    from skillevaluator.reporting.base import PublicationAssessment
from skillevaluator.reporting.base import (
    assess_publication,
    is_cleanly_skipped,
    is_tier2_validator_name,
    is_tier3_result,
    passes_required_gate,
)


class Status(StrEnum):
    PASSED = "passed"
    NEUTRAL = "neutral"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    SKIPPED = "skipped"
    NOT_RUN = "not_run"

    @property
    def verdict(self) -> str:
        return {"passed": "PASS", "failed": "FAIL", "not_run": "NOT RUN"}.get(self.value, self.value.upper())


@dataclass(frozen=True)
class TierStatus:
    tier: int
    status: Status
    blocking: bool | None
    results: tuple[ValidationResult, ...]


@dataclass(frozen=True)
class RunStatus:
    headline: Status
    tiers: Mapping[int, TierStatus]
    missing: tuple[str, ...]
    advisory: tuple[str, ...]
    _outcomes: Mapping[int, Status] = field(repr=False)
    _publication: Callable[[], PublicationAssessment] = field(repr=False, compare=False)

    @cached_property
    def publication_assessment(self) -> PublicationAssessment:
        """Cache the existing assessment for final presentation consumers."""
        return self._publication()

    @cached_property
    def publication(self) -> Status:
        """Assess publication once, only on surfaces that need its stricter verdict."""
        return {
            "pass": Status.PASSED,
            "neutral": Status.NEUTRAL,
            "fail": Status.FAILED,
            "incomplete": Status.INCOMPLETE,
        }[self.publication_assessment.status]

    def of(self, result: ValidationResult) -> Status:
        outcome = self._outcomes.get(id(result))
        return outcome if outcome is not None else result_status(result)


def finding_blocks(result: ValidationResult, finding: Finding) -> bool:
    """Return whether *finding* blocks *result*.

    A finding blocks when its severity is an error or when the validator recorded
    its legacy line in ``result.errors`` (for example a MEDIUM finding added with
    ``is_error=True``, or one under a fail-on-medium policy).
    """
    severity = finding.severity
    if (isinstance(severity, Severity) and severity.is_error()) or finding.to_legacy_string() in result.errors:
        return True
    # Folder merges prefix legacy errors and place those same labels inside
    # finding paths. Respect fail-on-medium/low in either representation.
    location, prefix = finding.location or "", ""
    while location.startswith("[") and "] " in location:
        label, _, location = location.partition("] ")
        prefix += label + "] "
        if f"{prefix}{finding.tag} {finding.message} in {location}" in result.errors:
            return True
    return False


def _blocking_finding(result: ValidationResult) -> bool:
    return any(finding_blocks(result, finding) for finding in result.findings)


def result_status(result: ValidationResult) -> Status:
    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    if _blocking_finding(result) or metadata.get("confirmed_failure") is True:
        return Status.FAILED
    if is_tier3_result(result):
        payload = metadata.get("agent_eval")
        payload = payload if isinstance(payload, dict) else {}
        summary = payload.get("summary")
        summary = summary if isinstance(summary, dict) else {}
        verdicts = {str(payload.get("verdict") or "").lower(), str(summary.get("verdict") or "").lower()}
        if metadata.get("tier3_gate_failures") or "fail" in verdicts:
            return Status.FAILED
        # The run budget can leave planned attempts not run after a completed
        # run; a run that failed keeps its failure.
        if "inconclusive" in verdicts or ("incomplete" in verdicts and result.passed):
            return Status.INCOMPLETE
    if result.is_incomplete:
        return Status.INCOMPLETE
    if is_cleanly_skipped(result):
        return Status.SKIPPED if passes_required_gate(result) else Status.FAILED
    return Status.PASSED if result.passed else Status.FAILED


def result_tier(result: ValidationResult) -> int:
    gate = result.metadata.get("gating")
    if isinstance(gate, dict) and type(gate.get("tier")) is int and gate["tier"] in (1, 2, 3):
        return gate["tier"]
    return 3 if is_tier3_result(result) else 2 if is_tier2_validator_name(result.validator_name) else 1


def _combined(outcomes: Iterable[Status]) -> Status:
    outcomes = set(outcomes)
    return next(
        (
            status
            for status in (Status.FAILED, Status.INCOMPLETE, Status.NEUTRAL, Status.PASSED, Status.SKIPPED)
            if status in outcomes
        ),
        Status.NOT_RUN,
    )


def resolve_run_status(results: Iterable[ValidationResult], *, agent_eval=None, expected_skill_name=None) -> RunStatus:
    results = tuple(results)
    outcomes = {id(result): result_status(result) for result in results}
    failing = [outcomes[id(result)] for result in results if not passes_required_gate(result)]
    headline = (
        Status.PASSED
        if not failing
        else Status.INCOMPLETE
        if all(s == Status.INCOMPLETE for s in failing)
        else Status.FAILED
    )
    tiers = {}
    for number in (1, 2, 3):
        members = tuple(result for result in results if result_tier(result) == number)
        blocking = [
            r.metadata["gating"].get("blocking", True) for r in members if isinstance(r.metadata.get("gating"), dict)
        ]
        tiers[number] = TierStatus(
            number, _combined(outcomes[id(r)] for r in members), any(blocking) if blocking else None, members
        )

    def publication_assessment() -> PublicationAssessment:
        return assess_publication(list(results), agent_eval, expected_skill_name=expected_skill_name)

    return RunStatus(
        headline,
        MappingProxyType(tiers),
        tuple(dict.fromkeys(tool for result in results for tool in result.incomplete_scans)),
        tuple(
            f"{r.validator_name}: {outcomes[id(r)].value}"
            for r in results
            if isinstance(r.metadata.get("gating"), dict)
            and not r.metadata["gating"].get("blocking", True)
            and outcomes[id(r)] != Status.PASSED
        ),
        MappingProxyType(outcomes),
        publication_assessment,
    )
