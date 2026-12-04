# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Advisory Tier 1 check: how each agent harness loads the skill, from versioned profiles."""

from __future__ import annotations

from pathlib import Path

from skillevaluator.harness.evaluation import evaluate_target
from skillevaluator.harness.overlay import load_profiles
from skillevaluator.models.result import Finding, Severity, ValidationResult
from skillevaluator.validators.base import ValidatorBase

HARNESS_METADATA_KEY = "harness_compatibility"
# Below the default gate (HIGH), so the check never fails a run unless a policy raises it.
_SEVERITY = {"not_loaded": Severity.MEDIUM, "degraded": Severity.LOW, "advisory": Severity.INFO}


class HarnessValidator(ValidatorBase):
    """Evaluate skills and plugins against the selected harness profiles."""

    def __init__(
        self, harnesses: str | None = None, profiles_dir: Path | None = None, config: dict | None = None
    ) -> None:
        self.harnesses = harnesses or "all"
        self.profiles_dir = profiles_dir
        self.config = config

    @property
    def name(self) -> str:
        return "Harness Compatibility"

    @property
    def description(self) -> str:
        return "Advisory: whether each agent harness loads, degrades or drops skills and plugins"

    def validate(self, skill_path: Path) -> ValidationResult:
        profiles = load_profiles(self.harnesses, self.profiles_dir)
        result = ValidationResult(validator_name=self.name, validator_description=self.description)
        block = evaluate_target(skill_path, profiles, self.config)
        if not block:
            result.metadata.update(skipped=True, skip_reason="No supported skills or plugins found")
        for source, rows in block.items():
            for row in rows:
                for finding in row["findings"]:
                    result.add_finding(
                        Finding(
                            category="HARNESS",
                            severity=_SEVERITY[finding["effect"]],
                            check_name=finding["id"],
                            message=f"{row['harness']}: {finding['message']}",
                            suggestion=finding.get("fix"),
                            file_path=finding.get("source_path") or row.get("source_path", source),
                            metadata={
                                "harness": row["harness"],
                                "effect": finding["effect"],
                                "verified_version": row["verified_version"],
                                "verified_date": row["verified_date"],
                                **{
                                    key: row[key]
                                    for key in (
                                        "artifact_type",
                                        "coverage",
                                        "parent_plugin",
                                        "parent_plugin_status",
                                        "parent_plugin_coverage",
                                        "skill_content_status",
                                        "requires_plugin_load",
                                        "delivery_status",
                                    )
                                    if key in row
                                },
                            },
                        )
                    )
        result.metadata[HARNESS_METADATA_KEY] = block
        harnesses = list(dict.fromkeys(row["harness"] for rows in block.values() for row in rows))
        if harnesses:
            evaluations = sum(len(rows) for rows in block.values())
            # A target profile can select a different manifest (or the default
            # layout) of the same plugin. Source rows are evidence, not units.
            artifacts = {
                (
                    row.get("artifact_type", "skill"),
                    (row.get("plugin_root") or source) if row.get("artifact_type") == "plugin" else source,
                )
                for source, rows in block.items()
                for row in rows
            }
            result.add_success(
                "harness_profile_evaluation",
                f"Completed {evaluations} harness profile evaluation(s) across {len(artifacts)} artifact(s).",
                harnesses=harnesses,
                profiles_evaluated=len(harnesses),
                skills_evaluated=sum(kind == "skill" for kind, _ in artifacts),
                plugins_evaluated=sum(kind == "plugin" for kind, _ in artifacts),
                artifacts_evaluated=len(artifacts),
                evaluations_performed=evaluations,
            )
        return result
