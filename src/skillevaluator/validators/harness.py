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
        missing_target = False
        try:
            skill_path.lstat()
        except (FileNotFoundError, NotADirectoryError):
            missing_target = True
        except OSError:
            # Unreadable existing targets still need coverage diagnostics.
            pass
        # A missing input or empty profile selection performs no evaluation.
        # lstat preserves existing dangling references for bounded assessment.
        manifest = skill_path.absolute() if skill_path.name.casefold() == "skill.md" and skill_path.is_file() else None
        target = manifest.parent if manifest is not None else skill_path
        block = (
            evaluate_target(target, profiles, self.config, skill_manifest=manifest)
            if profiles and not missing_target
            else {}
        )
        if not block:
            result.metadata.update(
                skipped=True,
                skip_reason="No supported skills or plugins found" if profiles else "No harness profiles found",
            )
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
        # Coverage placeholders explain why rules could not run; they are not
        # completed profile evaluations. Keep them in findings and reports.
        evaluated = [
            (source, row)
            for source, rows in block.items()
            for row in rows
            if row.get("artifact_type") != "collection"
            and row.get("skill_content_status") != "unassessed"
            and row.get("catalog", {}).get("evaluation_performed") is not False
        ]
        harnesses = list(dict.fromkeys(row["harness"] for _, row in evaluated))
        if harnesses:
            evaluations = len(evaluated)
            # A target profile can select a different manifest (or the default
            # layout) of the same plugin. Source rows are evidence, not units.
            artifacts = {
                (
                    row.get("artifact_type", "skill"),
                    (row.get("plugin_root") or source) if row.get("artifact_type") == "plugin" else source,
                )
                for source, row in evaluated
            }
            plugins_evaluated = sum(kind == "plugin" for kind, _ in artifacts)
            artifact_metadata = (
                {"plugins_evaluated": plugins_evaluated, "artifacts_evaluated": len(artifacts)}
                if plugins_evaluated
                else {}
            )
            unit = "skill" if all(kind == "skill" for kind, _ in artifacts) else "artifact"
            result.add_success(
                "harness_profile_evaluation",
                f"Completed {evaluations} harness profile evaluation(s) across {len(artifacts)} {unit}(s).",
                harnesses=harnesses,
                profiles_evaluated=len(harnesses),
                skills_evaluated=sum(kind == "skill" for kind, _ in artifacts),
                evaluations_performed=evaluations,
                **artifact_metadata,
            )
        return result
