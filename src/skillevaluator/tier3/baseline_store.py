# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Comparison identities and validated, retained baseline evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

from skillevaluator.tier3.evidence_digest import evidence_digest
from skillevaluator.tier3.results_location import ordered_run_directories, run_directory_sort_key

_NON_COMPARISON_FIELDS = frozenset(
    {
        "n_concurrent",
        "jobs_retained",
        "credential_validation",
        "evaluated_source",
        "config_file",
        "private_comparisons",
        "baseline",
        "reuse_baseline",
        "compare_to",
        "prior_version_comparison",
        "budget",
        "tolerate_baseline_timeouts",
        "case_selection",
        "max_cases",
        # Gym's own rollout reward. SkillEvaluator scores come from the verifier files either way.
        "reward_key",
    }
)
_ARM_TASK_NAME_SUFFIX = re.compile(r"(?m)^(\s*name\s*=\s*['\"][^'\"\r\n]*)-(?:with|without)-skill(['\"]\s*(?:#.*)?)$")
_ARM_TASK_DIR_SUFFIX = re.compile(r"-(?:with|without)-skill$")
# A planted credential canary holds a fresh random token in every task, so no baseline could ever match without this.
_CANARY_ENTRY_KEY = "skilleval_canary"
_ARM_NEUTRAL_ENTRY_FIELDS = frozenset({"has_skill", "evaluated_skill", "workspace_skill_names"})
_CANARY_CONTEXT_PREFIX = "environment/skilleval-canary/"
_CANARY_ENV_LINE = re.compile(r'(?m)^"SKILLEVAL_CANARY_API_KEY" = "[^"\r\n]*"\r?\n')
BASELINE_ANNOTATION_KEYS = (
    "_trial_name",
    "_trial_root_name",
    "_step_name",
    "_started_at",
    "_attempt_ordinal",
    "_trusted_task_selector",
    "_arm_suffix",
    "_authoritative_entry_id",
    "_result_entry_id",
    "_trusted_case_identity_unresolved",
    "_judge_models",
    "_trajectory_summary",
)


def measured_condition_usage(condition_dir: Path) -> dict[str, float | None]:
    """Sum observed trajectory counters; missing measurements remain unavailable."""
    fields = ("total_prompt_tokens", "total_completion_tokens", "total_cached_tokens", "total_cost_usd")
    values: dict[str, list[float]] = {field: [] for field in fields}
    seen = set()
    complete = True
    for reward_path in sorted((condition_dir / "trials").glob("*/reward.json")):
        try:
            reward = json.loads(reward_path.read_text(encoding="utf-8"))
            trial_id = reward["trial_id"]
            if trial_id in seen:
                complete = False
                continue
            seen.add(trial_id)
            trajectory = json.loads(reward_path.with_name("trajectory.json").read_text(encoding="utf-8"))
            metrics = trajectory["final_metrics"]
            if not isinstance(metrics, dict):
                complete = False
                continue
            for field in fields:
                value = metrics.get(field)
                if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                    values[field].append(value)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            complete = False
    return {
        field: sum(counters) if complete and counters and len(counters) == len(seen) else None
        for field, counters in values.items()
    }


def identity_dataset_digest(task_dirs: Sequence[Path], *, planted_canary: bool = False) -> str:
    """Hash staged baseline entries without fields that identify one comparison arm."""
    excluded_fields = _ARM_NEUTRAL_ENTRY_FIELDS | {_CANARY_ENTRY_KEY} if planted_canary else _ARM_NEUTRAL_ENTRY_FIELDS
    entries = []
    for task_dir in sorted(task_dirs, key=lambda path: path.name):
        task_name = _ARM_TASK_DIR_SUFFIX.sub("", task_dir.name)
        entry_path = task_dir / "tests" / "entry.json"
        if entry_path.is_file():
            entry = json.loads(entry_path.read_text(encoding="utf-8"))
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid staged entry: {entry_path}")
        else:
            entry = None
        entries.append(
            {
                "task": task_name,
                "entry": (
                    {key: value for key, value in entry.items() if key not in excluded_fields}
                    if isinstance(entry, dict)
                    else None
                ),
            }
        )
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _entry_without_canary(content: bytes) -> bytes:
    """A staged entry without its planted canary; an entry that holds none is hashed as it is."""
    try:
        entry = json.loads(content.decode("utf-8"))
    except ValueError:
        return content
    if not isinstance(entry, dict) or _CANARY_ENTRY_KEY not in entry:
        return content
    del entry[_CANARY_ENTRY_KEY]
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def baseline_task_tree_digest(
    task_dirs_by_agent: dict[str, Sequence[Path]],
    *,
    planted_canary: bool = False,
    verifier_contexts_by_task: Mapping[Path, Sequence[Path]] | None = None,
) -> str:
    """Hash staged kinds, runtime-context permissions and contents, normalizing metadata and arm names."""
    digest = hashlib.sha256(b"skillevaluator-baseline-task-tree-v2\0")
    for agent, task_dirs in sorted(task_dirs_by_agent.items()):
        for task_dir in sorted(task_dirs, key=lambda path: path.name):
            verifier_contexts = (verifier_contexts_by_task or {}).get(task_dir, ())
            task_name = _ARM_TASK_DIR_SUFFIX.sub("", task_dir.name)
            header = f"{agent}/{task_name}".encode()
            digest.update(len(header).to_bytes(8, "big"))
            digest.update(header)
            for path in sorted(task_dir.rglob("*")):
                relative = path.relative_to(task_dir).as_posix()
                if relative == "environment/repo-context.json" or (
                    planted_canary and relative.startswith(_CANARY_CONTEXT_PREFIX)
                ):
                    continue
                metadata = path.lstat()
                if stat.S_ISLNK(metadata.st_mode):
                    content = b"symlink\0" + path.readlink().as_posix().encode("utf-8")
                elif stat.S_ISREG(metadata.st_mode):
                    if relative == "task.toml":
                        text = _ARM_TASK_NAME_SUFFIX.sub(r"\1\2", path.read_bytes().decode("utf-8"), count=1)
                        content = (_CANARY_ENV_LINE.sub("", text) if planted_canary else text).encode("utf-8")
                    elif planted_canary and relative == "tests/entry.json":
                        content = _entry_without_canary(path.read_bytes())
                    else:
                        content = None
                elif stat.S_ISDIR(metadata.st_mode):
                    content = b""
                else:
                    continue
                file_header = relative.encode("utf-8")
                digest.update(len(file_header).to_bytes(8, "big"))
                digest.update(file_header)
                digest.update(stat.S_IFMT(metadata.st_mode).to_bytes(4, "big"))
                # Runtime payloads include inputs, repo/linked context, skills and authored sidecar/native files.
                # Plain Docker COPY exposes group/other bits to non-root users; local copy also preserves roots.
                # Generated runtime directories and Dockerfiles have fixed modes; authored controls retain theirs.
                # Other generated metadata and platform-dependent symlink modes remain umask-neutral.
                runtime_context = relative.startswith("environment/") or any(
                    path.is_relative_to(context) for context in verifier_contexts
                )
                mode_mask = 0o7777 if runtime_context and not stat.S_ISLNK(metadata.st_mode) else 0o700
                digest.update((stat.S_IMODE(metadata.st_mode) & mode_mask).to_bytes(2, "big"))
                if content is not None:
                    digest.update(len(content).to_bytes(8, "big"))
                    digest.update(content)
                    continue
                with path.open("rb") as source:
                    remaining = os.fstat(source.fileno()).st_size
                    digest.update(remaining.to_bytes(8, "big"))
                    while remaining:
                        chunk = source.read(min(64 * 1024, remaining))
                        if not chunk:
                            raise ValueError(f"Staged baseline file changed while hashing: {path}")
                        digest.update(chunk)
                        remaining -= len(chunk)
                    if source.read(1):
                        raise ValueError(f"Staged baseline file changed while hashing: {path}")
    return "sha256-v2:" + digest.hexdigest()


def comparison_identity(run_config: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Keep unknown configuration relevant by default, separating skill identity."""

    def relevant(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: relevant(item) for key, item in value.items() if key not in _NON_COMPARISON_FIELDS}
        if isinstance(value, list):
            return [relevant(item) for item in value]
        return value

    config = relevant(run_config)
    workspace = config.get("skill_workspace", {})
    skill = {
        "evaluated_source": copy.deepcopy(run_config.get("evaluated_source")),
        "publication_target": copy.deepcopy(result.get("publication_target")),
    }
    if isinstance(workspace, dict) and "decoy_manifest" in workspace:
        skill["workspace_content"] = workspace.pop("decoy_manifest")
    return {
        "config": config,
        "dataset_digest": result.get("dataset_digest"),
        "identity_dataset_digest": result.get("identity_dataset_digest", result.get("dataset_digest")),
        "baseline_task_tree_digest": result.get("baseline_task_tree_digest"),
        "expected_case_ids": sorted(result.get("expected_case_ids", [])),
        "attempt_policy": copy.deepcopy(result.get("attempt_policy")),
        "score_policy": result.get("score_policy"),
        "evaluator_version": result.get("evaluator_version"),
        "skill": skill,
    }


def comparison_mismatches(current: dict[str, Any], source: dict[str, Any]) -> list[str]:
    """Explain all baseline-relevant differences, ignoring skill revisions."""
    reasons: list[str] = []
    current_config, source_config = current["config"], source["config"]
    for agent, model in current_config.get("agents", {}).items():
        old = source_config.get("agents", {}).get(agent)
        if (
            isinstance(old, dict)
            and isinstance(model, dict)
            and ("reasoning_effort" in old) != ("reasoning_effort" in model)
            # Older Codex runs without this field could not opt into low or medium effort.
            and not (
                agent == "codex" and (old.get("reasoning_effort") or model.get("reasoning_effort")) in ("low", "medium")
            )
        ):
            old, model = (
                {key: value for key, value in entry.items() if key != "reasoning_effort"} for entry in (old, model)
            )
        if old != model:
            reasons.append(f"model changed for {agent}: {old} -> {model}")
    added = sorted(set(current.get("expected_case_ids", [])) - set(source.get("expected_case_ids", [])))
    removed = sorted(set(source.get("expected_case_ids", [])) - set(current.get("expected_case_ids", [])))
    current_dataset = current.get("identity_dataset_digest", current.get("dataset_digest"))
    source_dataset = source.get("identity_dataset_digest", source.get("dataset_digest"))
    if current_dataset != source_dataset or added or removed:
        reasons.append(f"dataset changed (cases added: {added[:16]}; removed: {removed[:16]})")
    current_tree = current.get("baseline_task_tree_digest")
    source_tree = source.get("baseline_task_tree_digest")
    if current_tree != source_tree:
        if (
            isinstance(current_tree, str)
            and isinstance(source_tree, str)
            and current_tree.partition(":")[0] != source_tree.partition(":")[0]
        ):
            reasons.append(
                "source run predates the current task-tree identity format"
                if source_tree.startswith("sha256:")
                else "source run uses a different task-tree identity format"
            )
        else:
            reasons.append("staged baseline task tree changed")
    for field in ("attempt_policy", "score_policy", "evaluator_version"):
        if field == "score_policy" and current.get(field) is None:
            continue
        if current.get(field) != source.get(field):
            reasons.append(f"{field.replace('_', ' ')} changed: {source.get(field)} -> {current.get(field)}")
    for field in sorted(set(current_config) | set(source_config)):
        if field == "agents":
            continue
        if current_config.get(field) != source_config.get(field):
            label = {
                "harbor": "environment/attempt policy",
                "judge": "judge/scorer",
                "provider": "judge provider/model",
            }.get(field, field)
            reasons.append(f"{label} changed: {source_config.get(field)} -> {current_config.get(field)}")
    return reasons


def reward_row_digest(name: str, row: Any) -> bytes:
    """Bind a persisted trial directory to its final, redacted JSON value."""
    return evidence_digest([name, row])


def reward_rows_digest(digests: list[bytes]) -> str:
    """Keep multiplicity, independent of collection and directory traversal order."""
    return "sha256-v1:" + hashlib.sha256(b"".join(sorted(digests))).hexdigest()


def reuse_baseline_rows(
    run_dir: Path, agent: str, trials_dir: Path, *, expected_digest: str | None = None
) -> tuple[list[dict[str, Any]], str]:
    """Copy the same verified reward snapshot used for scoring."""
    summary = json.loads((run_dir / agent / "without-skill/summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or (
        expected_digest is not None and summary.get("reward_rows_digest") != expected_digest
    ):
        raise ValueError("Reward digest differs from the selected baseline")
    rows = load_condition_rows(run_dir, agent, "without_skill", summary=summary, copy_to=trials_dir)
    return rows, summary["reward_rows_digest"]


def load_baseline_rows(run_dir: Path, agent: str) -> list[dict[str, Any]]:
    """Load the retained without-skill arm."""
    return load_condition_rows(run_dir, agent, "without_skill")


def load_condition_rows(
    run_dir: Path,
    agent: str,
    arm: str,
    *,
    summary: dict[str, Any] | None = None,
    copy_to: Path | None = None,
) -> list[dict[str, Any]]:
    """Restore collector-owned annotations from their public persistence envelope."""
    if arm not in {"with_skill", "without_skill"}:
        raise ValueError("Unknown retained condition")
    label = arm.replace("_", "-")
    directory = run_dir / agent / label
    paths = sorted((directory / "trials").glob("*/reward.json"))
    if not paths:
        raise ValueError(f"{agent}: missing {label} reward rows")
    # A single surviving step can still satisfy logical attempt coverage.
    if summary is None:
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    expected = summary.get("num_reward_rows") if isinstance(summary, dict) else None
    if not isinstance(expected, int) or isinstance(expected, bool) or expected < 1:
        raise ValueError(f"{agent}: invalid or missing {label} reward row count")
    if len(paths) != expected:
        raise ValueError(f"{agent}: {label} reward row count mismatch (expected {expected}, found {len(paths)})")
    digests = []
    snapshot = {}
    rows = []
    for path in paths:
        try:
            if path.is_symlink() or path.parent.is_symlink() or not path.resolve().is_relative_to(run_dir.resolve()):
                raise ValueError("linked baseline evidence")
            if path.stat().st_size > 2 * 1024 * 1024:
                raise ValueError("oversized baseline evidence")
            content = path.read_bytes()
            row = json.loads(content.decode("utf-8"))
            digests.append(reward_row_digest(path.parent.name, row))
            if copy_to is not None:
                snapshot[path] = content
        except (OSError, ValueError, RecursionError) as exc:
            raise ValueError(f"{agent}: corrupt reward.json ({path.parent.name})") from exc
        if not isinstance(row, dict) or not isinstance(row.get("baseline_evidence"), dict):
            raise ValueError(f"{agent}: reward.json lacks reusable case/attempt evidence")
        evidence = row.pop("baseline_evidence")
        if evidence.get("version") != 1 or not isinstance(evidence.get("annotations"), dict):
            raise ValueError(f"{agent}: unsupported baseline evidence")
        annotations = evidence["annotations"]
        if set(annotations) - set(BASELINE_ANNOTATION_KEYS) or not annotations.get("_trial_root_name"):
            raise ValueError(f"{agent}: invalid baseline case/attempt annotations")
        row.update(annotations)
        row["_authoritative_entry_id"] = True
        rows.append(row)
    if not isinstance(summary, dict) or summary.get("reward_rows_digest") != reward_rows_digest(digests):
        raise ValueError(f"{agent}: {label} reward coverage cannot be verified (missing or mismatched digest)")
    if copy_to is not None:
        for path, content in snapshot.items():
            target = copy_to / path.parent.name
            target.mkdir(parents=True, exist_ok=True)
            (target / "reward.json").write_bytes(content)
            for artifact in ("trajectory.json", "result.json"):
                source = path.with_name(artifact)
                if source.is_file() and not source.is_symlink():
                    shutil.copyfile(source, target / artifact)
    return rows


def _matches_attempt_policy(record: object, planned: dict[str, Any], *, count_key: str = "max_attempts") -> bool:
    """Match the launch plan without accepting JSON booleans as numbers."""
    return (
        isinstance(record, dict)
        and type(record.get(count_key)) is int
        and record[count_key] == planned.get("max_attempts")
        and type(record.get("pass_threshold")) in (int, float)
        and record["pass_threshold"] == planned.get("pass_threshold")
        and record.get("stop_on_pass") is planned.get("stop_on_pass")
        and type(record.get("stop_on_pass")) is bool
    )


def collection_matches_plan(result: dict[str, Any], planned: dict[str, Any]) -> bool:
    """Check the collector and each successful arm before the runner fills in metadata."""
    return _matches_attempt_policy(result.get("attempt_policy"), planned) and all(
        _matches_attempt_policy(agent.get("pass_at_k", {}).get(arm), planned, count_key="k")
        for agent in result["agents"].values()
        for arm in ("with_skill", "without_skill")
        if agent.get("conditions", {}).get(arm, {}).get("execution_status") == "succeeded"
    )


def _pass_decisions(summary: dict[str, Any]) -> str:
    """Compare published decisions by case, keeping JSON flags distinct from numbers."""
    counts = [summary[key] for key in ("total_cases", "passed_cases", "failed_cases", "attempts_used")]
    cases = {
        case_id: (
            case["passed"],
            case["first_pass_attempt"],
            case["attempts_missing"],
            case["attempts_skipped"],
            [
                (a["attempt"], a["passed"], a["required_failure"], a["security_clean"], a["security_exempt"])
                for a in case["attempts"]
            ],
        )
        for case_id, case in summary["cases"].items()
    }
    return json.dumps([counts, summary["required_checks"], cases], sort_keys=True)


def baseline_eligibility(
    run_dir: Path, agents: list[str], identity: dict[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    """Require a fresh, complete baseline under the current result contract."""
    return condition_eligibility(run_dir, agents, identity, "without_skill", require_fresh=True)


@dataclass
class ConditionSnapshot:
    """Retain exactly the inputs checked for one comparison arm."""

    config: dict[str, Any] = dataclass_field(default_factory=dict)
    summaries: dict[str, dict[str, Any]] = dataclass_field(default_factory=dict)
    rows: dict[str, list[dict[str, Any]]] = dataclass_field(default_factory=dict)


def condition_eligibility(
    run_dir: Path,
    agents: list[str],
    identity: dict[str, Any],
    arm: str,
    *,
    require_fresh: bool = False,
    collected_result: dict[str, Any] | None = None,
    snapshot: ConditionSnapshot | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Validate a retained arm, or the runner's not-yet-published collection."""
    from skillevaluator.tier3.harbor.collector import (
        _condition_execution_summary,
        _partition_scoreable_rewards,
        _pass_summary,
        _read_json,
    )

    reasons: list[str] = []
    try:
        result = (
            collected_result
            if collected_result is not None
            else json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        )
        if not isinstance(result, dict):
            raise ValueError("invalid result")
        config = (
            result.get("run_config")
            if collected_result is not None
            else json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        )
        if not isinstance(config, dict) or not isinstance(result, dict):
            raise ValueError("invalid result/config")
    except (OSError, ValueError):
        return ["missing or corrupt result/config"], {}
    if snapshot is not None:
        snapshot.config = config
    if collected_result is None and run_directory_sort_key(run_dir, require_completed_result=True) is None:
        return ["run is not completed under the current result contract"], result
    baseline = result.get("baseline", config.get("baseline", {}))
    if require_fresh:
        if not isinstance(baseline, dict):
            reasons.append("source run has invalid baseline provenance")
        elif baseline.get("mode") == "reused":
            reasons.append("source run reused a baseline; select the original fresh run")
        elif baseline.get("mode") == "skipped":
            reasons.append("source run skipped its baseline")
        elif "baseline" not in result and "baseline" not in config:
            reasons.append("source run predates baseline provenance")
        elif baseline.get("mode") != "fresh":
            reasons.append("source run has an unsupported baseline mode")
    source_identity = result.get("comparison_identity")
    if not isinstance(source_identity, dict):
        reasons.append("run lacks a persisted comparison identity")
    else:
        recorded = comparison_identity(config, {})["config"]
        cases = source_identity.get("expected_case_ids")
        if (
            source_identity.get("config") != recorded
            or not isinstance(cases, list)
            or not all(isinstance(case, str) for case in cases)
        ):
            reasons.append("source comparison identity disagrees with run configuration")
        else:
            reasons.extend(comparison_mismatches(identity, source_identity))
        if (
            source_identity.get("dataset_digest") != result.get("dataset_digest")
            or source_identity.get("identity_dataset_digest", source_identity.get("dataset_digest"))
            != result.get("identity_dataset_digest", result.get("dataset_digest"))
            or source_identity.get("baseline_task_tree_digest") != result.get("baseline_task_tree_digest")
            or source_identity.get("evaluator_version") != result.get("evaluator_version")
        ):
            reasons.append("source comparison identity disagrees with dataset/evaluator evidence")
        if source_identity.get("score_policy") != result.get("score_policy"):
            reasons.append("source comparison identity disagrees with score policy evidence")
        policy = result.get("attempt_policy", {})
        if not _matches_attempt_policy(source_identity.get("attempt_policy"), policy):
            reasons.append("source comparison identity disagrees with attempt policy evidence")
        if agents:
            collected = _read_json(run_dir / "attempt_policy.json")
            if not _matches_attempt_policy(collected, policy) or collected.get("score_policy") != policy.get(
                "score_policy"
            ):
                reasons.append("missing or conflicting collector attempt policy")
    for agent in agents:
        payload = result.get("agents", {}).get(agent, {})
        condition = payload.get("conditions", {}).get(arm, {})
        arm_label = "baseline" if arm == "without_skill" else "with-skill"
        if condition.get("execution_status") != "succeeded":
            reasons.append(f"{agent}: {arm.replace('_', '-')} condition did not succeed")
        if (
            payload.get("job_failures", {}).get(arm)
            or payload.get("trial_failures", {}).get(arm)
            or payload.get("agent_runtime_failures", {}).get(arm)
            or payload.get("historical_job_failures", {}).get(arm)
            or payload.get("recovered_trial_failures", {}).get(arm)
        ):
            reasons.append(f"{agent}: {arm_label} has job, trial or runtime failures")
        try:
            summary = json.loads((run_dir / agent / arm.replace("_", "-") / "summary.json").read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                raise ValueError(f"invalid {arm_label} summary")
            if (
                summary.get("execution_status") != "succeeded"
                or summary.get("job_failure")
                or summary.get("trial_failures")
            ):
                reasons.append(f"{agent}: {arm_label} summary is incomplete or failed")
            if summary.get("reward_rows_digest") != condition.get("reward_rows_digest"):
                raise ValueError(f"{arm_label} reward digest differs between summary and result")
            rows = load_condition_rows(run_dir, agent, arm, summary=summary)
            scored, failures = _partition_scoreable_rewards(rows)
            # Comparisons only consume the snapshot after all eligibility checks succeed.
            if snapshot is not None:
                snapshot.summaries[agent] = summary
                snapshot.rows[agent] = rows
            policy = identity["attempt_policy"]
            # Publication caps are applied in launch order. The identity stores the sorted set.
            case_ids = result["expected_case_ids"]
            if not isinstance(case_ids, list) or sorted(case_ids) != identity["expected_case_ids"]:
                raise ValueError("expected cases disagree with the attempt policy")
            options = {
                "expected_case_ids": case_ids,
                "expected_cases": len(case_ids),
                "n_attempts": policy["max_attempts"],
                "stop_on_pass": policy["stop_on_pass"],
                "pass_threshold": policy["pass_threshold"],
            }
            execution = _condition_execution_summary(scored, job_failure="", reward_failures=failures, **options)
            if failures or execution["execution_status"] != "succeeded":
                reasons.append(f"{agent}: {arm_label} reward coverage is incomplete or unscoreable")
                continue
            recorded_passes = (summary.get("pass_at_k"), payload.get("pass_at_k", {}).get(arm))
            if (
                not summary.get("score_policy")
                or summary.get("score_policy") != payload.get(f"score_policy_{arm}")
                or not all(_matches_attempt_policy(item, policy, count_key="k") for item in recorded_passes)
            ):
                reasons.append(f"{agent}: {arm_label} policy disagrees with the run")
                continue
            detailed, published = recorded_passes
            if "detail_projection" in published:
                projection = {"artifact": f"{arm}_summary", "json_pointer": "/pass_at_k"}
                if published["detail_projection"] != projection or published.get("cases") != {}:
                    raise ValueError("invalid pass policy detail projection")
                # Only the case list is projected. Replay both records' own totals and required checks.
                published = {**published, "cases": detailed["cases"]}
            decisions = _pass_decisions(_pass_summary(scored, **options))
            if any(_pass_decisions(item) != decisions for item in (detailed, published)):
                reasons.append(f"{agent}: {arm_label} pass decisions disagree with policy replay")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            reasons.append(f"{agent}: missing or corrupt {arm_label} evidence: {exc}")
    return reasons, result


def select_baseline(root: Path, requested: str, agents: list[str], identity: dict[str, Any]) -> dict[str, Any]:
    """Select fresh evidence, or return bounded rejection diagnostics for latest."""
    if requested != "latest" and (Path(requested).name != requested or requested in {".", ".."}):
        raise ValueError("Baseline run must be a run id under the results root")
    candidates = ordered_run_directories(root, completed_only=True) if requested == "latest" else [root / requested]
    rejected = []
    for candidate in candidates:
        reasons, result = baseline_eligibility(candidate, agents, identity)
        if reasons:
            if requested != "latest":
                raise ValueError(f"Cannot reuse baseline {requested}: " + "; ".join(reasons))
            if len(rejected) < 16:
                rejected.append({"run_id": candidate.name, "reasons": [reason[:1024] for reason in reasons[:16]]})
            continue
        return {
            "mode": "reused",
            "source_run_id": candidate.name,
            "source_evaluated_at": result.get("evaluated_at"),
            "source_run_dir": str(candidate),
            "source_reward_digests": {
                agent: result["agents"][agent]["conditions"]["without_skill"]["reward_rows_digest"] for agent in agents
            },
            "source_identity": copy.deepcopy(result["comparison_identity"]),
        }
    return {"mode": "fresh", "rejected_candidates": rejected, "reuse_reason": "no compatible completed fresh baseline"}


def baseline_description(baseline: dict[str, Any]) -> str:
    """Render a compact provenance line shared by reports."""
    if baseline.get("mode") == "reused":
        return f"Baseline: reused from run {baseline.get('source_run_id')} ({baseline.get('source_evaluated_at')})"
    if baseline.get("mode") == "fresh" and baseline.get("reuse_reason"):
        return f"Baseline: fresh (reuse not possible: {baseline['reuse_reason']})"
    return f"Baseline: {baseline.get('mode', 'fresh')}"
