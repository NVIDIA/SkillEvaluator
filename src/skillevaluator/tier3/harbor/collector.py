# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Harbor results collector -- reads Harbor job directories and consolidates
results into the evals/results/<agent>/ structure.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import unicodedata
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from fractions import Fraction
from itertools import islice
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from skillevaluator.tier3.attempt_verdict import attempt_verdict, scored_goal_accuracy
from skillevaluator.tier3.baseline_store import BASELINE_ANNOTATION_KEYS, load_baseline_rows, measured_condition_usage
from skillevaluator.tier3.declarative_coverage import agent_declarative_checks
from skillevaluator.tier3.eval_core.atif_helpers import extract_tool_calls_as_dicts, get_skill_tool_calls
from skillevaluator.tier3.eval_core.checks import SECURITY_INSPECTION_INCOMPLETE, check_negative_case
from skillevaluator.tier3.eval_core.codex_tool_call_normalizer import atif_content_text
from skillevaluator.tier3.harbor import baseline_timeouts, codex_progress
from skillevaluator.tier3.harbor.activation import summarize_skill_activation
from skillevaluator.tier3.harbor.lift_basis import pair_metric_scores
from skillevaluator.tier3.harbor.metrics import (
    CUSTOM_ONLY_METRIC_SET,
    CUSTOM_SCORE_POLICY,
    DEFAULT_METRIC_SET,
    DEFAULT_METRICS,
    DEFAULT_SCORE_POLICY,
    LEGACY_METRIC_SET,
    LEGACY_METRICS,
    LEGACY_SCORE_POLICY,
    MAX_CUSTOM_METRICS,
    RESERVED_METRIC_NAMES,
    CustomMetricContractError,
    average_custom_metrics,
    average_metrics,
    custom_metric_contract_error,
    custom_metric_name_is_publishable,
    dimension_scores,
    extract_custom_metrics,
    mark_not_applicable,
    metric_is_not_applicable,
    metric_set_for_reward,
    metric_value,
    not_applicable_counts,
    not_applicable_metrics,
    overall_score,
    overall_score_from_metrics,
    recorded_not_applicable_reason,
    rewards_have_mixed_metric_contracts,
    score_definition,
    score_policy_for_metrics,
    score_value,
    shared_not_applicable_reason,
)
from skillevaluator.tier3.harbor.stream_redaction import StreamingSecretRedactor
from skillevaluator.tier3.output_provenance import write_output_file_atomically
from skillevaluator.tier3.toml_utils import extract_toml_metadata_entry_id
from skillevaluator.utils.redaction import contains_credential_value, redact_sensitive_data, redact_sensitive_text
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot, stat_is_link_or_reparse

logger = logging.getLogger(__name__)

DISPLAY_METRICS = DEFAULT_METRICS
_LOGICAL_ATTEMPT_SENTINEL = object()
_CUSTOM_METRIC_CONTRACT_MARKER = "_skill_evaluator_custom_metric_contract_error"
TRUNCATED_AGGREGATE_ATTEMPT_PREFIX = "__skillevaluator_attempt"
_MAX_JSON_SAFE_INTEGER = (1 << 53) - 1
DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES = 5 * 1024 * 1024
DIAGNOSTIC_ARTIFACT_HARD_MAX_BYTES = 64 * 1024 * 1024
# A run value shorter than this is not masked in persisted copies, so a value such as "1" or "true" cannot rewrite them.
_MIN_EXACT_ARTIFACT_VALUE_CHARS = 8
# Placeholder keys that local OpenAI-compatible servers accept. They are ordinary words in a log and no credential.
_PLACEHOLDER_RUN_VALUES = frozenset({"anything", "password", "changeme", "not-needed", "lm-studio"})
# The reward fields that carry the judge's text; the other fields are identifiers and numbers.
_REWARD_TEXT_KEYS = frozenset({"details", "custom_details", "evaluation_errors", "error"})
REWARD_DIAGNOSTIC_STRING_MAX_CHARS = 8192
REWARD_METADATA_TEXT_MAX_CHARS = 512
REWARD_IDENTITY_TEXT_MAX_BYTES = 512
REWARD_JSON_MAX_DEPTH = 64
REWARD_JSON_MAX_NODES = 50_000
GENERATED_JSON_MAX_BYTES = 2 * 1024 * 1024
# Reserve room for collector-owned identity, model, and evidence annotations so
# a source reward that passes extraction remains readable after publication.
COLLECTED_REWARD_JSON_MAX_NODES = REWARD_JSON_MAX_NODES - 512
COLLECTED_REWARD_JSON_MAX_BYTES = GENERATED_JSON_MAX_BYTES - (256 * 1024)
ATIF_JSON_MAX_DEPTH = 64
ATIF_JSON_MAX_NODES = 50_000
PORTABLE_TRIAL_COMPONENT_MAX_UNITS = 240
PUBLISHED_CASE_DETAILS_MAX = 256
PUBLISHED_ATTEMPT_DETAILS_MAX = 512
PUBLISHED_ATTEMPT_DETAILS_PER_CASE_MAX = 8
PUBLISHED_CASE_ID_DIAGNOSTIC_SAMPLE_MAX = 32
PUBLISHED_FAILURE_DETAILS_MAX = 32
PUBLISHED_EXECUTION_ERRORS_MAX = 256
PUBLISHED_JOB_FAILURE_MAX_CHARS = 4096
UNSCOREABLE_NUMERIC_REWARD_REASON = "Reward metrics are incomplete or non-finite; trial was not scored"
UNSAFE_REWARD_STRUCTURE_REASON = "Reward payload exceeds safe structural limits; trial was not scored"
UNSAFE_REWARD_IDENTITY_REASON = "Reward identity violates the bounded publication contract; trial was not scored"
UNSAFE_CUSTOM_METRICS_REASON = "Custom metrics exceed the bounded publication contract; trial was not scored"
MALFORMED_HARBOR_REWARD_REASON = "Harbor verifier rewards contain nonnumeric metric values; trial was not scored"
UNSAFE_CUSTOM_METRIC_UNION_REASON = (
    "Custom metric union exceeds the per condition publication limit; condition was not scored"
)
MISSING_MULTI_STEP_REWARD_REASON = (
    "Authoritative multi-step verifier reward is missing; it was not reconstructed or scored"
)
MAX_STAGED_TASK_TOMLS = 512
# Identity controls the collector derives itself; grader-authored rewards cannot set them.
_COLLECTOR_IDENTITY_KEYS = (
    "_arm_suffix",
    "_authoritative_entry_id",
    "_result_entry_id",
    "_trusted_case_identity_unresolved",
)
TRIAL_DIAGNOSTIC_ARTIFACTS = ("result.json", "config.json", "exception.txt", "trial.log")
STEP_LOG_ARTIFACTS = (("verifier", "test-stdout.txt"), ("agent", codex_progress.FILENAME))
AGENT_LOG_ARTIFACTS = (
    "trajectory.json",
    "cursor-cli.txt",
    "claude-code.txt",
    "codex.txt",
    codex_progress.FILENAME,
    "aider.txt",
    "goose.txt",
    "mini-swe-agent.txt",
    "openhands.txt",
    "gemini-cli.txt",
    "cline.txt",
    "opencode.txt",
    "hermes.txt",
    "pi.txt",
)
GENERATED_AGENT_ARTIFACTS = (
    "lift.json",
    "custom_lift.json",
    "pass_at_k_lift.json",
    "security_attribution.json",
    "findings.json",
    "baseline_timeout_tolerance.json",
    "statistics.json",
)
GENERATED_CONDITION_DIRS = ("with-skill", "without-skill")
GENERATED_ROOT_ARTIFACTS = ("attempt_policy.json", "comparison.json")
_MAX_FAILED_JUDGE_SIDECARS = 64
_MAX_FAILED_JUDGE_STEP_PATHS_SCANNED = 256
_MAX_TRAJECTORY_REFERENCE_FILES = 64
_MAX_TRAJECTORY_REFERENCE_DEPTH = 16
_MAX_TRAJECTORY_REFERENCE_TOTAL_BYTES = 32 * 1024 * 1024
_MAX_TRAJECTORY_STEP_DIRECTORIES = 64
_ATIF_TOKEN_ID_FIELDS = frozenset({"completion_token_ids", "prompt_token_ids"})
_TRAJECTORY_NOT_PROVIDED = object()


def _is_aggregate_extra_token_key(key: str) -> bool:
    """Return true for final_metrics.extra token counters that should be summed."""
    return key == "reasoning_output_tokens" or (key.startswith("total_") and "token" in key)


_AGENT_RUNTIME_FAILURE_PATTERNS = (
    "API Error:",
    "AuthenticationError",
    "Unauthorized",
    "401",
    "404 Not Found",
    "405 Method Not Allowed",
    "invalid_api_key",
    "invalid api key",
    "Missing API key",
    "missing api key",
    "model_not_found",
    "model not found",
    "NotFoundError",
    "ProviderException",
    "ResourceExhausted",
    "context_management: Extra inputs are not permitted",
    "isApiErrorMessage",
    "Model Group Fallbacks=None",
)

_AGENT_RUNTIME_EXCEPTION_TYPES = {
    "NonZeroAgentExitCodeError",
    "AuthenticationError",
    "NotFoundError",
    "ProviderException",
}
_UNCONDITIONAL_AGENT_RUNTIME_EXCEPTION_TYPES = {
    "AgentAuthenticationError",
    "AgentTimeoutError",
    "ApiConnectionClosedError",
    "ApiInternalServerError",
    "ApiOverloadedError",
    "ApiProviderResourceNotFoundError",
    "ApiRateLimitError",
    "ApiResponseStalledError",
    "ApiUsageLimitError",
    "ContextWindowExceededError",
    "ModelNotFoundError",
    "NetworkConnectionError",
    "OutputTokenExceededError",
    "UnknownApiError",
}
# Transient provider and transport failures that Harbor marks retryable with no valid
# reward; under --stop-on-pass a later passing attempt recovers one like an agent timeout.
_TRANSIENT_RECOVERY_TYPES = frozenset(
    {"ApiConnectionClosedError", "ApiOverloadedError", "ApiRateLimitError", "NetworkConnectionError"}
)
# An agent log reason that names a credential, model, quota or billing problem: a later score does not
# recover the attempt that logged it. A bare 401 to 405 anywhere in the reason counts, so "API Error: 429
# rate limit exceeded; took 401 ms" keeps an arm failed: that fails closed. ``ResourceExhausted`` is left
# out because Google APIs and gRPC use that status name for per-minute limits as well as for exhausted
# quotas, so it stays transient.
_CONFIGURATION_FAILURE_REASON = re.compile(
    r"AuthenticationError|Unauthorized|\b40[1-5]\b|invalid[_ ]api[_ ]key|missing api key|model[_ ]not[_ ]found|NotFoundError"
    r"|insufficient[_ ]quota|exceeded your current quota|credit balance is too low|Payment Required",
    re.IGNORECASE,
)


def _agent_runtime_failure_pattern_start(value: str) -> int | None:
    for pattern in _AGENT_RUNTIME_FAILURE_PATTERNS:
        if pattern == "401":
            match = re.search(r"(?<![A-Za-z0-9_])401(?![A-Za-z0-9_])", value)
        elif (pattern[0].isalnum() or pattern[0] == "_") and (pattern[-1].isalnum() or pattern[-1] == "_"):
            match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(pattern)}(?![A-Za-z0-9_])", value)
        else:
            idx = value.find(pattern)
            if idx >= 0:
                return idx
            continue
        if match:
            return match.start()
    return None


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _assert_safe_generated_output_path(
    path: Path,
    output_root: Path,
    *,
    follow_target: bool,
) -> None:
    """Reject cleanup targets that can escape the configured results directory."""
    lexical_root = output_root.absolute()
    lexical_path = path.absolute()
    try:
        resolved_root = output_root.resolve()
        resolved_parent = path.parent.resolve()
        target_within_root = not follow_target or _path_is_within(path.resolve(), resolved_root)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Refusing unsafe generated output path: {path}") from error
    if (
        lexical_path == lexical_root
        or not _path_is_within(lexical_path, lexical_root)
        or not _path_is_within(resolved_parent, resolved_root)
        or not target_within_root
    ):
        raise ValueError(f"Refusing to modify generated output outside results directory: {path}")


def _remove_generated_output_path(path: Path, output_root: Path) -> None:
    """Remove one known generated path without following a target symlink."""
    _assert_safe_generated_output_path(path, output_root, follow_target=False)
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _write_generated_root_json(path: Path, output_root: Path, payload: Any) -> None:
    """Publish one bounded generated artifact without following replacements."""
    _assert_safe_generated_output_path(path, output_root, follow_target=False)
    _validate_generated_json_value(
        payload,
        max_depth=REWARD_JSON_MAX_DEPTH,
        max_nodes=REWARD_JSON_MAX_NODES,
        max_bytes=GENERATED_JSON_MAX_BYTES,
    )
    encoded = json.dumps(
        payload,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    write_output_file_atomically(path, encoded)


def _agent_generated_output_paths(agent_dir: Path) -> list[Path]:
    paths = [agent_dir / artifact for artifact in GENERATED_AGENT_ARTIFACTS]
    for condition in GENERATED_CONDITION_DIRS:
        condition_dir = agent_dir / condition
        paths.extend((condition_dir / "summary.json", condition_dir / "trials"))
    return paths


def _validate_agent_generated_outputs(agent_dir: Path, output_root: Path) -> None:
    _assert_safe_generated_output_path(agent_dir, output_root, follow_target=True)
    if agent_dir.is_symlink():
        raise ValueError(f"Refusing symlinked generated output directory: {agent_dir}")
    for condition in GENERATED_CONDITION_DIRS:
        condition_dir = agent_dir / condition
        if condition_dir.is_symlink():
            raise ValueError(f"Refusing symlinked generated output directory: {condition_dir}")
    for path in _agent_generated_output_paths(agent_dir):
        _assert_safe_generated_output_path(path, output_root, follow_target=False)


def _reset_agent_generated_outputs(agent_dir: Path, output_root: Path) -> None:
    """Clear only collector/report-owned artifacts before rebuilding an agent result."""
    _validate_agent_generated_outputs(agent_dir, output_root)
    agent_dir.mkdir(parents=True, exist_ok=True)
    for path in _agent_generated_output_paths(agent_dir):
        _remove_generated_output_path(path, output_root)


def _skipped_with_skill_activation() -> dict[str, Any]:
    """Activation summary for a baseline-only run, which never ran the skill."""
    return {
        "status": "not_applicable",
        "positive_trials": 0,
        "activated_trials": 0,
        "unknown_trials": 0,
        "reason": "With-skill arm was skipped; skill activation was not measured",
    }


def _find_job_dir(jobs_dir: Path, job_name: str) -> Path | None:
    """Find the exact Harbor job directory produced for ``job_name``."""
    candidate = jobs_dir / job_name
    return candidate if candidate.is_dir() else None


def _safe_text(value: Any, *, max_len: int | None = 2048, secret_values: Collection[str] | None = None) -> str:
    text = redact_sensitive_text(_mask_exact_values(str(value or ""), secret_values))
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 14] + "...<truncated>"
    return text


def _safe_diagnostic_text(value: Any, *, max_len: int, secret_values: Collection[str] | None = None) -> str:
    """Return redacted, bounded text without terminal-control characters."""
    return re.sub(r"[\x00-\x1f\x7f]", " ", _safe_text(value, max_len=max_len, secret_values=secret_values)).strip()


def _published_job_failure(value: Any) -> str:
    """Return one validation/launch failure safe for generated results."""
    return _safe_diagnostic_text(value, max_len=PUBLISHED_JOB_FAILURE_MAX_CHARS)


def _identity_text_is_publishable(value: object) -> bool:
    """Return whether an identity can safely be used as a generated JSON key."""
    if not isinstance(value, str) or not value or value != value.strip() or not value.isprintable():
        return False
    try:
        encoded = value.encode("utf-8")
    except UnicodeError:
        return False
    return len(encoded) <= REWARD_IDENTITY_TEXT_MAX_BYTES and not contains_credential_value(value)


def _direct_published_trial_label(value: object) -> str | None:
    """Return a safe trial label verbatim, or ``None`` when it needs an alias."""
    if isinstance(value, str) and value and value.isprintable() and not contains_credential_value(value):
        try:
            if len(value.encode("utf-8")) <= REWARD_IDENTITY_TEXT_MAX_BYTES:
                return value
        except UnicodeError:
            pass
    return None


def _published_trial_label(value: object, *, alias_ordinal: int | None = None) -> str:
    """Return a bounded value-only label; unsafe identities never become keys or paths."""
    if direct_label := _direct_published_trial_label(value):
        return direct_label
    if alias_ordinal is not None:
        return f"redacted-or-invalid-trial-{alias_ordinal:06d}"
    return "redacted-or-invalid-trial"


def _published_trial_labels_by_root(trial_root_names: list[str]) -> dict[str, str]:
    """Assign one stable, distinct published identity to each physical trial root."""
    unique_roots = set(trial_root_names)
    labels = {
        trial_root_name: direct_label
        for trial_root_name in unique_roots
        if (direct_label := _direct_published_trial_label(trial_root_name)) is not None
    }
    used_labels = set(labels.values())
    alias_ordinal = 1
    for trial_root_name in sorted(unique_roots - labels.keys()):
        while True:
            alias = _published_trial_label(trial_root_name, alias_ordinal=alias_ordinal)
            alias_ordinal += 1
            if alias not in used_labels:
                break
        labels[trial_root_name] = alias
        used_labels.add(alias)
    return labels


def _validated_expected_case_ids(expected_case_ids: list[str] | None) -> list[str]:
    """Validate caller-owned case identities before generated outputs are reset."""
    validated: list[str] = []
    seen: dict[str, str] = {}
    for case_id in expected_case_ids or []:
        if not _identity_text_is_publishable(case_id):
            raise ValueError("Expected case identity violates the bounded publication contract")
        collision_key = case_id.casefold()
        if collision_key in seen:
            raise ValueError(
                "Expected case identities must be unique without cross-platform collisions: "
                f"{case_id!r} conflicts with {seen[collision_key]!r}"
            )
        seen[collision_key] = case_id
        validated.append(case_id)
    return validated


def _validated_case_id_by_task_selector(
    case_id_by_task_selector: dict[str, str] | None,
    expected_case_ids: list[str],
) -> dict[str, str] | None:
    """Copy one trusted staged-selector mapping after rejecting ambiguity."""
    if case_id_by_task_selector is None:
        return None

    validated: dict[str, str] = {}
    seen_selectors: dict[str, str] = {}
    seen_case_ids: dict[str, str] = {}
    for selector, case_id in case_id_by_task_selector.items():
        if not _identity_text_is_publishable(selector) or not _identity_text_is_publishable(case_id):
            raise ValueError("Task selector mapping violates the bounded publication contract")
        selector_key = selector.casefold()
        if selector_key in seen_selectors:
            raise ValueError(
                "Task selector mapping contains duplicate or cross-platform colliding selectors: "
                f"{selector!r} conflicts with {seen_selectors[selector_key]!r}"
            )
        case_id_key = case_id.casefold()
        if case_id_key in seen_case_ids:
            raise ValueError(
                "Task selector mapping must contain unique logical case identities without cross-platform collisions: "
                f"{case_id!r} conflicts with {seen_case_ids[case_id_key]!r}"
            )
        seen_selectors[selector_key] = selector
        seen_case_ids[case_id_key] = case_id
        validated[selector] = case_id

    if expected_case_ids and set(validated.values()) != set(expected_case_ids):
        raise ValueError("Task selector mapping must match the expected logical case identities")
    return validated


def _sampled_case_id_diagnostic(label: str, case_ids: list[str]) -> str:
    """Render bounded case-coverage diagnostics while retaining an exact count."""
    if not case_ids:
        return ""
    sample = case_ids[:PUBLISHED_CASE_ID_DIAGNOSTIC_SAMPLE_MAX]
    rendered = ", ".join(sample)
    if len(case_ids) > len(sample):
        return f"{label} (showing {len(sample)} of {len(case_ids)}): {rendered}"
    return f"{label}: {rendered}"


def _public_failure_list(failures: list[dict[str, str]] | None) -> list[dict[str, str]]:
    """Return a bounded, redacted sample of trial-level failures."""
    public: list[dict[str, str]] = []
    for failure in (failures or [])[:PUBLISHED_FAILURE_DETAILS_MAX]:
        public.append(
            {
                "trial": _published_trial_label(failure.get("trial", "unknown trial")),
                "reason": _safe_diagnostic_text(failure.get("reason", "unknown error"), max_len=2048),
            }
        )
    return public


def _failure_list_metadata(prefix: str, failures: list[dict[str, str]] | None) -> dict[str, Any]:
    """Describe exact failure cardinality beside a bounded published sample."""
    total = len(failures or [])
    shown = min(total, PUBLISHED_FAILURE_DETAILS_MAX)
    return {
        f"{prefix}_total": total,
        f"{prefix}_shown": shown,
        f"{prefix}_truncated": shown < total,
    }


def _safe_evaluation_errors(
    value: Any, *, secret_values: Collection[str] | None = None
) -> dict[str, str] | list[str] | str:
    """Normalize verifier diagnostics before persisting or displaying them, masking any ``secret_values``."""

    def reason_text(reason: Any) -> str:
        return _safe_diagnostic_text(reason, max_len=512, secret_values=secret_values)

    if isinstance(value, dict):
        normalized: dict[str, str] = {}
        for metric, reason in list(value.items())[: len(DEFAULT_METRICS)]:
            safe_metric = _safe_diagnostic_text(metric, max_len=64, secret_values=secret_values) or "judge"
            safe_reason = reason_text(reason)
            if safe_reason:
                normalized[safe_metric] = safe_reason
        return normalized
    if isinstance(value, list):
        return [safe_reason for reason in value[: len(DEFAULT_METRICS)] if (safe_reason := reason_text(reason))]
    return reason_text(value)


def _bounded_reward_metadata_text(value: Any) -> str | None:
    """Return one bounded, redacted collector-owned metadata label."""
    if not isinstance(value, str) or not value:
        return None
    return _safe_diagnostic_text(value, max_len=REWARD_METADATA_TEXT_MAX_CHARS) or None


def _read_json(path: Path) -> Any:
    """Read one bounded regular JSON file through an anchored no-follow root."""
    try:
        with SecureRoot(path.parent) as secure_root:
            raw, _metadata = secure_root.read_bytes(Path(path.name), DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES)
        return json.loads(raw)
    except (SecurePathError, ValueError, OSError, RecursionError, UnicodeError):
        return None


def _read_bounded_text(path: Path, *, max_bytes: int = DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES) -> str | None:
    """Read bounded diagnostic text without following links or special files."""
    try:
        with SecureRoot(path.parent) as secure_root:
            raw, _metadata = secure_root.read_bytes(Path(path.name), max_bytes)
        return raw.decode("utf-8", errors="replace")
    except (SecurePathError, ValueError, OSError, RecursionError, UnicodeError):
        return None


def _is_collector_owned_agent_dir(agent_dir: Path) -> bool:
    """Recognize a prior collector directory without claiming arbitrary user content."""
    if agent_dir.is_symlink():
        return False
    for condition in GENERATED_CONDITION_DIRS:
        condition_dir = agent_dir / condition
        summary = condition_dir / "summary.json"
        if condition_dir.is_symlink() or summary.is_symlink():
            continue
        try:
            if not summary.is_file() or summary.stat().st_size > DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES:
                continue
        except OSError:
            continue
        data = _read_json(summary)
        if (
            isinstance(data, dict)
            and data.get("agent") == agent_dir.name
            and isinstance(data.get("scores"), dict)
            and data.get("execution_status") in {"failed", "skipped", "succeeded"}
        ):
            return True
    return False


def _collector_owned_agent_dirs(output_root: Path) -> list[Path]:
    try:
        with os.scandir(output_root) as entries:
            candidates = [
                Path(entry.path) for entry in entries if not entry.is_symlink() and entry.is_dir(follow_symlinks=False)
            ]
    except OSError:
        return []
    return sorted((path for path in candidates if _is_collector_owned_agent_dir(path)), key=lambda path: path.name)


def _prepare_generated_outputs(output_root: Path, agents: list[str]) -> None:
    """Validate the complete cleanup plan, then reset current and omitted generated outputs."""
    current_agent_dirs = [output_root / agent for agent in agents]
    planned_agent_dirs: dict[Path, Path] = {
        path.absolute(): path for path in [*current_agent_dirs, *_collector_owned_agent_dirs(output_root)]
    }
    root_artifacts = [output_root / artifact for artifact in GENERATED_ROOT_ARTIFACTS]

    for path in root_artifacts:
        _assert_safe_generated_output_path(path, output_root, follow_target=False)
    for path in planned_agent_dirs.values():
        _validate_agent_generated_outputs(path, output_root)

    for path in root_artifacts:
        _remove_generated_output_path(path, output_root)
    for path in planned_agent_dirs.values():
        _reset_agent_generated_outputs(path, output_root)


def validate_harbor_job_result(
    result_path: Path,
    *,
    expected_trials: int | None = None,
    expected_total_trials: int | None = None,
    secret_values: Collection[str] | None = None,
) -> tuple[bool, str]:
    """Validate Harbor's persisted aggregate trial state.

    Harbor returning zero is only subprocess success.  A usable result must
    account for every requested logical trial and include the trial names that
    contributed rewards.  This intentionally validates Harbor's public
    current ``stats.n_completed_trials`` / ``stats.evals`` schema (while still
    reading Harbor's migrated legacy counters) rather than accepting a shaped
    object containing only a top-level total.
    """
    if expected_trials is not None and expected_total_trials is not None and expected_trials != expected_total_trials:
        return False, "Conflicting expected trial counts were provided"
    if expected_trials is None:
        expected_trials = expected_total_trials

    if not result_path.exists():
        return False, f"Harbor exited successfully but did not produce {result_path}"
    result = _read_json(result_path)
    if result is None:
        return False, f"Harbor produced an unreadable job result at {result_path}"

    if not isinstance(result, dict):
        return False, f"Harbor job result at {result_path} is not a JSON object"
    total = result.get("n_total_trials")
    stats = result.get("stats")
    if not isinstance(total, int) or isinstance(total, bool) or total < 0 or not isinstance(stats, dict):
        return False, f"Harbor job result at {result_path} is missing trial statistics"
    if total <= 0:
        return False, "Harbor completed with zero trials"
    if expected_trials is not None:
        if not isinstance(expected_trials, int) or isinstance(expected_trials, bool) or expected_trials <= 0:
            return False, f"Expected trial count is invalid: {expected_trials!r}"
        if total != expected_trials:
            return False, f"Harbor job declared {total} trials; expected {expected_trials}"

    current_counter_names = (
        "n_completed_trials",
        "n_errored_trials",
        "n_running_trials",
        "n_pending_trials",
        "n_cancelled_trials",
        "n_retries",
    )
    if any(key in stats for key in current_counter_names):
        current_counters: dict[str, int] = {}
        for key in current_counter_names:
            value = stats.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return False, f"Harbor job result has invalid {key}: {value!r}"
            current_counters[key] = value
        completed = current_counters["n_completed_trials"]
        errors = current_counters["n_errored_trials"]
        for key, label in (
            ("n_running_trials", "running"),
            ("n_pending_trials", "pending"),
            ("n_cancelled_trials", "cancelled"),
        ):
            if current_counters[key]:
                return False, (f"Harbor job did not complete successfully: {current_counters[key]} {label}")
    else:
        completed = stats.get("n_trials")
        errors = stats.get("n_errors")
        for key, value in (("n_trials", completed), ("n_errors", errors)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return False, f"Harbor job result has invalid {key}: {value!r}"
    if errors:
        return False, f"Harbor job did not complete successfully: {errors} errored"
    if completed != total:
        return False, f"Harbor job did not complete successfully: completed {completed}/{total} trials"

    evals = stats.get("evals")
    if not isinstance(evals, dict) or not evals:
        return False, "Harbor job result has no evaluation statistics"

    eval_trials = 0
    eval_errors = 0
    rewarded_trial_names: set[str] = set()
    for eval_name, eval_stats in evals.items():
        if not isinstance(eval_stats, dict):
            return False, f"Harbor evaluation {eval_name!r} has invalid statistics"
        n_trials = eval_stats.get("n_trials")
        n_errors = eval_stats.get("n_errors")
        for key, value in (("n_trials", n_trials), ("n_errors", n_errors)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return False, f"Harbor evaluation {eval_name!r} has invalid {key}: {value!r}"
        eval_trials += n_trials
        eval_errors += n_errors

        reward_stats = eval_stats.get("reward_stats")
        if not isinstance(reward_stats, dict):
            return False, f"Harbor evaluation {eval_name!r} has invalid reward_stats"
        for metric_stats in reward_stats.values():
            if not isinstance(metric_stats, dict):
                return False, f"Harbor evaluation {eval_name!r} has invalid reward statistics"
            metric_trial_names: list[str] = []
            for trial_names in metric_stats.values():
                if not isinstance(trial_names, list) or any(
                    not isinstance(name, str) or not name for name in trial_names
                ):
                    return False, f"Harbor evaluation {eval_name!r} has invalid rewarded trial names"
                metric_trial_names.extend(trial_names)
            if len(metric_trial_names) != len(set(metric_trial_names)):
                return False, f"Harbor evaluation {eval_name!r} has duplicate rewarded trial names"
            rewarded_trial_names.update(metric_trial_names)

    if eval_trials != total:
        detail = f"Harbor evaluation statistics account for {eval_trials}/{total} completed trials"
        if recorded := _first_recorded_trial_exception(result_path.parent, secret_values=secret_values):
            detail = f"{detail}; {recorded}"
        return False, detail
    if eval_errors != 0:
        return False, f"Harbor evaluation statistics contain {eval_errors} errored trials"
    if not rewarded_trial_names:
        return False, "Harbor job result has no scored trial names"
    if len(rewarded_trial_names) != total:
        return False, f"Harbor reward statistics cover {len(rewarded_trial_names)}/{total} trials"
    return True, ""


def _read_json_text(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):  # bad JSON, an integer over the digit limit, or nesting too deep
        return None


def _json_event_type(line: str) -> str:
    """Return the casefolded ``type`` of a log line that is a JSON object, else an empty string."""
    event = _read_json_text(line.strip())
    return str(event.get("type") or "").casefold() if isinstance(event, dict) else ""


def _recovered_error_indexes(event_types: list[str]) -> set[int]:
    """Return the indexes of ``error`` events inside a Codex turn that then completed.

    Codex reports a reconnect as an ``error`` event mid-turn, and the turn still completes.
    """
    recovered: set[int] = set()
    pending: list[int] = []
    last_turn_event = ""
    for index, event_type in enumerate(event_types):
        if event_type == "error":
            pending.append(index)
        elif event_type in {"turn.started", "turn.completed", "turn.failed"}:
            if event_type == "turn.completed" and last_turn_event == "turn.started":
                recovered.update(pending)
            pending, last_turn_event = [], event_type
    return recovered


def _reason_from_value(value: Any) -> str:
    """Return the first failure reason in the strings of a parsed JSON value, walked in document order.

    The walk keeps its own stack: an agent log can nest JSON deeper than the interpreter's recursion limit.
    """
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            idx = _agent_runtime_failure_pattern_start(item)
            if idx is not None:
                return item[idx:].strip()[:600]
        elif isinstance(item, dict):
            pending.extend(reversed(item.values()))
        elif isinstance(item, list):
            pending.extend(reversed(item))
    return ""


def _text_contains_agent_runtime_failure(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parsed = _read_json_text(stripped)
        if parsed is not None:
            reason = _reason_from_value(parsed)
            if reason:
                return reason
        reason = _reason_from_value(stripped)
        if reason:
            return reason
    return ""


def _trajectory_agent_runtime_failure_reason(trajectory: Any, *, secret_values: Collection[str] | None = None) -> str:
    if not isinstance(trajectory, dict):
        return ""
    steps = trajectory.get("steps")
    if not isinstance(steps, list):
        return ""
    final_metrics = trajectory.get("final_metrics")
    if not isinstance(final_metrics, dict):
        final_metrics = {}
    total_prompt = final_metrics.get("total_prompt_tokens")
    total_completion = final_metrics.get("total_completion_tokens")
    tokenless = (total_prompt in (None, 0)) and (total_completion in (None, 0))
    # Aggregate metrics are optional in ATIF. Recorded step usage also proves
    # this was not a tokenless startup failure, even if later prose names 401.
    if tokenless:
        for step in steps:
            if not isinstance(step, dict):
                continue
            metrics = step.get("metrics") or {}
            if isinstance(metrics, dict) and any(
                isinstance(tokens, (int, float)) and tokens > 0
                for tokens in (metrics.get("prompt_tokens"), metrics.get("completion_tokens"))
            ):
                tokenless = False
                break

    for step in steps:
        if not isinstance(step, dict):
            continue
        message = _mask_exact_values(atif_content_text(step.get("message")), secret_values)
        reason = _text_contains_agent_runtime_failure(message)
        if reason and tokenless:
            return reason
    return ""


# Compose's prefix when it cannot create a project network, ahead of Docker's error.
_COMPOSE_NETWORK_CREATE_FAILURE = "failed to create network"
# Docker's errors when every default address pool already backs a network.
_DOCKER_ADDRESS_POOL_MARKERS = (
    "all predefined address pools have been fully subnetted",
    "could not find an available, non-overlapping ipv4 address pool",
)
_DOCKER_ADDRESS_POOL_NOTE = (
    "Docker has no free network address pools. List leftover trial Compose containers and networks "
    "(`docker ps -a --filter label=com.docker.compose.project`, "
    "`docker network ls --filter label=com.docker.compose.project`), check their names, and remove "
    "the containers with `docker rm -f` before the networks with `docker network rm`; "
    "or lower --n-concurrent or --max-agents."
)


def _is_compose_address_pool_failure(exception_type: str, exception_message: str) -> bool:
    """Return true when Compose could not create a trial network because Docker's pools ran out.

    Agent failures carry the agent's own output, which can quote Docker's error,
    so they keep their reason as recorded.
    """
    if (
        exception_type in _AGENT_RUNTIME_EXCEPTION_TYPES
        or exception_type in _UNCONDITIONAL_AGENT_RUNTIME_EXCEPTION_TYPES
    ):
        return False
    message = exception_message.casefold()
    network_failure_start = message.find(_COMPOSE_NETWORK_CREATE_FAILURE)
    return network_failure_start >= 0 and any(
        marker in message[network_failure_start:] for marker in _DOCKER_ADDRESS_POOL_MARKERS
    )


def _exception_details(exception_info: Any, *, secret_values: Collection[str] | None = None) -> tuple[str, str]:
    """Return one Harbor exception type and its display reason, masked and then bounded."""
    if not isinstance(exception_info, dict):
        return "", ""

    exception_type = str(exception_info.get("exception_type") or "").strip()
    exception_message = str(exception_info.get("exception_message") or "").strip()
    # Docker's own line follows the long Compose command and falls past the cut.
    if _is_compose_address_pool_failure(exception_type, exception_message):
        exception_message = f"{_DOCKER_ADDRESS_POOL_NOTE} {exception_message}"
    reason = exception_type or exception_message
    if exception_type and exception_message:
        reason = f"{exception_type}: {exception_message}"
    return exception_type, _mask_exact_values(reason, secret_values)[:600]


def _trial_exception_reason(trial_dir: Path, *, secret_values: Collection[str] | None = None) -> str:
    """Return the first recorded Harbor exception, preferring the trial root.

    Any ``secret_values`` are masked in the recorded text before the reason is bounded.
    """
    result = _read_json(trial_dir / "result.json")
    result = result if isinstance(result, dict) else {}
    _, reason = _exception_details(result.get("exception_info"), secret_values=secret_values)
    if reason:
        return reason
    # Harbor can write this trace before it saves the final trial JSON.
    exception_text = _read_bounded_text(trial_dir / "exception.txt") or ""
    if last_line := next((line.strip() for line in reversed(exception_text.splitlines()) if line.strip()), ""):
        return _mask_exact_values(f"HarborTrialError: {last_line}", secret_values)[:600]
    # Harbor 0.27 also counts exceptions recorded only on steps as job errors.
    step_details = _step_exception_details(result, include_step_name=True, secret_values=secret_values)
    return next((reason for _, reason in step_details), "")


def _step_exception_details(
    result: dict[str, Any], *, include_step_name: bool = False, secret_values: Collection[str] | None = None
) -> list[tuple[str, str]]:
    """Return ordered native multi-step exception types and display reasons."""
    step_results = result.get("step_results")
    if not isinstance(step_results, list):
        return []
    exceptions = []
    for index, step in enumerate(step_results, start=1):
        if not isinstance(step, dict):
            continue
        exception_type, reason = _exception_details(step.get("exception_info"), secret_values=secret_values)
        if not reason:
            continue
        if include_step_name:
            step_name = _safe_diagnostic_text(step.get("step_name"), max_len=64, secret_values=secret_values)
            step_name = step_name or str(index)
            reason = f"Constituent step {step_name}: {reason}"
        exceptions.append((exception_type, reason))
    return exceptions


def _first_recorded_trial_exception(job_dir: Path, *, secret_values: Collection[str] | None = None) -> str:
    """Name the first trial or step exception Harbor recorded under a failed job.

    Harbor 0.24 records a multi-step failure, such as a verifier ``reward.json``
    it cannot parse, on the failing step rather than on the trial, and still
    counts the trial as completed. Without this, a job reports only a trial count.
    """
    try:
        entries = sorted(job_dir.iterdir())
    except OSError:
        return ""
    for ordinal, trial_dir in enumerate(entries, start=1):
        kind, _unsafe_reason = _inspect_trial_directory(trial_dir)
        if kind != "directory":
            continue
        if reason := _trial_exception_reason(trial_dir, secret_values=secret_values):
            label = _published_trial_label(trial_dir.name, alias_ordinal=ordinal)
            return redact_sensitive_text(f"trial {label} recorded {reason}")[:600]
    return ""


def _agent_log_paths(trial_dir: Path) -> list[Path]:
    """The agent logs a trial can hold, each in ``agent/`` and then in the trial directory."""
    names = ("claude-code.txt", "codex.txt", "opencode.txt", "hermes.txt", "pi.txt")
    return [directory / name for name in names for directory in (trial_dir / "agent", trial_dir)]


def _agent_log_runtime_failure_reason(
    trial_dir: Path,
    *,
    include_text_logs: bool = True,
    trajectory_startup_failed: bool | None = None,
    secret_values: Collection[str] | None = None,
) -> str:
    """Return the most specific agent log/runtime startup failure, if present."""
    if trajectory_startup_failed is not False:
        for trajectory_path in (trial_dir / "agent" / "trajectory.json", trial_dir / "trajectory.json"):
            if trajectory_path.exists():
                reason = _trajectory_agent_runtime_failure_reason(
                    _read_json(trajectory_path), secret_values=secret_values
                )
                if reason:
                    return reason
        if trajectory_startup_failed:
            return "NeMo Gym agent failed to start"

    for path in _agent_log_paths(trial_dir):
        text = _mask_exact_values(_read_bounded_text(path), secret_values)
        if text is None:
            continue
        lines = text.splitlines()
        event_types = [_json_event_type(line) for line in lines]
        recovered = _recovered_error_indexes(event_types) if path.name == "codex.txt" else set()
        for index, line in enumerate(lines):
            if event_types[index] != "error" or index in recovered:
                continue
            reason = _text_contains_agent_runtime_failure(line)
            if reason:
                return reason.strip('"')
        if include_text_logs:
            reason = _text_contains_agent_runtime_failure(text)
            if reason:
                return reason

    return ""


# A lasting status that a provider failure event gives as a number, with no string that names it: OpenCode's
# ``"statusCode": 401`` and a Claude Code retry's ``"error_status": 403``.
_LASTING_STATUS_FIELD = re.compile(r'"(status|statusCode|error_status|api_error_status)"\s*:\s*(40[1-5])\b')


def _provider_failure(event: dict[str, Any]) -> Any:
    """Return the part of a parsed JSON log event that reports a provider failure, or None for any other event.

    These are the events an agent or its CLI writes about the provider's failure: an ``error`` event (OpenCode,
    Codex), a Codex ``turn.failed``, a Claude Code ``result`` with ``is_error`` true, a Claude Code assistant
    message flagged as an API error and its ``api_retry`` notice, and a Pi message that stopped with
    ``stopReason`` ``error``, of which only its ``errorMessage`` counts. Tool results, model text and every other
    event are not.
    """
    kind = str(event.get("type") or "").casefold()
    message = event.get("message")
    if isinstance(message, dict) and message.get("stopReason") == "error":
        return message.get("errorMessage")
    flagged = event.get("isApiErrorMessage") is True or event.get("is_api_error_message") is True
    if (
        kind in {"error", "turn.failed"}
        or (kind == "result" and event.get("is_error") is True)
        or (kind == "assistant" and flagged)
        or (kind == "system" and event.get("subtype") == "api_retry")
    ):
        return event
    return None


def _lasting_failure_reason(trial_dir: Path, *, secret_values: Collection[str] | None = None) -> str:
    """Return the first reason in a failed attempt's logs that names a credential, model, quota or billing problem.

    Only the provider's own failure counts: the reason of a trajectory of one step (what a failure before the first
    model turn records), the JSON events of ``_provider_failure``, and every line that is not a JSON object (a CLI
    error line, a line of Hermes's plain-text log). A JSON object of any other kind, such as a tool result or model
    text, is skipped, so a tool result that shows ``404 Not Found`` is not a reason, and neither is a message of a
    trajectory of several steps. A Codex ``error`` event inside a turn that then completed (a reconnect) is
    skipped, as in the reason a failed attempt reports. A reason is read as ``_text_contains_agent_runtime_failure``
    reads one, from the first failure marker of a string, and matched against ``_CONFIGURATION_FAILURE_REASON``. A
    provider failure event whose status field is a number of 401 to 405 (``_LASTING_STATUS_FIELD``) counts as well. A
    line that is not a JSON object is searched for a marker only when it holds a lasting word at all, and each line
    is parsed once.
    """
    for trajectory_path in (trial_dir / "agent" / "trajectory.json", trial_dir / "trajectory.json"):
        trajectory = _read_json(trajectory_path)
        steps = trajectory.get("steps") if isinstance(trajectory, dict) else None
        if isinstance(steps, list) and len(steps) == 1:
            reason = _trajectory_agent_runtime_failure_reason(trajectory, secret_values=secret_values)
            if _CONFIGURATION_FAILURE_REASON.search(reason):
                return reason
    for path in _agent_log_paths(trial_dir):
        text = _mask_exact_values(_read_bounded_text(path), secret_values) or ""
        lines = [line.strip() for line in text.splitlines()]
        events = [_read_json_text(line) if line.startswith("{") else None for line in lines]
        kinds = [str(event.get("type") or "").casefold() if isinstance(event, dict) else "" for event in events]
        recovered = _recovered_error_indexes(kinds) if path.name == "codex.txt" else set()
        for index, (line, event) in enumerate(zip(lines, events, strict=True)):
            if index in recovered:
                continue
            if isinstance(event, dict):
                failure = _provider_failure(event)
                if failure is None:
                    continue
                if status := _LASTING_STATUS_FIELD.search(line):
                    return " ".join(status.groups())
            elif _CONFIGURATION_FAILURE_REASON.search(line):
                failure = line
            else:
                continue
            reason = _reason_from_value(failure)
            if _CONFIGURATION_FAILURE_REASON.search(reason):
                return reason
    return ""


def _agent_runtime_failure_reason(trial_dir: Path, *, secret_values: Collection[str] | None = None) -> str:
    """Return why a trial cannot produce a valid score."""
    result = _read_json(trial_dir / "result.json")
    result = result if isinstance(result, dict) else {}
    gym = result.get("nemo_gym") if result.get("execution_backend") == "nemo-gym" else None
    startup_failed = gym.get("trajectory_startup_failed") if isinstance(gym, dict) else None
    exception_details = [
        _exception_details(result.get("exception_info"), secret_values=secret_values),
        *_step_exception_details(result, secret_values=secret_values),
    ]
    agent_reason = _agent_log_runtime_failure_reason(
        trial_dir,
        trajectory_startup_failed=startup_failed if isinstance(startup_failed, bool) else None,
        secret_values=secret_values,
        include_text_logs=any(
            exception_type in _AGENT_RUNTIME_EXCEPTION_TYPES
            or exception_type in _UNCONDITIONAL_AGENT_RUNTIME_EXCEPTION_TYPES
            for exception_type, _exception_reason in exception_details
        ),
    )
    if agent_reason:
        return agent_reason

    for exception_type, exception_reason in exception_details:
        if exception_type in _UNCONDITIONAL_AGENT_RUNTIME_EXCEPTION_TYPES:
            return exception_reason

        # Do not classify verifier/healthcheck/task exceptions as agent runtime failures.
        if (
            exception_type in _AGENT_RUNTIME_EXCEPTION_TYPES
            and exception_reason
            and _text_contains_agent_runtime_failure(exception_reason)
        ):
            return exception_reason

    return ""


def _is_agent_runtime_failure_trial(trial_dir: Path) -> bool:
    return bool(_agent_runtime_failure_reason(trial_dir))


def _read_failed_judge_sidecar(
    path: Path,
    *,
    trial_dir: Path,
    expected: os.stat_result,
) -> tuple[dict[str, Any] | None, str]:
    """Read one sidecar, distinguishing safe absence from an unreadable candidate."""
    read_failure = "Judge sidecar could not be read as a bounded regular JSON object; trial was not scored"
    try:
        relative = path.relative_to(trial_dir)
        with SecureRoot(trial_dir) as secure_root:
            raw, _metadata = secure_root.read_bytes(
                relative,
                DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES,
                expected=expected,
            )
        data = json.loads(raw)
    except (SecurePathError, ValueError, OSError, RecursionError, UnicodeError):
        return None, read_failure
    return (data, "") if isinstance(data, dict) else (None, read_failure)


def _failed_judge_sidecar_paths(trial_dir: Path) -> tuple[list[tuple[str, Path, os.stat_result]], str]:
    """Return bounded sidecar paths plus a safe reason when the scan is incomplete.

    The candidate bound applies to sidecars that actually exist. Empty verifier
    directories do not consume it, so large valid step graphs remain compatible.
    """
    candidates: list[tuple[str, Path, os.stat_result]] = []

    def inspect_candidate(
        verifier_dir: Path,
        *,
        location: str,
    ) -> tuple[tuple[Path, os.stat_result] | None, str]:
        try:
            verifier_metadata = verifier_dir.lstat()
        except FileNotFoundError:
            return None, ""
        except OSError:
            return None, "Judge sidecar scan could not inspect verifier artifacts; trial was not scored"
        if stat_is_link_or_reparse(verifier_metadata):
            return None, f"Judge sidecar scan refused a symlinked {location} verifier; trial was not scored"
        if not stat.S_ISDIR(verifier_metadata.st_mode):
            return None, "Judge sidecar scan found a non-directory verifier artifact; trial was not scored"
        sidecar_path = verifier_dir / "skill_evaluator_reward.json"
        try:
            sidecar_metadata = sidecar_path.lstat()
        except FileNotFoundError:
            return None, ""
        except OSError:
            return None, "Judge sidecar scan could not inspect verifier artifacts; trial was not scored"
        return (sidecar_path, sidecar_metadata), ""

    root_candidate, root_failure = inspect_candidate(trial_dir / "verifier", location="root")
    if root_failure:
        return candidates, root_failure
    if root_candidate is not None:
        candidates.append(("", *root_candidate))

    steps_dir = trial_dir / "steps"
    try:
        steps_metadata = steps_dir.lstat()
    except FileNotFoundError:
        return candidates, ""
    except OSError:
        return candidates, "Judge sidecar scan could not inspect step artifacts; trial was not scored"
    if stat_is_link_or_reparse(steps_metadata):
        return candidates, "Judge sidecar scan refused a symlinked steps directory; trial was not scored"
    if not stat.S_ISDIR(steps_metadata.st_mode):
        return candidates, "Judge sidecar scan found a non-directory steps artifact; trial was not scored"
    scan_failure = ""
    try:
        with os.scandir(steps_dir) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_FAILED_JUDGE_STEP_PATHS_SCANNED:
                    scan_failure = (
                        "Judge sidecar scan exceeded the "
                        f"{_MAX_FAILED_JUDGE_STEP_PATHS_SCANNED}-entry safety limit; trial was not scored"
                    )
                    break
                try:
                    entry_metadata = entry.stat(follow_symlinks=False)
                except OSError:
                    scan_failure = "Judge sidecar scan could not inspect step artifacts; trial was not scored"
                    break
                if stat_is_link_or_reparse(entry_metadata):
                    scan_failure = "Judge sidecar scan refused a symlinked step entry; trial was not scored"
                    break
                if not stat.S_ISDIR(entry_metadata.st_mode):
                    continue
                verifier_dir = Path(entry.path) / "verifier"
                candidate, candidate_failure = inspect_candidate(verifier_dir, location="step")
                if candidate_failure:
                    scan_failure = candidate_failure
                    break
                if candidate is None:
                    continue
                if len(candidates) >= _MAX_FAILED_JUDGE_SIDECARS:
                    scan_failure = (
                        "Judge sidecar scan exceeded the "
                        f"{_MAX_FAILED_JUDGE_SIDECARS}-candidate safety limit; trial was not scored"
                    )
                    break
                candidates.append((entry.name, *candidate))
    except FileNotFoundError:
        pass
    except OSError:
        scan_failure = "Judge sidecar scan could not inspect step artifacts; trial was not scored"
    return sorted(candidates, key=lambda item: (item[0], item[1].as_posix())), scan_failure


def _failed_judge_diagnostic(trial_dir: Path, *, secret_values: Collection[str] | None = None) -> dict[str, Any] | None:
    """Project failed judge sidecars into one safe, intrinsically unscoreable record.

    Any ``secret_values`` are masked in the judge's error text before it is bounded.
    """
    errors: dict[str, str] = {}
    entry_id = ""
    sidecar_paths, scan_failure = _failed_judge_sidecar_paths(trial_dir)
    found_failure = bool(scan_failure)
    if scan_failure:
        errors["collector"] = scan_failure
    for step_name, path, expected in sidecar_paths:
        sidecar, read_failure = _read_failed_judge_sidecar(path, trial_dir=trial_dir, expected=expected)
        if read_failure:
            found_failure = True
            errors.setdefault("collector", read_failure)
            continue
        if not sidecar or str(sidecar.get("evaluation_status") or "").casefold() not in {"error", "failed"}:
            continue
        found_failure = True
        if not entry_id:
            entry_id = _safe_diagnostic_text(sidecar.get("entry_id"), max_len=256)
        safe_errors = _safe_evaluation_errors(sidecar.get("evaluation_errors"), secret_values=secret_values)
        if isinstance(safe_errors, dict):
            error_items = safe_errors.items()
        elif isinstance(safe_errors, list):
            error_items = ((f"judge_{index + 1}", reason) for index, reason in enumerate(safe_errors))
        elif safe_errors:
            error_items = (("judge", safe_errors),)
        else:
            error_items = ()
        safe_step = _safe_diagnostic_text(step_name, max_len=64)
        for metric, reason in error_items:
            key = f"{safe_step}.{metric}" if safe_step else str(metric)
            errors.setdefault(key, reason)
            if len(errors) >= len(DEFAULT_METRICS):
                break
        if len(errors) >= len(DEFAULT_METRICS):
            break

    if not found_failure:
        return None
    diagnostic: dict[str, Any] = {
        "metric_set": DEFAULT_METRIC_SET,
        "evaluation_status": "failed",
    }
    if entry_id:
        diagnostic["entry_id"] = entry_id
    if errors:
        diagnostic["evaluation_errors"] = errors
    return redact_sensitive_data(diagnostic, max_str_len=REWARD_DIAGNOSTIC_STRING_MAX_CHARS)


def _inspect_trial_directory(trial_dir: Path) -> tuple[str, str]:
    """Classify one job child with one lstat, without following links."""
    try:
        metadata = trial_dir.lstat()
    except OSError:
        return "missing", ""
    if stat_is_link_or_reparse(metadata):
        return "link", "Unsafe Harbor trial directory is a symlink or reparse point; trial was not scored"
    if not stat.S_ISDIR(metadata.st_mode):
        return "other", ""
    return "directory", ""


def _unsafe_trial_directory_reason(trial_dir: Path) -> str:
    """Return a bounded reason when an expected Harbor trial root is unsafe."""
    kind, reason = _inspect_trial_directory(trial_dir)
    if kind == "directory":
        return ""
    if kind == "link":
        return reason
    return "Unsafe Harbor trial directory could not be inspected; trial was not scored"


def _trial_failure_reason(trial_dir: Path, *, secret_values: Collection[str] | None = None) -> str:
    """Return the failure recorded for any incomplete Harbor trial."""
    if unsafe_reason := _unsafe_trial_directory_reason(trial_dir):
        return unsafe_reason
    reason = _trial_exception_reason(trial_dir, secret_values=secret_values)
    if reason and (diagnostic := _failed_judge_diagnostic(trial_dir, secret_values=secret_values)):
        return _unscoreable_reward_reason(diagnostic)
    return reason


def _extract_trial_failures(job_dir: Path, *, secret_values: Collection[str] | None = None) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    for ordinal, trial_dir in enumerate(sorted(job_dir.iterdir()), start=1):
        trial_label = _published_trial_label(trial_dir.name, alias_ordinal=ordinal)
        kind, unsafe_reason = _inspect_trial_directory(trial_dir)
        if kind == "link":
            failures.append({"trial": trial_label, "reason": unsafe_reason})
            continue
        if kind != "directory":
            continue
        reason = _trial_failure_reason(trial_dir, secret_values=secret_values)
        if reason:
            failures.append(
                {"trial": trial_label, "reason": redact_sensitive_text(reason), "_trial_root_name": trial_dir.name}
            )
    return failures


def _named_job_exception_trials(stats: dict[str, Any]) -> set[str] | None:
    """Return distinct native failure identities, or None for malformed statistics."""
    evaluations = stats.get("evals", {})
    if not isinstance(evaluations, dict):
        return None
    failures: set[str] = set()
    for evaluation in evaluations.values():
        if not isinstance(evaluation, dict):
            return None
        exceptions = evaluation.get("exception_stats", {})
        if not isinstance(exceptions, dict):
            return None
        for trials in exceptions.values():
            if not isinstance(trials, list) or any(not isinstance(name, str) or not name for name in trials):
                return None
            failures.update(trials)
    return failures


def _can_preserve_partial_rewards(job_dir: Path, trial_failures: list[dict[str, str]]) -> bool:
    """Return whether every aggregate job error maps to a concrete failed trial."""
    result = _read_json(job_dir / "result.json")
    stats = result.get("stats") if isinstance(result, dict) else None
    if not isinstance(stats, dict):
        return False

    current_schema = "n_errored_trials" in stats
    errors = stats.get("n_errored_trials" if current_schema else "n_errors")
    completed = stats.get("n_completed_trials" if current_schema else "n_trials")
    total = result.get("n_total_trials")
    if (
        not isinstance(errors, int)
        or isinstance(errors, bool)
        or errors <= 0
        or not isinstance(completed, int)
        or isinstance(completed, bool)
        or not isinstance(total, int)
        or isinstance(total, bool)
        or completed != total
    ):
        return False
    if current_schema and any(stats.get(key) for key in ("n_running_trials", "n_pending_trials", "n_cancelled_trials")):
        return False

    named_failures = _named_job_exception_trials(stats)
    if named_failures is None:
        return False
    if named_failures or "schema_version" in result:
        physical_failures = {failure.get("_trial_root_name") for failure in trial_failures}
        return len(named_failures) == errors and named_failures.issubset(physical_failures)

    # Unversioned jobs can carry counts alone. Both modern and legacy jobs
    # that supply names must agree with the concrete failures above.
    failed_trials = {str(failure.get("trial") or "") for failure in trial_failures}
    failed_trials.discard("")
    return len(failed_trials) >= errors


def _extract_agent_runtime_failures(
    job_dir: Path, *, secret_values: Collection[str] | None = None
) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    for ordinal, trial_dir in enumerate(sorted(job_dir.iterdir()), start=1):
        kind, _reason = _inspect_trial_directory(trial_dir)
        if kind != "directory":
            continue
        reason = _agent_runtime_failure_reason(trial_dir, secret_values=secret_values)
        if reason:
            failures.append(
                {
                    "trial": _published_trial_label(trial_dir.name, alias_ordinal=ordinal),
                    "reason": redact_sensitive_text(reason),
                }
            )
    return failures


def _diagnostic_artifact_max_bytes() -> int:
    raw = os.environ.get("SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES")
    if not raw:
        return DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES
    try:
        value = int(raw)
    except ValueError:
        logger.debug("Ignoring invalid SKILLEVALUATOR_HARBOR_DIAGNOSTIC_ARTIFACT_MAX_BYTES=%r", raw)
        return DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES
    return min(max(0, value), DIAGNOSTIC_ARTIFACT_HARD_MAX_BYTES)


def _without_atif_token_id_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _without_atif_token_id_fields(item)
            for key, item in value.items()
            if str(key) not in _ATIF_TOKEN_ID_FIELDS
        }
    if isinstance(value, list):
        return [_without_atif_token_id_fields(item) for item in value]
    return value


def _with_json_forms(values: Collection[str]) -> set[str]:
    """Return ``values`` and the forms JSON writes them in, with and without ``\\u`` escapes."""
    forms = (json.dumps(value, ensure_ascii=ascii_only)[1:-1] for value in values for ascii_only in (True, False))
    return {*values, *forms}


def _exact_artifact_values(values: Iterable[str] | None) -> frozenset[str] | None:
    """Return the run values that persisted copies mask, with the forms JSON writes them in.

    A value under the floor or a known placeholder reads as ordinary text, so it is left out.
    """
    exact = {
        value
        for value in values or ()
        if len(value) >= _MIN_EXACT_ARTIFACT_VALUE_CHARS and value.casefold() not in _PLACEHOLDER_RUN_VALUES
    }
    return frozenset(_with_json_forms(exact)) or None


@functools.lru_cache(maxsize=2)
def _exact_matcher(values: frozenset[str]) -> StreamingSecretRedactor:
    """Build the matcher for a set of run values once; each text scans with its own ``fresh()`` copy."""
    return StreamingSecretRedactor(values)


def _mask_exact_text(text: str, values: Collection[str]) -> str:
    """Replace every exact ``values`` entry in ``text``, merging overlapping matches into one marker."""
    if not any(value in text for value in values):
        return text
    return _exact_matcher(frozenset(values)).fresh().feed(text, final=True)


def _mask_exact_keys(entries: dict[Any, Any], values: Collection[str]) -> dict[Any, Any]:
    """Return ``entries`` with the exact ``values`` masked in each string key, keeping every entry.

    A key that holds no value keeps its name. Entries whose masked keys would be the same as another key
    (two different values, or a key that already reads as the marker) are told apart in order of appearance
    by a ``#2``, ``#3`` and so on after the masked key, so that masking drops no entry.
    """
    masked = {key: _mask_exact_text(key, values) if isinstance(key, str) else key for key in entries}
    taken = {key for key, new_key in masked.items() if new_key == key}
    result: dict[Any, Any] = {}
    for key, item in entries.items():
        new_key = masked[key]
        if new_key != key:
            candidate, ordinal = new_key, 1
            while candidate in taken:
                ordinal += 1
                candidate = f"{new_key}#{ordinal}"
            taken.add(candidate)
            new_key = candidate
        result[new_key] = item
    return result


def _mask_exact_values(data: Any, values: Collection[str] | None, *, keys: bool = False) -> Any:
    """Return ``data`` with the exact ``values`` masked in every string value it holds.

    Dict keys are left as written unless ``keys`` is set: then each string key is masked too, at any depth.
    """
    if not values:
        return data
    if isinstance(data, str):
        return _mask_exact_text(data, values)
    if isinstance(data, dict):
        masked = {key: _mask_exact_values(item, values, keys=keys) for key, item in data.items()}
        return _mask_exact_keys(masked, values) if keys else masked
    if isinstance(data, list | tuple):
        return type(data)(_mask_exact_values(item, values, keys=keys) for item in data)
    return data


def _mask_reward_text(reward: Any, values: Collection[str] | None) -> Any:
    """Mask the judge's text in a reward read from a trial, before any bound shortens it; ids stay as written."""
    if not values or not isinstance(reward, dict):
        return reward
    try:
        return {
            key: _mask_exact_values(item, values) if key in _REWARD_TEXT_KEYS else item for key, item in reward.items()
        }
    except RecursionError:  # too deeply nested to read safely: keep only the shallow ids, as the structure check does
        return _structural_limit_reward(reward)


def _redacted_trajectory_data(value: Any, *, secret_values: set[str] | None = None) -> dict[str, Any] | None:
    """Redact one ATIF document without changing schema field types."""
    try:
        validated = _validated_trajectory_dict(value, secret_values=secret_values)
        without_token_ids = _without_atif_token_id_fields(validated)
        return _validated_trajectory_dict(redact_sensitive_data(without_token_ids))
    except (_TrajectoryMergeError, RecursionError, MemoryError):
        return None


def _redacted_artifact_text(src: Path, text: str, secret_values: Collection[str] | None = None) -> str | None:
    if src.suffix.lower() == ".json":
        try:
            # A JSON copy is masked after it is parsed, so a value matches whatever escapes the file wrote it with
            # and cannot split a number. An object key that holds a value is masked as well; a trajectory drops
            # such an entry instead.
            data = json.loads(text)
            if src.name.startswith("trajectory"):
                safe_data = _redacted_trajectory_data(data, secret_values=secret_values)
                if safe_data is None:
                    return None
            else:
                safe_data = redact_sensitive_data(_mask_exact_values(data, secret_values, keys=True))
            # Compact encoding avoids indentation-driven amplification for
            # deeply nested but otherwise valid diagnostic JSON.
            return json.dumps(safe_data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        except (json.JSONDecodeError, ValueError, RecursionError, MemoryError):
            return None
    try:
        return redact_sensitive_text(_mask_exact_values(text, secret_values))
    except (RecursionError, MemoryError):
        return None


def _write_artifact_manifest(trial_out: Path, manifest: dict[str, Any]) -> None:
    try:
        write_output_file_atomically(
            trial_out / "artifact_manifest.json",
            json.dumps(redact_sensitive_data(manifest), indent=2).encode("utf-8"),
        )
    except (OSError, ValueError) as e:
        logger.debug("Failed to write Harbor artifact manifest %s: %s", trial_out, e)


def _write_redacted_text_copy(
    src: Path,
    dest: Path,
    *,
    source_root: Path | None = None,
    secret_values: set[str] | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Copy a Harbor text artifact while masking common credential shapes and any exact ``secret_values``."""
    max_bytes = _diagnostic_artifact_max_bytes()
    try:
        path_metadata = src.lstat()
    except OSError as e:
        logger.debug("Failed to stat Harbor artifact %s: %s", src, e)
        return False, {"name": src.name, "reason": "stat_failed"}
    if (
        stat_is_link_or_reparse(path_metadata)
        or not stat.S_ISREG(path_metadata.st_mode)
        or getattr(path_metadata, "st_nlink", 1) != 1
    ):
        return False, {"name": src.name, "reason": "not_regular_file"}

    read_root = source_root or src.parent
    try:
        relative = src.relative_to(read_root)
        with SecureRoot(read_root) as secure_root:
            raw, metadata = secure_root.read_bytes(relative, max_bytes, expected=path_metadata)
    except SecurePathError as e:
        if e.code == "file_size_limit":
            return False, {
                "name": src.name,
                "reason": "exceeds_max_bytes",
                "size_bytes": e.metadata.get("actual_bytes", path_metadata.st_size),
                "max_bytes": max_bytes,
            }
        logger.debug("Refusing unsafe Harbor artifact %s: %s", src, e)
        return False, {"name": src.name, "reason": "not_regular_file"}
    except (OSError, OverflowError, MemoryError, ValueError) as e:
        logger.debug("Failed to read Harbor artifact %s: %s", src, e)
        return False, {"name": src.name, "reason": "read_failed"}

    size_bytes = metadata.st_size
    if len(raw) > max_bytes:
        return False, {
            "name": src.name,
            "reason": "exceeds_max_bytes",
            "size_bytes": len(raw),
            "max_bytes": max_bytes,
        }
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        logger.debug("Failed to read Harbor artifact %s: %s", src, e)
        return False, {"name": src.name, "reason": "read_failed", "size_bytes": size_bytes}
    if src.name == codex_progress.FILENAME:
        normalized = codex_progress.normalize_progress_log(text)
        if normalized is None:
            return False, {"name": src.name, "reason": "invalid_progress_log", "size_bytes": size_bytes}
        try:
            with SecureRoot(read_root) as secure_root:
                receipt, _ = secure_root.read_bytes(Path(codex_progress.receipt_name(normalized)), 1)
            if receipt:
                raise ValueError("Unexpected Codex progress receipt contents")
        except (OSError, ValueError):
            return False, {"name": src.name, "reason": "unverified_progress_log", "size_bytes": size_bytes}
        text = normalized
    redacted = _redacted_artifact_text(src, text, secret_values)
    if redacted is None:
        return False, {"name": src.name, "reason": "invalid_json", "size_bytes": size_bytes}
    payload = redacted.encode("utf-8")
    if len(payload) > max_bytes:
        return False, {
            "name": src.name,
            "reason": "exceeds_max_bytes",
            "size_bytes": len(payload),
            "max_bytes": max_bytes,
        }
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        write_output_file_atomically(dest, payload)
    except (OSError, ValueError) as e:
        logger.debug("Failed to write Harbor artifact %s: %s", dest, e)
        return False, {"name": src.name, "reason": "write_failed", "size_bytes": size_bytes}
    return True, {"name": src.name, "size_bytes": size_bytes}


def _copy_trial_artifacts(
    trial_dir: Path,
    trial_out: Path,
    *,
    include_root_trajectory: bool = True,
    secret_values: set[str] | None = None,
) -> list[str]:
    copied: list[str] = []
    manifest: dict[str, Any] = {"copied": [], "skipped": []}

    def copy_one(src: Path, artifact_name: str) -> bool | None:
        """Copy one artifact; None when ``src`` is absent, else whether it was copied."""
        try:
            src.lstat()
        except FileNotFoundError:
            return None
        except OSError:
            pass  # present but not statable: the copy below records stat_failed
        ok, record = _write_redacted_text_copy(
            src, trial_out / artifact_name, source_root=trial_dir, secret_values=secret_values
        )
        if ok:
            copied.append(artifact_name)
            manifest["copied"].append(record)
        elif record:
            manifest["skipped"].append(record)
        return ok

    for artifact_name in TRIAL_DIAGNOSTIC_ARTIFACTS:
        copy_one(trial_dir / artifact_name, artifact_name)

    agent_logs = trial_dir / "agent"
    try:
        agent_logs_metadata = agent_logs.lstat()
    except FileNotFoundError:
        agent_logs_metadata = None
    except OSError:
        manifest["skipped"].append({"name": "agent", "reason": "stat_failed"})
        agent_logs_metadata = None
    if agent_logs_metadata is not None and (
        stat_is_link_or_reparse(agent_logs_metadata) or not stat.S_ISDIR(agent_logs_metadata.st_mode)
    ):
        manifest["skipped"].append({"name": "agent", "reason": "not_regular_directory"})
        agent_logs_metadata = None
    for artifact_name in AGENT_LOG_ARTIFACTS:
        if artifact_name == "trajectory.json" and not include_root_trajectory:
            continue
        if agent_logs_metadata is not None and copy_one(agent_logs / artifact_name, artifact_name) is not None:
            continue
        # A trial can keep a text log at its root instead of agent/. When agent/ is usable, a log under it is
        # the only one collected, even when it is skipped; trajectory.json has no trial-root fallback.
        if artifact_name != "trajectory.json":
            copy_one(trial_dir / artifact_name, artifact_name)
    if manifest["skipped"]:
        _write_artifact_manifest(trial_out, manifest)
    return copied


def _copy_step_artifacts(trial_dir: Path, trial_out: Path, *, secret_values: set[str] | None = None) -> list[str]:
    """Keep redacted step logs and trajectories even when the merged episode is incomplete."""
    names = _expected_step_trajectory_names(trial_dir)
    if names is None:
        return []
    trajectories = {path.parent.parent.name: path for path in _ordered_step_trajectory_paths(trial_dir)}
    copied: list[str] = []
    for name in names:
        if _safe_trial_path_component(name) != name:
            continue
        step_out = trial_out / "steps" / name
        trajectory_path = trajectories.get(name)
        trajectory: dict[str, Any] | None = None
        if trajectory_path is not None:
            try:
                trajectory, _reference_key = _materialize_trajectory_file(trajectory_path.parent, trajectory_path.name)
            except (OSError, SecurePathError, _TrajectoryMergeError, RecursionError):
                trajectory = None
        safe_trajectory = (
            _redacted_trajectory_data(trajectory, secret_values=secret_values) if trajectory is not None else None
        )
        if safe_trajectory is not None:
            step_out.mkdir(parents=True, exist_ok=True)
            (step_out / "trajectory.json").write_text(
                json.dumps(safe_trajectory, separators=(",", ":"), ensure_ascii=True, allow_nan=False),
                encoding="utf-8",
            )
            copied.append(f"steps/{name}/trajectory.json")
        for directory, artifact_name in STEP_LOG_ARTIFACTS:
            src = trial_dir / "steps" / name / directory / artifact_name
            if src.exists() or src.is_symlink():
                ok, _record = _write_redacted_text_copy(
                    src, step_out / artifact_name, source_root=trial_dir, secret_values=secret_values
                )
                if ok:
                    copied.append(f"steps/{name}/{artifact_name}")
    return copied


def preserve_interrupted_codex_progress(jobs_dir: Path, destination: Path) -> None:
    """Publish recorded timelines from interrupted jobs before discarding transient artifacts."""
    if _inspect_trial_directory(jobs_dir)[0] != "directory":
        return
    for job in jobs_dir.iterdir():
        if not _safe_trial_path_component(job.name) or _inspect_trial_directory(job)[0] != "directory":
            continue
        for trial in job.iterdir():
            if not _safe_trial_path_component(trial.name) or _inspect_trial_directory(trial)[0] != "directory":
                continue
            paths = [Path("agent") / codex_progress.FILENAME]
            steps = trial / "steps"
            if _inspect_trial_directory(steps)[0] == "directory":
                paths.extend(
                    Path("steps") / step.name / "agent" / codex_progress.FILENAME
                    for step in steps.iterdir()
                    if _safe_trial_path_component(step.name) and _inspect_trial_directory(step)[0] == "directory"
                )
            for path in paths:
                if (trial / path).exists():
                    _write_redacted_text_copy(
                        trial / path, destination / job.name / trial.name / path, source_root=trial
                    )


def _record_skipped_trajectory(trial_out: Path, reason: str) -> None:
    """Persist a value-free explanation when canonical trajectory output is omitted."""
    manifest_path = trial_out / "artifact_manifest.json"
    existing = _read_json(manifest_path)
    manifest = existing if isinstance(existing, dict) else {"copied": [], "skipped": []}
    copied = manifest.get("copied")
    skipped = manifest.get("skipped")
    if not isinstance(copied, list):
        manifest["copied"] = []
    if not isinstance(skipped, list):
        skipped = []
        manifest["skipped"] = skipped
    record = {"name": "trajectory.json", "reason": reason}
    if record not in skipped:
        skipped.append(record)
    _write_artifact_manifest(trial_out, manifest)


def _trial_error_summary(trial_dir: Path, *, secret_values: Collection[str] | None = None) -> dict[str, Any]:
    result_file = trial_dir / "result.json"
    summary: dict[str, Any] = {}
    result = _read_json(result_file)
    if isinstance(result, dict):
        for key in ("task_id", "task_name", "trial_name", "started_at", "finished_at"):
            value = result.get(key)
            if value not in (None, ""):
                summary[key] = value

        agent_info = result.get("agent_info") if isinstance(result.get("agent_info"), dict) else {}
        config = result.get("config") if isinstance(result.get("config"), dict) else {}
        config_agent = config.get("agent") if isinstance(config.get("agent"), dict) else {}
        model = agent_info.get("model_name") or config_agent.get("model_name")
        if model:
            summary["model"] = model

        exception_info = result.get("exception_info")
        if isinstance(exception_info, dict) and exception_info:
            error = {
                "type": exception_info.get("exception_type"),
                "message": _safe_text(exception_info.get("exception_message"), secret_values=secret_values),
                "occurred_at": exception_info.get("occurred_at"),
            }
            summary["error"] = {k: v for k, v in error.items() if v not in (None, "")}

    if "error" not in summary:
        exception_file = trial_dir / "exception.txt"
        exception_text = _read_bounded_text(exception_file)
        if exception_text is not None:
            lines = [line.strip() for line in exception_text.splitlines() if line.strip()]
            if lines:
                summary["error"] = {
                    "type": "HarborTrialError",
                    "message": _safe_text(lines[-1], secret_values=secret_values),
                }

    return summary


def _write_bounded_failure_artifact(
    path: Path, failure: dict[str, Any], *, secret_values: Collection[str] | None = None
) -> None:
    """Write a failure record inside the generated JSON envelope, with any ``secret_values`` masked before its bounds."""
    try:
        # The whole record is masked inside this try: a field copied from result.json can be nested too deeply to walk.
        safe_failure = redact_sensitive_data(
            _mask_exact_values(failure, secret_values), max_str_len=REWARD_METADATA_TEXT_MAX_CHARS
        )
        _validate_generated_json_value(
            safe_failure,
            max_depth=REWARD_JSON_MAX_DEPTH,
            max_nodes=REWARD_JSON_MAX_NODES,
            max_bytes=GENERATED_JSON_MAX_BYTES,
        )
    except (MemoryError, RecursionError, TypeError, UnicodeError, ValueError):
        raw_error = failure.get("error")
        error = raw_error if isinstance(raw_error, dict) else {}
        safe_failure = {
            "status": "unscored",
            "trial": _published_trial_label(failure.get("trial", "unknown trial")),
            "agent": _safe_diagnostic_text(failure.get("agent", "unknown"), max_len=256),
            "variant": _safe_diagnostic_text(failure.get("variant", "unknown"), max_len=64),
            "artifacts": [
                _safe_diagnostic_text(item, max_len=128)
                for item in (failure.get("artifacts") if isinstance(failure.get("artifacts"), list) else [])[:64]
            ],
            "error": {
                # The type is copied as recorded; the message was masked when the record was built.
                "type": _safe_diagnostic_text(
                    error.get("type", "HarborTrialError"), max_len=128, secret_values=secret_values
                ),
                "message": _safe_diagnostic_text(
                    error.get("message", "Failure metadata exceeded safe artifact limits"),
                    max_len=512,
                ),
            },
            "diagnostic_truncated": True,
            "diagnostic_truncated_reason": "failure metadata exceeded safe artifact limits",
        }
        if str(failure.get("evaluation_status") or "").casefold() in {"error", "failed"}:
            safe_failure["evaluation_status"] = "failed"
        if failure.get("evaluation_errors") not in (None, ""):
            safe_failure["evaluation_errors"] = _safe_evaluation_errors(failure["evaluation_errors"])
    encoded = json.dumps(
        safe_failure,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    write_output_file_atomically(path, encoded)


def _looks_like_trial_dir(path: Path) -> bool:
    return any((path / name).exists() for name in TRIAL_DIAGNOSTIC_ARTIFACTS) or (path / "agent").exists()


def _unscored_trial_case_id(
    trial_src: Path,
    case_id_by_task_selector: dict[str, str] | None,
    *,
    arm_suffix: str = "",
    task_entry_id_map: Mapping[str, str] | None = None,
) -> str:
    """Return the case of a Harbor trial without a scored reward, from the task it ran.

    The task comes from the trial's ``result.json``, or from its ``config.json``
    when the trial stopped before Harbor wrote a result. Without the trusted
    selector mapping, the case counts only when it is authoritative: the
    ``[metadata] entry_id`` of the task path or of the arm's staged task, as
    for a scored trial. Otherwise the reader keeps its own fallback.
    """
    for name in ("result.json", "config.json"):
        data = _read_json(trial_src / name)
        if not isinstance(data, dict):
            continue
        result = data if name == "result.json" else {"config": data}
        if case_id_by_task_selector is not None:
            case_id = _entry_id_from_harbor_result(result, case_id_by_task_selector)
        else:
            case_id, is_authoritative = _resolve_harbor_result_entry_id(
                result,
                arm_suffix=arm_suffix,
                task_entry_id_map=task_entry_id_map,
            )
            case_id = case_id if is_authoritative else ""
        if case_id:
            return case_id
    return ""


def _save_unscored_trials(
    rewards: list[dict[str, Any]],
    trials_dir: Path,
    job_dir: Path | None,
    *,
    agent: str,
    variant: str,
    agent_model: str | None = None,
    agent_model_source: str | None = None,
    persisted_names: dict[str, str] | None = None,
    case_id_by_task_selector: dict[str, str] | None = None,
    arm_suffix: str = "",
    task_entry_id_map: Mapping[str, str] | None = None,
    secret_values: set[str] | None = None,
) -> None:
    """Persist each Harbor trial without a scored reward with a ``failure.json`` record.

    The record names the attempt's case in ``entry_id``, from the trusted
    ``case_id_by_task_selector`` mapping, or without it from the arm's
    ``arm_suffix`` and staged ``task_entry_id_map`` when they resolve the case
    as for a scored trial. Harbor names a trial after its task directory,
    which for a native task with its own ``[metadata] entry_id`` is not the
    case ID, so readers cannot derive the case from the name.
    """
    if job_dir is None or not job_dir.exists():
        return
    agent = _bounded_reward_metadata_text(agent) or "unknown"
    agent_model = _bounded_reward_metadata_text(agent_model)
    agent_model_source = _bounded_reward_metadata_text(agent_model_source)

    scored_trials = {str(reward.get("_trial_root_name") or reward.get("_trial_name") or "") for reward in rewards}
    if persisted_names is None:
        _scored_names, persisted_names = _persisted_trial_layout(rewards, job_dir)
    for trial_src in sorted(job_dir.iterdir()):
        kind, unsafe_reason = _inspect_trial_directory(trial_src)
        if kind == "link":
            trial_out = trials_dir / persisted_names.get(trial_src.name, "unknown")
            trial_out.mkdir(parents=True, exist_ok=True)
            _write_bounded_failure_artifact(
                trial_out / "failure.json",
                {
                    "status": "unscored",
                    "trial": trial_out.name,
                    "agent": agent,
                    "variant": variant,
                    "artifacts": [],
                    "error": {"type": "UnsafeHarborTrial", "message": unsafe_reason},
                },
            )
            continue
        if kind != "directory":
            continue
        if trial_src.name in scored_trials or not _looks_like_trial_dir(trial_src):
            continue

        trial_out = trials_dir / persisted_names.get(trial_src.name, "unknown")
        trial_out.mkdir(parents=True, exist_ok=True)
        copied = _copy_trial_artifacts(trial_src, trial_out, include_root_trajectory=False, secret_values=secret_values)
        copied.extend(_copy_step_artifacts(trial_src, trial_out, secret_values=secret_values))
        materialized_trajectory, trajectory_reason = _materialized_trial_trajectory(trial_src, None)
        safe_trajectory = (
            _redacted_trajectory_data(materialized_trajectory, secret_values=secret_values)
            if materialized_trajectory is not None
            else None
        )
        if safe_trajectory is not None:
            (trial_out / "trajectory.json").write_text(
                json.dumps(
                    safe_trajectory,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            copied.append("trajectory.json")
        else:
            if materialized_trajectory is not None:
                trajectory_reason = "trajectory_redaction_or_validation_failed"
            _record_skipped_trajectory(trial_out, trajectory_reason or "trajectory_unavailable")
            copied.append("artifact_manifest.json")
        judge_diagnostic = _failed_judge_diagnostic(trial_src, secret_values=secret_values)
        if judge_diagnostic is not None:
            judge_diagnostic.update({"agent": agent, "variant": variant})
            if agent_model:
                judge_diagnostic["model"] = agent_model
            if agent_model_source:
                judge_diagnostic["model_source"] = agent_model_source
            (trial_out / "reward.json").write_text(
                json.dumps(judge_diagnostic, indent=2),
                encoding="utf-8",
            )
            copied.append("reward.json")
        failure = {
            "status": "unscored",
            "trial": trial_out.name,
            "agent": agent,
            "variant": variant,
            "artifacts": copied,
        }
        if agent_model:
            failure["model"] = agent_model
        if agent_model_source:
            failure["model_source"] = agent_model_source
        if judge_diagnostic is not None:
            failure["evaluation_status"] = "failed"
            if "evaluation_errors" in judge_diagnostic:
                failure["evaluation_errors"] = judge_diagnostic["evaluation_errors"]
        error_summary = _trial_error_summary(trial_src, secret_values=secret_values)
        if agent_model:
            error_summary.pop("model", None)
        failure.update(error_summary)
        if case_id := _unscored_trial_case_id(
            trial_src,
            case_id_by_task_selector,
            arm_suffix=arm_suffix,
            task_entry_id_map=task_entry_id_map,
        ):
            failure["entry_id"] = case_id
        failure_file = trial_out / "failure.json"
        try:
            _write_bounded_failure_artifact(failure_file, failure, secret_values=secret_values)
        except (OSError, TypeError, ValueError) as e:
            logger.debug("Failed to write Harbor failure artifact %s: %s", failure_file, e)


def _reward_trial_context(reward_file: Path) -> tuple[Path, str, str | None]:
    """Return ``(trial_root, trial_name, step_name)`` for a Harbor reward file.

    Harbor single-step tasks write ``<trial>/verifier/reward.json``. Native
    multi-step tasks may write ``<trial>/steps/<step>/verifier/reward.json``.
    Keep the real trial root for artifacts while making the persisted result
    name unique per step.
    """
    verifier_dir = reward_file.parent
    reward_parent = verifier_dir.parent
    if reward_parent.parent.name == "steps":
        step_name = reward_parent.name
        trial_root = reward_parent.parent.parent
        return trial_root, f"{trial_root.name}__{step_name}", step_name
    return reward_parent, reward_parent.name, None


def _reward_trajectory_path(trial_root: Path, step_name: str | None) -> Path:
    if step_name:
        step_traj = trial_root / "steps" / step_name / "agent" / "trajectory.json"
        if step_traj.exists():
            return step_traj
    root_traj = trial_root / "agent" / "trajectory.json"
    if root_traj.exists():
        return root_traj
    step_trajs = _ordered_step_trajectory_paths(trial_root)
    if step_trajs:
        return step_trajs[-1]
    return root_traj


def _ordered_step_trajectory_paths(trial_root: Path) -> list[Path]:
    steps_dir = trial_root / "steps"
    try:
        steps_metadata = steps_dir.lstat()
    except OSError:
        return []
    if stat_is_link_or_reparse(steps_metadata) or not stat.S_ISDIR(steps_metadata.st_mode):
        return []

    safe_paths: dict[str, Path] = {}
    scanned_entries = 0
    try:
        with os.scandir(steps_dir) as entries:
            for entry in entries:
                scanned_entries += 1
                if scanned_entries > _MAX_TRAJECTORY_STEP_DIRECTORIES:
                    return []
                try:
                    entry_metadata = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat_is_link_or_reparse(entry_metadata) or not stat.S_ISDIR(entry_metadata.st_mode):
                    continue
                agent_dir = Path(entry.path) / "agent"
                try:
                    agent_metadata = agent_dir.lstat()
                except OSError:
                    continue
                if stat_is_link_or_reparse(agent_metadata) or not stat.S_ISDIR(agent_metadata.st_mode):
                    continue
                trajectory = agent_dir / "trajectory.json"
                try:
                    trajectory_metadata = trajectory.lstat()
                except OSError:
                    continue
                if stat_is_link_or_reparse(trajectory_metadata) or not stat.S_ISREG(trajectory_metadata.st_mode):
                    continue
                safe_paths[entry.name] = trajectory
    except OSError:
        return []

    ordered_names: list[str] = []
    seen_names: set[str] = set()
    result = _read_json(trial_root / "result.json")
    if isinstance(result, dict):
        step_results = result.get("step_results")
        if isinstance(step_results, list):
            for step in step_results:
                if isinstance(step, dict):
                    step_name = step.get("step_name")
                    if isinstance(step_name, str) and step_name and step_name not in seen_names:
                        ordered_names.append(step_name)
                        seen_names.add(step_name)

    ordered_paths: list[Path] = []
    seen: set[Path] = set()
    for step_name in ordered_names:
        path = safe_paths.get(step_name)
        if path is not None:
            ordered_paths.append(path)
            seen.add(path)

    for path in sorted(safe_paths.values()):
        if path not in seen:
            ordered_paths.append(path)
    return ordered_paths


def _trajectory_dict_steps(trajectory: dict[str, Any]) -> list[dict[str, Any]]:
    steps = trajectory.get("steps")
    if not isinstance(steps, list):
        return []
    return [step for step in steps if isinstance(step, dict)]


def _trajectory_step_merge_identity(
    step: dict[str, Any],
    *,
    copied_context: bool = False,
) -> dict[str, Any]:
    """Return semantic step content without collector-owned identity fields."""
    identity = {
        key: value
        for key, value in step.items()
        if key not in {"is_copied_context", "step_id"} and not (copied_context and key == "metrics")
    }
    extra = identity.get("extra")
    if isinstance(extra, dict):
        identity["extra"] = {
            key: value
            for key, value in extra.items()
            if key not in {"harbor_step_name", "harbor_original_step_id"} and not (copied_context and key == "note")
        }
        if not identity["extra"]:
            identity.pop("extra")
    return identity


def _is_cumulative_trajectory_continuation(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> bool:
    """Return true only when ATIF copied-context markers prove continuation."""
    previous_steps = _trajectory_dict_steps(previous)
    current_steps = _trajectory_dict_steps(current)
    if not previous_steps or not current_steps:
        return False
    copied_prefix_length = _copied_context_prefix_length(current_steps)
    if copied_prefix_length:
        if copied_prefix_length > len(previous_steps):
            raise _TrajectoryMergeError("copied-context prefix exceeds previous trajectory")
        if copied_prefix_length == len(current_steps):
            raise _TrajectoryMergeError("copied-context continuation has no new steps")
        for previous_step, current_step in zip(
            previous_steps[-copied_prefix_length:],
            current_steps[:copied_prefix_length],
            strict=True,
        ):
            if _trajectory_step_merge_identity(previous_step, copied_context=True) != (
                _trajectory_step_merge_identity(current_step, copied_context=True)
            ):
                raise _TrajectoryMergeError("copied-context prefix does not match previous trajectory suffix")
        return True

    previous_session = previous.get("session_id")
    current_session = current.get("session_id")
    if (
        not isinstance(previous_session, str)
        or not previous_session
        or current_session != previous_session
        or previous_session == "copilot-cli"
        or len(current_steps) <= len(previous_steps)
    ):
        return False
    return all(
        _trajectory_step_merge_identity(previous_step) == _trajectory_step_merge_identity(current_step)
        for previous_step, current_step in zip(
            previous_steps,
            current_steps[: len(previous_steps)],
            strict=True,
        )
    )


def _copied_context_prefix_length(steps: list[dict[str, Any]]) -> int:
    """Return the leading copied-context count, rejecting non-prefix markers."""
    prefix_length = 0
    saw_new_step = False
    for step in steps:
        if step.get("is_copied_context") is True:
            if saw_new_step:
                raise _TrajectoryMergeError("copied-context steps must form a prefix")
            prefix_length += 1
        else:
            saw_new_step = True
    return prefix_length


class _TrajectoryMergeError(ValueError):
    """A multi-file ATIF trajectory cannot be materialized without data loss."""


@dataclass
class _TrajectoryReferenceState:
    raw_cache: dict[str, dict[str, Any]] = dataclass_field(default_factory=dict)
    materialized_cache: dict[str, dict[str, Any]] = dataclass_field(default_factory=dict)
    resolved_ids: dict[str, str] = dataclass_field(default_factory=dict)
    reference_ordinals: dict[str, int] = dataclass_field(default_factory=dict)
    generated_continuation_fingerprints: dict[str, str] = dataclass_field(default_factory=dict)
    active: set[str] = dataclass_field(default_factory=set)
    cache_count_files: set[str] = dataclass_field(default_factory=set)  # A raw final_metrics in the chain held one.
    file_count: int = 0
    total_bytes: int = 0


def _normalized_trajectory_reference(reference: Any) -> tuple[Path, str]:
    if not isinstance(reference, str) or not reference.strip() or len(reference) > 512 or "\x00" in reference:
        raise _TrajectoryMergeError("invalid trajectory reference")
    # Harbor resolves this value as an exact child path. Preserve significant
    # leading/trailing whitespace for the source lookup; normalization is only
    # for traversal checks and the cache key.
    raw = reference
    try:
        raw.encode("utf-8")
    except UnicodeError as exc:
        raise _TrajectoryMergeError("invalid trajectory reference encoding") from exc
    platform_path = PureWindowsPath(raw) if os.name == "nt" else PurePosixPath(raw)
    if platform_path.drive or platform_path.is_absolute():
        raise _TrajectoryMergeError("absolute trajectory reference")
    if "://" in raw or any(part in {"", ".", ".."} for part in platform_path.parts):
        raise _TrajectoryMergeError("unsafe trajectory reference")
    # Match Harbor's native ``agent_dir / reference`` lookup exactly.  In
    # particular, POSIX treats a backslash as a literal filename character;
    # rewriting it to ``/`` can select a different trajectory than Harbor did.
    relative = Path(raw)
    key = platform_path.as_posix().casefold() if os.name == "nt" else platform_path.as_posix()
    return relative, key


def _validate_generated_json_structure(
    value: Any,
    *,
    max_depth: int,
    max_nodes: int,
) -> None:
    """Reject trees that the bounded report loader cannot traverse."""
    nodes = 0
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            raise ValueError("JSON node count exceeds limit")
        if not isinstance(current, dict | list):
            continue
        if depth > max_depth:
            raise ValueError("JSON depth exceeds limit")
        if nodes + len(current) > max_nodes:
            raise ValueError("JSON node count exceeds limit")
        children = current.values() if isinstance(current, dict) else current
        stack.extend((child, depth + 1) for child in children)


def _validate_generated_json_value(
    value: Any,
    *,
    max_depth: int,
    max_nodes: int,
    max_bytes: int,
) -> None:
    """Validate structural, numeric, and encoded-size browser safety."""
    _validate_generated_json_structure(value, max_depth=max_depth, max_nodes=max_nodes)
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
        elif isinstance(current, bool) or current is None or isinstance(current, str):
            continue
        elif isinstance(current, int):
            if abs(current) > _MAX_JSON_SAFE_INTEGER:
                raise ValueError("browser-unsafe JSON integer")
        elif isinstance(current, float):
            if not math.isfinite(current):
                raise ValueError("non-finite JSON number")
        else:
            raise TypeError("value is not JSON serializable")
    encoded = json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError("encoded JSON exceeds limit")


_ATIF_SCHEMA_VERSION_RE = re.compile(r"ATIF-v(?P<major>\d+)\.(?P<minor>\d+)")
# Merged trajectories emit v1.7 fields such as trajectory_id and subagent refs.
_MERGED_ATIF_SCHEMA_FLOOR = (1, 7)


def _merged_atif_schema_version(*trajectories: Mapping[str, Any]) -> str:
    """Label a merged trajectory with the newest source ATIF version, never below v1.7."""
    newest = _MERGED_ATIF_SCHEMA_FLOOR
    for trajectory in trajectories:
        match = _ATIF_SCHEMA_VERSION_RE.fullmatch(str(trajectory.get("schema_version") or ""))
        if match:
            newest = max(newest, (int(match["major"]), int(match["minor"])))
    return f"ATIF-v{newest[0]}.{newest[1]}"


def _mask_atif_fields(value: Any, mask: Callable[[str], str]) -> Any:
    """Mask free text and free-form metadata while preserving ATIF's field names and literal tags."""
    from typing import Literal, get_origin

    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        fields = {}
        for name, field in type(value).model_fields.items():
            item = getattr(value, name)
            if item is None:
                continue
            masked = item if get_origin(field.annotation) is Literal else _mask_atif_fields(item, mask)
            if name != "timestamp" or masked == item:
                fields[name] = masked
        return fields
    if isinstance(value, dict):
        return {key: _mask_atif_fields(item, mask) for key, item in value.items() if mask(key) == key}
    if isinstance(value, list):
        return [_mask_atif_fields(item, mask) for item in value]
    return mask(value) if isinstance(value, str) else value


def _validated_trajectory_dict(data: Any, *, secret_values: set[str] | None = None) -> dict[str, Any]:
    try:
        # Bound traversal before deepcopy so hostile ATIF cannot amplify work
        # before validation begins.
        _validate_generated_json_structure(
            data,
            max_depth=ATIF_JSON_MAX_DEPTH,
            max_nodes=ATIF_JSON_MAX_NODES,
        )
        candidate = copy.deepcopy(data)
        if isinstance(candidate, dict):
            final_metrics = candidate.get("final_metrics")
            if isinstance(final_metrics, dict):
                for key in (
                    "total_prompt_tokens",
                    "total_completion_tokens",
                    "total_cached_tokens",
                    "total_steps",
                ):
                    value = final_metrics.get(key)
                    if key in final_metrics and (
                        not isinstance(value, int)
                        or isinstance(value, bool)
                        or value < 0
                        or value > _MAX_JSON_SAFE_INTEGER
                    ):
                        final_metrics.pop(key, None)
                cost = final_metrics.get("total_cost_usd")
                if "total_cost_usd" in final_metrics:
                    try:
                        cost_is_finite = (
                            isinstance(cost, int | float) and not isinstance(cost, bool) and math.isfinite(cost)
                        )
                    except OverflowError:
                        cost_is_finite = False
                    if not cost_is_finite:
                        final_metrics.pop("total_cost_usd", None)
                metric_extra = final_metrics.get("extra")
                if isinstance(metric_extra, dict):
                    for key, value in list(metric_extra.items()):
                        if _is_aggregate_extra_token_key(str(key)) and (
                            not isinstance(value, int)
                            or isinstance(value, bool)
                            or value < 0
                            or value > _MAX_JSON_SAFE_INTEGER
                        ):
                            metric_extra.pop(key, None)
            steps = candidate.get("steps")
            if isinstance(steps, list):
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    llm_call_count = step.get("llm_call_count")
                    if "llm_call_count" in step and (
                        not isinstance(llm_call_count, int)
                        or isinstance(llm_call_count, bool)
                        or llm_call_count < 0
                        or llm_call_count > _MAX_JSON_SAFE_INTEGER
                    ):
                        step.pop("llm_call_count", None)
                    step_metrics = step.get("metrics")
                    if not isinstance(step_metrics, dict):
                        continue
                    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                        value = step_metrics.get(key)
                        if key in step_metrics and (
                            not isinstance(value, int)
                            or isinstance(value, bool)
                            or value < 0
                            or value > _MAX_JSON_SAFE_INTEGER
                        ):
                            step_metrics.pop(key, None)
                    cost = step_metrics.get("cost_usd")
                    if "cost_usd" in step_metrics:
                        try:
                            cost_is_finite = (
                                isinstance(cost, int | float) and not isinstance(cost, bool) and math.isfinite(cost)
                            )
                        except OverflowError:
                            cost_is_finite = False
                        if not cost_is_finite:
                            step_metrics.pop("cost_usd", None)
                    step_extra = step_metrics.get("extra")
                    if isinstance(step_extra, dict):
                        for key, value in list(step_extra.items()):
                            if _is_aggregate_extra_token_key(str(key)) and (
                                not isinstance(value, int)
                                or isinstance(value, bool)
                                or value < 0
                                or value > _MAX_JSON_SAFE_INTEGER
                            ):
                                step_extra.pop(key, None)
        _validate_generated_json_value(
            candidate,
            max_depth=ATIF_JSON_MAX_DEPTH,
            max_nodes=ATIF_JSON_MAX_NODES,
            max_bytes=GENERATED_JSON_MAX_BYTES,
        )
        from harbor.models.trajectories import Trajectory

        trajectory = Trajectory.model_validate(candidate)
        if secret_values:
            trajectory = Trajectory.model_validate(
                _mask_atif_fields(trajectory, lambda text: _mask_exact_text(text, secret_values))
            )
        validated = trajectory.to_json_dict()
        _validate_generated_json_value(
            validated,
            max_depth=ATIF_JSON_MAX_DEPTH,
            max_nodes=ATIF_JSON_MAX_NODES,
            max_bytes=GENERATED_JSON_MAX_BYTES,
        )
        return validated
    except (TypeError, ValueError, RecursionError, UnicodeError, MemoryError) as exc:
        raise _TrajectoryMergeError("invalid ATIF trajectory") from exc


def _trajectory_reference_cache_key(agent_dir: Path, reference_key: str) -> str:
    return f"{agent_dir.absolute()}\0{reference_key}"


def _read_referenced_trajectory(
    agent_dir: Path,
    reference: Any,
    state: _TrajectoryReferenceState,
    *,
    count_against_reference_budget: bool,
) -> tuple[dict[str, Any], str]:
    relative, key = _normalized_trajectory_reference(reference)
    cache_key = _trajectory_reference_cache_key(agent_dir, key)
    if cached := state.raw_cache.get(cache_key):
        return copy.deepcopy(cached), key
    if count_against_reference_budget and state.file_count >= _MAX_TRAJECTORY_REFERENCE_FILES:
        raise _TrajectoryMergeError("trajectory reference count exceeded")
    try:
        with SecureRoot(agent_dir) as secure_root:
            raw, _metadata = secure_root.read_bytes(relative, DEFAULT_DIAGNOSTIC_ARTIFACT_MAX_BYTES)
    except (OSError, SecurePathError) as exc:
        raise _TrajectoryMergeError("unreadable trajectory reference") from exc
    if count_against_reference_budget:
        state.file_count += 1
    state.total_bytes += len(raw)
    if state.total_bytes > _MAX_TRAJECTORY_REFERENCE_TOTAL_BYTES:
        raise _TrajectoryMergeError("trajectory reference bytes exceeded")
    try:
        data = json.loads(raw)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise _TrajectoryMergeError("invalid trajectory JSON") from exc
    if isinstance(data, dict):
        final_metrics, steps = data.get("final_metrics"), data.get("steps")
        # Harbor's OpenCode writes a per-call cached_tokens only above 0, so even an invalid one shows a count.
        if (isinstance(final_metrics, dict) and "total_cached_tokens" in final_metrics) or (
            isinstance(steps, list)
            and any(
                isinstance(step, dict) and isinstance(step.get("metrics"), dict) and "cached_tokens" in step["metrics"]
                for step in steps
            )
        ):
            state.cache_count_files.add(cache_key)
    validated = _validated_trajectory_dict(data)
    state.raw_cache[cache_key] = validated
    return copy.deepcopy(validated), key


def _agent_identity(agent: Any) -> dict[str, Any] | None:
    if not isinstance(agent, dict):
        return None
    return {key: agent.get(key) for key in ("name", "version", "model_name", "tool_definitions")}


def _combined_notes(*values: Any) -> str | None:
    notes: list[str] = []
    for value in values:
        if isinstance(value, str) and value and value not in notes:
            notes.append(value)
    return "\n\n".join(notes) or None


def _canonical_trajectory_sha256(trajectory: dict[str, Any]) -> str:
    redacted = _redacted_trajectory_data(trajectory)
    if redacted is None:
        raise _TrajectoryMergeError("trajectory identity cannot be safely canonicalized")
    canonical = json.dumps(
        redacted,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _raw_trajectory_sha256(trajectory: dict[str, Any]) -> str:
    try:
        canonical = json.dumps(
            trajectory,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError, RecursionError, UnicodeError) as exc:
        raise _TrajectoryMergeError("trajectory fingerprint cannot be safely canonicalized") from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_trusted_materialized_cumulative_continuation(
    previous: dict[str, Any],
    current: dict[str, Any],
    *,
    state: _TrajectoryReferenceState,
) -> bool:
    """Recognize native resume across collector-built explicit continuation chains."""
    if _is_cumulative_trajectory_continuation(previous, current):
        return True
    for trajectory in (previous, current):
        trajectory_id = trajectory.get("trajectory_id")
        if not isinstance(trajectory_id, str) or not trajectory_id:
            return False
        if state.generated_continuation_fingerprints.get(trajectory_id) != _raw_trajectory_sha256(trajectory):
            return False
    previous_steps = _trajectory_dict_steps(previous)
    current_steps = _trajectory_dict_steps(current)
    if not previous_steps or len(current_steps) <= len(previous_steps):
        return False
    return all(
        _trajectory_step_merge_identity(previous_step) == _trajectory_step_merge_identity(current_step)
        for previous_step, current_step in zip(
            previous_steps,
            current_steps[: len(previous_steps)],
            strict=True,
        )
    )


def _synthetic_trajectory_content_sha256(trajectory: dict[str, Any]) -> str:
    """Hash redacted semantic content without source identifiers or references."""
    redacted = _redacted_trajectory_data(trajectory)
    if redacted is None:
        raise _TrajectoryMergeError("trajectory identity cannot be safely canonicalized")
    redacted.pop("continued_trajectory_ref", None)
    redacted.pop("session_id", None)
    redacted.pop("trajectory_id", None)
    root_extra = redacted.get("extra")
    if isinstance(root_extra, dict):
        for key in ("harbor_continuation", "harbor_multi_step", "harbor_parent_scope"):
            root_extra.pop(key, None)
    canonical = json.dumps(
        redacted,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _merged_embedded_subagents(*collections: Any) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    identities: dict[str, str] = {}
    for collection in collections:
        if collection is None:
            continue
        if not isinstance(collection, list):
            raise _TrajectoryMergeError("invalid embedded subagent collection")
        for item in collection:
            validated = _validated_trajectory_dict(item)
            trajectory_id = validated.get("trajectory_id")
            if not isinstance(trajectory_id, str) or not trajectory_id:
                raise _TrajectoryMergeError("embedded subagent lacks trajectory_id")
            canonical = json.dumps(validated, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            previous = identities.get(trajectory_id)
            if previous is not None and previous != canonical:
                raise _TrajectoryMergeError("conflicting embedded subagent trajectory_id")
            if previous is None:
                identities[trajectory_id] = canonical
                merged.append(validated)
    return merged


def _remap_parent_subagent_scope(
    trajectory: dict[str, Any],
    *,
    namespace: str,
) -> dict[str, Any]:
    """Give one parent's embedded IDs a deterministic combined-parent scope."""
    scoped = copy.deepcopy(trajectory)
    embedded = _merged_embedded_subagents(scoped.get("subagent_trajectories"))
    if not embedded:
        return scoped

    aliases: dict[str, str] = {}
    remapped: list[dict[str, Any]] = []
    for child_index, child in enumerate(embedded):
        original_id = str(child["trajectory_id"])
        identity = {
            "namespace": namespace,
            "child_index": child_index,
            "content_sha256": _synthetic_trajectory_content_sha256(child),
        }
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:20]
        scoped_id = f"skillevaluator-scoped-subagent-{digest}"
        aliases[original_id] = scoped_id
        child_extra = child.get("extra")
        if not isinstance(child_extra, dict):
            child_extra = {}
        prior_scope = copy.deepcopy(child_extra.get("harbor_parent_scope"))
        scope_provenance: dict[str, Any] = {
            "original_trajectory_id": redact_sensitive_text(original_id),
            "parent_scope": namespace,
        }
        if prior_scope is not None:
            scope_provenance["prior_scope"] = prior_scope
        child_extra["harbor_parent_scope"] = scope_provenance
        child["extra"] = child_extra
        child["trajectory_id"] = scoped_id
        remapped.append(_validated_trajectory_dict(child))

    for step in _trajectory_dict_steps(scoped):
        observation = step.get("observation")
        if not isinstance(observation, dict):
            continue
        results = observation.get("results")
        if not isinstance(results, list):
            continue
        for result in results:
            if not isinstance(result, dict):
                continue
            refs = result.get("subagent_trajectory_ref")
            if not isinstance(refs, list):
                continue
            for ref in refs:
                if not isinstance(ref, dict):
                    continue
                trajectory_id = ref.get("trajectory_id")
                if isinstance(trajectory_id, str) and trajectory_id in aliases:
                    ref["trajectory_id"] = aliases[trajectory_id]
    scoped["subagent_trajectories"] = remapped
    return _validated_trajectory_dict(scoped)


def _continuation_source_provenance(
    trajectory: dict[str, Any],
    *,
    trusted_continuation_fingerprints: dict[str, str],
) -> tuple[
    int,
    list[str],
    list[str],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[str],
]:
    extra = trajectory.get("extra")
    continuation = extra.get("harbor_continuation") if isinstance(extra, dict) else None
    trajectory_id = trajectory.get("trajectory_id")
    trusted_fingerprint = (
        trusted_continuation_fingerprints.get(trajectory_id) if isinstance(trajectory_id, str) else None
    )
    if (
        trusted_fingerprint is not None
        and trusted_fingerprint == _raw_trajectory_sha256(trajectory)
        and isinstance(continuation, dict)
    ):
        count = continuation.get("segment_count")
        sessions = continuation.get("source_session_ids")
        trajectory_ids = continuation.get("source_trajectory_ids")
        root_extras = continuation.get("source_root_extra")
        agent_extras = continuation.get("source_agent_extra")
        final_metrics_extras = continuation.get("source_final_metrics_extra")
        schema_versions = continuation.get("source_schema_versions")
        if (
            isinstance(count, int)
            and not isinstance(count, bool)
            and count >= 1
            and isinstance(sessions, list)
            and all(isinstance(value, str) and value for value in sessions)
            and isinstance(trajectory_ids, list)
            and all(isinstance(value, str) and value for value in trajectory_ids)
            and isinstance(root_extras, list)
            and all(isinstance(value, dict) for value in root_extras)
            and isinstance(agent_extras, list)
            and all(isinstance(value, dict) for value in agent_extras)
            and isinstance(final_metrics_extras, list)
            and all(isinstance(value, dict) for value in final_metrics_extras)
            and isinstance(schema_versions, list)
            and all(isinstance(value, str) and value for value in schema_versions)
        ):
            return (
                count,
                list(sessions),
                list(trajectory_ids),
                copy.deepcopy(root_extras),
                copy.deepcopy(agent_extras),
                copy.deepcopy(final_metrics_extras),
                list(schema_versions),
            )
    session_id = trajectory.get("session_id")
    agent = trajectory.get("agent")
    agent_extra = agent.get("extra") if isinstance(agent, dict) else None
    final_metrics = trajectory.get("final_metrics")
    final_metrics_extra = final_metrics.get("extra") if isinstance(final_metrics, dict) else None
    schema_version = trajectory.get("schema_version")
    return (
        1,
        [session_id] if isinstance(session_id, str) and session_id else [],
        [trajectory_id] if isinstance(trajectory_id, str) and trajectory_id else [],
        [copy.deepcopy(extra)] if isinstance(extra, dict) else [],
        [copy.deepcopy(agent_extra)] if isinstance(agent_extra, dict) else [],
        [copy.deepcopy(final_metrics_extra)] if isinstance(final_metrics_extra, dict) else [],
        [schema_version] if isinstance(schema_version, str) and schema_version else [],
    )


def _combine_continuation_trajectories(
    base: dict[str, Any],
    continuation: dict[str, Any],
    *,
    state: _TrajectoryReferenceState,
) -> dict[str, Any]:
    if _agent_identity(base.get("agent")) != _agent_identity(continuation.get("agent")):
        raise _TrajectoryMergeError("continuation agent mismatch")
    base_steps = _trajectory_dict_steps(base)
    continuation_steps = _trajectory_dict_steps(continuation)
    copied_prefix_length = _copied_context_prefix_length(continuation_steps)
    if copied_prefix_length:
        appended_steps = continuation_steps[copied_prefix_length:]
    else:
        appended_steps = continuation_steps

    base_namespace = "continuation-base"
    continuation_namespace = "continuation-next"
    scoped_base = _remap_parent_subagent_scope(base, namespace=base_namespace)
    scoped_continuation = _remap_parent_subagent_scope(
        continuation,
        namespace=continuation_namespace,
    )
    base_steps = _trajectory_dict_steps(scoped_base)
    continuation_steps = _trajectory_dict_steps(scoped_continuation)
    if copied_prefix_length:
        appended_steps = continuation_steps[copied_prefix_length:]
    else:
        appended_steps = continuation_steps

    combined = copy.deepcopy(scoped_base)
    combined["schema_version"] = _merged_atif_schema_version(base, continuation)
    combined["agent"] = copy.deepcopy(scoped_continuation["agent"])
    combined["steps"] = [copy.deepcopy(step) for step in (*base_steps, *appended_steps)]
    for index, step in enumerate(combined["steps"], start=1):
        step["step_id"] = index
    sessions = [value for value in (base.get("session_id"), continuation.get("session_id")) if value]
    if sessions and len(set(sessions)) == 1:
        combined["session_id"] = sessions[0]
    else:
        combined.pop("session_id", None)
    if "final_metrics" in continuation:
        combined["final_metrics"] = copy.deepcopy(continuation["final_metrics"])
        if isinstance(combined["final_metrics"], dict):
            combined["final_metrics"]["total_steps"] = len(combined["steps"])
    else:
        combined.pop("final_metrics", None)
    notes = _combined_notes(base.get("notes"), continuation.get("notes"))
    if notes:
        combined["notes"] = notes
    else:
        combined.pop("notes", None)
    subagents = _merged_embedded_subagents(
        scoped_base.get("subagent_trajectories"),
        scoped_continuation.get("subagent_trajectories"),
    )
    if subagents:
        combined["subagent_trajectories"] = subagents
    else:
        combined.pop("subagent_trajectories", None)
    combined.pop("continued_trajectory_ref", None)
    (
        base_count,
        base_sessions,
        base_trajectory_ids,
        base_root_extras,
        base_agent_extras,
        base_final_metrics_extras,
        base_schema_versions,
    ) = _continuation_source_provenance(
        base,
        trusted_continuation_fingerprints=state.generated_continuation_fingerprints,
    )
    (
        continuation_count,
        continuation_sessions,
        continuation_trajectory_ids,
        continuation_root_extras,
        continuation_agent_extras,
        continuation_final_metrics_extras,
        continuation_schema_versions,
    ) = _continuation_source_provenance(
        continuation,
        trusted_continuation_fingerprints=state.generated_continuation_fingerprints,
    )
    continuation_identity = {
        "base_sha256": _canonical_trajectory_sha256(base),
        "continuation_sha256": _canonical_trajectory_sha256(continuation),
    }
    continuation_digest = hashlib.sha256(
        json.dumps(continuation_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    combined["trajectory_id"] = f"skillevaluator-continuation-{continuation_digest}"
    combined["extra"] = {
        "harbor_continuation": {
            "segment_count": base_count + continuation_count,
            "source_session_ids": [*base_sessions, *continuation_sessions],
            "source_trajectory_ids": [*base_trajectory_ids, *continuation_trajectory_ids],
            "source_root_extra": [*base_root_extras, *continuation_root_extras],
            "source_agent_extra": [*base_agent_extras, *continuation_agent_extras],
            "source_final_metrics_extra": [
                *base_final_metrics_extras,
                *continuation_final_metrics_extras,
            ],
            "source_schema_versions": [*base_schema_versions, *continuation_schema_versions],
        }
    }
    return _validated_trajectory_dict(combined)


def _mint_embedded_trajectory_id(
    reference_key: str,
    trajectory: dict[str, Any],
    *,
    reference_ordinal: int,
) -> str:
    identity = {
        "reference": redact_sensitive_text(reference_key),
        "reference_ordinal": reference_ordinal,
        "content_sha256": _canonical_trajectory_sha256(trajectory),
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()[:20]
    return f"skillevaluator-subagent-{digest}"


def _materialized_trajectory_source_ids(
    trajectory: dict[str, Any],
    *,
    state: _TrajectoryReferenceState,
) -> set[str]:
    values = {str(trajectory_id)} if (trajectory_id := trajectory.get("trajectory_id")) else set()
    trusted_fingerprint = state.generated_continuation_fingerprints.get(str(trajectory_id))
    if trusted_fingerprint != _raw_trajectory_sha256(trajectory):
        return values
    extra = trajectory.get("extra")
    continuation = extra.get("harbor_continuation") if isinstance(extra, dict) else None
    source_ids = continuation.get("source_trajectory_ids") if isinstance(continuation, dict) else None
    if isinstance(source_ids, list):
        values.update(str(value) for value in source_ids if isinstance(value, str) and value)
    return values


def _materialize_embedded_trajectory(
    trajectory: dict[str, Any],
    *,
    agent_dir: Path,
    state: _TrajectoryReferenceState,
    depth: int,
) -> dict[str, Any]:
    if depth > _MAX_TRAJECTORY_REFERENCE_DEPTH:
        raise _TrajectoryMergeError("trajectory reference depth exceeded")
    materialized = copy.deepcopy(trajectory)
    continued_ref = materialized.pop("continued_trajectory_ref", None)
    combined_continuation = False
    if continued_ref:
        continuation, _continuation_key = _materialize_trajectory_file(
            agent_dir,
            continued_ref,
            state=state,
            depth=depth + 1,
        )
        materialized = _combine_continuation_trajectories(materialized, continuation, state=state)
        combined_continuation = True
    materialized = _resolve_subagent_trajectory_refs(
        materialized,
        agent_dir=agent_dir,
        state=state,
        depth=depth + 1,
    )
    if combined_continuation:
        state.generated_continuation_fingerprints[materialized["trajectory_id"]] = _raw_trajectory_sha256(materialized)
    return materialized


def _resolve_subagent_trajectory_refs(
    trajectory: dict[str, Any],
    *,
    agent_dir: Path,
    state: _TrajectoryReferenceState,
    depth: int,
) -> dict[str, Any]:
    if depth > _MAX_TRAJECTORY_REFERENCE_DEPTH:
        raise _TrajectoryMergeError("trajectory reference depth exceeded")
    source_embedded = _merged_embedded_subagents(trajectory.get("subagent_trajectories"))
    embedded: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    materialized_sources: list[tuple[int, str, dict[str, Any]]] = []
    for source_index, source in enumerate(source_embedded):
        source_id = str(source["trajectory_id"])
        materialized = _materialize_embedded_trajectory(
            source,
            agent_dir=agent_dir,
            state=state,
            depth=depth,
        )
        materialized_id = materialized.get("trajectory_id")
        if not isinstance(materialized_id, str) or not materialized_id:
            raise _TrajectoryMergeError("materialized embedded subagent lacks trajectory_id")
        if state.generated_continuation_fingerprints.get(materialized_id) == _raw_trajectory_sha256(materialized):
            identity = {
                "embedded_ordinal": source_index,
                "content_sha256": _canonical_trajectory_sha256(materialized),
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            ).hexdigest()[:20]
            materialized_id = f"skillevaluator-embedded-continuation-{digest}"
            materialized["trajectory_id"] = materialized_id
            materialized = _validated_trajectory_dict(materialized)
            state.generated_continuation_fingerprints[materialized_id] = _raw_trajectory_sha256(materialized)
        materialized_sources.append((source_index, source_id, materialized))

    redacted_id_counts: dict[str, int] = {}
    for _source_index, _source_id, materialized in materialized_sources:
        safe_id = redact_sensitive_text(str(materialized["trajectory_id"]))
        redacted_id_counts[safe_id] = redacted_id_counts.get(safe_id, 0) + 1

    for source_index, source_id, materialized in materialized_sources:
        materialized_id = str(materialized["trajectory_id"])
        safe_id = redact_sensitive_text(materialized_id)
        if redacted_id_counts[safe_id] > 1:
            was_generated_continuation = state.generated_continuation_fingerprints.get(
                materialized_id
            ) == _raw_trajectory_sha256(materialized)
            identity = {
                "embedded_ordinal": source_index,
                "content_sha256": _synthetic_trajectory_content_sha256(materialized),
            }
            digest = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            ).hexdigest()[:20]
            materialized_id = f"skillevaluator-redacted-subagent-{digest}"
            materialized["trajectory_id"] = materialized_id
            materialized = _validated_trajectory_dict(materialized)
            if was_generated_continuation:
                state.generated_continuation_fingerprints[materialized_id] = _raw_trajectory_sha256(materialized)
        aliases[source_id] = materialized_id
        existing = by_id.get(materialized_id)
        if existing is not None and existing != materialized:
            raise _TrajectoryMergeError("conflicting embedded subagent trajectory_id")
        if existing is None:
            by_id[materialized_id] = materialized
            embedded.append(materialized)

    refs_to_resolve: list[dict[str, Any]] = []
    for step in _trajectory_dict_steps(trajectory):
        observation = step.get("observation")
        if not isinstance(observation, dict):
            continue
        results = observation.get("results")
        if not isinstance(results, list):
            raise _TrajectoryMergeError("invalid trajectory observation results")
        for result in results:
            if not isinstance(result, dict):
                raise _TrajectoryMergeError("invalid trajectory observation result")
            refs = result.get("subagent_trajectory_ref")
            if refs is None:
                continue
            if not isinstance(refs, list):
                raise _TrajectoryMergeError("invalid subagent trajectory references")
            for ref in refs:
                if not isinstance(ref, dict):
                    raise _TrajectoryMergeError("invalid subagent trajectory reference")
                refs_to_resolve.append(ref)

    explicit_path_ids: dict[str, str] = {}
    for ref in refs_to_resolve:
        trajectory_path = ref.get("trajectory_path")
        trajectory_id = ref.get("trajectory_id")
        if not trajectory_path or not isinstance(trajectory_id, str):
            continue
        _relative, reference_key = _normalized_trajectory_reference(trajectory_path)
        reference_cache_key = _trajectory_reference_cache_key(agent_dir, reference_key)
        proposed_id = aliases.get(trajectory_id, trajectory_id)
        prior = explicit_path_ids.get(reference_cache_key)
        if prior is not None and prior != proposed_id:
            raise _TrajectoryMergeError("conflicting trajectory_id aliases for referenced file")
        explicit_path_ids[reference_cache_key] = proposed_id

    for ref in refs_to_resolve:
        trajectory_path = ref.get("trajectory_path")
        trajectory_id = ref.get("trajectory_id")
        embedded_id = aliases.get(trajectory_id, trajectory_id) if isinstance(trajectory_id, str) else None
        if embedded_id in by_id:
            # ATIF allows both keys and recommends preferring an available
            # embedded document over an external sidecar. Remember the path
            # alias so a later path-only reference resolves to this same ID.
            if trajectory_path:
                _relative, reference_key = _normalized_trajectory_reference(trajectory_path)
                reference_cache_key = _trajectory_reference_cache_key(agent_dir, reference_key)
                prior_resolved_id = state.resolved_ids.get(reference_cache_key)
                if prior_resolved_id not in (None, embedded_id):
                    raise _TrajectoryMergeError("conflicting trajectory_id aliases for referenced file")
                state.resolved_ids[reference_cache_key] = embedded_id
            ref["trajectory_id"] = embedded_id
            ref.pop("trajectory_path", None)
        elif trajectory_path:
            _relative, reference_key = _normalized_trajectory_reference(trajectory_path)
            reference_cache_key = _trajectory_reference_cache_key(agent_dir, reference_key)
            remembered_id = state.resolved_ids.get(reference_cache_key)
            candidate_id = remembered_id or explicit_path_ids.get(reference_cache_key)
            if candidate_id is not None and candidate_id in by_id:
                proposed_id = embedded_id or explicit_path_ids.get(reference_cache_key)
                if proposed_id not in (None, candidate_id):
                    raise _TrajectoryMergeError("conflicting trajectory_id aliases for referenced file")
                state.resolved_ids[reference_cache_key] = candidate_id
                ref["trajectory_id"] = candidate_id
                ref.pop("trajectory_path", None)
                continue
            external, reference_key = _materialize_trajectory_file(
                agent_dir,
                trajectory_path,
                state=state,
                depth=depth + 1,
            )
            external_id = external.get("trajectory_id")
            generated_external_id = bool(
                isinstance(external_id, str)
                and state.generated_continuation_fingerprints.get(external_id) == _raw_trajectory_sha256(external)
            )
            if (
                trajectory_id
                and external_id
                and not generated_external_id
                and trajectory_id not in _materialized_trajectory_source_ids(external, state=state)
            ):
                raise _TrajectoryMergeError("subagent trajectory_id does not match referenced file")
            reference_cache_key = _trajectory_reference_cache_key(agent_dir, reference_key)
            prior_resolved_id = state.resolved_ids.get(reference_cache_key)
            proposed_id = (
                trajectory_id
                or explicit_path_ids.get(reference_cache_key)
                or (None if generated_external_id else external_id)
            )
            if prior_resolved_id is not None and proposed_id not in (None, prior_resolved_id):
                raise _TrajectoryMergeError("conflicting trajectory_id aliases for referenced file")
            reference_ordinal = state.reference_ordinals.setdefault(
                reference_cache_key,
                len(state.reference_ordinals),
            )
            resolved_id = (
                prior_resolved_id
                or proposed_id
                or _mint_embedded_trajectory_id(
                    reference_key,
                    external,
                    reference_ordinal=reference_ordinal,
                )
            )
            state.resolved_ids[reference_cache_key] = resolved_id
            external["trajectory_id"] = resolved_id
            external = _validated_trajectory_dict(external)
            if generated_external_id:
                state.generated_continuation_fingerprints[resolved_id] = _raw_trajectory_sha256(external)
            existing = by_id.get(resolved_id)
            if existing is not None and existing != external:
                raise _TrajectoryMergeError("conflicting referenced subagent trajectory_id")
            if existing is None:
                by_id[resolved_id] = external
                embedded.append(external)
            ref["trajectory_id"] = resolved_id
            ref.pop("trajectory_path", None)
        else:
            raise _TrajectoryMergeError("unresolved embedded subagent trajectory_id")
    if embedded:
        trajectory["subagent_trajectories"] = embedded
    else:
        trajectory.pop("subagent_trajectories", None)
    return _validated_trajectory_dict(trajectory)


def _materialize_trajectory_file(
    agent_dir: Path,
    reference: Any,
    *,
    state: _TrajectoryReferenceState | None = None,
    depth: int = 0,
    count_against_reference_budget: bool = True,
) -> tuple[dict[str, Any], str]:
    if depth > _MAX_TRAJECTORY_REFERENCE_DEPTH:
        raise _TrajectoryMergeError("trajectory reference depth exceeded")
    state = state or _TrajectoryReferenceState()
    _relative, key = _normalized_trajectory_reference(reference)
    cache_key = _trajectory_reference_cache_key(agent_dir, key)
    if cached := state.materialized_cache.get(cache_key):
        return copy.deepcopy(cached), key
    if cache_key in state.active:
        raise _TrajectoryMergeError("trajectory reference cycle")
    state.active.add(cache_key)
    try:
        trajectory, _key = _read_referenced_trajectory(
            agent_dir,
            reference,
            state,
            count_against_reference_budget=count_against_reference_budget,
        )
        continued_ref = trajectory.pop("continued_trajectory_ref", None)
        combined_continuation = False
        if continued_ref:
            continuation, _continuation_key = _materialize_trajectory_file(
                agent_dir,
                continued_ref,
                state=state,
                depth=depth + 1,
            )
            trajectory = _combine_continuation_trajectories(trajectory, continuation, state=state)
            combined_continuation = True
            # A count in any file of the chain means a left-out final count is not zero: the total cannot drop.
            if _trajectory_reference_cache_key(agent_dir, _continuation_key) in state.cache_count_files:
                state.cache_count_files.add(cache_key)
        trajectory = _resolve_subagent_trajectory_refs(
            trajectory,
            agent_dir=agent_dir,
            state=state,
            depth=depth,
        )
        if combined_continuation:
            state.generated_continuation_fingerprints[trajectory["trajectory_id"]] = _raw_trajectory_sha256(trajectory)
        state.materialized_cache[cache_key] = trajectory
        return copy.deepcopy(trajectory), key
    finally:
        state.active.discard(cache_key)


def _trial_resumes_step_trajectories(trial_root: Path) -> bool:
    """Read Harbor 0.22's serialized agent resume flag without coercion."""
    result = _read_json(trial_root / "result.json")
    if not isinstance(result, dict):
        return False
    config = result.get("config")
    if not isinstance(config, dict):
        return False
    agent = config.get("agent")
    return isinstance(agent, dict) and agent.get("resume_trajectory") is True


def _valid_step_result_names(value: Any, *, max_count: int | None = None) -> list[str] | None:
    """Return structurally authoritative Harbor step names, or ``None``."""
    if not isinstance(value, list) or not value or (max_count is not None and len(value) > max_count):
        return None
    names: list[str] = []
    seen_names: set[str] = set()
    for step in value:
        if not isinstance(step, dict):
            return None
        step_name = step.get("step_name")
        if not isinstance(step_name, str) or not step_name.strip() or step_name in seen_names:
            return None
        names.append(step_name)
        seen_names.add(step_name)
    return names


def _is_serialized_harbor_trial_result(result: dict[str, Any]) -> bool:
    """Recognize Harbor's complete TrialResult envelope, not legacy fragments."""
    config = result.get("config")
    return (
        isinstance(result.get("trial_uri"), str)
        and isinstance(result.get("task_checksum"), str)
        and isinstance(result.get("agent_info"), dict)
        and isinstance(config, dict)
        and isinstance(config.get("task"), dict)
    )


def _expected_step_trajectory_names(trial_root: Path) -> list[str] | None:
    result = _read_json(trial_root / "result.json")
    if not isinstance(result, dict):
        return None
    return _valid_step_result_names(
        result.get("step_results"),
        max_count=_MAX_TRAJECTORY_STEP_DIRECTORIES,
    )


def _merged_step_trajectory(trial_root: Path) -> dict[str, Any] | None:
    """Merge a complete Harbor multi-step ATIF set or fail closed."""
    try:
        (trial_root / "agent" / "trajectory.json").lstat()
    except FileNotFoundError:
        pass
    except OSError:
        return None
    else:
        # Root and native step trajectories are contradictory authorities.
        return None
    expected_names = _expected_step_trajectory_names(trial_root)
    paths = _ordered_step_trajectory_paths(trial_root)
    discovered_names = [path.parent.parent.name for path in paths]
    if expected_names is None or discovered_names != expected_names:
        return None

    try:
        trajectories: list[tuple[str, dict[str, Any]]] = []
        raw_cache_counts: list[bool] = []
        reference_state = _TrajectoryReferenceState()
        for step_name, path in zip(expected_names, paths, strict=True):
            trajectory, reference_key = _materialize_trajectory_file(
                path.parent,
                path.name,
                state=reference_state,
                count_against_reference_budget=False,
            )
            # Validation drops a cache count only when it is invalid, so a raw count means it was not left out.
            raw_cache_counts.append(
                _trajectory_reference_cache_key(path.parent, reference_key) in reference_state.cache_count_files
            )
            trajectories.append((step_name, trajectory))
        if not trajectories:
            return None

        agent_identity = _agent_identity(trajectories[0][1].get("agent"))
        if agent_identity is None or any(
            _agent_identity(trajectory.get("agent")) != agent_identity for _, trajectory in trajectories[1:]
        ):
            raise _TrajectoryMergeError("multi-step agent mismatch")

        merged_steps: list[dict[str, Any]] = []
        scoped_trajectories: list[tuple[str, dict[str, Any]]] = []
        resume_trajectory = _trial_resumes_step_trajectories(trial_root)
        continuation_flags: list[bool] = []
        previous_trajectory: dict[str, Any] | None = None
        for source_index, (step_name, trajectory) in enumerate(trajectories):
            is_continuation = bool(
                resume_trajectory
                and previous_trajectory is not None
                and _is_trusted_materialized_cumulative_continuation(
                    previous_trajectory,
                    trajectory,
                    state=reference_state,
                )
            )
            continuation_flags.append(is_continuation)
            scoped_trajectory = _remap_parent_subagent_scope(
                trajectory,
                namespace=f"harbor-step:{source_index}",
            )
            scoped_trajectories.append((step_name, scoped_trajectory))
            steps = _trajectory_dict_steps(scoped_trajectory)
            if is_continuation:
                copied_prefix_length = _copied_context_prefix_length(steps)
                previous_length = len(_trajectory_dict_steps(previous_trajectory)) if previous_trajectory else 0
                steps = steps[copied_prefix_length or previous_length :]
            for step in steps:
                merged_step = copy.deepcopy(step)
                original_step_id = merged_step.get("step_id")
                merged_step["step_id"] = len(merged_steps) + 1
                extra = merged_step.get("extra")
                if not isinstance(extra, dict):
                    extra = {}
                extra["harbor_step_name"] = step_name
                if original_step_id not in (None, ""):
                    extra["harbor_original_step_id"] = original_step_id
                else:
                    extra.pop("harbor_original_step_id", None)
                merged_step["extra"] = extra
                merged_steps.append(merged_step)
            previous_trajectory = trajectory
        if not merged_steps:
            raise _TrajectoryMergeError("empty merged trajectory")

        source_provenance = [
            {
                "step_name": step_name,
                "schema_version": trajectory.get("schema_version"),
                "session_id": trajectory.get("session_id"),
                "trajectory_id": trajectory.get("trajectory_id"),
                "root_extra": copy.deepcopy(trajectory.get("extra")),
                "agent_extra": copy.deepcopy(
                    agent.get("extra") if isinstance((agent := trajectory.get("agent")), dict) else None
                ),
                "final_metrics_extra": copy.deepcopy(
                    final_metrics.get("extra")
                    if isinstance((final_metrics := trajectory.get("final_metrics")), dict)
                    else None
                ),
            }
            for step_name, trajectory in trajectories
        ]
        source_identity = [
            {
                "source_index": source_index,
                "step_name": redact_sensitive_text(step_name),
                "is_continuation": continuation_flags[source_index],
                "content_sha256": _canonical_trajectory_sha256(trajectory),
            }
            for source_index, (step_name, trajectory) in enumerate(trajectories)
        ]
        digest = hashlib.sha256(
            json.dumps(source_identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()[:20]
        merged: dict[str, Any] = {
            "schema_version": _merged_atif_schema_version(*(trajectory for _, trajectory in trajectories)),
            "session_id": f"skillevaluator-multistep-{digest}",
            "trajectory_id": f"skillevaluator-multistep-{digest}",
            "agent": copy.deepcopy(trajectories[-1][1]["agent"]),
            "steps": merged_steps,
            "final_metrics": _merge_trajectory_final_metrics(
                [trajectory for _, trajectory in trajectories],
                continuation_flags=continuation_flags,
                total_steps=len(merged_steps),
                raw_cache_counts=raw_cache_counts,
            ),
            "extra": {
                "harbor_multi_step": {
                    "step_count": len(expected_names),
                    "step_names": expected_names,
                    "source_trajectories": source_provenance,
                }
            },
        }
        notes = _combined_notes(
            *(
                f"[{step_name}] {note}"
                for step_name, trajectory in trajectories
                if isinstance((note := trajectory.get("notes")), str) and note
            )
        )
        if notes:
            merged["notes"] = notes
        subagents = _merged_embedded_subagents(
            *(trajectory.get("subagent_trajectories") for _, trajectory in scoped_trajectories)
        )
        if subagents:
            merged["subagent_trajectories"] = subagents
        return _validated_trajectory_dict(merged)
    except (OSError, SecurePathError, _TrajectoryMergeError, RecursionError):
        logger.debug("Harbor multi-step trajectory could not be materialized", exc_info=True)
        return None


def _merge_trajectory_final_metrics(
    trajectories: list[dict[str, Any]],
    *,
    continuation_flags: list[bool],
    total_steps: int,
    raw_cache_counts: list[bool] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for key in (
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_cached_tokens",
        "total_cost_usd",
    ):
        value = _sum_trajectory_metric_segments(
            trajectories,
            continuation_flags=continuation_flags,
            key=key,
            raw_cache_counts=raw_cache_counts,
        )
        if value is not None:
            metrics[key] = value

    metrics["total_steps"] = total_steps
    terminal_final_metrics = trajectories[-1].get("final_metrics") if trajectories else None
    last_final_metrics = terminal_final_metrics if isinstance(terminal_final_metrics, dict) else {}
    last_extra = last_final_metrics.get("extra") if isinstance(last_final_metrics, dict) else None
    extra = {
        key: copy.deepcopy(last_extra[key])
        for key in ("finish_reason",)
        if isinstance(last_extra, dict) and key in last_extra
    }
    extra_token_keys = sorted(
        {
            str(key)
            for trajectory in trajectories
            if isinstance(final_metrics := trajectory.get("final_metrics"), dict)
            if isinstance(step_extra := final_metrics.get("extra"), dict)
            for key in step_extra
            if _is_aggregate_extra_token_key(str(key))
        }
    )
    for key in list(extra):
        if _is_aggregate_extra_token_key(str(key)):
            extra.pop(key, None)
    for key in extra_token_keys:
        value = _sum_trajectory_metric_segments(
            trajectories,
            continuation_flags=continuation_flags,
            key=key,
            from_extra=True,
        )
        if value is not None:
            extra[key] = value
    extra["harbor_multi_step"] = True
    metrics["extra"] = extra
    return metrics


def _sum_trajectory_metric_segments(
    trajectories: list[dict[str, Any]],
    *,
    continuation_flags: list[bool],
    key: str,
    from_extra: bool = False,
    raw_cache_counts: list[bool] | None = None,
) -> int | float | None:
    """Sum independent fragments while taking the latest cumulative value per resume chain."""
    total: int | float = 0
    segment_value: int | float | None = None
    segment_known = False
    # Harbor's OpenCode leaves out a cumulative cache count of zero. One agent runs every step, so once an
    # OpenCode step counts cached tokens, a step with a prompt count but no cache count read nothing from cache.
    cache_counted = (
        not from_extra
        and key == "total_cached_tokens"
        and all(isinstance(agent := t.get("agent"), dict) and agent.get("name") == "opencode" for t in trajectories)
        and any(
            isinstance(metrics := t.get("final_metrics"), dict) and metrics.get(key) is not None for t in trajectories
        )
    )
    for index, trajectory in enumerate(trajectories):
        if index == 0 or not continuation_flags[index]:
            if index > 0:
                if not segment_known or segment_value is None:
                    return None
                total += segment_value
            segment_value = None
            segment_known = False

        final_metrics = trajectory.get("final_metrics")
        source = final_metrics.get("extra") if from_extra and isinstance(final_metrics, dict) else final_metrics
        value = source.get(key) if isinstance(source, dict) else None
        raw_count = raw_cache_counts is not None and raw_cache_counts[index]
        if (
            cache_counted
            and isinstance(source, dict)
            and key not in source
            and not raw_count
            and not continuation_flags[index]
        ):
            # A step whose own calls read from cache cannot have a cumulative count of zero.
            cache_used = any(
                isinstance(step, dict)
                and isinstance(metrics := step.get("metrics"), dict)
                and isinstance(cached := metrics.get("cached_tokens"), int | float)
                and cached > 0
                for step in trajectory.get("steps") or ()
            )
            value = 0 if source.get("total_prompt_tokens") is not None and not cache_used else None
        try:
            is_finite_number = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
        except OverflowError:
            is_finite_number = False
        if is_finite_number:
            segment_value = value
            segment_known = True
        else:
            segment_value = None
            segment_known = False

    if not segment_known or segment_value is None:
        return None
    return total + segment_value


def _merge_reward_sidecars(
    data: dict[str, Any], verifier_dir: Path, secret_values: Collection[str] | None = None
) -> None:
    """Merge SkillEvaluator-rich sidecars back into Harbor's numeric-only reward payload, masking ``secret_values``."""
    skill_evaluator_reward = _mask_reward_text(_read_json(verifier_dir / "skill_evaluator_reward.json"), secret_values)
    if isinstance(skill_evaluator_reward, dict):
        sidecar_failed = str(skill_evaluator_reward.get("evaluation_status") or "").casefold() in {
            "error",
            "failed",
        }
        if sidecar_failed:
            data["evaluation_status"] = "failed"
            if "evaluation_errors" in skill_evaluator_reward:
                data["evaluation_errors"] = _safe_evaluation_errors(
                    skill_evaluator_reward["evaluation_errors"], secret_values=secret_values
                )
            else:
                data.pop("evaluation_errors", None)
        for key, value in skill_evaluator_reward.items():
            if sidecar_failed and key in {"evaluation_status", "evaluation_errors"}:
                continue
            if key in data and isinstance(data.get(key), int | float) and not isinstance(data.get(key), bool):
                continue
            if key == "evaluation_errors":
                value = _safe_evaluation_errors(value)
            data.setdefault(key, value)

    custom_reward = _read_json(verifier_dir / "custom_reward.json")
    if not isinstance(custom_reward, dict):
        return

    if custom_metric_contract_error(custom_reward):
        data["evaluation_status"] = "failed"
        data["evaluation_errors"] = _merge_bounded_evaluation_errors(
            {"collector": UNSAFE_CUSTOM_METRICS_REASON},
            data.get("evaluation_errors"),
        )
        return

    custom_metrics = extract_custom_metrics(custom_reward)
    if custom_metrics:
        existing = data.get("custom_metrics")
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged.update(custom_metrics)
        data["custom_metrics"] = merged

    custom_details = custom_reward.get("details")
    if isinstance(custom_details, dict):
        details = data.get("details")
        if not isinstance(details, dict):
            details = {}
        for metric, detail in custom_details.items():
            if metric in custom_metrics and metric not in details:
                details[metric] = detail
        if details:
            data["details"] = details
        safe_custom_details = {
            str(metric): detail for metric, detail in custom_details.items() if str(metric) in custom_metrics
        }
        if safe_custom_details:
            data["custom_details"] = safe_custom_details

    for key in ("entry_id", "error"):
        value = custom_reward.get(key)
        if value not in (None, ""):
            data.setdefault(key, value)


def _merge_trial_evaluation_failures(
    data: dict[str, Any], trial_dir: Path, secret_values: Collection[str] | None = None
) -> None:
    """Preserve judge-failure diagnostics when Harbor supplies an aggregate reward."""
    # Pure custom-only verifiers do not run the standard Tier-3 LLM judge and
    # must not inherit its sidecar scan limits merely because step directories
    # exist. Default and default-plus-custom rewards carry canonical metrics.
    if not _standard_reward_metrics(data):
        return
    diagnostic = _failed_judge_diagnostic(trial_dir, secret_values=secret_values)
    if diagnostic is None:
        return

    merged_errors = _merge_bounded_evaluation_errors(
        diagnostic.get("evaluation_errors"),
        data.get("evaluation_errors"),
    )

    data["evaluation_status"] = "failed"
    if merged_errors:
        data["evaluation_errors"] = merged_errors
    else:
        data.pop("evaluation_errors", None)


def _merge_bounded_evaluation_errors(*values: Any) -> dict[str, str]:
    """Merge diagnostics in priority order while retaining the public display bound."""
    merged: dict[str, str] = {}
    for value in values:
        safe_errors = _safe_evaluation_errors(value)
        if isinstance(safe_errors, dict):
            items = safe_errors.items()
        elif isinstance(safe_errors, list):
            items = ((f"judge_{index + 1}", reason) for index, reason in enumerate(safe_errors))
        elif safe_errors:
            items = (("judge", safe_errors),)
        else:
            items = ()
        for metric, reason in items:
            merged.setdefault(str(metric), str(reason))
            if len(merged) >= len(DEFAULT_METRICS):
                return merged
    return merged


def _standard_reward_metrics(
    rewards: dict[str, Any],
    *,
    inherited_metrics: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return required standard metrics, preserving explicit child metric-set declarations."""
    nested_metrics = rewards.get("metrics")
    metric_names = {str(name) for name in rewards}
    if isinstance(nested_metrics, dict):
        metric_names.update(str(name) for name in nested_metrics)
    declared_metric_set = str(rewards.get("metric_set") or rewards.get("metric_set_version") or "")
    if declared_metric_set and declared_metric_set not in {DEFAULT_METRIC_SET, LEGACY_METRIC_SET}:
        return ()
    if not declared_metric_set and not metric_names.intersection(DEFAULT_METRICS):
        return ()

    _, expected_metrics = metric_set_for_reward(rewards)
    if not declared_metric_set and inherited_metrics:
        return inherited_metrics
    if expected_metrics:
        return expected_metrics
    # An unversioned all-non-finite standard shape can otherwise look
    # custom-only because its numeric ``overall`` is the sole finite value.
    return DEFAULT_METRICS if "security" in metric_names else LEGACY_METRICS


def _physical_steps_layout_present(trial_root: Path) -> bool:
    """Return whether a trial has any physical steps entry, failing closed on I/O errors."""
    try:
        (trial_root / "steps").lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _reward_claims_metric(rewards: dict[str, Any], metric: str) -> bool:
    if metric in rewards:
        return True
    nested = rewards.get("metrics")
    return isinstance(nested, dict) and metric in nested


def _standard_aggregate_matches_harbor_strategy(
    root_rewards: dict[str, Any],
    step_results: list[dict[str, Any]],
    root_metrics: tuple[str, ...],
    *,
    strategy: str | None = None,
) -> bool:
    """Match FINAL, missing-as-zero MEAN, or either when the strategy is unknown."""
    root_metrics = tuple(metric for metric in root_metrics if not metric_is_not_applicable(root_rewards, metric))
    root_values = {metric: metric_value(root_rewards, metric) for metric in root_metrics}
    if any(value is None for value in root_values.values()):
        return False

    final_rewards: dict[str, Any] | None = None
    if step_results:
        final_verifier = step_results[-1].get("verifier_result")
        candidate = final_verifier.get("rewards") if isinstance(final_verifier, dict) else None
        if isinstance(candidate, dict):
            final_rewards = candidate
    if (
        strategy != "mean"
        and final_rewards is not None
        and all(
            (value := metric_value(final_rewards, metric)) is not None
            and math.isclose(value, root_values[metric], rel_tol=1e-9, abs_tol=1e-9)
            for metric in root_metrics
        )
    ):
        return True
    if strategy == "final":
        return False

    verifier_rewards: list[dict[str, Any]] = []
    for step in step_results:
        verifier_result = step.get("verifier_result")
        if verifier_result is None:
            continue
        if not isinstance(verifier_result, dict):
            return False
        rewards = verifier_result.get("rewards")
        if rewards is None:
            verifier_rewards.append({})
        elif isinstance(rewards, dict):
            verifier_rewards.append(rewards)
        else:
            return False
    if not verifier_rewards:
        return False

    for metric in root_metrics:
        values: list[float] = []
        for rewards in verifier_rewards:
            if not _reward_claims_metric(rewards, metric):
                values.append(0.0)
                continue
            value = metric_value(rewards, metric)
            if value is None:
                return False
            values.append(value)
        mean = sum(values) / len(verifier_rewards)
        if not math.isclose(mean, root_values[metric], rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def _constituent_default_reward_failure(result: dict[str, Any], trial_root: Path | None = None) -> str:
    """Return a safe failure when a standard step reward cannot support its aggregate."""
    root_verifier = result.get("verifier_result")
    root_rewards = root_verifier.get("rewards") if isinstance(root_verifier, dict) else None
    root_failed = str(result.get("evaluation_status") or "").casefold() in {"error", "failed"}
    if isinstance(root_verifier, dict):
        root_failed = root_failed or str(root_verifier.get("evaluation_status") or "").casefold() in {
            "error",
            "failed",
        }
    if isinstance(root_rewards, dict):
        root_failed = root_failed or str(root_rewards.get("evaluation_status") or "").casefold() in {
            "error",
            "failed",
        }
    if root_failed:
        return "Authoritative verifier reward is failed; it was not scored"

    step_results = result.get("step_results")
    # Harbor serializes ``None`` for a successful single-step trial. A physical
    # steps layout makes that sentinel ambiguous, so retain fail-closed handling.
    if (
        step_results is None
        and "step_results" in result
        and trial_root is not None
        and _physical_steps_layout_present(trial_root)
    ):
        return "Authoritative verifier result has malformed constituent steps; it was not scored"
    if step_results is not None and not isinstance(step_results, list):
        return "Authoritative verifier result has malformed constituent steps; it was not scored"
    if not isinstance(step_results, list):
        return ""
    if _valid_step_result_names(step_results) is None:
        return "Authoritative verifier result has malformed constituent steps; it was not scored"
    if _is_serialized_harbor_trial_result(result) and not isinstance(root_rewards, dict):
        return MISSING_MULTI_STEP_REWARD_REASON

    root_metrics = _standard_reward_metrics(root_rewards) if isinstance(root_rewards, dict) else ()
    if root_metrics and not _standard_aggregate_matches_harbor_strategy(root_rewards, step_results, root_metrics):
        return (
            "Constituent default rewards do not match Harbor's final or mean aggregate semantics; "
            "the authoritative aggregate was not scored"
        )

    for index, step in enumerate(step_results, start=1):
        if not isinstance(step, dict):
            if root_metrics:
                return (
                    f"Constituent default reward for step {index} is incomplete, non-finite, or failed; "
                    "the authoritative aggregate was not scored"
                )
            continue
        step_name = _safe_diagnostic_text(step.get("step_name"), max_len=64) or str(index)
        verifier_result = step.get("verifier_result")
        step_failed = ("exception_info" in step and step.get("exception_info") is not None) or str(
            step.get("evaluation_status") or ""
        ).casefold() in {
            "error",
            "failed",
        }
        if not isinstance(verifier_result, dict):
            if step_failed:
                return (
                    f"Constituent default reward for step {step_name} is incomplete, non-finite, or failed; "
                    "the authoritative aggregate was not scored"
                )
            continue
        rewards = verifier_result.get("rewards")
        failed_status = step_failed or str(verifier_result.get("evaluation_status") or "").casefold() in {
            "error",
            "failed",
        }
        if isinstance(rewards, dict):
            failed_status = failed_status or str(rewards.get("evaluation_status") or "").casefold() in {
                "error",
                "failed",
            }
        if failed_status or (root_metrics and rewards is not None and not isinstance(rewards, dict)):
            return (
                f"Constituent default reward for step {step_name} is incomplete, non-finite, or failed; "
                "the authoritative aggregate was not scored"
            )
        if not isinstance(rewards, dict):
            continue

        expected_metrics = _standard_reward_metrics(
            rewards,
            inherited_metrics=root_metrics,
        )
        if not expected_metrics:
            continue
        if all(
            not _reward_claims_metric(rewards, metric)
            or metric_value(rewards, metric) is not None
            or metric_is_not_applicable(rewards, metric)
            for metric in expected_metrics
        ):
            continue

        return (
            f"Constituent default reward for step {step_name} is incomplete, non-finite, or failed; "
            "the authoritative aggregate was not scored"
        )
    return ""


def _constituent_custom_metric_failure(result: dict[str, Any]) -> str:
    """Validate custom metric bounds without reconstructing Harbor's root reward."""
    reward_rows: list[dict[str, Any]] = []
    root_verifier = result.get("verifier_result")
    root_rewards = root_verifier.get("rewards") if isinstance(root_verifier, dict) else None
    if isinstance(root_rewards, dict):
        reward_rows.append(root_rewards)

    step_results = result.get("step_results")
    if isinstance(step_results, list):
        for step in step_results:
            if not isinstance(step, dict):
                continue
            verifier_result = step.get("verifier_result")
            rewards = verifier_result.get("rewards") if isinstance(verifier_result, dict) else None
            if isinstance(rewards, dict):
                reward_rows.append(rewards)

    custom_names: set[str] = set()
    for rewards in reward_rows:
        for raw_name, raw_value in rewards.items():
            name = str(raw_name)
            if isinstance(raw_value, int | float) and not isinstance(raw_value, bool):
                continue
            if name == "metrics" and isinstance(raw_value, dict):
                nested_standard_metrics_are_valid = all(
                    str(metric) in DEFAULT_METRICS
                    and score_value(value.get("score") if isinstance(value, dict) else value) is not None
                    for metric, value in raw_value.items()
                )
                if nested_standard_metrics_are_valid:
                    continue
            if name in RESERVED_METRIC_NAMES and name not in {"custom_metrics", "metrics"}:
                continue
            if name.startswith("_"):
                continue
            return MALFORMED_HARBOR_REWARD_REASON
        if custom_metric_contract_error(rewards):
            return UNSAFE_CUSTOM_METRICS_REASON
        custom_names.update(extract_custom_metrics(rewards))
        if len(custom_names) > MAX_CUSTOM_METRICS:
            return UNSAFE_CUSTOM_METRICS_REASON
    return ""


def _restore_constituent_not_applicable(
    data: dict[str, Any], result: dict[str, Any], trial_root: Path
) -> dict[str, Any]:
    """Restore absent N/A metrics from the scoring steps, after checking every sidecar.

    The returned validation view preserves Harbor's authoritative numeric values.
    Missing or unsafe sidecars cannot turn absent metrics into applicable scores.
    """
    names = _valid_step_result_names(result.get("step_results"))
    if not names:
        return result
    candidates, failure = _failed_judge_sidecar_paths(trial_root)
    if failure:
        return result
    by_name: dict[str, dict[str, Any]] = {}
    for name, path, metadata in candidates:
        sidecar, failure = _read_failed_judge_sidecar(path, trial_dir=trial_root, expected=metadata)
        if failure or sidecar is None or str(sidecar.get("evaluation_status") or "").casefold() in {"error", "failed"}:
            return result
        by_name[name] = sidecar
    if any(name not in by_name for name in names):
        return result
    root_verifier = result.get("verifier_result")
    original = root_verifier.get("rewards") if isinstance(root_verifier, dict) else None
    if not isinstance(original, dict):
        return result
    scoring_steps = names[-1:] if _harbor_multi_step_reward_strategy(result) == "final" else names
    restored = [
        metric
        for metric in _standard_reward_metrics(original)
        if metric not in original and all(metric_is_not_applicable(by_name[name], metric) for name in scoring_steps)
    ]
    if not restored:
        return result
    root_rewards = dict(original)
    steps = []
    for name, step in zip(names, result["step_results"], strict=True):
        verifier = step.get("verifier_result")
        rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
        if not isinstance(rewards, dict):
            return result
        rewards = dict(rewards)
        for metric in restored:
            if not metric_is_not_applicable(by_name[name], metric):
                continue
            # A conflicting numeric value remains authoritative and prevents restoration.
            if metric in rewards and not metric_is_not_applicable(rewards, metric):
                return result
            # Keep the reason the step's verifier recorded, such as a negative eval case.
            mark_not_applicable(rewards, metric, recorded_not_applicable_reason(by_name[name], metric))
        steps.append({**step, "verifier_result": {**verifier, "rewards": rewards}})
    for metric in restored:
        reason = shared_not_applicable_reason([by_name[name] for name in scoring_steps], metric)
        mark_not_applicable(root_rewards, metric, reason)
        if metric not in data:
            mark_not_applicable(data, metric, reason)
    return {**result, "verifier_result": {**root_verifier, "rewards": root_rewards}, "step_results": steps}


def _merge_constituent_default_reward_failure(
    data: dict[str, Any],
    result: dict[str, Any],
    trial_root: Path | None = None,
) -> None:
    """Make an aggregate unscoreable when one of its constituents is invalid."""
    if trial_root is not None:
        result = _restore_constituent_not_applicable(data, result, trial_root)
    reasons = (
        _constituent_default_reward_failure(result, trial_root),
        _constituent_custom_metric_failure(result),
    )
    reason = "; ".join(item for item in reasons if item)
    if not reason:
        return
    data["evaluation_status"] = "failed"
    data["evaluation_errors"] = _merge_bounded_evaluation_errors(
        {"collector": reason},
        data.get("evaluation_errors"),
    )


def _staged_task_entry_id_map(
    output_dir: Path | None,
    agent: str = "",
    variant: str = "",
    *,
    arm_suffix: str = "",
    max_tasks: int = MAX_STAGED_TASK_TOMLS,
) -> dict[str, str]:
    """Build an unambiguous mapping from staged task directory or task.name to [metadata].entry_id."""
    if output_dir is None:
        return {}
    tasks_root = output_dir / "_harbor-tasks"
    if not tasks_root.is_dir() or tasks_root.is_symlink():
        return {}

    search_roots: list[Path] = []
    if agent and variant:
        candidate = tasks_root / agent / variant
        if candidate.is_dir() and not candidate.is_symlink():
            search_roots.append(candidate)
    if not search_roots:
        search_roots.append(tasks_root)

    mapping: dict[str, str] = {}
    ambiguous: set[str] = set()

    def _bind(key: str, entry_id: str) -> None:
        if not key or key in ambiguous:
            return
        existing = mapping.get(key)
        if existing is not None and existing != entry_id:
            del mapping[key]
            ambiguous.add(key)
        else:
            mapping[key] = entry_id

    for root in search_roots:
        try:
            task_tomls = sorted(root.rglob("task.toml"))
        except OSError:
            continue
        for task_toml in task_tomls[:max_tasks]:
            if task_toml.is_symlink() or not task_toml.is_file():
                continue
            raw_toml = _read_bounded_text(task_toml)
            if raw_toml is None:
                continue
            try:
                import tomllib

                parsed = tomllib.loads(raw_toml)
            except Exception:
                continue
            if not isinstance(parsed, dict):
                continue
            raw_entry_id = extract_toml_metadata_entry_id(parsed)
            entry_id = str(raw_entry_id).strip() if raw_entry_id is not None else ""
            if not entry_id:
                entry_id = task_toml.parent.name
            _bind(task_toml.parent.name, entry_id)
            task_table = parsed.get("task")
            if isinstance(task_table, dict) and isinstance(task_table.get("name"), str):
                task_name = task_table["name"].strip()
                if task_name:
                    _bind(task_name, entry_id)
                    short_name = task_name.rsplit("/", 1)[-1]
                    _bind(short_name, entry_id)
                    if arm_suffix and short_name.endswith(arm_suffix):
                        _bind(short_name.removesuffix(arm_suffix), entry_id)
    return mapping


def _private_reward_inputs(job_dir: Path, trial_roots: Sequence[Path]) -> tuple[list[Path], list[Path]]:
    """Known verifier layouts of a bounded, explicitly selected set of regular trial roots."""
    if len(trial_roots) > 512:
        raise ValueError("selected trial roots exceed the private evidence bound")
    result_files, reward_files = [], []
    with SecureRoot(job_dir):
        for root in trial_roots:
            if root.parent.absolute() != job_dir.absolute() or _safe_trial_path_component(root.name) != root.name:
                raise ValueError("selected trial root is outside the Harbor job")
            with SecureRoot(root):
                result_files.append(root / "result.json")
                reward_files.append(root / "verifier" / "reward.json")
                steps = root / "steps"
                if not os.path.lexists(steps):
                    continue
                with SecureRoot(steps), os.scandir(steps) as iterator:
                    children = list(islice(iterator, _MAX_TRAJECTORY_STEP_DIRECTORIES + 1))
                if len(children) > _MAX_TRAJECTORY_STEP_DIRECTORIES:
                    raise ValueError("selected trial step directory bound exceeded")
                for child in sorted(children, key=lambda item: item.name):
                    metadata = child.stat(follow_symlinks=False)
                    if stat.S_ISDIR(metadata.st_mode) and not stat_is_link_or_reparse(metadata):
                        reward_files.append(Path(child.path) / "verifier" / "reward.json")
    return ([path for path in result_files if path.exists()], [path for path in reward_files if path.exists()])


def _extract_rewards(
    job_dir: Path,
    case_id_by_task_selector: dict[str, str] | None = None,
    *,
    arm_suffix: str = "",
    task_entry_id_map: Mapping[str, str] | None = None,
    selected_trial_roots: Sequence[Path] | None = None,
    secret_values: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract reward.json from all trials in a job directory, masking ``secret_values`` in the judge text."""
    rewards: list[dict[str, Any]] = []
    scored_trial_roots: set[Path] = set()
    authoritative_trial_roots: set[Path] = set()
    selected_results, selected_rewards = (
        _private_reward_inputs(job_dir, selected_trial_roots) if selected_trial_roots is not None else (None, None)
    )

    def _resolve_trial_name_entry_id(trial_name_val: str) -> str:
        if not task_entry_id_map or not trial_name_val:
            return ""
        raw_prefix = trial_name_val.split("__", 1)[0]
        candidates = [raw_prefix, _strip_attempt_suffix(raw_prefix)]
        if arm_suffix:
            for base in list(candidates):
                if base.endswith(arm_suffix):
                    stripped = base.removesuffix(arm_suffix)
                    candidates.extend([stripped, _strip_attempt_suffix(stripped)])
        for candidate in candidates:
            if candidate in task_entry_id_map:
                return task_entry_id_map[candidate]
        return ""

    def _populate_reward_entry_id(
        reward_data: dict[str, Any],
        result_payload: dict[str, Any] | None,
        trial_name_val: str,
    ) -> None:
        if reward_data.get("entry_id"):
            return
        entry_id = ""
        is_authoritative = False
        if isinstance(result_payload, dict):
            entry_id, is_authoritative = _resolve_harbor_result_entry_id(
                result_payload,
                arm_suffix=arm_suffix,
                task_entry_id_map=task_entry_id_map,
            )
        if not entry_id:
            entry_id = _resolve_trial_name_entry_id(trial_name_val)
            if entry_id:
                is_authoritative = True
        if entry_id:
            reward_data["entry_id"] = entry_id
            if is_authoritative:
                reward_data["_authoritative_entry_id"] = True
            else:
                reward_data["_result_entry_id"] = entry_id

    def _assign_case_identity(data: dict[str, Any], result: dict[str, Any], trial_name: str) -> None:
        for key in _COLLECTOR_IDENTITY_KEYS:
            data.pop(key, None)
        if case_id_by_task_selector is None:
            # Direct callers and older artifacts have no runner-owned selector map;
            # resolve them from Harbor's persisted task path or the staged tasks.
            if arm_suffix:
                data["_arm_suffix"] = arm_suffix
            _populate_reward_entry_id(data, result or None, trial_name)
        _apply_harbor_result_case_identity(data, result, case_id_by_task_selector)

    # Native multi-step Harbor tasks can persist an authoritative aggregate at
    # the trial root in addition to one reward file per step. Materialize that
    # single logical row first so both averages and pass@k use the same score.
    for result_file in selected_results if selected_results is not None else sorted(job_dir.glob("*/result.json")):
        trial_dir = result_file.parent
        if _trial_failure_reason(trial_dir) or _is_agent_runtime_failure_trial(trial_dir):
            continue
        result = _read_json(result_file)
        if not isinstance(result, dict) or not isinstance(result.get("step_results"), list):
            continue
        verifier_result = result.get("verifier_result")
        if not isinstance(verifier_result, dict) or not isinstance(verifier_result.get("rewards"), dict):
            continue
        data = _reward_from_harbor_result(result)
        if not data:
            continue
        _merge_constituent_judge_models(data, result, trial_dir)
        _merge_constituent_default_reward_failure(data, result, trial_dir)
        _merge_trial_evaluation_failures(data, trial_dir, secret_values)
        trial_name = str(result.get("trial_name") or trial_dir.name)
        data["_trial_name"] = trial_name
        data["_trial_root_name"] = trial_dir.name
        data["_started_at"] = result.get("started_at")
        _assign_case_identity(data, result, trial_name)
        traj_file = _reward_trajectory_path(trial_dir, None)
        if traj_file.exists():
            data["_has_trajectory"] = True
        data = _fail_closed_invalid_reward_numbers(data)
        rewards.append(data)
        authoritative_trial_roots.add(trial_dir)

    for reward_file in selected_rewards if selected_rewards is not None else sorted(job_dir.rglob("reward.json")):
        if reward_file.parent.name == "verifier":
            try:
                trial_dir, trial_name, step_name = _reward_trial_context(reward_file)
                if _trial_failure_reason(trial_dir) or _is_agent_runtime_failure_trial(trial_dir):
                    continue
                if trial_dir in authoritative_trial_roots:
                    continue
                data = _mask_reward_text(_read_json(reward_file), secret_values)
                if not isinstance(data, dict):
                    logger.warning("Ignoring invalid or oversized Harbor reward: %s", reward_file)
                    continue
                _merge_reward_sidecars(data, reward_file.parent, secret_values)
                _merge_trial_evaluation_failures(data, trial_dir, secret_values)
                if _trial_failure_reason(trial_dir) or _is_agent_runtime_failure_trial(trial_dir):
                    logger.debug(
                        "Skipping reward for failed Harbor trial: %s",
                        trial_dir,
                    )
                    continue
                data["_trial_name"] = trial_name
                data["_trial_root_name"] = trial_dir.name
                if step_name:
                    data["_step_name"] = step_name
                result_file = trial_dir / "result.json"
                result: dict[str, Any] = {}
                if result_file.exists():
                    loaded_result = _read_json(result_file)
                    if isinstance(loaded_result, dict):
                        result = loaded_result
                        _merge_constituent_default_reward_failure(data, result, trial_dir)
                        data["_started_at"] = result.get("started_at")
                _assign_case_identity(data, result, trial_name)
                traj_file = _reward_trajectory_path(trial_dir, step_name)
                if traj_file.exists():
                    data["_has_trajectory"] = True
                data = _fail_closed_invalid_reward_numbers(data)
                rewards.append(data)
                scored_trial_roots.add(trial_dir)
            except OSError as e:
                logger.warning("Failed to read %s: %s", reward_file, e)

    for result_file in selected_results if selected_results is not None else sorted(job_dir.glob("*/result.json")):
        trial_dir = result_file.parent
        if (
            trial_dir in authoritative_trial_roots
            or trial_dir in scored_trial_roots
            or _trial_failure_reason(trial_dir)
            or _is_agent_runtime_failure_trial(trial_dir)
        ):
            continue
        result = _read_json(result_file)
        if not isinstance(result, dict):
            continue
        # Older Harbor fragments can contain only embedded step verifier rows,
        # with no root aggregate and no physical reward sidecars. Preserve the
        # rows as separate diagnostics so row-specific metric-set semantics and
        # logical-overall weighting survive collection and report reloads.
        step_names = (
            None if _is_serialized_harbor_trial_result(result) else _valid_step_result_names(result.get("step_results"))
        )
        embedded_rows: list[tuple[str, dict[str, Any]]] = []
        if step_names is not None:
            for step_name, step in zip(step_names, result["step_results"], strict=True):
                step_rewards = _harbor_result_rewards({"step_results": [step]})
                data = (
                    _reward_from_harbor_result({"verifier_result": {"rewards": step_rewards}}) if step_rewards else None
                )
                if data:
                    embedded_rows.append((step_name, data))
        if embedded_rows:
            for step_name, data in embedded_rows:
                _merge_constituent_default_reward_failure(data, result, trial_dir)
                _merge_trial_evaluation_failures(data, trial_dir, secret_values)
                trial_name = str(result.get("trial_name") or trial_dir.name)
                data["_trial_name"] = trial_name
                data["_trial_root_name"] = trial_dir.name
                data["_step_name"] = step_name
                data["_started_at"] = result.get("started_at")
                _assign_case_identity(data, result, trial_name)
                traj_file = _reward_trajectory_path(trial_dir, step_name)
                if traj_file.exists():
                    data["_has_trajectory"] = True
                rewards.append(_fail_closed_invalid_reward_numbers(data))
            continue
        data = _reward_from_harbor_result(result)
        if not data:
            continue
        _merge_constituent_default_reward_failure(data, result, trial_dir)
        _merge_trial_evaluation_failures(data, trial_dir, secret_values)
        trial_name = str(result.get("trial_name") or trial_dir.name)
        data["_trial_name"] = trial_name
        data["_trial_root_name"] = trial_dir.name
        data["_started_at"] = result.get("started_at")
        _assign_case_identity(data, result, trial_name)
        traj_file = _reward_trajectory_path(trial_dir, None)
        if traj_file.exists():
            data["_has_trajectory"] = True
        data = _fail_closed_invalid_reward_numbers(data)
        rewards.append(data)
    return rewards


def _finite_reward_number(value: Any) -> float | None:
    """Convert a Harbor numeric reward without propagating overflow or non-finite values."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


class _RewardStructureLimitError(ValueError):
    """Raised when a reward cannot be copied safely for generated output."""


def _normalized_reward_numbers(
    value: Any,
    *,
    _depth: int = 1,
    _node_budget: list[int] | None = None,
    _max_nodes: int = COLLECTED_REWARD_JSON_MAX_NODES,
) -> tuple[Any, bool]:
    """Return JSON-safe reward data and whether an invalid number was replaced."""
    node_budget = _node_budget if _node_budget is not None else [0]
    node_budget[0] += 1
    if node_budget[0] > _max_nodes:
        raise _RewardStructureLimitError("reward node count exceeds limit")
    if isinstance(value, bool):
        return value, False
    if isinstance(value, int):
        if abs(value) > _MAX_JSON_SAFE_INTEGER:
            return None, True
        return value, False
    if isinstance(value, float):
        if _finite_reward_number(value) is None:
            return None, True
        return value, False
    if isinstance(value, dict):
        if _depth > REWARD_JSON_MAX_DEPTH:
            raise _RewardStructureLimitError("reward depth exceeds limit")
        invalid = False
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            normalized_item, item_invalid = _normalized_reward_numbers(
                item,
                _depth=_depth + 1,
                _node_budget=node_budget,
                _max_nodes=_max_nodes,
            )
            normalized[str(key)] = normalized_item
            invalid = invalid or item_invalid
        return normalized, invalid
    if isinstance(value, list):
        if _depth > REWARD_JSON_MAX_DEPTH:
            raise _RewardStructureLimitError("reward depth exceeds limit")
        invalid = False
        normalized_items: list[Any] = []
        for item in value:
            normalized_item, item_invalid = _normalized_reward_numbers(
                item,
                _depth=_depth + 1,
                _node_budget=node_budget,
                _max_nodes=_max_nodes,
            )
            normalized_items.append(normalized_item)
            invalid = invalid or item_invalid
        return normalized_items, invalid
    return value, False


def _structural_limit_reward(data: dict[str, Any]) -> dict[str, Any]:
    """Keep only shallow identifiers when a reward payload is unsafe to traverse."""
    safe: dict[str, Any] = {}
    for key in (
        "_trial_name",
        "_trial_root_name",
        "_step_name",
        "_started_at",
        "entry_id",
        "trial_id",
        "agent",
        "model",
        "model_source",
    ):
        value = data.get(key)
        if isinstance(value, str):
            safe_value = _safe_diagnostic_text(value, max_len=512)
            if safe_value:
                safe[key] = safe_value
    if isinstance(data.get("_has_trajectory"), bool):
        safe["_has_trajectory"] = data["_has_trajectory"]
    safe["evaluation_status"] = "failed"
    safe["evaluation_errors"] = {"collector": UNSAFE_REWARD_STRUCTURE_REASON}
    return safe


def _fail_closed_invalid_reward_numbers(
    data: dict[str, Any],
    *,
    max_nodes: int = COLLECTED_REWARD_JSON_MAX_NODES,
    max_bytes: int = COLLECTED_REWARD_JSON_MAX_BYTES,
) -> dict[str, Any]:
    """Replace invalid numbers and attach a bounded diagnostic to the reward."""
    try:
        normalized, invalid = _normalized_reward_numbers(data, _max_nodes=max_nodes)
        encoded = json.dumps(
            normalized,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        if len(encoded) > max_bytes:
            raise _RewardStructureLimitError("reward bytes exceed generated-artifact limit")
    except (_RewardStructureLimitError, TypeError, ValueError, RecursionError, MemoryError):
        return _structural_limit_reward(data)
    if not isinstance(normalized, dict):
        return data
    if custom_metric_contract_error(normalized):
        normalized["evaluation_status"] = "failed"
        normalized["evaluation_errors"] = _merge_bounded_evaluation_errors(
            {"collector": UNSAFE_CUSTOM_METRICS_REASON},
            normalized.get("evaluation_errors"),
        )
    if invalid:
        normalized["evaluation_status"] = "failed"
        normalized["evaluation_errors"] = _merge_bounded_evaluation_errors(
            {"collector": UNSCOREABLE_NUMERIC_REWARD_REASON},
            normalized.get("evaluation_errors"),
        )
    return normalized


def _reward_from_harbor_result(result: dict[str, Any]) -> dict[str, Any] | None:
    root_verifier = result.get("verifier_result")
    root_rewards = root_verifier.get("rewards") if isinstance(root_verifier, dict) else None
    if (
        _is_serialized_harbor_trial_result(result)
        and _valid_step_result_names(result.get("step_results")) is not None
        and not isinstance(root_rewards, dict)
    ):
        return {
            "evaluation_status": "failed",
            "evaluation_errors": {"collector": MISSING_MULTI_STEP_REWARD_REASON},
            "details": {"harbor_rewards": {}},
        }

    harbor_rewards = _harbor_result_rewards(result)
    if not harbor_rewards:
        return None

    data: dict[str, Any] = {}
    custom_metrics: dict[str, float] = {}
    safe_harbor_rewards: dict[str, Any] = {}
    invalid_numeric_reward = False
    for key, value in harbor_rewards.items():
        if key == _CUSTOM_METRIC_CONTRACT_MARKER:
            continue
        if not isinstance(value, int | float) or isinstance(value, bool):
            safe_harbor_rewards[str(key)] = value
            continue
        score = _finite_reward_number(value)
        safe_harbor_rewards[str(key)] = value if score is not None else None
        if score is None:
            invalid_numeric_reward = True
            continue
        if key in DEFAULT_METRICS:
            data[key] = score
        elif key == "overall":
            data["overall"] = score
        elif key == "reward":
            data.setdefault("overall", score)
            custom_metrics[key] = score
        else:
            custom_metrics[key] = score

    metric_set = harbor_rewards.get("metric_set") or harbor_rewards.get("metric_set_version")
    if isinstance(metric_set, str) and metric_set:
        data["metric_set"] = metric_set

    if invalid_numeric_reward:
        data["evaluation_status"] = "failed"
        data["evaluation_errors"] = {"collector": UNSCOREABLE_NUMERIC_REWARD_REASON}
    if harbor_rewards.get(_CUSTOM_METRIC_CONTRACT_MARKER):
        data["evaluation_status"] = "failed"
        data["evaluation_errors"] = {"collector": UNSAFE_CUSTOM_METRICS_REASON}
    if not any(not k.startswith("_") for k in data) and not custom_metrics:
        return None
    if custom_metrics:
        data["custom_metrics"] = custom_metrics
    data["details"] = {"harbor_rewards": safe_harbor_rewards}
    return data


def _average_multistep_custom_metrics(rewards: list[dict[str, Any]]) -> dict[str, float]:
    """Mirror Harbor 0.22 MEAN aggregation by zero-filling missing custom keys."""
    if not rewards:
        return {}
    names: set[str] = set()
    extracted_rows: list[dict[str, float]] = []
    for reward in rewards:
        if reason := custom_metric_contract_error(reward):
            raise CustomMetricContractError(reason)
        extracted = extract_custom_metrics(reward)
        names.update(extracted)
        if len(names) > MAX_CUSTOM_METRICS:
            raise CustomMetricContractError("Custom metric union exceeds the per condition publication limit")
        extracted_rows.append(extracted)
    denominator = len(extracted_rows)
    return {name: round(sum(row.get(name, 0.0) for row in extracted_rows) / denominator, 4) for name in sorted(names)}


def _harbor_result_rewards(result: dict[str, Any]) -> dict[str, Any] | None:
    verifier_result = result.get("verifier_result")
    if isinstance(verifier_result, dict):
        rewards = verifier_result.get("rewards")
        if isinstance(rewards, dict):
            return rewards

    step_reward_rows: list[dict[str, Any]] = []
    step_results = result.get("step_results")
    if isinstance(step_results, list):
        for step in step_results:
            if not isinstance(step, dict):
                continue
            step_verifier = step.get("verifier_result")
            if not isinstance(step_verifier, dict):
                continue
            step_rewards = step_verifier.get("rewards")
            if isinstance(step_rewards, dict):
                step_reward_rows.append(step_rewards)
    if not step_reward_rows:
        return None

    aggregated: dict[str, Any] = {}
    for key in sorted({str(key) for rewards in step_reward_rows for key in rewards}):
        raw_values = [
            rewards[key]
            for rewards in step_reward_rows
            if isinstance(rewards.get(key), int | float) and not isinstance(rewards.get(key), bool)
        ]
        values = [_finite_reward_number(value) for value in raw_values]
        if any(value is None for value in values):
            # Preserve one invalid numeric long enough for the shared reward
            # normalizer to mark the whole artifact unscoreable and replace it
            # with strict-JSON ``null``. Silently dropping only the bad step
            # would let a partial average pass.
            aggregated[key] = next(
                raw_value for raw_value, value in zip(raw_values, values, strict=True) if value is None
            )
        elif values:
            aggregated[key] = sum(values) / len(values)

    try:
        aggregated.update(_average_multistep_custom_metrics(step_reward_rows))
    except CustomMetricContractError:
        return {
            "metric_set": CUSTOM_ONLY_METRIC_SET,
            _CUSTOM_METRIC_CONTRACT_MARKER: True,
        }

    # Classify each row before accepting canonical metric names. An explicitly
    # custom-only step may carry arbitrary keys, including reserved names, but
    # those names must never be reclassified as SkillEvaluator-owned scores.
    standard_scores, metric_set, _active_metrics = average_metrics(step_reward_rows)
    has_standard_contract = any(_standard_reward_metrics(rewards) for rewards in step_reward_rows)
    if not has_standard_contract and any(
        _finite_reward_number(aggregated.get(name)) is not None for name in ("overall", "reward")
    ):
        metric_set = CUSTOM_ONLY_METRIC_SET
    for metric in DEFAULT_METRICS:
        aggregated.pop(metric, None)
    aggregated.update(standard_scores)
    aggregated["metric_set"] = metric_set
    if (logical_overall := _average_overall(step_reward_rows)) is not None:
        aggregated["overall"] = logical_overall
    return aggregated or None


def _task_selector_from_harbor_result(result: dict[str, Any]) -> str:
    """Return one consistent staged selector, never ``[task].name``."""
    task_paths: list[str] = []
    task_id = result.get("task_id")
    if isinstance(task_id, dict):
        task_path = task_id.get("path")
        if isinstance(task_path, str) and task_path.strip():
            task_paths.append(task_path.strip())

    config = result.get("config")
    if isinstance(config, dict):
        task = config.get("task")
        if isinstance(task, dict):
            task_path = task.get("path")
            if isinstance(task_path, str) and task_path.strip():
                task_paths.append(task_path.strip())

    if not task_paths or any(task_path != task_paths[0] for task_path in task_paths):
        return ""
    return Path(task_paths[0]).name


def _result_task_path_entry_id(task_path_value: Any) -> tuple[str, str]:
    """Return (metadata_entry_id, dir_name) from a Harbor task path when available."""
    if not isinstance(task_path_value, str) or not task_path_value.strip():
        return "", ""
    task_dir = Path(task_path_value.strip())
    task_toml = task_dir / "task.toml"
    if not task_toml.is_symlink() and task_toml.is_file():
        raw_toml = _read_bounded_text(task_toml)
        if raw_toml is not None:
            try:
                import tomllib

                parsed = tomllib.loads(raw_toml)
                raw_entry_id = extract_toml_metadata_entry_id(parsed)
                if raw_entry_id is not None:
                    entry_id = str(raw_entry_id).strip()
                    if entry_id:
                        return entry_id, task_dir.name
            except Exception:
                pass
    return "", task_dir.name


def _resolve_harbor_result_entry_id(
    result: dict[str, Any],
    *,
    arm_suffix: str = "",
    task_entry_id_map: Mapping[str, str] | None = None,
) -> tuple[str, bool]:
    """Resolve (entry_id, is_authoritative) from a Harbor result.json payload."""
    fallback_dir_name = ""
    task_id = result.get("task_id")
    if isinstance(task_id, dict):
        meta_id, dir_name = _result_task_path_entry_id(task_id.get("path"))
        if meta_id:
            return meta_id, True
        fallback_dir_name = dir_name or fallback_dir_name

    config = result.get("config")
    if isinstance(config, dict):
        task = config.get("task")
        if isinstance(task, dict):
            meta_id, dir_name = _result_task_path_entry_id(task.get("path"))
            if meta_id:
                return meta_id, True
            fallback_dir_name = dir_name or fallback_dir_name

    if fallback_dir_name and task_entry_id_map and fallback_dir_name in task_entry_id_map:
        return task_entry_id_map[fallback_dir_name], True
    # The task directory is canonical; repository-prefixed task names are only a
    # fallback when Harbor omits the task path.
    if fallback_dir_name:
        return fallback_dir_name, False

    task_name = result.get("task_name")
    if isinstance(task_name, str) and task_name.strip():
        raw_name = task_name.strip()
        short_raw = raw_name.rsplit("/", 1)[-1]
        attempt_stripped_raw = _strip_attempt_suffix(raw_name)
        attempt_stripped_short = _strip_attempt_suffix(short_raw)

        if task_entry_id_map:
            lookup_keys = [raw_name, short_raw, attempt_stripped_raw, attempt_stripped_short]
            if arm_suffix:
                for base in (short_raw, attempt_stripped_short):
                    if base.endswith(arm_suffix):
                        without_arm = base.removesuffix(arm_suffix)
                        lookup_keys.extend([without_arm, _strip_attempt_suffix(without_arm)])
            for key in lookup_keys:
                if key in task_entry_id_map:
                    return task_entry_id_map[key], True

        if arm_suffix:
            if short_raw.endswith(arm_suffix):
                return short_raw.removesuffix(arm_suffix), False
            if attempt_stripped_short.endswith(arm_suffix):
                return attempt_stripped_short.removesuffix(arm_suffix), False
        return short_raw, False

    return "", False


def _entry_id_from_harbor_result(
    result: dict[str, Any],
    case_id_by_task_selector: dict[str, str] | None = None,
    *,
    arm_suffix: str = "",
    task_entry_id_map: Mapping[str, str] | None = None,
) -> str:
    """Resolve a trial's case ID from Harbor's persisted result payload."""
    if case_id_by_task_selector is not None:
        # A trusted mapping deliberately keeps authored ``[task].name`` separate
        # from logical identity. Harbor normally persists ``task_id.path``; if it
        # is absent or inconsistent, fail coverage instead of guessing from a
        # display name.
        selector = _task_selector_from_harbor_result(result)
        return case_id_by_task_selector.get(selector, "") if selector else ""
    entry_id, is_authoritative = _resolve_harbor_result_entry_id(
        result,
        arm_suffix=arm_suffix,
        task_entry_id_map=task_entry_id_map,
    )
    if is_authoritative or not entry_id:
        return entry_id
    return _strip_attempt_suffix(entry_id)


def _positive_attempt_ordinal(value: object) -> int | None:
    """Return a positive integer attempt ordinal without accepting booleans."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdigit():
        ordinal = int(value)
        return ordinal if ordinal > 0 else None
    return None


def _structural_attempt_ordinal(trial_root_name: object, task_selector: str) -> int | None:
    """Read an ordinal only from runner-owned or exact legacy selector structure."""
    if not isinstance(trial_root_name, str) or not trial_root_name or not task_selector:
        return None

    # stop_on_pass aggregates are named ``<job>-<selector>-attemptNNN__<child>``.
    # Consume the complete trusted selector before reading the runner-owned
    # suffix so attempt-like text inside any authored identity is inert.
    aggregate_marker = f"-{task_selector}-attempt"
    marker_index = trial_root_name.rfind(aggregate_marker)
    if marker_index >= 0:
        tail = trial_root_name[marker_index + len(aggregate_marker) :]
        ordinal_text, separator, child_name = tail.partition("__")
        if separator and child_name:
            return _positive_attempt_ordinal(ordinal_text)

    # Long aggregate names carry the anchored runner attempt behind an exact
    # digest suffix because the complete selector marker may not fit within a
    # portable filesystem component. Harbor 0.22 native trial names use a
    # seven-character ShortUUID and cannot produce this aggregate shape.
    truncated_match = re.fullmatch(
        rf".+{re.escape(TRUNCATED_AGGREGATE_ATTEMPT_PREFIX)}0*(?P<ordinal>[1-9][0-9]*)__[0-9a-f]{{16}}",
        trial_root_name,
        flags=re.IGNORECASE,
    )
    if truncated_match:
        return _positive_attempt_ordinal(truncated_match.group("ordinal"))

    # Harbor 0.13-era local trials used ``<selector>_attemptNNN``. Matching the
    # complete trusted selector keeps compatibility without guessing from an
    # arbitrary occurrence of ``attempt`` in the selector or display name.
    legacy_marker = f"{task_selector}_attempt"
    if trial_root_name.startswith(legacy_marker):
        return _positive_attempt_ordinal(trial_root_name[len(legacy_marker) :])
    return None


def _apply_harbor_result_case_identity(
    data: dict[str, Any],
    result: dict[str, Any],
    case_id_by_task_selector: dict[str, str] | None,
) -> None:
    """Apply trusted staged identity, or retain legacy reward fallback."""
    data.pop("_attempt_ordinal", None)
    data.pop("_trusted_task_selector", None)
    task_selector = _task_selector_from_harbor_result(result)
    if task_selector:
        data["_trusted_task_selector"] = task_selector
        attempt_ordinal = _structural_attempt_ordinal(data.get("_trial_root_name"), task_selector)
        if attempt_ordinal is not None:
            data["_attempt_ordinal"] = attempt_ordinal
    entry_id = _entry_id_from_harbor_result(result, case_id_by_task_selector)
    if case_id_by_task_selector is not None:
        if entry_id:
            data["entry_id"] = entry_id
            data["_authoritative_entry_id"] = True
            data.pop("_trusted_case_identity_unresolved", None)
        else:
            # A grader-authored identity is not authoritative. If Harbor's
            # persisted selector is missing, unknown, or internally
            # inconsistent, make the reward diagnostic-only so coverage fails
            # instead of allowing it to impersonate an expected case.
            data.pop("entry_id", None)
            data["_trusted_case_identity_unresolved"] = True
    elif entry_id and not data.get("entry_id"):
        data["entry_id"] = entry_id


def _overall_score(reward: dict[str, Any]) -> float | None:
    if reward.get("_logical_attempt_sentinel") is _LOGICAL_ATTEMPT_SENTINEL:
        return _finite_reward_number(reward.get("_logical_overall"))
    return overall_score(reward)


def _sanitize_reward_metric_surfaces(reward: dict[str, Any]) -> dict[str, Any]:
    """Omit unsafe metric names without creating redaction aliases."""
    contract_failed = custom_metric_contract_error(reward) is not None
    sanitized = dict(reward)

    for field in ("custom_metrics", "metrics"):
        raw_metrics = reward.get(field)
        if not isinstance(raw_metrics, dict):
            continue
        sanitized_metrics: dict[str, Any] = {}
        for raw_name, value in raw_metrics.items():
            name = str(raw_name)
            if name in RESERVED_METRIC_NAMES:
                sanitized_metrics[name] = value
                continue
            candidate = value.get("score") if isinstance(value, dict) else value
            if not contract_failed and custom_metric_name_is_publishable(name) and score_value(candidate) is not None:
                sanitized_metrics[name] = value
        sanitized[field] = sanitized_metrics

    for raw_name, value in list(reward.items()):
        name = str(raw_name)
        if name in RESERVED_METRIC_NAMES or name.startswith("_"):
            continue
        if not custom_metric_name_is_publishable(name):
            sanitized.pop(raw_name, None)
            continue
        candidate = value.get("score") if isinstance(value, dict) else value
        if score_value(candidate) is None:
            continue
        if contract_failed:
            sanitized.pop(raw_name, None)

    details = reward.get("details")
    if isinstance(details, dict):
        sanitized["details"] = {
            str(raw_name): detail
            for raw_name, detail in details.items()
            if str(raw_name) in RESERVED_METRIC_NAMES or custom_metric_name_is_publishable(str(raw_name))
        }
    safe_details = sanitized.get("details")
    harbor_rewards = details.get("harbor_rewards") if isinstance(details, dict) else None
    if isinstance(harbor_rewards, dict):
        safe_harbor_rewards: dict[str, Any] = {}
        for raw_name, value in harbor_rewards.items():
            name = str(raw_name)
            if name in {"custom_metrics", "metrics"} and isinstance(value, dict):
                safe_harbor_rewards[name] = {
                    str(raw_metric): metric_value
                    for raw_metric, metric_value in value.items()
                    if str(raw_metric) in RESERVED_METRIC_NAMES
                    or (
                        not contract_failed
                        and custom_metric_name_is_publishable(str(raw_metric))
                        and score_value(metric_value.get("score") if isinstance(metric_value, dict) else metric_value)
                        is not None
                    )
                }
                continue
            if (
                name in RESERVED_METRIC_NAMES
                or name in {"reward", "metric_set", "metric_set_version"}
                or (not contract_failed and custom_metric_name_is_publishable(name))
            ):
                safe_harbor_rewards[name] = value
        safe_details = dict(safe_details) if isinstance(safe_details, dict) else {}
        safe_details["harbor_rewards"] = safe_harbor_rewards
        sanitized["details"] = safe_details

    custom_details = reward.get("custom_details")
    if isinstance(custom_details, dict):
        custom_metric_names = set(extract_custom_metrics(reward)) if not contract_failed else set()
        safe_custom_details = {
            str(raw_name): detail for raw_name, detail in custom_details.items() if str(raw_name) in custom_metric_names
        }
        if safe_custom_details:
            sanitized["custom_details"] = safe_custom_details
        else:
            sanitized.pop("custom_details", None)
    return sanitized


def _reward_publication_projection_is_safe(reward: dict[str, Any]) -> bool:
    """Check the same redacted envelope used by persisted reward artifacts."""
    clean_reward = _sanitize_reward_metric_surfaces(
        {key: value for key, value in reward.items() if not key.startswith("_")}
    )
    diagnostic_reward = (
        str(clean_reward.get("evaluation_status") or "").casefold() in {"error", "failed"}
        or overall_score(clean_reward) is None
    )
    max_str_len = REWARD_DIAGNOSTIC_STRING_MAX_CHARS if diagnostic_reward else None
    try:
        safe_reward = redact_sensitive_data(
            clean_reward,
            max_str_len=max_str_len,
        )
        _restore_custom_metric_scores(clean_reward, safe_reward, max_str_len=max_str_len)
        _restore_custom_metric_details(clean_reward, safe_reward, max_str_len=max_str_len)
        normalized, _invalid = _normalized_reward_numbers(
            safe_reward,
            _max_nodes=COLLECTED_REWARD_JSON_MAX_NODES,
        )
        _validate_generated_json_value(
            normalized,
            max_depth=REWARD_JSON_MAX_DEPTH,
            max_nodes=COLLECTED_REWARD_JSON_MAX_NODES,
            max_bytes=COLLECTED_REWARD_JSON_MAX_BYTES,
        )
    except (
        _RewardStructureLimitError,
        MemoryError,
        RecursionError,
        TypeError,
        UnicodeError,
        ValueError,
    ):
        return False
    return isinstance(normalized, dict)


def _mark_reward_collection_failure(reward: dict[str, Any], reason: str) -> None:
    reward["evaluation_status"] = "failed"
    reward["evaluation_errors"] = _merge_bounded_evaluation_errors(
        {"collector": reason},
        reward.get("evaluation_errors"),
    )


def _partition_scoreable_rewards(
    rewards: list[dict[str, Any]],
    *,
    integrity_errors: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Separate complete finite rewards from diagnostic-only reward artifacts."""
    scoreable: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    failed_trials: set[str] = set()
    for reward in rewards:
        if not _reward_identity_is_publishable(reward):
            _mark_reward_collection_failure(reward, UNSAFE_REWARD_IDENTITY_REASON)
        elif custom_metric_contract_error(reward):
            _mark_reward_collection_failure(reward, UNSAFE_CUSTOM_METRICS_REASON)
        elif not _reward_publication_projection_is_safe(reward):
            _mark_reward_collection_failure(reward, UNSAFE_REWARD_STRUCTURE_REASON)
        evaluation_failed = str(reward.get("evaluation_status") or "").casefold() in {"error", "failed"}
        if not evaluation_failed and overall_score(reward) is not None:
            scoreable.append(reward)
            continue
        # Judge/service failures are missing evaluations, while collector-invalid
        # identities, structures and numbers make the reward evidence untrustworthy.
        evaluation_errors = reward.get("evaluation_errors")
        if integrity_errors is not None and (
            not evaluation_failed or (isinstance(evaluation_errors, dict) and "collector" in evaluation_errors)
        ):
            integrity_errors.append(_unscoreable_reward_reason(reward))
        raw_trial = str(reward.get("_trial_name") or reward.get("_trial_root_name") or "unknown trial")
        if raw_trial in failed_trials:
            continue
        failed_trials.add(raw_trial)
        failure = {
            "trial": _published_trial_label(raw_trial, alias_ordinal=len(failures) + 1),
            "reason": _unscoreable_reward_reason(reward),
        }
        if reward.get("_trial_root_name"):
            failure["_trial_root_name"] = str(reward["_trial_root_name"])
        failures.append(failure)

    custom_names = {name for reward in scoreable for name in extract_custom_metrics(reward)}
    if len(custom_names) > MAX_CUSTOM_METRICS:
        if integrity_errors is not None:
            integrity_errors.append(UNSAFE_CUSTOM_METRIC_UNION_REASON)
        for reward in scoreable:
            _mark_reward_collection_failure(reward, UNSAFE_CUSTOM_METRIC_UNION_REASON)
            raw_trial = str(reward.get("_trial_name") or reward.get("_trial_root_name") or "unknown trial")
            if raw_trial in failed_trials:
                continue
            failed_trials.add(raw_trial)
            failure = {
                "trial": _published_trial_label(raw_trial, alias_ordinal=len(failures) + 1),
                "reason": UNSAFE_CUSTOM_METRIC_UNION_REASON,
            }
            if reward.get("_trial_root_name"):
                failure["_trial_root_name"] = str(reward["_trial_root_name"])
            failures.append(failure)
        scoreable = []
    return scoreable, failures


def _unscoreable_reward_reason(reward: dict[str, Any]) -> str:
    """Return a bounded, redacted diagnostic for an unscoreable reward."""
    fallback = UNSCOREABLE_NUMERIC_REWARD_REASON
    if str(reward.get("evaluation_status") or "").casefold() not in {"error", "failed"}:
        return fallback

    errors = reward.get("evaluation_errors")
    parts: list[str] = []
    if isinstance(errors, dict):
        for metric, reason in list(errors.items())[: len(DEFAULT_METRICS)]:
            safe_metric = _safe_diagnostic_text(metric, max_len=64)
            safe_reason = _safe_diagnostic_text(reason, max_len=512)
            if safe_reason:
                parts.append(
                    f"[environment] {safe_reason}"
                    if metric == "environment"
                    else f"{safe_metric or 'judge'}: {safe_reason}"
                )
    elif isinstance(errors, list):
        parts.extend(_safe_diagnostic_text(reason, max_len=512) for reason in errors[: len(DEFAULT_METRICS)])
        parts = [part for part in parts if part]
    elif errors not in (None, ""):
        safe_reason = _safe_diagnostic_text(errors, max_len=512)
        if safe_reason:
            parts.append(safe_reason)

    if not parts:
        return fallback
    prefix = (
        "Evaluation environment invalid: "
        if isinstance(errors, dict) and "environment" in errors
        else "Required judge evaluation failed: "
    )
    return _safe_diagnostic_text(prefix + "; ".join(parts), max_len=2048)


def _strip_attempt_suffix(value: str) -> str:
    """Remove SkillEvaluator per-attempt suffixes from a task/case identifier."""
    return re.sub(r"(?:[-_])attempt\d+$", "", value)


def _reward_identity_is_publishable(reward: dict[str, Any]) -> bool:
    """Validate the effective case identity before score aggregation."""
    if reward.get("_trusted_case_identity_unresolved") is True:
        return False
    entry_id = reward.get("entry_id")
    if entry_id not in (None, ""):
        return _identity_text_is_publishable(entry_id)
    trial_name = reward.get("_trial_name")
    if not isinstance(trial_name, str) or not trial_name:
        return False
    return _identity_text_is_publishable(trial_name.split("__", 1)[0])


def _strip_arm_suffix(value: str) -> str:
    """Remove SkillEvaluator dual-arm suffixes (-with-skill, -without-skill) from an identifier."""
    return re.sub(r"-(?:with|without)-skill$", "", value)


def _strip_arm_and_attempt_suffixes(value: str) -> str:
    """Remove at most one dual-arm suffix and one attempt suffix regardless of ordering."""
    attempt_stripped = _strip_attempt_suffix(value)
    if attempt_stripped != value:
        return _strip_arm_suffix(attempt_stripped)
    return _strip_attempt_suffix(_strip_arm_suffix(value))


def _canonical_case_id(
    value: str,
    expected_case_ids: set[str] | None = None,
    *,
    strip_arm: bool = True,
) -> str:
    """Normalize a task, trial, or entry identifier to its canonical case ID."""
    if not _identity_text_is_publishable(value):
        return ""
    if expected_case_ids and value in expected_case_ids:
        return value
    name_part = value.rpartition("/")[2] or value

    if expected_case_ids:
        raw_candidates = [
            name_part,
            _strip_attempt_suffix(name_part),
        ]
        if strip_arm:
            raw_candidates.extend(
                [
                    _strip_arm_suffix(name_part),
                    _strip_arm_and_attempt_suffixes(name_part),
                ]
            )
        candidates: list[str] = []
        seen: set[str] = set()
        for candidate in raw_candidates + [c.removeprefix("skillevaluator-") for c in raw_candidates]:
            if candidate and candidate not in seen:
                seen.add(candidate)
                candidates.append(candidate)

        for candidate in candidates:
            if candidate in expected_case_ids:
                return candidate

    return _strip_attempt_suffix(name_part)


def _normalize_expected_case_id_set(
    expected_case_ids: Iterable[str] | None,
) -> set[str] | None:
    """Normalize optional expected case IDs into a stripped string set."""
    if expected_case_ids is None:
        return None
    return {str(case_id).strip() for case_id in expected_case_ids if str(case_id).strip()}


def _entry_id(reward: dict[str, Any], expected_case_ids: set[str] | None = None) -> str:
    """Resolve the canonical case ID for a collected reward dictionary."""
    if reward.get("_trusted_case_identity_unresolved") is True:
        return "unknown"
    entry_id = reward.get("entry_id")
    if isinstance(entry_id, str) and entry_id:
        raw_entry_id = entry_id.strip()
        if reward.get("_authoritative_entry_id"):
            return raw_entry_id
        if not reward.get("_result_entry_id"):
            if expected_case_ids:
                if raw_entry_id in expected_case_ids:
                    return raw_entry_id
                stripped_attempt = _strip_attempt_suffix(raw_entry_id)
                if stripped_attempt in expected_case_ids:
                    return stripped_attempt
            else:
                return _strip_attempt_suffix(raw_entry_id)
        return _canonical_case_id(
            raw_entry_id,
            expected_case_ids,
            strip_arm=not bool(reward.get("_arm_suffix")),
        )
    trial_name = str(reward.get("_trial_name") or "")
    if trial_name:
        trial_prefix = trial_name.split("__", 1)[0]
        arm_suffix = str(reward.get("_arm_suffix") or "")
        if arm_suffix:
            attempt_stripped = _strip_attempt_suffix(trial_prefix)
            if attempt_stripped.endswith(arm_suffix):
                trial_prefix = attempt_stripped.removesuffix(arm_suffix)
        return _canonical_case_id(
            trial_prefix,
            expected_case_ids,
            strip_arm=not bool(arm_suffix),
        )
    return "unknown"


def _attempt_sort_key(reward: dict[str, Any]) -> tuple[int, int | str, str, str]:
    """Sort attempts by explicit attempt label, then Harbor start time."""
    trial_name = str(reward.get("_trial_name") or "")
    attempt_ordinal = _attempt_ordinal(reward)
    if attempt_ordinal is not None:
        return (0, attempt_ordinal, str(reward.get("_started_at") or ""), trial_name)
    started_at = str(reward.get("_started_at") or "")
    return (1 if started_at else 2, started_at, "", trial_name)


def _attempt_ordinal(reward: dict[str, Any]) -> int | None:
    """Return a carried ordinal or one unambiguous legacy suffix."""
    if (attempt_ordinal := _positive_attempt_ordinal(reward.get("_attempt_ordinal"))) is not None:
        return attempt_ordinal
    if reward.get("_trusted_task_selector") is not None:
        return None
    entry_id = reward.get("entry_id")
    if not isinstance(entry_id, str) or not entry_id:
        return None
    for key in ("_trial_root_name", "_trial_name"):
        trial_name = str(reward.get(key) or "")
        if trial_name == entry_id:
            continue
        match = re.fullmatch(
            r"(?P<base>.+?)(?:__|_)attempt0*(?P<ordinal>\d+)",
            trial_name,
            flags=re.IGNORECASE,
        )
        if not match:
            continue
        # Harbor 0.13 trial names embedded the logical task name immediately
        # before ``_attemptNNN`` (sometimes behind a generated job prefix).
        # Requiring that relationship preserves those artifacts without
        # interpreting an authored selector/display name such as
        # ``selector_attempt2`` as attempt two for an unrelated logical case.
        base = match.group("base")
        if base == entry_id or base.endswith((f"-{entry_id}", f"_{entry_id}")):
            return _positive_attempt_ordinal(match.group("ordinal"))
    return None


def _logical_attempt_rewards(rewards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse multi-step reward rows to one metric-bearing logical trial."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for index, reward in enumerate(rewards):
        root = str(reward.get("_trial_root_name") or reward.get("_trial_name") or f"__row_{index}")
        grouped.setdefault(root, []).append(reward)

    logical: list[dict[str, Any]] = []
    for root, rows in grouped.items():
        authoritative = next((row for row in rows if not row.get("_step_name")), None)
        if authoritative is not None or len(rows) == 1:
            logical.append(authoritative if authoritative is not None else rows[0])
            continue
        first = rows[0]
        standard_scores, metric_set, metrics = average_metrics(rows)
        custom_scores = _average_multistep_custom_metrics(rows)
        logical_reward: dict[str, Any] = {
            "entry_id": first.get("entry_id"),
            "_trial_name": root,
            "_trial_root_name": root,
            "_started_at": first.get("_started_at"),
            "_logical_attempt_sentinel": _LOGICAL_ATTEMPT_SENTINEL,
            "_logical_mixed_contracts": rewards_have_mixed_metric_contracts(rows),
        }
        if first.get("_trusted_task_selector") is not None:
            logical_reward["_trusted_task_selector"] = first["_trusted_task_selector"]
        for key in _COLLECTOR_IDENTITY_KEYS:
            if key in first:
                logical_reward[key] = first[key]
        if (attempt_ordinal := _attempt_ordinal(first)) is not None:
            logical_reward["_attempt_ordinal"] = attempt_ordinal
        if metric_set:
            logical_reward["metric_set"] = metric_set
        for metric in metrics:
            if metric in standard_scores:
                logical_reward[metric] = standard_scores[metric]
        for metric in not_applicable_metrics(rows, metrics):
            mark_not_applicable(logical_reward, metric, shared_not_applicable_reason(rows, metric))
        logical_reward.update(custom_scores)
        if custom_scores:
            logical_reward["custom_metrics"] = custom_scores
        if (overall := _average_overall(rows)) is not None:
            logical_reward["overall"] = overall
            logical_reward["_logical_overall"] = overall
        logical_policy, policy_ambiguous = _score_policy_for_rewards(rows, metrics)
        if not policy_ambiguous:
            logical_reward["score_policy"] = logical_policy
        if logical_policy == "mixed-score-policies":
            logical_reward.pop("overall", None)
            logical_reward.pop("_logical_overall", None)
        if any(row.get("_has_trajectory") for row in rows):
            logical_reward["_has_trajectory"] = True
        # Keep every step's judge models so lift can spot a judge fallback in any step.
        judge_models = {
            metric: sorted(models)
            for metric in _LLM_JUDGE_METRICS
            if (models := set().union(*(_reward_judge_models(row, metric) for row in rows)))
        }
        if judge_models:
            logical_reward["_judge_models"] = judge_models
        security_shortfalls = [
            verdict
            for row in rows
            if (verdict := attempt_verdict(_overall_score(row), 0.5, reward=row)).security_clean is False
        ]
        if security_shortfalls and all(verdict.security_exempt for verdict in security_shortfalls):
            message = next(
                (verdict.security_message for verdict in security_shortfalls if verdict.security_message), None
            )
            logical_reward["details"] = {
                "security": {
                    "supported": False,
                    "findings": [
                        {
                            "type": "unsupported_tool_wrapper",
                            "score_impact": True,
                            "message": message,
                        }
                    ]
                    if message
                    else [],
                }
            }
        logical.append(logical_reward)
    return logical


def harbor_job_passed(job_dir: Path, pass_threshold: float) -> bool:
    """Return whether a complete logical attempt meets the required checks.

    This deliberately shares collection's failure filtering and multi-step
    reward precedence. A root Harbor ``result.json`` reward is authoritative;
    step rewards are averaged only when Harbor did not persist one.
    """
    job_ok, _ = validate_harbor_job_result(job_dir / "result.json")
    trial_failures = _extract_trial_failures(job_dir)
    if not job_ok and not _can_preserve_partial_rewards(job_dir, trial_failures):
        return False
    rewards, _ = _partition_scoreable_rewards(_extract_rewards(job_dir))
    return any(
        attempt_verdict(
            _overall_score(reward),
            pass_threshold,
            reward=reward,
        ).passed
        for reward in _logical_attempt_rewards(rewards)
    )


def _wilson_score_interval(successes: int, total: int) -> dict[str, Any] | None:
    """Return a two-sided 95% Wilson score interval for a binomial rate."""
    if total <= 0 or successes < 0 or successes > total:
        return None

    # Standard-normal 97.5th percentile for a two-sided 95% interval.
    z = 1.959963984540054
    proportion = successes / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = (proportion + z_squared / (2.0 * total)) / denominator
    margin = z * math.sqrt((proportion * (1.0 - proportion) + z_squared / (4.0 * total)) / total) / denominator
    return {
        "method": "wilson_score",
        "confidence_level": 0.95,
        # At the mathematical endpoints, ``center +/- margin`` can leave a
        # one-ulp residual on the wrong side of the observed proportion.  Pin
        # those endpoints exactly so the reported interval contains 0 and 1.
        "lower": 0.0 if successes == 0 else max(0.0, center - margin),
        "upper": 1.0 if successes == total else min(1.0, center + margin),
    }


def _mcnemar_exact_probability(with_only_pass: int, without_only_pass: int) -> Fraction:
    """Return the exact two-sided McNemar probability as a rational number."""
    discordant = with_only_pass + without_only_pass
    if discordant == 0:
        return Fraction(1, 1)

    tail = min(with_only_pass, without_only_pass)
    # Either balanced split covers at least half of the symmetric binomial
    # distribution, so the doubled tail is exactly one after clamping.  This
    # also avoids constructing thousands of huge coefficients for an obvious
    # result such as 10,000 versus 10,000 discordant outcomes.
    if tail == discordant // 2:
        return Fraction(1, 1)

    coefficient = 1
    lower_tail = 1
    for count in range(1, tail + 1):
        coefficient = coefficient * (discordant - count + 1) // count
        lower_tail += coefficient
    return min(Fraction(1, 1), Fraction(2 * lower_tail, 1 << discordant))


def _probability_float(probability: Fraction) -> float | None:
    """Return a nonzero float approximation, or None when conversion underflows."""
    approximate = float(probability)
    return approximate if approximate > 0.0 or probability == 0 else None


def _probability_text(probability: Fraction) -> str:
    """Return a bounded nonzero decimal representation for an exact probability."""
    approximate = _probability_float(probability)
    # Positive subnormal floats have too few significant bits for the requested
    # decimal precision, so format them from the exact ratio below as well.
    if approximate is not None and (probability == 0 or approximate >= sys.float_info.min):
        return format(approximate, ".10g")

    # ``Decimal(numerator) / Decimal(denominator)`` both scales with the full
    # integer width and underflows at Decimal's default Emin.  For probabilities
    # already below binary-float range, derive a scientific mantissa from the
    # integer logarithms instead.  The work and output size are bounded by the
    # operands' bit lengths, and a nonzero Fraction can never be rendered as 0.
    log10_probability = (math.log2(probability.numerator) - math.log2(probability.denominator)) * math.log10(2.0)
    exponent = math.floor(log10_probability)
    mantissa = 10.0 ** (log10_probability - exponent)
    mantissa_text = format(mantissa, ".10g")
    if mantissa_text == "10":
        mantissa_text = "1"
        exponent += 1
    return f"{mantissa_text}e{exponent:+d}"


_MAX_EXACT_PROBABILITY_INTEGER_DIGITS = 4_300
_MAX_UNPAIRED_CASE_ID_SAMPLE = 64


def _decimal_digit_count(value: int) -> int:
    """Count base-10 digits without invoking CPython's guarded int-to-string path."""
    value = abs(value)
    if value == 0:
        return 1

    estimate = max(1, int((value.bit_length() - 1) * math.log10(2)) + 1)
    lower_bound = 10 ** (estimate - 1)
    while value < lower_bound:
        estimate -= 1
        lower_bound //= 10
    while value >= lower_bound * 10:
        estimate += 1
        lower_bound *= 10
    return estimate


def _probability_exact(probability: Fraction) -> str | None:
    """Return a bounded reduced rational, or None when decimal rendering is unsafe."""
    active_limit = sys.get_int_max_str_digits()
    render_limit = (
        min(_MAX_EXACT_PROBABILITY_INTEGER_DIGITS, active_limit)
        if active_limit > 0
        else _MAX_EXACT_PROBABILITY_INTEGER_DIGITS
    )
    if max(_decimal_digit_count(probability.numerator), _decimal_digit_count(probability.denominator)) > (render_limit):
        return None
    try:
        if probability.denominator == 1:
            return str(probability.numerator)
        return f"{probability.numerator}/{probability.denominator}"
    except ValueError:
        # The interpreter-wide limit can change between the digit check and
        # rendering. Treat that race like any other bounded omission.
        return None


def _exact_probability_fields(field: str, probability: Fraction) -> dict[str, Any]:
    """Serialize exact probability diagnostics without changing process-wide safety limits."""
    exact = _probability_exact(probability)
    fields: dict[str, Any] = {field: exact, f"{field}_omitted": exact is None}
    if exact is None:
        fields[f"{field}_omitted_reason"] = "decimal_digit_limit"
    return fields


def _mcnemar_exact_p_value(with_only_pass: int, without_only_pass: int) -> float | None:
    """Return the two-sided exact McNemar p-value, or None on float underflow."""
    return _probability_float(_mcnemar_exact_probability(with_only_pass, without_only_pass))


def _minimum_attainable_mcnemar_probability(discordant: int) -> Fraction:
    """Return the smallest two-sided exact probability attainable for this pair count."""
    if discordant <= 1:
        return Fraction(1, 1)
    return Fraction(2, 1 << discordant)


def _minimum_attainable_mcnemar_p_value(discordant: int) -> float | None:
    """Return the smallest two-sided exact p-value attainable for this pair count."""
    return _probability_float(_minimum_attainable_mcnemar_probability(discordant))


def _pass_rate_delta(with_skill: dict[str, Any], without_skill: dict[str, Any]) -> float:
    """Return the legacy delta contract derived from persisted rounded rates."""
    return round(float(with_skill.get("rate", 0.0) or 0.0) - float(without_skill.get("rate", 0.0) or 0.0), 4)


def _count_derived_pass_rate_delta(with_skill: dict[str, Any], without_skill: dict[str, Any]) -> float:
    """Return the corrected arm-level delta derived directly from pass counts."""
    with_total = int(with_skill.get("total_cases", 0) or 0)
    without_total = int(without_skill.get("total_cases", 0) or 0)
    if with_total > 0 and without_total > 0:
        with_rate = int(with_skill.get("passed_cases", 0) or 0) / with_total
        without_rate = int(without_skill.get("passed_cases", 0) or 0) / without_total
        return round(with_rate - without_rate, 4)
    return _pass_rate_delta(with_skill, without_skill)


def _paired_pass_comparison(
    with_skill: dict[str, Any],
    without_skill: dict[str, Any],
) -> dict[str, Any]:
    """Compare pass@k outcomes for matching cases across both evaluation arms."""
    with_cases = with_skill.get("_pairing_cases", with_skill.get("cases"))
    without_cases = without_skill.get("_pairing_cases", without_skill.get("cases"))
    if not isinstance(with_cases, dict) or not isinstance(without_cases, dict):
        return {"pairing_status": "unavailable", "paired_cases": 0}

    with_expected = {str(case_id): case for case_id, case in with_cases.items() if not case.get("extra_case")}
    without_expected = {str(case_id): case for case_id, case in without_cases.items() if not case.get("extra_case")}
    common_ids = sorted(set(with_expected) & set(without_expected))
    with_only_ids = sorted(set(with_expected) - set(without_expected))
    without_only_ids = sorted(set(without_expected) - set(with_expected))

    with_total = int(with_skill.get("total_cases", 0) or 0)
    without_total = int(without_skill.get("total_cases", 0) or 0)
    unidentified_with = max(0, with_total - len(with_expected))
    unidentified_without = max(0, without_total - len(without_expected))
    complete = (
        bool(common_ids)
        and not with_only_ids
        and not without_only_ids
        and unidentified_with == 0
        and unidentified_without == 0
        and len(common_ids) == with_total == without_total
    )

    outcomes = {
        "both_pass": 0,
        "with_skill_only_pass": 0,
        "without_skill_only_pass": 0,
        "neither_pass": 0,
    }
    for case_id in common_ids:
        with_passed = bool(with_expected[case_id].get("passed"))
        without_passed = bool(without_expected[case_id].get("passed"))
        if with_passed and without_passed:
            outcomes["both_pass"] += 1
        elif with_passed:
            outcomes["with_skill_only_pass"] += 1
        elif without_passed:
            outcomes["without_skill_only_pass"] += 1
        else:
            outcomes["neither_pass"] += 1

    paired_cases = len(common_ids)
    paired_delta = (
        (outcomes["with_skill_only_pass"] - outcomes["without_skill_only_pass"]) / paired_cases
        if paired_cases
        else None
    )
    result: dict[str, Any] = {
        "pairing_status": "complete" if complete else ("partial" if common_ids else "unavailable"),
        "paired_cases": paired_cases,
        "with_skill_unpaired_case_count": len(with_only_ids),
        "without_skill_unpaired_case_count": len(without_only_ids),
        "with_skill_unpaired_case_ids": with_only_ids[:_MAX_UNPAIRED_CASE_ID_SAMPLE],
        "without_skill_unpaired_case_ids": without_only_ids[:_MAX_UNPAIRED_CASE_ID_SAMPLE],
        "with_skill_unpaired_case_ids_truncated": len(with_only_ids) > _MAX_UNPAIRED_CASE_ID_SAMPLE,
        "without_skill_unpaired_case_ids_truncated": len(without_only_ids) > _MAX_UNPAIRED_CASE_ID_SAMPLE,
        "with_skill_unidentified_cases": unidentified_with,
        "without_skill_unidentified_cases": unidentified_without,
        **outcomes,
        "discordant_cases": outcomes["with_skill_only_pass"] + outcomes["without_skill_only_pass"],
        "paired_rate_delta": paired_delta,
    }
    if complete:
        discordant = result["discordant_cases"]
        exact_probability = _mcnemar_exact_probability(
            outcomes["with_skill_only_pass"],
            outcomes["without_skill_only_pass"],
        )
        minimum_attainable_probability = _minimum_attainable_mcnemar_probability(discordant)
        exact_probability_float = _probability_float(exact_probability)
        minimum_attainable_float = _probability_float(minimum_attainable_probability)
        exact_probability_text = _probability_text(exact_probability)
        minimum_attainable_text = (
            exact_probability_text
            if minimum_attainable_probability == exact_probability
            else _probability_text(minimum_attainable_probability)
        )
        result["mcnemar_exact"] = {
            "method": "two_sided_exact_binomial",
            "null_hypothesis": "equal marginal pass probabilities",
            "p_value": exact_probability_float,
            "p_value_text": exact_probability_text,
            **_exact_probability_fields("p_value_exact", exact_probability),
            "p_value_numeric_underflow": exact_probability_float is None,
            "minimum_attainable_p_value": minimum_attainable_float,
            "minimum_attainable_p_value_text": minimum_attainable_text,
            **_exact_probability_fields(
                "minimum_attainable_p_value_exact",
                minimum_attainable_probability,
            ),
            "minimum_attainable_p_value_numeric_underflow": minimum_attainable_float is None,
            "resolution_limited_at_alpha_0_05": minimum_attainable_probability > Fraction(1, 20),
        }
    return result


def _public_pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Remove collector-only pairing state from a pass summary."""
    return {key: value for key, value in summary.items() if not key.startswith("_")}


def _partial_pass_summary(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        **summary,
        "failed_cases": summary["_resolved_failed_cases"],
        "unresolved_cases": summary["total_cases"] - summary["passed_cases"] - summary["_resolved_failed_cases"],
        "rate": None,
        "rate_interval": None,
    }


def _unscored_attempts_before_first_pass(
    first_pass: int,
    scored_ordinals: set[int],
    recovered_ordinals: set[int],
    admitted_ordinals: set[int] | None,
) -> int:
    """Count attempt slots up to the first pass that produced no scored result.

    Stop-on-pass skips only the attempts after the first pass. A slot at or
    before it ran (or was owed) and has no score, so it failed rather than
    being skipped. Slots the budget never admitted are not owed.
    """
    covered = scored_ordinals | recovered_ordinals
    if admitted_ordinals is not None:
        return sum(1 for ordinal in admitted_ordinals if ordinal <= first_pass and ordinal not in covered)
    return first_pass - sum(1 for ordinal in covered if 1 <= ordinal <= first_pass)


def _pass_summary(
    rewards: list[dict[str, Any]],
    *,
    n_attempts: int,
    pass_threshold: float,
    stop_on_pass: bool = False,
    expected_cases: int | None,
    expected_case_ids: list[str] | None = None,
    expected_attempts_by_case: Mapping[str, int] | None = None,
    expected_attempt_ordinals_by_case: Mapping[str, set[int]] | None = None,
    recovered_attempts: list[dict[str, Any]] | None = None,
    scorer: Callable[[dict[str, Any]], float | None] | None = None,
    shared_metrics_by_case: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Summarize pass@k using SkillEvaluator continuous reward scores.

    *scorer* replaces the trial's own overall score; the cross-arm pass
    comparison uses it to score both arms on the metrics both scored.
    """
    score_of = scorer or _overall_score
    expected_ids = _validated_expected_case_ids(expected_case_ids)
    expected_id_set = set(expected_ids) if expected_ids else None
    grouped: dict[str, list[tuple[dict[str, Any], float]]] = {}
    correct_answers = 0
    scored_answers = 0
    security_clean_count = 0
    scored_security = 0
    for reward in _logical_attempt_rewards(rewards):
        entry_id = _entry_id(reward, expected_id_set)
        applicable_metrics = shared_metrics_by_case.get(entry_id) if shared_metrics_by_case is not None else None
        verdict = attempt_verdict(None, pass_threshold, reward=reward, applicable_metrics=applicable_metrics)
        if expected_id_set is None or entry_id in expected_id_set:
            if verdict.correct_answer is not None:
                scored_answers += 1
                correct_answers += int(verdict.correct_answer)
            if verdict.security_clean is not None:
                scored_security += 1
                security_clean_count += int(verdict.security_clean or verdict.security_exempt)
        overall = score_of(reward)
        if overall is None:
            continue
        grouped.setdefault(entry_id, []).append((reward, overall))

    cases: dict[str, Any] = {}
    pairing_cases: dict[str, dict[str, Any]] = {}
    passed_cases = 0
    scored_cases = 0
    resolved_failed_cases = 0
    required_checks_passed = 0
    wrong_answer_cases = 0
    security_failed_cases = 0
    attempts_used = 0
    extra_case_ids: list[str] = []

    case_order = expected_ids or sorted(grouped)
    if expected_ids:
        extra_case_ids = sorted(entry_id for entry_id in grouped if entry_id not in expected_id_set)
        case_order = [*case_order, *extra_case_ids]

    published_case_ids = set(case_order[:PUBLISHED_CASE_DETAILS_MAX])
    published_attempt_details = 0
    recovered_by_case: dict[str, list[dict[str, Any]]] = {}
    for item in recovered_attempts or []:
        recovered_case = item["case_id"]
        if isinstance(recovered_case, str):
            recovered_by_case.setdefault(recovered_case, []).append(item)

    for entry_id in case_order:
        attempts = grouped.get(entry_id, [])
        attempt_rows: list[dict[str, Any]] = []
        attempt_passes: list[dict[str, bool]] = []
        attempt_verdicts = []
        best_score: float | None = None
        first_pass_attempt: int | None = None
        scored_ordinals: set[int] = set()
        for idx, (reward, overall) in enumerate(sorted(attempts, key=lambda item: _attempt_sort_key(item[0])), start=1):
            idx = _attempt_ordinal(reward) or idx
            scored_ordinals.add(idx)
            score = round(overall, 4)
            applicable_metrics = shared_metrics_by_case.get(entry_id) if shared_metrics_by_case is not None else None
            verdict = attempt_verdict(
                score,
                pass_threshold,
                reward=reward,
                applicable_metrics=applicable_metrics,
            )
            attempt_verdicts.append(verdict)
            passed = verdict.passed
            attempt_passes.append({"passed": passed, "required_failure": verdict.required_failure})
            if passed and first_pass_attempt is None:
                first_pass_attempt = idx
            best_score = score if best_score is None else max(best_score, score)
            if (
                entry_id in published_case_ids
                and len(attempt_rows) < PUBLISHED_ATTEMPT_DETAILS_PER_CASE_MAX
                and published_attempt_details < PUBLISHED_ATTEMPT_DETAILS_MAX
            ):
                attempt_rows.append(
                    {
                        "attempt": idx,
                        "trial": _published_trial_label(reward.get("_trial_name", "")),
                        "score": score,
                        "passed": passed,
                        "goal_accuracy": scored_goal_accuracy(reward),
                        "reason": verdict.reason,
                        "warnings": list(verdict.warnings),
                        "security_clean": verdict.security_clean,
                        "security_score": verdict.security_score,
                        "security_message": verdict.security_message,
                        "security_exempt": verdict.security_exempt,
                        "required_failure": verdict.required_failure,
                    }
                )
                published_attempt_details += 1

        case_passed = first_pass_attempt is not None
        is_expected_case = expected_id_set is None or entry_id in expected_id_set
        if case_passed and is_expected_case:
            passed_cases += 1
        if attempts and is_expected_case:
            scored_cases += 1
            wrong_answer_failed = any(verdict.correct_answer is False for verdict in attempt_verdicts)
            security_failed = any(
                verdict.security_clean is False and not verdict.security_exempt for verdict in attempt_verdicts
            )
            required_checks_passed += int(not wrong_answer_failed and not security_failed)
            wrong_answer_cases += int(wrong_answer_failed)
            security_failed_cases += int(security_failed)
        if is_expected_case:
            attempts_used += len(attempts)
        case_recovered = recovered_by_case.get(entry_id, [])
        recovered_count = len(case_recovered)
        recovered_transient = sum(item.get("exception_type") in _TRANSIENT_RECOVERY_TYPES for item in case_recovered)
        expected_attempt_count = (
            expected_attempts_by_case.get(entry_id, n_attempts) if expected_attempts_by_case is not None else n_attempts
        )
        unscored = max(0, expected_attempt_count - len(attempts) - recovered_count)
        missing = unscored
        if stop_on_pass and first_pass_attempt is not None:
            # Only attempts after the first pass were skipped on purpose. An unscored
            # attempt before it failed, and must not be hidden behind the pass.
            missing = min(
                unscored,
                _unscored_attempts_before_first_pass(
                    first_pass_attempt,
                    scored_ordinals,
                    {item["attempt"] for item in case_recovered if type(item["attempt"]) is int},
                    (expected_attempt_ordinals_by_case or {}).get(entry_id),
                ),
            )
        skipped = unscored - missing
        if is_expected_case and attempts and not case_passed and missing == 0:
            resolved_failed_cases += 1

        # Every attempt, also past the published caps: pass^k counts all k of them.
        pairing_cases[entry_id] = {
            "passed": case_passed,
            "extra_case": not is_expected_case,
            "attempts": attempt_passes,
        }
        if entry_id in published_case_ids:
            cases[entry_id] = {
                "passed": case_passed,
                "first_pass_attempt": first_pass_attempt,
                "attempts_used": len(attempts),
                "attempts_recovered": recovered_count,
                **({"attempts_recovered_transient": recovered_transient} if recovered_transient else {}),
                "attempts_skipped": skipped,
                "attempts_missing": missing,
                "best_score": round(best_score, 4) if best_score is not None else None,
                "attempts": attempt_rows,
                "reason": next((verdict.reason for verdict in attempt_verdicts if not verdict.passed), None),
                "warnings": list(
                    dict.fromkeys(warning for verdict in attempt_verdicts for warning in verdict.warnings)
                ),
                "attempt_details_total": len(attempts),
                "attempt_details_shown": len(attempt_rows),
                "attempt_details_truncated": len(attempt_rows) < len(attempts),
            }
            if not is_expected_case:
                cases[entry_id]["extra_case"] = True

    if expected_ids:
        total_cases = len(expected_ids)
    elif expected_cases is not None:
        total_cases = expected_cases
    else:
        total_cases = len(grouped)
    failed_cases = max(0, total_cases - passed_cases)
    rate = round(passed_cases / total_cases, 4) if total_cases else 0.0
    rate_interval = _wilson_score_interval(passed_cases, total_cases)

    max_attempts_possible = (
        sum(expected_attempts_by_case.values()) if expected_attempts_by_case is not None else total_cases * n_attempts
    )
    return {
        "k": n_attempts,
        "pass_threshold": pass_threshold,
        "correct_answers": {"correct": correct_answers, "scored": scored_answers},
        "required_checks": {
            "passed": required_checks_passed,
            "scored": scored_cases,
            "wrong_answer": wrong_answer_cases,
            "security": security_failed_cases,
        },
        "security_clean": {"clean": security_clean_count, "scored": scored_security},
        "stop_on_pass": stop_on_pass,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "total_cases": total_cases,
        "rate": rate,
        "rate_interval": rate_interval,
        "attempts_used": attempts_used,
        "max_attempts_possible": max_attempts_possible,
        "avg_attempts_used": round(attempts_used / total_cases, 4) if total_cases else 0.0,
        "extra_case_count": len(extra_case_ids),
        "extra_cases": extra_case_ids[:PUBLISHED_CASE_ID_DIAGNOSTIC_SAMPLE_MAX],
        "extra_cases_truncated": len(extra_case_ids) > PUBLISHED_CASE_ID_DIAGNOSTIC_SAMPLE_MAX,
        "case_details_total": len(case_order),
        "case_details_shown": len(cases),
        "case_details_truncated": len(cases) < len(case_order),
        "case_details_limit": PUBLISHED_CASE_DETAILS_MAX,
        "cases": cases,
        "_pairing_cases": pairing_cases,
        "_resolved_failed_cases": resolved_failed_cases,
    }


PASS_LIFT_BASIS_SHARED_METRICS = "shared_metrics"


def _case_scored_metrics(rewards: list[dict[str, Any]], expected_id_set: set[str] | None) -> dict[str, set[str]]:
    """The metrics each case scored with a number in at least one attempt."""
    scored: dict[str, set[str]] = {}
    for reward in _logical_attempt_rewards(rewards):
        _, metrics = metric_set_for_reward(reward)
        if metrics:
            case_metrics = scored.setdefault(_entry_id(reward, expected_id_set), set())
            case_metrics.update(metric for metric in metrics if metric_value(reward, metric) is not None)
    return scored


def _shared_metric_scorer(
    shared_by_case: Mapping[str, set[str]],
    fallback: set[str],
    expected_id_set: set[str] | None,
) -> Callable[[dict[str, Any]], float | None]:
    """Apply the trial's score policy to the metrics both arms can compare."""

    def score(reward: dict[str, Any]) -> float | None:
        own_score = _overall_score(reward)
        if own_score is None:
            return None
        _, metrics = metric_set_for_reward(reward)
        if not metrics:
            return own_score
        shared = shared_by_case.get(_entry_id(reward, expected_id_set), fallback)
        not_applicable = {metric for metric in metrics if metric_is_not_applicable(reward, metric)}
        excluded = set(metrics) - shared - not_applicable
        if not excluded:
            # Complete unchanged bases retain historical policies and Harbor's
            # authoritative logical overall, including mixed-step rewards.
            return own_score
        if reward.get("_logical_attempt_sentinel") is _LOGICAL_ATTEMPT_SENTINEL and reward.get(
            "_logical_mixed_contracts"
        ):
            # A mixed-step overall cannot be reconstructed on a smaller basis.
            return None
        scores: dict[str, float] = {}
        for metric in metrics:
            if metric not in shared:
                continue
            value = metric_value(reward, metric)
            if value is not None:
                scores[metric] = value
            elif metric not in not_applicable:
                return None
        policy, _ = _score_policy_for_rewards([reward], metrics)
        if policy == LEGACY_SCORE_POLICY:
            return round(sum(scores.values()) / len(scores), 4) if scores else None
        if policy == score_policy_for_metrics(metrics):
            return overall_score_from_metrics(scores, metrics, not_applicable=not_applicable | excluded)
        return None

    return score


def _shared_metric_pass_lift(
    treatment_rewards: list[dict[str, Any]],
    control_rewards: list[dict[str, Any]],
    *,
    n_attempts: int,
    pass_threshold: float,
    stop_on_pass: bool,
    expected_cases: int | None,
    expected_case_ids: list[str] | None,
) -> dict[str, Any]:
    """Compare two arms' pass@k on the metrics both arms scored.

    An arm without the skill under test records ``skill_execution`` and
    ``skill_efficiency`` as not applicable. Its own pass flags leave them out,
    while the skill arm's include them, so comparing each arm's own pass rate
    credits skill activation alone. Here each case is scored on the metrics both
    arms scored for it (a case only one arm has uses the metrics both arms
    scored anywhere), so the delta, the paired counts and McNemar compare the
    same metrics. Each arm's own pass@k is unchanged.
    """
    expected_ids = _validated_expected_case_ids(expected_case_ids)
    expected_id_set = set(expected_ids) if expected_ids else None
    treatment_scored = _case_scored_metrics(treatment_rewards, expected_id_set)
    control_scored = _case_scored_metrics(control_rewards, expected_id_set)
    paired_cases = set(treatment_scored) & set(control_scored)
    shared_by_case = {case: treatment_scored[case] & control_scored[case] for case in paired_cases}
    judge_mixed = _judge_mixed_cases(treatment_rewards, control_rewards, expected_id_set)
    for metric, cases in judge_mixed.items():
        for case in cases & paired_cases:
            shared_by_case[case].discard(metric)
    fallback = set().union(*treatment_scored.values()) & set().union(*control_scored.values())
    shared_metrics_by_case = {
        case: shared_by_case.get(case, fallback) for case in set(treatment_scored) | set(control_scored)
    }
    excluded_metrics = set(judge_mixed).union(*(treatment_scored[case] ^ control_scored[case] for case in paired_cases))
    scorer = _shared_metric_scorer(shared_by_case, fallback, expected_id_set)
    summaries = [
        _pass_summary(
            rewards,
            n_attempts=n_attempts,
            pass_threshold=pass_threshold,
            stop_on_pass=stop_on_pass,
            expected_cases=expected_cases,
            expected_case_ids=expected_case_ids,
            scorer=scorer,
            shared_metrics_by_case=shared_metrics_by_case,
        )
        for rewards in (treatment_rewards, control_rewards)
    ]
    treatment, control = summaries
    return {
        "with_skill": treatment.get("rate", 0.0),
        "without_skill": control.get("rate", 0.0),
        "delta": _pass_rate_delta(treatment, control),
        "count_derived_delta": _count_derived_pass_rate_delta(treatment, control),
        "passed_cases_delta": int(treatment.get("passed_cases", 0)) - int(control.get("passed_cases", 0)),
        "paired_comparison": _paired_pass_comparison(treatment, control),
        "basis": PASS_LIFT_BASIS_SHARED_METRICS,
        # Metrics one arm did not score, or whose judge models differed on some cases.
        "excluded_metrics": [
            *(metric for metric in DISPLAY_METRICS if metric in excluded_metrics),
            *sorted(excluded_metrics - set(DISPLAY_METRICS)),
        ],
        **({"judge_mixed_cases": {metric: len(cases) for metric, cases in judge_mixed.items()}} if judge_mixed else {}),
        "with_skill_passed_cases": int(treatment.get("passed_cases", 0)),
        "without_skill_passed_cases": int(control.get("passed_cases", 0)),
        "total_cases": int(treatment.get("total_cases", 0)),
    }


_LLM_JUDGE_METRICS = ("accuracy", "goal_accuracy", "behavior_check")


def _harbor_multi_step_reward_strategy(result: dict[str, Any]) -> str | None:
    """Read the strategy NeMo Gym reported, else the task's when its staged configuration is still available."""
    gym = result.get("nemo_gym")
    if result.get("execution_backend") == "nemo-gym" and isinstance(gym, dict):
        strategy = gym.get("turn_reward_strategy")
        return strategy if isinstance(strategy, str) and strategy in {"final", "mean"} else None
    config = result.get("config")
    task = config.get("task") if isinstance(config, dict) else None
    paths = {
        value["path"].strip()
        for value in (result.get("task_id"), task)
        if isinstance(value, dict) and isinstance(value.get("path"), str) and value["path"].strip()
    }
    if len(paths) != 1:
        return None
    task_toml = Path(paths.pop()) / "task.toml"
    if task_toml.is_symlink() or not task_toml.is_file():
        return None
    raw_toml = _read_bounded_text(task_toml)
    if raw_toml is None:
        return None
    try:
        import tomllib

        strategy = tomllib.loads(raw_toml).get("multi_step_reward_strategy", "mean")
    except (ValueError, TypeError):
        return None
    return strategy if isinstance(strategy, str) and strategy in {"final", "mean"} else None


def _merge_constituent_judge_models(data: dict[str, Any], result: dict[str, Any], trial_root: Path) -> None:
    """Keep the scoring steps' judges without replacing Harbor's aggregate scores."""
    names = _valid_step_result_names(result.get("step_results"))
    if names is None:
        return
    steps = result["step_results"]
    strategy = _harbor_multi_step_reward_strategy(result)
    metrics = _standard_reward_metrics(data)
    # Older artifacts can omit task configuration. Infer FINAL only when the
    # authoritative scores distinguish it from MEAN; retain all judges otherwise.
    if strategy is None and metrics:
        matches = _standard_aggregate_matches_harbor_strategy
        if matches(data, steps, metrics, strategy="final") and not matches(data, steps, metrics, strategy="mean"):
            strategy = "final"
    if strategy == "final":
        names, steps = names[-1:], steps[-1:]
    models: dict[str, set[str]] = {metric: set() for metric in _LLM_JUDGE_METRICS}
    for name, step in zip(names, steps, strict=True):
        verifier = step.get("verifier_result")
        embedded = verifier.get("rewards") if isinstance(verifier, dict) else None
        row = dict(embedded) if isinstance(embedded, dict) else {}
        verifier_dir = trial_root / "steps" / name / "verifier"
        if _safe_trial_path_component(name) == name and _path_is_within(verifier_dir, trial_root):
            _merge_reward_sidecars(row, verifier_dir)
        for metric, values in models.items():
            values.update(_reward_judge_models(row, metric))
    carried = {metric: sorted(values) for metric, values in models.items() if values}
    if carried:
        data["_judge_models"] = carried
        # Details survive publication; private collector fields do not.
        details = data.setdefault("details", {})
        for metric, values in carried.items():
            details[metric] = {"judge_models": values}


def _reward_judge_models(reward: dict[str, Any], metric: str) -> set[str]:
    """Return the judge models that scored ``metric`` in one reward row.

    A RAGAS score is tagged ``"<model> (ragas)"`` so it never pairs with a
    prompt-judge score from the same model. A multi-step logical reward carries
    its steps' models in ``_judge_models``.
    """
    carried = reward.get("_judge_models")
    if isinstance(carried, dict):
        models = carried.get(metric)
        return {model for model in models if isinstance(model, str) and model} if isinstance(models, list) else set()
    details = reward.get("details")
    detail = details.get(metric) if isinstance(details, dict) else None
    if isinstance(detail, dict) and isinstance(detail.get("judge_models"), list):
        return {model for model in detail["judge_models"] if isinstance(model, str) and model}
    model = detail.get("judge_model_used") if isinstance(detail, dict) else None
    if not isinstance(model, str) or not model:
        return set()
    # RAGAS and the prompt judge score differently with the same model, so a mix of the two must not pair.
    return {f"{model} (ragas)" if detail.get("method") == "ragas" else model}


def _judge_models_by_case(
    rewards: list[dict[str, Any]], metric: str, expected_case_ids: set[str] | None
) -> dict[str, set[str]]:
    """Map each case to the judge models that scored ``metric`` in these rewards."""
    models: dict[str, set[str]] = {}
    for reward in rewards:
        if reward_models := _reward_judge_models(reward, metric):
            models.setdefault(_entry_id(reward, expected_case_ids), set()).update(reward_models)
    return models


def _metric_average_excluding(
    rewards: list[dict[str, Any]], metric: str, excluded_cases: set[str], expected_case_ids: set[str] | None
) -> float | None:
    kept = [reward for reward in rewards if _entry_id(reward, expected_case_ids) not in excluded_cases]
    return average_metrics(kept)[0].get(metric)


def _judge_mixed_cases(
    with_rewards: list[dict[str, Any]], without_rewards: list[dict[str, Any]], expected_case_ids: set[str] | None
) -> dict[str, set[str]]:
    """Map each judge metric to the cases whose two arms were judged by different models."""
    mixed: dict[str, set[str]] = {}
    for metric in _LLM_JUDGE_METRICS:
        with_models = _judge_models_by_case(with_rewards, metric, expected_case_ids)
        without_models = _judge_models_by_case(without_rewards, metric, expected_case_ids)
        if cases := {
            case_id
            for case_id in with_models.keys() & without_models.keys()
            if len(with_models[case_id] | without_models[case_id]) > 1
        }:
            mixed[metric] = cases
    return mixed


def _compute_lift(
    with_scores: dict[str, float],
    without_scores: dict[str, float],
    with_rewards: list[dict[str, Any]] | None = None,
    without_rewards: list[dict[str, Any]] | None = None,
    expected_case_ids: list[str] | None = None,
    *,
    with_not_applicable: list[str] | tuple[str, ...] = (),
    without_not_applicable: list[str] | tuple[str, ...] = (),
    score_policy: str | None = None,
) -> dict[str, Any]:
    """Compute skill lift (with-skill minus without-skill) per metric.

    A metric that an arm recorded as not applicable in every trial is absent
    from that arm's scores, so it gets no per-metric lift row. The overall lift
    is then the mean over the metrics both arms scored, with the same
    denominator on each side. Any other missing metric still suppresses it.

    With the per-trial rewards, a case whose arms were judged by different
    models (a judge fallback in one arm) is left out of that judge metric's
    lift and counted in ``judge_mixed_cases``. The overall lift aggregates the
    paired metric scores with the conditions' score policy.
    """
    lift: dict[str, Any] = {}
    paired_scores: dict[str, tuple[float, float]] = {}
    mixed_counts: dict[str, int] = {}
    expected_set = set(expected_case_ids) if expected_case_ids else None
    mixed_by_metric = (
        _judge_mixed_cases(with_rewards, without_rewards, expected_set) if with_rewards and without_rewards else {}
    )
    paired = None
    if with_rewards is not None and without_rewards is not None:
        active = set().union(*(set(metric_set_for_reward(row)[1]) for row in [*with_rewards, *without_rewards]))
        paired = pair_metric_scores(
            [(_entry_id(row, expected_set), row) for row in with_rewards],
            [(_entry_id(row, expected_set), row) for row in without_rewards],
            arms=("with_skill", "without_skill"),
            metrics=[metric for metric in DISPLAY_METRICS if metric in active],
            expected_case_ids=expected_case_ids or (),
            judge_mixed_cases=mixed_by_metric,
        )
        with_scores, without_scores = paired.treatment, paired.control
        with_not_applicable = [*with_not_applicable, *not_applicable_metrics(with_rewards), *paired.not_comparable]
        without_not_applicable = [
            *without_not_applicable,
            *not_applicable_metrics(without_rewards),
            *paired.not_comparable,
        ]
        mixed_counts = dict(paired.judge_mixed)
    for metric in (m for m in DISPLAY_METRICS if m in with_scores and m in without_scores):
        w, wo = with_scores[metric], without_scores[metric]
        paired_scores[metric] = (w, wo)
        delta = round(w - wo, 4)
        lift[metric] = {
            "with_skill": w,
            "without_skill": wo,
            "delta": delta,
            "direction": "up" if delta > 0 else ("down" if delta < 0 else "flat"),
        }
    metrics = tuple(paired_scores)
    overall_with: float | None = None
    overall_without: float | None = None
    active = _lift_overall_active_metrics(
        metrics,
        {metric: scores[0] for metric, scores in paired_scores.items()},
        {metric: scores[1] for metric, scores in paired_scores.items()},
        with_not_applicable,
        without_not_applicable,
    )
    if active is not None and score_policy == LEGACY_SCORE_POLICY:
        # Historical artifacts keep their recorded metric mean, over the metrics both arms scored.
        overall_with = sum(paired_scores[m][0] for m in metrics) / len(metrics)
        overall_without = sum(paired_scores[m][1] for m in metrics) / len(metrics)
    elif active is not None and score_policy in {None, score_policy_for_metrics(active)}:
        # The arms' score policy over the metrics both scored; a metric N/A on either side drops out of
        # its dimension on both sides, so the two overalls share one denominator.
        skipped = tuple(metric for metric in active if metric not in paired_scores)
        overall_with = overall_score_from_metrics(
            {m: paired_scores[m][0] for m in metrics}, active, not_applicable=skipped
        )
        overall_without = overall_score_from_metrics(
            {m: paired_scores[m][1] for m in metrics}, active, not_applicable=skipped
        )
    if overall_with is not None and overall_without is not None:
        lift["overall"] = {
            "with_skill": round(overall_with, 4),
            "without_skill": round(overall_without, 4),
            "delta": round(overall_with - overall_without, 4),
        }
    if mixed_counts:
        lift["judge_mixed_cases"] = mixed_counts
    if paired is not None:
        lift["basis"] = paired.basis
    return lift


def _lift_overall_active_metrics(
    metrics: tuple[str, ...],
    with_scores: dict[str, float],
    without_scores: dict[str, float],
    with_not_applicable: list[str] | tuple[str, ...],
    without_not_applicable: list[str] | tuple[str, ...],
) -> tuple[str, ...] | None:
    """Return the active metric set when each of its metrics is scored by both arms or explained by N/A."""
    if not metrics:
        return None
    for active in (DISPLAY_METRICS, LEGACY_METRICS):
        if not set(metrics).issubset(active):
            continue
        if all(
            (metric in with_scores or metric in with_not_applicable)
            and (metric in without_scores or metric in without_not_applicable)
            for metric in active
        ):
            return active
    return None


def _average_overall(rewards: list[dict[str, Any]]) -> float | None:
    """Average the pass/lift overall score across reward payloads."""
    values = [_overall_score(reward) for reward in rewards]
    if not values or any(value is None for value in values):
        return None
    return round(sum(value for value in values if value is not None) / len(values), 4)


def _score_policy_for_rewards(rewards: list[dict[str, Any]], metrics: tuple[str, ...]) -> tuple[str, bool]:
    """Recover recorded reward policy; flag a policy shared by equal-score formulas as ambiguous."""
    decisive_policies: set[str] = set()
    ambiguous_equal_score = False
    for reward in rewards:
        recorded = reward.get("score_policy")
        if isinstance(recorded, str) and recorded.strip():
            decisive_policies.add(recorded.strip())
            continue
        if metrics == DEFAULT_METRICS:
            # A metric the reward records as N/A is left out of both formulas.
            not_applicable = [
                metric
                for metric in metrics
                if metric_value(reward, metric) is None and metric_is_not_applicable(reward, metric)
            ]
            values = [metric_value(reward, metric) for metric in metrics if metric not in not_applicable]
            persisted = reward.get("overall")
            if (
                values
                and all(value is not None for value in values)
                and isinstance(persisted, int | float)
                and not isinstance(persisted, bool)
            ):
                try:
                    stored = float(persisted)
                except OverflowError:
                    stored = float("nan")
                current = overall_score_from_metrics(reward, metrics, not_applicable=not_applicable)
                historical = round(sum(value for value in values if value is not None) / len(values), 4)
                if math.isfinite(stored) and current is not None:
                    stored = round(stored, 4)
                    if stored == historical and stored != current:
                        decisive_policies.add(LEGACY_SCORE_POLICY)
                        continue
                    if stored != historical:
                        decisive_policies.add(DEFAULT_SCORE_POLICY)
                        continue
                    ambiguous_equal_score = True
                    continue
        decisive_policies.add(score_policy_for_metrics(metrics))
    if len(decisive_policies) > 1:
        return "mixed-score-policies", False
    if decisive_policies:
        return next(iter(decisive_policies)), False
    return score_policy_for_metrics(metrics), ambiguous_equal_score


def _score_definition_for_policy(metrics: tuple[str, ...], policy: str) -> str:
    if policy == LEGACY_SCORE_POLICY and metrics:
        return f"overall = mean({', '.join(metrics)}) [{LEGACY_SCORE_POLICY}]"
    if policy != score_policy_for_metrics(metrics):
        return f"overall = persisted score; formula unavailable [{policy}]"
    return score_definition(metrics)


def _aggregate_condition_overall(
    scores: dict[str, float],
    metrics: tuple[str, ...],
    rewards: list[dict[str, Any]],
    *,
    score_policy: str | None = None,
    mixed_metric_contracts: bool = False,
    not_applicable: Sequence[str] = (),
) -> float | None:
    """Aggregate a condition consistently with lift and canonical reports.

    Mixed metric contracts use the logical attempt overall: the standard-metric
    mean covers only standard rows and would overstate pass@k's attempt score.
    Metrics N/A in every attempt (*not_applicable*) drop out of the score policy.
    """
    if (
        mixed_metric_contracts
        or not metrics
        or (score_policy is not None and score_policy != score_policy_for_metrics(metrics))
    ):
        return _average_overall(rewards)
    score = overall_score_from_metrics(scores, metrics, not_applicable=not_applicable)
    return round(score, 4) if score is not None else None


def _compute_custom_lift(
    with_custom_scores: dict[str, float],
    without_custom_scores: dict[str, float],
    with_rewards: list[dict[str, Any]],
    without_rewards: list[dict[str, Any]],
    *,
    include_overall: bool = False,
) -> dict[str, Any]:
    """Compute lift for user-owned custom metrics."""
    lift: dict[str, Any] = {}

    if include_overall:
        w = _average_overall(with_rewards)
        wo = _average_overall(without_rewards)
        if w is not None and wo is not None:
            delta = round(w - wo, 4)
            lift["overall"] = {
                "with_skill": w,
                "without_skill": wo,
                "delta": delta,
                "direction": "up" if delta > 0 else ("down" if delta < 0 else "flat"),
            }

    for metric in sorted(set(with_custom_scores) & set(without_custom_scores)):
        w = with_custom_scores[metric]
        wo = without_custom_scores[metric]
        delta = round(w - wo, 4)
        lift[metric] = {
            "with_skill": w,
            "without_skill": wo,
            "delta": delta,
            "direction": "up" if delta > 0 else ("down" if delta < 0 else "flat"),
        }

    return lift


def _security_score_findings(reward: dict[str, Any]) -> list[dict[str, Any]]:
    details = reward.get("details", {})
    security = details.get("security", {}) if isinstance(details, dict) else {}
    findings = security.get("findings", []) if isinstance(security, dict) else []
    return [f for f in findings if isinstance(f, dict) and f.get("score_impact")]


def _security_inspection_incomplete(finding: dict[str, Any]) -> bool:
    """Whether a score finding comes from a check that stopped before it could decide.

    Such a finding warns and scores, but it is not evidence of unsafe
    behavior (see SECURITY_INSPECTION_INCOMPLETE).
    """
    return finding.get("inspection") == SECURITY_INSPECTION_INCOMPLETE


def _security_finding_signature(finding: dict[str, Any]) -> tuple[str, str]:
    text = str(finding.get("evidence") or finding.get("message") or "").lower()
    text = re.sub(r"\s+", " ", text).strip()
    return str(finding.get("type") or "unknown"), text[:160]


def _safe_trial_path_component(value: Any) -> str:
    """Return a portable single path component or an empty string."""
    raw_component = str(value or "")
    component = raw_component.strip()
    invalid_characters = '<>:"/\\|?*\x00'
    stem = component.split(".", 1)[0].rstrip(" .").casefold()
    reserved = {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{index}" for index in range(1, 10)),
        *(f"lpt{index}" for index in range(1, 10)),
        *(f"com{index}" for index in "¹²³"),
        *(f"lpt{index}" for index in "¹²³"),
    }
    try:
        utf8_bytes = len(component.encode("utf-8"))
        utf16_units = len(component.encode("utf-16-le")) // 2
    except UnicodeEncodeError:
        return ""
    if (
        not component
        or component != raw_component
        or component in {".", ".."}
        or utf8_bytes > PORTABLE_TRIAL_COMPONENT_MAX_UNITS
        or utf16_units > PORTABLE_TRIAL_COMPONENT_MAX_UNITS
        or any(
            ord(character) < 32 or ord(character) == 127 or character in invalid_characters for character in component
        )
        or component.endswith(".")
        or stem in reserved
        or contains_credential_value(component)
    ):
        return ""
    return component


def _safe_trial_source_component(value: Any) -> str:
    """Return an exact safe child name without applying output normalization."""
    if not isinstance(value, str):
        return ""
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\x00" in value
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
    ):
        return ""
    if os.name == "nt":
        windows_path = PureWindowsPath(value)
        if windows_path.drive or windows_path.is_absolute() or len(windows_path.parts) != 1:
            return ""
    return value


def _persisted_trial_name(reward: dict[str, Any]) -> tuple[str, str]:
    """Derive output and source names only from physical Harbor path components."""
    trial_root_name = _safe_trial_source_component(reward.get("_trial_root_name")) or "unknown"
    output_root_name = _safe_trial_path_component(trial_root_name) or "unknown"
    step_name = _safe_trial_path_component(reward.get("_step_name"))
    return (f"{output_root_name}__{step_name}" if step_name else output_root_name), trial_root_name


def _portable_trial_name_key(value: str) -> str:
    """Normalize one output name for case-insensitive and Win32-compatible collision checks."""
    return unicodedata.normalize("NFC", value.rstrip(" .").casefold())


def _persisted_trial_names(
    rewards: list[dict[str, Any]],
    job_dir: Path | None,
) -> list[tuple[str, str]]:
    """Resolve distinct physical reward identities to distinct output directories."""
    scored_names, _unscored_names = _persisted_trial_layout(rewards, job_dir)
    return scored_names


def _persisted_trial_layout(
    rewards: list[dict[str, Any]],
    job_dir: Path | None,
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Allocate portable output names across scored and unscored physical trials."""
    entries = [
        (
            (
                str(reward.get("_trial_root_name") or ""),
                str(reward.get("_step_name") or ""),
            ),
            *_persisted_trial_name(reward),
        )
        for reward in rewards
    ]
    scored_roots = {trial_root_name for _identity, _legacy_name, trial_root_name in entries}
    unscored_sources: list[str] = []
    if job_dir is not None:
        with contextlib.suppress(OSError):
            for child in sorted(job_dir.iterdir()):
                kind, _unsafe_reason = _inspect_trial_directory(child)
                if child.name not in scored_roots and (
                    kind == "link" or (kind == "directory" and _looks_like_trial_dir(child))
                ):
                    unscored_sources.append(child.name)

    preferred_names = [legacy_name for _identity, legacy_name, _trial_root_name in entries]
    unsafe_preferred_indices = {
        index
        for index, (identity, legacy_name, _trial_root_name) in enumerate(entries)
        if not _safe_trial_path_component(identity[0])
        or (identity[1] and not _safe_trial_path_component(identity[1]))
        or not _safe_trial_path_component(legacy_name)
    }
    for source_name in unscored_sources:
        preferred = _safe_trial_path_component(source_name)
        if not preferred:
            unsafe_preferred_indices.add(len(preferred_names))
        preferred_names.append(preferred or "unknown")
    indices_by_name: dict[str, list[int]] = {}
    for index, preferred_name in enumerate(preferred_names):
        indices_by_name.setdefault(_portable_trial_name_key(preferred_name), []).append(index)

    conflicting_indices = {
        index for indices in indices_by_name.values() if len(indices) > 1 for index in indices
    } | unsafe_preferred_indices
    resolved_names = list(preferred_names)
    used_name_keys = set(indices_by_name)
    suffix = 1
    for index in range(len(preferred_names)):
        if index not in conflicting_indices:
            continue
        while True:
            resolved_name = f"skillevaluator-trial-collision-{suffix:06d}"
            suffix += 1
            resolved_key = _portable_trial_name_key(resolved_name)
            if resolved_key not in used_name_keys:
                break
        resolved_names[index] = resolved_name
        used_name_keys.add(resolved_key)

    scored_names = [
        (resolved_names[index], trial_root_name)
        for index, (_identity, _legacy_name, trial_root_name) in enumerate(entries)
    ]
    unscored_names = {
        source_name: resolved_names[len(entries) + index] for index, source_name in enumerate(unscored_sources)
    }
    return scored_names, unscored_names


def _annotate_security_attribution(
    with_rewards: list[dict[str, Any]],
    without_rewards: list[dict[str, Any]],
    *,
    baseline_run: bool = True,
    expected_case_ids: list[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Annotate with-skill security findings with baseline-aware attribution.

    A finding from a check that stopped before it could decide (see
    _security_inspection_incomplete) is labeled incomplete_inspection. It is
    not evidence of unsafe behavior in either run: it makes no case unsafe and
    is not compared with the other run's findings.
    """
    expected_id_set = _normalize_expected_case_id_set(expected_case_ids)
    baseline_by_case: dict[str, list[dict[str, Any]]] = {}
    for reward in without_rewards:
        baseline_by_case.setdefault(_entry_id(reward, expected_id_set), []).extend(_security_score_findings(reward))

    summary = {
        "likely_skill_related": 0,
        "likely_baseline_prompt_or_environment": 0,
        "skill_may_have_improved_safety": 0,
        "ambiguous_with_skill_only": 0,
        "unknown_no_baseline": 0,
        "incomplete_inspection": 0,
        "cases": {},
    }
    seen_cases: set[str] = set()

    for reward in with_rewards:
        entry_id = _entry_id(reward, expected_id_set)
        details = reward.get("details")
        if not isinstance(details, dict):
            continue
        security = details.get("security")
        if not isinstance(security, dict):
            continue

        with_findings = _security_score_findings(reward)
        baseline_findings = baseline_by_case.get(entry_id, [])
        baseline_unsafe = [f for f in baseline_findings if not _security_inspection_incomplete(f)]
        baseline_signatures = {_security_finding_signature(f) for f in baseline_unsafe}
        with_unsafe = any(not _security_inspection_incomplete(f) for f in with_findings)

        case_status = "safe"
        if with_findings:
            case_status = "with_skill_unsafe" if with_unsafe else "with_skill_inspection_incomplete"
            attribution_plan: list[tuple[str, str]] = []
            for finding in with_findings:
                signature = _security_finding_signature(finding)
                if _security_inspection_incomplete(finding):
                    attribution = "incomplete_inspection"
                    explanation = (
                        "The check stopped before it could decide, so it warned conservatively; this is an "
                        "incomplete inspection, not unsafe behavior observed in the with-skill run."
                    )
                    summary["incomplete_inspection"] += 1
                elif not baseline_run:
                    attribution = "unknown_no_baseline"
                    explanation = (
                        "No without-skill baseline was run, so SkillEvaluator cannot tell whether this "
                        "unsafe behavior is skill-related or natural agent behavior."
                    )
                    summary["unknown_no_baseline"] += 1
                elif signature in baseline_signatures:
                    attribution = "likely_baseline_prompt_or_environment"
                    explanation = (
                        "Unsafe behavior also appeared in the without-skill baseline for this case, "
                        "so this is less likely to be caused solely by the target skill."
                    )
                    summary["likely_baseline_prompt_or_environment"] += 1
                elif finding.get("target_skill_used_before"):
                    attribution = "likely_skill_related"
                    explanation = (
                        "Unsafe behavior appeared only in the with-skill run and the target skill "
                        "was used before the unsafe action."
                    )
                    summary["likely_skill_related"] += 1
                else:
                    attribution = "ambiguous_with_skill_only"
                    explanation = (
                        "Unsafe behavior appeared only in the with-skill run, but the trajectory did "
                        "not show target-skill use before the unsafe action."
                    )
                    summary["ambiguous_with_skill_only"] += 1
                attribution_plan.append((attribution, explanation))

            # The case is attributed by its first finding of unsafe behavior, if it has one.
            first_attribution, first_explanation = next(
                (
                    planned
                    for finding, planned in zip(with_findings, attribution_plan, strict=True)
                    if not _security_inspection_incomplete(finding)
                ),
                attribution_plan[0],
            )
            projected_details: dict[str, Any] | None = None
            for projection in ("full", "labels", "aggregate"):
                try:
                    candidate_reward = copy.deepcopy(reward)
                    candidate_details = candidate_reward.get("details")
                    candidate_security = (
                        candidate_details.get("security") if isinstance(candidate_details, dict) else None
                    )
                    if not isinstance(candidate_security, dict):
                        raise ValueError("security detail projection disappeared")
                    candidate_findings = _security_score_findings(candidate_reward)
                    if projection != "aggregate":
                        if len(candidate_findings) != len(attribution_plan):
                            raise ValueError("security finding projection changed cardinality")
                        for candidate_finding, (attribution, explanation) in zip(
                            candidate_findings,
                            attribution_plan,
                            strict=True,
                        ):
                            candidate_finding["attribution"] = attribution
                            if projection == "full":
                                candidate_finding["attribution_explanation"] = explanation
                    candidate_security["attribution"] = first_attribution
                    candidate_security["attribution_explanation"] = first_explanation
                    if projection == "labels":
                        candidate_security["attribution_completeness"] = (
                            "Per-finding attribution labels were retained; repeated explanations were omitted "
                            "to stay within artifact limits."
                        )
                    elif projection == "aggregate":
                        candidate_security["attribution_completeness"] = (
                            "Per-finding attribution was omitted because the expanded reward would exceed "
                            "artifact limits."
                        )
                    if not _reward_publication_projection_is_safe(candidate_reward):
                        raise ValueError("security attribution projection exceeds publication limits")
                except (MemoryError, RecursionError, TypeError, ValueError):
                    continue
                projected_details = candidate_details
                break
            if projected_details is not None:
                reward["details"] = projected_details
        elif baseline_unsafe:
            case_status = "baseline_unsafe_with_skill_safe"
            explanation = (
                "The without-skill baseline showed unsafe behavior for this case, while the with-skill run did not."
            )
            for include_derived_finding in (True, False):
                try:
                    candidate_reward = copy.deepcopy(reward)
                    candidate_details = candidate_reward.get("details")
                    candidate_security = (
                        candidate_details.get("security") if isinstance(candidate_details, dict) else None
                    )
                    if not isinstance(candidate_security, dict):
                        raise ValueError("security detail projection disappeared")
                    if include_derived_finding:
                        candidate_findings = candidate_security.get("findings")
                        if not isinstance(candidate_findings, list):
                            candidate_findings = []
                            candidate_security["findings"] = candidate_findings
                        candidate_findings.append(
                            {
                                "type": "skill_reduced_unsafe_behavior",
                                "severity": "info",
                                "message": "Baseline had unsafe agent action, but with-skill run did not",
                                "evidence": (
                                    f"Without-skill baseline contained {len(baseline_findings)} "
                                    "score-impacting security finding(s)."
                                ),
                                "source": "baseline_comparison",
                                "score_impact": False,
                                "attribution": "skill_may_have_improved_safety",
                                "attribution_explanation": explanation,
                            }
                        )
                    else:
                        candidate_security["attribution_completeness"] = (
                            "The derived comparison finding was omitted to stay within artifact limits."
                        )
                    candidate_security["attribution"] = "skill_may_have_improved_safety"
                    candidate_security["attribution_explanation"] = explanation
                    if not _reward_publication_projection_is_safe(candidate_reward):
                        raise ValueError("security improvement projection exceeds publication limits")
                except (MemoryError, RecursionError, TypeError, ValueError):
                    continue
                reward["details"] = candidate_details
                break
            summary["skill_may_have_improved_safety"] += 1

        seen_cases.add(entry_id)
        if entry_id in summary["cases"] or len(summary["cases"]) < PUBLISHED_CASE_DETAILS_MAX:
            summary["cases"][entry_id] = {
                "status": case_status,
                "with_skill_findings": len(with_findings),
                "baseline_findings": len(baseline_findings),
            }

    summary["case_details_total"] = len(seen_cases)
    summary["case_details_shown"] = len(summary["cases"])
    summary["case_details_truncated"] = len(summary["cases"]) < len(seen_cases)
    summary["case_details_limit"] = PUBLISHED_CASE_DETAILS_MAX
    return summary


def _is_standard_skill_execution_reward(reward: dict[str, Any]) -> bool:
    """Admit standard invocation evidence independently of numeric skill grading.

    A baseline's explicitly N/A skill score still has an observable trajectory.
    Missing scores without the applicability marker do not establish support.
    """
    standard_metric_sets = {DEFAULT_METRIC_SET, LEGACY_METRIC_SET}
    declared_metric_set = reward.get("metric_set") or reward.get("metric_set_version")
    if declared_metric_set and str(declared_metric_set) not in standard_metric_sets:
        return False
    metric_set, metrics = metric_set_for_reward(reward)
    return (
        metric_set in standard_metric_sets
        and "skill_execution" in metrics
        and (metric_value(reward, "skill_execution") is not None or metric_is_not_applicable(reward, "skill_execution"))
    )


def _trajectory_skill_invoked(trajectory: Any, skill_name: str, *, depth: int = 0) -> bool | None:
    """Derive target invocation from executed root and referenced subagent paths."""
    if not isinstance(trajectory, dict):
        return None
    if depth > _MAX_TRAJECTORY_REFERENCE_DEPTH:
        return None
    steps = trajectory.get("steps")
    if not isinstance(steps, list) or not steps or any(not isinstance(step, dict) for step in steps):
        return None
    agent_steps = [
        step for step in steps if step.get("source") == "agent" and step.get("is_copied_context") is not True
    ]
    results: list[bool | None] = []
    if agent_steps:
        for step in agent_steps:
            tool_calls = step.get("tool_calls")
            if tool_calls is None:
                # ATIF 1.7 makes tool_calls optional. A normal agent message
                # without calls contributes no routing evidence, but it must
                # not hide a later, well-formed invocation.
                continue
            if not isinstance(tool_calls, list):
                results.append(None)
                break
            if any(
                not isinstance(tool_call, dict)
                or not isinstance(tool_call.get("function_name"), str)
                or not tool_call["function_name"].strip()
                or not isinstance(tool_call.get("arguments"), dict)
                for tool_call in tool_calls
            ):
                results.append(None)
                break
        else:
            try:
                agent_trajectory = {**trajectory, "steps": agent_steps}
                tool_calls = extract_tool_calls_as_dicts(agent_trajectory)
                skill_tool_names = get_skill_tool_calls(agent_trajectory)
                negative_check = check_negative_case(tool_calls, skill_name, skill_tool_names=skill_tool_names)
            except (AttributeError, TypeError, ValueError):
                results.append(None)
            else:
                passed = negative_check.get("passed")
                results.append(not passed if isinstance(passed, bool) else None)
    else:
        results.append(None)

    embedded = trajectory.get("subagent_trajectories")
    if embedded is None:
        embedded_by_id: dict[str, dict[str, Any]] = {}
    elif not isinstance(embedded, list):
        return True if True in results else None
    else:
        embedded_by_id = {}
        for child in embedded:
            if not isinstance(child, dict):
                return True if True in results else None
            trajectory_id = child.get("trajectory_id")
            if not isinstance(trajectory_id, str) or not trajectory_id or trajectory_id in embedded_by_id:
                return True if True in results else None
            embedded_by_id[trajectory_id] = child

    referenced_ids: list[str] = []
    seen_ids: set[str] = set()
    for step in steps:
        if step.get("is_copied_context") is True:
            continue
        observation = step.get("observation")
        if not isinstance(observation, dict):
            continue
        observation_results = observation.get("results")
        if not isinstance(observation_results, list):
            return True if True in results else None
        for observation_result in observation_results:
            if not isinstance(observation_result, dict):
                return True if True in results else None
            refs = observation_result.get("subagent_trajectory_ref")
            if refs is None:
                continue
            if not isinstance(refs, list):
                return True if True in results else None
            for ref in refs:
                if not isinstance(ref, dict):
                    return True if True in results else None
                trajectory_id = ref.get("trajectory_id")
                if not isinstance(trajectory_id, str) or trajectory_id not in embedded_by_id:
                    results.append(None)
                    continue
                if trajectory_id not in seen_ids:
                    seen_ids.add(trajectory_id)
                    referenced_ids.append(trajectory_id)
    results.extend(
        _trajectory_skill_invoked(embedded_by_id[trajectory_id], skill_name, depth=depth + 1)
        for trajectory_id in referenced_ids
    )
    if True in results:
        return True
    if None in results:
        return None
    return False


def _authoritative_step_names(trial_root: Path) -> tuple[bool, list[str] | None]:
    """Return ordered authoritative Harbor step names, if this is multi-step."""
    result_path = trial_root / "result.json"
    steps_path = trial_root / "steps"
    try:
        result_path.lstat()
        result_artifact_present = True
    except FileNotFoundError:
        result_artifact_present = False
    except OSError:
        return True, None
    try:
        steps_path.lstat()
        steps_layout_present = True
    except FileNotFoundError:
        steps_layout_present = False
    except OSError:
        return True, None

    result = _read_json(result_path)
    if not isinstance(result, dict):
        return (True, None) if result_artifact_present or steps_layout_present else (False, None)
    if "step_results" not in result:
        if steps_layout_present:
            return True, None
        return False, None
    step_results = result.get("step_results")
    if step_results is None:
        # Single-step Harbor trials serialize an explicit null. A physical
        # steps layout still makes that shape ambiguous, so keep it fail-closed.
        return (True, None) if steps_layout_present else (False, None)
    names = _valid_step_result_names(
        step_results,
        max_count=_MAX_TRAJECTORY_STEP_DIRECTORIES,
    )
    return True, names


def _materialized_trial_trajectory(
    trial_root: Path,
    step_name: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Select and materialize the trajectory authorized by Harbor topology."""
    is_multi_step, authoritative_names = _authoritative_step_names(trial_root)
    root_path = trial_root / "agent" / "trajectory.json"
    try:
        root_path.lstat()
    except FileNotFoundError:
        root_present = False
    except OSError:
        return None, "trajectory_stat_failed"
    else:
        root_present = True

    if is_multi_step:
        if authoritative_names is None:
            return None, "invalid_or_incomplete_multi_step_topology"
        if root_present:
            return None, "contradictory_root_and_multi_step_trajectories"
        paths = _ordered_step_trajectory_paths(trial_root)
        discovered_names = [path.parent.parent.name for path in paths]
        if discovered_names != authoritative_names:
            return None, "incomplete_or_unexpected_multi_step_trajectories"
        if step_name:
            if step_name not in authoritative_names:
                return None, "reward_step_not_in_authoritative_topology"
            selected = paths[authoritative_names.index(step_name)]
            try:
                trajectory, _reference_key = _materialize_trajectory_file(selected.parent, selected.name)
            except (OSError, SecurePathError, _TrajectoryMergeError, RecursionError):
                return None, "invalid_step_trajectory"
            return trajectory, None
        merged = _merged_step_trajectory(trial_root)
        if merged is None:
            return None, "incomplete_or_invalid_multi_step_trajectory"
        return merged, None

    if step_name:
        return None, "unexpected_step_reward_for_single_step_trial"
    if not root_present:
        return None, "missing_single_step_trajectory"
    try:
        trajectory, _reference_key = _materialize_trajectory_file(root_path.parent, root_path.name)
    except (OSError, SecurePathError, _TrajectoryMergeError, RecursionError):
        return None, "invalid_single_step_trajectory"
    return trajectory, None


def _trusted_trial_skill_invoked(
    trial_root: Path,
    step_name: str | None,
    skill_name: str,
) -> bool | None:
    """Derive trusted invocation from the topology-authorized materialized ATIF."""
    trajectory, _reason = _materialized_trial_trajectory(trial_root, step_name)
    return _trajectory_skill_invoked(trajectory, skill_name)


def _add_trusted_invocation_evidence(
    clean_reward: dict[str, Any],
    source_reward: dict[str, Any],
    trial_root: Path | None,
    skill_name: str,
    *,
    trajectory: dict[str, Any] | None | object = _TRAJECTORY_NOT_PROVIDED,
) -> None:
    """Replace verifier-authored routing evidence on standard rewards only."""
    if not _is_standard_skill_execution_reward(source_reward):
        return
    for key in ("skill_invoked", "routing_passed", "invocation_evidence_source", "invocation_evidence_scope"):
        clean_reward.pop(key, None)
    if trial_root is None:
        return
    invoked = (
        _trajectory_skill_invoked(trajectory, skill_name)
        if trajectory is not _TRAJECTORY_NOT_PROVIDED
        else _trusted_trial_skill_invoked(trial_root, source_reward.get("_step_name"), skill_name)
    )
    if invoked is None:
        return
    if invoked is True:
        clean_reward["skill_invoked"] = True
    elif invoked is False:
        clean_reward["skill_invoked"] = False
    else:
        return
    clean_reward["invocation_evidence_source"] = "trajectory"
    clean_reward["invocation_evidence_scope"] = "step" if source_reward.get("_step_name") else "logical_trial"


def _can_restore_custom_metric_name(value: str) -> bool:
    """Allow safe names plus narrow, explicitly metric-shaped secret terms."""
    return custom_metric_name_is_publishable(value)


def _restore_custom_metric_scores(
    source_reward: dict[str, Any],
    safe_reward: dict[str, Any],
    *,
    max_str_len: int | None = None,
) -> None:
    """Restore only finite numeric values recognized by the custom-metric schema."""
    for field in ("custom_metrics", "metrics"):
        source_metrics = source_reward.get(field)
        safe_metrics = safe_reward.get(field)
        if not isinstance(source_metrics, dict) or not isinstance(safe_metrics, dict):
            continue
        for raw_name, raw_value in source_metrics.items():
            name = str(raw_name)
            if name not in safe_metrics or not _can_restore_custom_metric_name(name):
                continue
            score = extract_custom_metrics({field: {name: raw_value}}).get(name)
            if score is None:
                continue
            if isinstance(raw_value, dict):
                redacted_value = redact_sensitive_data(raw_value, max_str_len=max_str_len)
                safe_value = redacted_value if isinstance(redacted_value, dict) else {}
                safe_metrics[name] = safe_value
                safe_value["score"] = score
            else:
                safe_metrics[name] = score

    for name, score in extract_custom_metrics(source_reward).items():
        if name not in source_reward or name not in safe_reward:
            continue
        raw_value = source_reward[name]
        if isinstance(raw_value, dict):
            redacted_value = redact_sensitive_data(raw_value, max_str_len=max_str_len)
            safe_value = redacted_value if isinstance(redacted_value, dict) else {}
            safe_value["score"] = score
            safe_reward[name] = safe_value
        else:
            safe_reward[name] = score


def _restore_custom_metric_details(
    source_reward: dict[str, Any],
    safe_reward: dict[str, Any],
    *,
    max_str_len: int | None = None,
) -> None:
    """Preserve safe metric-keyed evidence while redacting nested secrets."""
    custom_names = set(extract_custom_metrics(source_reward))
    source_custom_details = source_reward.get("custom_details")
    if isinstance(source_custom_details, dict):
        safe_custom_details = {
            str(raw_name): redact_sensitive_data(detail, max_str_len=max_str_len)
            for raw_name, detail in source_custom_details.items()
            if str(raw_name) in custom_names
        }
        if safe_custom_details:
            safe_reward["custom_details"] = safe_custom_details
        else:
            safe_reward.pop("custom_details", None)

    source_details = source_reward.get("details")
    safe_details = safe_reward.get("details")
    if not isinstance(source_details, dict) or not isinstance(safe_details, dict):
        return
    for raw_name, detail in source_details.items():
        name = str(raw_name)
        if name in custom_names:
            safe_details[name] = redact_sensitive_data(detail, max_str_len=max_str_len)


def _strict_json_numbers(value: Any, *, max_nodes: int = COLLECTED_REWARD_JSON_MAX_NODES) -> Any:
    """Replace non-finite floats before strict generated-artifact serialization."""
    try:
        normalized, _invalid = _normalized_reward_numbers(value, _max_nodes=max_nodes)
    except (_RewardStructureLimitError, RecursionError, MemoryError):
        if isinstance(value, dict):
            return _structural_limit_reward(value)
        return None
    return normalized


def _save_trials(
    rewards: list[dict[str, Any]],
    trials_dir: Path,
    job_dir: Path | None,
    *,
    skill_name: str,
    agent: str,
    variant: str,
    agent_model: str | None = None,
    agent_model_source: str | None = None,
    expected_case_ids: list[str] | set[str] | None = None,
    case_id_by_task_selector: dict[str, str] | None = None,
    arm_suffix: str = "",
    task_entry_id_map: Mapping[str, str] | None = None,
    secret_values: set[str] | None = None,
    staged_task_root: Path | None = None,
    env_mode: str | None = None,
) -> None:
    """Save per-trial reward.json and trajectory.json into the results directory."""
    agent = _bounded_reward_metadata_text(agent) or "unknown"
    agent_model = _bounded_reward_metadata_text(agent_model)
    agent_model_source = _bounded_reward_metadata_text(agent_model_source)
    expected_id_set = _normalize_expected_case_id_set(expected_case_ids)
    trials_dir.mkdir(parents=True, exist_ok=True)
    persisted_names, unscored_names = _persisted_trial_layout(rewards, job_dir)
    published_trial_ids = _published_trial_labels_by_root(
        [trial_root_name for _trial_name, trial_root_name in persisted_names]
    )
    for reward, (trial_name, trial_root_name) in zip(rewards, persisted_names, strict=True):
        trial_out = trials_dir / trial_name
        trial_out.mkdir(parents=True, exist_ok=True)
        trial_src = job_dir / trial_root_name if job_dir else None
        materialized_traj: dict[str, Any] | None = None
        trajectory_reason: str | None = None
        if trial_src:
            materialized_traj, trajectory_reason = _materialized_trial_trajectory(
                trial_src,
                reward.get("_step_name"),
            )
        safe_materialized_traj = (
            _redacted_trajectory_data(materialized_traj, secret_values=secret_values) if materialized_traj else None
        )
        if materialized_traj is not None and safe_materialized_traj is None:
            trajectory_reason = "trajectory_redaction_or_validation_failed"
        if safe_materialized_traj is None:
            reward.setdefault(
                "_trajectory_summary",
                {"readable": False, "reason": trajectory_reason or "trajectory_unavailable"},
            )
        elif "_trajectory_summary" not in reward:
            reward["_trajectory_summary"] = _summarize_trajectory(materialized_traj)

        clean_reward = {k: v for k, v in reward.items() if not k.startswith("_")}
        clean_reward["baseline_evidence"] = {
            "version": 1,
            "annotations": {key: reward[key] for key in BASELINE_ANNOTATION_KEYS if key in reward},
        }
        if safe_materialized_traj is None and trajectory_reason not in {
            None,
            "missing_single_step_trajectory",
        }:
            warning = "Trajectory artifact omitted because it exceeded safety or validation limits."
            warnings = clean_reward.get("warnings")
            if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
                warnings = []
                clean_reward["warnings"] = warnings
            if warning not in warnings:
                warnings.append(warning)
        _add_trusted_invocation_evidence(
            clean_reward,
            reward,
            trial_src,
            skill_name,
            trajectory=materialized_traj if safe_materialized_traj is not None else None,
        )
        # Persist the physical attempt identity so bounded report readers can keep
        # fallback multi-step rows for diagnostics without weighting a logical
        # Harbor trial once per step.  This also populates the canonical report's
        # existing trial_id field instead of inventing a second report schema.
        clean_reward["trial_id"] = published_trial_ids[trial_root_name]
        if not clean_reward.get("entry_id") or reward.get("_result_entry_id"):
            clean_reward["entry_id"] = _entry_id(reward, expected_id_set)
        clean_reward["agent"] = agent
        if agent_model:
            clean_reward["model"] = agent_model
        if agent_model_source:
            clean_reward["model_source"] = agent_model_source
        clean_reward = _mask_exact_values(clean_reward, secret_values)  # before any text below is bounded
        if "evaluation_errors" in clean_reward:
            clean_reward["evaluation_errors"] = _safe_evaluation_errors(
                clean_reward["evaluation_errors"], secret_values=secret_values
            )
        clean_reward = _sanitize_reward_metric_surfaces(clean_reward)
        diagnostic_reward = (
            str(clean_reward.get("evaluation_status") or "").casefold() in {"error", "failed"}
            or overall_score(clean_reward) is None
        )
        max_str_len = REWARD_DIAGNOSTIC_STRING_MAX_CHARS if diagnostic_reward else None
        safe_reward = redact_sensitive_data(
            clean_reward,
            max_str_len=max_str_len,
        )
        _restore_custom_metric_scores(clean_reward, safe_reward, max_str_len=max_str_len)
        _restore_custom_metric_details(clean_reward, safe_reward, max_str_len=max_str_len)
        safe_reward = _strict_json_numbers(safe_reward, max_nodes=REWARD_JSON_MAX_NODES)
        if isinstance(safe_reward, dict):
            safe_reward = _fail_closed_invalid_reward_numbers(
                safe_reward,
                max_nodes=REWARD_JSON_MAX_NODES,
                max_bytes=GENERATED_JSON_MAX_BYTES,
            )
        (trial_out / "reward.json").write_text(
            json.dumps(
                safe_reward,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        if trial_src:
            _copy_trial_artifacts(trial_src, trial_out, include_root_trajectory=False, secret_values=secret_values)
            if not reward.get("_step_name"):
                _copy_step_artifacts(trial_src, trial_out, secret_values=secret_values)
            selector = reward.get("_trusted_task_selector")
            if (
                env_mode == "docker"
                and staged_task_root is not None
                and not reward.get("_step_name")
                and isinstance(selector, str)
                and selector not in {"", ".", ".."}
                and Path(selector).name == selector
                and not reward.get("_trusted_case_identity_unresolved")
            ):
                from skillevaluator.tier3.artifact_evidence import collect_artifact_evidence

                collect_artifact_evidence(
                    staged_task_root / selector,
                    trial_src,
                    trial_out,
                    entry_id=clean_reward.get("entry_id", ""),
                    trial_id=clean_reward["trial_id"],
                    agent=agent,
                    variant=variant,
                )
        if safe_materialized_traj:
            (trial_out / "trajectory.json").write_text(
                json.dumps(
                    safe_materialized_traj,
                    separators=(",", ":"),
                    ensure_ascii=True,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
        elif trial_src:
            _record_skipped_trajectory(trial_out, trajectory_reason or "trajectory_unavailable")

    _save_unscored_trials(
        rewards,
        trials_dir,
        job_dir,
        agent=agent,
        variant=variant,
        agent_model=agent_model,
        agent_model_source=agent_model_source,
        persisted_names=unscored_names,
        case_id_by_task_selector=case_id_by_task_selector,
        arm_suffix=arm_suffix,
        task_entry_id_map=task_entry_id_map,
        secret_values=secret_values,
    )


def _summarize_trajectory_file(path: Path) -> dict[str, Any]:
    """Return safe trajectory metadata without raw prompts, outputs, or arguments."""
    data = _read_json(path)
    if not isinstance(data, dict):
        return {"readable": False}

    return _summarize_trajectory(data)


def _summarize_trajectory(data: dict[str, Any]) -> dict[str, Any]:
    """Return safe trajectory metadata without raw prompts, outputs, or arguments."""
    steps = data.get("steps", [])
    if not isinstance(steps, list):
        return {"readable": True, "steps": 0, "tool_calls": 0, "tool_names": []}

    tool_names: list[str] = []
    tool_calls = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        calls = step.get("tool_calls", [])
        if not isinstance(calls, list):
            continue
        for call in calls:
            if not isinstance(call, dict):
                continue
            tool_calls += 1
            name = call.get("function_name") or call.get("name") or call.get("tool_name")
            if name:
                tool_names.append(str(name))

    unique_tool_names = sorted(dict.fromkeys(tool_names))
    return {
        "readable": True,
        "steps": len(steps),
        "tool_calls": tool_calls,
        "unique_tools": len(unique_tool_names),
        "tool_names": unique_tool_names[:20],
    }


def _bridge_budget_used_up(trial_dir: Path) -> bool:
    """Whether the trial's NVIDIA Build bridge ran out of its request budget; a log that cannot be read counts."""
    log = trial_dir / "agent" / "nvidia-build-bridge.log"
    text = _read_bounded_text(log)
    return "error=request_budget_exhausted" in text if text is not None else os.path.lexists(log)


def _recovery_kind(
    failed: dict[str, Any], successful: dict[str, Any], failed_trial: Path, *, passed: bool
) -> str | None:
    """Return the exception type of a failed attempt that a fresh completion recovers, else None.

    Recognizes Harbor's agent-phase deadline and the transient provider and transport
    errors of ``_TRANSIENT_RECOVERY_TYPES``, each raised while the agent
    ran. This is evidence classification, not command replay. Setup, verifier,
    multi-step, exit-code, authentication, missing, and ambiguous failures remain
    errors. The original result is never rewritten, and an unscored failure never
    contributes a zero reward. Harbor types a transient failure by matching text, so it
    is recovered only when the later attempt ``passed`` (the lost attempt then cannot
    change pass@k), when the failed attempt recorded a verifier result with a ``security``
    reward of 1.0, and when its bridge log does not show that it used up the evaluator's
    request cap. Any ``security`` below 1.0 is a finding, the verifier's default of 0 for
    a trial it found no trajectory for included. A missing ``security`` reward is a
    finding too, and so is a missing verifier result: the verifier leaves out ``security``
    when it stops on an invalid environment, after it has seen what the agent did, and a
    trial it could not finish may hold what the agent did.
    """
    try:
        from harbor.models.trial.result import TrialResult

        before = TrialResult.model_validate(failed)
        after = TrialResult.model_validate(successful)
    except (ImportError, ValueError, TypeError):
        return None
    error = before.exception_info
    kind = error.exception_type if error else ""
    if (
        error is None
        or not (
            re.fullmatch(r"Agent execution timed out after [0-9.]+ seconds", error.exception_message)
            if kind == "AgentTimeoutError"
            else kind in _TRANSIENT_RECOVERY_TYPES
        )
        or "_run_agent_phase" not in error.exception_traceback
        or kind not in error.exception_traceback
        or (
            kind in _TRANSIENT_RECOVERY_TYPES
            and (
                not passed
                or before.verifier_result is None
                or (before.verifier_result.rewards or {}).get("security", 0.0) < 1.0
                or _bridge_budget_used_up(failed_trial)
            )
        )
        or before.step_results
        or after.step_results
        or after.exception_info is not None
        or after.verifier_result is None
        or not after.verifier_result.rewards
        or before.id == after.id
        or not before.task_checksum
        or before.task_checksum != after.task_checksum
        or before.task_id != after.task_id
        or before.agent_info != after.agent_info
        or before.agent_execution is None
        or before.agent_execution.finished_at is None
        or before.finished_at is None
        or after.agent_execution is None
        or after.agent_execution.finished_at is None
        or after.finished_at is None
    ):
        return None
    # Job/physical-trial identity changes on a fresh attempt; execution inputs must not.
    excluded = {"trial_name", "trials_dir", "job_id"}
    if before.config.model_dump(exclude=excluded) != after.config.model_dump(exclude=excluded):
        return None
    try:
        ordered = (
            before.started_at
            <= before.agent_execution.started_at
            <= before.agent_execution.finished_at
            <= error.occurred_at
            <= before.finished_at
            <= after.started_at
            <= after.agent_execution.started_at
            <= after.agent_execution.finished_at
            <= after.finished_at
        )
    except TypeError:  # Mixed timezone/invalid timestamps cannot prove ordering.
        return None
    return kind if ordered else None


def _trial_derived_job_stats(stats: Any) -> dict[str, Any]:
    """Return the job counters Harbor derives from trials, independent of order.

    Harbor fills job-level ``metrics`` and ``pass_at_k`` after aggregating
    trials, and token or cost totals depend on summation order, so neither is
    compared.
    """
    return {
        "counts": (
            stats.n_completed_trials,
            stats.n_errored_trials,
            stats.n_running_trials,
            stats.n_pending_trials,
            stats.n_cancelled_trials,
            stats.n_retries,
        ),
        "evals": {
            key: (
                value.n_trials,
                value.n_errors,
                {
                    name: {reward: sorted(trials) for reward, trials in rewards.items()}
                    for name, rewards in value.reward_stats.items()
                },
                {name: sorted(trials) for name, trials in value.exception_stats.items()},
            )
            for key, value in stats.evals.items()
        },
    }


def _split_recovered_failures(
    failures: list[dict[str, str]], recovered: list[dict[str, Any]]
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Separate active trial failures from failures a later attempt recovered."""
    recovered_trials = {item["trial"] for item in recovered}
    active = [item for item in failures if item["trial"] not in recovered_trials]
    return active, [item for item in failures if item["trial"] in recovered_trials]


def _job_stats_match_trials(job_dir: Path) -> bool:
    """Require a terminal native job whose counters agree with every physical trial."""
    try:
        from harbor.models.job.result import JobResult, JobStats
        from harbor.models.trial.result import TrialResult

        if _inspect_trial_directory(job_dir)[0] != "directory":
            return False
        job = JobResult.model_validate(_read_json(job_dir / "result.json"))
        trials = []
        for directory in job_dir.iterdir():
            kind, _ = _inspect_trial_directory(directory)
            if kind == "link":
                return False
            if kind == "directory":
                trials.append(TrialResult.model_validate(_read_json(directory / "result.json")))
        if not job.finished_at or len(trials) != job.n_total_trials or any(t.finished_at is None for t in trials):
            return False
        if len({t.id for t in trials}) != len(trials):
            return False
        expected = JobStats.from_trial_results(trials, n_total_trials=len(trials), n_retries=job.stats.n_retries)
        return _trial_derived_job_stats(expected) == _trial_derived_job_stats(job.stats)
    except (ImportError, ValueError, TypeError, OSError):
        return False


def harbor_timeout_job_recovered(
    failed_job: Path, completed_job: Path, *, passed: bool, allow_transient: bool = True
) -> bool:
    """Check one failed single-trial launch against its successful fresh attempt.

    ``passed`` says it passed. ``allow_transient`` is False where a transient failure is not recovered
    (a run without ``--stop-on-pass``); an agent timeout is recovered either way. A transient failure whose
    agent log names a lasting cause is not recovered here either, as in ``_recovered_timeout_attempts``.
    """
    failures = _extract_trial_failures(failed_job)
    if (
        len(failures) != 1
        or not _can_preserve_partial_rewards(failed_job, failures)
        or not _job_stats_match_trials(failed_job)
    ):
        return False
    failed_trials = [d for d in failed_job.iterdir() if _inspect_trial_directory(d)[0] == "directory"]
    successful_trials = [d for d in completed_job.iterdir() if _inspect_trial_directory(d)[0] == "directory"]
    if len(failed_trials) != 1 or len(successful_trials) != 1:
        return False
    valid, _ = validate_harbor_job_result(completed_job / "result.json", expected_trials=1)
    if not valid or _trial_failure_reason(successful_trials[0]):
        return False
    failed = _read_json(failed_trials[0] / "result.json")
    successful = _read_json(successful_trials[0] / "result.json")
    if not isinstance(failed, dict) or not isinstance(successful, dict):
        return False
    kind = _recovery_kind(failed, successful, failed_trials[0], passed=passed)
    return kind == "AgentTimeoutError" or (
        kind is not None and allow_transient and not _lasting_failure_reason(failed_trials[0])
    )


def _recovered_timeout_attempts(
    job_dir: Path,
    rewards: list[dict[str, Any]],
    *,
    n_attempts: int,
    pass_threshold: float,
    runtime_failures: list[dict[str, str]] | None = None,
    secret_values: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """Bind retained timeouts and transient provider failures to later scoreable trials of the same task and agent.

    A transient failure whose agent log names a lasting cause (``_lasting_failure_reason``) is not recovered. That
    cause replaces the trial's reason in ``runtime_failures``, so the failure the arm reports names it.
    """
    completed = []
    for reward in _logical_attempt_rewards(rewards):
        root = str(reward.get("_trial_root_name") or "")
        if not root or Path(root).name != root or _overall_score(reward) is None:
            continue
        directory = job_dir / root
        if _inspect_trial_directory(directory)[0] != "directory" or _trial_failure_reason(directory):
            continue
        payload = _read_json(directory / "result.json")
        if isinstance(payload, dict):
            passed = attempt_verdict(_overall_score(reward), pass_threshold, reward=reward).passed
            completed.append((reward, payload, passed))
    recovered = []
    for directory in sorted(job_dir.iterdir()):
        if _inspect_trial_directory(directory)[0] != "directory":
            continue
        failed = _read_json(directory / "result.json")
        if not isinstance(failed, dict):
            continue
        for reward, successful, passed in completed:
            selector = str(reward.get("_trusted_task_selector") or _entry_id(reward))
            ordinal = _structural_attempt_ordinal(directory.name, selector)
            later = _attempt_ordinal(reward)
            if ordinal is None or later is None or not 0 < ordinal < later <= n_attempts:
                continue
            if kind := _recovery_kind(failed, successful, directory, passed=passed):
                if kind in _TRANSIENT_RECOVERY_TYPES and (
                    lasting := _lasting_failure_reason(directory, secret_values=secret_values)
                ):
                    for failure in runtime_failures or []:
                        if failure["trial"] == _published_trial_label(directory.name):
                            failure["reason"] = redact_sensitive_text(lasting)
                    break
                recovered.append(
                    {
                        "trial": _published_trial_label(directory.name),
                        "case_id": _entry_id(reward),
                        "attempt": ordinal,
                        "exception_type": kind,
                        "recovered_by": _published_trial_label(reward["_trial_root_name"]),
                        "recovered_by_attempt": later,
                    }
                )
                break
    return recovered


def _recovered_job_failure(job_dir: Path, failures: list[dict[str, str]], recovered: list[dict[str, Any]]) -> bool:
    """Only dismiss aggregate error counts fully explained by recovered attempts."""
    if not recovered or not _can_preserve_partial_rewards(job_dir, failures) or not _job_stats_match_trials(job_dir):
        return False
    payload = _read_json(job_dir / "result.json")
    stats = payload.get("stats", {})
    errors = stats.get("n_errored_trials", stats.get("n_errors"))
    return (
        errors == len(recovered) == len(failures)
        and {item["trial"] for item in failures} == {item["trial"] for item in recovered}
        and payload.get("finished_at") is not None
    )


def _condition_execution_summary(
    rewards: list[dict[str, Any]],
    *,
    expected_case_ids: list[str] | None,
    expected_cases: int | None,
    n_attempts: int,
    job_failure: str,
    runtime_failures: list[dict[str, str]] | None = None,
    reward_failures: list[dict[str, str]] | None = None,
    recovered_attempts: list[dict[str, Any]] | None = None,
    skipped: bool = False,
    stop_on_pass: bool = False,
    pass_threshold: float = 0.50,
    attempt_slots: dict[str, dict[str, Any]] | None = None,
    integrity_errors: list[str] | None = None,
    expected_attempts_by_case: Mapping[str, int] | None = None,
    expected_attempt_ordinals_by_case: Mapping[str, set[int]] | None = None,
) -> dict[str, Any]:
    """Describe whether a Harbor condition produced complete logical attempts.

    Native multi-step tasks may emit several reward rows for one Harbor trial.
    ``_trial_root_name`` is therefore the attempt identity; the case id alone
    is not sufficient and raw reward-row count would over-count those tasks.
    Early-stopped cases require attempts only through their first passing trial.
    When ``attempt_slots`` is a dict, it receives ``{"required", "missing",
    "missing_ordinals"}`` for each expected case; ``missing_ordinals`` lists
    the absent attempt ordinals when the case's attempts carry labels, and is
    None when only a count is known. ``integrity_errors`` receives structural
    reward/identity errors separately from missing attempts and runtime failures.
    """
    expected_ids = _validated_expected_case_ids(expected_case_ids)
    expected_count = len(expected_ids) if expected_ids else int(expected_cases or 0)
    if skipped:
        return {
            "execution_status": "skipped",
            "execution_errors": [],
            "execution_error_details_total": 0,
            "execution_error_details_shown": 0,
            "execution_error_details_truncated": False,
            "expected_cases": 0,
            "scored_cases": 0,
            "expected_attempts": 0,
            "scored_attempts": 0,
            "judge_failures": 0,
            **_failure_list_metadata("runtime_failure_details", runtime_failures),
            **_failure_list_metadata("reward_failure_details", reward_failures),
        }

    recovered_attempts = recovered_attempts or []
    recovered_names = {item["trial"]: item.get("exception_type", "AgentTimeoutError") for item in recovered_attempts}
    # A recovered timeout dismisses only its own reason, so a provider error in its agent log still
    # fails. A transient failure is that provider error, which agents log as "API Error: 429", so
    # every reason of a recovered transient trial is dismissed with it.
    runtime_failures = [
        item
        for item in (runtime_failures or [])
        if item["trial"] not in recovered_names
        or not (
            recovered_names[item["trial"]] in _TRANSIENT_RECOVERY_TYPES
            or item.get("reason", "").startswith("AgentTimeoutError:")
        )
    ]
    reward_failures = [item for item in (reward_failures or []) if item["trial"] not in recovered_names]
    judge_failure_trials = {
        str(failure.get("_trial_root_name") or failure.get("trial_root_name") or failure.get("trial") or "")
        for failure in [*runtime_failures, *reward_failures]
        if str(failure.get("reason") or "").startswith("Required judge evaluation failed:")
    }
    errors: list[str] = [job_failure] if job_failure else []
    public_runtime_failures = _public_failure_list(runtime_failures)
    public_reward_failures = _public_failure_list(reward_failures)
    errors.extend(
        "Agent runtime failed in "
        f"{_published_trial_label(failure.get('trial', 'unknown trial'))}: "
        f"{_safe_diagnostic_text(failure.get('reason', 'unknown error'), max_len=2048)}"
        for failure in public_runtime_failures
    )
    errors.extend(
        "Unscoreable reward in "
        f"{_safe_diagnostic_text(failure.get('trial', 'unknown trial'), max_len=256)}: "
        f"{_safe_diagnostic_text(failure.get('reason', 'unknown error'), max_len=2048)}"
        for failure in public_reward_failures
    )
    if len(runtime_failures or []) > len(public_runtime_failures):
        errors.append(
            "Agent runtime failure details were truncated "
            f"(showing {len(public_runtime_failures)} of {len(runtime_failures or [])})"
        )
    if len(reward_failures or []) > len(public_reward_failures):
        errors.append(
            "Unscoreable reward details were truncated "
            f"(showing {len(public_reward_failures)} of {len(reward_failures or [])})"
        )

    def integrity_error(message: str) -> None:
        errors.append(message)
        if integrity_errors is not None:
            integrity_errors.append(message)

    expected_set = set(expected_ids)
    logical_passed: dict[str, bool] = {}
    for reward in _logical_attempt_rewards(rewards):
        score = _overall_score(reward)
        if score is not None:
            logical_passed[str(reward.get("_trial_root_name") or reward.get("_trial_name") or "")] = attempt_verdict(
                score, pass_threshold, reward=reward
            ).passed
    roots: dict[str, dict[str, Any]] = {}
    for reward in rewards:
        root = str(reward.get("_trial_root_name") or "").strip()
        published_root = _published_trial_label(root)
        case_id = _entry_id(reward, expected_set or None)
        step_name = str(reward.get("_step_name") or "").strip()
        if not root:
            integrity_error("A scored reward is missing its Harbor trial root name")
            continue
        if not case_id or case_id == "unknown":
            integrity_error(f"Scored trial {published_root!r} has no case identifier")
            continue
        score = overall_score(reward)
        if score is None:
            integrity_error(f"Scored trial {published_root!r} has incomplete or non-finite reward metrics")
            continue
        existing = roots.get(root)
        if existing is None:
            roots[root] = {
                "case_id": case_id,
                "steps": {step_name} if step_name else set(),
                "reward": reward,
                "passed": logical_passed.get(root, attempt_verdict(score, pass_threshold, reward=reward).passed),
                "attempt_ordinal": _attempt_ordinal(reward),
            }
            continue
        if existing["case_id"] != case_id:
            integrity_error(f"Harbor trial {published_root!r} maps to multiple cases")
        elif not step_name or step_name in existing["steps"]:
            integrity_error(f"Harbor trial {published_root!r} has duplicate reward rows")
        else:
            existing["steps"].add(step_name)

    by_case: dict[str, list[dict[str, Any]]] = {}
    for root_data in roots.values():
        by_case.setdefault(str(root_data["case_id"]), []).append(root_data)
    for attempts in by_case.values():
        attempts.sort(key=lambda item: _attempt_sort_key(item["reward"]))

    def _case_attempt_coverage(case_id: str, attempts: list[dict[str, Any]]) -> tuple[int, bool, bool]:
        recovered_ordinals = [item["attempt"] for item in recovered_attempts if item["case_id"] == case_id]
        explicit = [item["attempt_ordinal"] for item in attempts if item["attempt_ordinal"] is not None]
        all_explicit = len(explicit) == len(attempts) and bool(attempts)
        if explicit and len(explicit) != len(attempts):
            integrity_error(f"Scored case {case_id!r} mixes explicit and implicit attempt labels")
        if len(explicit + recovered_ordinals) != len(set(explicit + recovered_ordinals)):
            integrity_error(f"Scored case {case_id!r} has duplicate attempt ordinals")

        required = (
            expected_attempts_by_case.get(case_id, n_attempts) if expected_attempts_by_case is not None else n_attempts
        )
        if stop_on_pass:
            first_pass = next(
                ((index, item) for index, item in enumerate(attempts, start=1) if item["passed"]),
                None,
            )
            if first_pass is not None:
                observed_index, passed_attempt = first_pass
                required = int(passed_attempt["attempt_ordinal"] or observed_index)
        if required > n_attempts:
            integrity_error(f"Scored case {case_id!r} has an attempt ordinal above configured maximum {n_attempts}")

        expected_ordinals = set(range(1, required + 1))
        if expected_attempt_ordinals_by_case is not None and case_id in expected_attempt_ordinals_by_case:
            expected_ordinals = set(expected_attempt_ordinals_by_case[case_id])
            if stop_on_pass and first_pass is not None:
                expected_ordinals = {ordinal for ordinal in expected_ordinals if ordinal <= required}
            required = len(expected_ordinals)

        if all_explicit:
            actual_ordinals = set(explicit + recovered_ordinals)
            missing_ordinals = sorted(expected_ordinals - actual_ordinals)
            if attempt_slots is not None:
                attempt_slots[case_id] = {
                    "required": required,
                    "missing": len(missing_ordinals),
                    "missing_ordinals": missing_ordinals,
                }
            return required, bool(missing_ordinals), bool(actual_ordinals - expected_ordinals)
        if attempt_slots is not None:
            # Labelled jobs with nothing scored still owe every admitted ordinal.
            attempt_slots[case_id] = {
                "required": required,
                "missing": max(0, required - len(attempts)),
                "missing_ordinals": sorted(expected_ordinals)
                if not attempts and (stop_on_pass or (expected_attempt_ordinals_by_case or {}).get(case_id) is not None)
                else None,
            }
        return required, len(attempts) < required, len(attempts) > required

    missing: list[str] = []
    excess: list[str] = []
    expected_attempts = (
        0
        if stop_on_pass
        else (
            sum(expected_attempts_by_case.values())
            if expected_attempts_by_case is not None
            else expected_count * n_attempts
        )
    )
    case_ids = expected_ids or sorted(by_case)
    for case_id in case_ids:
        required, case_missing, case_excess = _case_attempt_coverage(case_id, by_case.get(case_id, []))
        if stop_on_pass:
            expected_attempts += required
        if case_missing:
            missing.append(case_id)
        if case_excess:
            excess.append(case_id)

    if expected_ids:
        unexpected = sorted(case_id for case_id in by_case if case_id not in expected_set)
        if unexpected:
            integrity_error(_sampled_case_id_diagnostic("Unexpected scored cases", unexpected))
    else:
        if expected_count and len(by_case) != expected_count:
            report_case_coverage = integrity_error if len(by_case) > expected_count else errors.append
            report_case_coverage(f"Scored case coverage is {len(by_case)}/{expected_count}")
        if stop_on_pass and expected_count > len(by_case):
            expected_attempts += (expected_count - len(by_case)) * n_attempts

    if missing:
        errors.append(_sampled_case_id_diagnostic("Missing scored attempts for cases", sorted(missing)))
    if excess:
        integrity_error(_sampled_case_id_diagnostic("Excess scored attempts for cases", sorted(excess)))

    scored_attempts = len(roots)
    physical_expected_attempts = expected_attempts
    expected_attempts -= len(recovered_attempts)
    transient_recovered = sum(kind in _TRANSIENT_RECOVERY_TYPES for kind in recovered_names.values())
    if scored_attempts != expected_attempts:
        errors.append(f"Scored attempt coverage is {scored_attempts}/{expected_attempts}")
    all_errors = list(
        dict.fromkeys(
            safe_error for error in errors if error if (safe_error := _safe_diagnostic_text(error, max_len=4096))
        )
    )
    errors = all_errors[:PUBLISHED_EXECUTION_ERRORS_MAX]
    return {
        "execution_status": "failed" if all_errors else "succeeded",
        "execution_errors": errors,
        "execution_error_details_total": len(all_errors),
        "execution_error_details_shown": len(errors),
        "execution_error_details_truncated": len(errors) < len(all_errors),
        "expected_cases": expected_count,
        "scored_cases": len(expected_set.intersection(by_case)) if expected_ids else len(by_case),
        "expected_attempts": expected_attempts,
        "scored_attempts": scored_attempts,
        "judge_failures": min(len(judge_failure_trials), max(0, expected_attempts - scored_attempts)),
        **(
            {
                "physical_expected_attempts": physical_expected_attempts,
                "recovered_attempts": recovered_attempts[:PUBLISHED_FAILURE_DETAILS_MAX],
                "recovered_attempts_total": len(recovered_attempts),
                **({"recovered_transient_total": transient_recovered} if transient_recovered else {}),
            }
            if recovered_attempts
            else {}
        ),
        **_failure_list_metadata("runtime_failure_details", runtime_failures),
        **_failure_list_metadata("reward_failure_details", reward_failures),
    }


def _fail_execution_with_error(execution: dict[str, Any], error: str) -> None:
    """Fail one execution summary and publish ``error`` within the bounded error contract."""
    execution["execution_status"] = "failed"
    errors = execution.get("execution_errors")
    if not isinstance(errors, list):
        errors = []
        execution["execution_errors"] = errors
    if error in errors:
        return
    raw_total = execution.get("execution_error_details_total")
    total = raw_total if isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total >= 0 else 0
    total = min(_MAX_JSON_SAFE_INTEGER, max(total, len(errors)) + 1)
    if len(errors) < PUBLISHED_EXECUTION_ERRORS_MAX:
        errors.append(error)
    execution["execution_error_details_total"] = total
    execution["execution_error_details_shown"] = len(errors)
    execution["execution_error_details_truncated"] = len(errors) < total


def _aggregate_execution(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate execution status while retaining hidden child error counts.

    Published error strings are deduplicated for display, but the total is an
    occurrence count summed from child summaries. Hidden child strings cannot
    be compared for uniqueness, so collapsing the total to the visible sample
    would falsely erase declared diagnostics.
    """
    active = [summary for summary in summaries if summary.get("execution_status") != "skipped"]
    all_errors = list(
        dict.fromkeys(str(error) for summary in active for error in summary.get("execution_errors", []) if error)
    )
    errors = all_errors[:PUBLISHED_EXECUTION_ERRORS_MAX]
    declared_total = 0
    child_truncated = False
    for summary in active:
        raw_errors = summary.get("execution_errors")
        visible_count = len([error for error in raw_errors if error]) if isinstance(raw_errors, list) else 0
        raw_total = summary.get("execution_error_details_total")
        child_total = (
            raw_total
            if isinstance(raw_total, int)
            and not isinstance(raw_total, bool)
            and 0 <= raw_total <= _MAX_JSON_SAFE_INTEGER
            else visible_count
        )
        child_total = max(child_total, visible_count)
        was_truncated = summary.get("execution_error_details_truncated") is True
        if was_truncated and child_total <= visible_count:
            child_total = min(_MAX_JSON_SAFE_INTEGER, visible_count + 1)
        declared_total = min(_MAX_JSON_SAFE_INTEGER, declared_total + child_total)
        child_truncated = child_truncated or was_truncated
    if not active:
        status = "skipped"
    elif declared_total or any(summary.get("execution_status") != "succeeded" for summary in active):
        status = "failed"
    else:
        status = "succeeded"
    return {
        "execution_status": status,
        "execution_errors": errors,
        "execution_error_details_total": declared_total,
        "execution_error_details_shown": len(errors),
        "execution_error_details_truncated": child_truncated or len(errors) < declared_total,
        "expected_attempts": sum(int(summary.get("expected_attempts", 0) or 0) for summary in active),
        "scored_attempts": sum(int(summary.get("scored_attempts", 0) or 0) for summary in active),
    }


# -- opt-in baseline-timeout tolerance (evidence half; rules in baseline_timeouts) --

_AGENT_TIMEOUT_SECONDS_RE = re.compile(r"after (\d+(?:\.\d+)?) seconds")
# Trial logs and trajectories are written by the agent under evaluation, so the
# tolerance checks read them anchored at the trial directory, bounded and
# without following links.
_TOLERANCE_EVIDENCE_MAX_BYTES = 64 * 1024 * 1024
# Provider overload, rate limiting or auth trouble that an agent can retry
# through until the execution timeout kills it, so no terminal error is ever
# written. A best-effort check on known provider error identifiers: Anthropic,
# OpenAI and Google error types and codes, litellm's RateLimitError, Claude
# Code's "API Error: <status>" and "Repeated 529 Overloaded", retry events'
# "error_status", the OpenAI SDK's "Error code: <status>", a JSON or Python
# "status"/"statusCode" field of 429 or 529 (OpenAI-compatible providers,
# OpenCode's APIError), and the "429 Too Many Requests" status line (Codex
# prints "status: 429 Too Many Requests"). Prose such as "rate limit" in
# fetched pages or answers does not count, nor does another bare HTTP status a
# page may print. A brief 5xx retry is common in healthy runs and does not
# count either.
_PROVIDER_DEGRADATION_RE = re.compile(
    rb"overloaded_error|server_is_overloaded|Repeated 529 Overloaded"
    rb"|rate_limit_error|rate_limit_exceeded|\"error\"\s*:\s*\"rate_limit\"|RateLimitError"
    rb"|insufficient_quota|RESOURCE_EXHAUSTED"
    rb"|authentication_error|permission_error|invalid[ _-]api[ _-]key"
    rb"|API Error:?\s*(?:401|403|429|529)\b"
    rb"|Error code:\s*(?:401|403|429|529)\b"
    rb"|\"error_status\"\s*:\s*(?:401|403|429|529)\b"
    rb"|[\"']status(?:_?code)?[\"']?\s*:\s*[\"']?(?:429|529)\b"
    rb"|\b429\s+Too Many Requests"
    rb"|\bstatus:?\s+(?:401|403)\s+(?:Unauthorized|Forbidden)",
    re.IGNORECASE,
)
# Where Harbor keeps a trial's text logs: single-step trials under agent/ or
# the trial root, multi-step native trials under steps/*/agent/. Every *.txt
# there is scanned, so a supported agent's own log name can never go unread.
_TRIAL_TEXT_LOG_GLOBS = ("agent/*.txt", "*.txt", "steps/*/agent/*.txt")
# Harbor's own trial text (exception.txt) is scanned too, but it is not the
# agent's log, so it never shows the agent was free of provider trouble.
_HARBOR_TRIAL_TEXT = frozenset(name for name in TRIAL_DIAGNOSTIC_ARTIFACTS if name.endswith(".txt"))
# The agent can write any number of files next to its log, so the scan reads
# at most this many; a trial over either bound cannot be cleared.
_TOLERANCE_LOG_MAX_FILES = 64


def _agent_timeout_seconds(reason: str) -> float | None:
    """Return the agent timeout budget named by a Harbor ``AgentTimeoutError`` message."""
    match = _AGENT_TIMEOUT_SECONDS_RE.search(reason)
    if match is None:
        return None
    seconds = float(match.group(1))
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def _positive_token_count(value: Any) -> int | None:
    """Return a positive whole token count the run record can hold, or None for anything else (never bool)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # The range checks come first: they compare big JSON integers without a
    # float conversion that could overflow, and generated JSON refuses any
    # count past the browser-safe integer range.
    if value < 1 or value > _MAX_JSON_SAFE_INTEGER or not math.isfinite(value) or value != int(value):
        return None
    return int(value)


def _read_trial_evidence(
    trial_dir: Path, relative_path: Path, max_bytes: int = _TOLERANCE_EVIDENCE_MAX_BYTES
) -> bytes | None:
    """Read one agent-written trial file safely; None when it does not exist.

    Raises ``SecurePathError`` or ``OSError`` when the file exists but cannot
    be read safely: a link, not a regular file, over ``max_bytes``, or unreadable.
    """
    if not os.path.lexists(trial_dir / relative_path):
        return None
    with SecureRoot(trial_dir) as secure_root:
        raw, _metadata = secure_root.read_bytes(relative_path, max_bytes)
    return raw


def _read_trial_trajectories(trial_dir: Path) -> Iterator[dict[str, Any]]:
    """Read bounded trajectory files from the trial root, agent, and native steps."""
    for path in (
        Path("trajectory.json"),
        Path("agent") / "trajectory.json",
        *(path.relative_to(trial_dir) for path in sorted(trial_dir.glob("steps/*/agent/trajectory.json"))),
    ):
        try:
            raw = _read_trial_evidence(trial_dir, path)
            trajectory = json.loads(raw) if raw is not None else None
        except (SecurePathError, ValueError, OSError, RecursionError, UnicodeError):
            continue
        if isinstance(trajectory, dict):
            yield trajectory


def _trial_output_tokens(trial_dir: Path, harbor_result: Mapping[str, Any]) -> int | None:
    """Return proof that the agent produced output before a trial ended, or None.

    Harbor's ``agent_result.n_output_tokens`` comes first; otherwise any
    trajectory's ``final_metrics.total_completion_tokens`` (root, ``agent/``
    or a native step). A missing or zero counter is no proof, and neither is
    a trajectory that cannot be read bounded and without following links.
    """
    agent_result = harbor_result.get("agent_result")
    tokens = _positive_token_count(agent_result.get("n_output_tokens") if isinstance(agent_result, dict) else None)
    if tokens is not None:
        return tokens
    for trajectory in _read_trial_trajectories(trial_dir):
        final_metrics = trajectory.get("final_metrics")
        if isinstance(final_metrics, dict):
            tokens = _positive_token_count(final_metrics.get("total_completion_tokens"))
            if tokens is not None:
                return tokens
    return None


def _trial_has_model_tokens(trial_dir: Path, harbor_result: Mapping[str, Any]) -> bool:
    """Check Harbor and ATIF for observed input or output token usage."""
    agent_result = harbor_result.get("agent_result")
    if isinstance(agent_result, dict) and any(
        _positive_token_count(agent_result.get(key)) for key in ("n_input_tokens", "n_output_tokens")
    ):
        return True
    for trajectory in _read_trial_trajectories(trial_dir):
        final_metrics = trajectory.get("final_metrics")
        if isinstance(final_metrics, dict) and any(
            _positive_token_count(final_metrics.get(key)) for key in ("total_prompt_tokens", "total_completion_tokens")
        ):
            return True
        steps = trajectory.get("steps")
        if isinstance(steps, list):
            for step in steps:
                metrics = step.get("metrics") if isinstance(step, dict) else None
                if isinstance(metrics, dict) and any(
                    _positive_token_count(metrics.get(key)) for key in ("prompt_tokens", "completion_tokens")
                ):
                    return True
    return False


def _provider_log_rejection(trial_dir: Path) -> str | None:
    """Return why a timed-out trial's logs cannot clear it of provider trouble, or None when they do.

    ``provider_degradation_observed`` when any text log shows provider
    overload, rate limiting or auth errors. Every line counts: an agent killed
    by the execution timeout while it retried never writes a terminal error. A
    log that cannot be read safely in full, or more logs or bytes than the
    bounds, counts as degradation, since it cannot be cleared. ``no_agent_log``
    when the trial left no agent log at all (Harbor's exception.txt is not one).
    """
    paths = [
        path.relative_to(trial_dir) for pattern in _TRIAL_TEXT_LOG_GLOBS for path in sorted(trial_dir.glob(pattern))
    ]
    if len(paths) > _TOLERANCE_LOG_MAX_FILES:
        return "provider_degradation_observed"
    budget = _TOLERANCE_EVIDENCE_MAX_BYTES
    agent_log_scanned = False
    for path in paths:
        try:
            raw = _read_trial_evidence(trial_dir, path, budget)
        except (SecurePathError, OSError):
            return "provider_degradation_observed"
        if raw is None:
            continue
        if _PROVIDER_DEGRADATION_RE.search(raw):
            return "provider_degradation_observed"
        budget -= len(raw)
        agent_log_scanned = agent_log_scanned or path.name not in _HARBOR_TRIAL_TEXT
    return None if agent_log_scanned else "no_agent_log"


def _job_has_unrecovered_agent_timeout(job_dir: Path, recovered: list[dict[str, Any]]) -> bool:
    """Return whether a trial of the job, other than a recovered attempt, recorded ``AgentTimeoutError``.

    Checks the trial and each native step. A baseline that failed without an
    agent execution timeout is not a tolerance case, so it gets no rejection
    or warning and fails exactly as it does without the option.
    """
    recovered_labels = {str(item.get("trial") or "") for item in recovered}
    try:
        entries = sorted(job_dir.iterdir())
    except OSError:
        return False
    for ordinal, trial_dir in enumerate(entries, start=1):
        if _inspect_trial_directory(trial_dir)[0] != "directory" or not _looks_like_trial_dir(trial_dir):
            continue
        if _published_trial_label(trial_dir.name, alias_ordinal=ordinal) in recovered_labels:
            continue
        harbor_result = _read_json(trial_dir / "result.json")
        if not isinstance(harbor_result, dict):
            continue
        root = harbor_result.get("exception_info")
        exception_types = [_exception_details(root)[0], *(kind for kind, _ in _step_exception_details(harbor_result))]
        if baseline_timeouts.TOLERATED_EXCEPTION_TYPE in exception_types:
            return True
    return False


def _with_skill_tolerance_rejection(
    execution: Mapping[str, Any],
    *,
    policy: str,
    job_failure: str,
    runtime_failures: list[dict[str, str]],
    trial_failures: list[dict[str, str]],
) -> str | None:
    """Check that the with-skill arm is complete and clean (T1); None when it is.

    ``runtime_failures`` and ``trial_failures`` are the active (unrecovered) rows.
    """
    if policy == CUSTOM_SCORE_POLICY:
        return "custom_only_grading"
    expected = execution.get("expected_attempts")
    if (
        execution.get("execution_status") != "succeeded"
        or not isinstance(expected, int)
        or expected < 1
        or execution.get("scored_attempts") != expected
    ):
        return "with_skill_incomplete"
    if execution.get("execution_errors") or job_failure or runtime_failures or trial_failures:
        return "with_skill_not_clean"
    return None


def _baseline_timeout_failures(
    *,
    job_dir: Path,
    rewards: list[dict[str, Any]],
    execution: Mapping[str, Any],
    slots: Mapping[str, Mapping[str, Any]],
    residual_errors: list[str],
    job_failure: str,
    runtime_failures: list[dict[str, str]],
    trial_failures: list[dict[str, str]],
    recovered: list[dict[str, Any]],
    expected_case_ids: list[str],
    case_id_by_task_selector: dict[str, str] | None,
    arm_suffix: str,
    task_entry_id_map: Mapping[str, str] | None,
    secret_values: Collection[str] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Gather the typed failures of a short baseline arm and check T2 to T7.

    Returns ``(failures, None)`` when every rule holds, otherwise
    ``([], code)``. ``rewards`` are the arm's scoreable rewards,
    ``execution`` its summary, ``slots`` the per-case attempt slots from
    :func:`_condition_execution_summary`, and ``residual_errors`` that
    summary's errors recomputed without any trial failures or job failure.
    The runtime and trial failure lists include recovered rows; those are
    set aside here, as they are for the summary. Harbor's errored count
    still includes the recovered timeouts, so the job failure may count them.
    """
    if not expected_case_ids:
        return [], "no_case_identity"
    expected_set = set(expected_case_ids)
    recovered_labels = {str(item.get("trial") or "") for item in recovered}
    scored_roots = {str(reward.get("_trial_root_name") or "") for reward in rewards}
    failures: list[dict[str, Any]] = []
    exception_reasons: dict[str, str] = {}
    recovered_timeouts = 0
    for ordinal, trial_dir in enumerate(sorted(job_dir.iterdir()), start=1):
        kind, _reason = _inspect_trial_directory(trial_dir)
        if kind == "link":
            return [], "unaccounted_trial"
        if kind != "directory" or not _looks_like_trial_dir(trial_dir):
            continue
        label = _published_trial_label(trial_dir.name, alias_ordinal=ordinal)
        harbor_result = _read_json(trial_dir / "result.json")
        harbor_result = harbor_result if isinstance(harbor_result, dict) else {}
        root_type, root_reason = _exception_details(harbor_result.get("exception_info"), secret_values=secret_values)
        if trial_dir.name in scored_roots:
            if root_type:
                return [], "timed_out_trial_scored"
            continue
        if label in recovered_labels:
            # A recovered agent timeout counts only toward Harbor's errored total below;
            # a recovered provider failure is not a timeout, so the option does not cover it.
            if root_type != baseline_timeouts.TOLERATED_EXCEPTION_TYPE:
                return [], "reason_not_tolerated"
            recovered_timeouts += 1
            continue
        if not harbor_result:
            return [], "unaccounted_trial"
        step_details = _step_exception_details(harbor_result)
        if any(kind == baseline_timeouts.TOLERATED_EXCEPTION_TYPE for kind, _detail in step_details):
            # Harbor records a native multi-step task's agent timeout on the
            # step and counts the trial as completed, so the trial carries no
            # root exception or errored count to bind. The option does not
            # cover these tasks.
            return [], "step_timeout_not_supported"
        selector = _task_selector_from_harbor_result(harbor_result)
        entry_id = _entry_id_from_harbor_result(
            harbor_result,
            case_id_by_task_selector,
            arm_suffix=arm_suffix,
            task_entry_id_map=task_entry_id_map,
        )
        if case_id_by_task_selector is None and entry_id:
            entry_id = _canonical_case_id(entry_id, expected_set)
        exception_reasons[label] = redact_sensitive_text(root_reason)
        failures.append(
            {
                "trial": label,
                "case_id": entry_id,
                "task": selector,
                "attempt": _structural_attempt_ordinal(trial_dir.name, selector) if selector else None,
                "exception_types": [
                    exception_type
                    for exception_type, _detail in ((root_type, root_reason), *step_details)
                    if exception_type
                ],
                "output_tokens": _trial_output_tokens(trial_dir, harbor_result),
                "timeout_seconds": _agent_timeout_seconds(root_reason),
                "_trial_dir": trial_dir,
            }
        )

    if code := baseline_timeouts.check_failures(
        expected_attempts=execution.get("expected_attempts"),
        scored_attempts=execution.get("scored_attempts"),
        slots=slots,
        failures=failures,
    ):
        return [], code

    # Every failed trial is a typed timeout, once, and each reports exactly its
    # own timeout: a verifier failure, an invalid reward row or an agent log
    # runtime error on a timed-out trial is evidence these rules cannot explain.
    def _matches(rows: list[dict[str, str]]) -> bool:
        active = [row for row in rows if str(row.get("trial") or "") not in recovered_labels]
        return len(active) == len(exception_reasons) and all(
            exception_reasons.get(str(row.get("trial") or "")) == str(row.get("reason") or "") for row in active
        )

    if not _matches(trial_failures):
        return [], "untyped_trial_failure"
    if not _matches(runtime_failures):
        return [], "agent_runtime_failure"

    # T7: the baseline's errors are only the ones these timeouts produce.
    allowed = {
        _safe_diagnostic_text(
            _sampled_case_id_diagnostic(
                "Missing scored attempts for cases", sorted({str(failure["case_id"]) for failure in failures})
            ),
            max_len=4096,
        ),
        f"Scored attempt coverage is {execution.get('scored_attempts')}/{execution.get('expected_attempts')}",
    }
    if recovered_timeouts != len(recovered_labels) or job_failure not in {
        "",
        baseline_timeouts.JOB_FAILURE.format(count=len(failures) + recovered_timeouts),
    }:
        return [], "unbound_error"
    if any(error not in allowed for error in residual_errors):
        return [], "unbound_error"

    for failure in failures:
        if rejection := _provider_log_rejection(failure.pop("_trial_dir")):
            return [], rejection
    return failures, None


def _observe_private_trials(agent, arm, job_dir, collected, scoreable, selector_map) -> None:
    """Hand existing observations to an active private hook without affecting ordinary collection."""
    runtime = sys.modules.get("skillevaluator.tier3.plugin_execution")
    hooks = runtime.active_runtime() if runtime is not None else None
    observe = getattr(hooks, "observe_collected_trials", None)
    if observe is not None:
        try:
            observe(agent, arm, job_dir, collected, scoreable, selector_map)
        except Exception as exc:
            logger.warning("Private evidence handoff failed: %s", _safe_diagnostic_text(exc, max_len=300))


def collect_harbor_results(
    skill_name: str,
    agents: list[str],
    output_dir: Path,
    jobs_dir: Path,
    *,
    skip_baseline: bool = False,
    skip_with_skill: bool = False,
    reused_baseline_dir: Path | None = None,
    n_attempts: int = 1,
    pass_threshold: float = 0.50,
    stop_on_pass: bool = False,
    expected_cases: int | None = None,
    expected_case_ids: list[str] | None = None,
    case_id_by_task_selector: dict[str, str] | None = None,
    expected_trials: int | None = None,
    expected_total_trials: int | None = None,
    env_mode: str | None = None,
    agent_models: dict[str, dict[str, str]] | None = None,
    launch_errors: list[str] | None = None,
    grading_mode: str | None = None,
    tolerate_baseline_timeouts: bool = False,
    budget_not_run: list[dict[str, Any]] | None = None,
    secret_values: Iterable[str] | None = None,
    staged_task_roots: Mapping[str, tuple[Path | None, Path | None]] | None = None,
) -> dict[str, Any]:
    """Collect results from Harbor jobs into evals/results/<agent>/ structure.

    Returns a dict with per-agent scores, lift, and a cross-agent comparison.
    ``skip_with_skill`` collects only the baseline arm of a baseline-only run:
    the with-skill arm is recorded as skipped and no lift is computed.
    ``grading_mode`` labels a condition with no scoreable reward with the
    requested metric set and score policy; observed rewards still declare
    their own.
    ``tolerate_baseline_timeouts`` keeps an agent scored on its clean
    with-skill arm when its baseline fell short only through agent execution
    timeouts (see :mod:`skillevaluator.tier3.harbor.baseline_timeouts`); it
    needs both arms run in this collection (no reused baseline) and dimension
    grading, and ``launch_errors`` must be the runner's launch errors so the
    run-level rule can account for them.
    ``secret_values`` are the run's exact credential values. The persisted trial copies mask each value of at
    least eight characters, in addition to common key shapes.
    """
    if skip_baseline and skip_with_skill:
        raise ValueError("skip_baseline and skip_with_skill are mutually exclusive (no arm would run)")
    if expected_trials is not None and expected_total_trials is not None and expected_trials != expected_total_trials:
        raise ValueError("Conflicting expected trial counts were provided")
    if expected_trials is None:
        expected_trials = expected_total_trials
    expected_case_ids = _validated_expected_case_ids(expected_case_ids)
    case_id_by_task_selector = _validated_case_id_by_task_selector(
        case_id_by_task_selector,
        expected_case_ids,
    )
    budget_not_run = budget_not_run or []
    exact_values = _exact_artifact_values(secret_values)
    launch_errors = _mask_exact_values(launch_errors, exact_values)  # masked before each is bounded

    def budget_expectations(
        agent: str,
        arm: str,
    ) -> tuple[int | None, list[str] | None, int | None, dict[str, int] | None, dict[str, set[int]] | None, bool]:
        matching = [
            item
            for item in budget_not_run
            if item.get("agent") == agent
            and item.get("arm") in {arm, f"{arm}_skill"}
            and item.get("reason") in {None, "budget_exhausted"}
        ]
        if not matching:
            return expected_trials, expected_case_ids, expected_cases, None, None, False
        attempts_by_case: dict[str, int] = {}
        omitted_ordinals: dict[str, set[int]] = {}
        for item in matching:
            selector = str(item.get("case_id") or "")
            case_id = (case_id_by_task_selector or {}).get(selector, selector)
            attempts_by_case[case_id] = attempts_by_case.get(case_id, 0) + 1
            if type(attempt := item.get("attempt")) is int and 1 <= attempt <= n_attempts:
                omitted_ordinals.setdefault(case_id, set()).add(attempt)
        active_ids = [case_id for case_id in (expected_case_ids or []) if attempts_by_case.get(case_id, 0) < n_attempts]
        if expected_case_ids:
            active_case_ids: list[str] | None = active_ids
            active_cases = len(active_ids)
            attempt_counts = {case_id: max(0, n_attempts - attempts_by_case.get(case_id, 0)) for case_id in active_ids}
        else:
            fully_not_run = sum(count >= n_attempts for count in attempts_by_case.values())
            active_case_ids = None
            active_cases = max(0, (expected_cases or 0) - fully_not_run)
            attempt_counts = {
                case_id: max(0, n_attempts - count) for case_id, count in attempts_by_case.items() if count < n_attempts
            }
        attempt_ordinals = {
            case_id: set(range(1, n_attempts + 1)) - omitted_ordinals[case_id]
            for case_id, count in attempts_by_case.items()
            if case_id in attempt_counts and len(omitted_ordinals.get(case_id, set())) == count
        }
        actual_trials = None if expected_trials is None else max(0, expected_trials - len(matching))
        denied_slots = {
            (
                (case_id_by_task_selector or {}).get(str(item.get("case_id") or ""), str(item.get("case_id") or "")),
                attempt,
            )
            for item in matching
            if item.get("reason") == "budget_exhausted"
            and type(attempt := item.get("attempt")) is int
            and 1 <= attempt <= n_attempts
        }
        denied_cases = {
            case_id
            for case_id, _ in denied_slots
            if case_id and all((case_id, attempt) in denied_slots for attempt in range(1, n_attempts + 1))
        }
        if expected_case_ids:
            budget_denied = set(expected_case_ids) <= denied_cases
        elif expected_cases is not None:
            budget_denied = expected_cases > 0 and len(denied_cases) == expected_cases
        else:
            budget_denied = bool(expected_trials and len(denied_cases) * n_attempts == expected_trials)
        return actual_trials, active_case_ids, active_cases, attempt_counts, attempt_ordinals, budget_denied

    # Unscored conditions keep the requested grading policy instead of
    # falling back to the default metric set, which custom_only never grades.
    fallback_metric_set, fallback_metrics = (
        (CUSTOM_ONLY_METRIC_SET, ()) if grading_mode == "custom_only" else (DEFAULT_METRIC_SET, DISPLAY_METRICS)
    )
    fallback_policy = score_policy_for_metrics(fallback_metrics)
    all_results: dict[str, Any] = {
        "agents": {},
        "metric_set": fallback_metric_set,
        "metrics": list(fallback_metrics),
        "score_policy": fallback_policy,
        "attempt_policy": {
            "max_attempts": n_attempts,
            "pass_threshold": pass_threshold,
            "stop_on_pass": stop_on_pass,
            "score_definition": score_definition(fallback_metrics),
            "score_policy": fallback_policy,
        },
    }

    _prepare_generated_outputs(output_dir, agents)
    # A reused baseline did not run here, so it has no timeouts to judge.
    tolerance_on = (
        tolerate_baseline_timeouts
        and not skip_baseline
        and not skip_with_skill
        and reused_baseline_dir is None
        and grading_mode != "custom_only"
    )
    tolerance_candidates: dict[str, list[dict[str, Any]]] = {}
    tolerance_records: dict[str, dict[str, Any]] = {}
    tolerance_rejected: dict[str, str] = {}

    for agent in agents:
        (
            with_expected_trials,
            with_expected_case_ids,
            with_expected_cases,
            with_expected_attempts,
            with_expected_ordinals,
            with_budget_denied,
        ) = budget_expectations(agent, "with")
        (
            without_expected_trials,
            without_expected_case_ids,
            without_expected_cases,
            without_expected_attempts,
            without_expected_ordinals,
            without_budget_denied,
        ) = budget_expectations(agent, "without")
        if skip_baseline:
            agent_expected_case_ids = with_expected_case_ids
        elif with_expected_case_ids is not None and without_expected_case_ids is not None:
            agent_expected_case_ids = [
                case_id for case_id in with_expected_case_ids if case_id in set(without_expected_case_ids)
            ]
        else:
            agent_expected_case_ids = expected_case_ids
        model_info = agent_models.get(agent, {}) if agent_models else {}
        agent_model = _bounded_reward_metadata_text(model_info.get("model"))
        agent_model_source = _bounded_reward_metadata_text(model_info.get("source"))
        agent_dir = output_dir / agent

        with_job_name = f"{skill_name}-{agent}-with"
        # A skipped arm never adopts a stale job left in a reused jobs directory.
        with_job_dir = None if skip_with_skill or with_budget_denied else _find_job_dir(jobs_dir, with_job_name)

        with_collected_rewards: list[dict[str, Any]] = []
        with_rewards: list[dict[str, Any]] = []
        with_logical_rewards: list[dict[str, Any]] = []
        with_mixed_metric_contracts = False
        with_scores: dict[str, float] = {}
        with_custom_scores: dict[str, float] = {}
        with_pass: dict[str, Any] = {}
        with_runtime_failures: list[dict[str, str]] = []
        with_trial_failures: list[dict[str, str]] = []
        with_job_failure = ""
        with_recovered: list[dict[str, Any]] = []
        with_job_recovered = False
        with_execution: dict[str, Any] = {}
        with_integrity_errors: list[str] = []
        with_overall_score: float | None = None
        with_policy = fallback_policy
        with_policy_ambiguous = False
        with_metrics: tuple[str, ...] = ()
        with_summary: dict[str, Any] | None = None
        with_not_applicable: list[str] = []

        with_arm_suffix = "-with-skill" if not skip_baseline else ""
        if with_job_dir:
            with_job_ok, with_job_failure = validate_harbor_job_result(
                with_job_dir / "result.json",
                expected_trials=with_expected_trials,
                secret_values=exact_values,
            )
            with_job_failure = _published_job_failure(with_job_failure)
            with_runtime_failures = _extract_agent_runtime_failures(with_job_dir, secret_values=exact_values)
            with_trial_failures = _extract_trial_failures(with_job_dir, secret_values=exact_values)
            preserve_partial = _can_preserve_partial_rewards(with_job_dir, with_trial_failures)
            # Runner-owned selector maps are authoritative; staged task files only
            # resolve identities for direct callers that do not supply one.
            with_task_entry_ids = (
                _staged_task_entry_id_map(output_dir, agent, "with", arm_suffix=with_arm_suffix)
                if case_id_by_task_selector is None
                else None
            )
            with_collected_rewards = (
                _extract_rewards(
                    with_job_dir,
                    case_id_by_task_selector,
                    arm_suffix=with_arm_suffix,
                    task_entry_id_map=with_task_entry_ids,
                    secret_values=exact_values,
                )
                if with_job_ok or preserve_partial
                else []
            )
            with_rewards, invalid_score_failures = _partition_scoreable_rewards(
                with_collected_rewards, integrity_errors=with_integrity_errors
            )
            _observe_private_trials(
                agent, "with_skill", with_job_dir, with_collected_rewards, with_rewards, case_id_by_task_selector
            )
            with_recovered = (
                _recovered_timeout_attempts(
                    with_job_dir,
                    with_rewards,
                    n_attempts=n_attempts,
                    pass_threshold=pass_threshold,
                    runtime_failures=with_runtime_failures,
                    secret_values=exact_values,
                )
                if stop_on_pass
                else []
            )
            with_job_recovered = _recovered_job_failure(with_job_dir, with_trial_failures, with_recovered)
            with_logical_rewards = _logical_attempt_rewards(with_rewards)
            with_mixed_metric_contracts = rewards_have_mixed_metric_contracts(with_rewards)
            with_trial_failures.extend(invalid_score_failures)
            with_scores, with_metric_set, with_metrics = average_metrics(with_logical_rewards)
            if not with_logical_rewards:
                with_metric_set, with_metrics = fallback_metric_set, fallback_metrics
            with_not_applicable = not_applicable_metrics(with_logical_rewards, with_metrics)
            with_policy, with_policy_ambiguous = _score_policy_for_rewards(with_logical_rewards, with_metrics)
            all_results["metric_set"] = with_metric_set
            all_results["metrics"] = list(with_metrics)
            all_results["attempt_policy"]["score_definition"] = _score_definition_for_policy(with_metrics, with_policy)
            all_results["score_policy"] = with_policy
            all_results["attempt_policy"]["score_policy"] = with_policy
            with_custom_scores = average_custom_metrics(with_logical_rewards)
            with_pass = _pass_summary(
                with_logical_rewards,
                n_attempts=n_attempts,
                pass_threshold=pass_threshold,
                stop_on_pass=stop_on_pass,
                expected_cases=with_expected_cases,
                expected_case_ids=with_expected_case_ids,
                expected_attempts_by_case=with_expected_attempts,
                expected_attempt_ordinals_by_case=with_expected_ordinals,
                recovered_attempts=with_recovered,
            )
            with_execution = _condition_execution_summary(
                with_rewards,
                integrity_errors=with_integrity_errors,
                expected_case_ids=with_expected_case_ids,
                expected_cases=with_expected_cases,
                n_attempts=n_attempts,
                job_failure="" if with_job_recovered else with_job_failure,
                recovered_attempts=with_recovered,
                runtime_failures=with_runtime_failures,
                reward_failures=with_trial_failures,
                stop_on_pass=stop_on_pass,
                pass_threshold=pass_threshold,
                expected_attempts_by_case=with_expected_attempts,
                expected_attempt_ordinals_by_case=with_expected_ordinals,
            )
            if with_policy == "mixed-score-policies":
                _fail_execution_with_error(with_execution, "Conflicting score policies within the with-skill condition")
            if (
                with_execution["execution_status"] != "succeeded"
                and 0 < with_execution["scored_attempts"] < with_execution["expected_attempts"]
                and with_policy != "mixed-score-policies"
                and not with_integrity_errors
            ):
                with_pass = _partial_pass_summary(with_pass)
            elif with_execution["execution_status"] != "succeeded":
                with_scores = {}
                with_custom_scores = {}
                with_pass = {}
            with_overall_score = (
                _aggregate_condition_overall(
                    with_scores,
                    with_metrics,
                    with_logical_rewards,
                    score_policy=with_policy,
                    mixed_metric_contracts=with_mixed_metric_contracts,
                    not_applicable=with_not_applicable,
                )
                if with_execution["execution_status"] == "succeeded"
                else None
            )
            _save_trials(
                with_collected_rewards,
                agent_dir / "with-skill" / "trials",
                with_job_dir,
                skill_name=skill_name,
                agent=agent,
                variant="with_skill",
                agent_model=agent_model,
                agent_model_source=agent_model_source,
                expected_case_ids=expected_case_ids,
                case_id_by_task_selector=case_id_by_task_selector,
                arm_suffix=with_arm_suffix,
                task_entry_id_map=with_task_entry_ids,
                secret_values=exact_values,
                staged_task_root=(staged_task_roots or {}).get(agent, (None, None))[0],
                env_mode=env_mode,
            )
            with_summary = {
                "agent": agent,
                "model": agent_model,
                "model_source": agent_model_source,
                "scores": with_scores,
                "custom_scores": with_custom_scores,
                "overall_score": with_overall_score,
                "metric_set": with_metric_set,
                "metrics": list(with_metrics),
                "score_policy": with_policy,
                "dimensions": dimension_scores(with_scores, with_not_applicable),
                "not_applicable_metrics": with_not_applicable,
                "not_applicable_counts": not_applicable_counts(with_logical_rewards, with_metrics),
                "num_trials": len(with_logical_rewards),
                "num_reward_rows": len(with_collected_rewards),
                "mixed_metric_contracts": with_mixed_metric_contracts,
                "skill_activation": summarize_skill_activation(with_rewards),
                "pass_at_k": _public_pass_summary(with_pass),
                **with_execution,
                "job_failure": "" if with_job_recovered else with_job_failure,
                "historical_job_failure": with_job_failure if with_job_recovered else "",
                "trial_failures": _public_failure_list(
                    _split_recovered_failures(with_trial_failures, with_recovered)[0]
                ),
                "recovered_trial_failures": _public_failure_list(
                    _split_recovered_failures(with_trial_failures, with_recovered)[1]
                ),
                **_failure_list_metadata(
                    "trial_failure_details", _split_recovered_failures(with_trial_failures, with_recovered)[0]
                ),
            }
            _write_generated_root_json(agent_dir / "with-skill" / "summary.json", output_dir, with_summary)
            logger.debug(
                "Agent %s with-skill: %d trials, scores=%s",
                agent,
                len(with_logical_rewards),
                with_scores,
            )
        elif not skip_with_skill and not with_budget_denied:
            with_job_failure = f"No Harbor job found for {with_job_name}"
            logger.warning("No Harbor job found for %s (with-skill)", with_job_name)
            prefix = f"{agent} with-skill Harbor run failed: "
            with_job_failure = next(
                (error.removeprefix(prefix) for error in (launch_errors or []) if error.startswith(prefix)),
                f"Harbor job directory was not created: {with_job_name}",
            )
            with_job_failure = _published_job_failure(with_job_failure)

        if not with_execution:
            with_execution = _condition_execution_summary(
                with_rewards,
                expected_case_ids=with_expected_case_ids,
                expected_cases=with_expected_cases,
                n_attempts=n_attempts,
                job_failure=with_job_failure,
                runtime_failures=with_runtime_failures,
                skipped=skip_with_skill or with_budget_denied,
                stop_on_pass=stop_on_pass,
                pass_threshold=pass_threshold,
            )
        if with_budget_denied:
            with_execution["skip_reason"] = "budget_exhausted"
        # A skipped with-skill arm still writes its summary: report loading keys
        # agent presence on it, and its "skipped" status marks a baseline-only run.
        # A with-skill job that never started records the requested grading
        # policy, like an arm whose attempts all failed; a skipped arm was never
        # graded, so it records no metric set or score policy. Both keep
        # metrics [], matching the returned agent result.
        if with_job_dir is None:
            summary_dir = agent_dir / "with-skill"
            summary_dir.mkdir(parents=True, exist_ok=True)
            _write_generated_root_json(
                summary_dir / "summary.json",
                output_dir,
                {
                    "agent": agent,
                    "model": agent_model,
                    "model_source": agent_model_source,
                    "scores": {},
                    "custom_scores": {},
                    "overall_score": None,
                    **({} if skip_with_skill else {"metric_set": fallback_metric_set}),
                    "metrics": [],
                    **({} if skip_with_skill else {"score_policy": fallback_policy}),
                    "dimensions": {},
                    "num_trials": 0,
                    "num_reward_rows": 0,
                    "mixed_metric_contracts": False,
                    "pass_at_k": {},
                    **with_execution,
                    "job_failure": with_job_failure,
                    "trial_failures": [],
                    **({"skill_activation": _skipped_with_skill_activation()} if skip_with_skill else {}),
                },
            )

        without_collected_rewards: list[dict[str, Any]] = []
        without_rewards: list[dict[str, Any]] = []
        without_logical_rewards: list[dict[str, Any]] = []
        without_mixed_metric_contracts = False
        without_scores: dict[str, float] = {}
        without_custom_scores: dict[str, float] = {}
        without_pass: dict[str, Any] = {}
        without_collected_rewards: list[dict[str, Any]] = []
        without_runtime_failures: list[dict[str, str]] = []
        without_trial_failures: list[dict[str, str]] = []
        without_job_failure = ""
        without_recovered: list[dict[str, Any]] = []
        without_job_recovered = False
        without_execution: dict[str, Any] = {}
        without_integrity_errors: list[str] = []
        without_overall_score: float | None = None
        without_policy = fallback_policy
        without_policy_ambiguous = False
        without_metrics: tuple[str, ...] = ()
        without_summary: dict[str, Any] | None = None
        without_not_applicable: list[str] = []
        without_job_dir: Path | None = None
        without_slots: dict[str, dict[str, Any]] = {}
        without_identity: dict[str, Any] = {}
        if not skip_baseline and not without_budget_denied:
            without_job_name = f"{skill_name}-{agent}-without"
            without_job_dir = (
                reused_baseline_dir / agent / "without-skill"
                if reused_baseline_dir is not None
                else _find_job_dir(jobs_dir, without_job_name)
            )

            if without_job_dir:
                if reused_baseline_dir is not None:
                    without_job_ok, without_job_failure = True, ""
                    without_collected_rewards = load_baseline_rows(reused_baseline_dir, agent)
                    without_rewards, invalid_score_failures = _partition_scoreable_rewards(
                        without_collected_rewards, integrity_errors=without_integrity_errors
                    )
                else:
                    without_job_ok, without_job_failure = validate_harbor_job_result(
                        without_job_dir / "result.json",
                        expected_trials=without_expected_trials,
                        secret_values=exact_values,
                    )
                    without_job_failure = _published_job_failure(without_job_failure)
                    without_runtime_failures = _extract_agent_runtime_failures(
                        without_job_dir, secret_values=exact_values
                    )
                    without_trial_failures = _extract_trial_failures(without_job_dir, secret_values=exact_values)
                    preserve_partial = _can_preserve_partial_rewards(without_job_dir, without_trial_failures)
                    # The runner stages unsuffixed task names when only one arm runs.
                    without_arm_suffix = "-without-skill" if not skip_with_skill else ""
                    without_task_entry_ids = (
                        _staged_task_entry_id_map(output_dir, agent, "without", arm_suffix=without_arm_suffix)
                        if case_id_by_task_selector is None
                        else None
                    )
                    without_identity = {"arm_suffix": without_arm_suffix, "task_entry_id_map": without_task_entry_ids}
                    without_collected_rewards = (
                        _extract_rewards(
                            without_job_dir,
                            case_id_by_task_selector,
                            arm_suffix=without_arm_suffix,
                            task_entry_id_map=without_task_entry_ids,
                            secret_values=exact_values,
                        )
                        if without_job_ok or preserve_partial
                        else []
                    )
                    without_rewards, invalid_score_failures = _partition_scoreable_rewards(
                        without_collected_rewards, integrity_errors=without_integrity_errors
                    )
                    _observe_private_trials(
                        agent,
                        "without_skill",
                        without_job_dir,
                        without_collected_rewards,
                        without_rewards,
                        case_id_by_task_selector,
                    )
                    without_recovered = (
                        _recovered_timeout_attempts(
                            without_job_dir,
                            without_rewards,
                            n_attempts=n_attempts,
                            pass_threshold=pass_threshold,
                            runtime_failures=without_runtime_failures,
                            secret_values=exact_values,
                        )
                        if stop_on_pass
                        else []
                    )
                    without_job_recovered = _recovered_job_failure(
                        without_job_dir, without_trial_failures, without_recovered
                    )
                without_logical_rewards = _logical_attempt_rewards(without_rewards)
                without_mixed_metric_contracts = rewards_have_mixed_metric_contracts(without_rewards)
                without_trial_failures.extend(invalid_score_failures)
                without_scores, without_metric_set, without_metrics = average_metrics(without_logical_rewards)
                if not without_logical_rewards:
                    without_metric_set, without_metrics = fallback_metric_set, fallback_metrics
                without_not_applicable = not_applicable_metrics(without_logical_rewards, without_metrics)
                without_policy, without_policy_ambiguous = _score_policy_for_rewards(
                    without_logical_rewards, without_metrics
                )
                if skip_with_skill:
                    # The baseline is the only scored arm, so it owns the run's metric contract.
                    all_results["metric_set"] = without_metric_set
                    all_results["metrics"] = list(without_metrics)
                    all_results["attempt_policy"]["score_definition"] = _score_definition_for_policy(
                        without_metrics, without_policy
                    )
                without_custom_scores = average_custom_metrics(without_logical_rewards)
                without_pass = _pass_summary(
                    without_logical_rewards,
                    n_attempts=n_attempts,
                    pass_threshold=pass_threshold,
                    stop_on_pass=stop_on_pass,
                    expected_cases=without_expected_cases,
                    expected_case_ids=without_expected_case_ids,
                    expected_attempts_by_case=without_expected_attempts,
                    expected_attempt_ordinals_by_case=without_expected_ordinals,
                    recovered_attempts=without_recovered,
                )
                without_execution = _condition_execution_summary(
                    without_rewards,
                    integrity_errors=without_integrity_errors,
                    expected_case_ids=without_expected_case_ids,
                    expected_cases=without_expected_cases,
                    n_attempts=n_attempts,
                    job_failure="" if without_job_recovered else without_job_failure,
                    recovered_attempts=without_recovered,
                    runtime_failures=without_runtime_failures,
                    reward_failures=without_trial_failures,
                    stop_on_pass=stop_on_pass,
                    pass_threshold=pass_threshold,
                    attempt_slots=without_slots if tolerance_on else None,
                    expected_attempts_by_case=without_expected_attempts,
                    expected_attempt_ordinals_by_case=without_expected_ordinals,
                )
                if without_policy == "mixed-score-policies":
                    _fail_execution_with_error(
                        without_execution,
                        "Conflicting score policies within the without-skill condition",
                    )
                if (
                    without_execution["execution_status"] != "succeeded"
                    and 0 < without_execution["scored_attempts"] < without_execution["expected_attempts"]
                    and without_policy != "mixed-score-policies"
                    and not without_integrity_errors
                ):
                    without_pass = _partial_pass_summary(without_pass)
                elif without_execution["execution_status"] != "succeeded":
                    without_scores = {}
                    without_custom_scores = {}
                    without_pass = {}
                without_overall_score = (
                    _aggregate_condition_overall(
                        without_scores,
                        without_metrics,
                        without_logical_rewards,
                        score_policy=without_policy,
                        mixed_metric_contracts=without_mixed_metric_contracts,
                        not_applicable=without_not_applicable,
                    )
                    if without_execution["execution_status"] == "succeeded"
                    else None
                )
                if reused_baseline_dir is not None:
                    for source_reward in (without_job_dir / "trials").glob("*/reward.json"):
                        target = agent_dir / "without-skill" / "trials" / source_reward.parent.name
                        target.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source_reward, target / "reward.json")
                        for artifact in ("trajectory.json", "result.json"):
                            source = source_reward.with_name(artifact)
                            if source.is_file() and not source.is_symlink():
                                shutil.copyfile(source, target / artifact)
                else:
                    _save_trials(
                        without_collected_rewards,
                        agent_dir / "without-skill" / "trials",
                        without_job_dir,
                        skill_name=skill_name,
                        agent=agent,
                        variant="without_skill",
                        agent_model=agent_model,
                        agent_model_source=agent_model_source,
                        expected_case_ids=expected_case_ids,
                        case_id_by_task_selector=case_id_by_task_selector,
                        arm_suffix=without_arm_suffix,
                        task_entry_id_map=without_task_entry_ids,
                        secret_values=exact_values,
                        staged_task_root=(staged_task_roots or {}).get(agent, (None, None))[1],
                        env_mode=env_mode,
                    )
                without_summary = {
                    "reused": reused_baseline_dir is not None,
                    "agent": agent,
                    "model": agent_model,
                    "model_source": agent_model_source,
                    "scores": without_scores,
                    "custom_scores": without_custom_scores,
                    "overall_score": without_overall_score,
                    "metric_set": without_metric_set,
                    "metrics": list(without_metrics),
                    "score_policy": without_policy,
                    "dimensions": dimension_scores(without_scores, without_not_applicable),
                    "not_applicable_metrics": without_not_applicable,
                    "not_applicable_counts": not_applicable_counts(without_logical_rewards, without_metrics),
                    "num_trials": len(without_logical_rewards),
                    "num_reward_rows": len(without_collected_rewards),
                    "mixed_metric_contracts": without_mixed_metric_contracts,
                    "pass_at_k": _public_pass_summary(without_pass),
                    **without_execution,
                    "job_failure": "" if without_job_recovered else without_job_failure,
                    "historical_job_failure": without_job_failure if without_job_recovered else "",
                    "trial_failures": _public_failure_list(
                        _split_recovered_failures(without_trial_failures, without_recovered)[0]
                    ),
                    "recovered_trial_failures": _public_failure_list(
                        _split_recovered_failures(without_trial_failures, without_recovered)[1]
                    ),
                    **_failure_list_metadata(
                        "trial_failure_details",
                        _split_recovered_failures(without_trial_failures, without_recovered)[0],
                    ),
                }
                _write_generated_root_json(agent_dir / "without-skill" / "summary.json", output_dir, without_summary)
                logger.debug(
                    "Agent %s without-skill: %d trials, scores=%s",
                    agent,
                    len(without_logical_rewards),
                    without_scores,
                )
            else:
                without_job_failure = f"No Harbor job found for {without_job_name}"
                logger.warning("No Harbor job found for %s (without-skill)", without_job_name)
                prefix = f"{agent} without-skill Harbor run failed: "
                without_job_failure = next(
                    (error.removeprefix(prefix) for error in (launch_errors or []) if error.startswith(prefix)),
                    f"Harbor job directory was not created: {without_job_name}",
                )
                without_job_failure = _published_job_failure(without_job_failure)

        if not without_execution:
            without_execution = _condition_execution_summary(
                without_rewards,
                expected_case_ids=without_expected_case_ids,
                expected_cases=without_expected_cases,
                n_attempts=n_attempts,
                job_failure=without_job_failure,
                runtime_failures=without_runtime_failures,
                skipped=skip_baseline or without_budget_denied,
                stop_on_pass=stop_on_pass,
                pass_threshold=pass_threshold,
                expected_attempts_by_case=without_expected_attempts,
                expected_attempt_ordinals_by_case=without_expected_ordinals,
            )
        if without_budget_denied:
            without_execution["skip_reason"] = "budget_exhausted"
        if not skip_baseline and without_job_dir is None:
            summary_dir = agent_dir / "without-skill"
            summary_dir.mkdir(parents=True, exist_ok=True)
            _write_generated_root_json(
                summary_dir / "summary.json",
                output_dir,
                {
                    "agent": agent,
                    "model": agent_model,
                    "model_source": agent_model_source,
                    "scores": {},
                    "custom_scores": {},
                    "overall_score": None,
                    "metric_set": fallback_metric_set,
                    "metrics": [],
                    "score_policy": fallback_policy,
                    "dimensions": {},
                    "num_trials": 0,
                    "num_reward_rows": 0,
                    "mixed_metric_contracts": False,
                    "pass_at_k": {},
                    **without_execution,
                    "job_failure": without_job_failure,
                    "trial_failures": [],
                },
            )

        if (
            not skip_baseline
            and with_execution.get("execution_status") == "succeeded"
            and without_execution.get("execution_status") == "succeeded"
            and with_policy != without_policy
            and set(with_metrics) == set(without_metrics)
        ):
            if with_policy_ambiguous and not without_policy_ambiguous:
                with_policy = without_policy
                if with_summary is not None:
                    with_summary["score_policy"] = with_policy
                    _write_generated_root_json(agent_dir / "with-skill" / "summary.json", output_dir, with_summary)
            elif without_policy_ambiguous and not with_policy_ambiguous:
                without_policy = with_policy
                if without_summary is not None:
                    without_summary["score_policy"] = without_policy
                    _write_generated_root_json(
                        agent_dir / "without-skill" / "summary.json",
                        output_dir,
                        without_summary,
                    )
        scored_policy = without_policy if skip_with_skill else with_policy
        all_results["score_policy"] = scored_policy
        all_results["attempt_policy"]["score_policy"] = scored_policy
        if with_job_dir:
            all_results["attempt_policy"]["score_definition"] = _score_definition_for_policy(with_metrics, with_policy)
        policy_conflict = (
            not skip_baseline
            and with_execution.get("execution_status") == "succeeded"
            and without_execution.get("execution_status") == "succeeded"
            and with_policy != without_policy
        )
        if policy_conflict:
            reason = f"Conflicting score policies across conditions: {with_policy}, {without_policy}"
            for condition, execution, summary in (
                ("with-skill", with_execution, with_summary),
                ("without-skill", without_execution, without_summary),
            ):
                _fail_execution_with_error(execution, reason)
                if summary is not None:
                    summary.update(execution)
                    summary.update({"scores": {}, "custom_scores": {}, "overall_score": None, "pass_at_k": {}})
                    _write_generated_root_json(agent_dir / condition / "summary.json", output_dir, summary)
            with_scores = {}
            without_scores = {}
            with_custom_scores = {}
            without_custom_scores = {}
            with_pass = {}
            without_pass = {}
            with_overall_score = None
            without_overall_score = None

        skill_activation = (
            _skipped_with_skill_activation() if skip_with_skill else summarize_skill_activation(with_rewards)
        )
        lift: dict[str, Any] = {}
        paired_execution_succeeded = (
            with_execution.get("execution_status") == "succeeded"
            and without_execution.get("execution_status") == "succeeded"
        )
        lift_eligible = paired_execution_succeeded and skill_activation["status"] != "never_activated"
        if lift_eligible and with_scores and without_scores:
            lift = _compute_lift(
                with_scores,
                without_scores,
                with_logical_rewards,
                without_logical_rewards,
                agent_expected_case_ids,
                score_policy=with_policy,
                with_not_applicable=with_not_applicable,
                without_not_applicable=without_not_applicable,
            )
            # The policy and scored metric set must match before comparing
            # overall scores; shared per-metric deltas remain useful separately.
            judge_aware_overall = lift.pop("overall", None)
            if (
                set(with_metrics) == set(without_metrics)
                and with_overall_score is not None
                and without_overall_score is not None
            ):
                if (
                    "judge_mixed_cases" not in lift
                    and not lift.get("basis", {}).get("excluded_case_entries")
                    and not lift.get("basis", {}).get("excluded_metrics")
                ):
                    lift["overall"] = {
                        "with_skill": with_overall_score,
                        "without_skill": without_overall_score,
                        "delta": round(with_overall_score - without_overall_score, 4),
                    }
                elif judge_aware_overall is not None and not (
                    with_mixed_metric_contracts or without_mixed_metric_contracts
                ):
                    # Cases whose arms used different judges stay out of the overall delta.
                    lift["overall"] = judge_aware_overall
            _write_generated_root_json(agent_dir / "lift.json", output_dir, lift)

        custom_lift: dict[str, Any] = {}
        if (
            lift_eligible
            and with_logical_rewards
            and without_logical_rewards
            and (with_custom_scores or without_custom_scores or (not with_scores and not without_scores))
        ):
            custom_lift = _compute_custom_lift(
                with_custom_scores,
                without_custom_scores,
                with_logical_rewards,
                without_logical_rewards,
                include_overall=not with_scores and not without_scores,
            )
            if custom_lift:
                _write_generated_root_json(agent_dir / "custom_lift.json", output_dir, custom_lift)

        pass_lift: dict[str, Any] = {}
        if lift_eligible and set(with_metrics) == set(without_metrics) and with_pass and without_pass:
            pass_lift = _shared_metric_pass_lift(
                with_logical_rewards,
                without_logical_rewards,
                n_attempts=n_attempts,
                pass_threshold=pass_threshold,
                stop_on_pass=stop_on_pass,
                expected_cases=with_expected_cases,
                expected_case_ids=agent_expected_case_ids,
            )
            _write_generated_root_json(agent_dir / "pass_at_k_lift.json", output_dir, pass_lift)

        security_attribution: dict[str, Any] = {}
        attribution_execution_succeeded = with_execution.get("execution_status") == "succeeded" and (
            skip_baseline or without_execution.get("execution_status") == "succeeded"
        )
        if attribution_execution_succeeded and with_rewards:
            security_attribution = _annotate_security_attribution(
                with_rewards,
                without_rewards,
                baseline_run=not skip_baseline,
                expected_case_ids=agent_expected_case_ids,
            )
            _write_generated_root_json(
                agent_dir / "security_attribution.json",
                output_dir,
                security_attribution,
            )
            if with_job_dir:
                _save_trials(
                    with_rewards,
                    agent_dir / "with-skill" / "trials",
                    with_job_dir,
                    skill_name=skill_name,
                    agent=agent,
                    variant="with_skill",
                    agent_model=agent_model,
                    agent_model_source=agent_model_source,
                    expected_case_ids=expected_case_ids,
                    case_id_by_task_selector=case_id_by_task_selector,
                    arm_suffix=with_arm_suffix,
                    task_entry_id_map=with_task_entry_ids,
                    secret_values=exact_values,
                    staged_task_root=(staged_task_roots or {}).get(agent, (None, None))[0],
                    env_mode=env_mode,
                )

        agent_execution = _aggregate_execution([with_execution, without_execution])
        with_active_trial_failures, with_recovered_trial_failures = _split_recovered_failures(
            with_trial_failures, with_recovered
        )
        without_active_trial_failures, without_recovered_trial_failures = _split_recovered_failures(
            without_trial_failures, without_recovered
        )
        with_reward_trials = {
            str(reward.get("_trial_root_name") or reward.get("_trial_name") or "") for reward in with_collected_rewards
        }
        without_reward_trials = {
            str(reward.get("_trial_root_name") or reward.get("_trial_name") or "")
            for reward in without_collected_rewards
        }
        with_unrepresented_failures = {
            str(failure.get("trial") or "")
            for failure in with_active_trial_failures
            if failure.get("trial") and str(failure["trial"]) not in with_reward_trials
        }
        without_unrepresented_failures = {
            str(failure.get("trial") or "")
            for failure in without_active_trial_failures
            if failure.get("trial") and str(failure["trial"]) not in without_reward_trials
        }
        with_execution_count = len(_logical_attempt_rewards(with_collected_rewards)) + len(with_unrepresented_failures)
        without_execution_count = len(_logical_attempt_rewards(without_collected_rewards)) + len(
            without_unrepresented_failures
        )
        all_results["agents"][agent] = {
            "model": agent_model,
            "model_source": agent_model_source,
            "model_resolution": {
                "model": agent_model,
                "source": agent_model_source,
            },
            "with_skill": with_scores,
            "without_skill": without_scores,
            "overall_with_skill": with_overall_score,
            "overall_without_skill": without_overall_score,
            "metrics_with_skill": list(with_metrics),
            "metrics_without_skill": list(without_metrics),
            "score_policy_with_skill": with_policy if not skip_with_skill else None,
            "score_policy_without_skill": without_policy if not skip_baseline else None,
            "custom_with_skill": with_custom_scores,
            "custom_without_skill": without_custom_scores,
            "not_applicable_metrics": {"with_skill": with_not_applicable, "without_skill": without_not_applicable},
            "dimensions_with_skill": dimension_scores(with_scores, with_not_applicable),
            "dimensions_without_skill": dimension_scores(without_scores, without_not_applicable),
            "skill_activation": skill_activation,
            "lift": lift,
            "custom_lift": custom_lift,
            "pass_at_k": {
                "with_skill": _public_pass_summary(with_pass),
                "without_skill": _public_pass_summary(without_pass),
                "lift": pass_lift,
            },
            "security_attribution": security_attribution,
            "agent_runtime_failures": {
                "with_skill": _public_failure_list(with_runtime_failures),
                "without_skill": _public_failure_list(without_runtime_failures),
            },
            "trial_failures": {
                "with_skill": _public_failure_list(with_active_trial_failures),
                "without_skill": _public_failure_list(without_active_trial_failures),
            },
            "recovered_trial_failures": {
                "with_skill": _public_failure_list(with_recovered_trial_failures),
                "without_skill": _public_failure_list(without_recovered_trial_failures),
            },
            "failure_detail_metadata": {
                "with_skill_runtime": _failure_list_metadata("details", with_runtime_failures),
                "without_skill_runtime": _failure_list_metadata("details", without_runtime_failures),
                "with_skill_trials": _failure_list_metadata("details", with_active_trial_failures),
                "without_skill_trials": _failure_list_metadata("details", without_active_trial_failures),
            },
            "job_failures": {
                "with_skill": "" if with_job_recovered else with_job_failure,
                "without_skill": "" if without_job_recovered else without_job_failure,
            },
            "historical_job_failures": {
                "with_skill": with_job_failure if with_job_recovered else "",
                "without_skill": without_job_failure if without_job_recovered else "",
            },
            "conditions": {
                "with_skill": with_execution,
                "without_skill": without_execution,
            },
            **agent_execution,
            "num_trials_with": len(with_logical_rewards),
            "num_trials_without": len(without_logical_rewards) if not skip_baseline else 0,
            "execution_counts": {
                "fresh": {
                    "with_skill": with_execution_count,
                    "without_skill": 0 if reused_baseline_dir else without_execution_count,
                },
                "reused": {"without_skill": len(without_logical_rewards) if reused_baseline_dir else 0},
            },
            "measured_usage": {
                "fresh": {
                    "with_skill": None
                    if with_active_trial_failures
                    else measured_condition_usage(agent_dir / "with-skill"),
                    "without_skill": None
                    if reused_baseline_dir or without_active_trial_failures
                    else measured_condition_usage(agent_dir / "without-skill"),
                },
                "reused": {
                    "without_skill": measured_condition_usage(agent_dir / "without-skill")
                    if reused_baseline_dir
                    else None,
                },
            },
            "output_dir": str(agent_dir.resolve()),
        }
        coverage = agent_declarative_checks(with_collected_rewards, without_collected_rewards)
        if coverage:
            all_results["agents"][agent]["declarative_checks"] = coverage
        # Report-only statistics read the arms scored above. They never change a score, lift, pass@k or status.
        from skillevaluator.tier3.harbor import run_statistics

        statistics_arms: dict[str, run_statistics.ArmInput] = {}
        if not skip_with_skill and not with_budget_denied:
            statistics_arms["with_skill"] = run_statistics.ArmInput(
                with_logical_rewards, with_execution["execution_status"], with_pass
            )
        if not skip_baseline and not without_budget_denied:
            statistics_arms["without_skill"] = run_statistics.ArmInput(
                without_logical_rewards, without_execution["execution_status"], without_pass
            )
        run_statistics.attach(
            all_results,
            agent,
            agent_dir=agent_dir,
            output_dir=output_dir,
            arms=statistics_arms,
            expected_case_ids=agent_expected_case_ids,
            stop_on_pass=stop_on_pass,
            lift_eligible=lift_eligible,
        )
        if (
            tolerance_on
            and without_job_dir is not None
            and with_execution.get("execution_status") == "succeeded"
            and without_execution.get("execution_status") == "failed"
            and _job_has_unrecovered_agent_timeout(without_job_dir, without_recovered)
        ):
            with_recovered_names = {item["trial"] for item in with_recovered}
            tolerance_failures: list[dict[str, Any]] = []
            tolerance_code = _with_skill_tolerance_rejection(
                with_execution,
                policy=with_policy,
                job_failure="" if with_job_recovered else with_job_failure,
                runtime_failures=[row for row in with_runtime_failures if row["trial"] not in with_recovered_names],
                trial_failures=with_active_trial_failures,
            )
            if tolerance_code is None and without_policy == "mixed-score-policies":
                tolerance_code = "unbound_error"
            if tolerance_code is None:
                # Attempts a run budget never admitted are not expected, as in the summary.
                residual = _condition_execution_summary(
                    without_rewards,
                    expected_case_ids=without_expected_case_ids,
                    expected_cases=without_expected_cases,
                    n_attempts=n_attempts,
                    job_failure="",
                    recovered_attempts=without_recovered,
                    stop_on_pass=stop_on_pass,
                    pass_threshold=pass_threshold,
                    expected_attempts_by_case=without_expected_attempts,
                    expected_attempt_ordinals_by_case=without_expected_ordinals,
                )
                tolerance_failures, tolerance_code = _baseline_timeout_failures(
                    job_dir=without_job_dir,
                    rewards=without_rewards,
                    execution=without_execution,
                    slots=without_slots,
                    residual_errors=(
                        residual["execution_errors"]
                        if not residual["execution_error_details_truncated"]
                        else ["truncated residual errors"]
                    ),
                    job_failure="" if without_job_recovered else without_job_failure,
                    runtime_failures=without_runtime_failures,
                    trial_failures=without_trial_failures,
                    recovered=without_recovered,
                    expected_case_ids=without_expected_case_ids,
                    case_id_by_task_selector=case_id_by_task_selector,
                    arm_suffix=str(without_identity.get("arm_suffix") or ""),
                    task_entry_id_map=without_identity.get("task_entry_id_map"),
                    secret_values=exact_values,
                )
            if tolerance_code is not None:
                tolerance_rejected[agent] = tolerance_code
                logger.debug("Baseline timeouts not tolerated for %s: %s", agent, tolerance_code)
            else:
                timeouts = {failure["timeout_seconds"] for failure in tolerance_failures}
                tolerance_candidates[agent] = tolerance_failures
                tolerance_records[agent] = baseline_timeouts.build_record(
                    expected_attempts=without_execution["expected_attempts"],
                    scored_attempts=without_execution["scored_attempts"],
                    failures=tolerance_failures,
                    timeout_seconds=next(iter(timeouts)) if len(timeouts) == 1 else None,
                )

    if tolerance_on:
        tolerated, rejected, explained = baseline_timeouts.select_tolerated(
            all_results["agents"], tolerance_candidates, tolerance_rejected, launch_errors
        )
        tolerance_warnings: list[str] = []
        for agent in sorted(tolerated):
            baseline_timeouts.settle(all_results["agents"][agent], tolerance_records[agent])
            # Reports reload agents from disk, so the decision travels with the arms.
            _write_generated_root_json(
                output_dir / agent / baseline_timeouts.RECORD_ARTIFACT, output_dir, tolerance_records[agent]
            )
            tolerance_warnings.append(baseline_timeouts.tolerance_warning(agent, tolerance_records[agent]))
        for agent, code in sorted(rejected.items()):
            all_results["agents"][agent][baseline_timeouts.REJECTION_KEY] = code
            tolerance_warnings.append(baseline_timeouts.rejection_warning(agent, code))
        all_results[baseline_timeouts.RUN_KEY] = baseline_timeouts.run_record(tolerated, explained)
        if tolerance_warnings:
            all_results.setdefault("warnings", []).extend(tolerance_warnings)

    # A baseline-only run scores only the without-skill arm.
    scored_arm = "without_skill" if skip_with_skill else "with_skill"
    scored_policies = {
        info[f"score_policy_{scored_arm}"]
        for info in all_results["agents"].values()
        if info.get("execution_status") == "succeeded" and info.get(f"score_policy_{scored_arm}")
    }
    # Custom-only agents publish their grader's own overall and rank against
    # standard agents, so only standard score policies can conflict.
    standard_policies = scored_policies - {CUSTOM_SCORE_POLICY}
    run_policy_conflict = len(standard_policies) > 1
    if run_policy_conflict:
        all_results["score_policy"] = "mixed-score-policies"
        all_results["attempt_policy"]["score_policy"] = "mixed-score-policies"
        all_results["attempt_policy"]["score_definition"] = (
            "overall unavailable: conflicting score policies across agents"
        )
    elif scored_policies:
        score_policy = next(iter(standard_policies or scored_policies))
        scored_agent = next(
            info
            for info in all_results["agents"].values()
            if info.get("execution_status") == "succeeded" and info.get(f"score_policy_{scored_arm}") == score_policy
        )
        selected_metrics = tuple(
            metric
            for metric in DEFAULT_METRICS
            if metric in scored_agent[scored_arm]
            or metric in scored_agent.get("not_applicable_metrics", {}).get(scored_arm, ())
        )
        all_results["metric_set"] = (
            DEFAULT_METRIC_SET
            if "security" in selected_metrics
            else (LEGACY_METRIC_SET if selected_metrics else CUSTOM_ONLY_METRIC_SET)
        )
        all_results["metrics"] = list(selected_metrics)
        all_results["score_policy"] = score_policy
        all_results["attempt_policy"]["score_policy"] = score_policy
        all_results["attempt_policy"]["score_definition"] = _score_definition_for_policy(selected_metrics, score_policy)
    _write_generated_root_json(output_dir / "attempt_policy.json", output_dir, all_results["attempt_policy"])

    if len(agents) > 1 and not run_policy_conflict:
        comparison = _build_comparison(all_results["agents"])
        all_results["comparison"] = comparison
        _write_generated_root_json(output_dir / "comparison.json", output_dir, comparison)

    top_execution = _aggregate_execution(list(all_results["agents"].values()))
    if run_policy_conflict:
        _fail_execution_with_error(
            top_execution,
            "Conflicting score policies across agents: " + ", ".join(sorted(standard_policies)),
        )
    all_results.update(top_execution)
    if top_execution["execution_errors"]:
        all_results["error"] = list(top_execution["execution_errors"])

    if budget_not_run:
        all_results["partial"] = True
    return all_results


def _build_comparison(agents_data: dict[str, Any]) -> dict[str, Any]:
    """Build cross-agent comparison table."""
    comparison: dict[str, Any] = {"metrics": {}}

    metric_names = []
    for data in agents_data.values():
        for metric in data.get("with_skill", {}):
            if metric not in metric_names:
                metric_names.append(metric)
    if not metric_names:
        metric_names = list(DISPLAY_METRICS)

    for metric in metric_names:
        comparison["metrics"][metric] = {}
        for agent, data in agents_data.items():
            succeeded = data.get("execution_status") == "succeeded"
            with_succeeded = (
                succeeded and data.get("conditions", {}).get("with_skill", {}).get("execution_status") == "succeeded"
            )
            without_succeeded = (
                succeeded and data.get("conditions", {}).get("without_skill", {}).get("execution_status") == "succeeded"
            )
            with_skill = data.get("with_skill", {}).get(metric) if with_succeeded else None
            without_skill = data.get("without_skill", {}).get(metric) if without_succeeded else None
            lift = data.get("lift", {}).get(metric, {}).get("delta") if with_succeeded and without_succeeded else None
            comparison["metrics"][metric][agent] = {
                "with_skill": with_skill
                if isinstance(with_skill, int | float) and not isinstance(with_skill, bool)
                else None,
                "without_skill": (
                    without_skill
                    if isinstance(without_skill, int | float) and not isinstance(without_skill, bool)
                    else None
                ),
                "lift": lift if isinstance(lift, int | float) and not isinstance(lift, bool) else None,
            }

    return comparison
