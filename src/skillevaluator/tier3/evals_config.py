# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-skill eval execution config.

``evals/config.yml`` is intentionally separate from the eval dataset.  The
dataset says what to evaluate; this config says how SkillEvaluator should run Harbor.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import os
import re
import stat
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import yaml

from skillevaluator.quality_config import _yaml_error_detail
from skillevaluator.tier3.case_selection import normalize_case_patterns
from skillevaluator.tier3.harbor import canonical_agent_name
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot, stat_is_link_or_reparse
from skillevaluator.utils.structured_data import (
    ScalarConstructionError,
    StructuredDataLimitError,
    StructuredDataSyntaxError,
    _UniqueKeySafeLoader,
    load_bounded_yaml,
)

CONFIG_FILENAMES = ("config.yml", "config.yaml")
# The one size limit for evals/config.yml, also used by the Harbor run's evaluator projection.
MAX_EVALS_CONFIG_BYTES = 4 * 1024 * 1024
HARBOR_CUSTOM_DOCKERFILE_MODES = {"preserve", "rebase"}
HARBOR_BASE_IMAGE_MODES = {"reuse", "rebuild", "disabled"}
SKILL_WORKSPACE_MODES = {"isolated", "group"}
# Legacy grading-mode spellings stay accepted API surface; loading normalizes
# them so the engine only ever sees the current names.
GRADING_MODE_ALIASES = {
    "aces_default": "default",
    "aces_plus_custom": "default_plus_custom",
}
GRADING_MODES = {"default", "default_plus_custom", "custom_only", *GRADING_MODE_ALIASES}

_TOP_LEVEL_KEYS = {"schema_version", "harbor", "skill_workspace", "grading", "plugin"}
_HARBOR_KEYS = {
    "trial_retries",
    "task_source",
    "custom_dockerfile_mode",
    "base_image_mode",
    "n_attempts",
    "pass_threshold",
    "stop_on_pass",
    "n_concurrent",
    "max_agents",
    "max_cases",
    "cases",
    "timeout_multiplier",
    "agent_runtime_preflight",
    "tolerate_baseline_timeouts",
    "agent_workdir",
    "resources",
    "runtime_env",
    "pre_agent_setup",
    "passthrough_env",
    "setup_commands",
    "agents",
    "max_agent_tokens",
    "max_judge_calls",
    "max_attempts_total",
    "max_cost_usd",
    "price_file",
}
HARBOR_TASK_SOURCES = {"auto", "evals_json", "native_harbor"}
# Harbor 0.22 multiplies its 600-second default verifier/build timeout by
# this value. Keep that mandatory lifecycle timeout finite at every public
# SkillEvaluator boundary.
MAX_HARBOR_TIMEOUT_MULTIPLIER = sys.float_info.max / 600.0
_AGENT_KEYS = {"model"}
_RESOURCE_KEYS = {"cpus", "memory_mb", "storage_mb"}
_SKILL_WORKSPACE_KEYS = {"mode", "include", "decoy_manifest"}
_GRADING_KEYS = {"mode"}
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_GKE_INFRASTRUCTURE_KWARGS: frozenset[str] = frozenset(
    {
        "allow_workload_identity",
        "autopilot",
        "cluster_name",
        "region",
        "namespace",
        "registry_location",
        "registry_name",
        "project_id",
        "cloud_build_machine_type",
        "cloud_build_disk_size_gb",
        "memory_limit_multiplier",
    }
)
_URI_AUTHORITY_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]{0,31}://(?P<authority>[^\s/?#]*)")
_SCHEMELESS_CREDENTIAL_AUTHORITY_RE = re.compile(r"[^\s/:@]+:[^\s/@]+@[^\s/?#]+")
_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bsk-[a-zA-Z0-9_-]{12,}\b"),
    re.compile(r"\bnvapi-[a-zA-Z0-9_-]{12,}\b"),
    re.compile(r"(?<![A-Za-z0-9._-])ya29\.[A-Za-z0-9._-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bcrsr_[a-fA-F0-9]{12,}\b"),
    re.compile(r"\bsha256~[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?<![A-Za-z0-9_-])(?:AKIA|ASIA)[0-9A-Z]{12,}"),
    re.compile(r"-----BEGIN (?:[A-Z0-9_-]+ )?PRIVATE KEY-----"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{15,}"),
    re.compile(r"(?i)\b(?:gh[pours]_[A-Za-z0-9._-]{36,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
)
_NON_CREDENTIAL_TOKEN_KEY_RE = re.compile(
    r"^(?:max|min|num|total|count|prompt|completion|input|output|request)?[_-]?tokens$|"
    r"^(?:max|min|num|total|count|prompt|completion|input|output)[_-]token$|"
    r"(?:^|.*[_-])tokens?[_-](?:bucket|rate|count|limit|budget|window|usage|size|per[_-]\w+)$|"
    r"(?:^|.*[_-])(?:tokenizer|tokenizers|detokenize|detokenizer|tokenization|detokenization)(?:[_-].*)?$",
    re.IGNORECASE,
)
_REFERENCE_KWARG_NAMES_BY_ENV_MODE = {
    "ack": frozenset({"image_pull_secret"}),
    "cwsandbox": frozenset({"secrets"}),
    "daytona": frozenset({"secrets"}),
    "modal": frozenset({"registry_secret", "secrets"}),
    "skypilot": frozenset({"secrets"}),
    "wandb": frozenset({"secrets"}),
}
_CWSANDBOX_SECRET_REFERENCE_KEYS = frozenset({"env_var", "field", "name", "store"})
_KUBERNETES_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[-a-z0-9]*[a-z0-9])?$")
_MAX_ENVIRONMENT_KWARGS_JSON_BYTES = 64 * 1024
_MAX_ENVIRONMENT_KWARGS_DEPTH = 32
_MAX_ENVIRONMENT_KWARGS_NODES = 4096
_MAX_ENVIRONMENT_REFERENCE_BYTES = 512


class EvalsConfigError(ValueError):
    """Raised when ``evals/config.yml`` is present but invalid."""


def find_evals_config(skill_path: Path) -> Path | None:
    """Return the first supported evals config file for a skill, if present.

    A broken symlink counts as present, so loading rejects it instead of
    running as if the skill had no config.
    """
    evals_dir = skill_path / "evals"
    for name in CONFIG_FILENAMES:
        candidate = evals_dir / name
        if os.path.lexists(candidate):
            return candidate
    return None


def load_evals_config(skill_path: Path) -> tuple[dict[str, Any], Path | None]:
    """Load and validate ``evals/config.yml`` or ``evals/config.yaml``.

    Missing config is not an error.  Returned dictionaries contain only keys
    supplied by the config file, so callers can preserve CLI/config/default
    precedence explicitly.
    """
    config_path = find_evals_config(skill_path)
    if config_path is None:
        return {}, None

    raw = read_config_data(config_path)

    if raw is None:
        raise EvalsConfigError(f"{config_path}: config must not be empty")
    if not isinstance(raw, dict):
        raise EvalsConfigError(f"{config_path}: top-level config must be a mapping")

    return _validate_config(raw, config_path), config_path


def read_config_data(config_path: Path) -> Any:
    """Read and parse a config file as ``load_evals_config`` does, without checking its keys."""
    return _parse_config_text(_read_config_text(config_path), config_path)


def _read_config_text(config_path: Path) -> str:
    """Read the config as one bounded, single-link regular UTF-8 file without following links.

    As on the Harbor run, ``evals/`` and the config file must not be links;
    links in the skill path itself are resolved.
    """
    try:
        evals_dir = config_path.parent.parent.resolve() / config_path.parent.name
        with SecureRoot(evals_dir) as root:
            data, _ = root.read_bytes(Path(config_path.name), MAX_EVALS_CONFIG_BYTES)
    except (OSError, SecurePathError) as e:
        raise EvalsConfigError(f"{config_path}: cannot read config: {e}") from e
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise EvalsConfigError(f"{config_path}: cannot read config: not valid UTF-8 at byte {e.start}") from e


def _parse_config_text(text: str, config_path: Path) -> Any:
    """Parse one bounded YAML document whose mappings, merge sources included, repeat no key.

    A YAML error never repeats the source line. A marked error, such as a syntax error or
    a repeated key, gives the line, column and problem, after PyYAML's context and its position
    when it has one; a cyclic merge or limit error names it.
    """
    try:
        try:
            return load_bounded_yaml(text)
        except StructuredDataSyntaxError:
            # The bounded loader reports no position; the same loader gives a line and column.
            return yaml.load(text, Loader=_UniqueKeySafeLoader)  # nosec B506
    except StructuredDataLimitError as e:
        raise EvalsConfigError(f"{config_path}: invalid YAML: {e}") from e
    except (ScalarConstructionError, ValueError, IndexError, KeyError, AttributeError, TypeError) as e:
        # SafeLoader's scalar constructors raise these for values such as ``!!int abc`` or the date ``2026-13-01``.
        raise EvalsConfigError(f"{config_path}: invalid YAML: cannot parse a value") from e
    except yaml.YAMLError as e:
        raise EvalsConfigError(f"{config_path}: invalid YAML: {_yaml_error_text(e)}") from e


def _yaml_error_text(exc: yaml.YAMLError) -> str:
    """Return PyYAML's context and problem with their positions, but not the source snippet.

    Some errors say what is wrong only in the context, as in a duplicate anchor:
    ``line 4, column 12: found duplicate anchor 'a'; first occurrence; line 5, column 18: second occurrence``.
    """
    detail = _yaml_error_detail(exc)
    context = getattr(exc, "context", None)
    problem_mark = getattr(exc, "problem_mark", None)
    if not context or problem_mark is None or getattr(exc, "problem", None) is None:
        return detail
    mark = getattr(exc, "context_mark", None)
    if mark is None or (mark.line, mark.column) == (problem_mark.line, problem_mark.column):
        return f"{context}; {detail}"
    return f"line {mark.line + 1}, column {mark.column + 1}: {context}; {detail}"


def _unknown_keys(mapping: dict[Any, Any], allowed: set[str], config_path: Path, field: str) -> set[str]:
    """Return the keys outside ``allowed``; a non-string key such as ``1``, ``yes`` or ``~`` is an error."""
    if any(not isinstance(key, str) for key in mapping):
        raise EvalsConfigError(f"{config_path}: {field} keys must be strings")
    return set(mapping) - allowed


def _validate_config(raw: dict[str, Any], config_path: Path) -> dict[str, Any]:
    unknown_top = _unknown_keys(raw, _TOP_LEVEL_KEYS, config_path, "top-level")
    if unknown_top:
        raise EvalsConfigError(f"{config_path}: unknown top-level key(s): {', '.join(sorted(unknown_top))}")

    schema_version = raw.get("schema_version")
    if schema_version != 1:
        raise EvalsConfigError(f"{config_path}: schema_version must be 1")

    out: dict[str, Any] = {"schema_version": 1}
    if "plugin" in raw:
        plugin_raw = raw["plugin"]
        if not isinstance(plugin_raw, dict):
            raise EvalsConfigError(f"{config_path}: plugin must be a mapping")
        unknown = _unknown_keys(plugin_raw, {"load", "lift_mode", "skip_skill_deps"}, config_path, "plugin")
        if unknown:
            raise EvalsConfigError(f"{config_path}: unknown plugin key(s): {', '.join(sorted(unknown))}")
        plugin: dict[str, Any] = {}
        if "skip_skill_deps" in plugin_raw:
            plugin["skip_skill_deps"] = _bool(plugin_raw["skip_skill_deps"], config_path, "plugin.skip_skill_deps")
        for key, choices in (
            ("load", {"wrapper", "native", "auto"}),
            ("lift_mode", {"effectiveness", "integration", "both", "ladder"}),
        ):
            if key in plugin_raw:
                plugin[key] = _enum(plugin_raw[key], choices, config_path, f"plugin.{key}")
        out["plugin"] = plugin
    harbor_raw = raw.get("harbor")
    if harbor_raw is not None:
        if not isinstance(harbor_raw, dict):
            raise EvalsConfigError(f"{config_path}: harbor must be a mapping")

        unknown_harbor = _unknown_keys(harbor_raw, _HARBOR_KEYS, config_path, "harbor")
        if unknown_harbor:
            raise EvalsConfigError(f"{config_path}: unknown harbor key(s): {', '.join(sorted(unknown_harbor))}")

        harbor: dict[str, Any] = {}
        if "trial_retries" in harbor_raw:
            retries = _int_at_least(harbor_raw["trial_retries"], 0, config_path, "harbor.trial_retries")
            if retries > 5:
                raise EvalsConfigError(f"{config_path}: harbor.trial_retries must be between 0 and 5")
            harbor["trial_retries"] = retries
        if "task_source" in harbor_raw:
            harbor["task_source"] = _enum(
                harbor_raw["task_source"],
                HARBOR_TASK_SOURCES,
                config_path,
                "harbor.task_source",
            )
        if "custom_dockerfile_mode" in harbor_raw:
            harbor["custom_dockerfile_mode"] = _enum(
                harbor_raw["custom_dockerfile_mode"],
                HARBOR_CUSTOM_DOCKERFILE_MODES,
                config_path,
                "harbor.custom_dockerfile_mode",
            )
        if "base_image_mode" in harbor_raw:
            harbor["base_image_mode"] = _enum(
                harbor_raw["base_image_mode"],
                HARBOR_BASE_IMAGE_MODES,
                config_path,
                "harbor.base_image_mode",
            )
        if "n_attempts" in harbor_raw:
            harbor["n_attempts"] = _int_at_least(harbor_raw["n_attempts"], 1, config_path, "harbor.n_attempts")
        if "pass_threshold" in harbor_raw:
            harbor["pass_threshold"] = _float_between(
                harbor_raw["pass_threshold"], 0.0, 1.0, config_path, "harbor.pass_threshold"
            )
        if "stop_on_pass" in harbor_raw:
            harbor["stop_on_pass"] = _bool(harbor_raw["stop_on_pass"], config_path, "harbor.stop_on_pass")
        if "n_concurrent" in harbor_raw:
            harbor["n_concurrent"] = _int_at_least(harbor_raw["n_concurrent"], 1, config_path, "harbor.n_concurrent")
        if "max_agents" in harbor_raw:
            harbor["max_agents"] = _int_at_least(harbor_raw["max_agents"], 1, config_path, "harbor.max_agents")
        if "max_cases" in harbor_raw:
            harbor["max_cases"] = _int_at_least(harbor_raw["max_cases"], 1, config_path, "harbor.max_cases")
        if "cases" in harbor_raw:
            harbor["cases"] = _case_patterns(harbor_raw["cases"], config_path)
        if "timeout_multiplier" in harbor_raw:
            harbor["timeout_multiplier"] = _float_greater_than(
                harbor_raw["timeout_multiplier"],
                0.0,
                config_path,
                "harbor.timeout_multiplier",
                maximum=MAX_HARBOR_TIMEOUT_MULTIPLIER,
            )
        if "agent_runtime_preflight" in harbor_raw:
            harbor["agent_runtime_preflight"] = _bool(
                harbor_raw["agent_runtime_preflight"],
                config_path,
                "harbor.agent_runtime_preflight",
            )
        if "tolerate_baseline_timeouts" in harbor_raw:
            harbor["tolerate_baseline_timeouts"] = _bool(
                harbor_raw["tolerate_baseline_timeouts"],
                config_path,
                "harbor.tolerate_baseline_timeouts",
            )
        if "agent_workdir" in harbor_raw:
            harbor["agent_workdir"] = _non_empty_string(
                harbor_raw["agent_workdir"],
                config_path,
                "harbor.agent_workdir",
            )
        if "resources" in harbor_raw:
            harbor["resources"] = _resources(harbor_raw["resources"], config_path)
        runtime_env_value = _aliased_harbor_value(
            harbor_raw,
            canonical="runtime_env",
            alias="passthrough_env",
            config_path=config_path,
        )
        if runtime_env_value is not None:
            harbor["runtime_env"] = _runtime_env(runtime_env_value, config_path)
        pre_agent_setup_value = _aliased_harbor_value(
            harbor_raw,
            canonical="pre_agent_setup",
            alias="setup_commands",
            config_path=config_path,
        )
        if pre_agent_setup_value is not None:
            harbor["pre_agent_setup"] = _pre_agent_setup(pre_agent_setup_value, config_path)
        if "agents" in harbor_raw:
            harbor["agents"] = _agents(harbor_raw["agents"], config_path)
        for name in ("max_agent_tokens", "max_judge_calls", "max_attempts_total"):
            if name in harbor_raw:
                harbor[name] = _int_at_least(harbor_raw[name], 0, config_path, f"harbor.{name}")
        if "max_cost_usd" in harbor_raw:
            harbor["max_cost_usd"] = _float_between(
                harbor_raw["max_cost_usd"], 0.0, math.inf, config_path, "harbor.max_cost_usd"
            )
        if "price_file" in harbor_raw:
            harbor["price_file"] = _non_empty_string(harbor_raw["price_file"], config_path, "harbor.price_file")
        if "max_cost_usd" in harbor and "price_file" not in harbor:
            raise EvalsConfigError(f"{config_path}: harbor.max_cost_usd requires harbor.price_file")
        if "cases" in harbor and "max_cases" in harbor:
            raise EvalsConfigError(f"{config_path}: harbor.cases and harbor.max_cases are mutually exclusive")

        out["harbor"] = harbor

    skill_workspace_raw = raw.get("skill_workspace")
    if skill_workspace_raw is not None:
        out["skill_workspace"] = _skill_workspace(skill_workspace_raw, config_path)

    grading_raw = raw.get("grading")
    if grading_raw is not None:
        out["grading"] = _grading(grading_raw, config_path)

    return out


def _aliased_harbor_value(
    harbor_raw: dict[str, Any],
    *,
    canonical: str,
    alias: str,
    config_path: Path,
) -> Any:
    if canonical in harbor_raw and alias in harbor_raw:
        raise EvalsConfigError(
            f"{config_path}: harbor.{canonical} and harbor.{alias} are aliases; use only harbor.{canonical}"
        )
    if canonical in harbor_raw:
        return harbor_raw[canonical]
    if alias in harbor_raw:
        return harbor_raw[alias]
    return None


def _enum(value: Any, allowed: set[str], config_path: Path, field: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise EvalsConfigError(f"{config_path}: {field} must be one of: {', '.join(sorted(allowed))}")
    return value


def _bool(value: Any, config_path: Path, field: str) -> bool:
    if not isinstance(value, bool):
        raise EvalsConfigError(f"{config_path}: {field} must be true or false")
    return value


def _int_at_least(value: Any, minimum: int, config_path: Path, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalsConfigError(f"{config_path}: {field} must be an integer")
    if value < minimum:
        raise EvalsConfigError(f"{config_path}: {field} must be >= {minimum}")
    return value


def _float_between(value: Any, minimum: float, maximum: float, config_path: Path, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise EvalsConfigError(f"{config_path}: {field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        raise EvalsConfigError(f"{config_path}: {field} must be between {minimum} and {maximum}") from None
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise EvalsConfigError(f"{config_path}: {field} must be between {minimum} and {maximum}")
    return value


def _float_greater_than(
    value: Any,
    minimum: float,
    config_path: Path,
    field: str,
    *,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise EvalsConfigError(f"{config_path}: {field} must be a number")
    try:
        value = float(value)
    except OverflowError:
        raise EvalsConfigError(f"{config_path}: {field} must be a finite number > {minimum}") from None
    if maximum is not None and value > maximum:
        raise EvalsConfigError(f"{config_path}: {field} must yield finite Harbor timeouts")
    if not math.isfinite(value) or value <= minimum:
        raise EvalsConfigError(f"{config_path}: {field} must be a finite number > {minimum}")
    return value


def _agents(value: Any, config_path: Path) -> dict[str, dict[str, str]]:
    if not isinstance(value, dict):
        raise EvalsConfigError(f"{config_path}: harbor.agents must be a mapping")

    agents: dict[str, dict[str, str]] = {}
    authored_names: dict[str, str] = {}
    for agent_name, agent_cfg in value.items():
        if not isinstance(agent_name, str) or not agent_name:
            raise EvalsConfigError(f"{config_path}: harbor.agents keys must be non-empty strings")
        if not isinstance(agent_cfg, dict):
            raise EvalsConfigError(f"{config_path}: harbor.agents.{agent_name} must be a mapping")

        canonical_name = canonical_agent_name(agent_name)
        if canonical_name in agents:
            previous = authored_names[canonical_name]
            raise EvalsConfigError(
                f"{config_path}: harbor.agents.{previous} and harbor.agents.{agent_name} "
                f"refer to the same agent ({canonical_name}); use only {canonical_name}"
            )

        unknown_agent = _unknown_keys(agent_cfg, _AGENT_KEYS, config_path, f"harbor.agents.{agent_name}")
        if unknown_agent:
            raise EvalsConfigError(
                f"{config_path}: unknown key(s) under harbor.agents.{agent_name}: {', '.join(sorted(unknown_agent))}"
            )

        model = agent_cfg.get("model")
        if model is None:
            agents[canonical_name] = {}
        elif not isinstance(model, str) or not model.strip():
            raise EvalsConfigError(f"{config_path}: harbor.agents.{agent_name}.model must be a non-empty string")
        else:
            agents[canonical_name] = {"model": model.strip()}
        authored_names[canonical_name] = agent_name

    return agents


def _non_empty_string(value: Any, config_path: Path, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvalsConfigError(f"{config_path}: {field} must be a non-empty string")
    return value.strip()


def _is_sensitive_environment_kwarg_name(name: str) -> bool:
    """Recognize secret-bearing names across snake, kebab, and camel case."""
    normalized = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    normalized = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", normalized)
    tokens = tuple(part for part in re.sub(r"[^A-Za-z0-9]+", "_", normalized).lower().split("_") if part)
    if _NON_CREDENTIAL_TOKEN_KEY_RE.search("_".join(tokens)):
        return False
    if any(
        token
        in {
            "auth",
            "authorization",
            "authentication",
            "bearer",
            "cert",
            "certificate",
            "cookie",
            "credential",
            "credentials",
            "oauth",
            "passphrase",
            "passwd",
            "password",
            "secret",
            "secrets",
            "token",
        }
        for token in tokens
    ):
        return True
    if any(
        pair in {("api", "key"), ("access", "key"), ("private", "key"), ("secret", "key"), ("account", "key")}
        for pair in pairwise(tokens)
    ):
        return True
    compact = "".join(tokens)
    return compact.endswith(
        (
            "apikey",
            "accesskey",
            "privatekey",
            "secretkey",
            "serviceaccountkey",
            "auth",
            "authorization",
            "authentication",
            "bearer",
            "cert",
            "certificate",
            "cookie",
            "credential",
            "credentials",
            "oauth",
            "passphrase",
            "passwd",
            "password",
            "secret",
            "secrets",
            "token",
        )
    )


def _contains_credential_bearing_uri(value: str) -> bool:
    """Reject URI userinfo without parsing or rendering the supplied value."""
    if any("@" in match.group("authority") for match in _URI_AUTHORITY_RE.finditer(value)):
        return True
    return _SCHEMELESS_CREDENTIAL_AUTHORITY_RE.search(value) is not None


def _safe_environment_kwarg_path(path: tuple[str | int, ...]) -> str:
    """Describe a value location without echoing attacker-controlled nested keys."""
    if not path:
        return "mapping"
    root = path[0]
    if not isinstance(root, str) or not _ENV_NAME_RE.fullmatch(root):
        return "mapping value"
    return root if len(path) == 1 else f"{root} nested value"


def _environment_kwarg_shape_error(value: Any) -> str | None:
    """Validate bounded JSON shape iteratively so cycles/deep values fail closed."""
    stack: list[tuple[bool, Any, tuple[str | int, ...], int]] = [(True, value, (), 0)]
    active_containers: set[int] = set()
    node_count = 0
    while stack:
        entering, current, path, depth = stack.pop()
        if not entering:
            active_containers.remove(id(current))
            continue
        node_count += 1
        if node_count > _MAX_ENVIRONMENT_KWARGS_NODES:
            return f"must contain at most {_MAX_ENVIRONMENT_KWARGS_NODES} JSON values"
        if depth > _MAX_ENVIRONMENT_KWARGS_DEPTH:
            return f"must nest at most {_MAX_ENVIRONMENT_KWARGS_DEPTH} levels"
        if isinstance(current, dict | list):
            identity = id(current)
            if identity in active_containers:
                return "must not contain cyclic values"
            active_containers.add(identity)
            stack.append((False, current, path, depth))
            if isinstance(current, dict):
                items = list(current.items())
                for raw_key, item in reversed(items):
                    if not isinstance(raw_key, str):
                        return f"{_safe_environment_kwarg_path(path)} keys must be strings"
                    stack.append((True, item, (*path, raw_key), depth + 1))
            else:
                for index in range(len(current) - 1, -1, -1):
                    stack.append((True, current[index], (*path, index), depth + 1))
            continue
        if isinstance(current, str):
            if _contains_credential_bearing_uri(current):
                return (
                    f"Sensitive key or value detected in {_safe_environment_kwarg_path(path)}: "
                    "contains a credential-bearing URI; pass credentials through the host environment instead"
                )
            if any(pattern.search(current) for pattern in _SECRET_VALUE_PATTERNS):
                return (
                    f"Sensitive key or value detected in {_safe_environment_kwarg_path(path)}: "
                    "contains a credential value; pass credentials through the host environment instead"
                )
            continue
        if current is None or isinstance(current, bool | int):
            continue
        if isinstance(current, float):
            if not math.isfinite(current):
                return f"{_safe_environment_kwarg_path(path)} must be a finite JSON number"
            continue
        return f"{_safe_environment_kwarg_path(path)} must contain only JSON-compatible values"
    return None


def _secret_reference_name_error(value: Any, *, label: str) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return f"{label} must be a non-empty secret reference name"
    if value != value.strip() or any(ord(character) < 32 or ord(character) == 127 for character in value):
        return f"{label} must be a trimmed secret reference name without control characters"
    if len(value.encode("utf-8")) > _MAX_ENVIRONMENT_REFERENCE_BYTES:
        return f"{label} must encode to at most {_MAX_ENVIRONMENT_REFERENCE_BYTES} bytes"
    if _contains_credential_bearing_uri(value):
        return f"{label} must be a secret reference name, not a credential-bearing URI"
    return None


def _reference_kwarg_error(env_mode: str | None, name: str, value: Any) -> str | None:
    """Validate Harbor fields whose values name provider-managed secrets."""
    if name == "image_pull_secret":
        if env_mode != "ack":
            return "image_pull_secret is supported only for Harbor environment 'ack'"
        if not isinstance(value, str) or len(value.encode("utf-8")) > 253:
            return "image_pull_secret must be a Kubernetes DNS-subdomain Secret name"
        labels = value.split(".")
        if not labels or any(len(label) > 63 or not _KUBERNETES_DNS_LABEL_RE.fullmatch(label) for label in labels):
            return "image_pull_secret must be a Kubernetes DNS-subdomain Secret name"
        return None
    if env_mode in {"modal", "skypilot"} and name == "secrets":
        if not isinstance(value, list):
            return f"{name} must be a list of provider secret reference names for Harbor environment '{env_mode}'"
        for item in value:
            if error := _secret_reference_name_error(item, label=name):
                return error
        return None
    if env_mode == "modal" and name == "registry_secret":
        return _secret_reference_name_error(value, label=name)
    if env_mode == "daytona" and name == "secrets":
        if not isinstance(value, dict):
            return "secrets must map sandbox environment variable names to Daytona organization secret names"
        for target_name, secret_name in value.items():
            if not isinstance(target_name, str) or not _ENV_NAME_RE.fullmatch(target_name):
                return "secrets keys must be valid sandbox environment variable names"
            if error := _secret_reference_name_error(secret_name, label="secrets value"):
                return error
        return None
    if env_mode in {"cwsandbox", "wandb"} and name == "secrets":
        if not isinstance(value, list):
            return f"secrets must be a list of provider secret reference mappings for Harbor environment '{env_mode}'"
        for item in value:
            if not isinstance(item, dict) or not item:
                return "secrets entries must be non-empty provider secret reference mappings"
            if set(item) - _CWSANDBOX_SECRET_REFERENCE_KEYS:
                return "secrets entries contain unsupported provider secret reference fields"
            for field_name, field_value in item.items():
                if field_name == "env_var":
                    if not isinstance(field_value, str) or not _ENV_NAME_RE.fullmatch(field_value):
                        return "secrets env_var fields must be valid environment variable names"
                elif error := _secret_reference_name_error(field_value, label=f"secrets {field_name} field"):
                    return error
        return None
    return f"Sensitive key or value detected in {name}: is secret-bearing; pass credentials through the host environment instead"


def _environment_kwarg_secret_policy_error(value: dict[str, Any], *, env_mode: str | None) -> str | None:
    stack: list[tuple[dict[str, Any] | list[Any], tuple[str | int, ...]]] = [(value, ())]
    allowed_mode_references = _REFERENCE_KWARG_NAMES_BY_ENV_MODE.get(env_mode or "", frozenset())
    while stack:
        current, path = stack.pop()
        if isinstance(current, dict):
            for raw_key, item in current.items():
                item_path = (*path, raw_key)
                is_top_level_reference = not path and (raw_key in allowed_mode_references)
                if is_top_level_reference:
                    if error := _reference_kwarg_error(env_mode, raw_key, item):
                        return error
                    continue
                if _is_sensitive_environment_kwarg_name(raw_key):
                    return (
                        f"Sensitive key or value detected in {_safe_environment_kwarg_path(item_path)}: "
                        "is secret-bearing; pass credentials through the host environment instead"
                    )
                if isinstance(item, dict | list):
                    stack.append((item, item_path))
        else:
            for index, item in enumerate(current):
                if isinstance(item, dict | list):
                    stack.append((item, (*path, index)))
    return None


def validate_environment_kwargs(
    value: Any,
    *,
    env_mode: str | None = None,
    allow_gke_infrastructure_kwargs: bool = True,
) -> dict[str, Any]:
    """Validate non-secret Harbor constructor kwargs for safe argv forwarding."""
    if not isinstance(value, dict):
        raise ValueError("must be a mapping")
    for raw_name in value:
        if not isinstance(raw_name, str) or not _ENV_NAME_RE.fullmatch(raw_name):
            raise ValueError("keys must be valid Python keyword names")
        if not allow_gke_infrastructure_kwargs and raw_name in _GKE_INFRASTRUCTURE_KWARGS:
            raise ValueError(
                f"GKE infrastructure setting '{raw_name}' is not allowed in skill config; "
                "pass via --environment-kwarg or host environment"
            )
    if error := _environment_kwarg_shape_error(value):
        raise ValueError(error)
    if error := _environment_kwarg_secret_policy_error(value, env_mode=env_mode):
        raise ValueError(error)
    try:
        encoded = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    except (RecursionError, TypeError, ValueError):
        raise ValueError("must contain only JSON-compatible values") from None
    if len(encoded.encode("utf-8")) > _MAX_ENVIRONMENT_KWARGS_JSON_BYTES:
        raise ValueError(f"must encode to at most {_MAX_ENVIRONMENT_KWARGS_JSON_BYTES} bytes")
    return dict(value)


def parse_environment_kwarg_overrides(
    values: tuple[str, ...] | list[str],
    *,
    env_mode: str | None = None,
) -> dict[str, Any]:
    """Parse repeatable CLI ``KEY=VALUE`` arguments using Harbor's value rules."""
    parsed: dict[str, Any] = {}
    for index, raw in enumerate(values, start=1):
        if "=" not in raw:
            raise ValueError(f"Invalid --environment-kwarg entry {index}: expected KEY=VALUE")
        name, raw_value = raw.split("=", 1)
        name = name.strip()
        raw_value = raw_value.strip()
        try:
            value: Any = json.loads(raw_value)
        except json.JSONDecodeError:
            value = {"True": True, "False": False, "None": None}.get(raw_value, raw_value)
        except RecursionError:
            raise ValueError(f"Invalid --environment-kwarg entry {index}: JSON value nests too deeply") from None
        parsed[name] = value
    try:
        return validate_environment_kwargs(parsed, env_mode=env_mode)
    except ValueError as exc:
        raise ValueError(f"Invalid --environment-kwarg: {exc}") from None


def encode_environment_kwarg(name: str, value: Any) -> str:
    """Encode one validated kwarg so Harbor's parser preserves its JSON type."""
    return f"{name}={json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(',', ':'))}"


def _resources(value: Any, config_path: Path) -> dict[str, int]:
    if not isinstance(value, dict):
        raise EvalsConfigError(f"{config_path}: harbor.resources must be a mapping")

    unknown = _unknown_keys(value, _RESOURCE_KEYS, config_path, "harbor.resources")
    if unknown:
        raise EvalsConfigError(f"{config_path}: unknown key(s) under harbor.resources: {', '.join(sorted(unknown))}")

    resources: dict[str, int] = {}
    for key in ("cpus", "memory_mb", "storage_mb"):
        if key in value:
            resources[key] = _int_at_least(value[key], 1, config_path, f"harbor.resources.{key}")
    return resources


def _validate_env_name(name: Any, config_path: Path, field: str) -> str:
    if not isinstance(name, str) or not _ENV_NAME_RE.fullmatch(name):
        raise EvalsConfigError(f"{config_path}: {field} entries must be valid environment variable names")
    return name


def _runtime_env(value: Any, config_path: Path) -> dict[str, str]:
    """Normalize Harbor runtime env config to Harbor's ``environment.env`` shape."""
    field = "harbor.runtime_env"
    if isinstance(value, list):
        out: dict[str, str] = {}
        for idx, item in enumerate(value):
            name = _validate_env_name(item, config_path, f"{field}[{idx}]")
            out[name] = f"${{{name}}}"
        return out

    if isinstance(value, dict):
        out = {}
        for raw_name, raw_template in value.items():
            name = _validate_env_name(raw_name, config_path, field)
            if not isinstance(raw_template, str) or not raw_template.strip():
                raise EvalsConfigError(f"{config_path}: {field}.{name} must be a non-empty string")
            out[name] = raw_template
        return out

    raise EvalsConfigError(f"{config_path}: {field} must be a list or mapping")


def _pre_agent_setup(value: Any, config_path: Path) -> list[str]:
    field = "harbor.pre_agent_setup"
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise EvalsConfigError(f"{config_path}: {field} must be a string or list")

    commands: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise EvalsConfigError(f"{config_path}: {field}[{idx}] must be a non-empty string")
        commands.append(item.strip())
    return commands


def _case_patterns(value: Any, config_path: Path) -> list[str]:
    """Normalize ``harbor.cases`` into non-empty id or glob patterns."""
    field = "harbor.cases"
    if not isinstance(value, list):
        raise EvalsConfigError(f"{config_path}: {field} must be a list")
    try:
        patterns = normalize_case_patterns(value)
    except ValueError as exc:
        raise EvalsConfigError(f"{config_path}: {field}: {exc}") from exc
    if patterns is None:
        raise EvalsConfigError(f"{config_path}: {field} must list at least one case id pattern")
    return patterns


def _string_list(value: Any, config_path: Path, field: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise EvalsConfigError(f"{config_path}: {field} must be a list")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise EvalsConfigError(f"{config_path}: {field}[{idx}] must be a non-empty string")
        out.append(item)
    return out


def _skill_workspace(value: Any, config_path: Path) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvalsConfigError(f"{config_path}: skill_workspace must be a mapping")

    unknown = _unknown_keys(value, _SKILL_WORKSPACE_KEYS, config_path, "skill_workspace")
    if unknown:
        raise EvalsConfigError(f"{config_path}: unknown skill_workspace key(s): {', '.join(sorted(unknown))}")

    out: dict[str, Any] = {}
    if "mode" in value:
        out["mode"] = _enum(value["mode"], SKILL_WORKSPACE_MODES, config_path, "skill_workspace.mode")
    if "include" in value:
        out["include"] = _string_list(value["include"], config_path, "skill_workspace.include")
    if "decoy_manifest" in value:
        out["decoy_manifest"] = _non_empty_string(
            value["decoy_manifest"], config_path, "skill_workspace.decoy_manifest"
        )
    return out


def workspace_include_path(source: Path, value: str | Path) -> Path:
    """Locate an include relative to the authored source before staging it."""
    path = Path(value).expanduser()
    candidate = source.parent / path
    if path.parent != Path("..") or path.name == ".." or os.path.lexists(candidate):
        return candidate

    sibling = source.parent / path.name
    try:
        folder, manifest = sibling.lstat(), (sibling / "SKILL.md").lstat()
    except OSError:
        return candidate
    # The fallback is for a real sibling skill. A link is not followed, and neither is a Windows junction,
    # which is_symlink() does not report.
    if stat_is_link_or_reparse(folder) or stat_is_link_or_reparse(manifest) or not stat.S_ISREG(manifest.st_mode):
        return candidate
    _note_sibling_include(str(value), Path(os.path.normpath(candidate)), sibling)
    return sibling


@functools.cache
def _note_sibling_include(value: str, missing: Path, sibling: Path) -> None:
    """Say once which folder an include was read as, since a new folder at ``missing`` would change it."""
    logging.getLogger(__name__).warning(
        "skill_workspace.include %s: %s does not exist. The path resolves to skill %s. Write %s to name it directly.",
        value,
        missing,
        sibling,
        sibling.name,
    )


def _grading(value: Any, config_path: Path) -> dict[str, str]:
    if not isinstance(value, dict):
        raise EvalsConfigError(f"{config_path}: grading must be a mapping")

    unknown = _unknown_keys(value, _GRADING_KEYS, config_path, "grading")
    if unknown:
        raise EvalsConfigError(f"{config_path}: unknown grading key(s): {', '.join(sorted(unknown))}")

    out: dict[str, str] = {}
    if "mode" in value:
        mode = _enum(value["mode"], GRADING_MODES, config_path, "grading.mode")
        out["mode"] = GRADING_MODE_ALIASES.get(mode, mode)
    return out


def load_allowed_runtime_env(skill_path: Path) -> dict[str, str]:
    """Load declared harbor.runtime_env mapping from a skill's evals config if present."""
    try:
        cfg, _ = load_evals_config(skill_path)
        env_from_cfg = cfg.get("harbor", {}).get("runtime_env", {})
        if isinstance(env_from_cfg, dict):
            return dict(env_from_cfg)
    except Exception:
        pass
    return {}
