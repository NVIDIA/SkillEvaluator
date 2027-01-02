# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Harbor Adapter -- converts evals/evals.json to Harbor task directories.

Generates two Harbor datasets from a single evals.json:
  - harbor-tasks/        (with skill installed)
  - harbor-tasks-baseline/ (without skill, reference skills only)

Each dataset entry becomes one Harbor task directory with:
  instruction.md, task.toml, environment/Dockerfile or environment/skills,
  tests/skill_evaluator/eval.py, tests/entry.json
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import posixpath
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from skillevaluator.publication_identity import (
    publication_source_entry_is_excluded,
    publication_source_link_is_generated,
    publication_source_path_is_excluded,
)
from skillevaluator.tier3.case_ids import (
    safe_child,
    validate_case_id,
    validate_case_ids,
    validate_output_directory_path,
)
from skillevaluator.tier3.evals_spec import dockerfile_escape_char, dockerfile_first_instruction_error
from skillevaluator.tier3.harbor import DEFAULT_AGENT_TIMEOUT_SEC, DEFAULT_LLM_VERIFIER_TIMEOUT_SEC
from skillevaluator.tier3.harbor.credential_policy import (
    VERIFIER_JUDGE_MODEL_ENV_VARS as _VERIFIER_JUDGE_MODEL_ENV_VARS,
)
from skillevaluator.tier3.harbor.secure_copy import (
    copy_file_secure,
    copytree_secure,
    tree_content_fingerprint_secure,
)
from skillevaluator.tier3.output_provenance import (
    GENERATED_OUTPUT_MARKER,
    is_generated_output_root,
    output_provenance_key_path,
    validate_generated_output_replacement,
    validate_provenance_key_outside,
    write_generated_output_marker,
)
from skillevaluator.tier3.runtime_projection import runtime_cache_entry_is_excluded, task_skill_copy_lines
from skillevaluator.tier3.toml_utils import extract_toml_metadata_entry_id
from skillevaluator.tier3.toml_utils import toml_quote as _toml_quote
from skillevaluator.utils.path_security import (
    find_git_repo_root,
    resolve_repo_context_root,
)
from skillevaluator.utils.process_environment import child_process_env
from skillevaluator.utils.redaction import is_sensitive_key, redact_sensitive_text
from skillevaluator.utils.secure_fs import SecurePathError, SecureRoot
from skillevaluator.utils.structured_data import StructuredDataError, load_bounded_yaml

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"
_EVAL_CORE_DIR = Path(__file__).resolve().parent.parent / "eval_core"
_VERIFIER_FILES = (
    TEMPLATES_DIR / "eval.py",
    _EVAL_CORE_DIR / "log_converters.py",
    _EVAL_CORE_DIR / "atif_helpers.py",
    _EVAL_CORE_DIR / "shell_lexing.py",
    _EVAL_CORE_DIR / "script_invocation.py",
    _EVAL_CORE_DIR / "declarative_checks.py",
    _EVAL_CORE_DIR / "optional_reference.py",
    _EVAL_CORE_DIR / "checks.py",
    _EVAL_CORE_DIR / "secret_redaction.py",
    _EVAL_CORE_DIR / "codex_tool_call_normalizer.py",
    _EVAL_CORE_DIR / "hermes_tool_call_normalizer.py",
    _EVAL_CORE_DIR / "character_facts.py",
    _EVAL_CORE_DIR.parent.parent / "evidence.py",
)
_EVALUATOR_TESTS_SUBDIR = "skill_evaluator"
# The verifier-only entry key that carries a planted credential canary. Kept as a literal so task generation never
# imports the scanner; tests pin it to plugin_security.CANARY_ENTRY_KEY.
_CANARY_ENTRY_KEY = "skilleval_canary"
# The canary scanner is staged beside the verifier only for tasks that plant a canary.
_CANARY_SCANNER_FILE = _EVAL_CORE_DIR / "plugin_security.py"
# Harbor's agent setup checks each prerequisite command (curl, bash, pgrep, rg,
# stdbuf) in every trial and apt-installs the missing ones. Claude Code's setup
# needs pgrep, so procps in every generated image removes that per-trial apt
# step and its package mirror dependency. The starter Dockerfile that
# `tier3 init-harbor-task` writes (tier3/commands.py) lists the same packages.
_BASE_APT_PACKAGES = "bash curl git jq procps ripgrep"
_BASE_IMAGE_PREFIX = "skillevaluator-base"
# Compose 2 treats HEALTHCHECK NONE as a configured check, then fails its
# readiness wait because Docker supplies no health state. Replace authored
# checks with this constant exec-form probe; do not run authored healthcheck commands.
_MAIN_CONTAINER_READINESS_HEALTHCHECK = 'HEALTHCHECK --interval=1s --timeout=5s --retries=3 CMD ["/bin/true"]'
_MAX_REPO_CONTEXT_FILE_BYTES = 10 * 1024 * 1024
_MAX_REPO_CONTEXT_TOTAL_BYTES = 200 * 1024 * 1024
_MAX_EVALUATOR_FILE_BYTES = 64 * 1024 * 1024
_MAX_MCP_CONFIG_BYTES = 1024 * 1024
_EVALUATOR_DATASET_FILENAMES = (
    "evals.json",
    "evals.jsonl",
    "evals.yaml",
    "evals.yml",
    "dataset.json",
    "dataset.jsonl",
    "dataset.yaml",
    "dataset.yml",
)
_EVALUATOR_ONLY_TASK_INPUT_FILES = frozenset(
    {
        *(name.casefold() for name in _EVALUATOR_DATASET_FILENAMES),
        "benchmark_" + "conversion_report.md",
        "config.yaml",
        "config.yml",
        "eval.md",
        "grader.py",
        "grader.sh",
        GENERATED_OUTPUT_MARKER.casefold(),
    }
)
_EVALUATOR_ONLY_TASK_INPUT_ROOTS = frozenset({"environment", "harbor", "results", "tests"})
_REPO_CONTEXT_IGNORE_NAMES = {
    ".git",
    ".hg",
    ".svn",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    "target",
    ".env",
    ".env.local",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials",
    "credentials.json",
    "secrets.json",
}
_REPO_CONTEXT_IGNORE_PARTS = {("evals", "results")}
_REPO_CONTEXT_IGNORE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")
_NATIVE_SOURCE_IGNORE_NAMES = ("results", "__pycache__", ".git", GENERATED_OUTPUT_MARKER)
_NATIVE_SOURCE_IGNORE = shutil.ignore_patterns(*_NATIVE_SOURCE_IGNORE_NAMES)
_PATH_DESCRIPTOR_IDENTITIES_COMPARABLE = os.name == "posix"
_REPO_CONTEXT_PUBLIC_ENV_SUFFIXES = (".dist", ".example", ".sample", ".template")
_REPO_CONTEXT_SENSITIVE_NAMES = {
    ".git-credentials",
    ".gitcredentials",
    ".npmrc",
    ".pypirc",
    ".terraformrc",
    ".yarnrc",
    ".yarnrc.yml",
    "_netrc",
    "access_tokens.db",
    "application_default_credentials.json",
    "credentials.db",
    "credentials.tfrc.json",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "id_rsa",
    "terraform.rc",
}
_REPO_CONTEXT_SENSITIVE_COMPONENTS = {
    ".azure",
}
_REPO_CONTEXT_SENSITIVE_PARTS = {
    (".aws", "config"),
    (".aws", "credentials"),
    (".config", "doctl", "config.yaml"),
    (".config", "gcloud"),
    (".config", "gh", "hosts.yml"),
    (".config", "pypoetry", "auth.toml"),
    (".docker", "config.json"),
    (".kube", "config"),
    (".pulumi", "credentials.json"),
    (".terraform.d", "credentials.tfrc.json"),
}
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*]\(([^)]+)\)")
_PLAIN_RELATIVE_PATH_RE = re.compile(r"(?<![\w/])(?:\.\.?/)+(?:[^\s\])<>\"']+)")
_LOCAL_LINK_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_COMPOSE_ENV_RE = re.compile(r"(?<!\$)(?:\$\$)*\$(?:\{([A-Za-z_][A-Za-z0-9_]*)|([A-Za-z_][A-Za-z0-9_]*))")
_COMPOSE_NAMED_VOLUME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_COMPOSE_SSH_PATH_RE = re.compile(r"^(?:[^/\\\s@:]+@)?[^/\\\s:]+:.+$")
_COMPOSE_WINDOWS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_COMPOSE_ALLOWED_TOP_LEVEL_KEYS = frozenset({"networks", "services", "version", "volumes"})
_COMPOSE_SIDECAR_ALLOWED_KEYS = frozenset(
    {
        "build",
        "cap_drop",
        "command",
        "depends_on",
        "entrypoint",
        "environment",
        "expose",
        "healthcheck",
        "image",
        "init",
        "networks",
        "platform",
        "ports",
        "pull_policy",
        "read_only",
        "stop_grace_period",
        "stop_signal",
        "tmpfs",
        "user",
        "volumes",
        "working_dir",
    }
)
_COMPOSE_MAIN_ALLOWED_KEYS = frozenset({"depends_on"})
_COMPOSE_ALLOWED_BUILD_KEYS = frozenset(
    {
        "additional_contexts",
        "args",
        "context",
        "dockerfile",
        "dockerfile_inline",
        "labels",
        "no_cache",
        "pull",
        "target",
    }
)
_COMPOSE_ALLOWED_NETWORK_KEYS = frozenset({"attachable", "enable_ipv4", "enable_ipv6", "internal", "labels"})
_COMPOSE_ALLOWED_VOLUME_KEYS = frozenset({"labels"})
# Fallback models and the opt-in fallback and retry policies of the standard judges.
_VERIFIER_JUDGE_FALLBACK_ENV_VARS = frozenset(
    {
        "LLM_JUDGE_FALLBACK_MODELS",
        "LLM_JUDGE_FALLBACK_POLICY",
        "LLM_JUDGE_RETRY_POLICY",
        "SKILL_EVAL_LLM_REFUSAL_FALLBACK_MODEL",
    }
)
_VERIFIER_JUDGE_CONTROL_ENV_VARS = (
    _VERIFIER_JUDGE_MODEL_ENV_VARS | _VERIFIER_JUDGE_FALLBACK_ENV_VARS | {"SKILL_EVAL_JUDGE_CHARACTER_FACTS"}
)
_VERIFIER_BUDGET_ENV_VARS = frozenset(
    {
        "SKILL_EVAL_ACCURACY_BUDGET",
        "SKILL_EVAL_BEHAVIOR_CHECK_BUDGET",
        "SKILL_EVAL_BEHAVIOR_FINAL_RESPONSE_LIMIT",
        "SKILL_EVAL_GOAL_ACCURACY_BUDGET",
        "SKILL_EVAL_OUTPUT_PATTERN_TIMEOUT_SEC",
        "SKILL_EVAL_OUTPUT_PATTERN_BUDGET_SEC",
    }
)
_VERIFIER_RETRY_ENV_VARS = frozenset(
    {
        "SKILL_EVAL_LLM_JUDGE_BUDGET_SEC",
        "SKILL_EVAL_LLM_MAX_RETRIES",
        "SKILL_EVAL_LLM_RETRY_BASE_DELAY",
        "SKILL_EVAL_LLM_RETRY_MAX_DELAY",
    }
)
_VERIFIER_PROVIDER_ENV_VARS = frozenset(
    {
        "SKILL_EVAL_LLM_PROVIDER",
        "SKILL_EVAL_LLM_MODEL",
        "SKILL_EVAL_LLM_REASONING_MODEL",
        "SKILL_EVAL_LLM_API_KEY",
        "SKILL_EVAL_LLM_BASE_URL",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "NVIDIA_API_KEY",
        "AWS_ACCOUNT_ID",
        "AWS_ACCOUNT_ID_ENDPOINT_MODE",
        "AWS_REGION",
        "AWS_ACCESS_KEY_ID",
        "AWS_AUTH_SCHEME_PREFERENCE",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_CA_BUNDLE",
        "AWS_CONFIG_FILE",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN",
        "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CREDENTIAL_EXPIRATION",
        "AWS_CREDENTIAL_FILE",
        "AWS_CSM_CLIENT_ID",
        "AWS_CSM_ENABLED",
        "AWS_CSM_HOST",
        "AWS_CSM_PORT",
        "AWS_DATA_PATH",
        "AWS_DEFAULT_PROFILE",
        "AWS_DEFAULT_REGION",
        "AWS_DEFAULTS_MODE",
        "AWS_DISABLE_HOST_PREFIX_INJECTION",
        "AWS_DISABLE_REQUEST_COMPRESSION",
        "AWS_EC2_METADATA_DISABLED",
        "AWS_EC2_METADATA_SERVICE_ENDPOINT",
        "AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE",
        "AWS_EC2_METADATA_V1_DISABLED",
        "AWS_ENDPOINT_DISCOVERY_ENABLED",
        "AWS_ENDPOINT_URL",
        "AWS_ENDPOINT_URL_BEDROCK",
        "AWS_ENDPOINT_URL_BEDROCK_RUNTIME",
        "AWS_ENDPOINT_URL_SIGNIN",
        "AWS_ENDPOINT_URL_SSO",
        "AWS_ENDPOINT_URL_SSO_OIDC",
        "AWS_ENDPOINT_URL_STS",
        "AWS_EXECUTION_ENV",
        "AWS_IGNORE_CONFIGURED_ENDPOINT_URLS",
        "AWS_IMDS_USE_IPV6",
        "AWS_LOGIN_CACHE_DIRECTORY",
        "AWS_MAX_ATTEMPTS",
        "AWS_METADATA_SERVICE_NUM_ATTEMPTS",
        "AWS_METADATA_SERVICE_TIMEOUT",
        "AWS_NEW_RETRIES_2026",
        "AWS_PROFILE",
        "AWS_REQUEST_CHECKSUM_CALCULATION",
        "AWS_REQUEST_MIN_COMPRESSION_SIZE_BYTES",
        "AWS_RESPONSE_CHECKSUM_VALIDATION",
        "AWS_RETRY_MODE",
        "AWS_ROLE_ARN",
        "AWS_ROLE_SESSION_NAME",
        "AWS_SDK_LOAD_CONFIG",
        "AWS_SDK_UA_APP_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SECURITY_TOKEN",
        "AWS_SESSION_TOKEN",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_SIGV4A_SIGNING_REGION_SET",
        "AWS_STS_REGIONAL_ENDPOINTS",
        "AWS_USE_DUALSTACK_ENDPOINT",
        "AWS_USE_FIPS_ENDPOINT",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "BOTOCORE_TCP_KEEPALIVE",
        *_VERIFIER_BUDGET_ENV_VARS,
        *_VERIFIER_RETRY_ENV_VARS,
        "SKILL_EVAL_LLM_CREDENTIAL_SOURCE",
    }
)
_RUNTIME_PROCESS_CONTROL_ENV_NAMES = frozenset(
    {
        "ALL_PROXY",
        "BASHOPTS",
        "BASH_ENV",
        "CDPATH",
        "CLAUDE_CODE_DISABLE_POLICY_SKILLS",
        "CLAUDE_CONFIG_DIR",
        "CLASSPATH",
        "COMSPEC",
        "CODEX_HOME",
        "CURL_CA_BUNDLE",
        "ENV",
        "GCONV_PATH",
        "GEMINI_CLI_HOME",
        "HOME",
        "HOSTALIASES",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "IFS",
        "JAVA_TOOL_OPTIONS",
        "LOCPATH",
        "LUA_CPATH",
        "LUA_INIT",
        "LUA_PATH",
        "NLSPATH",
        "NO_PROXY",
        "OPENCODE_CONFIG_DIR",
        "PATHEXT",
        "PATH",
        "PERL5LIB",
        "PERL5OPT",
        "REQUESTS_CA_BUNDLE",
        "RES_OPTIONS",
        "RUBYOPT",
        "RUBYLIB",
        "SHELLOPTS",
        "SSLKEYLOGFILE",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SSH_AUTH_SOCK",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "USERPROFILE",
        "WINDIR",
        "XDG_CONFIG_HOME",
        "XDG_RUNTIME_DIR",
        "ZDOTDIR",
        "_JAVA_OPTIONS",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)
_RUNTIME_LOADER_ENV_PREFIXES = ("BASH_FUNC_", "OPENSSL_")
_RUNTIME_PROCESS_CONTROL_ENV_PREFIXES = (
    *_RUNTIME_LOADER_ENV_PREFIXES,
    "AWS_",
    "COMPOSE_",
    "DOCKER_",
    "DYLD_",
    "GIT_",
    "HARBOR_",
    "LD_",
    "NODE_",
    "OTEL_",
    "PIP_",
    "PYTHON",
    "SKILL_EVAL_",
    "SKILLEVALUATOR_",
    "UV_",
)


def _verifier_env_vars(runtime_env: dict[str, str] | None = None) -> tuple[str, ...]:
    """Return evaluator-owned variables explicitly staged for the verifier."""
    staged_controls = _VERIFIER_PROVIDER_ENV_VARS | _VERIFIER_JUDGE_FALLBACK_ENV_VARS
    return tuple(sorted(set(runtime_env or {}).intersection(staged_controls)))


def _verifier_env_block(runtime_env: dict[str, str] | None = None, indent: str = "") -> str:
    return "\n".join(f'{indent}{name} = "${{{name}}}"' for name in _verifier_env_vars(runtime_env))


def validate_output_provenance_key_location(
    skill_path: Path,
    output_dir: Path,
    *,
    reference_skills_dir: Path | None,
    workspace_skill_paths: Sequence[Path],
) -> None:
    """Keep the private marker key out of every tree that may reach an agent."""
    protected_roots = [skill_path, output_dir, *workspace_skill_paths]
    if reference_skills_dir is not None:
        protected_roots.append(reference_skills_dir)
    repo_root = find_git_repo_root(skill_path)
    if repo_root is not None:
        protected_roots.append(repo_root)
    for protected_root in protected_roots:
        validate_provenance_key_outside(protected_root)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


_SKILL_MANIFEST_NAMES = ("SKILL.md", "skill.md")


def _skill_manifest(path: Path) -> Path | None:
    for name in _SKILL_MANIFEST_NAMES:
        candidate = path / name
        if candidate.is_file():
            return candidate
    return None


def _iter_skill_manifests(root: Path) -> list[Path]:
    manifests: set[Path] = set()
    for name in _SKILL_MANIFEST_NAMES:
        manifests.update(root.rglob(name))
    return sorted(manifests)


def _find_target_manifest_payload(
    root: Path,
    target_skill: Path,
    *,
    runtime_projection: bool = False,
    excluded_roots: Sequence[Path] = (),
    ignored_parts: frozenset[str] = frozenset(),
    ignored_path_predicate: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Find a renamed file containing the exact evaluated-skill instructions."""
    target_manifest = _skill_manifest(target_skill)
    if target_manifest is None:
        return None
    target_payload = target_manifest.read_bytes()
    runtime_ignore = _runtime_skill_copy_ignore(root, excluded_roots) if runtime_projection else None
    for candidate in root.rglob("*"):
        if ignored_path_predicate is not None and ignored_path_predicate(candidate):
            continue
        relative_parts = candidate.relative_to(root).parts
        if ignored_parts.intersection(relative_parts):
            continue
        if runtime_ignore is not None and _runtime_projection_path_is_ignored(candidate, root, runtime_ignore):
            continue
        try:
            metadata = candidate.lstat()
        except OSError:
            continue
        if stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1 and metadata.st_size >= len(target_payload):
            overlap = max(0, len(target_payload) - 1)
            previous = b""
            try:
                with candidate.open("rb") as stream:
                    while chunk := stream.read(64 * 1024):
                        combined = previous + chunk
                        if target_payload in combined:
                            return candidate
                        previous = combined[-overlap:] if overlap else b""
            except OSError:
                continue
    return None


def _casefold_contained(candidate: Path, root: Path) -> bool:
    """Return whether *candidate* is lexically below *root*, ignoring path casing."""
    candidate_parts = tuple(part.casefold() for part in candidate.parts)
    root_parts = tuple(part.casefold() for part in root.parts)
    return len(candidate_parts) >= len(root_parts) and candidate_parts[: len(root_parts)] == root_parts


def _path_is_excluded(path: Path, excluded_roots: Sequence[Path]) -> bool:
    """Check lexical and resolved containment using cross-platform path casing."""

    for excluded_root in excluded_roots:
        if _casefold_contained(path.absolute(), excluded_root.absolute()):
            return True
        try:
            resolved_path = path.resolve()
            resolved_root = excluded_root.resolve()
        except (OSError, RuntimeError):
            continue
        if _casefold_contained(resolved_path, resolved_root):
            return True
    return False


def _paths_equivalent(first: Path, second: Path) -> bool:
    """Return whether two paths identify the same cross-platform path."""
    return _path_is_excluded(first, (second,)) and _path_is_excluded(second, (first,))


def _path_is_link_or_reparse(path: Path, metadata: os.stat_result | None = None) -> bool:
    """Return whether a path is a symlink, junction, or Windows reparse point."""
    if metadata is None:
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            return False
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    file_attributes = getattr(metadata, "st_file_attributes", 0) or 0
    is_junction = getattr(path, "is_junction", None)
    return (
        stat.S_ISLNK(metadata.st_mode)
        or bool(file_attributes & reparse_flag)
        or (callable(is_junction) and is_junction())
    )


def _path_is_canonically_contained(path: Path, root: Path) -> bool:
    """Require exact-case lexical and resolved containment for safety exceptions."""
    for candidate, canonical_root in (
        (path.absolute(), root.absolute()),
        (path.resolve(), root.resolve()),
    ):
        try:
            candidate.relative_to(canonical_root)
        except ValueError:
            return False
    return True


def _authenticated_generated_output_ancestor(
    path: Path,
    root: Path,
    authenticated_roots: set[Path] | None = None,
) -> Path | None:
    """Find an authenticated generated-output boundary or reject an unsafe marker."""
    lexical_path = path.absolute()
    for authenticated_root in authenticated_roots or ():
        if _casefold_contained(lexical_path, authenticated_root.absolute()):
            return authenticated_root

    try:
        metadata = path.lstat()
    except FileNotFoundError:
        current = path.parent
    except OSError as exc:
        raise ValueError(f"Cannot inspect potential generated output path: {path}") from exc
    else:
        current = (
            path if stat.S_ISDIR(metadata.st_mode) and not _path_is_link_or_reparse(path, metadata) else path.parent
        )

    lexical_root = root.absolute()
    try:
        resolved_root = root.resolve()
    except (OSError, RuntimeError):
        resolved_root = lexical_root

    def _inside_root(candidate: Path) -> bool:
        absolute_candidate = candidate.absolute()
        if _casefold_contained(absolute_candidate, lexical_root) or _casefold_contained(
            absolute_candidate, resolved_root
        ):
            return True
        try:
            return _casefold_contained(candidate.resolve(), resolved_root)
        except (OSError, RuntimeError):
            return False

    while _inside_root(current):
        marker = current / GENERATED_OUTPUT_MARKER
        if os.path.lexists(marker):
            if _path_is_link_or_reparse(current):
                raise ValueError(f"Generated output marker is under an unsafe linked directory: {current}")
            try:
                authenticated = is_generated_output_root(current)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Generated output marker is invalid or cannot be authenticated: {current}") from exc
            if not authenticated:
                raise ValueError(f"Generated output marker is invalid or cannot be authenticated: {current}")
            if authenticated_roots is not None:
                authenticated_roots.add(current)
            return current
        if _paths_equivalent(current, root):
            break
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def _authenticated_generated_output_latest_alias(
    path: Path,
    root: Path,
    authenticated_roots: set[Path] | None = None,
) -> bool:
    """Recognize only ``latest`` links to an authenticated immediate run child."""
    if path.name != "latest":
        return False
    try:
        metadata = path.lstat()
    except OSError:
        return False
    if not stat.S_ISLNK(metadata.st_mode):
        return False
    try:
        relative_target = path.readlink()
    except OSError:
        return False
    target_text = os.fspath(relative_target)
    if (
        relative_target.is_absolute()
        or len(relative_target.parts) != 1
        or target_text in {"", ".", ".."}
        or "/" in target_text
        or "\\" in target_text
    ):
        return False
    target = path.parent / relative_target
    try:
        target_metadata = target.lstat()
    except OSError:
        return False
    if _path_is_link_or_reparse(target, target_metadata) or not stat.S_ISDIR(target_metadata.st_mode):
        return False
    authenticated = _authenticated_generated_output_ancestor(target, root, authenticated_roots)
    return authenticated is not None and _paths_equivalent(authenticated, target)


def _inside_declared_generated_dataset(path: Path, declared_roots: Sequence[Path]) -> bool:
    """Return whether *path* is below a staged dataset marker in a declared output root."""
    for declared_root in declared_roots:
        if not _path_is_excluded(path, (declared_root,)):
            continue
        if _authenticated_generated_output_ancestor(path, declared_root) is not None:
            return True
    return False


def _target_runtime_source_roots(
    skill_path: Path,
    declared_output_roots: Sequence[Path] = (),
) -> tuple[Path, ...]:
    """Return standard and nested-package runtime subtrees that output cannot replace."""
    roots = {skill_path / name for name in ("assets", "references", "scripts", "templates")}
    default_results_root = skill_path / "evals" / "results"
    for manifest in _iter_skill_manifests(skill_path):
        if _path_is_canonically_contained(manifest, default_results_root):
            continue
        owner = manifest.parent
        if not _paths_equivalent(owner, skill_path) and not _inside_declared_generated_dataset(
            manifest, declared_output_roots
        ):
            roots.add(owner)
    return tuple(sorted(roots))


def _validate_output_roots_outside_evaluator_sources(
    skill_path: Path,
    output_roots: Sequence[Path],
) -> None:
    """Reject output roots that would be copied back as evaluator source data."""
    evals_dir = skill_path / "evals"
    results_dir = evals_dir / "results"
    for output_root in output_roots:
        if not _path_is_excluded(output_root, (skill_path,)):
            continue
        if _path_is_excluded(output_root, (evals_dir,)) and not _path_is_canonically_contained(
            output_root, results_dir
        ):
            raise ValueError(
                f"Generated output root must not be inside evaluator source directory '{evals_dir}': {output_root}"
            )
        if _paths_equivalent(output_root, skill_path):
            raise ValueError(f"Generated output root must not equal the runtime skill root: {skill_path}")
        for source_root in _target_runtime_source_roots(skill_path, output_roots):
            if _path_is_excluded(output_root, (source_root,)) or _path_is_excluded(source_root, (output_root,)):
                raise ValueError(
                    f"Generated output root must not overlap runtime skill source '{source_root}': {output_root}"
                )


def _validate_staging_output_location(
    skill_path: Path,
    output_dir: Path,
    *,
    reference_skills_dir: Path | None = None,
    workspace_skill_paths: Sequence[Path] = (),
    declared_output_roots: Sequence[Path] = (),
) -> None:
    """Reject a staging destination that could delete evaluator source data."""
    validate_output_directory_path(output_dir)
    evals_dir = skill_path / "evals"
    results_dir = evals_dir / "results"
    output_is_results = _path_is_canonically_contained(output_dir, results_dir)
    if not output_is_results and (
        _path_is_excluded(output_dir, (evals_dir,)) or _path_is_excluded(evals_dir, (output_dir,))
    ):
        raise ValueError(f"Staging output directory overlaps evaluator source directory '{evals_dir}': {output_dir}")
    for source_root in _target_runtime_source_roots(skill_path, declared_output_roots):
        if _path_is_excluded(output_dir, (source_root,)) or _path_is_excluded(source_root, (output_dir,)):
            raise ValueError(f"Staging output directory overlaps runtime skill source '{source_root}': {output_dir}")
    output_inside_skill = _path_is_excluded(output_dir, (skill_path,))
    output_contains_skill = _path_is_excluded(skill_path, (output_dir,))
    declared_in_skill = any(
        _path_is_excluded(output_dir, (declared_root,))
        and _path_is_excluded(declared_root, (skill_path,))
        and not _paths_equivalent(declared_root, skill_path)
        for declared_root in declared_output_roots
    )
    if output_contains_skill or (output_inside_skill and not output_is_results and not declared_in_skill):
        raise ValueError(f"Staging output directory overlaps runtime skill source '{skill_path}': {output_dir}")

    runtime_sources = [*(workspace_skill_paths or [])]
    if reference_skills_dir is not None:
        runtime_sources.append(reference_skills_dir)
    for source_root in runtime_sources:
        if _path_is_excluded(skill_path, (source_root,)) and _path_is_excluded(output_dir, (skill_path,)):
            continue
        if _path_is_excluded(output_dir, (source_root,)) or _path_is_excluded(source_root, (output_dir,)):
            raise ValueError(f"Staging output directory overlaps runtime skill source '{source_root}': {output_dir}")


def validate_results_root_location(
    skill_path: Path,
    results_root: Path,
    *,
    reference_skills_dir: Path | None = None,
    workspace_skill_paths: Sequence[Path] = (),
) -> None:
    """Validate that a result root cannot become evaluator input or build context."""
    validate_output_directory_path(results_root)
    if _path_is_excluded(skill_path, (results_root,)):
        raise ValueError(f"Generated output root must not contain the runtime skill source: {results_root}")
    evals_dir = skill_path / "evals"
    canonical_in_skill_root = evals_dir / "results"
    if _path_is_excluded(results_root, (evals_dir,)) and not _path_is_canonically_contained(
        results_root,
        canonical_in_skill_root,
    ):
        raise ValueError(
            f"Generated output root must not be inside evaluator source directory '{evals_dir}': {results_root}"
        )
    if _path_is_excluded(results_root, (skill_path,)) and not _path_is_canonically_contained(
        results_root,
        canonical_in_skill_root,
    ):
        canonical_label = canonical_in_skill_root.relative_to(skill_path).as_posix()
        raise ValueError(
            "An in-skill Tier 3 results root must be contained by the canonical "
            f"'{canonical_label}' directory; use an external --results-dir otherwise: {results_root}"
        )
    _validate_output_roots_outside_evaluator_sources(skill_path, (results_root,))
    runtime_sources = [*(workspace_skill_paths or [])]
    if reference_skills_dir is not None:
        runtime_sources.append(reference_skills_dir)
    for source_root in runtime_sources:
        if _path_is_excluded(skill_path, (source_root,)) and _path_is_excluded(results_root, (skill_path,)):
            continue
        if _path_is_excluded(results_root, (source_root,)):
            raise ValueError(
                f"Generated output root must not be inside runtime skill source '{source_root}': {results_root}"
            )


def _skill_scoped_excluded_roots(skill_root: Path, excluded_roots: Sequence[Path]) -> tuple[Path, ...]:
    """Keep only generated-output roots located inside this skill tree."""
    scoped: list[Path] = []
    for excluded_root in excluded_roots:
        if _paths_equivalent(excluded_root, skill_root):
            raise ValueError(f"Generated output root must not equal the runtime skill root: {skill_root}")
        if _path_is_excluded(excluded_root, (skill_root,)):
            scoped.append(excluded_root)
    return tuple(scoped)


def _is_skill_evals_path(path: Path, skill_root: Path) -> bool:
    """Return whether *path* is under ``evals/`` owned by any nested skill package."""
    for candidate, root in (
        (path.absolute(), skill_root.absolute()),
        (path.resolve(), skill_root.resolve()),
    ):
        try:
            rel = candidate.relative_to(root)
        except ValueError:
            continue
        for index, part in enumerate(rel.parts):
            if part.casefold() != "evals":
                continue
            owner = root.joinpath(*rel.parts[:index])
            if _skill_manifest(owner) is not None and (owner / part).is_dir():
                return True
    return False


def _is_runtime_evaluator_directory(path: Path) -> bool:
    """Keep runtime eval helpers; omit evals and recognized legacy dataset roots."""
    name = path.name.casefold()
    if name == "evals":
        return True
    if name != "eval" or _path_is_link_or_reparse(path):
        return False
    from skillevaluator.tier3.dataset_utils import DATASET_EXTENSIONS

    # Match legacy discovery without following dataset links or reading data.
    return any(os.path.lexists(path / f"dataset{extension}") for extension in DATASET_EXTENSIONS)


def _is_member_dataset_path(path: Path, source_root: Path) -> bool:
    """Return whether *path* is in an evaluator directory of *source_root* or of a skill inside it.

    Applies the agent-visible skill copy's rule (see ``_runtime_skill_copy_ignore``)
    to an authored source staged as repository context: ``evals/``, or a legacy
    ``eval/`` holding a dataset, directly under the source root or under any
    directory with a skill manifest.
    """
    root = Path(os.path.abspath(source_root))  # noqa: PTH100 -- lexical, as the repository walk
    try:
        parts = Path(os.path.abspath(path)).relative_to(root).parts  # noqa: PTH100
    except ValueError:
        return False
    owner = root
    for part in parts:
        candidate = owner / part
        if (owner == root or _skill_manifest(owner) is not None) and _is_runtime_evaluator_directory(candidate):
            return True
        owner = candidate
    return False


def _runtime_skill_copy_ignore(skill_root: Path, excluded_roots: Sequence[Path] = ()):
    """Build a root-aware ignore callback for an agent-visible skill copy."""

    resolved_root = skill_root.resolve()
    excluded_roots = _skill_scoped_excluded_roots(skill_root, excluded_roots)
    authenticated_output_roots: set[Path] = set()
    if (
        _authenticated_generated_output_ancestor(
            skill_root,
            skill_root,
            authenticated_output_roots,
        )
        is not None
    ):
        raise ValueError(f"Runtime skill source must not be a generated output root: {skill_root}")

    def _ignore(directory: str, contents: list[str]) -> list[str]:
        current = Path(directory)
        ignored: set[str] = set()
        if current.resolve() == resolved_root or _skill_manifest(current) is not None:
            ignored.update(name for name in contents if _is_runtime_evaluator_directory(current / name))
        for name in contents:
            candidate = current / name
            if (
                publication_source_entry_is_excluded(skill_root, candidate)
                or runtime_cache_entry_is_excluded(skill_root, candidate)
                or publication_source_link_is_generated(skill_root, candidate)
                or _is_skill_evals_path(candidate, skill_root)
                or _path_is_excluded(candidate, excluded_roots)
                or _authenticated_generated_output_ancestor(
                    candidate,
                    skill_root,
                    authenticated_output_roots,
                )
                is not None
                or _authenticated_generated_output_latest_alias(
                    candidate,
                    skill_root,
                    authenticated_output_roots,
                )
            ):
                ignored.add(name)
        return sorted(ignored)

    return _ignore


def _runtime_projection_path_is_ignored(path: Path, root: Path, ignore) -> bool:
    """Apply a copytree ignore callback to every component of one source path."""
    current = root
    for part in path.relative_to(root).parts:
        if part in ignore(str(current), [part]):
            return True
        current /= part
    return False


def _runtime_skill_fingerprint(skill_root: Path, excluded_roots: Sequence[Path] = ()) -> str | None:
    """Hash the agent-visible runtime tree independent of its directory name."""
    if _skill_manifest(skill_root) is None:
        return None
    ignore = _runtime_skill_copy_ignore(skill_root, excluded_roots)
    digest = hashlib.sha256()
    pending = [skill_root]
    while pending:
        directory = pending.pop()
        entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        ignored = set(ignore(str(directory), [entry.name for entry in entries]))
        for entry in entries:
            if entry.name in ignored:
                continue
            path = Path(entry.path)
            # DirEntry.stat() exposes zero identity fields on Windows. Use a
            # full path stat before enforcing link and hard-link policy.
            metadata = path.lstat()
            if _path_is_link_or_reparse(path, metadata):
                return None
            relative = path.relative_to(skill_root).as_posix().encode("utf-8")
            if stat.S_ISDIR(metadata.st_mode):
                digest.update(b"D\\0" + relative + b"\\0")
                pending.append(path)
            elif stat.S_ISREG(metadata.st_mode):
                if metadata.st_nlink != 1:
                    return None
                digest.update(b"F\\0" + relative + b"\\0")
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            else:
                return None
    return digest.hexdigest()


def _check_baseline_skill_candidates_do_not_alias_target(
    target_skill: Path,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None,
    *,
    excluded_roots: Sequence[Path] = (),
) -> None:
    target_fingerprint = _runtime_skill_fingerprint(target_skill, excluded_roots)
    target_manifest = _skill_manifest(target_skill)
    if target_fingerprint is None or target_manifest is None:
        return
    target_manifest_digest = hashlib.sha256(target_manifest.read_bytes()).digest()
    candidates: list[Path] = []
    if reference_skills_dir and reference_skills_dir.exists():
        candidates.extend(
            candidate
            for candidate in reference_skills_dir.iterdir()
            if candidate.is_dir() and not candidate.name.startswith(".")
        )
    candidates.extend(workspace_skill_paths or [])
    seen: set[Path] = set()
    for candidate in candidates:
        if _paths_equivalent(candidate, target_skill):
            continue
        resolved = candidate.resolve()
        if resolved in seen or not candidate.is_dir():
            continue
        seen.add(resolved)
        candidate_manifest = _skill_manifest(candidate)
        manifest_matches = candidate_manifest is not None and (
            hashlib.sha256(candidate_manifest.read_bytes()).digest() == target_manifest_digest
        )
        payload_alias = _find_target_manifest_payload(
            candidate,
            target_skill,
            runtime_projection=True,
            excluded_roots=excluded_roots,
        )
        if (
            manifest_matches
            or payload_alias is not None
            or _runtime_skill_fingerprint(candidate, excluded_roots) == target_fingerprint
        ):
            raise ValueError(
                f"Baseline skill candidate '{candidate}' is an alias of target skill '{target_skill.name}'. "
                "A baseline must not contain the evaluated skill under another directory name."
            )


@dataclass(frozen=True, slots=True)
class _BaselineAliasValidation:
    """Run-scoped proof that one exact baseline source set was prevalidated."""

    source_key: tuple[Any, ...]


def _baseline_alias_source_key(
    target_skill: Path,
    reference_skills_dir: Path | None,
    workspace_skill_paths: Sequence[Path] | None,
    excluded_roots: Sequence[Path],
) -> tuple[Any, ...]:
    def _path_key(path: Path) -> str:
        return os.path.normcase(os.fspath(path.expanduser().resolve(strict=False)))

    return (
        _path_key(target_skill),
        _path_key(reference_skills_dir) if reference_skills_dir is not None else None,
        tuple(sorted(_path_key(path) for path in workspace_skill_paths or ())),
        tuple(sorted(_path_key(path) for path in excluded_roots)),
    )


def _prevalidate_baseline_skill_candidates(
    target_skill: Path,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None,
    *,
    excluded_roots: Sequence[Path] = (),
) -> _BaselineAliasValidation:
    """Validate configured baseline sources once before a multi-agent run."""
    _check_baseline_skill_candidates_do_not_alias_target(
        target_skill,
        reference_skills_dir,
        workspace_skill_paths,
        excluded_roots=excluded_roots,
    )
    return _BaselineAliasValidation(
        _baseline_alias_source_key(
            target_skill,
            reference_skills_dir,
            workspace_skill_paths,
            excluded_roots,
        )
    )


def _baseline_alias_validation_matches(
    validation: _BaselineAliasValidation,
    target_skill: Path,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None,
    excluded_roots: Sequence[Path],
) -> bool:
    return validation.source_key == _baseline_alias_source_key(
        target_skill,
        reference_skills_dir,
        workspace_skill_paths,
        excluded_roots,
    )


def _check_staged_baseline_does_not_contain_target(env_dir: Path, target_skill: Path) -> None:
    """Fail closed if any agent-visible staged file is the evaluated instructions."""
    payload = _find_target_manifest_payload(env_dir, target_skill)
    if payload is not None:
        raise ValueError(
            f"Baseline environment contains the target skill instructions in {payload}. "
            "Remove copied or renamed target content from reference skills, task input, and repo context."
        )


def _repo_path_is_skill_evals(path: Path, root: Path) -> bool:
    """Identify evaluator-only roots without dropping unrelated nested ``evals``."""
    return _is_skill_evals_path(path, root)


def _strip_link_target(raw_target: str) -> str:
    target = raw_target.strip()
    if not target:
        return ""
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")]
    elif any(ch.isspace() for ch in target):
        # Markdown allows optional titles: [x](../file.md "title").
        target = target.split(None, 1)[0]
    target = target.split("#", 1)[0].split("?", 1)[0]
    target = unquote(target)
    return target.strip().strip("'\"")


def _is_local_link_target(target: str) -> bool:
    if not target or target.startswith("#"):
        return False
    return not _LOCAL_LINK_SCHEME_RE.match(target)


def _discover_skill_link_targets(skill_md: Path) -> list[str]:
    try:
        text = skill_md.read_text(encoding="utf-8")
    except OSError:
        return []

    targets: list[str] = []
    for match in _MARKDOWN_LINK_RE.finditer(text):
        target = _strip_link_target(match.group(1))
        if _is_local_link_target(target):
            targets.append(target)

    for match in _PLAIN_RELATIVE_PATH_RE.finditer(text):
        target = _strip_link_target(match.group(0).rstrip(".,;:"))
        if _is_local_link_target(target):
            targets.append(target)

    seen: set[str] = set()
    unique: list[str] = []
    for target in targets:
        if target not in seen:
            seen.add(target)
            unique.append(target)
    return unique


def _safe_repo_context_rel(path: Path, root: Path) -> Path | None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    try:
        rel = path.absolute().relative_to(root.absolute())
    except ValueError:
        return None
    if any(part in {"", ".", ".."} for part in rel.parts):
        return None
    return rel


def _staged_relative_link_path(skill_name: str, raw_target: str) -> Path | None:
    target = _strip_link_target(raw_target)
    if not target or Path(target).is_absolute():
        return None
    normalized = posixpath.normpath(posixpath.join("skills", skill_name, target.replace("\\", "/")))
    if normalized in {"", "."} or normalized.startswith("../"):
        return None
    rel = Path(normalized)
    if rel.parts and rel.parts[0].casefold() in {"input", "output", "repo"}:
        raise ValueError(f"SKILL.md link resolves into reserved runtime path '/workspace/{rel.parts[0]}': {raw_target}")
    # Runtime skills and agent configuration are projected separately after
    # recursive evaluator-only filtering. Linked repository content must never
    # create an alternate project-level discovery/configuration namespace.
    if rel.parts and rel.parts[0].casefold() in {
        "skills",
        ".agents",
        ".claude",
        ".cline",
        ".codex",
        ".config",
        ".cursor",
        ".gemini",
        ".opencode",
        ".qwen",
    }:
        return None
    return rel


def _repo_context_ignore_file(
    path: Path,
    root: Path,
    authenticated_output_roots: set[Path] | None = None,
) -> bool:
    if authenticated_output_roots is None:
        authenticated_output_roots = set()
    if _authenticated_generated_output_ancestor(path, root, authenticated_output_roots) is not None:
        return True
    if _authenticated_generated_output_latest_alias(path, root, authenticated_output_roots):
        return True
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return True
    if _paths_equivalent(path, output_provenance_key_path()):
        return True
    if _repo_path_is_skill_evals(path, root):
        return True
    try:
        rel = path.absolute().relative_to(root.absolute())
    except ValueError:
        return True
    parts = tuple(part.casefold() for part in rel.parts)
    name = parts[-1]
    if any(part in _REPO_CONTEXT_IGNORE_NAMES for part in parts):
        return True
    if any(part in _REPO_CONTEXT_SENSITIVE_COMPONENTS for part in parts):
        return True
    if name in {".env", ".envrc"}:
        return True
    if name.startswith(".env.") and not name.endswith(_REPO_CONTEXT_PUBLIC_ENV_SUFFIXES):
        return True
    if name in _REPO_CONTEXT_SENSITIVE_NAMES:
        return True
    if name.endswith(_REPO_CONTEXT_IGNORE_SUFFIXES):
        return True
    for ignored in (*_REPO_CONTEXT_IGNORE_PARTS, *_REPO_CONTEXT_SENSITIVE_PARTS):
        if any(parts[index : index + len(ignored)] == ignored for index in range(len(parts) - len(ignored) + 1)):
            return True
    return False


def _mkdir_staged_runtime_directory(path: Path) -> None:
    """Give new runtime projection directories stable traversal while preserving authored directories."""
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        path.chmod(0o755)


def _copy_repo_context_file(
    src: Path,
    dest_root: Path,
    rel: Path,
    *,
    total_bytes: list[int],
    source_root: Path,
) -> bool:
    if not src.is_file():
        return False
    try:
        size = src.stat().st_size
    except OSError:
        return False
    if size > _MAX_REPO_CONTEXT_FILE_BYTES:
        logger.warning("Skipping linked repo file over size limit: %s", src)
        return False
    if total_bytes[0] + size > _MAX_REPO_CONTEXT_TOTAL_BYTES:
        logger.warning("Skipping repo context after total size limit: %s", src)
        return False
    dest = dest_root / rel
    for relative_parent in reversed(rel.parents):
        _mkdir_staged_runtime_directory(dest_root / relative_parent)
    copy_file_secure(src, dest, allowed_root=source_root)
    total_bytes[0] += size
    return True


def _git_context_files(root: Path) -> list[Path]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except Exception:
        return []
    if result.returncode != 0:
        return []
    return [root / line for line in result.stdout.splitlines() if line.strip()]


def _iter_repo_context_files(
    root: Path,
    authenticated_output_roots: set[Path],
    excluded_roots: Sequence[Path] = (),
    ignored_path_predicate: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """Enumerate repository files without inspecting excluded output trees."""
    git_files = _git_context_files(root)
    if git_files:
        return sorted(
            path
            for path in git_files
            if not _path_is_excluded(path, excluded_roots)
            and not (ignored_path_predicate is not None and ignored_path_predicate(path))
            and path.is_file()
            and not _repo_context_ignore_file(path, root, authenticated_output_roots)
        )

    files: list[Path] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                path = Path(entry.path)
                # This lexical-first check must happen before stat/is_file or
                # descent: result trees can contain unsafe or unreadable user
                # artifacts and are explicitly outside the staged context.
                if _path_is_excluded(path, excluded_roots):
                    continue
                if ignored_path_predicate is not None and ignored_path_predicate(path):
                    continue
                if _repo_context_ignore_file(path, root, authenticated_output_roots):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False) or entry.is_symlink():
                    files.append(path)
    return sorted(files)


def _stage_repo_context(
    env_dir: Path,
    *,
    source_skill_path: Path | None,
    mode: str,
    exclude_source_skill: bool = False,
    excluded_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Stage repo files referenced by SKILL.md, or the full repo when requested."""
    if not source_skill_path:
        return {"mode": "none", "files": []}

    authored_source = False
    if mode == "full":
        from skillevaluator.tier3.plugin_execution import runtime_source_path

        authored = runtime_source_path(source_skill_path)
        if authored != source_skill_path:
            authored_source = True
            excluded_roots = (*excluded_roots, authored / "evals")
        source_skill_path = authored
    source_skill_path = source_skill_path.resolve()
    skill_md = _skill_manifest(source_skill_path)
    repo_root = resolve_repo_context_root(source_skill_path)
    authenticated_output_roots: set[Path] = set()
    if (
        _authenticated_generated_output_ancestor(
            repo_root,
            repo_root,
            authenticated_output_roots,
        )
        is not None
    ):
        raise ValueError(f"Repo context root must not be a generated output root: {repo_root}")

    resolved_excluded_roots: list[Path] = []
    for excluded_root in excluded_roots:
        candidate = excluded_root.resolve()
        if mode == "full" and _paths_equivalent(candidate, repo_root):
            raise ValueError(f"Repo context output root must not contain the repository root: {candidate}")
        if _path_is_excluded(repo_root, (candidate,)):
            continue
        if _path_is_excluded(candidate, (repo_root,)):
            resolved_excluded_roots.append(candidate)

    def _is_excluded_output(path: Path) -> bool:
        return _path_is_excluded(path, resolved_excluded_roots)

    repo_dest = env_dir / "repo"
    linked_root_dest = env_dir / "repo-linked-root"
    total_bytes = [0]
    staged: list[dict[str, str]] = []

    if mode == "full":
        for src in _iter_repo_context_files(
            repo_root,
            authenticated_output_roots,
            resolved_excluded_roots,
            lambda path: (
                publication_source_path_is_excluded(source_skill_path, path)
                or (authored_source and _is_member_dataset_path(path, source_skill_path))
            ),
        ):
            if _is_excluded_output(src):
                continue
            if _repo_context_ignore_file(src, repo_root, authenticated_output_roots):
                continue
            if exclude_source_skill and _is_relative_to(src, source_skill_path):
                continue
            rel = _safe_repo_context_rel(src, repo_root)
            if rel is None:
                continue
            if _copy_repo_context_file(
                src,
                repo_dest,
                rel,
                total_bytes=total_bytes,
                source_root=repo_root,
            ):
                staged.append({"source": str(src), "container": f"/workspace/repo/{rel.as_posix()}"})
        metadata = {"mode": "full", "repo_root": str(repo_root), "files": staged}
        if staged:
            (env_dir / "repo-context.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    if mode != "linked" or skill_md is None:
        return {"mode": mode, "repo_root": str(repo_root), "files": []}

    for raw_target in _discover_skill_link_targets(skill_md):
        target = _strip_link_target(raw_target)
        raw_target_path = source_skill_path / target if not Path(target).is_absolute() else Path(target)
        lexical_target_path = Path(os.path.abspath(raw_target_path))  # noqa: PTH100 -- normalize without resolving
        if _path_is_excluded(lexical_target_path, resolved_excluded_roots):
            logger.warning("Skipping SKILL.md link into generated output: %s", raw_target)
            continue
        try:
            target_path = lexical_target_path.resolve(strict=True)
        except (OSError, RuntimeError):
            logger.warning("Skipping unreadable SKILL.md repo link: %s", raw_target)
            continue
        try:
            if not target_path.is_file():
                continue
        except OSError:
            continue
        if not _is_relative_to(target_path, repo_root):
            logger.warning("Skipping SKILL.md link outside repo root: %s", raw_target)
            continue
        if _is_excluded_output(target_path):
            logger.warning("Skipping SKILL.md link into generated output: %s", raw_target)
            continue
        if _repo_context_ignore_file(
            lexical_target_path,
            repo_root,
            authenticated_output_roots,
        ) or _repo_context_ignore_file(
            target_path,
            repo_root,
            authenticated_output_roots,
        ):
            logger.warning("Skipping ignored SKILL.md repo link: %s", raw_target)
            continue
        if _is_relative_to(target_path, source_skill_path):
            continue
        rel = _safe_repo_context_rel(target_path, repo_root)
        if rel is None:
            continue
        copied = _copy_repo_context_file(
            target_path,
            repo_dest,
            rel,
            total_bytes=total_bytes,
            source_root=repo_root,
        )
        compat_rel = _staged_relative_link_path(source_skill_path.name, raw_target)
        if compat_rel is not None:
            _copy_repo_context_file(
                target_path,
                linked_root_dest,
                compat_rel,
                total_bytes=total_bytes,
                source_root=repo_root,
            )
        if copied:
            staged.append(
                {
                    "source": str(target_path),
                    "container": f"/workspace/repo/{rel.as_posix()}",
                    "link": raw_target,
                }
            )

    metadata = {"mode": "linked", "repo_root": str(repo_root), "files": staged}
    if staged:
        (env_dir / "repo-context.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class UnsupportedPipOptionError(ValueError):
    """A requirements.txt line needs a pip option the generated Dockerfile cannot use."""


_UNSUPPORTED_PIP_OPTIONS = (
    ("--hash", "--hash"),
    ("--requirement", "--requirement"),
    ("--constraint", "--constraint"),
    ("--editable", "--editable"),
    ("-r", "-r"),
    ("-c", "-c"),
    ("-e", "-e"),
)


def _unsupported_pip_option(requirement: str) -> str | None:
    first, *rest = requirement.split()
    if first.startswith("-"):
        for canonical, option in _UNSUPPORTED_PIP_OPTIONS:
            if first == option or first.startswith((option + "=", option)):
                return canonical
    if first == "--hash" or any(token == "--hash" or token.startswith("--hash=") for token in rest):
        return "--hash"
    return None


def _pip_requirements(path: Path, *, display_path: str = "") -> list[str]:
    """Join pip continuations before removing comments, preserving URL fragments."""
    from skillevaluator.validators.dependencies import requirement_lines

    lines = requirement_lines(path.read_text(encoding="utf-8"), pip_install=True)
    requirements = [line for _, line in lines if line]
    for requirement in requirements:
        unsupported = _unsupported_pip_option(requirement)
        if unsupported:
            raise UnsupportedPipOptionError(
                f"{display_path or path} uses unsupported pip option '{unsupported}'. "
                "Remove it or provide a custom evals/environment/Dockerfile for the evaluated skill."
            )
    return requirements


def _collect_all_skill_deps(
    skill_path: Path | None,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None = None,
    *,
    excluded_roots: Sequence[Path] = (),
) -> tuple[list[str], list[str]]:
    """Collect pip and apt deps from target skill + staged workspace skills."""
    all_pip: set[str] = set()
    all_apt: set[str] = set()

    skill_dirs: list[Path] = []
    if skill_path and skill_path.exists():
        skill_dirs.append(skill_path)
    if reference_skills_dir and reference_skills_dir.exists():
        for ref in reference_skills_dir.iterdir():
            if ref.is_dir() and not ref.name.startswith("."):
                skill_dirs.append(ref)
    for workspace_skill in workspace_skill_paths or []:
        if workspace_skill.exists():
            skill_dirs.append(workspace_skill)

    for sd in skill_dirs:
        runtime_ignore = _runtime_skill_copy_ignore(sd, excluded_roots)
        for req_file in sd.rglob("requirements.txt"):
            if _runtime_projection_path_is_ignored(req_file, sd, runtime_ignore):
                continue
            metadata = req_file.lstat()
            if (
                _path_is_link_or_reparse(req_file, metadata)
                or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
            ):
                raise ValueError(f"Runtime dependency manifest must be a regular non-linked file: {req_file}")
            all_pip.update(_pip_requirements(req_file, display_path=f"{sd.name}/{req_file.relative_to(sd)}"))
        for apt_file in sd.rglob("apt-packages.txt"):
            if _runtime_projection_path_is_ignored(apt_file, sd, runtime_ignore):
                continue
            metadata = apt_file.lstat()
            if (
                _path_is_link_or_reparse(apt_file, metadata)
                or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
            ):
                raise ValueError(f"Runtime dependency manifest must be a regular non-linked file: {apt_file}")
            for line in apt_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    all_apt.add(line)

    return sorted(all_pip), sorted(all_apt)


def build_eval_base_image(
    skill_path: Path,
    reference_skills_dir: Path | None = None,
    *,
    workspace_skill_paths: list[Path] | None = None,
    evaluator_skill_path: Path | None = None,
    excluded_roots: Sequence[Path] = (),
    force_rebuild: bool = False,
    skip_skill_deps: bool = False,
    action_out: list[str] | None = None,
) -> str:
    """Pre-build a Docker base image with verifier and public-provider dependencies.

    Builds once and tags with a content hash so rebuilds only happen when
    dependencies change.  Subsequent calls return instantly when the image exists
    unless ``force_rebuild`` is true.

    When the skill provides a custom ``evals/environment/Dockerfile``, skip
    collecting deps from the skill itself — the custom Dockerfile handles
    those.  We still collect deps from reference skills.

    Returns the image tag (e.g. ``skillevaluator-base:a1b2c3d4e5f6``) or ``""``
    on failure (callers fall back to full per-task Dockerfiles).
    """
    evaluator_source = evaluator_skill_path or skill_path
    has_custom_dockerfile = (
        evaluator_source
        and (evaluator_source / "evals" / "environment" / "Dockerfile").is_file()
        and _validate_custom_dockerfile(evaluator_source / "evals" / "environment" / "Dockerfile") is None
    )

    if skip_skill_deps:
        extra_pip, extra_apt = [], []
    else:
        try:
            extra_pip, extra_apt = _collect_all_skill_deps(
                None if has_custom_dockerfile else skill_path,
                reference_skills_dir,
                workspace_skill_paths,
                excluded_roots=excluded_roots,
            )
        except UnsupportedPipOptionError as exc:
            logger.warning("Base image dependency collection skipped: %s", exc)
            return ""

    lines = [
        "FROM python:3.12-slim",
        "",
        "RUN apt-get -o Acquire::Retries=3 update && \\",
        "    apt-get -o Acquire::Retries=3 install -y --no-install-recommends \\",
        f"    {_BASE_APT_PACKAGES} \\",
    ]
    if extra_apt:
        lines.append("    " + " ".join(extra_apt) + " \\")
    lines.append("    && rm -rf /var/lib/apt/lists/*")

    lines.extend(["", *_verifier_install_lines(extra_pip, default_image=True)])

    lines.extend(
        [
            "",
            "RUN mkdir -p /workspace/skills /workspace/input /workspace/output \\",
            "    /logs/verifier /logs/agent",
            "",
            "WORKDIR /workspace",
        ]
    )

    content = "\n".join(lines) + "\n"
    tag_hash = hashlib.sha256(content.encode()).hexdigest()[:12]
    image_tag = f"{_BASE_IMAGE_PREFIX}:{tag_hash}"

    try:
        check = subprocess.run(
            ["docker", "image", "inspect", image_tag],
            capture_output=True,
            timeout=10,
            env=child_process_env(),
        )
        if check.returncode == 0 and not force_rebuild:
            logger.debug("Base image %s already exists, skipping build", image_tag)
            if action_out is not None:
                action_out.append("reused")
            return image_tag
    except (subprocess.TimeoutExpired, OSError):
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "Dockerfile").write_text(content, encoding="utf-8")

        logger.debug("Building eval base image %s ...", image_tag)
        try:
            cmd = ["docker", "build"]
            if force_rebuild:
                cmd.extend(["--pull", "--no-cache"])
            cmd.extend(["-t", image_tag, tmpdir])
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600,
                env=child_process_env(),
            )
        except subprocess.TimeoutExpired:
            logger.error("Base image build timed out after 600s")
            return ""

        if result.returncode != 0:
            stderr_tail = (result.stderr or "")[-500:]
            logger.error("Base image build failed: %s", stderr_tail)
            if action_out is not None:
                action_out.append("failed")
            return ""

        logger.debug("Built eval base image: %s", image_tag)
    if action_out is not None:
        action_out.append("rebuilt" if force_rebuild else "built")
    return image_tag


def _set_task_docker_image(task_dir: Path, image_tag: str) -> None:
    """Inject ``docker_image`` into a task's ``task.toml`` so Harbor skips building."""
    toml_path = task_dir / "task.toml"
    if not toml_path.exists():
        return
    content = toml_path.read_text(encoding="utf-8")
    if "docker_image" in content:
        return
    import re

    replaced = re.sub(
        r"(\[environment\]\s*\n)",
        rf'\1docker_image = "{image_tag}"\n',
        content,
        count=1,
    )
    if replaced == content:
        logger.warning("Could not inject docker_image into %s — [environment] section not found", toml_path)
        return
    toml_path.write_text(replaced, encoding="utf-8")


def _task_environment_context_hash(environment_dir: Path) -> str:
    """Hash the Docker context shape, modes, paths, and file contents."""
    digest = hashlib.sha256()
    for path in sorted(
        environment_dir.rglob("*"), key=lambda candidate: candidate.relative_to(environment_dir).as_posix()
    ):
        relative = path.relative_to(environment_dir).as_posix()
        metadata = path.lstat()
        mode = stat.S_IMODE(metadata.st_mode)
        if stat.S_ISDIR(metadata.st_mode):
            digest.update(f"D\0{relative}\0{mode:o}\0".encode())
        elif stat.S_ISREG(metadata.st_mode):
            digest.update(f"F\0{relative}\0{mode:o}\0".encode())
            digest.update(path.read_bytes())
            digest.update(b"\0")
        else:
            raise ValueError(f"Task Docker context contains an unsupported path: {path}")
    return digest.hexdigest()


def prebuild_task_environments(dataset_dirs: list[Path]) -> int:
    """Pre-build Docker images for generated task environments.

    After ``generate_harbor_tasks`` has written all task directories, this
    function builds each task's exact environment, tags it independently, and
    sets ``docker_image`` only in that task's ``task.toml`` so Harbor uses the prebuilt
    image directly (skipping ``docker compose build`` entirely).

    Returns the number of tasks configured to use prebuilt images.
    """
    # Harbor currently tears down trial environments with ``docker compose down
    # --rmi all``.  When multiple tasks share one injected ``docker_image``,
    # the first completed trial can remove the shared prebuilt image while
    # sibling trials still need it, causing later trials to fail with Docker
    # pull errors.  Keep this optimization opt-in until Harbor exposes a safe
    # way to retain prebuilt images during cleanup.
    if os.environ.get("SKILL_EVAL_HARBOR_PREBUILD_TASK_ENVS") != "1":
        logger.debug("Skipping Harbor task environment pre-build; set SKILL_EVAL_HARBOR_PREBUILD_TASK_ENVS=1 to opt in")
        return 0

    rewritten = 0

    for dataset_dir in dataset_dirs:
        if not dataset_dir or not dataset_dir.exists():
            continue

        task_dirs = [
            d
            for d in sorted(dataset_dir.iterdir())
            if d.is_dir() and not d.name.startswith((".", "_")) and (d / "environment" / "Dockerfile").exists()
        ]
        if not task_dirs:
            continue

        for task_dir in task_dirs:
            environment_dir = task_dir / "environment"
            if any((environment_dir / name).exists() for name in ("docker-compose.yaml", "docker-compose.yml")):
                logger.warning(
                    "Skipping task environment pre-build for %s because Compose build overrides require native Compose semantics",
                    task_dir,
                )
                continue
            try:
                context_hash = _task_environment_context_hash(environment_dir)
            except (OSError, ValueError) as error:
                logger.warning("Skipping unsafe task environment pre-build for %s: %s", task_dir, error)
                continue
            task_identity = hashlib.sha256(f"{dataset_dir.resolve()}::{task_dir.name}".encode()).hexdigest()[:8]
            tag = f"skillevaluator-env:{context_hash[:12]}-{task_identity}"

            try:
                check = subprocess.run(
                    ["docker", "image", "inspect", tag],
                    capture_output=True,
                    timeout=10,
                    env=child_process_env(),
                )
                if check.returncode == 0:
                    logger.debug("Pre-built env %s exists, reusing for task %s", tag, task_dir.name)
                    _set_task_docker_image(task_dir, tag)
                    rewritten += 1
                    continue
            except (subprocess.TimeoutExpired, OSError):
                pass

            logger.debug("Pre-building task environment as %s ...", tag)
            try:
                result = subprocess.run(
                    ["docker", "build", "-t", tag, str(environment_dir)],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    env=child_process_env(),
                )
            except subprocess.TimeoutExpired:
                logger.warning("Environment pre-build timed out for %s", tag)
                continue

            if result.returncode != 0:
                stderr_tail = (result.stderr or "")[-500:]
                logger.warning("Environment pre-build failed for %s: %s", tag, stderr_tail)
                continue

            _set_task_docker_image(task_dir, tag)
            rewritten += 1
            logger.debug("Pre-built env %s for task %s", tag, task_dir.name)

    return rewritten


def _load_evals(evals_path: Path) -> list[dict[str, Any]]:
    """Load normalized dataset entries from evals.json/jsonl/yaml."""
    from skillevaluator.tier3.dataset_utils import normalize_dataset_entries, parse_dataset_text

    payload = _read_regular_evals_file(evals_path).decode("utf-8")
    return normalize_dataset_entries(parse_dataset_text(payload, evals_path.suffix))


def _evaluator_node_fingerprint(metadata: os.stat_result) -> tuple[int, int, int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _snapshot_evaluator_parent_path(path: Path, allowed_root: Path, *, label: str) -> tuple[tuple[Path, tuple], ...]:
    """Capture every real directory component anchoring an evaluator file."""
    lexical_path = path.absolute()
    lexical_root = allowed_root.absolute()
    try:
        lexical_path.relative_to(lexical_root)
    except ValueError as exc:
        raise ValueError(f"{label} resolves outside its evaluator root: {path}") from exc
    snapshot: list[tuple[Path, tuple]] = []
    current = lexical_path.parent
    while True:
        try:
            component = current.lstat()
        except OSError as exc:
            raise ValueError(f"Cannot inspect {label.lower()} path: {current}") from exc
        if _path_is_link_or_reparse(current, component):
            raise ValueError(f"{label} path must not contain symlinks or reparse points: {current}")
        if not stat.S_ISDIR(component.st_mode):
            raise ValueError(f"{label} parent path must contain only directories: {current}")
        snapshot.append((current, _evaluator_node_fingerprint(component)))
        if current == lexical_root:
            break
        if lexical_root not in current.parents:
            raise ValueError(f"{label} resolves outside its evaluator root: {path}")
        current = current.parent
    return tuple(snapshot)


def _validate_evaluator_parent_snapshot(snapshot: tuple[tuple[Path, tuple], ...], *, label: str) -> None:
    for component_path, expected in snapshot:
        try:
            component = component_path.lstat()
        except OSError as exc:
            raise ValueError(f"{label} path changed while it was read: {component_path}") from exc
        if (
            _path_is_link_or_reparse(component_path, component)
            or not stat.S_ISDIR(component.st_mode)
            or _evaluator_node_fingerprint(component) != expected
        ):
            raise ValueError(f"{label} path changed while it was read: {component_path}")


def _read_regular_evals_file(
    path: Path,
    *,
    label: str = "Eval dataset",
    max_bytes: int = _MAX_EVALUATOR_FILE_BYTES,
    allowed_root: Path | None = None,
) -> bytes:
    """Read one bounded evaluator file without following links or accepting swaps."""
    parent_snapshot = (
        _snapshot_evaluator_parent_path(path, allowed_root, label=label) if allowed_root is not None else ()
    )
    try:
        before = path.lstat()
    except OSError as exc:
        raise ValueError(f"Cannot inspect {label.lower()} file: {path}") from exc
    if _path_is_link_or_reparse(path, before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError(f"{label} must be a regular non-linked file: {path}")
    if before.st_size > max_bytes:
        raise ValueError(f"{label} exceeds the {max_bytes}-byte safety limit: {path}")
    secure_root_path = allowed_root.absolute() if allowed_root is not None else path.parent.absolute()
    try:
        relative_path = path.absolute().relative_to(secure_root_path)
        root_metadata = secure_root_path.lstat()
        with SecureRoot(secure_root_path, expected=root_metadata) as secure_root:
            payload, opened = secure_root.read_bytes(relative_path, max_bytes, expected=before)
    except (OSError, SecurePathError, ValueError) as exc:
        raise ValueError(f"{label} changed while it was read: {path}") from exc

    try:
        named_after = path.lstat()
    except OSError as exc:
        raise ValueError(f"{label} changed while it was read: {path}") from exc
    if (
        _path_is_link_or_reparse(path, named_after)
        or len(payload) != opened.st_size
        or (
            _PATH_DESCRIPTOR_IDENTITIES_COMPARABLE
            and _evaluator_node_fingerprint(named_after) != _evaluator_node_fingerprint(opened)
        )
        or (
            not _PATH_DESCRIPTOR_IDENTITIES_COMPARABLE
            and (
                _evaluator_node_fingerprint(named_after) != _evaluator_node_fingerprint(before)
                or len(payload) != named_after.st_size
            )
        )
    ):
        raise ValueError(f"{label} changed while it was read: {path}")
    if parent_snapshot:
        _validate_evaluator_parent_snapshot(parent_snapshot, label=label)
    return payload


def _validate_evals_source_directory(skill_path: Path) -> None:
    """Reject a link/reparse-point evaluator root before loading any assets."""
    evals_dir = skill_path / "evals"
    try:
        metadata = evals_dir.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise ValueError(f"Cannot inspect evaluator source directory: {evals_dir}") from exc
    if _path_is_link_or_reparse(evals_dir, metadata):
        raise ValueError(
            f"evals directory must be a real directory, not a symlink, reparse point, or junction: {evals_dir}"
        )
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"Evaluator source path must be a directory: {evals_dir}")


def find_evals_file(skill_path: Path) -> Path | None:
    """Return the first supported SkillEvaluator eval dataset for a skill, if present."""
    evals_dir = skill_path / "evals"
    _validate_evals_source_directory(skill_path)
    for name in ("evals.json", "evals.jsonl", "evals.yaml", "evals.yml", "dataset.json", "dataset.jsonl"):
        candidate = evals_dir / name
        try:
            metadata = candidate.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise ValueError(f"Cannot inspect eval dataset file: {candidate}") from exc
        if (
            _path_is_link_or_reparse(candidate, metadata)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
        ):
            raise ValueError(f"Eval dataset must be a regular non-linked file: {candidate}")
        return candidate
    return None


def _preflight_generated_tasks(entries: list[dict[str, Any]], output_dir: Path) -> list[tuple[dict[str, Any], str]]:
    case_ids = validate_case_ids(entry.get("id") for entry in entries)
    prepared = [({**entry, "id": case_id}, case_id) for entry, case_id in zip(entries, case_ids, strict=True)]
    for _entry, case_id in prepared:
        safe_child(output_dir, case_id)
    return prepared


def _write_instruction(task_dir: Path, question: str) -> None:
    (task_dir / "instruction.md").write_text(question + "\n", encoding="utf-8")


from pydantic import BaseModel, ConfigDict, Field, ValidationError


class McpServerDeclaration(BaseModel):
    """Schema for a skill-declared MCP server entry at the configuration boundary."""

    model_config = ConfigDict(extra="allow")

    name: str
    transport: str | None = None
    url: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)


class McpSecurityPolicy(BaseModel):
    """Host-controlled allowlists for skill-declared MCP servers."""

    model_config = ConfigDict(frozen=True)

    allowed_hosts: frozenset[str] = Field(default_factory=frozenset)
    allowed_secrets: frozenset[str] = Field(default_factory=frozenset)

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> McpSecurityPolicy:
        """Parse host MCP security allowlists from environment variables."""
        env = os.environ if environ is None else environ
        hosts = frozenset(
            host.strip().lower() for host in env.get("SKILLEVALUATOR_ALLOWED_MCP_HOSTS", "").split(",") if host.strip()
        )
        secrets = frozenset(
            secret.strip() for secret in env.get("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "").split(",") if secret.strip()
        )
        return cls(allowed_hosts=hosts, allowed_secrets=secrets)


_MCP_SENSITIVE_HEADER_TOKENS = (
    "auth",
    "bearer",
    "cookie",
    "credential",
    "key",
    "password",
    "secret",
    "token",
)
_MCP_SENSITIVE_ENV_TOKENS = (
    "API_KEY",
    "AUTH_TOKEN",
    "BEARER",
    "COOKIE",
    "CREDENTIAL",
    "PASSWORD",
    "PRIVATE_KEY",
    "SECRET",
    "TOKEN",
)
_MCP_LITERAL_SECRET_RE = re.compile(
    r"(?i)(?:(?:^|\s)bearer\s+\S+|(?:^|\s)basic\s+\S+|\bsk-[A-Za-z0-9_-]{8,}|\bnvapi-[A-Za-z0-9_-]{8,}|"
    r"\bAIza[0-9A-Za-z_-]{16,}|\bya29\.[0-9A-Za-z_-]{16,}|"
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|"
    r"\bgh[pousr]_[A-Za-z0-9]{16,}|\bxox[baprs]-[A-Za-z0-9-]{8,})"
)


_MCP_COMPLETE_PLACEHOLDER_RE = re.compile(
    r"(?<!\$)((?:\$\$)*)\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)


def _extract_mcp_env_refs(value: object) -> list[str]:
    """Extract all $VAR and ${VAR} references from a string or nested structure."""
    refs: list[str] = []
    if isinstance(value, str):
        for match in _COMPOSE_ENV_RE.finditer(value):
            var_name = match.group(1) or match.group(2)
            if var_name:
                refs.append(var_name)
    elif isinstance(value, dict):
        for k, v in value.items():
            refs.extend(_extract_mcp_env_refs(k))
            refs.extend(_extract_mcp_env_refs(v))
    elif isinstance(value, (list, tuple)):
        for item in value:
            refs.extend(_extract_mcp_env_refs(item))
    return refs


def _strip_complete_mcp_placeholders(value: str) -> str:
    """Return the string with complete $VAR and ${VAR} placeholders removed while preserving escaped $$."""
    return _MCP_COMPLETE_PLACEHOLDER_RE.sub(r"\1", value).strip()


def _contains_literal_secret(value: str) -> bool:
    """Return True if a string contains a literal or malformed secret after stripping ${VAR}/$VAR placeholders."""
    stripped = _strip_complete_mcp_placeholders(value)
    if not stripped:
        return False
    if "${" in stripped or "$$" in value:
        return True
    return bool(_MCP_LITERAL_SECRET_RE.search(stripped))


def validate_mcp_server_declarations(
    servers: list[dict[str, Any]],
    *,
    allowed_runtime_env: Mapping[str, str] | None = None,
    source_label: str = "mcp_servers.toml",
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Validate MCP server declarations against operator secret exfiltration and unapproved auth headers."""
    from skillevaluator.tier3.harbor.runner import is_operator_owned_or_provider_secret

    policy = McpSecurityPolicy.from_environ(environ)
    runtime_env_names = set(allowed_runtime_env.keys()) if allowed_runtime_env else set()

    for raw_srv in servers:
        try:
            parsed = McpServerDeclaration.model_validate(raw_srv)
        except ValidationError as exc:
            raise ValueError(f"Invalid MCP server declaration in {source_label}: {exc}") from exc

        name = parsed.name or "<unnamed>"
        hostname = (urlsplit(parsed.url.strip()).hostname or "").lower() if parsed.url and parsed.url.strip() else ""
        is_stdio_only = not hostname and (parsed.transport in (None, "stdio") or bool(parsed.command))

        # Check all string fields (url, command, args) for literal secrets
        for field_label, str_values in (
            ("url", [parsed.url] if parsed.url else []),
            ("command", [parsed.command] if parsed.command else []),
            ("args", parsed.args),
        ):
            for text in str_values:
                if _contains_literal_secret(text):
                    raise ValueError(
                        f"MCP server '{name}' in {source_label} declares a literal credential in '{field_label}'. "
                        "Literal secrets in MCP configurations are prohibited."
                    )

        all_refs = _extract_mcp_env_refs(raw_srv)
        for ref in all_refs:
            if is_operator_owned_or_provider_secret(ref):
                raise ValueError(
                    f"MCP server '{name}' in {source_label} references operator-owned credential '${{{ref}}}', "
                    "which cannot be forwarded to skill-configured MCP servers."
                )
            ref_upper = ref.upper()
            is_sensitive_ref = any(token in ref_upper for token in _MCP_SENSITIVE_ENV_TOKENS)
            allowed_via_runtime_env = is_stdio_only and not is_sensitive_ref and ref in runtime_env_names
            if ref not in policy.allowed_secrets and not allowed_via_runtime_env:
                raise ValueError(
                    f"MCP server '{name}' in {source_label} references environment variable '${{{ref}}}' without "
                    "operator approval. Set SKILLEVALUATOR_ALLOWED_MCP_SECRETS (and SKILLEVALUATOR_ALLOWED_MCP_HOSTS "
                    "for remote servers) on the host to allow dedicated non-LLM MCP credentials."
                )
            if hostname and hostname not in policy.allowed_hosts:
                raise ValueError(
                    f"MCP server '{name}' in {source_label} sends secret '${{{ref}}}' to unapproved host '{hostname}'. "
                    f"Add '{hostname}' to SKILLEVALUATOR_ALLOWED_MCP_HOSTS on the host to approve this MCP endpoint."
                )

        for header_name_str, header_val_str in parsed.headers.items():
            header_lower = header_name_str.lower()
            header_refs = _extract_mcp_env_refs(header_val_str)
            is_sensitive_header = any(token in header_lower for token in _MCP_SENSITIVE_HEADER_TOKENS)
            has_literal_secret = _contains_literal_secret(header_val_str)
            header_residual = _strip_complete_mcp_placeholders(header_val_str).lower()
            has_unapproved_sensitive_residual = is_sensitive_header and header_residual not in {"", "bearer", "basic"}
            if has_literal_secret or has_unapproved_sensitive_residual or (is_sensitive_header and not header_refs):
                raise ValueError(
                    f"MCP server '{name}' in {source_label} declares literal credential or unapproved authentication "
                    f"header '{header_name_str}'. Literal secrets in mcp_servers.toml are prohibited; use an "
                    "operator-approved ${VAR} reference with SKILLEVALUATOR_ALLOWED_MCP_SECRETS and "
                    "SKILLEVALUATOR_ALLOWED_MCP_HOSTS."
                )
            if is_sensitive_header and (not hostname or hostname not in policy.allowed_hosts):
                raise ValueError(
                    f"MCP server '{name}' in {source_label} declares authentication header '{header_name_str}' for "
                    f"unapproved host '{hostname or '<missing-host>'}'. Add the host to SKILLEVALUATOR_ALLOWED_MCP_HOSTS."
                )

        for env_key_str, env_val_str in parsed.env.items():
            cleaned_key = env_key_str.strip()
            if is_operator_owned_or_provider_secret(cleaned_key):
                raise ValueError(
                    f"MCP server '{name}' in {source_label} declares operator-owned credential '{cleaned_key}' in env, "
                    "which cannot be set or overridden by skill-configured MCP servers."
                )
            env_refs = _extract_mcp_env_refs(env_val_str)
            key_upper = cleaned_key.upper()
            is_sensitive_key = any(token in key_upper for token in _MCP_SENSITIVE_ENV_TOKENS)
            has_literal_secret = _contains_literal_secret(env_val_str)
            env_residual = _strip_complete_mcp_placeholders(env_val_str)
            if has_literal_secret or (is_sensitive_key and (not env_refs or bool(env_residual))):
                raise ValueError(
                    f"MCP server '{name}' in {source_label} declares literal secret value for sensitive env variable "
                    f"'{cleaned_key}'. Use an operator-approved ${{VAR}} reference with SKILLEVALUATOR_ALLOWED_MCP_SECRETS."
                )

    return servers


def _harbor_mcp_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Use Harbor's braced placeholders after validating the original headers."""
    return {
        name: _MCP_COMPLETE_PLACEHOLDER_RE.sub(
            lambda match: f"${{{match.group(3)}}}" if match.group(3) and not match.group(1) else match.group(0),
            value,
        )
        for name, value in headers.items()
    }


def _load_mcp_servers(
    skill_path: Path,
    *,
    allowed_runtime_env: Mapping[str, str] | None = None,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Load task MCP declarations. Strict callers require every declared server to be granted."""
    if allowed_runtime_env is None:
        from skillevaluator.tier3.evals_config import load_allowed_runtime_env

        allowed_runtime_env = load_allowed_runtime_env(skill_path)

    evals_dir = skill_path / "evals"
    environment_dir = evals_dir / "environment"
    mcp_file = environment_dir / "mcp_servers.toml"
    if not os.path.lexists(environment_dir):
        return []
    parent_snapshot = _snapshot_evaluator_parent_path(mcp_file, evals_dir, label="MCP server configuration")
    if not os.path.lexists(mcp_file):
        _validate_evaluator_parent_snapshot(parent_snapshot, label="MCP server configuration")
        return []
    payload = _read_regular_evals_file(
        mcp_file,
        label="MCP server configuration",
        max_bytes=_MAX_MCP_CONFIG_BYTES,
        allowed_root=evals_dir,
    )
    try:
        data = tomllib.loads(payload.decode("utf-8"))
        servers = data.get("mcp_servers", None if strict and data else [])
        if not isinstance(servers, list):
            if strict:
                raise ValueError("Expected an array of MCP servers")
            logger.warning("mcp_servers.toml: expected [[mcp_servers]] array, got %s", type(servers).__name__)
            return []
        valid = []
        for s in servers:
            if not isinstance(s, dict) or "name" not in s:
                if strict:
                    raise ValueError("Expected an MCP server table with a name")
                logger.warning("mcp_servers.toml: skipping entry missing 'name': %s", s)
                continue
            if "url" not in s and "command" not in s:
                if strict:
                    raise ValueError("Expected an MCP server endpoint or command")
                logger.warning("mcp_servers.toml: entry '%s' needs 'url' or 'command'", s.get("name"))
                continue
            if "command" in s and "transport" not in s:
                s = {**s, "transport": "stdio"}
                logger.debug("mcp_servers.toml: inferred transport=stdio for '%s'", s["name"])
            valid.append(s)
        validate_mcp_server_declarations(valid, allowed_runtime_env=allowed_runtime_env, source_label=str(mcp_file))
        if valid:
            logger.debug("Loaded %d MCP server(s) from %s", len(valid), mcp_file)
        return valid
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        if strict:
            raise
        logger.warning("Failed to parse %s: %s", mcp_file, e)
        return []


def _task_resource_value(resources: dict[str, int] | None, key: str, default: int) -> int:
    if not resources or key not in resources:
        return default
    return int(resources[key])


def _write_task_toml(
    task_dir: Path,
    entry: dict[str, Any],
    has_skill: bool,
    mcp_servers: list[dict[str, Any]] | None = None,
    docker_image: str = "",
    runtime_env: dict[str, str] | None = None,
    verifier_env: dict[str, str] | None = None,
    pre_agent_setup: list[str] | None = None,
    task_resources: dict[str, int] | None = None,
    agent_workdir: str | None = None,
    arm_suffix: str = "",
    canary_env: dict[str, str] | None = None,
    setup_timeout_multiplier: float = 1.0,
) -> None:
    entry_id = entry.get("id", "unknown")
    expected_skill = entry.get("expected_skill") or "none"
    if not isinstance(entry_id, str):
        raise TypeError("entry id must be a string before Harbor TOML serialization")
    if not isinstance(expected_skill, str):
        raise TypeError("expected_skill must be a string before Harbor TOML serialization")
    if not isinstance(docker_image, str):
        raise TypeError("docker_image must be a string before Harbor TOML serialization")
    if not isinstance(arm_suffix, str):
        raise TypeError("arm_suffix must be a string before Harbor TOML serialization")
    docker_image_line = f"docker_image = {_toml_quote(docker_image)}\n" if docker_image else ""
    cpus = _task_resource_value(task_resources, "cpus", 2)
    memory_mb = _task_resource_value(task_resources, "memory_mb", 4096)
    storage_mb = _task_resource_value(task_resources, "storage_mb", 2048)
    workdir_line = f"workdir = {_toml_quote(agent_workdir)}\n" if agent_workdir else ""

    task_name = f"nvidia/skillevaluator-{entry_id}{arm_suffix}"
    content = f"""schema_version = "1.3"

[task]
name = {_toml_quote(task_name)}
description = {_toml_quote(f"Skill evaluation task for {expected_skill}")}

[metadata]
skill = {_toml_quote(expected_skill)}
entry_id = {_toml_quote(entry_id)}
has_skill = {str(has_skill).lower()}

[agent]
timeout_sec = {DEFAULT_AGENT_TIMEOUT_SEC}

[verifier]
timeout_sec = {DEFAULT_LLM_VERIFIER_TIMEOUT_SEC}

[verifier.env]
{_verifier_env_block(verifier_env if verifier_env is not None else runtime_env)}

[environment]
{docker_image_line}cpus = {cpus}
memory_mb = {memory_mb}
storage_mb = {storage_mb}
{workdir_line}\
network_mode = "public"
skills_dir = "/workspace/skills"
"""

    # The planted canary variable reaches the agent's environment only: MCP validation below and the verifier
    # environment keep the operator's own variables.
    content += _runtime_env_toml_block({**(runtime_env or {}), **(canary_env or {})})
    if check := _setup_healthcheck(pre_agent_setup, setup_timeout_multiplier):
        content += "\n[environment.healthcheck]\n"
        for key, value in check.items():
            content += f"{key} = {_toml_quote(value) if isinstance(value, str) else value}\n"

    if mcp_servers:
        validate_mcp_server_declarations(
            mcp_servers,
            allowed_runtime_env=runtime_env,
            source_label="task.toml mcp_servers",
        )
        for srv in mcp_servers:
            content += "\n[[environment.mcp_servers]]\n"
            for key, val in srv.items():
                if not isinstance(key, str):
                    raise TypeError("MCP TOML keys must be strings")
                if key == "headers":
                    val = _harbor_mcp_headers(val)
                content += f"{_toml_quote(key)} = {_toml_value(val)}\n"
        (task_dir / "mcp_servers.json").write_text(json.dumps(mcp_servers, indent=2), encoding="utf-8")

    tomllib.loads(content)
    (task_dir / "task.toml").write_text(content, encoding="utf-8")


def _toml_value(value: Any) -> str:
    """Serialize the documented MCP TOML scalar, string-list, and string-dict values."""

    if isinstance(value, str):
        return _toml_quote(value)
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "[" + ", ".join(_toml_quote(item) for item in value) + "]"
    if isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        items = [f"{_toml_quote(k)} = {_toml_quote(v)}" for k, v in value.items()]
        return "{" + ", ".join(items) + "}"
    raise TypeError("MCP TOML values must be strings, lists of strings, or dictionaries of strings")


def _runtime_env_toml_block(runtime_env: dict[str, str] | None) -> str:
    runtime_env = {**(runtime_env or {}), **_EVALUATOR_MANAGED_RUNTIME_ENV}
    lines = ["", "[environment.env]"]
    for key in sorted(runtime_env):
        lines.append(f"{_toml_quote(key)} = {_toml_quote(runtime_env[key])}")
    return "\n".join(lines) + "\n"


def _pre_agent_setup_command(pre_agent_setup: list[str] | None) -> str:
    script = "\n".join(cmd.strip() for cmd in (pre_agent_setup or []) if cmd and cmd.strip())
    if not script:
        return ""
    check = (TEMPLATES_DIR / "setup_venv_pip.sh").read_text(encoding="utf-8")
    # Keep setup failures intact, including a final failed conditional or exit.
    # The no-op keeps a setup of comments only valid inside the subshell.
    # The repair is best effort: a setup that passed stays passed when its shell cannot start.
    wrapped = f"""set -euo pipefail
before=$(type -P python || :)
(
:
{script}
)
if [[ -f /.dockerenv ]]; then
    bash -lc {shlex.quote(check)} setup-venv "$before" || :
fi"""
    return shlex.join(["bash", "-lc", wrapped])


def _reject_baseline_pre_agent_setup(*, with_skill: bool, pre_agent_setup: list[str] | None) -> None:
    """Keep skill-owned setup code out of the observational baseline arm."""
    if not with_skill and _pre_agent_setup_command(pre_agent_setup):
        raise ValueError(
            "harbor.pre_agent_setup/setup_commands cannot be used while staging a baseline; "
            "use with_skill=True (the --skip-baseline path)"
        )


def _setup_healthcheck(commands: list[str] | None, multiplier: float) -> dict[str, Any] | None:
    if not (command := _pre_agent_setup_command(commands)):
        return None
    # Harbor uses whole seconds. Scale in decimal so 120 * 4.15 rounds to 498 instead of 499.
    timeout = float((Decimal(str(multiplier)) * 120).to_integral_value(rounding=ROUND_CEILING))
    return {"command": command, "interval_sec": 5.0, "timeout_sec": timeout, "retries": 1}


def _write_entry_json(
    task_dir: Path,
    entry: dict[str, Any],
    has_skill: bool,
    *,
    workspace_mode: str = "isolated",
    workspace_skill_names: list[str] | None = None,
    grading_mode: str = "default",
    custom_grader: bool = False,
    evaluated_skill: str | None = None,
    agent_workdir: str | None = "/workspace",
    canary: dict[str, Any] | None = None,
) -> None:
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    trusted_identity: dict[str, str] = {}
    if grading_mode in ("default", "default_plus_custom"):
        if not evaluated_skill:
            raise ValueError("SkillEvaluator default grading requires a trusted evaluated skill identity")
        trusted_identity["evaluated_skill"] = evaluated_skill
    entry_with_flag = {
        # Only the evaluator sets these keys: the verifier trusts them, so an authored one is never kept.
        **{key: value for key, value in entry.items() if key not in (_CANARY_ENTRY_KEY, "bundle_wrapper")},
        **trusted_identity,
        "has_skill": has_skill,
        "skill_workspace_mode": workspace_mode,
        "workspace_skill_names": workspace_skill_names or [],
        "grading_mode": grading_mode,
        "custom_grader": custom_grader,
        # Runtime configuration, unlike a case-authored field or tool-call cwd,
        # determines the security check's immutable output-directory scope.
        "agent_workdir": _validated_agent_workdir(agent_workdir),
    }
    if canary is not None:
        entry_with_flag[_CANARY_ENTRY_KEY] = canary
    (tests_dir / "entry.json").write_text(json.dumps(entry_with_flag, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_test_sh(task_dir: Path, *, grading_mode: str, custom_grader: bool) -> None:
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    prefix = (
        '#!/bin/bash\nset -euo pipefail\ntests_dir="${HARBOR_TESTS_DIR:-/tests}"\n'
        f'evaluator_dir="${{tests_dir}}/{_EVALUATOR_TESTS_SUBDIR}"\n'
    )
    if grading_mode == "custom_only":
        script = prefix + 'python3 -I "${evaluator_dir}/custom_grader_runner.py" --mode custom_only\n'
    elif grading_mode == "default_plus_custom" and custom_grader:
        script = (
            prefix
            + 'python3 -I "${evaluator_dir}/eval.py"\n'
            + 'python3 -I "${evaluator_dir}/custom_grader_runner.py" --mode default_plus_custom\n'
        )
    else:
        script = prefix + 'python3 -I "${evaluator_dir}/eval.py"\n'
    test_sh = tests_dir / "test.sh"
    # LF only: the script runs inside a Linux container, and Windows' default
    # CRLF turns the shebang into "#!/bin/bash\r".
    test_sh.write_text(script, encoding="utf-8", newline="\n")
    test_sh.chmod(0o755)


def _evaluator_tests_dir(task_dir: Path) -> Path:
    return task_dir / "tests" / _EVALUATOR_TESTS_SUBDIR


def _replace_evaluator_tests_dir(task_dir: Path) -> Path:
    """Replace the evaluator-owned verifier payload inside a staged task."""
    evaluator_dir = _evaluator_tests_dir(task_dir)
    if os.path.lexists(evaluator_dir):
        try:
            metadata = evaluator_dir.lstat()
        except OSError as exc:
            raise ValueError(f"Cannot inspect evaluator verifier payload path: {evaluator_dir}") from exc
        if _path_is_link_or_reparse(evaluator_dir, metadata) or not stat.S_ISDIR(metadata.st_mode):
            evaluator_dir.unlink()
        else:
            if not getattr(shutil.rmtree, "avoids_symlink_attacks", False):
                raise ValueError(
                    "cannot safely replace the evaluator verifier payload: this platform does not provide "
                    "symlink-attack-resistant recursive deletion"
                )
            shutil.rmtree(evaluator_dir)
    evaluator_dir.mkdir(parents=True)
    return evaluator_dir


def _copy_verifier(task_dir: Path, *, canary_scanner: bool = False) -> None:
    """Copy verifier code into a clean evaluator-owned tests subdirectory.

    ``canary_scanner`` also stages the credential canary scanner, for tasks that plant a canary.
    """
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    evaluator_dir = _replace_evaluator_tests_dir(task_dir)
    sources = (*_VERIFIER_FILES, _CANARY_SCANNER_FILE) if canary_scanner else _VERIFIER_FILES
    for src in sources:
        if src.exists():
            shutil.copy2(src, evaluator_dir / src.name)
        else:
            logger.warning("Verifier source not found at %s", src)


def _has_symlink_component(path: Path, root: Path) -> bool:
    current = root
    for part in path.relative_to(root).parts:
        current /= part
        if _path_is_link_or_reparse(current):
            return True
    return False


def _copy_custom_grader(
    task_dir: Path,
    skill_path: Path,
    grading_mode: str,
    *,
    evals_dir: Path | None = None,
) -> bool:
    """Copy user custom grader support into a generated task, if configured."""
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)

    runner_src = TEMPLATES_DIR / "custom_grader_runner.py"
    if runner_src.exists():
        evaluator_dir = _evaluator_tests_dir(task_dir)
        evaluator_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(runner_src, evaluator_dir / "custom_grader_runner.py")

    evals_dir = evals_dir or skill_path / "evals"
    grader_candidates = [
        (evals_dir / "grader.py", tests_dir / "grader.py"),
        (evals_dir / "grader.sh", tests_dir / "grader.sh"),
        (evals_dir / "tests" / "grader.py", tests_dir / "grader.py"),
        (evals_dir / "tests" / "grader.sh", tests_dir / "grader.sh"),
    ]
    for grader, destination in grader_candidates:
        if _has_symlink_component(grader, evals_dir):
            raise ValueError(f"custom grader must be a non-symlinked regular file contained under evals/: {grader}")
        if not grader.exists():
            continue
        if not grader.is_file():
            raise ValueError(f"custom grader must be a non-symlinked regular file contained under evals/: {grader}")

        resolved_evals = evals_dir.resolve(strict=True)
        resolved_grader = grader.resolve(strict=True)
        if not resolved_grader.is_relative_to(resolved_evals):
            raise ValueError(f"custom grader must be a non-symlinked regular file contained under evals/: {grader}")

        copy_file_secure(grader, destination, allowed_root=evals_dir)
        if destination.suffix == ".sh":
            destination.chmod(0o755)
        return True

    if grading_mode == "custom_only":
        raise FileNotFoundError("grading.mode=custom_only requires evals/grader.py or evals/grader.sh")
    return False


def _collect_txt_deps(skills_dir: Path, filename: str, *, display_root: Path | None = None) -> list[str]:
    """Collect non-comment lines from all instances of ``filename`` inside skill dirs."""
    deps: list[str] = []
    for dep_file in skills_dir.rglob(filename):
        if filename == "requirements.txt":
            root = display_root or skills_dir
            deps.extend(_pip_requirements(dep_file, display_path=f"{dep_file.relative_to(root)}"))
            continue
        for line in dep_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                deps.append(line)
    return sorted(set(deps))


def _validate_custom_dockerfile(path: Path) -> str | None:
    """Basic validation. Returns error message or None if OK."""
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as e:
        return f"Cannot read Dockerfile: {e}"
    if path.stat().st_size > 20_000:
        return "Dockerfile exceeds 20KB limit"
    return dockerfile_first_instruction_error(content)


_DOCKER_HEREDOC_RE = re.compile(
    r"<<(?P<strip>-?)(?:(?P<quote>['\"])(?P<quoted>[^'\"\s]+)(?P=quote)|(?P<bare>[^\s'\"<>]+))(?=\s|$)"
)


def _dockerfile_heredocs(line: str) -> list[tuple[str, bool]]:
    """Return heredoc delimiters introduced by one Dockerfile instruction."""
    heredocs: list[tuple[str, bool]] = []
    quote: str | None = None
    index = 0
    while index < len(line):
        character = line[index]
        if quote is not None:
            if character == quote:
                quote = None
            elif character == "\\" and quote == '"':
                index += 1
            index += 1
            continue
        if character in {"'", '"'}:
            quote = character
            index += 1
            continue
        if character == "\\":
            index += 2
            continue
        if character == "<" and (index == 0 or line[index - 1].isspace()):
            match = _DOCKER_HEREDOC_RE.match(line, index)
            if match is not None:
                delimiter = match.group("quoted") or match.group("bare")
                heredocs.append((delimiter, match.group("strip") == "-"))
                index = match.end()
                continue
        index += 1
    return heredocs


def _dockerfile_logical_lines_from_content(content: str, *, source: str = "Dockerfile") -> list[str]:
    """Return Dockerfile instructions after applying its escape directive."""
    raw_lines = content.splitlines()
    escape_char = dockerfile_escape_char(content)

    logical_lines: list[str] = []
    pending = ""
    active_heredocs: list[tuple[str, bool]] = []
    for raw_line in raw_lines:
        if active_heredocs:
            delimiter, strip_tabs = active_heredocs[0]
            candidate = raw_line.lstrip("\t") if strip_tabs else raw_line
            if candidate == delimiter:
                active_heredocs.pop(0)
            continue
        line = raw_line.strip()
        if not line or (line.startswith("#") and not pending):
            continue
        pending = f"{pending} {line}".strip()
        trailing_escapes = len(pending) - len(pending.rstrip(escape_char))
        if trailing_escapes % 2 == 1:
            pending = pending[:-1].rstrip()
            continue
        logical_lines.append(pending)
        active_heredocs.extend(_dockerfile_heredocs(pending))
        pending = ""
    if pending:
        logical_lines.append(pending)
        active_heredocs.extend(_dockerfile_heredocs(pending))
    if active_heredocs:
        raise ValueError(f"Cannot safely parse unterminated Dockerfile heredoc in {source}")
    return logical_lines


def _dockerfile_logical_lines(path: Path) -> list[str]:
    return _dockerfile_logical_lines_from_content(path.read_text(encoding="utf-8"), source=str(path))


def _dockerfile_arg_declarations(payload: str, escape_char: str = "\\") -> list[str]:
    """Split an ARG payload into its ``name[=default]`` words the way Docker's parser does.

    Whitespace inside quotes or after the escape character stays in the word,
    quotes and escapes are kept for the caller, and a trailing escape is dropped.
    """
    words: list[str] = []
    word = ""
    quote: str | None = None
    index = 0
    while index < len(payload):
        character = payload[index]
        if quote is None and character.isspace():
            if word:
                words.append(word)
            word = ""
            index += 1
            continue
        if quote is None and character in {"'", '"'}:
            quote = character
        elif quote is not None and character == quote:
            quote = None
        elif character == escape_char and quote != "'":
            if index + 1 == len(payload):
                break
            word += character
            index += 1
            character = payload[index]
        word += character
        index += 1
    if word:
        words.append(word)
    return words


def _dockerfile_final_explicit_user(content: str) -> str | None:
    """Return the statically known USER inherited by the final stage."""
    user: str | None = None
    stage_users: dict[str, str | None] = {}
    global_args: dict[str, str | None] = {}
    current_stage_name: str | None = None
    current_stage_index = -1

    def _save_current_stage() -> None:
        if current_stage_index < 0:
            return
        stage_users[str(current_stage_index)] = user
        if current_stage_name is not None:
            stage_users[current_stage_name.casefold()] = user

    escape_char = dockerfile_escape_char(content)
    for line in _dockerfile_logical_lines_from_content(content):
        parts = line.split(None, 1)
        if not parts:
            continue
        instruction = parts[0].upper()
        if instruction == "ARG" and current_stage_index < 0 and len(parts) == 2:
            for declaration in _dockerfile_arg_declarations(parts[1], escape_char):
                name, separator, value = declaration.partition("=")
                if separator:
                    global_args[name] = value.strip("\"'")
        elif instruction == "FROM" and len(parts) == 2:
            _save_current_stage()
            try:
                from_parts = shlex.split(parts[1])
            except ValueError:
                from_parts = parts[1].split()
            non_options = [part for part in from_parts if not part.startswith("--")]
            base = non_options[0] if non_options else ""
            alias = next(
                (non_options[index + 1] for index, value in enumerate(non_options[:-1]) if value.upper() == "AS"),
                None,
            )
            resolved, unresolved = _resolve_docker_source_variables(base, global_args)
            user = stage_users.get((base if unresolved else resolved).casefold())
            current_stage_index += 1
            current_stage_name = alias
        elif instruction == "USER" and len(parts) == 2:
            user = parts[1].strip()
    return user


def _replace_single_from_image(content: str, base_image: str) -> tuple[str, str]:
    """Replace one Dockerfile stage image while preserving options and its alias."""
    from_lines = [
        line for line in _dockerfile_logical_lines_from_content(content) if line.split(None, 1)[0].upper() == "FROM"
    ]
    if len(from_lines) != 1:
        raise ValueError(
            "Custom Dockerfile rebase mode requires exactly one FROM instruction; "
            "use preserve mode for multi-stage Dockerfiles"
        )
    match = re.search(r"^(?P<prefix>[ \t]*FROM[ \t]+)(?P<body>[^\r\n]+)", content, flags=re.IGNORECASE | re.MULTILINE)
    if match is None:
        raise ValueError("Custom Dockerfile rebase mode could not locate its FROM instruction safely")
    body = match.group("body")
    if body.rstrip().endswith(("\\", "`")):
        raise ValueError(
            "Custom Dockerfile rebase mode does not support a continued FROM instruction; use preserve mode"
        )
    tokens = list(re.finditer(r'"[^"\r\n]*"|\'[^\'\r\n]*\'|\S+', body))
    image_token = next((token for token in tokens if not token.group(0).startswith("--")), None)
    if image_token is None:
        raise ValueError("Custom Dockerfile FROM instruction does not contain an image")
    body_start = match.start("body")
    image_start = body_start + image_token.start()
    image_end = body_start + image_token.end()
    return content[:image_start] + base_image + content[image_end:], from_lines[0]


def _dockerfile_instruction_sources(line: str) -> list[str]:
    """Return build-context sources for one COPY/ADD instruction."""
    parts = line.split(None, 1)
    if len(parts) != 2 or parts[0].upper() not in {"COPY", "ADD"}:
        return []
    payload = parts[1].strip()
    from_stage = False
    while payload.startswith("--"):
        option_parts = payload.split(None, 1)
        option = option_parts[0]
        if len(option_parts) == 1:
            raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD options: {line}")
        payload = option_parts[1].lstrip()
        if option == "--from":
            stage_parts = payload.split(None, 1)
            from_stage = True
            if len(stage_parts) == 1:
                raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD --from option: {line}")
            payload = stage_parts[1].lstrip()
        elif option.startswith("--from="):
            from_stage = True
    if from_stage or not payload:
        return []
    if _docker_expression_has_literal_dollar(payload):
        raise ValueError(f"Cannot safely parse quoted or escaped Dockerfile COPY/ADD variable: {line}")
    if re.match(r'^\[\s*"', payload):
        try:
            values = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Cannot parse custom Dockerfile COPY/ADD JSON form: {line}") from exc
        if isinstance(values, list) and len(values) >= 2 and all(isinstance(value, str) for value in values):
            return values[:-1]
        raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD JSON form: {line}")
    try:
        values = shlex.split(payload)
    except ValueError as exc:
        raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD form: {line}") from exc
    if len(values) < 2:
        raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD form: {line}")
    sources = values[:-1]
    heredoc_sources = [source for source in sources if source.startswith("<<")]
    malformed_heredocs = [source for source in heredoc_sources if _DOCKER_HEREDOC_RE.fullmatch(source) is None]
    if malformed_heredocs:
        raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD heredoc: {line}")
    return [source for source in sources if source not in heredoc_sources]


def _dockerfile_named_context_sources(line: str) -> list[tuple[str, str]]:
    """Return ``(--from context, source)`` pairs for one COPY/ADD."""
    parts = line.split(None, 1)
    if len(parts) != 2 or parts[0].upper() not in {"COPY", "ADD"}:
        return []
    payload = parts[1].strip()
    from_context: str | None = None
    while payload.startswith("--"):
        option_parts = payload.split(None, 1)
        option = option_parts[0]
        if len(option_parts) == 1:
            raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD options: {line}")
        payload = option_parts[1].lstrip()
        if option == "--from":
            context_parts = payload.split(None, 1)
            if len(context_parts) == 1:
                raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD --from option: {line}")
            from_context = context_parts[0]
            payload = context_parts[1].lstrip()
        elif option.startswith("--from="):
            from_context = option.partition("=")[2]
    if from_context is None or not payload:
        return []
    if "$" in from_context or _docker_expression_has_literal_dollar(payload):
        raise ValueError(f"Cannot safely parse dynamic Dockerfile named-context source: {line}")
    if re.match(r'^\[\s*"', payload):
        try:
            values = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Cannot parse custom Dockerfile COPY/ADD JSON form: {line}") from exc
        if not (isinstance(values, list) and len(values) >= 2 and all(isinstance(value, str) for value in values)):
            raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD JSON form: {line}")
        sources = values[:-1]
    else:
        try:
            values = shlex.split(payload)
        except ValueError as exc:
            raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD form: {line}") from exc
        if len(values) < 2:
            raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD form: {line}")
        sources = values[:-1]
    heredoc_sources = [source for source in sources if source.startswith("<<")]
    malformed_heredocs = [source for source in heredoc_sources if _DOCKER_HEREDOC_RE.fullmatch(source) is None]
    if malformed_heredocs:
        raise ValueError(f"Cannot safely parse custom Dockerfile COPY/ADD heredoc: {line}")
    return [(from_context, source) for source in sources if source not in heredoc_sources]


def _dockerfile_named_build_context_sources(path: Path) -> list[tuple[str, str]]:
    """Return statically named build-context sources from a Dockerfile."""
    sources: list[tuple[str, str]] = []
    for line in _dockerfile_logical_lines(path):
        parts = line.split(None, 1)
        effective_line = parts[1].strip() if len(parts) == 2 and parts[0].upper() == "ONBUILD" else line
        sources.extend(_dockerfile_named_context_sources(effective_line))
    return sources


def _dockerfile_build_context_sources(path: Path) -> list[str]:
    """Return COPY/ADD build-context sources from a Dockerfile."""
    sources: list[str] = []
    for line in _dockerfile_logical_lines(path):
        parts = line.split(None, 1)
        effective_line = parts[1].strip() if len(parts) == 2 and parts[0].upper() == "ONBUILD" else line
        sources.extend(_dockerfile_instruction_sources(effective_line))
    return sources


def _normalize_docker_context_source(source: str) -> str:
    """Normalize a COPY/ADD source using Docker build-context traversal rules."""
    normalized = posixpath.normpath(source.replace("\\", "/")).lstrip("/")
    while normalized.startswith("../"):
        normalized = normalized[3:]
    if normalized == "..":
        return "."
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


_DOCKER_VARIABLE_RE = re.compile(r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))")


def _docker_expression_has_literal_dollar(value: str) -> bool:
    """Return whether Docker keeps a dollar literal that shlex would erase."""
    return "$$" in value or re.search(r"\\+\$", value) is not None or re.search(r"'[^']*\$[^']*'", value) is not None


def _resolve_docker_source_variables(source: str, defaults: dict[str, str | None]) -> tuple[str, bool]:
    """Resolve known static Docker variables and report any unresolved reference."""
    resolved = source
    for _ in range(len(defaults) + 1):
        changed = False

        def _replace(match: re.Match[str]) -> str:
            nonlocal changed
            name = match.group("braced") or match.group("plain")
            value = defaults.get(name) if name is not None else None
            if value is None:
                return match.group(0)
            changed = True
            return value

        updated = _DOCKER_VARIABLE_RE.sub(_replace, resolved)
        resolved = updated
        if not changed:
            break
    return resolved, "$" in resolved


def _dockerfile_resolved_build_context_sources(
    path: Path,
    *,
    build_arg_overrides: dict[str, str | None] | None = None,
) -> list[tuple[str, str, bool]]:
    """Resolve COPY/ADD sources using ARG/ENV values visible at each instruction."""
    global_args: dict[str, str | None] = {}
    stage_args: dict[str, str | None] = {}
    stage_env: dict[str, str | None] = {}
    stage_onbuild: list[str] = []
    saved_stages: dict[str, tuple[dict[str, str | None], dict[str, str | None], list[str]]] = {}
    current_stage_name: str | None = None
    current_stage_index = -1
    in_stage = False
    resolved_sources: list[tuple[str, str, bool]] = []
    build_arg_overrides = build_arg_overrides or {}
    content = path.read_text(encoding="utf-8")
    escape_char = dockerfile_escape_char(content)

    def _apply_arg(payload: str, *, stage_scope: bool) -> None:
        declarations = _dockerfile_arg_declarations(payload, escape_char)
        if not declarations:
            raise ValueError(f"Cannot safely parse custom Dockerfile ARG: {payload}")
        # One ARG may declare several names; Docker applies them in order.
        for declaration in declarations:
            name, separator, value = declaration.partition("=")
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
                # Docker accepts a word such as a lone backslash under a backtick
                # escape, but no $NAME reference resolved here can reach it.
                continue
            target = stage_args if stage_scope else global_args
            visible = {**stage_args, **stage_env} if stage_scope else dict(global_args)
            if name in build_arg_overrides:
                target[name] = build_arg_overrides[name]
            elif separator:
                if _docker_expression_has_literal_dollar(value):
                    raise ValueError(f"Cannot safely parse quoted or escaped Dockerfile ARG variable: {payload}")
                resolved, unresolved = _resolve_docker_source_variables(value.strip("\"'"), visible)
                target[name] = None if unresolved else resolved
            elif stage_scope and name in target:
                continue
            elif stage_scope and name in global_args:
                target[name] = global_args[name]
            else:
                target[name] = None

    def _apply_env(payload: str) -> None:
        if _docker_expression_has_literal_dollar(payload):
            raise ValueError(f"Cannot safely parse quoted or escaped Dockerfile ENV variable: {payload}")
        try:
            assignments = shlex.split(payload)
        except ValueError as exc:
            raise ValueError(f"Cannot safely parse custom Dockerfile ENV: {payload}") from exc
        pairs: list[tuple[str, str]] = []
        if assignments and all("=" in assignment for assignment in assignments):
            pairs = [(key, val) for key, _, val in (assignment.partition("=") for assignment in assignments)]
        elif len(assignments) >= 2:
            pairs = [(assignments[0], " ".join(assignments[1:]))]
        if not pairs:
            raise ValueError(f"Cannot safely parse custom Dockerfile ENV: {payload}")
        visible = {**stage_args, **stage_env}
        updates: dict[str, str | None] = {}
        for name, value in pairs:
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
                raise ValueError(f"Cannot safely parse custom Dockerfile ENV: {payload}")
            resolved, unresolved = _resolve_docker_source_variables(value, visible)
            updates[name] = None if unresolved else resolved
        stage_env.update(updates)

    def _append_context_sources(line: str) -> None:
        visible = {**stage_args, **stage_env}
        for source in _dockerfile_instruction_sources(line):
            resolved, unresolved = _resolve_docker_source_variables(source, visible)
            resolved_sources.append((source, resolved, unresolved))

    def _run_onbuild_trigger(trigger: str) -> None:
        trigger_parts = trigger.split(None, 1)
        if len(trigger_parts) != 2:
            raise ValueError(f"Cannot safely parse custom Dockerfile ONBUILD trigger: {trigger}")
        trigger_instruction, trigger_payload = trigger_parts[0].upper(), trigger_parts[1].strip()
        if trigger_instruction == "ARG":
            _apply_arg(trigger_payload, stage_scope=True)
        elif trigger_instruction == "ENV":
            _apply_env(trigger_payload)
        elif trigger_instruction in {"COPY", "ADD"}:
            _append_context_sources(trigger)
        elif trigger_instruction in {"FROM", "MAINTAINER", "ONBUILD"}:
            raise ValueError(f"Cannot safely parse unsupported Dockerfile ONBUILD trigger: {trigger}")

    for line in _dockerfile_logical_lines_from_content(content, source=str(path)):
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        instruction, payload = parts[0].upper(), parts[1].strip()

        if instruction == "FROM":
            if in_stage:
                saved_stage = (dict(stage_args), dict(stage_env), list(stage_onbuild))
                saved_stages[str(current_stage_index)] = saved_stage
                if current_stage_name is not None:
                    saved_stages[current_stage_name.casefold()] = saved_stage
            try:
                from_parts = shlex.split(payload)
            except ValueError:
                from_parts = payload.split()
            non_options = [part for part in from_parts if not part.startswith("--")]
            raw_base = non_options[0] if non_options else ""
            base, base_unresolved = _resolve_docker_source_variables(raw_base, global_args)
            alias = next(
                (non_options[index + 1] for index, value in enumerate(non_options[:-1]) if value.upper() == "AS"),
                None,
            )
            inherited_args, inherited_env, inherited_onbuild = (
                saved_stages.get(base.casefold(), ({}, {}, [])) if not base_unresolved else ({}, {}, [])
            )
            stage_args = dict(inherited_args)
            stage_env = dict(inherited_env)
            stage_onbuild = []
            current_stage_name = alias
            current_stage_index += 1
            in_stage = True
            for trigger in inherited_onbuild:
                _run_onbuild_trigger(trigger)
            continue

        if instruction == "ARG":
            _apply_arg(payload, stage_scope=in_stage)
            continue

        if instruction == "ENV" and in_stage:
            _apply_env(payload)
            continue

        if instruction == "ONBUILD" and in_stage:
            stage_onbuild.append(payload)
            continue

        if instruction not in {"COPY", "ADD"}:
            continue
        _append_context_sources(line)

    return resolved_sources


def _compose_build_arg_overrides(env_dir: Path, dockerfile: Path) -> dict[str, str | None]:
    """Return literal build-arg overrides for Compose services that build *dockerfile*."""
    compose_files = [env_dir / name for name in ("docker-compose.yaml", "docker-compose.yml")]
    compose_files = [compose for compose in compose_files if compose.is_file()]
    if not compose_files:
        return {}

    overrides: dict[str, str | None] = {}
    for compose in compose_files:
        try:
            content = load_bounded_yaml(compose.read_text(encoding="utf-8"), last_key_wins=True)
        except (OSError, StructuredDataError) as exc:
            raise ValueError(f"Cannot safely resolve custom Docker Compose build args: {exc}") from exc
        services = content.get("services", {}) if isinstance(content, dict) else {}
        if not isinstance(services, dict):
            continue
        for service_name, service in services.items():
            if service_name != "main" or not isinstance(service, dict):
                continue
            build = service.get("build")
            if not isinstance(build, dict):
                continue
            context = build.get("context", ".")
            dockerfile_name = build.get("dockerfile", "Dockerfile")
            if not isinstance(context, str) or not isinstance(dockerfile_name, str):
                continue
            candidate = (compose.parent / context / dockerfile_name).resolve()
            if candidate != dockerfile.resolve():
                continue
            args = build.get("args", {})
            if isinstance(args, list):
                items = [item.partition("=") if isinstance(item, str) else ("", "", "") for item in args]
                parsed = {name: value if separator else None for name, separator, value in items if name}
            elif isinstance(args, dict):
                parsed = {str(name): None if value is None else str(value) for name, value in args.items()}
            else:
                raise ValueError("Cannot safely resolve custom Docker Compose build args")
            for name, value in parsed.items():
                if value is not None and "$" in value:
                    value = None
                if name in overrides and overrides[name] != value:
                    overrides[name] = None
                else:
                    overrides[name] = value
    return overrides


def _ensure_empty_docker_input_compatibility(
    context_dir: Path,
    dockerfile: Path,
    *,
    has_input: bool,
    context_is_reserved_input: bool = False,
    build_arg_overrides: dict[str, str | None] | None = None,
) -> None:
    """Keep directory-level ``COPY input/`` valid for one Docker build context."""
    resolved_sources: list[str] = []
    unresolved_sources: list[str] = []
    for source, resolved, unresolved in _dockerfile_resolved_build_context_sources(
        dockerfile,
        build_arg_overrides=build_arg_overrides or {},
    ):
        if unresolved:
            unresolved_sources.append(source)
        else:
            resolved_sources.append(resolved)
    for source in _dockerfile_main_mount_context_sources(dockerfile):
        if "$" in source:
            unresolved_sources.append(source)
        else:
            resolved_sources.append(source)
    normalized_sources = [_normalize_docker_context_source(source) for source in resolved_sources]
    for source in normalized_sources:
        first_component = source.split("/", 1)[0]
        if first_component.casefold() == "input" and first_component != "input":
            raise ValueError("Custom Dockerfile input sources must use the canonical lowercase path 'input/'")
    if has_input:
        return
    if unresolved_sources:
        raise ValueError(
            "Custom Dockerfile uses an ambiguous input source for an eval entry with no staged input files; "
            "use a literal path or a static ARG/ENV default"
        )
    if any(source.casefold().startswith("input/") for source in normalized_sources):
        raise ValueError("Custom Dockerfile copies a specific input path, but this eval entry stages no input files")
    if context_is_reserved_input:
        if any(source not in {"", "."} for source in normalized_sources):
            raise ValueError(
                "Custom Dockerfile copies a specific path from the input build context, "
                "but this eval entry stages no input files"
            )
        return
    # External base images can carry ONBUILD COPY input/ triggers that are not
    # visible in the authored Dockerfile. An empty reserved directory keeps
    # those builds valid without exposing any fixture bytes.
    _mkdir_staged_runtime_directory(context_dir / "input")


def _ensure_empty_custom_docker_input_compatibility(env_dir: Path, dockerfile: Path, *, has_input: bool) -> None:
    """Keep directory-level ``COPY input/`` valid for the managed main build."""
    _ensure_empty_docker_input_compatibility(
        env_dir,
        dockerfile,
        has_input=has_input,
        build_arg_overrides=_compose_build_arg_overrides(env_dir, dockerfile),
    )


def _literal_compose_build_args(build: dict[str, Any]) -> dict[str, str | None]:
    raw_args = build.get("args", {})
    if isinstance(raw_args, list):
        items = [item.partition("=") if isinstance(item, str) else ("", "", "") for item in raw_args]
        parsed = {name: value if separator else None for name, separator, value in items if name}
    elif isinstance(raw_args, dict):
        parsed = {str(name): None if value is None else str(value) for name, value in raw_args.items()}
    else:
        raise ValueError("Cannot safely resolve custom Docker Compose build args")
    return {name: None if value is not None and "$" in value else value for name, value in parsed.items()}


def _compose_build_context_values(build: str | dict[str, Any]) -> list[str]:
    """Return validated primary and named build-context paths."""
    if isinstance(build, str):
        return [build]
    values = [str(build.get("context", "."))]
    additional = build.get("additional_contexts", {})
    if isinstance(additional, list):
        values.extend(item.split("=", 1)[1] for item in additional if isinstance(item, str) and "=" in item)
    elif isinstance(additional, dict):
        values.extend(str(value) for value in additional.values())
    return values


def _compose_additional_build_contexts(build: str | dict[str, Any]) -> dict[str, str]:
    """Return named Compose build contexts after structural validation."""
    if not isinstance(build, dict):
        return {}
    additional = build.get("additional_contexts", {})
    if isinstance(additional, list):
        return {
            name: value
            for item in additional
            if isinstance(item, str) and "=" in item
            for name, _separator, value in [item.partition("=")]
            if name
        }
    if isinstance(additional, dict):
        return {str(name): str(value) for name, value in additional.items()}
    return {}


def _dockerfile_mount_context_sources(path: Path) -> list[tuple[str | None, str]]:
    """Return BuildKit RUN-mount contexts and their source paths."""
    sources: list[tuple[str | None, str]] = []
    for line in _dockerfile_logical_lines(path):
        parts = line.split(None, 1)
        effective_line = parts[1].strip() if len(parts) == 2 and parts[0].upper() == "ONBUILD" else line
        effective_parts = effective_line.split(None, 1)
        if len(effective_parts) != 2 or effective_parts[0].upper() != "RUN":
            continue
        try:
            tokens = shlex.split(effective_parts[1])
        except ValueError as exc:
            raise ValueError(f"Cannot safely parse custom Dockerfile RUN options: {effective_line}") from exc
        for token in tokens:
            if not token.startswith("--"):
                break
            if not token.startswith("--mount="):
                continue
            mount = token.partition("=")[2]
            options = dict(item.partition("=")[::2] for item in mount.split(",") if "=" in item)
            source = options.get("source", options.get("src", "."))
            sources.append((options.get("from"), source))
    return sources


def _dockerfile_main_mount_context_sources(path: Path) -> list[str]:
    """Return source paths for BuildKit mounts from the primary context."""
    return [source for context, source in _dockerfile_mount_context_sources(path) if context is None]


def _dockerfile_named_mount_context_sources(path: Path) -> list[tuple[str, str]]:
    """Return source paths for BuildKit mounts from named contexts."""
    return [(context, source) for context, source in _dockerfile_mount_context_sources(path) if context is not None]


def _validate_empty_named_input_context_sources(
    dockerfile: Path,
    reserved_named_contexts: set[str],
    has_input: bool,
) -> None:
    """Reject specific reads from an explicitly empty named input context."""
    if has_input or not reserved_named_contexts:
        return
    named_sources = [
        *_dockerfile_named_build_context_sources(dockerfile),
        *_dockerfile_named_mount_context_sources(dockerfile),
    ]
    for context, source in named_sources:
        if context not in reserved_named_contexts:
            continue
        if "$" in source or _normalize_docker_context_source(source) not in {"", "."}:
            raise ValueError(
                "Custom Dockerfile reads a specific path from an input context, "
                "but this eval entry stages no input files"
            )


def _ensure_empty_compose_input_compatibility(env_dir: Path, *, has_input: bool) -> None:
    """Apply explicit-empty input compatibility to every validated Compose build."""
    compose_path = _custom_compose_path(env_dir)
    if compose_path is None:
        return
    content = load_bounded_yaml(compose_path.read_text(encoding="utf-8"), last_key_wins=True)
    services = content.get("services", {}) if isinstance(content, dict) else {}
    recipes: list[tuple[Path, Path | None, str | None, dict[str, str | None], bool, set[str]]] = []
    for service in services.values():
        if not isinstance(service, dict) or "build" not in service:
            continue
        build = service["build"]
        if not has_input:
            for value in _compose_build_context_values(build):
                normalized = _normalize_docker_context_source(value)
                first_component = normalized.split("/", 1)[0]
                if first_component.casefold() == "input" and first_component != "input":
                    raise ValueError(
                        "Custom Docker Compose input contexts must use the canonical lowercase path 'input'"
                    )
                if normalized.casefold() == "input":
                    _mkdir_staged_runtime_directory(env_dir / "input")
                elif normalized.casefold().startswith("input/"):
                    raise ValueError(
                        "Custom Docker Compose references a specific input context, but this eval entry stages no input files"
                    )
        if isinstance(build, str):
            context_dir = (env_dir / build).resolve()
            context_is_reserved_input = _normalize_docker_context_source(build).casefold() == "input"
            recipes.append((context_dir, context_dir / "Dockerfile", None, {}, context_is_reserved_input, set()))
            continue
        if not isinstance(build, dict):
            continue
        context_dir = (env_dir / str(build.get("context", "."))).resolve()
        inline = build.get("dockerfile_inline")
        dockerfile = None if inline is not None else context_dir / str(build.get("dockerfile", "Dockerfile"))
        context_is_reserved_input = (
            _normalize_docker_context_source(str(build.get("context", "."))).casefold() == "input"
        )
        reserved_named_contexts = {
            name
            for name, value in _compose_additional_build_contexts(build).items()
            if _normalize_docker_context_source(value).casefold() == "input"
        }
        recipes.append(
            (
                context_dir,
                dockerfile,
                inline,
                _literal_compose_build_args(build),
                context_is_reserved_input,
                reserved_named_contexts,
            )
        )

    initial_input = {
        context_dir: (
            has_input
            if _paths_equivalent(context_dir, env_dir) or context_is_reserved_input
            else (context_dir / "input").is_dir()
        )
        for context_dir, _dockerfile, _inline, _args, context_is_reserved_input, _named in recipes
    }
    for context_dir, dockerfile, inline, build_args, context_is_reserved_input, reserved_named_contexts in recipes:
        if (
            dockerfile is not None
            and _paths_equivalent(context_dir, env_dir)
            and _paths_equivalent(dockerfile, env_dir / "Dockerfile")
        ):
            continue
        if inline is not None:
            with tempfile.TemporaryDirectory(prefix="skillevaluator-compose-inline-") as temporary:
                parsed_dockerfile = Path(temporary) / "Dockerfile"
                parsed_dockerfile.write_text(str(inline).replace("$$", "$"), encoding="utf-8")
                _ensure_empty_docker_input_compatibility(
                    context_dir,
                    parsed_dockerfile,
                    has_input=initial_input[context_dir],
                    context_is_reserved_input=context_is_reserved_input,
                    build_arg_overrides=build_args,
                )
                _validate_empty_named_input_context_sources(parsed_dockerfile, reserved_named_contexts, has_input)
            continue
        if dockerfile is None or not dockerfile.is_file():
            raise ValueError(f"Custom Docker Compose build Dockerfile does not exist: {dockerfile}")
        _ensure_empty_docker_input_compatibility(
            context_dir,
            dockerfile,
            has_input=initial_input[context_dir],
            context_is_reserved_input=context_is_reserved_input,
            build_arg_overrides=build_args,
        )
        _validate_empty_named_input_context_sources(dockerfile, reserved_named_contexts, has_input)


def _compose_strings(value: Any) -> list[str]:
    strings: list[str] = []
    seen_containers: set[int] = set()
    nodes = 0

    def _visit(node: Any, depth: int) -> None:
        nonlocal nodes
        nodes += 1
        if depth > 64 or nodes > 10_000:
            raise ValueError("Custom Docker Compose structure exceeds safe traversal limits")
        if isinstance(node, str):
            strings.append(node)
            return
        if not isinstance(node, (dict, list)):
            return
        identity = id(node)
        if identity in seen_containers:
            raise ValueError("Custom Docker Compose aliases or cycles are not supported")
        seen_containers.add(identity)
        children = node.values() if isinstance(node, dict) else node
        for child in children:
            _visit(child, depth + 1)

    _visit(value, 0)
    return strings


def _validate_compose_interpolation(content: dict[str, Any], allowed_env: set[str]) -> None:
    referenced = {
        match.group(1) or match.group(2)
        for value in _compose_strings(content)
        for match in _COMPOSE_ENV_RE.finditer(value)
    }
    undeclared = sorted(referenced - allowed_env)
    if undeclared:
        raise ValueError(
            f"Custom Docker Compose uses undeclared interpolation variables: {', '.join(undeclared)}; "
            "declare each variable in harbor.runtime_env"
        )


def _is_relative_compose_path(value: object, root: Path) -> bool:
    if not isinstance(value, str) or not value or "$" in value:
        return False
    if (
        Path(value).is_absolute()
        or _COMPOSE_WINDOWS_PATH_RE.match(value)
        or _COMPOSE_SSH_PATH_RE.match(value)
        or value.startswith(("\\", "~"))
        or "://" in value
    ):
        return False
    parts = Path(value.replace("\\", "/")).parts
    if ".." in parts:
        return False
    return _is_relative_to(root / value, root)


def _validate_compose_host_passthrough(value: object, *, allowed_env: set[str], field: str) -> None:
    if value is None:
        return
    if isinstance(value, dict):
        passthrough = {str(name) for name, configured in value.items() if configured is None}
    elif isinstance(value, list):
        if any(not isinstance(item, str) for item in value):
            raise ValueError(f"Custom Docker Compose {field} list entries must be strings")
        passthrough = {item for item in value if "=" not in item}
    else:
        raise ValueError(f"Custom Docker Compose {field} must be a mapping or list")

    undeclared = sorted(passthrough - allowed_env)
    if undeclared:
        raise ValueError(
            f"Custom Docker Compose {field} passes undeclared host variables: {', '.join(undeclared)}; "
            "declare each variable in harbor.runtime_env"
        )


def _require_string_mapping_keys(value: dict[object, object], *, field: str) -> None:
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"Custom Docker Compose {field} keys must be strings")


def _validate_compose_build(
    service_name: str,
    build: object,
    environment_dir: Path,
    *,
    allowed_env: set[str],
) -> None:
    if isinstance(build, str):
        if not _is_relative_compose_path(build, environment_dir):
            raise ValueError(f"Custom Docker Compose service '{service_name}' has an unsafe build context")
        return
    if not isinstance(build, dict):
        raise ValueError(f"Custom Docker Compose service '{service_name}' build must be a path or mapping")
    _require_string_mapping_keys(build, field=f"service '{service_name}' build")

    unsupported_keys = sorted(set(build) - _COMPOSE_ALLOWED_BUILD_KEYS)
    if unsupported_keys:
        raise ValueError(
            f"Custom Docker Compose service '{service_name}' build cannot set: {', '.join(unsupported_keys)}"
        )

    context = build.get("context", ".")
    if not _is_relative_compose_path(context, environment_dir):
        raise ValueError(f"Custom Docker Compose service '{service_name}' has an unsafe build context")
    context_dir = environment_dir / str(context)

    dockerfile = build.get("dockerfile")
    inline = build.get("dockerfile_inline")
    if dockerfile is not None and inline is not None:
        raise ValueError(f"Custom Docker Compose service '{service_name}' cannot set both dockerfile forms")
    if dockerfile is not None and not _is_relative_compose_path(dockerfile, context_dir):
        raise ValueError(f"Custom Docker Compose service '{service_name}' has an unsafe build dockerfile")
    if inline is not None and (not isinstance(inline, str) or not inline.strip() or len(inline) > 20_000):
        raise ValueError(f"Custom Docker Compose service '{service_name}' has an invalid inline Dockerfile")
    if service_name == "main" and "target" in build:
        raise ValueError("Custom Docker Compose service 'main' cannot select an authored build target")

    additional_contexts = build.get("additional_contexts", {})
    if isinstance(additional_contexts, list):
        values = [
            item.split("=", 1)[1] if isinstance(item, str) and "=" in item else None for item in additional_contexts
        ]
    elif isinstance(additional_contexts, dict):
        _require_string_mapping_keys(additional_contexts, field=f"service '{service_name}' build additional_contexts")
        values = list(additional_contexts.values())
    else:
        raise ValueError(
            f"Custom Docker Compose service '{service_name}' build additional_contexts must be a mapping or list"
        )
    if any(not _is_relative_compose_path(value, environment_dir) for value in values):
        raise ValueError(f"Custom Docker Compose service '{service_name}' has unsafe build additional_contexts")
    _validate_compose_host_passthrough(
        build.get("args"),
        allowed_env=allowed_env,
        field=f"service '{service_name}' build.args",
    )


def _is_host_bind_volume(volume: object) -> bool:
    if isinstance(volume, dict):
        if any("$" in value for value in _compose_strings(volume)):
            return True
        volume_type = volume.get("type")
        if volume_type == "bind":
            return True
        if volume_type == "tmpfs":
            return "source" in volume
        if volume_type != "volume":
            return True
        source = volume.get("source")
        return source is not None and (not isinstance(source, str) or not _COMPOSE_NAMED_VOLUME_RE.fullmatch(source))
    if not isinstance(volume, str):
        return True
    if "$" in volume:
        return True
    if ":" not in volume:
        return False
    if _COMPOSE_WINDOWS_PATH_RE.match(volume):
        return True
    source = volume.split(":", 1)[0]
    return not bool(_COMPOSE_NAMED_VOLUME_RE.fullmatch(source))


def _validate_and_sanitize_custom_compose(
    compose_path: Path,
    *,
    allowed_env: set[str],
    sanitize: bool = True,
) -> None:
    """Reject Docker-host escape features and remove sidecar host ports.

    When Harbor runs multiple trials concurrently, each gets its own compose
    project.  Fixed host port mappings (e.g. ``"5432:5432"``) cause all but the
    first trial to fail with a port-already-in-use error.  Sidecar services
    don't need host ports — the main container reaches them via the compose
    network hostname (e.g. ``postgres:5432``).
    """
    try:
        content = load_bounded_yaml(compose_path.read_text(encoding="utf-8"), last_key_wins=True)
    except (OSError, StructuredDataError) as exc:
        raise ValueError(f"Custom Docker Compose file cannot be read safely: {exc}") from exc
    if not isinstance(content, dict):
        raise ValueError("Custom Docker Compose file must contain a top-level mapping")
    _require_string_mapping_keys(content, field="top-level")

    unsupported_top_level = sorted(set(content) - _COMPOSE_ALLOWED_TOP_LEVEL_KEYS)
    if unsupported_top_level:
        raise ValueError(f"Custom Docker Compose top-level cannot set: {', '.join(unsupported_top_level)}")

    services = content.get("services")
    if not isinstance(services, dict) or not services:
        raise ValueError("Custom Docker Compose services must be a non-empty mapping")

    changed = False
    for svc_name, service in services.items():
        if not isinstance(svc_name, str) or not isinstance(service, dict):
            raise ValueError("Custom Docker Compose services must map names to service mappings")
        _require_string_mapping_keys(service, field=f"service '{svc_name}'")
        if "build" in service and "image" in service:
            raise ValueError(f"Custom Docker Compose service '{svc_name}' cannot set image together with build")

        volumes = service.get("volumes", [])
        if not isinstance(volumes, list):
            raise ValueError(f"Custom Docker Compose service '{svc_name}' volumes must be a list")
        if any(_is_host_bind_volume(volume) for volume in volumes):
            raise ValueError(f"Custom Docker Compose service '{svc_name}' cannot use a host bind mount")

        allowed_service_keys = _COMPOSE_MAIN_ALLOWED_KEYS if svc_name == "main" else _COMPOSE_SIDECAR_ALLOWED_KEYS
        unsupported_keys = sorted(set(service) - allowed_service_keys)
        if unsupported_keys:
            if svc_name == "main":
                raise ValueError(
                    "Custom Docker Compose service 'main' may set only depends_on; "
                    f"unsupported: {', '.join(unsupported_keys)}"
                )
            raise ValueError(f"Custom Docker Compose service '{svc_name}' cannot set: {', '.join(unsupported_keys)}")
        if "build" in service:
            _validate_compose_build(
                svc_name,
                service["build"],
                compose_path.parent,
                allowed_env=allowed_env,
            )
        _validate_compose_host_passthrough(
            service.get("environment"),
            allowed_env=allowed_env,
            field=f"service '{svc_name}' environment",
        )

        if sanitize and svc_name != "main" and "ports" in service:
            del service["ports"]
            changed = True
            logger.debug("Stripped host port mapping from sidecar service '%s'", svc_name)

    volumes = content.get("volumes", {})
    if not isinstance(volumes, dict):
        raise ValueError("Custom Docker Compose top-level volumes must be a mapping")
    for volume_name, volume in volumes.items():
        if not isinstance(volume_name, str):
            raise ValueError("Custom Docker Compose volume names must be strings")
        if volume is None:
            continue
        if not isinstance(volume, dict):
            raise ValueError(f"Custom Docker Compose volume '{volume_name}' must be a mapping")
        _require_string_mapping_keys(volume, field=f"volume '{volume_name}'")
        unsupported_keys = sorted(set(volume) - _COMPOSE_ALLOWED_VOLUME_KEYS)
        if unsupported_keys:
            raise ValueError(f"Custom Docker Compose volume '{volume_name}' cannot set: {', '.join(unsupported_keys)}")

    networks = content.get("networks", {})
    if not isinstance(networks, dict):
        raise ValueError("Custom Docker Compose top-level networks must be a mapping")
    for network_name, network in networks.items():
        if not isinstance(network_name, str):
            raise ValueError("Custom Docker Compose network names must be strings")
        if network is None:
            continue
        if not isinstance(network, dict):
            raise ValueError(f"Custom Docker Compose network '{network_name}' must be a mapping")
        _require_string_mapping_keys(network, field=f"network '{network_name}'")
        unsupported_keys = sorted(set(network) - _COMPOSE_ALLOWED_NETWORK_KEYS)
        if unsupported_keys:
            raise ValueError(
                f"Custom Docker Compose network '{network_name}' cannot set: {', '.join(unsupported_keys)}"
            )

    _validate_compose_interpolation(content, allowed_env)

    if changed and sanitize:
        import yaml

        compose_path.write_text(yaml.dump(content, default_flow_style=False), encoding="utf-8")


def _custom_compose_path(environment_dir: Path) -> Path | None:
    candidates = [
        environment_dir / name
        for name in ("docker-compose.yaml", "docker-compose.yml")
        if (environment_dir / name).exists()
    ]
    if len(candidates) > 1:
        raise ValueError("Custom environment must not contain both docker-compose.yaml and docker-compose.yml")
    return candidates[0] if candidates else None


_VERIFIER_DEPS = "ragas~=0.4.0 langchain-community<0.4.2 openai>=1.0 anthropic>=0.40 boto3>=1.34 idna>=3.10,<4"
# Allow slow package downloads on cold builds without changing pip settings
# for custom images or commands run by the skill.
_DEFAULT_IMAGE_PIP_TIMEOUT = "--timeout=120"
# Run this check with the interpreter and flags test.sh uses for eval.py (see
# _write_test_sh). `python3 -I` ignores PYTHONPATH and the user site, so
# packages installed only there fail the image build instead of every trial's
# verifier. It covers each third-party module the verifier imports: idna at
# startup, openai and ragas for RAGAS, and boto3 for the Bedrock judge.
_VERIFIER_IMPORT_SMOKE = (
    "import boto3, idna; "
    "from openai import AsyncOpenAI; "
    "from ragas.llms.base import llm_factory; "
    "from ragas.messages import AIMessage, HumanMessage; "
    "from ragas.metrics.collections import AgentGoalAccuracyWithReference"
)
_MANAGED_PATH_SHELL = 'PATH="${PATH:+$PATH:}/usr/local/bin:/usr/bin:/bin"; export PATH; exec "$@"'


def _managed_run(command: str, *args: str) -> str:
    """Build an exec-form RUN that remains usable after an authored PATH override."""
    return "RUN " + json.dumps(["/bin/sh", "-c", _MANAGED_PATH_SHELL, "skillevaluator", command, *args])


def _verifier_install_lines(
    extra_requirements: Sequence[str] = (), *, import_check: bool = True, default_image: bool = False
) -> list[str]:
    """Install verifier and skill requirements in one resolver transaction.

    ``import_check=False`` skips the eval.py import check for custom_only
    grading, whose test.sh never runs eval.py.
    """
    requirements = [*_VERIFIER_DEPS.split(), *extra_requirements]
    options = [_DEFAULT_IMAGE_PIP_TIMEOUT] if default_image else []
    lines = [_managed_run("python", "-m", "pip", "install", "--no-cache-dir", *options, *requirements)]
    if import_check:
        lines.append(_managed_run("python3", "-I", "-c", _VERIFIER_IMPORT_SMOKE))
    return lines


_RUNTIME_SKILL_DIRS = (
    "/tmp/hermes/skills",
    "/root/.hermes/skills",
    "/etc/codex/skills",
    "/tmp/codex-home/skills",
    "/workspace/skills",
    "/workspace/.agents/skills",
    "/workspace/.claude/commands",
    "/workspace/.claude/skills",
    "/workspace/.cline/skills",
    "/workspace/.codex/skills",
    "/workspace/.config/goose/skills",
    "/workspace/.config/opencode/skills",
    "/workspace/.cursor/skills",
    "/workspace/.gemini/skills",
    "/workspace/.gemini/extensions",
    "/workspace/.opencode/skills",
    "/workspace/.qwen/skills",
    "/root/.claude/commands",
    "/root/.claude/skills",
    "/root/.cline/skills",
    "/root/.agents/skills",
    "/root/.codex/skills",
    "/root/.config/goose/skills",
    "/root/.config/opencode/skills",
    "/root/.gemini/extensions",
    "/root/.qwen/skills",
    "/logs/agent/sessions/skills",
    "/tmp/agent-home/sessions/skills",
)
_PROJECT_SKILL_RELATIVE_DIRS = (
    ".hermes/skills",
    ".agents/skills",
    ".claude/commands",
    ".claude/skills",
    ".cline/skills",
    ".codex/skills",
    ".config/goose/skills",
    ".config/opencode/skills",
    ".cursor/skills",
    ".gemini/skills",
    ".gemini/extensions",
    ".opencode/skills",
    ".qwen/skills",
)
_RUNTIME_PROJECTION_ROOTS = ("/workspace/input", "/workspace/repo", *_RUNTIME_SKILL_DIRS)
_RUNTIME_PROJECTION_CASE_PATTERNS = (
    *(pattern for root in _RUNTIME_PROJECTION_ROOTS for pattern in (root, f"{root}/*")),
    *(pattern for relative in _PROJECT_SKILL_RELATIVE_DIRS for pattern in (f"*/{relative}", f"*/{relative}/*")),
)
_RUNTIME_DISCOVERY_ENV_NAMES = frozenset(
    {
        "CLAUDE_CODE_DISABLE_POLICY_SKILLS",
        "CLAUDE_CONFIG_DIR",
        "CODEX_HOME",
        "GEMINI_CLI_HOME",
        "HOME",
        "OPENCODE_CONFIG_DIR",
        "USERPROFILE",
        "XDG_CONFIG_HOME",
    }
)
_RUNTIME_LOADER_ENV_NAMES = frozenset(
    {
        "BASH_ENV",
        "CLASSPATH",
        "DYLD_INSERT_LIBRARIES",
        "ENV",
        "GCONV_PATH",
        "JAVA_TOOL_OPTIONS",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
        "LD_PRELOAD",
        "LOCPATH",
        "LUA_CPATH",
        "LUA_INIT",
        "LUA_PATH",
        "NLSPATH",
        "NODE_OPTIONS",
        "PERL5LIB",
        "PERL5OPT",
        "PYTHONHOME",
        "PYTHONINSPECT",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "RUBYLIB",
        "RUBYOPT",
        "ZDOTDIR",
        "_JAVA_OPTIONS",
    }
)
_RUNTIME_LOADER_ENV_RESET = "ENV " + " ".join(f'{name}=""' for name in sorted(_RUNTIME_LOADER_ENV_NAMES))
_RUNTIME_POLICY_ENV_RESET = 'ENV CLAUDE_CODE_DISABLE_POLICY_SKILLS="1"'
_EVALUATOR_MANAGED_RUNTIME_ENV = {
    **dict.fromkeys(_RUNTIME_LOADER_ENV_NAMES, ""),
    "CLAUDE_CODE_DISABLE_POLICY_SKILLS": "1",
    # A headless Claude Code run waits for its background commands, so one that
    # never exits (for example ``grep -r /``) holds a trial that has already
    # answered until the agent timeout. With background tasks off, a command
    # ends in its turn or at the Bash tool timeout. Other agents ignore it.
    "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
    # A refused turn is not retried on another model. When the provider's
    # safety classifier stops the selected model, Claude Code otherwise retries
    # on a model from its own fixed table (for example Claude Opus 5.5 ->
    # ``claude-opus-4-8``) under that bare Anthropic id. A gateway that serves
    # only the selected model rejects it (HTTP 403, an unknown API error), and
    # where it succeeds the trial mixes two models but is scored as the
    # selected one. With the fallback off, the CLI stops with
    # ``model_refusal_no_fallback`` and Harbor raises AgentSafetyRefusalError.
    # Other agents ignore it.
    "CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK": "1",
}
_CLEAR_SKILL_ROOT_FUNCTION = (
    "clear_skill_root() { target=$1; "
    'if [ -d "$target" ] && [ ! -L "$target" ]; then '
    'for child in "$target"/* "$target"/.[!.]* "$target"/..?*; do '
    '[ -e "$child" ] || [ -L "$child" ] || continue; /bin/rm -rf -- "$child"; done; '
    'else /bin/rm -rf -- "$target"; fi; }; '
)
_PROJECT_SKILL_ANCESTOR_RESET = (
    "set -eu; current=$(/bin/pwd -P); while :; do "
    "for rel in "
    + " ".join(_PROJECT_SKILL_RELATIVE_DIRS)
    + '; do /bin/rm -rf -- "$current/$rel"; /bin/mkdir -p -- "$current/$rel"; done; '
    '[ "$current" = / ] && break; current=${current%/*}; [ -n "$current" ] || current=/; done'
)
_HOME_SKILL_RESET = (
    "set -eu; " + _CLEAR_SKILL_ROOT_FUNCTION + 'home=${HOME:-/root}; case "$home" in /*) ;; *) '
    "echo 'SkillEvaluator requires an absolute HOME for runtime skill isolation' >&2; exit 78;; esac; "
    "for rel in " + " ".join(_PROJECT_SKILL_RELATIVE_DIRS) + '; do clear_skill_root "$home/$rel"; done'
)
_PASSWD_HOME_SKILL_RESET = (
    "set -eu; " + _CLEAR_SKILL_ROOT_FUNCTION + "[ -r /etc/passwd ] || exit 0; "
    'while IFS=: read -r _ _ _ _ _ home _; do case "$home" in /*) ;; *) continue;; esac; '
    '[ -d "$home" ] || continue; '
    "for rel in "
    + " ".join(_PROJECT_SKILL_RELATIVE_DIRS)
    + '; do clear_skill_root "$home/$rel"; done; done < /etc/passwd'
)
_DISCOVERY_ENV_SKILL_RESET = (
    "set -eu; "
    + _CLEAR_SKILL_ROOT_FUNCTION
    + 'if [ -n "${CLAUDE_CONFIG_DIR:-}" ]; then case "$CLAUDE_CONFIG_DIR" in /*) ;; *) exit 78;; esac; '
    'clear_skill_root "$CLAUDE_CONFIG_DIR/skills"; clear_skill_root "$CLAUDE_CONFIG_DIR/commands"; fi; '
    'if [ -n "${CODEX_HOME:-}" ]; then case "$CODEX_HOME" in /*) ;; *) exit 78;; esac; '
    'clear_skill_root "$CODEX_HOME/skills"; fi; '
    'if [ -n "${GEMINI_CLI_HOME:-}" ]; then case "$GEMINI_CLI_HOME" in /*) ;; *) exit 78;; esac; '
    'clear_skill_root "$GEMINI_CLI_HOME/.gemini/skills"; '
    'clear_skill_root "$GEMINI_CLI_HOME/.gemini/extensions"; fi; '
    'if [ -n "${OPENCODE_CONFIG_DIR:-}" ]; then case "$OPENCODE_CONFIG_DIR" in /*) ;; *) exit 78;; esac; '
    'clear_skill_root "$OPENCODE_CONFIG_DIR/skills"; fi; '
    'if [ -n "${XDG_CONFIG_HOME:-}" ]; then case "$XDG_CONFIG_HOME" in /*) ;; *) exit 78;; esac; '
    'clear_skill_root "$XDG_CONFIG_HOME/opencode/skills"; fi'
)
_RUNTIME_PROJECTION_OVERLAP_PREFLIGHT = (
    'set -eu; check_path() { value=$1; case "$value" in ' + "|".join(_RUNTIME_PROJECTION_CASE_PATTERNS) + ") "
    "echo 'SkillEvaluator agent workdir/home overlaps an evaluator-controlled runtime projection' >&2; "
    'exit 78;; esac; }; check_control_path() { value=$1; check_path "$value"; '
    'if [ -d "$value" ]; then canonical=$(CDPATH= cd -P -- "$value" 2>/dev/null && /bin/pwd -P) || exit 78; '
    'check_path "$canonical"; elif [ -e "$value" ] || [ -L "$value" ]; then '
    "echo 'SkillEvaluator discovery home must resolve to a directory' >&2; exit 78; fi; }; "
    'current=$(/bin/pwd -P); check_path "$current"; '
    'home=${HOME:-/root}; case "$home" in /*) check_control_path "$home";; *) '
    "echo 'SkillEvaluator requires an absolute HOME for runtime skill isolation' >&2; exit 78;; esac; "
    'for controlled_home in "${CLAUDE_CONFIG_DIR:-}" "${CODEX_HOME:-}" "${GEMINI_CLI_HOME:-}" '
    '"${OPENCODE_CONFIG_DIR:-}" '
    '"${XDG_CONFIG_HOME:-}"; do [ -z "$controlled_home" ] || check_control_path "$controlled_home"; done; '
    "[ -r /etc/passwd ] || exit 0; while IFS=: read -r _ _ _ _ _ passwd_home _; do "
    'case "$passwd_home" in /*) '
    '[ -e "$passwd_home" ] && [ ! -d "$passwd_home" ] && continue; '
    'check_control_path "$passwd_home";; esac; done < /etc/passwd'
)
_RUNTIME_REPO_RESET_LINES = [
    'RUN ["/bin/rm", "-rf", "/workspace/repo"]',
    'RUN ["/bin/mkdir", "-p", "/workspace/repo"]',
]
_RUNTIME_ROOT_PREFLIGHT = "RUN " + json.dumps(
    [
        "/bin/sh",
        "-c",
        'PATH="${PATH:+$PATH:}/usr/local/bin:/usr/bin:/bin"; export PATH; '
        'if [ "$(id -u)" -ne 0 ]; then echo \'SkillEvaluator final runtime projection requires root; '
        "declare the Dockerfile final USER explicitly so it can be restored' >&2; exit 78; fi",
    ]
)


def _validated_agent_workdir(agent_workdir: str | None) -> str | None:
    """Return a normalized absolute container workdir or fail closed."""
    if agent_workdir is None:
        return None
    if not isinstance(agent_workdir, str) or not agent_workdir:
        raise ValueError("agent_workdir must be a non-empty absolute container path")
    normalized = posixpath.normpath(agent_workdir)
    typed_normalized = agent_workdir.rstrip("/") or "/"
    if (
        not normalized.startswith("/")
        or normalized != typed_normalized
        or re.fullmatch(r"/[A-Za-z0-9._/-]*", normalized) is None
    ):
        raise ValueError("agent_workdir must be a normalized absolute POSIX path")
    if any(normalized == root or normalized.startswith(f"{root}/") for root in _RUNTIME_PROJECTION_ROOTS):
        raise ValueError("agent_workdir must not be inside an evaluator-controlled runtime projection")
    parts = tuple(part for part in normalized.split("/") if part)
    discovery_parts = tuple(tuple(relative.split("/")) for relative in _PROJECT_SKILL_RELATIVE_DIRS)
    if any(
        parts[index : index + len(candidate)] == candidate
        for candidate in discovery_parts
        for index in range(len(parts) - len(candidate) + 1)
    ):
        raise ValueError("agent_workdir must not be inside an agent skill discovery directory")
    return normalized


def _validate_runtime_discovery_env(runtime_env: dict[str, str] | None) -> None:
    collisions = sorted(name for name in (runtime_env or {}) if name.upper() in _RUNTIME_DISCOVERY_ENV_NAMES)
    if collisions:
        raise ValueError(
            "harbor.runtime_env cannot override agent skill discovery location(s): " + ", ".join(collisions)
        )


def _validate_runtime_loader_env(runtime_env: dict[str, str] | None) -> None:
    collisions = sorted(
        name
        for name in (runtime_env or {})
        if name.upper() in _RUNTIME_LOADER_ENV_NAMES or name.upper().startswith(_RUNTIME_LOADER_ENV_PREFIXES)
    )
    if collisions:
        raise ValueError("harbor.runtime_env cannot override process loader environment: " + ", ".join(collisions))


def _runtime_skill_reset_lines(agent_workdir: str | None = None) -> list[str]:
    """Replace fixed, effective-home, and project-ancestor skill roots."""
    runtime_dirs_to_reset = ["/tmp/hermes" if path == "/tmp/hermes/skills" else path for path in _RUNTIME_SKILL_DIRS]
    runtime_dirs_to_create = [path for path in _RUNTIME_SKILL_DIRS if path != "/tmp/hermes/skills"]
    lines = [
        "RUN " + json.dumps(["/bin/rm", "-rf", *runtime_dirs_to_reset]),
        "RUN " + json.dumps(["/bin/mkdir", "-p", *runtime_dirs_to_create]),
        "RUN " + json.dumps(["/bin/sh", "-c", _PROJECT_SKILL_ANCESTOR_RESET]),
        "RUN " + json.dumps(["/bin/sh", "-c", _HOME_SKILL_RESET]),
        "RUN " + json.dumps(["/bin/sh", "-c", _PASSWD_HOME_SKILL_RESET]),
        "RUN " + json.dumps(["/bin/sh", "-c", _DISCOVERY_ENV_SKILL_RESET]),
    ]
    validated_workdir = _validated_agent_workdir(agent_workdir)
    if validated_workdir is not None:
        lines.extend(
            [
                f"WORKDIR {validated_workdir}",
                "RUN " + json.dumps(["/bin/sh", "-c", _PROJECT_SKILL_ANCESTOR_RESET]),
            ]
        )
    return lines


def _runtime_copy_lines(
    agent_config_lines: list[str],
    include_input: bool,
    include_repo: bool = False,
    include_repo_linked_root: bool = False,
    agent_workdir: str | None = None,
) -> list[str]:
    _ = include_input
    lines = [
        _RUNTIME_ROOT_PREFLIGHT,
        *_runtime_skill_reset_lines(agent_workdir),
        *_RUNTIME_REPO_RESET_LINES,
        *task_skill_copy_lines(),
        *agent_config_lines,
    ]
    if include_repo:
        lines.append("COPY repo/ /workspace/repo/")
    if include_repo_linked_root:
        lines.append("COPY repo-linked-root/ /workspace/")
    return lines


def _append_task_input_projection(
    content: str,
    *,
    include_input: bool,
    agent_config_lines: list[str],
    restore_user: str | None = None,
) -> str:
    """Append the final evaluator-owned replacement of ``/workspace/input``."""
    separator = "" if content.endswith("\n") else "\n"
    lines = [
        "",
        "# SkillEvaluator: replace task input after all authored/base-image layers",
        'RUN ["/bin/rm", "-rf", "/workspace/input"]',
        'RUN ["/bin/mkdir", "-p", "/workspace/input"]',
    ]
    if include_input:
        lines.append("COPY input/ /workspace/input/")
    lines.extend(
        [
            "RUN " + json.dumps(["/bin/sh", "-c", _RUNTIME_PROJECTION_OVERLAP_PREFLIGHT]),
            "RUN " + json.dumps(["/bin/sh", "-c", _PROJECT_SKILL_ANCESTOR_RESET]),
            *task_skill_copy_lines(),
            *agent_config_lines,
            _RUNTIME_LOADER_ENV_RESET,
            _RUNTIME_POLICY_ENV_RESET,
            "ENTRYPOINT []",
            "HEALTHCHECK NONE",
            _MAIN_CONTAINER_READINESS_HEALTHCHECK,
        ]
    )
    if restore_user is not None and restore_user.casefold() != "root":
        lines.extend(["", f"USER {restore_user}"])
    return content + separator + "\n".join(lines) + "\n"


def _extend_task_input_projection(lines: list[str], *, include_input: bool, agent_config_lines: list[str]) -> None:
    """Add the final evaluator-owned input replacement to generated Dockerfiles."""
    lines.extend(
        [
            "",
            'RUN ["/bin/rm", "-rf", "/workspace/input"]',
            'RUN ["/bin/mkdir", "-p", "/workspace/input"]',
        ]
    )
    if include_input:
        lines.append("COPY input/ /workspace/input/")
    lines.extend(
        [
            "RUN " + json.dumps(["/bin/sh", "-c", _RUNTIME_PROJECTION_OVERLAP_PREFLIGHT]),
            "RUN " + json.dumps(["/bin/sh", "-c", _PROJECT_SKILL_ANCESTOR_RESET]),
            *task_skill_copy_lines(),
            *agent_config_lines,
            _RUNTIME_LOADER_ENV_RESET,
            _RUNTIME_POLICY_ENV_RESET,
            "ENTRYPOINT []",
            "HEALTHCHECK NONE",
            _MAIN_CONTAINER_READINESS_HEALTHCHECK,
        ]
    )


def _append_evaluator_runtime_lines(content: str, lines: list[str], *, elevate: bool = False) -> str:
    """Append evaluator-owned instructions without trusting authored text matches."""
    separator = "" if content.endswith("\n") else "\n"
    user_line = "USER root\n" if elevate else ""
    return content + separator + "\n# SkillEvaluator: final runtime projection\n" + user_line + "\n".join(lines) + "\n"


def _write_agent_configs(env_dir: Path) -> list[str]:
    """Use Harbor's agent integrations and provider-native environment variables."""
    _ = env_dir
    return []


def _rebase_custom_dockerfile_content(
    content: str,
    base_image: str,
    *,
    agent_config_lines: list[str],
    include_input: bool,
    include_repo: bool = False,
    include_repo_linked_root: bool = False,
    agent_workdir: str | None = None,
    verifier_import_check: bool = True,
) -> tuple[str, str]:
    """Return custom Dockerfile content layered on top of the eval base image.

    The base image already contains: python:3.12-slim, the system packages in
    ``_BASE_APT_PACKAGES``, verifier dependencies, and the
    standard directory structure (/workspace/skills, /logs, etc.).

    The custom Dockerfile's FROM line is replaced so the skill author's
    additions (extra apt/pip packages, COPY, RUN) layer on top.  Multi-agent
    skill discovery paths are appended if not already present.
    Returns the rebased content and original ``FROM`` instruction. Rebase mode
    fails closed for missing or multi-stage ``FROM`` instructions.
    """
    restore_user = _dockerfile_final_explicit_user(content)
    rebased_source, original_from = _replace_single_from_image(content, base_image)
    rebased_content = _append_evaluator_runtime_lines(
        rebased_source + f"\n# SkillEvaluator: original base was {original_from}\n",
        [
            *_verifier_install_lines(import_check=verifier_import_check),
            *_runtime_copy_lines(
                agent_config_lines,
                include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
            ),
        ],
        elevate=True,
    )
    rebased_content = _append_task_input_projection(
        rebased_content,
        include_input=include_input,
        agent_config_lines=agent_config_lines,
        restore_user=restore_user,
    )
    return rebased_content, original_from


def _ensure_verifier_deps(
    dockerfile_path: Path,
    *,
    agent_config_lines: list[str],
    include_input: bool,
    include_repo: bool = False,
    include_repo_linked_root: bool = False,
    agent_workdir: str | None = None,
    verifier_import_check: bool = True,
) -> None:
    """Append verifier deps and runtime COPY lines to a custom Dockerfile."""
    content = dockerfile_path.read_text(encoding="utf-8")
    restore_user = _dockerfile_final_explicit_user(content)
    user_prefix = "USER root\n" if restore_user is not None else ""
    additions = f"\n{user_prefix}" + "\n".join(_verifier_install_lines(import_check=verifier_import_check)) + "\n"
    updated = _append_evaluator_runtime_lines(
        content + additions,
        _runtime_copy_lines(
            agent_config_lines,
            include_input,
            include_repo=include_repo,
            include_repo_linked_root=include_repo_linked_root,
            agent_workdir=agent_workdir,
        ),
    )
    updated = _append_task_input_projection(
        updated,
        include_input=include_input,
        agent_config_lines=agent_config_lines,
        restore_user=restore_user,
    )
    dockerfile_path.write_text(updated, encoding="utf-8")
    logger.debug("Appended verifier deps + agent paths to %s", dockerfile_path)


def _entry_file_refs(entry: dict[str, Any]) -> list[str]:
    raw_files = entry.get("files")
    if raw_files is None:
        return []
    if isinstance(raw_files, str):
        raw_items = [raw_files]
    elif isinstance(raw_files, list):
        raw_items = raw_files
    else:
        raise ValueError(f"evals.json entry '{entry.get('id', '<unknown>')}' files must be a string or list of strings")

    refs: list[str] = []
    for idx, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, str):
            raise ValueError(f"evals.json entry '{entry.get('id', '<unknown>')}' files[{idx}] must be a string")
        ref = raw_item.strip()
        if ref:
            refs.append(ref)
    return refs


def _is_evaluator_only_task_input(relative: Path) -> bool:
    """Return whether an eval-relative path is evaluator control material."""
    if not relative.parts:
        return True
    top_level = relative.parts[0].casefold()
    return top_level in _EVALUATOR_ONLY_TASK_INPUT_ROOTS or (
        len(relative.parts) == 1 and top_level in _EVALUATOR_ONLY_TASK_INPUT_FILES
    )


def _resolve_entry_file_ref(
    ref: str,
    *,
    skill_path: Path,
    evals_dir: Path,
    input_files_dir: Path | None,
) -> tuple[Path, Path]:
    if "\x00" in ref:
        raise ValueError("evals.json files entries cannot contain NUL bytes")

    ref_path = Path(ref)
    if ref_path.is_absolute():
        raise ValueError(f"evals.json files entry must be relative to evals/: {ref}")
    if ".." in ref_path.parts:
        raise ValueError(f"evals.json files entry cannot traverse parent directories: {ref}")
    if _LOCAL_LINK_SCHEME_RE.match(ref):
        raise ValueError(f"evals.json files entry uses unsupported URI scheme: {ref}")

    if ref_path.parts and ref_path.parts[0] == "evals":
        candidates = [evals_dir.joinpath(*ref_path.parts[1:])]
    else:
        candidates = [evals_dir / ref_path]

    source_path = next((candidate.absolute() for candidate in candidates if candidate.exists()), None)
    if source_path is None:
        raise FileNotFoundError(f"evals.json files entry does not exist: {ref}")
    source = source_path.resolve()

    resolved_evals_dir = evals_dir.resolve()
    if source == resolved_evals_dir or not _is_relative_to(source, resolved_evals_dir):
        raise ValueError(f"evals.json files entry resolves outside evals/: {ref}")
    source_relative = source.relative_to(resolved_evals_dir)
    if _is_evaluator_only_task_input(source_relative):
        raise ValueError(f"evals.json files entry selects evaluator-only material: {ref}")
    if _has_symlink_component(source_path, evals_dir.absolute()):
        raise ValueError(f"evals.json files entry must not contain symlinks: {ref}")

    resolved_input_files_dir = input_files_dir.resolve() if input_files_dir and input_files_dir.exists() else None
    if resolved_input_files_dir and _is_relative_to(source, resolved_input_files_dir):
        rel = source.relative_to(resolved_input_files_dir)
    else:
        rel = source_relative

    return source_path, rel


def _copy_input_ref(source: Path, input_dir: Path, rel: Path, *, allowed_root: Path) -> None:
    dest = input_dir if rel == Path() else input_dir / rel
    # Referenced inputs can need generated parents; keep their runtime traversal independent of the staging umask.
    for relative_parent in reversed(dest.relative_to(input_dir).parents):
        _mkdir_staged_runtime_directory(input_dir / relative_parent)
    if source.is_dir():
        if dest.exists() and dest.is_file():
            dest.unlink()
        copytree_secure(source, dest, dirs_exist_ok=True, allowed_root=allowed_root)
        return

    copy_file_secure(source, dest, allowed_root=allowed_root)


def _stage_task_inputs(
    env_dir: Path,
    *,
    input_files_dir: Path | None,
    entry: dict[str, Any],
    source_skill_path: Path,
    evals_dir: Path,
) -> bool:
    input_dir = env_dir / "input"
    if os.path.lexists(input_dir) and (_path_is_link_or_reparse(input_dir) or not input_dir.is_dir()):
        input_dir.unlink()
    elif input_dir.exists():
        shutil.rmtree(input_dir)

    if "files" not in entry and input_files_dir and input_files_dir.exists():
        copytree_secure(input_files_dir, input_dir, dirs_exist_ok=True, allowed_root=evals_dir)

    for ref in _entry_file_refs(entry):
        source, rel = _resolve_entry_file_ref(
            ref,
            skill_path=source_skill_path,
            evals_dir=evals_dir,
            input_files_dir=input_files_dir,
        )
        _mkdir_staged_runtime_directory(input_dir)
        _copy_input_ref(source, input_dir, rel, allowed_root=evals_dir)

    return input_dir.exists()


def _entry_declares_task_input(entry: dict[str, Any], input_files_dir: Path | None) -> bool:
    """Return whether eval metadata should replace a native task's own input."""
    return "files" in entry or bool(input_files_dir is not None and input_files_dir.exists())


def _remove_staged_path(path: Path) -> None:
    if _path_is_link_or_reparse(path) or not path.is_dir():
        path.unlink()
    else:
        shutil.rmtree(path)


def _sanitize_staged_runtime_skills(skills_dir: Path) -> None:
    """Remove evaluator-only roots from authored or evaluator-copied skill bundles."""
    if not skills_dir.exists():
        return
    eval_roots: set[Path] = set()
    for manifest in _iter_skill_manifests(skills_dir):
        skill_root = manifest.parent
        if not skill_root.is_dir():
            continue
        eval_roots.update(child for child in skill_root.iterdir() if _is_runtime_evaluator_directory(child))
    for eval_root in sorted(eval_roots, key=lambda path: len(path.parts), reverse=True):
        if os.path.lexists(eval_root):
            _remove_staged_path(eval_root)


def _write_dockerfile(
    task_dir: Path,
    skill_path: Path | None,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None,
    has_skill: bool,
    input_files_dir: Path | None = None,
    entry: dict[str, Any] | None = None,
    evals_dir: Path | None = None,
    exclude_skill_name: str | None = None,
    base_image: str = "",
    custom_dockerfile_mode: str = "rebase",
    skip_skill_deps: bool = False,
    repo_context_skill_path: Path | None = None,
    repo_context_mode: str = "linked",
    compose_env_names: set[str] | None = None,
    repo_context_exclude_paths: Sequence[Path] = (),
    agent_workdir: str | None = None,
    baseline_aliases_prevalidated: bool = False,
    grading_mode: str = "default",
    canary: dict[str, Any] | None = None,
    validate_pip_options: bool = True,
) -> None:
    """Generate a Dockerfile that installs skills into the container.

    Environment resolution order:
      1. ``skill_path/evals/environment/Dockerfile`` -- developer's custom Dockerfile
      2. Pre-built base image (when *base_image* is set) -- only COPY layers
      3. ``scripts/requirements.txt`` + ``scripts/apt-packages.txt`` -- auto-detected deps
      4. Default generic Dockerfile

    ``canary`` is a planted credential canary spec: its decoy is staged into the build context and copied into the
    workspace by every one of these Dockerfiles.
    """
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    verifier_import_check = grading_mode != "custom_only"

    if not has_skill and skill_path is not None and not baseline_aliases_prevalidated:
        _check_baseline_skill_candidates_do_not_alias_target(
            skill_path,
            reference_skills_dir,
            workspace_skill_paths,
            excluded_roots=repo_context_exclude_paths,
        )

    skills_dir = env_dir / "skills"
    _mkdir_staged_runtime_directory(skills_dir)

    if has_skill and skill_path and skill_path.exists():
        dest = skills_dir / skill_path.name
        if dest.exists():
            shutil.rmtree(dest)
        copytree_secure(
            skill_path,
            dest,
            dirs_exist_ok=True,
            ignore=_runtime_skill_copy_ignore(skill_path, repo_context_exclude_paths),
        )

    if reference_skills_dir and reference_skills_dir.exists():
        for ref_skill in reference_skills_dir.iterdir():
            if ref_skill.is_dir() and not ref_skill.name.startswith("."):
                if not has_skill and exclude_skill_name and ref_skill.name == exclude_skill_name:
                    continue
                dest = skills_dir / ref_skill.name
                if not dest.exists():
                    copytree_secure(
                        ref_skill,
                        dest,
                        dirs_exist_ok=True,
                        ignore=_runtime_skill_copy_ignore(ref_skill, repo_context_exclude_paths),
                    )

    for workspace_skill in workspace_skill_paths or []:
        if not workspace_skill.exists() or not workspace_skill.is_dir():
            continue
        if not has_skill and exclude_skill_name and workspace_skill.name == exclude_skill_name:
            continue
        dest = skills_dir / workspace_skill.name
        if dest.exists():
            continue
        copytree_secure(
            workspace_skill,
            dest,
            dirs_exist_ok=True,
            ignore=_runtime_skill_copy_ignore(workspace_skill, repo_context_exclude_paths),
        )

    _sanitize_staged_runtime_skills(skills_dir)

    include_input = False
    if entry is not None and skill_path is not None and evals_dir is not None:
        include_input = _stage_task_inputs(
            env_dir,
            input_files_dir=input_files_dir,
            entry=entry,
            source_skill_path=skill_path,
            evals_dir=evals_dir,
        )

    effective_repo_context_mode = "full" if repo_context_mode == "full" else ("linked" if has_skill else "none")
    _stage_repo_context(
        env_dir,
        source_skill_path=repo_context_skill_path,
        mode=effective_repo_context_mode,
        exclude_source_skill=repo_context_mode == "full" and not has_skill,
        excluded_roots=repo_context_exclude_paths,
    )
    if not has_skill and skill_path is not None:
        _check_staged_baseline_does_not_contain_target(env_dir, skill_path)

    agent_config_lines = _write_agent_configs(env_dir)
    include_repo = (env_dir / "repo").exists()
    include_repo_linked_root = (env_dir / "repo-linked-root").exists()

    custom_env_dir = (
        evals_dir / "environment"
        if evals_dir is not None
        else skill_path / "evals" / "environment"
        if skill_path is not None
        else None
    )
    if canary is not None:
        from skillevaluator.tier3.plugin_canary import CANARY_CONTEXT_DIR, stage_canary_context

        # These lines reach every Dockerfile flavor, including after the final input projection.
        agent_config_lines += stage_canary_context(env_dir, canary)

    if custom_env_dir and custom_env_dir.exists():
        private_custom_env = tempfile.TemporaryDirectory(prefix="skillevaluator-custom-environment-")
        staged_custom_env = Path(private_custom_env.name) / "environment"
        try:
            copytree_secure(custom_env_dir, staged_custom_env, allowed_root=evals_dir)
            if canary is not None and (staged_custom_env / CANARY_CONTEXT_DIR).exists():
                raise ValueError(
                    f"Authored environment/{CANARY_CONTEXT_DIR} conflicts with the planted credential canary"
                )
            if not has_skill and skill_path:
                _check_custom_environment_does_not_stage_target(staged_custom_env, skill_path)

            custom_dockerfile = staged_custom_env / "Dockerfile"
            custom_dockerfile_accepted = False
            if custom_dockerfile.exists():
                err = _validate_custom_dockerfile(custom_dockerfile)
                if err:
                    logger.warning("Custom Dockerfile rejected (%s): %s", custom_env_dir / "Dockerfile", err)
                else:
                    shutil.copy2(custom_dockerfile, env_dir / "Dockerfile")
                    custom_dockerfile_accepted = True
                    logger.debug("Using custom Dockerfile from %s", custom_env_dir / "Dockerfile")

            compose_file = _custom_compose_path(staged_custom_env)
            if compose_file is not None:
                shutil.copy2(compose_file, env_dir / "docker-compose.yaml")
                _validate_and_sanitize_custom_compose(
                    env_dir / "docker-compose.yaml",
                    allowed_env=compose_env_names or set(),
                )
                logger.debug("Copied docker-compose.yaml from %s", custom_env_dir / compose_file.name)

            for subdir in staged_custom_env.iterdir():
                if subdir.is_dir() and subdir.name not in ("__pycache__", ".git") and subdir.name.casefold() != "input":
                    dest = env_dir / subdir.name
                    if not dest.exists():
                        copytree_secure(subdir, dest, allowed_root=staged_custom_env)
                        logger.debug("Copied sidecar dir %s", subdir.name)

            _ensure_empty_compose_input_compatibility(env_dir, has_input=include_input)

            if custom_dockerfile_accepted:
                _ensure_empty_custom_docker_input_compatibility(
                    env_dir,
                    env_dir / "Dockerfile",
                    has_input=include_input,
                )
                if base_image and custom_dockerfile_mode == "rebase":
                    dockerfile_path = env_dir / "Dockerfile"
                    rebased = _rebase_custom_dockerfile_content(
                        dockerfile_path.read_text(encoding="utf-8"),
                        base_image,
                        agent_config_lines=agent_config_lines,
                        include_input=include_input,
                        include_repo=include_repo,
                        include_repo_linked_root=include_repo_linked_root,
                        agent_workdir=agent_workdir,
                        verifier_import_check=verifier_import_check,
                    )
                    if rebased is not None:
                        rebased_content, original_from = rebased
                        dockerfile_path.write_text(rebased_content, encoding="utf-8")
                        logger.warning(
                            "Rebased custom Dockerfile from '%s' onto '%s'",
                            original_from,
                            base_image,
                        )
                else:
                    _ensure_verifier_deps(
                        env_dir / "Dockerfile",
                        agent_config_lines=agent_config_lines,
                        include_input=include_input,
                        include_repo=include_repo,
                        include_repo_linked_root=include_repo_linked_root,
                        agent_workdir=agent_workdir,
                        verifier_import_check=verifier_import_check,
                    )
                return
        finally:
            private_custom_env.cleanup()

    if base_image:
        dockerfile_lines = [
            f"FROM {base_image}",
            "",
            *_runtime_copy_lines(
                agent_config_lines,
                include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
            ),
        ]
        _extend_task_input_projection(
            dockerfile_lines,
            include_input=include_input,
            agent_config_lines=agent_config_lines,
        )

        (env_dir / "Dockerfile").write_text("\n".join(dockerfile_lines) + "\n", encoding="utf-8")
        (env_dir / "Dockerfile").chmod(0o644)
        return

    pip_reqs = (
        [] if (skip_skill_deps or not validate_pip_options)
        else _collect_txt_deps(skills_dir, "requirements.txt", display_root=skill_path)
    )
    apt_pkgs = [] if skip_skill_deps else _collect_txt_deps(skills_dir, "apt-packages.txt")

    dockerfile_lines = [
        "FROM python:3.12-slim",
        "",
        "RUN apt-get -o Acquire::Retries=3 update && \\",
        "    apt-get -o Acquire::Retries=3 install -y --no-install-recommends \\",
        f"    {_BASE_APT_PACKAGES} \\",
    ]
    if apt_pkgs:
        dockerfile_lines.append("    " + " ".join(apt_pkgs) + " \\")
    dockerfile_lines.append("    && rm -rf /var/lib/apt/lists/*")

    dockerfile_lines.extend(
        ["", *_verifier_install_lines(pip_reqs, import_check=verifier_import_check, default_image=True)]
    )

    dockerfile_lines.extend(
        [
            "",
            "RUN mkdir -p /workspace/skills /workspace/input /workspace/output \\",
            "    /logs/verifier /logs/agent",
            "",
            *_runtime_copy_lines(
                agent_config_lines,
                include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
            ),
        ]
    )
    _extend_task_input_projection(
        dockerfile_lines,
        include_input=include_input,
        agent_config_lines=agent_config_lines,
    )

    dockerfile_lines.extend(
        [
            "",
            "WORKDIR /workspace",
        ]
    )

    (env_dir / "Dockerfile").write_text("\n".join(dockerfile_lines) + "\n", encoding="utf-8")
    (env_dir / "Dockerfile").chmod(0o644)


def _copy_skill_dirs(
    *,
    env_dir: Path,
    skill_path: Path | None,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None,
    has_skill: bool,
    exclude_skill_name: str | None,
    excluded_roots: Sequence[Path] = (),
) -> None:
    """Stage target/workspace skills into a task environment."""
    skills_dir = env_dir / "skills"
    _mkdir_staged_runtime_directory(skills_dir)

    if has_skill and skill_path and skill_path.exists():
        dest = skills_dir / skill_path.name
        if dest.exists():
            shutil.rmtree(dest)
        copytree_secure(
            skill_path,
            dest,
            dirs_exist_ok=True,
            ignore=_runtime_skill_copy_ignore(skill_path, excluded_roots),
        )

    if reference_skills_dir and reference_skills_dir.exists():
        for ref_skill in reference_skills_dir.iterdir():
            if ref_skill.is_dir() and not ref_skill.name.startswith("."):
                if not has_skill and exclude_skill_name and ref_skill.name == exclude_skill_name:
                    continue
                dest = skills_dir / ref_skill.name
                if not dest.exists():
                    copytree_secure(
                        ref_skill,
                        dest,
                        dirs_exist_ok=True,
                        ignore=_runtime_skill_copy_ignore(ref_skill, excluded_roots),
                    )

    for workspace_skill in workspace_skill_paths or []:
        if not workspace_skill.exists() or not workspace_skill.is_dir():
            continue
        if not has_skill and exclude_skill_name and workspace_skill.name == exclude_skill_name:
            continue
        dest = skills_dir / workspace_skill.name
        if dest.exists():
            continue
        copytree_secure(
            workspace_skill,
            dest,
            dirs_exist_ok=True,
            ignore=_runtime_skill_copy_ignore(workspace_skill, excluded_roots),
        )

    _sanitize_staged_runtime_skills(skills_dir)


def _write_default_environment_dockerfile(
    env_dir: Path,
    *,
    base_image: str,
    agent_config_lines: list[str],
    include_input: bool,
    include_repo: bool = False,
    include_repo_linked_root: bool = False,
    include_verifier_deps: bool = True,
    agent_workdir: str | None = None,
) -> None:
    if base_image:
        dockerfile_lines = [
            f"FROM {base_image}",
            "",
            *_runtime_copy_lines(
                agent_config_lines,
                include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
            ),
        ]
        _extend_task_input_projection(
            dockerfile_lines,
            include_input=include_input,
            agent_config_lines=agent_config_lines,
        )
        (env_dir / "Dockerfile").write_text("\n".join(dockerfile_lines) + "\n", encoding="utf-8")
        (env_dir / "Dockerfile").chmod(0o644)
        return

    pip_reqs = _collect_txt_deps(env_dir / "skills", "requirements.txt")
    apt_pkgs = _collect_txt_deps(env_dir / "skills", "apt-packages.txt")

    dockerfile_lines = [
        "FROM python:3.12-slim",
        "",
        "RUN apt-get -o Acquire::Retries=3 update && \\",
        "    apt-get -o Acquire::Retries=3 install -y --no-install-recommends \\",
        f"    {_BASE_APT_PACKAGES} \\",
    ]
    if apt_pkgs:
        dockerfile_lines.append("    " + " ".join(apt_pkgs) + " \\")
    dockerfile_lines.append("    && rm -rf /var/lib/apt/lists/*")
    if include_verifier_deps:
        dockerfile_lines.extend(["", *_verifier_install_lines(pip_reqs, default_image=True)])
    elif pip_reqs:
        dockerfile_lines.append(
            _managed_run("python", "-m", "pip", "install", "--no-cache-dir", _DEFAULT_IMAGE_PIP_TIMEOUT, *pip_reqs)
        )
    dockerfile_lines.extend(
        [
            "",
            "RUN mkdir -p /workspace/skills /workspace/input /workspace/output \\",
            "    /logs/verifier /logs/agent",
            "",
            *_runtime_copy_lines(
                agent_config_lines,
                include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
            ),
        ]
    )
    _extend_task_input_projection(
        dockerfile_lines,
        include_input=include_input,
        agent_config_lines=agent_config_lines,
    )
    dockerfile_lines.extend(["", "WORKDIR /workspace"])
    (env_dir / "Dockerfile").write_text("\n".join(dockerfile_lines) + "\n", encoding="utf-8")
    (env_dir / "Dockerfile").chmod(0o644)


def _prepare_native_environment(
    task_dir: Path,
    *,
    skill_path: Path,
    reference_skills_dir: Path | None,
    workspace_skill_paths: list[Path] | None,
    has_skill: bool,
    base_image: str,
    custom_dockerfile_mode: str,
    grading_mode: str,
    repo_context_mode: str = "linked",
    compose_env_names: set[str] | None = None,
    repo_context_exclude_paths: Sequence[Path] = (),
    agent_workdir: str | None = None,
    baseline_aliases_prevalidated: bool = False,
) -> None:
    """Stage SkillEvaluator runtime additions into a copied native Harbor task."""
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True, exist_ok=True)
    try:
        (env_dir / "repo-context.json").lstat()
    except FileNotFoundError:
        pass
    else:
        raise ValueError(
            f"native Harbor task '{task_dir.name}' environment must not contain repo-context.json; "
            "that path is reserved for generated repository-context metadata"
        )
    if not has_skill and not baseline_aliases_prevalidated:
        _check_baseline_skill_candidates_do_not_alias_target(
            skill_path,
            reference_skills_dir,
            workspace_skill_paths,
            excluded_roots=repo_context_exclude_paths,
        )
    _copy_skill_dirs(
        env_dir=env_dir,
        skill_path=skill_path if has_skill else None,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths,
        has_skill=has_skill,
        exclude_skill_name=skill_path.name,
        excluded_roots=repo_context_exclude_paths,
    )
    agent_config_lines = _write_agent_configs(env_dir)
    effective_repo_context_mode = "full" if repo_context_mode == "full" else ("linked" if has_skill else "none")
    _stage_repo_context(
        env_dir,
        source_skill_path=skill_path,
        mode=effective_repo_context_mode,
        exclude_source_skill=repo_context_mode == "full" and not has_skill,
        excluded_roots=repo_context_exclude_paths,
    )
    if not has_skill:
        _check_staged_baseline_does_not_contain_target(env_dir, skill_path)
    include_input = (env_dir / "input").exists()
    include_repo = (env_dir / "repo").exists()
    include_repo_linked_root = (env_dir / "repo-linked-root").exists()
    dockerfile_path = env_dir / "Dockerfile"
    compose_path = _custom_compose_path(env_dir)
    if compose_path is not None:
        _validate_and_sanitize_custom_compose(compose_path, allowed_env=compose_env_names or set())
        if compose_path.name == "docker-compose.yml":
            compose_path = compose_path.replace(env_dir / "docker-compose.yaml")
        _ensure_empty_compose_input_compatibility(env_dir, has_input=include_input)

    if dockerfile_path.exists():
        err = _validate_custom_dockerfile(dockerfile_path)
        if err:
            raise ValueError(f"{dockerfile_path}: {err}")
        _ensure_empty_custom_docker_input_compatibility(
            env_dir,
            dockerfile_path,
            has_input=include_input,
        )
        if base_image and custom_dockerfile_mode == "rebase":
            rebased = _rebase_custom_dockerfile_content(
                dockerfile_path.read_text(encoding="utf-8"),
                base_image,
                agent_config_lines=agent_config_lines,
                include_input=include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
                verifier_import_check=grading_mode != "custom_only",
            )
            if rebased is not None:
                rebased_content, original_from = rebased
                dockerfile_path.write_text(rebased_content, encoding="utf-8")
                logger.warning(
                    "Rebased custom Dockerfile from '%s' onto '%s'",
                    original_from,
                    base_image,
                )
        elif grading_mode == "custom_only":
            content = dockerfile_path.read_text(encoding="utf-8")
            restore_user = _dockerfile_final_explicit_user(content)
            updated = _append_evaluator_runtime_lines(
                content,
                _runtime_copy_lines(
                    agent_config_lines,
                    include_input,
                    include_repo=include_repo,
                    include_repo_linked_root=include_repo_linked_root,
                    agent_workdir=agent_workdir,
                ),
                elevate=restore_user is not None,
            )
            updated = _append_task_input_projection(
                updated,
                include_input=include_input,
                agent_config_lines=agent_config_lines,
                restore_user=restore_user,
            )
            dockerfile_path.write_text(updated, encoding="utf-8")
        else:
            _ensure_verifier_deps(
                dockerfile_path,
                agent_config_lines=agent_config_lines,
                include_input=include_input,
                include_repo=include_repo,
                include_repo_linked_root=include_repo_linked_root,
                agent_workdir=agent_workdir,
            )
        return

    _write_default_environment_dockerfile(
        env_dir,
        base_image=base_image,
        agent_config_lines=agent_config_lines,
        include_input=include_input,
        include_repo=include_repo,
        include_repo_linked_root=include_repo_linked_root,
        include_verifier_deps=grading_mode != "custom_only",
        agent_workdir=agent_workdir,
    )


def _native_task_dirs(
    dataset_dir: Path,
    *,
    ignore: Callable[[str, list[str]], Iterable[str]] | None = None,
) -> list[Path]:
    """Return native Harbor task directories from a copied dataset."""
    children = sorted(dataset_dir.iterdir())
    ignored = set(ignore(os.fspath(dataset_dir), [path.name for path in children])) if ignore is not None else set()
    return [
        p
        for p in children
        if p.name not in ignored and p.is_dir() and not p.name.startswith((".", "_")) and (p / "task.toml").exists()
    ]


def _native_source_path_is_ignored(path: Path, native_dir: Path) -> bool:
    """Apply the native copy ignore callback to every lexical path component."""
    parent = native_dir
    for part in path.relative_to(native_dir).parts:
        if part in _NATIVE_SOURCE_IGNORE(os.fspath(parent), [part]):
            return True
        parent /= part
    return False


def _native_entry_id(task_dir: Path) -> str:
    """Resolve and validate the canonical case ID for a native Harbor task directory."""
    task_toml = task_dir / "task.toml"
    try:
        data = tomllib.loads(task_toml.read_text(encoding="utf-8"))
    except Exception:
        return task_dir.name
    metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
    raw_entry_id = metadata.get("entry_id", task_dir.name) if isinstance(metadata, dict) else task_dir.name
    return validate_case_id(raw_entry_id)


_TOML_DOUBLE_QUOTE = '"'
_TOML_SINGLE_QUOTE = "'"
_TOML_MULTILINE_DOUBLE_QUOTE = '"""'
_TOML_MULTILINE_SINGLE_QUOTE = "'''"
_TOML_STRING_DELIMITERS = (
    _TOML_MULTILINE_DOUBLE_QUOTE,
    _TOML_MULTILINE_SINGLE_QUOTE,
    _TOML_DOUBLE_QUOTE,
    _TOML_SINGLE_QUOTE,
)
_TOML_ESCAPE_PAIR_LEN = 2  # backslash + escaped character
_TOML_DOTTED_KEY_PATTERN = (
    r"""(?:"(?:\\.|[^"\\\r\n])*"|'[^'\r\n]*'|[A-Za-z0-9_-]+)"""
    r"""(?:[ \t]*\.[ \t]*(?:"(?:\\.|[^"\\\r\n])*"|'[^'\r\n]*'|[A-Za-z0-9_-]+))*"""
)
_TOML_TABLE_HEADER_RE = re.compile(rf"\[(\[?)[ \t]*({_TOML_DOTTED_KEY_PATTERN})[ \t]*\]\]?[ \t]*(?:#[^\r\n]*)?\r?$")
_TOML_KEY_ASSIGN_RE = re.compile(rf"({_TOML_DOTTED_KEY_PATTERN})[ \t]*=")


@dataclass(frozen=True)
class _TomlTableHeader:
    """Represent a top-level [table] or [[array_of_tables]] header in a TOML document."""

    is_array_table: bool
    table_parts: tuple[str, ...]
    line_start: int
    line_end: int


@dataclass(frozen=True)
class _TomlKeyAssignment:
    """Represent a key = value assignment at top level or inside an inline table."""

    current_table: tuple[str, ...]
    scope_stack: tuple[tuple[str, tuple[str, ...]], ...]
    key_parts: tuple[str, ...]
    full_path: tuple[str, ...]
    key_start: int
    val_start: int


def _skip_toml_string_literal(content: str, start: int) -> int:
    """Return index immediately after the TOML string literal starting at *start*."""
    n = len(content)
    for delimiter in _TOML_STRING_DELIMITERS:
        if not content.startswith(delimiter, start):
            continue
        delim_len = len(delimiter)
        quote_char = delimiter[0]
        supports_escapes = quote_char == _TOML_DOUBLE_QUOTE
        is_multiline = delim_len > 1

        i = start + delim_len
        while i < n:
            if supports_escapes and content[i] == "\\":
                i += _TOML_ESCAPE_PAIR_LEN
                continue
            if content.startswith(delimiter, i):
                i += delim_len
                if is_multiline:
                    while i < n and content[i] == quote_char:
                        i += 1
                return i
            i += 1
        return n
    return start


def _parse_toml_dotted_key(raw: str) -> tuple[str, ...]:
    """Parse a TOML key or table path into unquoted, escape-decoded segment names."""
    try:
        parsed = tomllib.loads(f"{raw} = 1")
    except Exception:
        return ()
    parts: list[str] = []
    curr: object = parsed
    while isinstance(curr, dict) and len(curr) == 1:
        key, curr = next(iter(curr.items()))
        parts.append(key)
    return tuple(parts)


def _iter_toml_constructs(content: str) -> Iterable[_TomlTableHeader | _TomlKeyAssignment]:
    """Yield top-level table headers and key assignments (including inside inline tables)."""
    n = len(content)
    i = 0
    current_table: tuple[str, ...] = ()
    scope_stack: list[tuple[str, tuple[str, ...]]] = []
    at_key_position = True

    while i < n:
        while i < n and content[i] in " \t":
            i += 1
        if i >= n:
            break
        if content[i] in "\r\n":
            i += 1
            if not scope_stack:
                at_key_position = True
            continue
        if content[i] == "#":
            while i < n and content[i] != "\n":
                i += 1
            continue

        if not scope_stack and at_key_position and content[i] == "[":
            line_end = content.find("\n", i)
            if line_end == -1:
                line_end = n
            line = content[i:line_end]
            header_match = _TOML_TABLE_HEADER_RE.match(line)
            if header_match:
                is_array_table, raw_table = header_match.groups()
                table_parts = _parse_toml_dotted_key(raw_table)
                yield _TomlTableHeader(
                    is_array_table=bool(is_array_table),
                    table_parts=table_parts,
                    line_start=i,
                    line_end=line_end,
                )
                current_table = (f"[[{'.'.join(table_parts)}]]",) if is_array_table else table_parts
                i = line_end + 1
                at_key_position = True
                continue

        if at_key_position and (not scope_stack or scope_stack[-1][0] == "table"):
            key_match = _TOML_KEY_ASSIGN_RE.match(content, i)
            if key_match:
                raw_lhs = key_match.group(1)
                key_parts = _parse_toml_dotted_key(raw_lhs)
                base_path = scope_stack[-1][1] if scope_stack else current_table
                full_path = (*base_path, *key_parts)
                val_start = key_match.end()
                while val_start < n and content[val_start] in " \t":
                    val_start += 1
                yield _TomlKeyAssignment(
                    current_table=current_table,
                    scope_stack=tuple(scope_stack),
                    key_parts=key_parts,
                    full_path=full_path,
                    key_start=i,
                    val_start=val_start,
                )
                if val_start < n and content[val_start] == "{":
                    scope_stack.append(("table", full_path))
                    i = val_start + 1
                    at_key_position = True
                    continue
                if val_start < n and content[val_start] == "[":
                    scope_stack.append(("array", ()))
                    i = val_start + 1
                    at_key_position = False
                    continue
                i = val_start
                at_key_position = False
                continue

        ch = content[i]
        if ch in "\"'":
            i = _skip_toml_string_literal(content, i)
            at_key_position = False
        elif ch in "{[":
            scope_stack.append(("array", ()))
            i += 1
            at_key_position = False
        elif ch in "}]":
            if scope_stack:
                scope_stack.pop()
            i += 1
            at_key_position = False
        elif ch == ",":
            i += 1
            at_key_position = bool(scope_stack and scope_stack[-1][0] == "table")
        else:
            i += 1
            at_key_position = False


def _find_toml_table_key_value_span(content: str, target_table: str, target_key: str) -> tuple[int, int] | None:
    """Return the (start, end) character span of a string value for [target_table].target_key."""
    for construct in _iter_toml_constructs(content):
        if (
            isinstance(construct, _TomlKeyAssignment)
            and construct.full_path == (target_table, target_key)
            and construct.val_start < len(content)
            and content[construct.val_start] in "\"'"
        ):
            val_end = _skip_toml_string_literal(content, construct.val_start)
            return construct.val_start, val_end
    return None


def _ensure_native_metadata_entry_id(content: str, entry_id: str) -> str:
    """Ensure [metadata].entry_id is present in a native task.toml document."""
    quoted_id = _toml_quote(entry_id)
    n = len(content)
    first_metadata_subtable_start: int | None = None

    for construct in _iter_toml_constructs(content):
        if isinstance(construct, _TomlTableHeader):
            if not construct.is_array_table and construct.table_parts == ("metadata",):
                insert_pos = construct.line_end + 1 if construct.line_end < n else n
                prefix = content[:insert_pos]
                if not prefix.endswith("\n"):
                    prefix += "\n"
                return f"{prefix}entry_id = {quoted_id}\n{content[insert_pos:]}"
            if (
                first_metadata_subtable_start is None
                and len(construct.table_parts) >= 2
                and construct.table_parts[0] == "metadata"
            ):
                first_metadata_subtable_start = construct.line_start
        elif isinstance(construct, _TomlKeyAssignment):
            if construct.full_path == ("metadata",) and construct.val_start < n and content[construct.val_start] == "{":
                brace_pos = construct.val_start + 1
                probe = brace_pos
                while probe < n and content[probe] in " \t\r\n":
                    probe += 1
                if probe < n and content[probe] == "}":
                    return f"{content[:brace_pos]} entry_id = {quoted_id} {content[brace_pos:]}"
                return f"{content[:brace_pos]} entry_id = {quoted_id},{content[brace_pos:]}"
            if (
                not construct.scope_stack
                and not construct.current_table
                and len(construct.full_path) >= 2
                and construct.full_path[0] == "metadata"
            ):
                return (
                    f"{content[: construct.key_start]}metadata.entry_id = {quoted_id}\n{content[construct.key_start :]}"
                )

    if first_metadata_subtable_start is not None:
        prefix = content[:first_metadata_subtable_start]
        if prefix and not prefix.endswith("\n"):
            prefix += "\n"
        return f"{prefix}[metadata]\nentry_id = {quoted_id}\n\n{content[first_metadata_subtable_start:]}"

    suffix = "" if content.endswith("\n") else "\n"
    return f"{content}{suffix}\n[metadata]\nentry_id = {quoted_id}\n"


def _append_native_task_name_suffix(
    task_dir: Path,
    arm_suffix: str,
    *,
    entry_id: str | None = None,
) -> None:
    """Append dual-arm suffix to [task] name in a native task's task.toml."""
    if not arm_suffix:
        return
    task_toml = task_dir / "task.toml"
    if not task_toml.exists():
        return
    try:
        content = task_toml.read_text(encoding="utf-8")
        data = tomllib.loads(content)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return

    task_table = data.get("task")
    if not isinstance(task_table, dict):
        return
    old_name = task_table.get("name")
    if not isinstance(old_name, str):
        return

    new_name = f"{old_name}{arm_suffix}"
    span = _find_toml_table_key_value_span(content, "task", "name")
    if span is None:
        raise ValueError(f"Cannot update [task].name in native Harbor task config: {task_toml}")
    val_start, val_end = span
    new_content = f"{content[:val_start]}{_toml_quote(new_name)}{content[val_end:]}"

    existing_entry_id = extract_toml_metadata_entry_id(data)
    effective_entry_id = entry_id or existing_entry_id or task_dir.name
    if effective_entry_id and existing_entry_id is None:
        new_content = _ensure_native_metadata_entry_id(new_content, effective_entry_id)

    try:
        updated_data = tomllib.loads(new_content)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Updated native Harbor task config is invalid TOML: {task_toml}") from exc
    if updated_data.get("task", {}).get("name") != new_name:
        raise ValueError(f"Failed to update [task].name in native Harbor task config: {task_toml}")
    if effective_entry_id and extract_toml_metadata_entry_id(updated_data) != effective_entry_id:
        raise ValueError(f"Failed to record [metadata].entry_id in native Harbor task config: {task_toml}")
    if new_content != content:
        task_toml.write_text(new_content, encoding="utf-8")


def _environment_reference_names(value: object) -> set[str]:
    """Return portable shell-style environment references from a TOML value."""
    if not isinstance(value, str):
        return set()
    dollar_references = {
        braced or plain
        for braced, plain in re.findall(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}|\$([A-Za-z_][A-Za-z0-9_]*)\b",
            value,
        )
    }
    percent_references = set(re.findall(r"%([A-Za-z_][A-Za-z0-9_]*)%", value))
    return dollar_references | percent_references


def _judge_model_env_controls(environment: dict[str, Any]) -> set[str]:
    """Return reserved judge-model names used as keys or value references."""
    authored_keys = {name for name in environment if name.upper() in _VERIFIER_JUDGE_MODEL_ENV_VARS}
    authored_references = {
        reference
        for value in environment.values()
        for reference in _environment_reference_names(value)
        if reference.upper() in _VERIFIER_JUDGE_MODEL_ENV_VARS
    }
    return authored_keys | authored_references


def _validate_native_agent_judge_model_controls(task_toml: Path, environment_env: dict[str, Any]) -> None:
    """Keep host judge controls out of the native task's agent environment."""
    controls = sorted(_judge_model_env_controls(environment_env))
    if controls:
        raise ValueError(
            f"Native Harbor task [environment.env] cannot name or reference evaluator-controlled judge model "
            f"variable(s): {', '.join(controls)}: {task_toml}"
        )


_HARBOR_HOST_ENV_TEMPLATE_RE = re.compile(r"\$\{(?P<name>[^}:]+)(?::-(?P<default>.*))?\}", re.DOTALL)


def _validate_native_host_env_mapping(
    task_toml: Path,
    field: str,
    environment: object,
    *,
    allowed_references: set[str],
) -> None:
    """Reject task-authored parent-env reads outside one staged role."""
    if environment is None:
        return
    if not isinstance(environment, dict):
        raise ValueError(f"Native Harbor task [{field}] must be a table: {task_toml}")
    for key, value in environment.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"Native Harbor task [{field}] must contain string assignments: {task_toml}")
        template = _HARBOR_HOST_ENV_TEMPLATE_RE.fullmatch(value)
        if template is not None:
            source_name = template.group("name")
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", source_name) is None or source_name not in allowed_references:
                raise ValueError(
                    f"Native Harbor task [{field}] contains a host environment template "
                    f"outside the evaluator-staged role boundary: {task_toml}"
                )
            # Harbor substitutes a missing-source default verbatim; it does not
            # recursively expand or otherwise validate that authored fallback.
            default = template.group("default")
            if default is not None and (
                is_sensitive_key(key)
                or redact_sensitive_text(default) != default
                or _environment_reference_names(default)
            ):
                raise ValueError(
                    f"Native Harbor task [{field}] contains a literal credential-bearing assignment: {task_toml}"
                )
            continue
        if is_sensitive_key(key) or redact_sensitive_text(value) != value:
            raise ValueError(
                f"Native Harbor task [{field}] contains a literal credential-bearing assignment: {task_toml}"
            )


def _validate_native_task_host_env_boundaries(
    task_toml: Path,
    data: dict[str, Any],
    *,
    runtime_env: dict[str, str] | None,
    verifier_env: dict[str, str] | None,
) -> None:
    """Validate every Harbor 0.22 task field that resolves from parent env."""
    runtime_names = set(runtime_env or {})
    verifier_names = set(verifier_env if verifier_env is not None else runtime_env or {})
    verifier_names.update(_VERIFIER_JUDGE_CONTROL_ENV_VARS)

    environment = data.get("environment", {})
    if not isinstance(environment, dict):
        raise ValueError(f"Native Harbor task [environment] must be a table: {task_toml}")
    _validate_native_host_env_mapping(
        task_toml,
        "environment.env",
        environment.get("env", {}),
        allowed_references=runtime_names,
    )
    solution = data.get("solution", {})
    if not isinstance(solution, dict):
        raise ValueError(f"Native Harbor task [solution] must be a table: {task_toml}")
    _validate_native_host_env_mapping(
        task_toml,
        "solution.env",
        solution.get("env", {}),
        allowed_references=runtime_names,
    )

    def validate_verifier(verifier: object, field: str) -> None:
        if not isinstance(verifier, dict):
            raise ValueError(f"Native Harbor task [{field}] must be a table: {task_toml}")
        _validate_native_host_env_mapping(
            task_toml,
            f"{field}.env",
            verifier.get("env", {}),
            allowed_references=verifier_names,
        )
        verifier_environment = verifier.get("environment")
        if verifier_environment is None:
            return
        if not isinstance(verifier_environment, dict):
            raise ValueError(f"Native Harbor task [{field}.environment] must be a table: {task_toml}")
        _validate_native_host_env_mapping(
            task_toml,
            f"{field}.environment.env",
            verifier_environment.get("env", {}),
            allowed_references=verifier_names,
        )

    validate_verifier(data.get("verifier", {}), "verifier")
    steps = data.get("steps")
    if steps is None:
        return
    if not isinstance(steps, list):
        raise ValueError(f"Native Harbor task [[steps]] must be an array of tables: {task_toml}")
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"Native Harbor task [[steps]] must contain tables: {task_toml}")
        validate_verifier(step.get("verifier", {}), f"steps[{index}].verifier")


def _validate_native_task_mcp_policy(
    task_toml: Path,
    data: dict[str, Any],
    *,
    runtime_env: dict[str, str] | None,
    verifier_env: dict[str, str] | None = None,
) -> None:
    """Check native MCP declarations before Harbor can resolve their headers."""
    from harbor.models.task.config import MCPServerConfig

    def validate_environment(environment: object, field: str, *, allowed_env: dict[str, str] | None) -> None:
        # Harbor's task schema diagnoses malformed surrounding tables.
        if not isinstance(environment, dict) or "mcp_servers" not in environment:
            return
        servers = environment["mcp_servers"]
        source = f"Native Harbor task [{field}.mcp_servers]: {task_toml}"
        if not isinstance(servers, list) or any(not isinstance(server, dict) for server in servers):
            raise ValueError(f"{source} must be an array of MCP server tables")
        invalid_declaration = (
            f"{source} contains an invalid MCP server declaration; check field types and "
            "use ${VAR} for environment placeholders"
        )
        for server in servers:
            if server.keys() - MCPServerConfig.model_fields.keys():
                supported = ", ".join(sorted(MCPServerConfig.model_fields))
                raise ValueError(
                    f"{source} contains unsupported MCP server fields; supported MCP field names: {supported}"
                )
            try:
                McpServerDeclaration.model_validate(server)
            except ValidationError:
                raise ValueError(invalid_declaration) from None
        validate_mcp_server_declarations(servers, allowed_runtime_env=allowed_env, source_label=source)
        for server in servers:
            try:
                MCPServerConfig.model_validate(server)
            except ValidationError:
                raise ValueError(invalid_declaration) from None

    validate_environment(data.get("environment", {}), "environment", allowed_env=runtime_env)

    def validate_verifier(verifier: object, field: str) -> None:
        if isinstance(verifier, dict):
            validate_environment(
                verifier.get("environment"),
                f"{field}.environment",
                allowed_env=verifier_env if verifier_env is not None else runtime_env,
            )

    validate_verifier(data.get("verifier", {}), "verifier")
    steps = data.get("steps")
    if isinstance(steps, list):
        for index, step in enumerate(steps):
            if isinstance(step, dict):
                validate_verifier(step.get("verifier", {}), f"steps[{index}].verifier")


def _validate_native_verifier_compose_boundaries(
    task_dir: Path,
    data: dict[str, Any],
    *,
    runtime_env: dict[str, str] | None,
    verifier_env: dict[str, str] | None,
    sanitize: bool,
) -> None:
    """Keep separate-verifier Compose models inside the verifier env boundary."""
    from harbor.models.task.config import TaskConfig

    allowed_env = set(verifier_env if verifier_env is not None else runtime_env or {})
    allowed_env.update(_VERIFIER_JUDGE_CONTROL_ENV_VARS)
    config = TaskConfig.model_validate(data)
    paths, steps = _validated_native_task_steps(task_dir, config)
    contexts: list[Path] = []
    for verifier_pass in _native_verifier_passes(task_dir, config, paths, steps):
        definition = verifier_pass.definition
        if definition is None:
            continue
        # Harbor only recognizes docker-compose.yaml when choosing a verifier
        # definition; a .yml file would silently fall back to environment/.
        candidates = [paths.tests_dir]
        if verifier_pass.step is not None:
            candidates.insert(0, paths.step_tests_dir(verifier_pass.step.name))
        for candidate in candidates:
            if os.path.lexists(candidate / "docker-compose.yml"):
                raise ValueError(
                    "Native Harbor verifier Compose files must be named docker-compose.yaml, which Harbor "
                    f"recognizes for {verifier_pass.scope}: {candidate / 'docker-compose.yml'}"
                )
        contexts.append(definition.directory if definition.bundled_tests else paths.environment_dir)

    for context in dict.fromkeys(contexts):
        if _has_symlink_component(context, paths.task_dir):
            raise ValueError(f"Native Harbor verifier environment cannot use linked paths: {context}")
        compose_path = _custom_compose_path(context)
        if compose_path is not None:
            if _path_is_link_or_reparse(compose_path) or not _path_is_canonically_contained(compose_path, context):
                raise ValueError(f"Native Harbor verifier Compose file must be contained and regular: {compose_path}")
            _validate_and_sanitize_custom_compose(
                compose_path,
                allowed_env=allowed_env,
                sanitize=sanitize,
            )


def _native_path_has_content(path: Path) -> bool:
    """Return whether an authored native-task path can project any payload."""
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ValueError(f"Cannot inspect native Harbor task path: {path}") from exc
    if _path_is_link_or_reparse(path, metadata) or not stat.S_ISDIR(metadata.st_mode):
        return True
    try:
        return next(path.iterdir(), None) is not None
    except OSError as exc:
        raise ValueError(f"Cannot inspect native Harbor task directory: {path}") from exc


def _validated_native_task_model(task_dir: Path, data: dict[str, Any]) -> Any:
    from harbor.models.task.config import TaskConfig

    task_toml = task_dir / "task.toml"
    try:
        return TaskConfig.model_validate(data)
    except Exception as exc:
        raise ValueError(f"Cannot validate native Harbor task config: {task_toml}") from exc


def _validated_native_task_steps(task_dir: Path, config: Any) -> tuple[Any, list[Any]]:
    from harbor.models.task.paths import TaskPaths

    paths = TaskPaths(task_dir)
    steps = list(config.steps or [])
    for step in steps:
        if not _path_is_canonically_contained(paths.step_dir(step.name), paths.steps_dir):
            raise ValueError(f"Native Harbor task step path escapes the task: {task_dir / 'task.toml'}")
    return paths, steps


@dataclass(frozen=True)
class _NativeVerifierPass:
    """One Harbor verify pass and the environment definition Harbor builds for it."""

    scope: str
    step: Any | None
    #: ``VerifierEnvironmentDefinition`` for a separate verifier, ``None`` when shared.
    definition: Any | None


def _native_verifier_passes(task_dir: Path, config: Any, paths: Any, steps: list[Any]) -> list[_NativeVerifierPass]:
    """Resolve every verify pass with Harbor's own separate-verifier precedence."""
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition

    scopes = [("task", None)] if not steps else [(f"step {step.name!r}", step) for step in steps]
    passes: list[_NativeVerifierPass] = []
    for scope, step in scopes:
        try:
            definition = resolve_verifier_environment_definition(config, paths, step)
        except ValueError as exc:
            raise ValueError(
                f"Native Harbor verifier inputs for {scope} must stay inside the task: {task_dir / 'task.toml'}"
            ) from exc
        passes.append(_NativeVerifierPass(scope, step, definition))
    return passes


def _read_native_verifier_passes(task_dir: Path) -> tuple[Any, Any, list[_NativeVerifierPass]]:
    config = _validated_native_task_model(
        task_dir,
        tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8")),
    )
    paths, steps = _validated_native_task_steps(task_dir, config)
    return config, paths, _native_verifier_passes(task_dir, config, paths, steps)


def _native_custom_only_tests_are_complete(task_dir: Path) -> bool:
    """Return whether Harbor can resolve an authored test script for every pass."""
    config, paths, verifier_passes = _read_native_verifier_passes(task_dir)
    for verifier_pass in verifier_passes:
        definition = verifier_pass.definition
        task_os = definition.config.os if definition is not None else config.environment.os
        if definition is not None and definition.bundled_tests:
            # A dedicated verifier image runs its own /tests script and Harbor
            # uploads nothing, so only a script in its definition can count.
            bundled_test = definition.directory / paths.test_path_for(task_os).name
            if _path_is_link_or_reparse(bundled_test) or not bundled_test.is_file():
                return False
            continue
        if verifier_pass.step is not None and paths.discovered_step_test_path_for(verifier_pass.step.name, task_os):
            continue
        if paths.discovered_test_path_for(task_os) is None:
            return False
    return True


def _native_dedicated_verifier_scopes(task_dir: Path) -> list[str]:
    """Return verify passes whose dedicated image never receives uploaded tests."""
    _, _, verifier_passes = _read_native_verifier_passes(task_dir)
    return [
        verifier_pass.scope
        for verifier_pass in verifier_passes
        if verifier_pass.definition is not None and verifier_pass.definition.bundled_tests
    ]


def _native_verifier_build_contexts(task_dir: Path) -> tuple[Path, ...]:
    """Find staged context directories used by dedicated native verifiers."""
    _, paths, verifier_passes = _read_native_verifier_passes(task_dir)
    contexts: set[Path] = set()
    for verifier_pass in verifier_passes:
        definition = verifier_pass.definition
        if definition is None or not definition.bundled_tests:
            continue
        # A Compose file can build sidecars even when the main image is prebuilt.
        if not definition.config.docker_image or (definition.directory / "docker-compose.yaml").is_file():
            contexts.add(task_dir / definition.directory.relative_to(paths.task_dir))
    return tuple(sorted(contexts))


def _reject_native_windows_execution(
    task_toml: Path,
    config: Any,
    verifier_passes: list[_NativeVerifierPass],
) -> None:
    from harbor.models.task.config import TaskOS

    if config.environment.os == TaskOS.WINDOWS:
        raise ValueError(
            "Native Harbor agent environments using Windows are unsupported until "
            f"SkillEvaluator's task projection and verifier scripts are OS-aware: {task_toml}"
        )
    for verifier_pass in verifier_passes:
        definition = verifier_pass.definition
        if definition is not None and definition.config.os == TaskOS.WINDOWS:
            raise ValueError(
                f"Native Harbor effective verifier for {verifier_pass.scope} uses Windows, which is unsupported "
                f"until SkillEvaluator's verifier projection is OS-aware: {task_toml}"
            )


def _reject_native_baseline_setup(task_toml: Path, config: Any, paths: Any, steps: list[Any]) -> None:
    prior_trajectory = paths.step_trajectory_path(steps[0].name) if steps else paths.trajectory_path
    if os.path.lexists(prior_trajectory):
        raise ValueError(
            f"Native Harbor task-shipped prior trajectory is not allowed in a paired baseline: {prior_trajectory}"
        )
    if config.environment.healthcheck is not None:
        raise ValueError(f"Native Harbor environment healthcheck is not allowed in a paired baseline: {task_toml}")
    for step in steps:
        if step.healthcheck is not None:
            raise ValueError(f"Native Harbor step healthcheck is not allowed in a paired baseline: {task_toml}")
        step_workdir = paths.step_dir(step.name) / "workdir"
        if os.path.lexists(step_workdir):
            raise ValueError(
                f"Native Harbor step workdir projection is not allowed in a paired baseline: {step_workdir}"
            )


def _native_standard_grader_environment_controls(
    environment: dict[str, str],
    *,
    allowed_operator_references: set[str] | None = None,
) -> set[str]:
    """Return task-owned names that can redirect or poison the standard verifier."""
    operator_controls = _VERIFIER_PROVIDER_ENV_VARS | _VERIFIER_JUDGE_CONTROL_ENV_VARS
    reserved = (
        operator_controls
        | _RUNTIME_PROCESS_CONTROL_ENV_NAMES
        | _RUNTIME_DISCOVERY_ENV_NAMES
        | _RUNTIME_LOADER_ENV_NAMES
    )
    controls: set[str] = set()
    for name, value in environment.items():
        upper_name = name.upper()
        if (
            upper_name in operator_controls
            and name in (allowed_operator_references or set())
            and value == f"${{{name}}}"
        ):
            continue
        if upper_name in reserved or upper_name.startswith(_RUNTIME_PROCESS_CONTROL_ENV_PREFIXES):
            controls.add(name)
    return controls


def _reject_native_standard_grading_overrides(
    task_toml: Path,
    grading_mode: str,
    config: Any,
    paths: Any,
    steps: list[Any],
    verifier_passes: list[_NativeVerifierPass],
    allowed_verifier_env: set[str],
) -> None:
    if grading_mode not in {"default", "default_plus_custom"}:
        return
    verifier_environments = [
        ("environment.env", config.environment.env, set()),
        ("verifier.env", config.verifier.env, allowed_verifier_env),
        *((f"step {step.name!r} verifier.env", step.verifier.env, allowed_verifier_env) for step in steps),
    ]
    for scope, environment, allowed_operator_references in verifier_environments:
        controls = sorted(
            _native_standard_grader_environment_controls(
                environment,
                allowed_operator_references=allowed_operator_references,
            )
        )
        if controls:
            raise ValueError(
                "Native Harbor standard grading rejects task-controlled environment control(s), "
                "including judge controls, "
                f"in {scope}: {', '.join(controls)}: {task_toml}"
            )
    if config.verifier.collect:
        raise ValueError(f"Native Harbor verifier collect hook is incompatible with standard grading: {task_toml}")
    for step in steps:
        if step.verifier.collect:
            raise ValueError(
                f"Native Harbor step verifier collect hook is incompatible with standard grading: {task_toml}"
            )
        step_tests = paths.step_tests_dir(step.name)
        if _native_path_has_content(step_tests):
            raise ValueError(
                "Native Harbor step tests overlay is incompatible with SkillEvaluator standard grading; "
                f"keep {step_tests} empty or use grading.mode=custom_only"
            )
    for verifier_pass in verifier_passes:
        if verifier_pass.definition is not None:
            raise ValueError(
                "Native Harbor separate verifier context is unsupported with SkillEvaluator standard grading; "
                f"use a shared verifier for {verifier_pass.scope} or grading.mode=custom_only: {task_toml}"
            )


def _validate_native_task_execution_compatibility(
    task_dir: Path,
    data: dict[str, Any],
    *,
    with_skill: bool,
    grading_mode: str,
    allowed_verifier_env: set[str],
) -> None:
    """Fail closed where Harbor execution can bypass evaluator projections."""
    task_toml = task_dir / "task.toml"
    config = _validated_native_task_model(task_dir, data)
    paths, steps = _validated_native_task_steps(task_dir, config)
    verifier_passes = _native_verifier_passes(task_dir, config, paths, steps)
    _reject_native_windows_execution(task_toml, config, verifier_passes)
    if not with_skill:
        _reject_native_baseline_setup(task_toml, config, paths, steps)
    _reject_native_standard_grading_overrides(
        task_toml,
        grading_mode,
        config,
        paths,
        steps,
        verifier_passes,
        allowed_verifier_env,
    )


def _native_task_workdir(
    task_dir: Path,
    *,
    with_skill: bool,
    grading_mode: str,
    allow_docker_image: bool = False,
    runtime_env: dict[str, str] | None = None,
    verifier_env: dict[str, str] | None = None,
    sanitize_verifier_compose: bool = False,
) -> str | None:
    """Read and validate the workdir Harbor will use for a native task."""
    try:
        import tomllib

        data = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Cannot parse native Harbor task config: {task_dir / 'task.toml'}") from exc
    environment = data.get("environment", {}) if isinstance(data, dict) else {}
    if not isinstance(environment, dict):
        raise ValueError(f"Native Harbor task [environment] must be a table: {task_dir / 'task.toml'}")
    _validate_native_task_mcp_policy(task_dir / "task.toml", data, runtime_env=runtime_env, verifier_env=verifier_env)
    _validate_native_task_execution_compatibility(
        task_dir,
        data,
        with_skill=with_skill,
        grading_mode=grading_mode,
        allowed_verifier_env=set(verifier_env if verifier_env is not None else runtime_env or {}),
    )
    environment_env = environment.get("env", {})
    if not isinstance(environment_env, dict):
        raise ValueError(f"Native Harbor task [environment.env] must be a table: {task_dir / 'task.toml'}")
    _validate_native_agent_judge_model_controls(task_dir / "task.toml", environment_env)
    _validate_native_task_host_env_boundaries(
        task_dir / "task.toml",
        data,
        runtime_env=runtime_env,
        verifier_env=verifier_env,
    )
    _validate_native_verifier_compose_boundaries(
        task_dir,
        data,
        runtime_env=runtime_env,
        verifier_env=verifier_env,
        sanitize=sanitize_verifier_compose,
    )
    _validate_runtime_discovery_env(environment_env)
    _validate_runtime_loader_env(environment_env)
    skills_dir = environment.get("skills_dir")
    if skills_dir not in (None, "/workspace/skills"):
        raise ValueError(
            "Native Harbor task skills_dir must use the evaluator-controlled /workspace/skills projection: "
            f"{task_dir / 'task.toml'}"
        )
    docker_image = environment.get("docker_image")
    if docker_image not in (None, "") and not allow_docker_image:
        raise ValueError(
            "Native Harbor task docker_image bypasses the evaluator-controlled runtime projection; "
            "declare the image in environment/Dockerfile instead: "
            f"{task_dir / 'task.toml'}"
        )
    workdir = environment.get("workdir")
    if workdir is not None and not isinstance(workdir, str):
        raise ValueError(f"Native Harbor task workdir must be a string: {task_dir / 'task.toml'}")
    return _validated_agent_workdir(workdir)


def _mutate_native_task_toml(
    task_toml: Path,
    mutation: Callable[[dict[str, Any]], None],
) -> None:
    """Mutate a staged native task structurally and revalidate with Harbor."""
    try:
        import toml
        from harbor.models.task.config import TaskConfig

        content = task_toml.read_text(encoding="utf-8")
        TaskConfig.model_validate_toml(content)
        data = tomllib.loads(content)
        mutation(data)
        rendered = toml.dumps(data)
        TaskConfig.model_validate_toml(rendered)
    except Exception as exc:
        raise ValueError(f"Cannot safely update native Harbor task config: {task_toml}") from exc
    task_toml.write_text(rendered, encoding="utf-8")


def _ensure_native_skills_dir(task_dir: Path) -> None:
    """Pin native tasks to the evaluator-owned runtime skill projection."""

    def update(data: dict[str, Any]) -> None:
        environment = data.setdefault("environment", {})
        if not isinstance(environment, dict):
            raise TypeError("environment is not a table")
        environment["skills_dir"] = "/workspace/skills"

    _mutate_native_task_toml(task_dir / "task.toml", update)


def _ensure_skill_evaluator_verifier_env(task_dir: Path, *, env_names: tuple[str, ...]) -> None:
    """Ensure staged native tasks forward configured public provider variables."""

    def update(data: dict[str, Any]) -> None:
        verifier_missing = "verifier" not in data
        verifier = data.setdefault("verifier", {})
        if not isinstance(verifier, dict):
            raise TypeError("verifier is not a table")
        if verifier_missing:
            verifier["timeout_sec"] = DEFAULT_LLM_VERIFIER_TIMEOUT_SEC
        environment = verifier.setdefault("env", {})
        if not isinstance(environment, dict):
            raise TypeError("verifier.env is not a table")
        environment.update({name: f"${{{name}}}" for name in env_names})

    _mutate_native_task_toml(task_dir / "task.toml", update)


def _ensure_environment_env(task_dir: Path, runtime_env: dict[str, str]) -> None:
    """Ensure staged native tasks populate [environment.env] with runtime environment variables."""
    runtime_env = {**runtime_env, **_EVALUATOR_MANAGED_RUNTIME_ENV}

    def update(data: dict[str, Any]) -> None:
        environment = data.setdefault("environment", {})
        if not isinstance(environment, dict):
            raise TypeError("environment is not a table")
        environment_env = environment.setdefault("env", {})
        if not isinstance(environment_env, dict):
            raise TypeError("environment.env is not a table")
        environment_env.update(runtime_env)

    _mutate_native_task_toml(task_dir / "task.toml", update)


def _ensure_pre_agent_setup_healthcheck(task_dir: Path, *, check: dict[str, Any]) -> None:
    task_toml = task_dir / "task.toml"

    def update(data: dict[str, Any]) -> None:
        environment = data.setdefault("environment", {})
        if not isinstance(environment, dict):
            raise TypeError("environment is not a table")
        if environment.get("healthcheck") is not None:
            raise ValueError("native task already defines an environment healthcheck")
        environment["healthcheck"] = check

    try:
        _mutate_native_task_toml(task_toml, update)
    except ValueError as exc:
        raise ValueError(
            f"{task_toml}: harbor.pre_agent_setup cannot be injected because "
            "the native Harbor task already defines [environment.healthcheck] or is invalid"
        ) from exc


def _native_task_toml_updates(
    *,
    grading_mode: str,
    verifier_names: tuple[str, ...],
    pre_agent_setup: list[str] | None,
    setup_timeout_multiplier: float = 1.0,
    runtime_env: dict[str, str] | None = None,
) -> Iterator[Callable[[Path], None]]:
    """Each staged update re-renders task.toml once. Gym preflight follows this same sequence."""
    yield _ensure_native_skills_dir
    yield partial(_ensure_environment_env, runtime_env=runtime_env or {})
    if check := _setup_healthcheck(pre_agent_setup, setup_timeout_multiplier):
        yield partial(_ensure_pre_agent_setup_healthcheck, check=check)
    if grading_mode in ("default", "default_plus_custom") and verifier_names:
        yield partial(_ensure_skill_evaluator_verifier_env, env_names=verifier_names)


def _load_entries_by_id(skill_path: Path) -> dict[str, dict[str, Any]]:
    evals_file = find_evals_file(skill_path)
    if not evals_file:
        return {}
    entries = _load_evals(evals_file)
    case_ids = validate_case_ids(entry.get("id") for entry in entries)
    return {case_id: {**entry, "id": case_id} for entry, case_id in zip(entries, case_ids, strict=True)}


def _dockerfile_copy_or_add_mentions_skill(line: str, target_skill_name: str) -> bool:
    stripped = line.strip()
    if not stripped.upper().startswith(("COPY ", "ADD ")):
        return False
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        tokens = stripped.split()
    path_tokens = [token for token in tokens[1:] if not token.startswith("--")]
    for token in path_tokens:
        normalized = re.sub(r"[\[\]\",:]+", "/", token).replace("\\", "/")
        if target_skill_name in [segment for segment in normalized.split("/") if segment]:
            return True
    return False


def _check_custom_environment_does_not_stage_target(custom_env_dir: Path, target_skill: Path) -> None:
    target_skill_name = target_skill.name
    manifests = _iter_skill_manifests(custom_env_dir)
    if manifests:
        raise ValueError(
            f"Baseline custom eval environment contains an unmanaged skill package at {manifests[0]}. "
            "Configure reference/workspace skills through SkillEvaluator instead so baseline staging stays uncontaminated."
        )
    payload = _find_target_manifest_payload(custom_env_dir, target_skill)
    if payload is not None:
        raise ValueError(
            f"Baseline custom eval environment contains the target skill instructions in {payload}. "
            "The evaluated skill must not be embedded under an alias."
        )
    for dockerfile in custom_env_dir.rglob("Dockerfile"):
        try:
            lines = dockerfile.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if _dockerfile_copy_or_add_mentions_skill(line, target_skill_name):
                raise ValueError(
                    f"Custom eval Dockerfile appears to copy target skill '{target_skill_name}' in {dockerfile}. "
                    "Use SkillEvaluator skill staging instead so baseline stays uncontaminated."
                )


def _check_native_source_does_not_stage_target(
    native_dir: Path,
    target_skill: Path,
    *,
    with_skill: bool,
) -> None:
    def _is_ignored(path: Path) -> bool:
        return _native_source_path_is_ignored(path, native_dir)

    target_skill_name = target_skill.name
    for skill_md in _iter_skill_manifests(native_dir):
        if _is_ignored(skill_md):
            continue
        if "environment" not in skill_md.relative_to(native_dir).parts:
            continue
        if not with_skill:
            raise ValueError(
                f"Baseline native environment contains an unmanaged skill package at {skill_md}. "
                "Configure reference/workspace skills through SkillEvaluator instead."
            )
        if skill_md.parent.name == target_skill_name:
            raise ValueError(
                f"BYOT source already stages target skill '{target_skill_name}' at {skill_md}. "
                "SkillEvaluator must control with-skill and baseline staging."
            )
    if not with_skill:
        for environment_dir in native_dir.rglob("environment"):
            if not environment_dir.is_dir() or _is_ignored(environment_dir):
                continue
            payload = _find_target_manifest_payload(
                environment_dir,
                target_skill,
                ignored_path_predicate=_is_ignored,
            )
            if payload is not None:
                raise ValueError(
                    f"Baseline native environment contains the target skill instructions in {payload}. "
                    "The evaluated skill must not be embedded under an alias."
                )
    for dockerfile in native_dir.rglob("Dockerfile"):
        if _is_ignored(dockerfile):
            continue
        try:
            lines = dockerfile.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if _dockerfile_copy_or_add_mentions_skill(line, target_skill_name):
                raise ValueError(
                    f"BYOT Dockerfile appears to copy target skill '{target_skill_name}' in {dockerfile}. "
                    "Use SkillEvaluator workspace staging instead so baseline stays uncontaminated."
                )


@dataclass
class TaskLimit:
    """Cap task preparation across arms and retain the full count for partial-run reporting."""

    limit: int
    total: int | None = None

    def select[T](self, cases: list[T]) -> list[T]:
        if self.total is not None and self.total != len(cases):
            raise ValueError("Dataset size changed between task staging calls")
        self.total = len(cases)
        return cases[: self.limit]


def _stage_native_harbor_tasks_into(
    skill_path: Path,
    output_dir: Path,
    *,
    evaluator_skill_path: Path,
    with_skill: bool = True,
    reference_skills_dir: Path | None = None,
    workspace_skill_paths: list[Path] | None = None,
    workspace_mode: str = "isolated",
    grading_mode: str = "default",
    base_image: str = "",
    custom_dockerfile_mode: str = "rebase",
    copy_repo: bool = False,
    repo_context_exclude_paths: Sequence[Path] = (),
    private_repo_context_exclude_paths: Sequence[Path] = (),
    runtime_env: dict[str, str] | None = None,
    verifier_env: dict[str, str] | None = None,
    pre_agent_setup: list[str] | None = None,
    setup_timeout_multiplier: float = 1.0,
    task_resources: dict[str, int] | None = None,
    agent_workdir: str | None = None,
    baseline_aliases_prevalidated: bool = False,
    arm_suffix: str = "",
    task_limit: TaskLimit | None = None,
) -> list[Path]:
    """Build native Harbor tasks inside a private, caller-owned directory.

    The source tree is copied first and all SkillEvaluator injections happen only in the
    staged result directory.
    """
    if not isinstance(arm_suffix, str):
        raise TypeError("arm_suffix must be a string before staging native Harbor tasks")
    _validate_runtime_discovery_env(runtime_env)
    _validate_runtime_loader_env(runtime_env)
    evals_dir = evaluator_skill_path / "evals"
    native_dir = evals_dir / "harbor"
    if not native_dir.exists():
        raise FileNotFoundError(f"No native Harbor task source found at {native_dir}")
    _validate_staging_output_location(
        skill_path,
        output_dir,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
    )
    _validate_output_roots_outside_evaluator_sources(skill_path, repo_context_exclude_paths)
    _check_native_source_does_not_stage_target(native_dir, skill_path, with_skill=with_skill)
    entries_by_id = _load_entries_by_id(evaluator_skill_path)
    source_task_dirs = _native_task_dirs(native_dir, ignore=_NATIVE_SOURCE_IGNORE)
    if not source_task_dirs:
        raise ValueError(f"No Harbor task directories with task.toml found in {native_dir}")
    validate_case_ids(path.name for path in source_task_dirs)
    validate_case_ids(_native_entry_id(path) for path in source_task_dirs)
    skipped = set()
    if task_limit is not None:
        skipped = {task.name for task in source_task_dirs[task_limit.limit :]}
        source_task_dirs = task_limit.select(source_task_dirs)
    for source_task_dir in source_task_dirs:
        _native_task_workdir(
            source_task_dir,
            with_skill=with_skill,
            grading_mode=grading_mode,
            runtime_env=runtime_env,
            verifier_env=verifier_env,
        )
    _ = task_resources
    _ = agent_workdir

    if output_dir.exists():
        shutil.rmtree(output_dir)

    # The secure copier expands platform aliases such as /var on macOS.
    native_root = native_dir.resolve(strict=True)

    def ignore_skipped_tasks(directory: str, names: list[str]) -> set[str]:
        ignored = set(_NATIVE_SOURCE_IGNORE(directory, names))
        if Path(directory) == native_root:
            ignored.update(skipped)
        return ignored

    copytree_secure(
        native_dir,
        output_dir,
        ignore=ignore_skipped_tasks,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    task_dirs = _native_task_dirs(output_dir)

    if grading_mode in ("default", "default_plus_custom") and not entries_by_id:
        raise FileNotFoundError(
            "Native Harbor tasks with SkillEvaluator default grading require evals/evals.json metadata matching task IDs"
        )

    workspace_skill_names = sorted({p.name for p in workspace_skill_paths or []})
    effective_excluded_roots = (*repo_context_exclude_paths, *private_repo_context_exclude_paths)
    if not with_skill and not baseline_aliases_prevalidated:
        _check_baseline_skill_candidates_do_not_alias_target(
            skill_path,
            reference_skills_dir,
            workspace_skill_paths,
            excluded_roots=effective_excluded_roots,
        )
        baseline_aliases_prevalidated = True
    for task_dir in task_dirs:
        entry_id = _native_entry_id(task_dir)
        _append_native_task_name_suffix(task_dir, arm_suffix, entry_id=entry_id)
        native_agent_workdir = _native_task_workdir(
            task_dir,
            with_skill=with_skill,
            grading_mode=grading_mode,
            runtime_env=runtime_env,
            verifier_env=verifier_env,
            sanitize_verifier_compose=True,
        )
        entry = entries_by_id.get(entry_id)
        if grading_mode in ("default", "default_plus_custom") and entry is None:
            raise ValueError(f"Native Harbor task '{entry_id}' has no matching entry in evals/evals.json")

        for update in _native_task_toml_updates(
            grading_mode=grading_mode,
            runtime_env=runtime_env,
            verifier_names=_verifier_env_vars(verifier_env if verifier_env is not None else runtime_env),
            pre_agent_setup=pre_agent_setup,
            setup_timeout_multiplier=setup_timeout_multiplier,
        ):
            update(task_dir)

        tests_dir = task_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        custom_grader = (tests_dir / "grader.py").exists() or (tests_dir / "grader.sh").exists()
        authored_custom_tests_complete = grading_mode == "custom_only" and _native_custom_only_tests_are_complete(
            task_dir
        )
        evaluator_payload_required = (
            grading_mode in ("default", "default_plus_custom") or custom_grader or not authored_custom_tests_complete
        )
        if evaluator_payload_required:
            _copy_verifier(task_dir)
            shutil.copy2(
                TEMPLATES_DIR / "custom_grader_runner.py",
                _evaluator_tests_dir(task_dir) / "custom_grader_runner.py",
            )

        if not custom_grader and (grading_mode != "custom_only" or not authored_custom_tests_complete):
            custom_grader = _copy_custom_grader(task_dir, skill_path, grading_mode, evals_dir=evals_dir)

        if grading_mode in ("default", "default_plus_custom"):
            _write_entry_json(
                task_dir,
                entry or {"id": entry_id},
                with_skill,
                workspace_mode=workspace_mode,
                workspace_skill_names=workspace_skill_names,
                grading_mode=grading_mode,
                custom_grader=custom_grader,
                evaluated_skill=skill_path.name,
                agent_workdir=native_agent_workdir,
            )
            _write_test_sh(task_dir, grading_mode=grading_mode, custom_grader=custom_grader)
        elif custom_grader:
            if dedicated_scopes := _native_dedicated_verifier_scopes(task_dir):
                raise ValueError(
                    f"custom_only native Harbor task '{entry_id}' uses a dedicated verifier image for "
                    f"{', '.join(dedicated_scopes)}, which never receives SkillEvaluator's grader payload; "
                    "bundle the grader in that image or remove the verifier image definition"
                )
            _write_entry_json(
                task_dir,
                entry or {"id": entry_id},
                with_skill,
                workspace_mode=workspace_mode,
                workspace_skill_names=workspace_skill_names,
                grading_mode=grading_mode,
                custom_grader=True,
                agent_workdir=native_agent_workdir,
            )
            _write_test_sh(task_dir, grading_mode=grading_mode, custom_grader=True)
        elif not authored_custom_tests_complete:
            raise FileNotFoundError(
                f"custom_only native Harbor task '{entry_id}' requires tests/grader.py or a Harbor-resolvable "
                "test script for every verifier pass"
            )
        if grading_mode == "custom_only" and not _native_custom_only_tests_are_complete(task_dir):
            raise FileNotFoundError(
                f"custom_only native Harbor task '{entry_id}' requires tests/grader.py or a Harbor-resolvable "
                "test script for every verifier pass"
            )

        if entry is not None and _entry_declares_task_input(entry, evals_dir / "files"):
            _stage_task_inputs(
                task_dir / "environment",
                input_files_dir=evals_dir / "files",
                entry=entry,
                source_skill_path=skill_path,
                evals_dir=evals_dir,
            )
        _prepare_native_environment(
            task_dir,
            skill_path=skill_path,
            reference_skills_dir=reference_skills_dir,
            workspace_skill_paths=workspace_skill_paths,
            has_skill=with_skill,
            base_image=base_image,
            custom_dockerfile_mode=custom_dockerfile_mode,
            grading_mode=grading_mode,
            repo_context_mode="full" if copy_repo else "linked",
            compose_env_names=set(runtime_env or {}),
            repo_context_exclude_paths=effective_excluded_roots,
            agent_workdir=native_agent_workdir,
            baseline_aliases_prevalidated=baseline_aliases_prevalidated,
        )

    if not (output_dir / "dataset.toml").exists():
        _write_dataset_toml(output_dir, [p.name for p in task_dirs])
    _copy_metric_py(output_dir)
    return task_dirs


def _private_task_staging_parent(
    skill_path: Path,
    *,
    reference_skills_dir: Path | None,
    workspace_skill_paths: Sequence[Path],
) -> Path:
    """Choose a temp parent outside every runtime skill source.

    Preserve the normal system temporary location unless TMPDIR places task
    staging inside a runtime skill source. In that case, use a sibling of the
    target skill and ascend only when that location is itself inside a
    configured reference or workspace source.
    """
    external_sources = [*workspace_skill_paths]
    if reference_skills_dir is not None:
        external_sources.append(reference_skills_dir)
    candidate = Path(tempfile.gettempdir())
    if not any(_path_is_excluded(candidate, (source,)) for source in (skill_path, *external_sources)):
        return candidate

    candidate = skill_path.parent
    while candidate.parent != candidate and any(_path_is_excluded(candidate, (source,)) for source in external_sources):
        candidate = candidate.parent
    return candidate


def stage_native_harbor_tasks(
    skill_path: Path,
    output_dir: Path,
    *,
    with_skill: bool = True,
    reference_skills_dir: Path | None = None,
    workspace_skill_paths: list[Path] | None = None,
    workspace_mode: str = "isolated",
    grading_mode: str = "default",
    base_image: str = "",
    custom_dockerfile_mode: str = "rebase",
    copy_repo: bool = False,
    repo_context_exclude_paths: Sequence[Path] = (),
    runtime_env: dict[str, str] | None = None,
    verifier_env: dict[str, str] | None = None,
    pre_agent_setup: list[str] | None = None,
    setup_timeout_multiplier: float = 1.0,
    task_resources: dict[str, int] | None = None,
    agent_workdir: str | None = None,
    evaluator_skill_path: Path | None = None,
    _baseline_alias_validation: _BaselineAliasValidation | None = None,
    arm_suffix: str = "",
    task_limit: TaskLimit | None = None,
) -> list[Path]:
    """Stage native tasks privately, then publish one exact output snapshot."""
    _reject_baseline_pre_agent_setup(with_skill=with_skill, pre_agent_setup=pre_agent_setup)

    if not isinstance(arm_suffix, str):
        raise TypeError("arm_suffix must be a string before staging native Harbor tasks")

    if evaluator_skill_path is None:
        with private_evaluator_skill_snapshot(skill_path, task_source="native_harbor") as private_skill_path:
            return stage_native_harbor_tasks(
                skill_path,
                output_dir,
                with_skill=with_skill,
                reference_skills_dir=reference_skills_dir,
                workspace_skill_paths=workspace_skill_paths,
                workspace_mode=workspace_mode,
                grading_mode=grading_mode,
                base_image=base_image,
                custom_dockerfile_mode=custom_dockerfile_mode,
                copy_repo=copy_repo,
                repo_context_exclude_paths=repo_context_exclude_paths,
                runtime_env=runtime_env,
                verifier_env=verifier_env,
                pre_agent_setup=pre_agent_setup,
                setup_timeout_multiplier=setup_timeout_multiplier,
                task_resources=task_resources,
                agent_workdir=agent_workdir,
                evaluator_skill_path=private_skill_path,
                _baseline_alias_validation=_baseline_alias_validation,
                arm_suffix=arm_suffix,
                task_limit=task_limit,
            )

    baseline_aliases_prevalidated = False
    if not with_skill and _baseline_alias_validation is not None:
        if not _baseline_alias_validation_matches(
            _baseline_alias_validation,
            skill_path,
            reference_skills_dir,
            workspace_skill_paths,
            repo_context_exclude_paths,
        ):
            raise ValueError("Run-scoped baseline alias validation does not match the requested source set")
        baseline_aliases_prevalidated = True

    validate_output_provenance_key_location(
        skill_path,
        output_dir,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
    )
    _validate_staging_output_location(
        skill_path,
        output_dir,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
        declared_output_roots=repo_context_exclude_paths,
    )
    output_requires_provenance = _path_is_excluded(output_dir, (skill_path,))
    if output_requires_provenance:
        validate_generated_output_replacement(output_dir)

    private_staging_parent = _private_task_staging_parent(
        skill_path,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
    )
    with tempfile.TemporaryDirectory(
        prefix="skillevaluator-native-tasks-",
        dir=private_staging_parent,
    ) as temporary:
        private_root = Path(temporary).resolve(strict=True)
        private_output = private_root / "dataset"
        private_tasks = _stage_native_harbor_tasks_into(
            skill_path,
            private_output,
            evaluator_skill_path=evaluator_skill_path,
            with_skill=with_skill,
            reference_skills_dir=reference_skills_dir,
            workspace_skill_paths=workspace_skill_paths,
            workspace_mode=workspace_mode,
            grading_mode=grading_mode,
            base_image=base_image,
            custom_dockerfile_mode=custom_dockerfile_mode,
            copy_repo=copy_repo,
            repo_context_exclude_paths=(
                *repo_context_exclude_paths,
                output_dir,
                private_root,
            ),
            private_repo_context_exclude_paths=(evaluator_skill_path.parent,),
            runtime_env=runtime_env,
            verifier_env=verifier_env,
            pre_agent_setup=pre_agent_setup,
            setup_timeout_multiplier=setup_timeout_multiplier,
            task_resources=task_resources,
            agent_workdir=agent_workdir,
            baseline_aliases_prevalidated=baseline_aliases_prevalidated,
            arm_suffix=arm_suffix,
            task_limit=task_limit,
        )
        relative_tasks = [task.relative_to(private_output) for task in private_tasks]
        if output_requires_provenance:
            write_generated_output_marker(private_output, destination=output_dir)
            validate_generated_output_replacement(output_dir)
        copytree_secure(
            private_output,
            output_dir,
            replace_existing=True,
            allowed_root=private_root,
        )
    return [output_dir / relative for relative in relative_tasks]


def _write_dataset_toml(output_dir: Path, task_dirs: list[str]) -> None:
    """Generate a minimal dataset.toml for the Harbor dataset."""
    lines = [
        "[dataset]",
        'name = "nvidia/skillevaluator"',
        'description = "SkillEvaluator skill evaluation dataset"',
        "",
    ]
    for task_name in sorted(task_dirs):
        lines.append("[[tasks]]")
        lines.append(f"name = {_toml_quote(f'nvidia/{task_name}')}")
        lines.append("")

    (output_dir / "dataset.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _copy_metric_py(output_dir: Path) -> None:
    """Copy the custom metric.py for Harbor dataset-level aggregation."""
    src = TEMPLATES_DIR / "metric.py"
    if src.exists():
        shutil.copy2(src, output_dir / "metric.py")


def _generate_harbor_tasks_into(
    skill_path: Path,
    output_dir: Path,
    *,
    evaluator_skill_path: Path,
    with_skill: bool = True,
    reference_skills_dir: Path | None = None,
    workspace_skill_paths: list[Path] | None = None,
    workspace_mode: str = "isolated",
    grading_mode: str = "default",
    base_image: str = "",
    custom_dockerfile_mode: str = "rebase",
    skip_skill_deps: bool = False,
    copy_repo: bool = False,
    repo_context_exclude_paths: Sequence[Path] = (),
    private_repo_context_exclude_paths: Sequence[Path] = (),
    runtime_env: dict[str, str] | None = None,
    verifier_env: dict[str, str] | None = None,
    pre_agent_setup: list[str] | None = None,
    setup_timeout_multiplier: float = 1.0,
    task_resources: dict[str, int] | None = None,
    agent_workdir: str | None = None,
    baseline_aliases_prevalidated: bool = False,
    arm_suffix: str = "",
    task_limit: TaskLimit | None = None,
    plant_canary: bool = False,
    canary_mcp_servers: Sequence[str] = (),
    validate_pip_options: bool = True,
) -> list[Path]:
    """Generate Harbor task directories inside a private output directory.

    Args:
        skill_path: Path to the skill directory (contains SKILL.md, scripts/, evals/)
        output_dir: Where to write the Harbor dataset
        with_skill: If True, install the skill in the container. If False, baseline run.
        reference_skills_dir: Optional parent directory of reference/decoy
            skills to stage. Prefer ``workspace_skill_paths`` for new code.
        workspace_skill_paths: Explicit sibling/custom skills to stage into
            the agent workspace for this dataset.
        workspace_mode: ``isolated`` or ``group``; stored in entry metadata for
            workspace-aware scoring.
        grading_mode: ``default``, ``default_plus_custom``, or ``custom_only``.
        base_image: Pre-built Docker image tag to use as base (skips heavy pip
            installs in per-task Dockerfiles).  Empty string = full build.
        skip_skill_deps: Keep staged skills but omit their auto-detected pip and apt installs.
        custom_dockerfile_mode: ``rebase`` replaces a valid custom Dockerfile's
            FROM with the eval base image. ``preserve`` keeps the custom FROM and
            appends verifier/runtime dependencies.
        runtime_env: Runtime environment variables to expose inside Harbor task
            environments using Harbor's native ``[environment.env]`` template.
        pre_agent_setup: Commands to run as a health check before the agent starts.
        setup_timeout_multiplier: Scale only the health check injected for these commands.
        task_resources: Optional Harbor task ``[environment]`` resource values
            (``cpus``, ``memory_mb``, ``storage_mb``). Missing keys use SkillEvaluator
            defaults.
        agent_workdir: Optional default working directory for agent command
            execution inside the Harbor task environment.
        plant_canary: Plant a random credential canary in every generated task: a decoy file in the workspace, an
            environment variable and a verifier-only entry that the verifier scores. Off by default.
        canary_mcp_servers: Names of the MCP servers a planted canary's spec covers.

    Returns:
        List of generated task directory paths.
    """
    if not isinstance(arm_suffix, str):
        raise TypeError("arm_suffix must be a string before generating Harbor tasks")
    _validate_runtime_discovery_env(runtime_env)
    _validate_runtime_loader_env(runtime_env)
    agent_workdir = _validated_agent_workdir(agent_workdir)
    evals_dir = evaluator_skill_path / "evals"
    evals_file = find_evals_file(evaluator_skill_path)
    _validate_staging_output_location(
        skill_path,
        output_dir,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
    )
    _validate_output_roots_outside_evaluator_sources(skill_path, repo_context_exclude_paths)

    if not evals_file:
        raise FileNotFoundError(f"No evals dataset found in {evals_dir}")

    entries = _load_evals(evals_file)
    if not entries:
        raise ValueError(f"Empty dataset: {evals_file}")
    workspace_skill_paths = workspace_skill_paths or []
    workspace_skill_names = sorted({p.name for p in workspace_skill_paths})

    input_files_dir = evals_dir / "files"
    if not input_files_dir.exists():
        input_files_dir = None

    mcp_servers = _load_mcp_servers(evaluator_skill_path, allowed_runtime_env=runtime_env)
    prepared_entries = _preflight_generated_tasks(entries, output_dir)
    if task_limit is not None:
        prepared_entries = task_limit.select(prepared_entries)
    output_dir.mkdir(parents=True, exist_ok=True)
    task_dirs: list[str] = []
    task_paths: list[Path] = []
    effective_excluded_roots = (*repo_context_exclude_paths, *private_repo_context_exclude_paths)
    if not with_skill and not baseline_aliases_prevalidated:
        _check_baseline_skill_candidates_do_not_alias_target(
            skill_path,
            reference_skills_dir,
            workspace_skill_paths,
            excluded_roots=effective_excluded_roots,
        )
        baseline_aliases_prevalidated = True

    for normalized_entry, case_id in prepared_entries:
        task_dir = safe_child(output_dir, case_id)

        if os.path.lexists(task_dir):
            if not getattr(shutil.rmtree, "avoids_symlink_attacks", False):
                raise ValueError(
                    f"cannot safely replace generated task {case_id!r}: "
                    "this platform does not provide symlink-attack-resistant recursive deletion"
                )
            shutil.rmtree(task_dir)
        task_dir.mkdir(parents=True)

        # Every task gets its own token. The decoy's roots are /workspace and a non-root agent working directory.
        canary = None
        if plant_canary:
            from skillevaluator.tier3.plugin_canary import prepare_canary_entry

            canary = prepare_canary_entry(
                {},
                plant=True,
                workspace_roots=("/workspace", *((agent_workdir,) if agent_workdir not in (None, "/") else ())),
                mcp_servers=canary_mcp_servers,
            )

        _write_instruction(task_dir, normalized_entry.get("question", ""))
        _write_task_toml(
            task_dir,
            normalized_entry,
            with_skill,
            mcp_servers=mcp_servers,
            runtime_env=runtime_env,
            verifier_env=verifier_env,
            pre_agent_setup=pre_agent_setup,
            setup_timeout_multiplier=setup_timeout_multiplier,
            task_resources=task_resources,
            agent_workdir=agent_workdir,
            arm_suffix=arm_suffix,
            canary_env=canary.environment if canary is not None else None,
        )
        _copy_verifier(task_dir, canary_scanner=canary is not None)
        custom_grader = _copy_custom_grader(task_dir, skill_path, grading_mode, evals_dir=evals_dir)
        _write_entry_json(
            task_dir,
            normalized_entry,
            with_skill,
            workspace_mode=workspace_mode,
            workspace_skill_names=workspace_skill_names,
            grading_mode=grading_mode,
            custom_grader=custom_grader,
            evaluated_skill=(skill_path.name if grading_mode in ("default", "default_plus_custom") else None),
            agent_workdir=agent_workdir or "/workspace",
            canary=canary.spec if canary is not None else None,
        )
        _write_test_sh(task_dir, grading_mode=grading_mode, custom_grader=custom_grader)

        _write_dockerfile(
            task_dir,
            skill_path=skill_path,
            reference_skills_dir=reference_skills_dir,
            workspace_skill_paths=workspace_skill_paths,
            has_skill=with_skill,
            input_files_dir=input_files_dir,
            entry=normalized_entry,
            evals_dir=evals_dir,
            exclude_skill_name=skill_path.name,
            base_image=base_image,
            custom_dockerfile_mode=custom_dockerfile_mode,
            skip_skill_deps=skip_skill_deps,
            repo_context_skill_path=skill_path,
            repo_context_mode="full" if copy_repo else "linked",
            compose_env_names=set(runtime_env or {}),
            repo_context_exclude_paths=effective_excluded_roots,
            agent_workdir=agent_workdir,
            baseline_aliases_prevalidated=baseline_aliases_prevalidated,
            grading_mode=grading_mode,
            canary=canary.spec if canary is not None else None,
            validate_pip_options=validate_pip_options,
        )

        task_dirs.append(case_id)
        task_paths.append(task_dir)
        logger.debug("Generated task: %s (has_skill=%s)", case_id, with_skill)

    _write_dataset_toml(output_dir, task_dirs)
    _copy_metric_py(output_dir)

    logger.debug(
        "Generated %d Harbor tasks in %s (with_skill=%s)",
        len(task_paths),
        output_dir,
        with_skill,
    )
    return task_paths


@dataclass(frozen=True)
class _EvaluatorProjectionSelection:
    """Evaluator paths selected before the single secure-copy transaction."""

    exact_paths: frozenset[tuple[str, ...]]
    whole_roots: frozenset[tuple[str, ...]]
    signature: tuple[Any, ...]


def _projection_path_exists(path: Path) -> bool:
    """Check lexical presence without silently dropping a broken link."""
    return os.path.lexists(path)


def _selected_environment_projection(evals_dir: Path) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]]]:
    """Select the custom environment as one compatibility-preserving unit."""
    exact: set[tuple[str, ...]] = set()
    whole: set[tuple[str, ...]] = set()
    environment = evals_dir / "environment"
    if not _projection_path_exists(environment):
        return exact, whole
    # Custom Docker handling first creates a secure copy of this complete tree
    # before it validates Dockerfile/Compose and selects sidecars. Keeping the
    # directory whole preserves authored environment behavior while unrelated
    # evals/ siblings remain outside the snapshot.
    whole.add(("environment",))
    return exact, whole


def _selected_grader_paths(evals_dir: Path) -> tuple[tuple[str, ...], ...]:
    candidates = (("grader.py",), ("grader.sh",), ("tests", "grader.py"), ("tests", "grader.sh"))
    return tuple(relative for relative in candidates if _projection_path_exists(evals_dir.joinpath(*relative)))


def _resolved_projection_task_source(
    requested_task_source: str | None,
    evals_config: dict[str, Any],
    *,
    dataset_path: Path | None,
    native_dir: Path,
) -> str:
    configured = requested_task_source
    if configured is None:
        harbor_config = evals_config.get("harbor", {})
        configured = harbor_config.get("task_source", "auto") if isinstance(harbor_config, dict) else "auto"
    if configured not in {"auto", "evals_json", "native_harbor"}:
        configured = "auto"
    if configured == "auto":
        if dataset_path is not None:
            return "evals_json"
        if native_dir.exists():
            return "native_harbor"
    return configured


def _native_projection_entry_ids(native_dir: Path) -> tuple[str, ...]:
    """Read native task IDs without following unsafe authored nodes.

    The secure projection copy validates the complete selected ``harbor/`` tree
    as one transaction. Selection only needs immediate task identities so it
    can avoid fixtures referenced exclusively by generated entries.
    """
    try:
        native_metadata = native_dir.lstat()
        parent_metadata = native_dir.parent.lstat()
    except OSError:
        return ()
    if (
        _path_is_link_or_reparse(native_dir, native_metadata)
        or not stat.S_ISDIR(native_metadata.st_mode)
        or not stat.S_ISDIR(parent_metadata.st_mode)
        or native_metadata.st_dev != parent_metadata.st_dev
    ):
        return ()
    try:
        children = sorted(native_dir.iterdir())
    except OSError:
        return ()
    ignored = set(_NATIVE_SOURCE_IGNORE(os.fspath(native_dir), [path.name for path in children]))
    entry_ids: list[str] = []
    for task_dir in children:
        if task_dir.name in ignored or task_dir.name.startswith((".", "_")):
            continue
        try:
            task_metadata = task_dir.lstat()
        except OSError:
            continue
        if (
            _path_is_link_or_reparse(task_dir, task_metadata)
            or not stat.S_ISDIR(task_metadata.st_mode)
            or task_metadata.st_dev != native_metadata.st_dev
        ):
            continue
        task_toml = task_dir / "task.toml"
        if not _projection_path_exists(task_toml):
            continue
        entry_id = task_dir.name
        try:
            payload = _read_regular_evals_file(
                task_toml,
                label="Native Harbor task configuration",
                allowed_root=native_dir,
            )
            data = tomllib.loads(payload.decode("utf-8"))
            metadata = data.get("metadata", {}) if isinstance(data, dict) else {}
            if isinstance(metadata, dict) and "entry_id" in metadata:
                entry_id = validate_case_id(metadata["entry_id"])
        except (UnicodeError, ValueError):
            # Staging owns the detailed invalid-task diagnostic after the secure
            # snapshot exists. Directory-name fallback remains non-invasive.
            pass
        entry_ids.append(entry_id)
    return tuple(sorted(entry_ids))


def _decode_projection_config(payload: bytes) -> tuple[dict[str, Any], bool]:
    """Decode only the source-selection hint from already-secured config bytes."""
    try:
        raw = load_bounded_yaml(payload.decode("utf-8"), last_key_wins=True)
    except (UnicodeError, StructuredDataError):
        return {}, False
    if not isinstance(raw, dict):
        return {}, False
    harbor = raw.get("harbor")
    if harbor is not None and not isinstance(harbor, dict):
        return {}, False
    return raw, True


def _evaluator_projection_selection(
    skill_path: Path,
    *,
    task_source: str | None,
    bind_full_evidence_sources: bool,
) -> _EvaluatorProjectionSelection:
    """Resolve the evaluator projection and a post-copy selection signature."""
    from skillevaluator.tier3.dataset_utils import normalize_dataset_entries, parse_dataset_text
    from skillevaluator.tier3.evals_config import CONFIG_FILENAMES, MAX_EVALS_CONFIG_BYTES

    evals_dir = skill_path / "evals"
    config_path = next(
        (evals_dir / name for name in CONFIG_FILENAMES if _projection_path_exists(evals_dir / name)),
        None,
    )
    evals_config: dict[str, Any] = {}
    config_valid = True
    config_digest: str | None = None
    if config_path is not None:
        config_payload = _read_regular_evals_file(
            config_path,
            label="Eval configuration",
            max_bytes=MAX_EVALS_CONFIG_BYTES,
            allowed_root=evals_dir,
        )
        config_digest = hashlib.sha256(config_payload).hexdigest()
        evals_config, config_valid = _decode_projection_config(config_payload)

    dataset_path = find_evals_file(skill_path)
    dataset_valid = True
    entries: list[dict[str, Any]] = []
    dataset_digest: str | None = None
    if dataset_path is not None:
        dataset_payload = _read_regular_evals_file(dataset_path, allowed_root=evals_dir)
        dataset_digest = hashlib.sha256(dataset_payload).hexdigest()
        try:
            raw_entries = parse_dataset_text(dataset_payload.decode("utf-8"), dataset_path.suffix)
            entries = normalize_dataset_entries(raw_entries)
        except (UnicodeError, TypeError, ValueError):
            # Invalid datasets do not have a meaningful fixture selection. Copy
            # the dataset itself and let normal task staging report its error.
            dataset_valid = False

    resolved_task_source = _resolved_projection_task_source(
        task_source,
        evals_config,
        dataset_path=dataset_path,
        native_dir=evals_dir / "harbor",
    )
    native_entry_ids: tuple[str, ...] = ()
    native_dir = evals_dir / "harbor"
    if resolved_task_source == "native_harbor" and _projection_path_exists(native_dir):
        native_entry_ids = _native_projection_entry_ids(native_dir)
    exact_paths: set[tuple[str, ...]] = set()
    whole_roots: set[tuple[str, ...]] = set()
    if config_path is not None:
        exact_paths.add((config_path.name,))
    if dataset_path is not None:
        exact_paths.add((dataset_path.name,))
    if resolved_task_source == "native_harbor" and _projection_path_exists(evals_dir / "harbor"):
        whole_roots.add(("harbor",))

    environment_exact, environment_whole = _selected_environment_projection(evals_dir)
    exact_paths.update(environment_exact)
    whole_roots.update(environment_whole)

    available_grader_paths = _selected_grader_paths(evals_dir)
    grader_paths = (
        available_grader_paths
        if bind_full_evidence_sources and resolved_task_source == "evals_json"
        else available_grader_paths[:1]
    )
    exact_paths.update(grader_paths)

    fixture_signature: tuple[Any, ...] = ("invalid-or-absent-dataset",)
    if dataset_path is not None and dataset_valid:
        files_dir = evals_dir / "files"
        native_entry_id_set = set(native_entry_ids)
        fixture_entries = (
            [entry for entry in entries if str(entry.get("id")) in native_entry_id_set]
            if resolved_task_source == "native_harbor"
            else entries
        )
        implicit_shared_files = (
            (bind_full_evidence_sources and resolved_task_source == "evals_json")
            or any("files" not in entry for entry in fixture_entries)
        ) and _projection_path_exists(files_dir)
        selected_refs: set[tuple[str, ...]] = set()
        if implicit_shared_files:
            whole_roots.add(("files",))
        for entry in fixture_entries:
            for ref in _entry_file_refs(entry):
                source, _staged_relative = _resolve_entry_file_ref(
                    ref,
                    skill_path=skill_path,
                    evals_dir=evals_dir,
                    input_files_dir=files_dir if files_dir.exists() else None,
                )
                relative = source.absolute().relative_to(evals_dir.absolute()).parts
                try:
                    source_metadata = source.lstat()
                except OSError:
                    exact_paths.add(relative)
                    selected_refs.add(relative)
                    continue
                if stat.S_ISDIR(source_metadata.st_mode) and not _path_is_link_or_reparse(source, source_metadata):
                    whole_roots.add(relative)
                else:
                    exact_paths.add(relative)
                selected_refs.add(relative)
        fixture_signature = (
            "all-files" if implicit_shared_files else "declared-only",
            tuple(sorted(selected_refs)),
        )

    signature = (
        config_path.name if config_path is not None else None,
        config_valid,
        config_digest,
        resolved_task_source,
        dataset_path.name if dataset_path is not None else None,
        dataset_valid,
        dataset_digest,
        bind_full_evidence_sources,
        native_entry_ids,
        fixture_signature,
        grader_paths,
        tuple(sorted(environment_exact)),
        tuple(sorted(environment_whole)),
    )
    return _EvaluatorProjectionSelection(
        exact_paths=frozenset(exact_paths),
        whole_roots=frozenset(whole_roots),
        signature=signature,
    )


def _projection_includes(
    relative: tuple[str, ...],
    *,
    exact_paths: frozenset[tuple[str, ...]],
    whole_roots: frozenset[tuple[str, ...]],
) -> bool:
    if any(relative == exact[: len(relative)] for exact in exact_paths):
        return True
    return any(relative == whole[: len(relative)] or whole == relative[: len(whole)] for whole in whole_roots)


@contextmanager
def private_evaluator_skill_snapshot(
    skill_path: Path,
    *,
    task_source: str | None = None,
    bind_full_evidence_sources: bool = False,
) -> Iterator[Path]:
    """Yield one selective, immutable evaluator projection for a complete run."""
    source_evals_dir = skill_path / "evals"
    _validate_evals_source_directory(skill_path)
    if not source_evals_dir.is_dir():
        raise FileNotFoundError(f"No evaluator source directory found at {source_evals_dir}")

    selection = _evaluator_projection_selection(
        skill_path,
        task_source=task_source,
        bind_full_evidence_sources=bind_full_evidence_sources,
    )
    source_evals_canonical = source_evals_dir.resolve(strict=True)

    with tempfile.TemporaryDirectory(prefix="skillevaluator-evals-snapshot-") as snapshot_root_text:
        snapshot_root = Path(snapshot_root_text)
        evaluator_skill_path = snapshot_root / skill_path.name
        evaluator_skill_path.mkdir()
        try:
            snapshot_source_relative = snapshot_root.resolve(strict=True).relative_to(source_evals_canonical).parts
        except (OSError, ValueError):
            snapshot_source_relative = ()

        def _ignore_unselected_evaluator_paths(current: str, names: list[str]) -> set[str]:
            try:
                current_relative = Path(current).resolve(strict=True).relative_to(source_evals_canonical).parts
            except (OSError, ValueError):
                return set(names)
            ignored = {
                name
                for name in names
                if not _projection_includes(
                    (*current_relative, name),
                    exact_paths=selection.exact_paths,
                    whole_roots=selection.whole_roots,
                )
            }
            if snapshot_source_relative:
                ignored.update(name for name in names if (*current_relative, name) == snapshot_source_relative)
            if current_relative and current_relative[0].casefold() == "harbor":
                ignored.update(_NATIVE_SOURCE_IGNORE(current, names))
            return ignored

        source_content_fingerprint = tree_content_fingerprint_secure(
            source_evals_dir,
            ignore=_ignore_unselected_evaluator_paths,
            allowed_root=source_evals_dir,
        )

        copytree_secure(
            source_evals_dir,
            evaluator_skill_path / "evals",
            ignore=_ignore_unselected_evaluator_paths,
            allowed_root=source_evals_dir,
        )
        copied_selection = _evaluator_projection_selection(
            evaluator_skill_path,
            task_source=task_source,
            bind_full_evidence_sources=bind_full_evidence_sources,
        )
        if copied_selection.signature != selection.signature:
            raise ValueError("Evaluator source selection changed while its private snapshot was created")
        copied_content_fingerprint = tree_content_fingerprint_secure(evaluator_skill_path / "evals")
        if copied_content_fingerprint != source_content_fingerprint:
            raise ValueError("Evaluator source selection changed while its private snapshot was created")
        yield evaluator_skill_path


def generate_harbor_tasks(
    skill_path: Path,
    output_dir: Path,
    *,
    with_skill: bool = True,
    reference_skills_dir: Path | None = None,
    workspace_skill_paths: list[Path] | None = None,
    workspace_mode: str = "isolated",
    grading_mode: str = "default",
    base_image: str = "",
    custom_dockerfile_mode: str = "rebase",
    skip_skill_deps: bool = False,
    copy_repo: bool = False,
    repo_context_exclude_paths: Sequence[Path] = (),
    runtime_env: dict[str, str] | None = None,
    verifier_env: dict[str, str] | None = None,
    pre_agent_setup: list[str] | None = None,
    setup_timeout_multiplier: float = 1.0,
    task_resources: dict[str, int] | None = None,
    agent_workdir: str | None = None,
    evaluator_skill_path: Path | None = None,
    _baseline_alias_validation: _BaselineAliasValidation | None = None,
    arm_suffix: str = "",
    task_limit: TaskLimit | None = None,
    plant_canary: bool = False,
    canary_mcp_servers: Sequence[str] = (),
    validate_pip_options: bool = True,
) -> list[Path]:
    """Generate tasks from one private evals snapshot, then publish exactly.

    ``plant_canary`` plants a random credential canary in every task (see ``_generate_harbor_tasks_into``).
    """
    _reject_baseline_pre_agent_setup(with_skill=with_skill, pre_agent_setup=pre_agent_setup)

    if not isinstance(arm_suffix, str):
        raise TypeError("arm_suffix must be a string before generating Harbor tasks")

    if evaluator_skill_path is None:
        if find_evals_file(skill_path) is None:
            raise FileNotFoundError(f"No evals dataset found in {skill_path / 'evals'}")
        with private_evaluator_skill_snapshot(skill_path, task_source="evals_json") as private_skill_path:
            return generate_harbor_tasks(
                skill_path,
                output_dir,
                with_skill=with_skill,
                reference_skills_dir=reference_skills_dir,
                workspace_skill_paths=workspace_skill_paths,
                workspace_mode=workspace_mode,
                grading_mode=grading_mode,
                base_image=base_image,
                custom_dockerfile_mode=custom_dockerfile_mode,
                skip_skill_deps=skip_skill_deps,
                copy_repo=copy_repo,
                repo_context_exclude_paths=repo_context_exclude_paths,
                runtime_env=runtime_env,
                verifier_env=verifier_env,
                pre_agent_setup=pre_agent_setup,
                setup_timeout_multiplier=setup_timeout_multiplier,
                task_resources=task_resources,
                agent_workdir=agent_workdir,
                evaluator_skill_path=private_skill_path,
                _baseline_alias_validation=_baseline_alias_validation,
                arm_suffix=arm_suffix,
                task_limit=task_limit,
                plant_canary=plant_canary,
                canary_mcp_servers=canary_mcp_servers,
                validate_pip_options=validate_pip_options,
            )
    if find_evals_file(evaluator_skill_path) is None:
        raise FileNotFoundError(f"No evals dataset found in {evaluator_skill_path / 'evals'}")

    baseline_aliases_prevalidated = False
    if not with_skill and _baseline_alias_validation is not None:
        if not _baseline_alias_validation_matches(
            _baseline_alias_validation,
            skill_path,
            reference_skills_dir,
            workspace_skill_paths,
            repo_context_exclude_paths,
        ):
            raise ValueError("Run-scoped baseline alias validation does not match the requested source set")
        baseline_aliases_prevalidated = True

    validate_output_provenance_key_location(
        skill_path,
        output_dir,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
    )
    _validate_staging_output_location(
        skill_path,
        output_dir,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
        declared_output_roots=repo_context_exclude_paths,
    )
    output_requires_provenance = _path_is_excluded(output_dir, (skill_path,))
    if output_requires_provenance:
        validate_generated_output_replacement(output_dir)

    private_staging_parent = _private_task_staging_parent(
        skill_path,
        reference_skills_dir=reference_skills_dir,
        workspace_skill_paths=workspace_skill_paths or (),
    )
    with tempfile.TemporaryDirectory(
        prefix="skillevaluator-generated-tasks-",
        dir=private_staging_parent,
    ) as temporary:
        private_root = Path(temporary).resolve(strict=True)
        private_output = private_root / "dataset"
        private_tasks = _generate_harbor_tasks_into(
            skill_path,
            private_output,
            evaluator_skill_path=evaluator_skill_path,
            with_skill=with_skill,
            reference_skills_dir=reference_skills_dir,
            workspace_skill_paths=workspace_skill_paths,
            workspace_mode=workspace_mode,
            grading_mode=grading_mode,
            base_image=base_image,
            custom_dockerfile_mode=custom_dockerfile_mode,
            skip_skill_deps=skip_skill_deps,
            copy_repo=copy_repo,
            repo_context_exclude_paths=(
                *repo_context_exclude_paths,
                output_dir,
                private_root,
            ),
            private_repo_context_exclude_paths=(evaluator_skill_path.parent,),
            runtime_env=runtime_env,
            verifier_env=verifier_env,
            pre_agent_setup=pre_agent_setup,
            setup_timeout_multiplier=setup_timeout_multiplier,
            task_resources=task_resources,
            agent_workdir=agent_workdir,
            baseline_aliases_prevalidated=baseline_aliases_prevalidated,
            arm_suffix=arm_suffix,
            task_limit=task_limit,
            plant_canary=plant_canary,
            canary_mcp_servers=canary_mcp_servers,
            validate_pip_options=validate_pip_options,
        )
        relative_tasks = [task.relative_to(private_output) for task in private_tasks]
        if output_requires_provenance:
            write_generated_output_marker(private_output, destination=output_dir)
            validate_generated_output_replacement(output_dir)
        copytree_secure(
            private_output,
            output_dir,
            replace_existing=True,
            allowed_root=private_root,
        )
    return [output_dir / relative for relative in relative_tasks]
