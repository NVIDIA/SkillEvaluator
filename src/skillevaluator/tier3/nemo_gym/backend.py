# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tier 3 execution backend selection and NeMo Gym capability checks."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

HARBOR_BACKEND = "harbor"
NEMO_GYM_BACKEND = "nemo-gym"
EXECUTION_BACKENDS = (HARBOR_BACKEND, NEMO_GYM_BACKEND)
DEFAULT_EXECUTION_BACKEND = HARBOR_BACKEND

NEMO_GYM_BIN_ENV = "SKILL_EVAL_NEMO_GYM_BIN"
MODEL_API_KEY_ENV = "SKILL_EVAL_NEMO_GYM_MODEL_API_KEY"
MODEL_URL_ENV = "SKILL_EVAL_NEMO_GYM_MODEL_URL"
TASK_MCP_ENV = "SKILL_EVAL_NEMO_GYM_TASK_MCP"
RUN_TIMEOUT_ENV = "SKILL_EVAL_NEMO_GYM_TIMEOUT_S"
DEFAULT_RUN_TIMEOUT_S = 21600.0
REWARD_KEY_ENV = "SKILL_EVAL_NEMO_GYM_REWARD_KEY"
_GYM_HELP_TIMEOUT_S = 15.0
_GYM_HELP_MAX_OUTPUT_BYTES = 256 * 1024
NEMO_GYM_AGENTS = {
    "codex": "codex_agent",
    "claude-code": "claude_code_agent",
    "opencode": "opencode_agent",
    "hermes": "hermes_agent",
    "pi": "pi_agent",
}
NEMO_GYM_NATIVE_SKILL_AGENTS = frozenset({"hermes", "pi"})
NEMO_GYM_ENV_MODES = frozenset({"docker"})
NEMO_GYM_GRADING_MODES = frozenset({"default", "default_plus_custom", "custom_only"})

_ALIASES = {
    "harbor": HARBOR_BACKEND,
    "nemo-gym": NEMO_GYM_BACKEND,
    "nemo_gym": NEMO_GYM_BACKEND,
    "nemogym": NEMO_GYM_BACKEND,
    "gym": NEMO_GYM_BACKEND,
}


def normalize_backend(value: str | None) -> str:
    """Return the canonical backend name or raise ``ValueError``."""
    if value is None or not str(value).strip():
        return DEFAULT_EXECUTION_BACKEND
    key = str(value).strip().casefold()
    if key not in _ALIASES:
        choices = ", ".join(EXECUTION_BACKENDS)
        raise ValueError(f"Unknown Tier 3 execution backend {value!r}; choose one of: {choices}")
    return _ALIASES[key]


def nemo_gym_bin() -> str | None:
    """Locate the ``gym`` CLI, preferring the pinned worker named by ``SKILL_EVAL_NEMO_GYM_BIN``."""
    configured = os.environ.get(NEMO_GYM_BIN_ENV, "").strip()
    if configured:
        path = Path(configured).expanduser()
        return str(path.absolute()) if path.is_file() and os.access(path, os.X_OK) else None
    found = shutil.which("gym")
    return str(Path(found).absolute()) if found else None


def _gym_interpreters(gym_bin: str) -> list[Path]:
    """Return candidate interpreters for the Gym install: the script's shebang, then its sibling Python."""
    script = Path(gym_bin).resolve()
    candidates: list[Path] = []
    try:
        with script.open("rb") as handle:
            first_line = handle.read(512).split(b"\n", 1)[0].decode("utf-8", "replace")
    except OSError:
        first_line = ""
    if first_line.startswith("#!"):
        parts = first_line[2:].strip().split()
        if parts and Path(parts[0]).name.startswith("python"):
            candidates.append(Path(parts[0]))
    candidates += [script.with_name("python"), script.with_name("python.exe")]
    return [candidate for candidate in candidates if candidate.is_file()]


def nemo_gym_version(gym_bin: str) -> str | None:
    """Return the installed NeMo Gym version from the worker's own interpreter.

    ``-P`` keeps the caller's directory off ``sys.path``, so a ``nemo_gym`` module in the
    skill under evaluation is never imported, and the probe gets only Gym's launch environment.
    """
    from skillevaluator.tier3.nemo_gym.runner import gym_launch_environment

    for python in _gym_interpreters(gym_bin):
        try:
            completed = subprocess.run(
                [str(python), "-P", "-c", "import nemo_gym; print(nemo_gym.__version__)"],
                cwd=python.parent,
                env=gym_launch_environment({}),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        version = completed.stdout.strip().splitlines()
        if completed.returncode == 0 and version:
            return version[-1]
    return None


# Candidate public source interface; native runtime qualification remains required.
NEMO_GYM_SOURCE = "git+https://github.com/NVIDIA-NeMo/Gym@792fa142f58277aecff05d402061d647e9a92acf"


# The pinned and native-capable workers share a version string. Before any servers
# exist, inspect the selected worker's built-in agents without importing their
# optional runtimes. The base agent's default capability is false.
# Exit codes name the cause; Python itself uses 1 for an uncaught error and 2 for bad options.
_PROBE_NO_GYM, _PROBE_NO_HELPER, _PROBE_UNSUPPORTED = 3, 4, 5
_TASK_SKILL_PROBE = f"""
import ast
import sys
try:
    from nemo_gym import PARENT_DIR
except Exception:
    sys.exit({_PROBE_NO_GYM})

def declares_task_skills(agent):
    source = PARENT_DIR / "responses_api_agents" / agent / "app.py"
    try:
        tree = ast.parse(source.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return False
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != agent.title().replace("_", ""):
            continue
        for method in cls.body:
            if isinstance(method, ast.FunctionDef) and method.name == "supports_task_skills":
                # Hermes always opts in. Pi opts in when its read tool is enabled.
                return any(isinstance(node, ast.Return) and node.value is not None
                           and ast.unparse(node.value) in ("True", "self.config.enable_tools")
                           for node in method.body)
    return False

helper = PARENT_DIR / "nemo_gym" / "agents" / "utils" / "task_skills.py"
if not helper.is_file():
    sys.exit({_PROBE_NO_HELPER})
unsupported = [agent for agent in sys.argv[1:] if not declares_task_skills(agent)]
if unsupported:
    print(" ".join(unsupported))
    sys.exit({_PROBE_UNSUPPORTED})
"""


def _native_skill_error(gym_bin: str, agents: Sequence[str]) -> str | None:
    required = sorted(NEMO_GYM_NATIVE_SKILL_AGENTS.intersection(agents))
    if not required:
        return None

    from skillevaluator.tier3.nemo_gym.runner import gym_launch_environment

    unverified = required
    cause = "no Python interpreter was found for this Gym executable"
    interpreters = _gym_interpreters(gym_bin)
    if interpreters:
        # Prefer the actual entry point's interpreter. A sibling Python can belong to a different install.
        python = interpreters[0]
        cause = "the check did not complete with this Gym worker's Python"
        try:
            # Keep the worker's user site available, while excluding cwd and Python environment overrides.
            probe = subprocess.run(
                [str(python), "-E", "-P", "-B", "-c", _TASK_SKILL_PROBE, *(NEMO_GYM_AGENTS[a] for a in required)],
                cwd=python.parent,
                env=gym_launch_environment({}),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf-8",
                errors="replace",
                timeout=_GYM_HELP_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        else:
            if probe.returncode == 0:
                return None
            if probe.returncode == _PROBE_NO_GYM:
                cause = "this Gym worker's Python cannot import nemo_gym"
            elif probe.returncode == _PROBE_NO_HELPER:
                cause = "this Gym worker has no task skill staging helper"
            elif probe.returncode == _PROBE_UNSUPPORTED:
                # Name only agents of this selection, never free-form output from the worker.
                printed = set(probe.stdout.split())
                if unsupported := [agent for agent in required if NEMO_GYM_AGENTS[agent] in printed]:
                    unverified = unsupported
                    cause = "this Gym worker does not declare support for " + (
                        "that agent" if len(unsupported) == 1 else "those agents"
                    )
    return (
        f"Cannot verify native task skills for {', '.join(unverified)}: {cause}. "
        f"Set {NEMO_GYM_BIN_ENV} to a Gym worker with NVIDIA-NeMo/Gym#6351 "
        "or use codex, claude-code or opencode on the pinned worker."
    )


def nemo_gym_cli_error(gym_bin: str, *, agents: Sequence[str] = ()) -> str | None:
    """Check the task-folder CLI contract without starting servers or passing policy credentials.

    A version string alone does not identify this interface: public Gym 0.7.0 uses
    JSONL inputs and lacks the task-folder / sandbox command this adapter requires.
    This necessary interface check does not certify an installation's runtime support.
    """
    from skillevaluator.tier3.harbor.runner import _HarborRunTimeoutError, _run_bounded_harbor_process
    from skillevaluator.tier3.nemo_gym.runner import _signals_raise_keyboard_interrupt, gym_launch_environment

    try:
        # Reuse bounded streaming and isolated process-group cleanup, not Harbor execution.
        # Both output streams share one raw byte budget; no subprocess output enters errors.
        with _signals_raise_keyboard_interrupt():
            completed = _run_bounded_harbor_process(
                [gym_bin, "eval", "run", "--help"],
                cwd=Path(gym_bin).resolve().parent,
                env=gym_launch_environment({}),
                stdin_text=None,
                timeout_seconds=_GYM_HELP_TIMEOUT_S,
                max_output_bytes=_GYM_HELP_MAX_OUTPUT_BYTES,
                diagnostic_tail_chars=_GYM_HELP_MAX_OUTPUT_BYTES,
                secret_values=set(),
            )
    except _HarborRunTimeoutError:
        return (
            f"NeMo Gym CLI compatibility check failed: `gym eval run --help` timed out after {_GYM_HELP_TIMEOUT_S:g}s"
        )
    except (OSError, subprocess.SubprocessError, RuntimeError):
        return "NeMo Gym CLI compatibility check failed: `gym eval run --help` could not complete safely"
    if completed.output_exceeded:
        return "NeMo Gym CLI compatibility check failed: `gym eval run --help` exceeded its combined output limit"
    if completed.returncode:
        return f"NeMo Gym CLI compatibility check failed: `gym eval run --help` exited {completed.returncode}"
    help_text = completed.output_tail
    flags = ("--sandbox", "--agent", "--model-type", "--model", "--model-url", "--output", "--concurrency")
    missing = [flag for flag in flags if not re.search(rf"(?<![\w-]){re.escape(flag)}(?=[\s,=]|$)", help_text)]
    if not _declares_task_positional(help_text):
        missing.append("positional tasks directory")
    if missing:
        return (
            f"NeMo Gym CLI is incompatible with this experimental task-folder adapter; missing: {', '.join(missing)}. "
            f"Public nemo-gym 0.7.0 is incompatible; candidate source {NEMO_GYM_SOURCE} still needs runtime qualification. "
            "No Harbor fallback was started."
        )
    return _native_skill_error(gym_bin, agents)


def _declares_task_positional(help_text: str) -> bool:
    """Whether argparse help lists a task-folder positional under ``positional arguments:``.

    Only entries at argparse's two-space item indent count, so wrapped option prose that happens
    to start with ``tasks`` (as ``--only-tasks`` does at 80 columns) is not mistaken for one.
    """
    section = re.search(r"(?ms)^positional arguments:\n(.*?)(?=^\S|\Z)", help_text)
    return bool(
        section and re.search(r"(?m)^ {2}(?:tasks|task_dir|tasks_dir|task_folder|TARGET)(?:\s|$)", section.group(1))
    )


_UNSUPPORTED_RUN_OPTIONS = (
    ("reuse_baseline", "--reuse-baseline"),
    ("compare_to", "--compare-to"),
    ("max_agent_tokens", "--max-agent-tokens"),
    ("max_judge_calls", "--max-judge-calls"),
    ("max_attempts_total", "--max-attempts-total"),
    ("max_cost_usd", "--max-cost-usd"),
    ("price_file", "--price-file"),
)
# Case selection by id or from a prior run is Harbor-only. ``harbor.cases`` is the config form of
# ``--case``; a CLI selector overrides it, so only the flag is reported when both are given.
_CASE_SELECTION_FLAGS = (("case_ids", "--case"), ("rerun_failed", "--rerun-failed"))
_UNSUPPORTED_BUDGET_CONFIG = ("max_agent_tokens", "max_judge_calls", "max_attempts_total", "max_cost_usd", "price_file")
# Off is Gym's own behavior, so only an enabled option is rejected.
_UNSUPPORTED_ENABLED_OPTIONS = (("tolerate_baseline_timeouts", "--tolerate-baseline-timeouts"),)


def nemo_gym_capability_errors(
    *,
    agents: list[str],
    env_mode: str,
    grading_mode: str | None,
    harbor_keep_jobs: bool = False,
    stop_on_pass: bool = False,
    custom_dockerfile_mode: str | None = None,
    copy_repo: bool = False,
    environment_kwargs: dict[str, str] | None = None,
    override_storage_mb: int | None = None,
    agent_runtime_preflight: bool = False,
    timeout_multiplier: float | None = None,
    run_options: dict[str, Any] | None = None,
) -> list[str]:
    """Reject configurations the NeMo Gym backend cannot run equivalently, before anything starts."""
    errors = nemo_gym_harbor_only_option_errors(run_options or {})
    if os.name != "posix":
        errors.append("--backend nemo-gym needs a POSIX host (Linux or macOS); NeMo Gym does not run on Windows")
    unsupported = [agent for agent in agents if agent not in NEMO_GYM_AGENTS]
    if unsupported:
        supported = ", ".join(sorted(NEMO_GYM_AGENTS))
        errors.append(f"--backend nemo-gym supports agents {supported}; not supported: {', '.join(unsupported)}")
    if env_mode not in NEMO_GYM_ENV_MODES:
        errors.append(f"--backend nemo-gym supports --env-mode docker only; got {env_mode!r}")
    if grading_mode and grading_mode not in NEMO_GYM_GRADING_MODES:
        errors.append(f"--backend nemo-gym does not support grading mode {grading_mode!r}")
    if harbor_keep_jobs:
        errors.append("--harbor-keep-jobs applies to the Harbor backend only")
    if stop_on_pass:
        errors.append("--stop-on-pass is not supported with --backend nemo-gym yet")
    if custom_dockerfile_mode not in (None, "rebase", "preserve"):
        errors.append(f"unsupported --custom-dockerfile-mode {custom_dockerfile_mode!r}")
    if environment_kwargs:
        errors.append("--environment-kwarg applies to the Harbor environment providers only")
    if override_storage_mb is not None:
        errors.append("--override-storage-mb is not supported with --backend nemo-gym")
    if agent_runtime_preflight:
        errors.append("--agent-runtime-preflight applies to the Harbor backend only")
    if timeout_multiplier is not None:
        from skillevaluator.tier3.harbor.runner import _validated_timeout_multiplier

        try:
            _validated_timeout_multiplier(timeout_multiplier)
        except ValueError as exc:
            errors.append(str(exc))
    return errors


def nemo_gym_harbor_only_option_errors(options: Mapping[str, object], *, from_config: bool = False) -> list[str]:
    """Reject baseline reuse, comparison, budgets, case selection and timeout tolerance until Gym can honor them."""
    errors: list[str] = []
    for name, flag in _UNSUPPORTED_RUN_OPTIONS:
        # Zero is an explicit limit, not an unset option.
        if options.get(name) is not None:
            label = f"harbor.{name}" if from_config else flag
            errors.append(f"{label} is not supported with --backend nemo-gym yet")
    for name, flag in _UNSUPPORTED_ENABLED_OPTIONS:
        if options.get(name):
            label = f"harbor.{name}" if from_config else flag
            errors.append(f"{label} is not supported with --backend nemo-gym yet")
    if from_config:
        if options.get("cases") is not None:
            errors.append("harbor.cases is not supported with --backend nemo-gym yet")
    else:
        errors.extend(
            f"{flag} is not supported with --backend nemo-gym yet"
            for name, flag in _CASE_SELECTION_FLAGS
            if options.get(name)
        )
    return errors


def nemo_gym_reward_key() -> str | None:
    """Opt in to Gym reward selection for generated tasks on compatible workers."""
    key = os.environ.get(REWARD_KEY_ENV, "").strip()
    if key and key != "overall":
        raise ValueError(f"{REWARD_KEY_ENV} must be overall or unset")
    return key or None


def nemo_gym_timeout_s() -> float:
    """Return ``SKILL_EVAL_NEMO_GYM_TIMEOUT_S`` in seconds, or raise ``ValueError``."""
    raw = os.environ.get(RUN_TIMEOUT_ENV, "").strip()
    try:
        timeout_s = float(raw) if raw else DEFAULT_RUN_TIMEOUT_S
    except ValueError:
        timeout_s = math.nan
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"{RUN_TIMEOUT_ENV} must be a finite number of seconds greater than 0")
    return timeout_s


def nemo_gym_task_skills_enabled() -> bool:
    """Enable Gym-owned skill discovery only for workers explicitly selected by the operator."""
    raw = os.environ.get("SKILL_EVAL_NEMO_GYM_TASK_SKILLS", "").strip()
    if raw not in {"", "0", "1"}:
        raise ValueError("SKILL_EVAL_NEMO_GYM_TASK_SKILLS must be 0 or 1")
    return raw == "1"


def nemo_gym_sandbox_error() -> str | None:
    """Return an error when ``SKILL_EVAL_NEMO_GYM_SANDBOX`` names a sandbox the backend does not support."""
    sandbox = os.environ.get("SKILL_EVAL_NEMO_GYM_SANDBOX", "").strip()
    if sandbox and sandbox not in NEMO_GYM_ENV_MODES:
        return f"SKILL_EVAL_NEMO_GYM_SANDBOX={sandbox} is not supported; NeMo Gym runs Tier 3 cases in docker only"
    return None


def task_mcp_setting_error() -> str | None:
    if os.environ.get(TASK_MCP_ENV, "").strip() not in {"", "0", "1"}:
        return f"{TASK_MCP_ENV} must be 0 or 1"
    return None


def nemo_gym_settings_errors() -> list[str]:
    """Reject invalid ``SKILL_EVAL_NEMO_GYM_*`` settings, before any dataset work."""
    errors: list[str] = []
    try:
        nemo_gym_reward_key()
    except ValueError as exc:
        errors.append(str(exc))
    if sandbox_error := nemo_gym_sandbox_error():
        errors.append(sandbox_error)
    try:
        nemo_gym_task_skills_enabled()
    except ValueError as exc:
        errors.append(str(exc))
    try:
        nemo_gym_timeout_s()
    except ValueError as exc:
        errors.append(str(exc))
    if error := task_mcp_setting_error():
        errors.append(error)
    url = os.environ.get(MODEL_URL_ENV, "").strip()
    if url and not os.environ.get(MODEL_API_KEY_ENV, "").strip():
        errors.append(f"{MODEL_URL_ENV} is set, so also set {MODEL_API_KEY_ENV} (use EMPTY for a keyless server)")
    return errors


def model_url_credential_error(url: str) -> str | None:
    """Return an error when a policy URL carries userinfo, which would land on Gym's command line."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.username or parts.password:
        return (
            "the NeMo Gym policy model URL must not embed a username or password; "
            f"put the credential in {MODEL_API_KEY_ENV} instead"
        )
    return None


def uses_native_harbor_tasks(skill_path: Path, task_source: object) -> bool:
    """Return True when the Tier 3 source resolves to native ``evals/harbor/`` tasks, as on Harbor."""
    if task_source == "native_harbor":
        return True
    if task_source not in (None, "auto"):
        return False
    from skillevaluator.tier3.harbor.adapter import find_evals_file

    try:
        has_evals_file = find_evals_file(skill_path) is not None
    except (OSError, ValueError):
        return False
    return not has_evals_file and (skill_path / "evals" / "harbor").is_dir()


MCP_SERVERS_ERROR = (
    f"evals/environment/mcp_servers.toml requires {TASK_MCP_ENV}=1 and a Gym worker with task MCP grants"
)
NATIVE_MCP_SERVERS_ERROR = (
    f"[[environment.mcp_servers]] requires {TASK_MCP_ENV}=1 and a Gym worker with task MCP grants"
)


def task_mcp_error(
    servers: object, agents: Sequence[str], *, disabled_error: str = NATIVE_MCP_SERVERS_ERROR
) -> str | None:
    """Check the declarations that Gym hands to each agent as required tool grants."""
    if servers is None or servers == []:
        return None
    if os.environ.get(TASK_MCP_ENV, "").strip() != "1":
        return disabled_error

    from harbor.models.task.config import MCPServerConfig
    from pydantic import AnyHttpUrl

    from skillevaluator.tier3.harbor.adapter import _extract_mcp_env_refs, validate_mcp_server_declarations
    from skillevaluator.validators.url_policy import url_credentials

    if set(agents) - {"codex", "claude-code", "opencode", "pi", "hermes"}:
        return "NeMo Gym task MCP requires an agent with task tool grants"
    if not isinstance(servers, list) or not all(isinstance(server, dict) for server in servers):
        return "NeMo Gym requires an array of MCP server tables"
    names: set[str] = set()
    try:
        validate_mcp_server_declarations(servers)
        if _extract_mcp_env_refs(servers):
            return "NeMo Gym task MCP grants do not expand environment variables"
        for raw in servers:
            # The task loader only grants these fields. Do not silently lose headers or env.
            if raw.keys() - {"name", "transport", "url", "command", "args"}:
                return "NeMo Gym task MCP servers support only name, transport, url, command and args"
            server = MCPServerConfig.model_validate(raw)
            if server.name in names or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", server.name):
                return "NeMo Gym requires unique, valid MCP server names"
            names.add(server.name)
            if {"codex", "pi"}.intersection(agents) and "." in server.name:
                return "Codex and Pi MCP server names cannot contain dots"
            if "pi" in agents and len(server.name) > 62:
                return "Pi MCP server names must be at most 62 characters"
            if server.transport == "stdio":
                if server.url is not None or not (server.command or "").strip():
                    return "NeMo Gym stdio MCP servers require a command and no URL"
                continue
            if server.command is not None or server.args:
                return "NeMo Gym remote MCP servers cannot take a command or arguments"
            url = AnyHttpUrl(server.url or "")
            # Both arms get the declared text, and clients disagree on where its authority ends.
            if any(url_credentials(form, userinfo_rule="any") for form in (server.url or "", str(url))):
                return "NeMo Gym MCP URLs cannot contain credentials"
            if server.transport == "sse" and set(agents) - {"claude-code", "opencode"}:
                return "NeMo Gym SSE MCP requires Claude Code or OpenCode 1. Use streamable-http for other agents."
    except ValueError:
        # Schema errors can include URLs, arguments and unredacted credentials.
        return "Invalid NeMo Gym MCP server declaration. Check transport, endpoint and credential policy."
    if "hermes" in agents and len({re.sub(r"[^A-Za-z0-9_]", "_", name) for name in names}) != len(names):
        return "Hermes MCP server names must remain distinct after replacing dots and hyphens with underscores."
    if {"opencode", "pi"}.intersection(agents):
        # Gym separates the grant and tool names with an underscore. OpenCode also normalizes dots.
        keys = {name.replace(".", "_") for name in names}
        if len(keys) != len(names) or any(
            key[:index] in keys for key in keys for index, character in enumerate(key) if character == "_"
        ):
            return (
                "OpenCode and Pi MCP server names must remain distinct after replacing dots with underscores. "
                "A server name followed by an underscore cannot start another server name."
            )
    if "claude-code" in agents and len({re.sub(r"[^A-Za-z0-9_-]", "_", name) for name in names}) != len(names):
        return "Claude Code MCP server names must remain distinct after replacing dots with underscores."
    return None


def mcp_servers_error(skill_path: Path, agents: Sequence[str] = ()) -> str | None:
    """Return why ``evals/environment/mcp_servers.toml`` blocks a Gym run, or None when it does not."""
    from skillevaluator.tier3.harbor.adapter import _load_mcp_servers

    if not (skill_path / "evals" / "environment" / "mcp_servers.toml").is_file():
        return None
    try:
        servers = _load_mcp_servers(skill_path, strict=os.environ.get(TASK_MCP_ENV, "").strip() == "1")
    except Exception as exc:
        # The message can quote raw field values, including credentials: name only the error type.
        return f"evals/environment/mcp_servers.toml is invalid ({type(exc).__name__})"
    return task_mcp_error(servers, agents, disabled_error=MCP_SERVERS_ERROR)


def native_mcp_servers_error(
    skill_path: Path,
    agents: Sequence[str],
    max_cases: int | None = None,
    *,
    grading_mode: str = "default",
    pre_agent_setup: list[str] | None = None,
) -> str | None:
    """Validate the selected native task grants before staging either arm."""
    import tomllib

    from skillevaluator.tier3.harbor.adapter import _NATIVE_SOURCE_IGNORE, _native_task_dirs, _native_task_toml_updates

    native_dir = skill_path / "evals" / "harbor"
    if not native_dir.is_dir():
        return None
    task_dirs = _native_task_dirs(native_dir, ignore=_NATIVE_SOURCE_IGNORE)
    for task_dir in task_dirs[:max_cases]:
        try:
            environment = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8")).get("environment") or {}
        except (OSError, ValueError):
            continue
        servers = environment.get("mcp_servers") if isinstance(environment, dict) else None
        if error := task_mcp_error(servers, agents):
            return error
        if not servers:
            continue
        # The Gym judge always supplies the provider template. Only the names affect which
        # updates run. Each TOML round trip can change an escape in an otherwise untouched arg.
        for _ in _native_task_toml_updates(
            grading_mode=grading_mode,
            verifier_names=("SKILL_EVAL_LLM_PROVIDER",),
            pre_agent_setup=pre_agent_setup,
        ):
            try:
                import toml

                staged = tomllib.loads(toml.dumps({"mcp_servers": servers}))["mcp_servers"]
            except Exception:
                break  # Staging reports a task it cannot re-render.
            if staged == servers:
                break
            servers = staged
            if error := task_mcp_error(servers, agents):
                return error
    return None


def task_mcp_config_errors(
    skill_path: Path,
    agents: Sequence[str],
    task_source: object,
    max_cases: int | None = None,
    *,
    grading_mode: str = "default",
    pre_agent_setup: list[str] | None = None,
) -> list[str]:
    """Validate task grants against the selected agents and task source."""
    if max_cases is not None and (isinstance(max_cases, bool) or not isinstance(max_cases, int) or max_cases < 1):
        return ["max_cases must be >= 1"]
    if uses_native_harbor_tasks(skill_path, task_source):
        error = native_mcp_servers_error(
            skill_path, agents, max_cases, grading_mode=grading_mode, pre_agent_setup=pre_agent_setup
        )
    else:
        error = mcp_servers_error(skill_path, agents)
    return [error] if error else []


def nemo_gym_config_errors(
    skill_path: Path,
    *,
    agents: Sequence[str] = (),
    stop_on_pass: bool | None = None,
    timeout_multiplier: float | None = None,
    agent_runtime_preflight: bool | None = None,
    custom_dockerfile_mode: str | None = None,
    run_options: dict[str, Any] | None = None,
) -> list[str]:
    """Reject ``evals/config.yml`` settings the NeMo Gym backend cannot honor, before any dataset work.

    A setting also given on the command line is skipped here: the CLI value wins, and
    ``nemo_gym_capability_errors`` already rejects an unsupported CLI value.
    """
    from skillevaluator.tier3.evals_config import EvalsConfigError, load_evals_config

    try:
        config, _config_path = load_evals_config(skill_path)
    except EvalsConfigError as exc:
        return [str(exc)]
    harbor = config.get("harbor") or {}
    unsupported_config = {
        name: harbor.get(name)
        for name in (*_UNSUPPORTED_BUDGET_CONFIG, *(name for name, _flag in _UNSUPPORTED_ENABLED_OPTIONS))
        if (run_options or {}).get(name) is None
    }
    # Any CLI case selector, --max-cases included, overrides harbor.cases.
    if not any((run_options or {}).get(name) for name, _flag in _CASE_SELECTION_FLAGS) and (
        (run_options or {}).get("max_cases") is None
    ):
        unsupported_config["cases"] = harbor.get("cases")
    errors = nemo_gym_harbor_only_option_errors(unsupported_config, from_config=True)
    if stop_on_pass is None and harbor.get("stop_on_pass"):
        errors.append("harbor.stop_on_pass is not supported with --backend nemo-gym yet")
    if agent_runtime_preflight is None and harbor.get("agent_runtime_preflight"):
        errors.append("harbor.agent_runtime_preflight applies to the Harbor backend only")
    # No Gym run reads these settings; zero retries is Gym's own behavior.
    if harbor.get("trial_retries"):
        errors.append("harbor.trial_retries is not supported with --backend nemo-gym yet")
    errors.extend(
        f"plugin.{name} is not supported with --backend nemo-gym" for name in sorted(config.get("plugin") or {})
    )
    max_cases = (run_options or {}).get("max_cases")
    if max_cases is None:
        max_cases = harbor.get("max_cases")
    grading_mode = (run_options or {}).get("grading_mode") or (config.get("grading") or {}).get("mode", "default")
    errors.extend(
        task_mcp_config_errors(
            skill_path,
            agents,
            harbor.get("task_source", "auto"),
            max_cases,
            grading_mode=grading_mode,
            pre_agent_setup=harbor.get("pre_agent_setup"),
        )
    )
    if "storage_mb" in (harbor.get("resources") or {}):
        errors.append("harbor.resources.storage_mb is not supported with --backend nemo-gym")
    return errors
