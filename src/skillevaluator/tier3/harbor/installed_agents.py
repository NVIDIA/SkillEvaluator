# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep Harbor's bootstrap dependencies aligned with its installer branches.

The Claude Code, Codex and OpenCode wrappers request distribution Node/npm only
on the installer branch that uses it. The Claude Code and Codex wrappers also
retry a failed agent CLI install, since a dropped download or a package mirror
error otherwise fails the trial before the agent starts.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, ClassVar

from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.opencode import OpenCode

from skillevaluator.tier3.eval_core.log_converters import OPENCODE_STATUS_TOOLS
from skillevaluator.tier3.harbor import codex_progress
from skillevaluator.tier3.output_provenance import write_output_file_atomically
from skillevaluator.utils.redaction import redact_sensitive_text

if TYPE_CHECKING:
    from harbor.agents.installed.base import BaseInstalledAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
    from harbor.models.trajectories import Trajectory

# Harbor's installers download over HTTPS but never request a CA bundle; apt
# images used to get one only as a dependency of the skipped npm package.
_CA_BUNDLE_PREDICATE = "[ -s /etc/ssl/certs/ca-certificates.crt ] || [ -s /etc/pki/tls/certs/ca-bundle.crt ]"
_INSTALLER_BRANCHES = frozenset({"system", "bundled", "bundled-without-ca"})
# Harbor runs each installer once. Its install() skips a CLI that an earlier
# attempt already installed, so rerunning it after a failure is safe.
_INSTALL_ATTEMPTS = 3
_INSTALL_RETRY_BASE_DELAY_SEC = 2.0
# A slow failure (a connect that hangs, say) is not retried when it used more
# than this share of the agent setup timeout, so the trial still ends with the
# install error instead of Harbor's setup timeout.
_INSTALL_RETRY_MAX_ATTEMPT_SHARE = 1 / 3
# The retry warning keeps the end of Harbor's error, which holds the failed
# command's stderr; Harbor logs the full output only at debug level.
_INSTALL_FAILURE_DETAIL_CHARS = 200


def _install_failure_detail(exc: BaseException) -> str:
    # Redact before truncating so a credential cut at the boundary is still
    # recognized, and fold Harbor's stdout/stderr lines into one log line.
    detail = " ".join(redact_sensitive_text(str(exc)).split())
    if len(detail) > _INSTALL_FAILURE_DETAIL_CHARS:
        return "..." + detail[-_INSTALL_FAILURE_DETAIL_CHARS:]
    return detail


async def _install_with_retries(
    agent: BaseInstalledAgent,
    install: Callable[[BaseEnvironment], Awaitable[None]],
    environment: BaseEnvironment,
) -> None:
    # Retry only a Harbor command that exited non-zero. Probe, transport and
    # cancellation errors propagate, and all attempts share Harbor's agent
    # setup timeout. The agent cannot see Harbor's timeout multiplier, so the
    # budget is the agent's unscaled default; a larger multiplier only makes
    # the guard skip a retry that would have fit.
    budget_sec = agent.DEFAULT_SETUP_TIMEOUT_SEC
    started = monotonic()
    for attempt in range(1, _INSTALL_ATTEMPTS + 1):
        attempt_started = monotonic()
        try:
            await install(environment)
            return
        except NonZeroAgentExitCodeError as exc:
            if attempt == _INSTALL_ATTEMPTS:
                raise
            now = monotonic()
            attempt_sec = now - attempt_started
            delay = _INSTALL_RETRY_BASE_DELAY_SEC * attempt
            detail = _install_failure_detail(exc)
            # Assume another attempt takes as long as this one.
            if (
                attempt_sec > budget_sec * _INSTALL_RETRY_MAX_ATTEMPT_SHARE
                or now - started + delay + attempt_sec > budget_sec
            ):
                agent.logger.warning(
                    "%s install attempt %d of %d failed with %s after %.0fs; not retrying, another "
                    "attempt would not fit the %.0fs agent setup timeout: %s",
                    agent.name(),
                    attempt,
                    _INSTALL_ATTEMPTS,
                    type(exc).__name__,
                    attempt_sec,
                    budget_sec,
                    detail,
                )
                raise
            agent.logger.warning(
                "%s install attempt %d of %d failed with %s; retrying in %.0fs: %s",
                agent.name(),
                attempt,
                _INSTALL_ATTEMPTS,
                type(exc).__name__,
                delay,
                detail,
            )
            await asyncio.sleep(delay)


async def _installer_dependencies(
    environment: BaseEnvironment,
    dependencies: tuple[str, ...],
    *,
    system_npm_predicate: str,
) -> tuple[str, ...]:
    if not {"nodejs", "npm"}.intersection(dependencies):
        return dependencies

    # Match the pinned Harbor installer's branch before removing prerequisites.
    # Codex and OpenCode supply Node via NVM on glibc; Claude's native installer
    # needs no Node. All three still need system npm on their fallback branches.
    result = await environment.exec(
        command=(
            f"if {system_npm_predicate}; then printf '%s' system; "
            f"elif {_CA_BUNDLE_PREDICATE}; then printf '%s' bundled; "
            "else printf '%s' bundled-without-ca; fi"
        ),
        user="root",
    )
    installer = (result.stdout or "").strip()
    if result.return_code != 0 or installer not in _INSTALLER_BRANCHES:
        raise RuntimeError("Could not determine agent installer system dependency requirements")
    if installer == "system":
        return dependencies
    bundled = tuple(dependency for dependency in dependencies if dependency not in {"nodejs", "npm"})
    if installer == "bundled-without-ca":
        return (*bundled, "ca_certificates")
    return bundled


class _CodexProgress:
    """Keep only event metadata on the host. Cancellation can remove the container before log export."""

    def __init__(self) -> None:
        self.started = monotonic()
        self.events: deque[dict[str, str | int | float]] = deque(maxlen=codex_progress.MAX_EVENTS)
        self.pending = ""
        self.skipping = False
        self.saved = False

    async def feed(self, text: str, stream: str) -> None:
        if stream != "stdout":
            return
        # Skip an oversized record through its newline, even if a suffix looks like valid JSON.
        pieces = text.split("\n")
        for index, piece in enumerate(pieces):
            complete = index < len(pieces) - 1
            if self.skipping or len(self.pending) + len(piece) > 65536:
                self.pending = ""
                self.skipping = not complete
            elif complete:
                self._record(self.pending + piece)
                self.pending = ""
            else:
                self.pending += piece

    def _record(self, line: str) -> None:
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            return
        kind = obj.get("type") if isinstance(obj, dict) else None
        if kind not in codex_progress.EVENT_TYPES:
            return
        event: dict[str, str | int | float] = {"type": kind, "elapsed_sec": round(monotonic() - self.started, 3)}
        item = obj.get("item")
        if isinstance(item, dict):
            item_type = item.get("type")
            if item_type in codex_progress.ITEM_TYPES:
                event["item_type"] = item_type
            code = item.get("exit_code")
            if item_type == "command_execution" and codex_progress.is_exit_code(code):
                event["exit_code"] = code
        self.events.append(event)

    def save(self, logs_dir: Path) -> None:
        if not self.events or self.saved:
            return
        text = "".join(json.dumps(event) + "\n" for event in self.events)
        temporary: Path | None = None
        try:
            # The agent can write to this directory. Never follow a link in it, and let the
            # host's timeline replace any file the agent left under the final name.
            if logs_dir.is_symlink():
                return
            fd, name = tempfile.mkstemp(prefix=".codex.partial.", suffix=".tmp", dir=logs_dir)
            temporary = Path(name)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            # Harbor mounts the agent logs, but their trial-directory parent stays on the host.
            write_output_file_atomically(logs_dir.parent / codex_progress.receipt_name(text), b"")
            temporary.replace(logs_dir / codex_progress.FILENAME)
            self.saved = True
        except (OSError, ValueError):
            # Best effort. Preserve the original timeout or cancellation.
            if temporary is not None:
                with contextlib.suppress(OSError):
                    temporary.unlink()


class SkillEvaluatorCodex(Codex):
    """Avoid a redundant distribution Node/npm install before Harbor's NVM."""

    _run_progress: _CodexProgress | None = None

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # Harbor's agent timeout also covers session export after the CLI exits.
        progress = _CodexProgress()
        self._run_progress = progress
        try:
            await super().run(instruction=instruction, environment=environment, context=context)
        except (asyncio.CancelledError, KeyboardInterrupt, TimeoutError):
            progress.save(self.logs_dir)
            raise
        finally:
            self._run_progress = None

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        from skillevaluator.tier3.harbor.secure_docker_environment import SkillEvaluatorDockerEnvironment

        async def execute() -> Any:
            return await super(SkillEvaluatorCodex, self).exec_as_agent(
                environment, command=command, env=env, cwd=cwd, timeout_sec=timeout_sec
            )

        if (
            not isinstance(environment, SkillEvaluatorDockerEnvironment)
            or "codex exec " not in command
            or "--json " not in command
        ):
            return await execute()
        progress = self._run_progress or _CodexProgress()
        progress.started = monotonic()
        try:
            with environment.scoped_output_callback(progress.feed):
                return await execute()
        except (asyncio.CancelledError, KeyboardInterrupt, TimeoutError):
            progress.save(self.logs_dir)
            raise

    async def install(self, environment: BaseEnvironment) -> None:
        await _install_with_retries(self, super().install, environment)

    async def ensure_system_dependencies(
        self,
        environment: BaseEnvironment,
        dependencies: tuple[str, ...],
    ) -> None:
        dependencies = await _installer_dependencies(
            environment,
            dependencies,
            system_npm_predicate="ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]",
        )
        await super().ensure_system_dependencies(environment, dependencies)


class SkillEvaluatorClaudeCode(ClaudeCode):
    """Avoid distribution Node/npm for Harbor's native Claude installer."""

    async def install(self, environment: BaseEnvironment) -> None:
        await _install_with_retries(self, super().install, environment)

    async def ensure_system_dependencies(
        self,
        environment: BaseEnvironment,
        dependencies: tuple[str, ...],
    ) -> None:
        dependencies = await _installer_dependencies(
            environment,
            dependencies,
            system_npm_predicate="command -v apk >/dev/null 2>&1",
        )
        await super().ensure_system_dependencies(environment, dependencies)


class SkillEvaluatorOpenCode(OpenCode):
    """Avoid a redundant distribution Node/npm install before Harbor's NVM."""

    # Headless trials never use OpenCode's undo, and its snapshot can EPIPE on a
    # workspace without .git (#757). opencode_config can turn it back on.
    # Newer OpenCode renames this key to "snapshots"; update it when bumping OPENCODE_VERSION.
    _DEFAULT_CONFIG: ClassVar[dict[str, Any]] = {"snapshot": False}

    def _convert_events_to_trajectory(self, events: list[dict[str, Any]]) -> Trajectory | None:
        normalized = []
        step_outcomes: list[dict[str, bool]] = []
        turn_outcomes: dict[str, bool] | None = None
        for event in events:
            part = event.get("part")
            if event.get("type") == "step_start":
                turn_outcomes = {}
            elif event.get("type") == "step_finish" and turn_outcomes is not None:
                step_outcomes.append(turn_outcomes)
                turn_outcomes = None
            elif (
                event.get("type") == "tool_use" and isinstance(part, dict) and part.get("tool") in OPENCODE_STATUS_TOOLS
            ):
                state = part.get("state")
                if isinstance(state, dict) and state.get("status") in ("pending", "running"):
                    continue
                call_id = part.get("callID", part.get("id"))
                if (
                    turn_outcomes is not None
                    and call_id
                    and isinstance(state, dict)
                    and state.get("status") in ("completed", "error")
                ):
                    failed = state["status"] == "error"
                    turn_outcomes[call_id] = failed
                    output = (state.get("error") if failed else None) or state.get("output") or ""
                    event = {**event, "part": {**part, "state": {**state, "output": output}}}
            if event.get("type") == "tool_use" and isinstance(part, dict) and part.get("tool") == "bash":
                state = part.get("state")
                if isinstance(state, dict) and state.get("status") in {"completed", "error"}:
                    metadata = state.get("metadata")
                    exit_code = metadata.get("exit") if isinstance(metadata, dict) else None
                    if type(exit_code) is int:
                        if turn_outcomes is not None and (call_id := part.get("callID", part.get("id"))):
                            turn_outcomes[call_id] = exit_code != 0
                        # Harbor retains output but drops metadata.exit from its ATIF observation.
                        # "Exit code: N" is a header spelling the plugin failure scanner skips, so a
                        # leading error line in the output is still read as the first line.
                        output = f"Exit code: {exit_code}\n{state.get('output') or ''}"
                        event = {**event, "part": {**part, "state": {**state, "output": output}}}
            normalized.append(event)
        trajectory = super()._convert_events_to_trajectory(normalized)
        if trajectory and any(step_outcomes):
            agent_steps = (step for step in trajectory.steps if step.source == "agent")
            for step, outcomes in zip(agent_steps, step_outcomes, strict=True):
                for result in step.observation.results if step.observation else ():
                    if result.source_call_id in outcomes:
                        result.extra = {**(result.extra or {}), "tool_result_is_error": outcomes[result.source_call_id]}
        return trajectory

    async def ensure_system_dependencies(
        self,
        environment: BaseEnvironment,
        dependencies: tuple[str, ...],
    ) -> None:
        # The predicate is the one Harbor's OpenCode install uses to choose
        # between distribution Node (musl) and NVM (glibc).
        dependencies = await _installer_dependencies(
            environment,
            dependencies,
            system_npm_predicate="ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]",
        )
        await super().ensure_system_dependencies(environment, dependencies)
