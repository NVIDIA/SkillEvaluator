# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harbor agent wrappers for native plugin loading (with-plugin arm only).

Each wrapper keeps the Harbor agent (and any SkillEvaluator routing wrapper it
extends) unchanged, except for its launch command:

* ``/bin/sh /skilleval/native/setup.sh`` runs right before the launch pipeline,
  after Harbor's agent setup and the launch line's own PATH/nvm/env commands, in
  the same environment (``CLAUDE_CONFIG_DIR``, ``CODEX_HOME``,
  ``HERMES_HOME``). It stages per-run config and writes the load census to
  ``/logs/agent/skilleval-load-census.json``. It never fails the launch; a
  failed step is reported in the census instead.
* Claude Code gets the documented ``--plugin-dir`` flag.
* OpenCode gets ``OPENCODE_CONFIG`` and ``OPENCODE_CONFIG_DIR``.

No wrapper adds a permission-bypass flag; the launch flags are Harbor's own.

Only Harbor's launch command is rewritten. It is recognized on its launcher
line (the command up to the `` -- `` prompt separator, or the whole command
when the agent reads its prompt from an env var; it must be a single line) at a
shell-command boundary. Harbor's setup commands carry task and
plugin text (MCP JSON, YAML heredocs, skill paths) after their first line, so
that text can never take the launch's place. Every launch pattern is linear
(no nested or overlapping quantifiers). A run whose launch never appears, or
that shows a second launch, fails instead of silently running without the
plugin.
"""

from __future__ import annotations

import logging
import re
import shlex
from typing import TYPE_CHECKING, Any, ClassVar

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.agents.installed.codex import Codex
from harbor.agents.installed.hermes import Hermes
from harbor.agents.installed.opencode import OpenCode

from skillevaluator.tier3.harbor.hermes_agent import SkillEvaluatorHermes
from skillevaluator.tier3.harbor.installed_agents import SkillEvaluatorCodex
from skillevaluator.tier3.harbor.local_agents import (
    SetupNetworkErrorAgent,
    SkillEvaluatorClaudeCode,
    SkillEvaluatorGatewayClaudeCode,
    SkillEvaluatorGatewayCodex,
    SkillEvaluatorGatewayOpenCode,
    SkillEvaluatorLocalClaudeCode,
    SkillEvaluatorLocalCodex,
    SkillEvaluatorLocalNvidiaBuildClaudeCode,
    SkillEvaluatorLocalNvidiaBuildCodex,
    SkillEvaluatorLocalOpenCode,
    SkillEvaluatorNvidiaBuildClaudeCode,
    SkillEvaluatorNvidiaBuildCodex,
    SkillEvaluatorOpenCode,
)
from skillevaluator.tier3.harbor.pi_agent import SkillEvaluatorPi
from skillevaluator.tier3.plugin_native import SETUP_SCRIPT, ClaudeCodeAdapter, OpenCodeAdapter

if TYPE_CHECKING:
    from harbor.environments.base import BaseEnvironment

logger = logging.getLogger(__name__)

#: A shell-command boundary: the start of the line or a ``;``, ``&``, or ``|`` separator.
_COMMAND_START = r"(?:^|[;&|])[ \t]*"


class NativeLaunchError(RuntimeError):
    """Native plugin loading did not see exactly one Harbor launch command in an agent run."""


#: Native setup as a group that always succeeds, joined to the launch pipeline with ``&&``.
_SETUP_GROUP = f"{{ /bin/sh {shlex.quote(SETUP_SCRIPT)} </dev/null >/dev/null 2>&1 || true; }} && "


def _pipeline_start(launcher: str, launch_at: int) -> int:
    """Index where the pipeline holding Harbor's launch begins, after Harbor's own setup commands.

    The setup group goes there, so the commands before the launch (PATH and nvm
    initialization, env exports, conditionals) run first and keep their exit
    behavior: after ``;``/``&&`` (or at the start) ``{ setup; } && pipeline``
    runs and returns exactly what the pipeline alone would. Any other boundary
    (``||``, background ``&``, a subshell or quote still open) is not a Harbor
    launch shape and fails closed.
    """
    quote = ""
    depth = 0
    start = 0
    boundary = ""
    i = 0
    while i < launch_at:
        char = launcher[i]
        if quote:
            if char == "\\" and quote == '"':
                i += 2
                continue
            if char == quote:
                quote = ""
        elif char == "\\":
            i += 2
            continue
        elif char in "'\"":
            quote = char
        elif char in "({":
            depth += 1
        elif char in ")}":
            depth -= 1
        elif depth == 0 and char in ";&|":
            pair = launcher[i : i + 2]
            if pair in {"&&", "||"}:
                boundary, start = pair, i + 2
                i += 2
                continue
            if char != "|":
                boundary, start = char, i + 1
        i += 1
    if quote or depth != 0 or boundary in {"||", "&"}:
        raise NativeLaunchError(f"unsupported command boundary before the native launch: {boundary or quote!r}")
    while start < launch_at and launcher[start] in " \t":
        start += 1
    return start


class _NativePluginLoadMixin(SetupNetworkErrorAgent):
    """Run the native setup script right before the agent's launch command."""

    #: Harbor's launch, matched on the single launcher line only (see the module docstring).
    _SKILLEVAL_LAUNCH_RE: ClassVar[re.Pattern[str]] = re.compile(r"(?!)")
    #: Harbor passes the prompt after `` -- `` (Codex, OpenCode); Claude Code and Hermes read it from an env var.
    _SKILLEVAL_PROMPT_SEPARATOR: ClassVar[bool] = True

    def _skilleval_rewrite_launcher(self, launcher: str, match: re.Match[str]) -> str:  # noqa: ARG002
        return launcher

    def _skilleval_launch_env(self) -> dict[str, str]:
        return {}

    def _skilleval_launch_shape(self, launcher: str) -> bool:  # noqa: ARG002
        """Extra checks on the launcher line beyond the launch pattern (Harbor's launch shape)."""
        return True

    def _skilleval_launch_match(self, command: str) -> tuple[str, str, str, re.Match[str]] | None:
        """Split Harbor's launch command, or return ``None`` for any other command."""
        launcher, separator, prompt = command.partition(" -- ")
        if self._SKILLEVAL_PROMPT_SEPARATOR and not separator:
            return None
        # Harbor's launcher is one line; a heredoc or multi-line setup command
        # carries task and plugin text after its first line and is never the launch.
        if "\n" in launcher or "\r" in launcher:
            return None
        match = self._SKILLEVAL_LAUNCH_RE.search(launcher)
        if match is None or not self._skilleval_launch_shape(launcher):
            return None
        return launcher, separator, prompt, match

    def skilleval_native_command(self, command: str, env: dict[str, str] | None) -> tuple[str, dict[str, str] | None]:
        """Return the launch command and env with native setup applied (once per agent run).

        Raises :class:`NativeLaunchError` when a second launch-shaped command
        arrives in the same run: the first one then was not the real launch,
        and the real one would run without the plugin.
        """
        found = self._skilleval_launch_match(command)
        if found is None:
            return command, env
        if getattr(self, "_skilleval_native_started", False):
            previous = getattr(self, "_skilleval_native_launch", "")
            logger.error("Native plugin setup already ran for an earlier launch-shaped command: %.200s", previous)
            raise NativeLaunchError(
                "native plugin loading saw a second launch command in one agent run; the plugin setup already "
                "ran for an earlier command, so this launch would run without the plugin"
            )
        launcher, separator, prompt, match = found
        # The launch pattern starts at its boundary character; the command word follows it.
        word = match.start() + (launcher[match.start() : match.start() + 1] in {";", "&", "|"})
        start = _pipeline_start(launcher, len(launcher) - len(launcher[word:].lstrip(" \t")))
        rewritten = self._skilleval_rewrite_launcher(launcher, match)
        if rewritten[:start] != launcher[:start]:
            raise NativeLaunchError("native launcher rewrite changed the command before the launch pipeline")
        self._skilleval_native_started = True
        self._skilleval_native_launch = launcher
        launch_env = self._skilleval_launch_env()
        command = rewritten[:start] + _SETUP_GROUP + rewritten[start:] + separator + prompt
        return command, ({**(env or {}), **launch_env} if launch_env else env)

    async def run(self, instruction: str, environment: BaseEnvironment, context: Any) -> None:
        """Run Harbor's agent; fail when its launch command never got the native setup."""
        self._skilleval_native_started = False
        self._skilleval_native_launch = ""
        await super().run(instruction=instruction, environment=environment, context=context)  # type: ignore[misc]
        if not self._skilleval_native_started:
            raise NativeLaunchError(
                "native plugin loading did not find the Harbor launch command for this agent, so the "
                "with-plugin arm ran without the plugin; the Harbor agent's launch command may have changed"
            )

    async def exec_as_agent(
        self,
        environment: BaseEnvironment,
        command: str,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout_sec: int | None = None,
    ) -> Any:
        command, env = self.skilleval_native_command(command, env)
        return await super().exec_as_agent(  # type: ignore[misc]
            environment,
            command=command,
            env=env,
            cwd=cwd,
            timeout_sec=timeout_sec,
        )


class _NativeClaudeCodeMixin(_NativePluginLoadMixin):
    # Harbor pipes the prompt in from an env var:
    # ``...; printf "%s" "$<var>" | claude --verbose --output-format=stream-json ... --print 2>&1 | tee ...``.
    # (Harbor 0.13 passed it after ``--print -- <prompt>``; that shape still matches.)
    _SKILLEVAL_LAUNCH_RE = re.compile(_COMMAND_START + r"(?P<cli>claude)[ \t]+--verbose\b")
    _SKILLEVAL_PROMPT_SEPARATOR = False
    _PRINT_FLAG_RE: ClassVar[re.Pattern[str]] = re.compile(r"[ \t]--print(?:[ \t]|$)")

    def _skilleval_launch_shape(self, launcher: str) -> bool:
        match = self._SKILLEVAL_LAUNCH_RE.search(launcher)
        if match is None:
            return False
        rest = launcher[match.end() :]
        return "--output-format=stream-json" in rest and self._PRINT_FLAG_RE.search(rest) is not None

    def _skilleval_rewrite_launcher(self, launcher: str, match: re.Match[str]) -> str:
        flag = f" --plugin-dir {shlex.quote(ClaudeCodeAdapter.plugin_dir)}"
        return launcher[: match.end("cli")] + flag + launcher[match.end("cli") :]


class _NativeCodexMixin(_NativePluginLoadMixin):
    # Harbor clears unselected fallback credentials with empty shell assignments
    # before launching Codex. Keep them on the launch side of the setup group.
    _SKILLEVAL_LAUNCH_RE = re.compile(
        _COMMAND_START + r"(?:CODEX_API_KEY=[ \t]+)?(?:OPENAI_API_KEY=[ \t]+)?codex[ \t]+exec\b"
    )


class _NativeOpenCodeMixin(_NativePluginLoadMixin):
    # Harbor: ``. ~/.nvm/nvm.sh; opencode --model=<model> run --format=json ... -- <prompt>``.
    _SKILLEVAL_LAUNCH_RE = re.compile(_COMMAND_START + r"opencode[ \t]+--model=[^ \t]+[ \t]+run\b")

    def _skilleval_launch_env(self) -> dict[str, str]:
        return OpenCodeAdapter().launch_env()


class _NativeHermesMixin(_NativePluginLoadMixin):
    # Harbor: ``export PATH=... && hermes --yolo chat -q "$HARBOR_INSTRUCTION" ...`` on one line.
    # Each flag token matches one way only (``-`` or ``--``, then a word character),
    # so a long run of dashes cannot backtrack exponentially (CodeQL py/redos).
    _SKILLEVAL_LAUNCH_RE = re.compile(_COMMAND_START + r"hermes(?:[ \t]+-{1,2}\w[\w-]*)*[ \t]+chat\b")
    _SKILLEVAL_PROMPT_SEPARATOR = False


class NativeClaudeCode(_NativeClaudeCodeMixin, ClaudeCode):
    """Claude Code with the plugin loaded through ``--plugin-dir``."""


class NativeContainerClaudeCode(_NativeClaudeCodeMixin, SkillEvaluatorClaudeCode):
    """The container Claude Code wrapper (Vertex AI routing, the installer's Node/npm skip, setup network
    failures renamed) with the plugin loaded through ``--plugin-dir``: the same base as the baseline arms."""


class NativeGatewayClaudeCode(_NativeClaudeCodeMixin, SkillEvaluatorGatewayClaudeCode):
    """Gateway-routed Claude Code with the plugin loaded through ``--plugin-dir``."""


class NativeNvidiaBuildClaudeCode(_NativeClaudeCodeMixin, SkillEvaluatorNvidiaBuildClaudeCode):
    """NVIDIA Build-routed Claude Code with the plugin loaded through ``--plugin-dir``."""


class NativeCodex(_NativeCodexMixin, SkillEvaluatorCodex):
    """Codex with plugin rules and MCP servers staged into ``$CODEX_HOME``."""


class NativeGatewayCodex(_NativeCodexMixin, SkillEvaluatorGatewayCodex):
    """Gateway-routed Codex with plugin rules and MCP servers staged into ``$CODEX_HOME``."""


class NativeNvidiaBuildCodex(_NativeCodexMixin, SkillEvaluatorNvidiaBuildCodex):
    """NVIDIA Build-routed Codex with plugin rules and MCP servers staged into ``$CODEX_HOME``."""


class NativeOpenCode(_NativeOpenCodeMixin, OpenCode):
    """OpenCode with ``OPENCODE_CONFIG`` and ``OPENCODE_CONFIG_DIR`` pointing at the staged plugin."""


class NativeInstalledOpenCode(_NativeOpenCodeMixin, SkillEvaluatorOpenCode):
    """Installer-aware OpenCode (the Docker-engine baselines' wrapper) with the staged plugin config."""


class NativeGatewayOpenCode(_NativeOpenCodeMixin, SkillEvaluatorGatewayOpenCode):
    """Gateway-routed OpenCode with the staged plugin config."""


class NativeHermes(_NativeHermesMixin, Hermes):
    """Hermes with the load census written before launch."""


class NativeNvidiaBuildHermes(_NativeHermesMixin, SkillEvaluatorHermes):
    """Pinned NVIDIA Build Hermes with the load census written before launch."""


class _NativePiMixin(_NativePluginLoadMixin):
    # Harbor stages the skills, then launches with the prompt as a positional argument:
    # ". ~/.nvm/nvm.sh; mkdir -p <sessions> && [PI_CODING_AGENT_DIR=...] pi --print --mode json
    # --session-dir ... --provider ... --model ... PROMPT 2>&1 </dev/null | ... | tee ...".
    # Harbor may assign the isolated config dir inline before the CLI; that is the only inline prefix.
    _SKILLEVAL_LAUNCH_RE = re.compile(
        _COMMAND_START + r"(?:PI_CODING_AGENT_DIR=[^ \t]+[ \t]+)?pi[ \t]+--print[ \t]+--mode[ \t]+json\b"
    )
    _SKILLEVAL_PROMPT_SEPARATOR = False
    _skilleval_quoted_prompt: str | None = None

    async def run(self, instruction: str, environment: BaseEnvironment, context: Any) -> None:
        # Pi embeds the shlex-quoted prompt inside the launcher line, so a
        # multiline task puts the launch command's only legitimate newline
        # inside that quoted argument; keep it out of the single-line check.
        self._skilleval_quoted_prompt = shlex.quote(self.render_instruction(instruction))
        try:
            await super().run(instruction=instruction, environment=environment, context=context)
        finally:
            self._skilleval_quoted_prompt = None

    def _skilleval_launch_match(self, command: str) -> tuple[str, str, str, re.Match[str]] | None:
        quoted = self._skilleval_quoted_prompt
        if quoted:
            # Anchor on the prompt hard against the launch tail: a one-word
            # instruction (``pi``, ``json``) also occurs earlier in the launcher
            # line (the config path, ``--mode json``), so a bare substring cut
            # would truncate the launcher and skip the native setup.
            prompt_and_tail = f"{quoted} 2>&1 </dev/null"
            if prompt_and_tail in command:
                before, _, after = command.partition(prompt_and_tail)
                found = super()._skilleval_launch_match(before)
                if found is None:
                    return None
                launcher, separator, prompt, match = found
                return launcher, separator, prompt_and_tail + after + prompt, match
        return super()._skilleval_launch_match(command)


class NativePi(_NativePiMixin, SkillEvaluatorPi):
    """The pinned pi wrapper with the native setup group in front of its launch."""


# Private baseline and wrapper arms need the same setup-phase error boundary
# as native arms, without adding native setup, flags, or config to their launch.
class PrivateClaudeCode(SetupNetworkErrorAgent, ClaudeCode):
    """Stock Claude Code with setup-only network error classification."""


class PrivateContainerClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorClaudeCode):
    """Container Claude Code with setup-only network error classification."""


class PrivateGatewayClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorGatewayClaudeCode):
    """Gateway Claude Code with setup-only network error classification."""


class PrivateNvidiaBuildClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorNvidiaBuildClaudeCode):
    """NVIDIA Build Claude Code with setup-only network error classification."""


class PrivateCodex(SetupNetworkErrorAgent, Codex):
    """Stock Codex with setup-only network error classification."""


class PrivateInstalledCodex(SetupNetworkErrorAgent, SkillEvaluatorCodex):
    """Installer-aware Codex with setup-only network error classification."""


class PrivateGatewayCodex(SetupNetworkErrorAgent, SkillEvaluatorGatewayCodex):
    """Gateway Codex with setup-only network error classification."""


class PrivateNvidiaBuildCodex(SetupNetworkErrorAgent, SkillEvaluatorNvidiaBuildCodex):
    """NVIDIA Build Codex with setup-only network error classification."""


class PrivateOpenCode(SetupNetworkErrorAgent, OpenCode):
    """Stock OpenCode with setup-only network error classification."""


class PrivateInstalledOpenCode(SetupNetworkErrorAgent, SkillEvaluatorOpenCode):
    """Installer-aware OpenCode with setup-only network error classification."""


class PrivateGatewayOpenCode(SetupNetworkErrorAgent, SkillEvaluatorGatewayOpenCode):
    """Gateway OpenCode with setup-only network error classification."""


class PrivateHermes(SetupNetworkErrorAgent, Hermes):
    """Stock Hermes with setup-only network error classification."""


class PrivateNvidiaBuildHermes(SetupNetworkErrorAgent, SkillEvaluatorHermes):
    """NVIDIA Build Hermes with setup-only network error classification."""


class PrivatePi(SetupNetworkErrorAgent, SkillEvaluatorPi):
    """The pinned pi wrapper with setup-only network error classification."""


class PrivateLocalClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorLocalClaudeCode):
    """Local Claude Code with setup-only network error classification."""


class PrivateLocalCodex(SetupNetworkErrorAgent, SkillEvaluatorLocalCodex):
    """Local Codex with setup-only network error classification."""


class PrivateLocalOpenCode(SetupNetworkErrorAgent, SkillEvaluatorLocalOpenCode):
    """Local OpenCode with setup-only network error classification."""


class PrivateLocalNvidiaBuildClaudeCode(SetupNetworkErrorAgent, SkillEvaluatorLocalNvidiaBuildClaudeCode):
    """Local NVIDIA Build Claude Code with setup-only network error classification."""


class PrivateLocalNvidiaBuildCodex(SetupNetworkErrorAgent, SkillEvaluatorLocalNvidiaBuildCodex):
    """Local NVIDIA Build Codex with setup-only network error classification."""
