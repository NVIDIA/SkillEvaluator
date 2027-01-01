# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the MCP server and cookbook guides true to the code.

Their examples are copied by readers. These tests load the documented examples through
the real loaders, so an example cannot stop working without a test failing. Navigation
and links are checked by ``fern check`` in CI.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from skillevaluator.cli import cli, validate

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FENCE = re.compile(r"^```(?P<lang>\w*)(?: title=\"(?P<title>[^\"]+)\")?\n(?P<body>.*?)\n```$", re.DOTALL | re.MULTILINE)


def _page_text(stem: str) -> str:
    return (DOCS / f"{stem}.mdx").read_text(encoding="utf-8")


def _fenced_block(stem: str, title: str) -> str:
    for match in FENCE.finditer(_page_text(stem)):
        if match["title"] == title:
            return match["body"]
    raise AssertionError(f"docs/{stem}.mdx has no code block titled {title!r}")


def test_mcp_guide_examples_load_through_the_real_validators(tmp_path: Path) -> None:
    from skillevaluator.tier3.harbor.adapter import _load_mcp_servers, _validate_and_sanitize_custom_compose

    environment = tmp_path / "my-skill" / "evals" / "environment"
    (environment / "tool-api").mkdir(parents=True)
    (environment / "mcp_servers.toml").write_text(
        _fenced_block("mcp-servers", "evals/environment/mcp_servers.toml") + "\n", encoding="utf-8"
    )
    compose = environment / "docker-compose.yaml"
    compose.write_text(_fenced_block("mcp-servers", "evals/environment/docker-compose.yaml") + "\n", encoding="utf-8")

    servers = _load_mcp_servers(tmp_path / "my-skill", allowed_runtime_env={})
    _validate_and_sanitize_custom_compose(compose, allowed_env=set())
    sanitized = yaml.safe_load(compose.read_text(encoding="utf-8"))

    assert {server["name"]: server["transport"] for server in servers} == {
        "tool-api": "streamable-http",
        "local-tools": "stdio",
    }
    assert sanitized["services"]["main"] == {
        "depends_on": {"tool-api": {"condition": "service_healthy"}},
    }
    assert "healthcheck" in sanitized["services"]["tool-api"]


def test_mcp_guide_authenticated_and_stdio_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from skillevaluator.tier3.harbor.adapter import _load_mcp_servers

    skill = tmp_path / "my-skill"
    evals = skill / "evals"
    environment = evals / "environment"
    environment.mkdir(parents=True)
    (evals / "config.yml").write_text(_fenced_block("mcp-servers", "evals/config.yml") + "\n", encoding="utf-8")
    (environment / "mcp_servers.toml").write_text(
        "\n\n".join(
            _fenced_block("mcp-servers", title)
            for title in ("Authenticated HTTP server in mcp_servers.toml", "Stdio server environment in mcp_servers.toml")
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "MCP_SERVICE_TOKEN")
    monkeypatch.delenv("SKILLEVALUATOR_ALLOWED_MCP_HOSTS", raising=False)
    with pytest.raises(ValueError, match="unapproved host"):
        _load_mcp_servers(skill)

    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_HOSTS", "mcp.example.com")
    remote, stdio = _load_mcp_servers(skill)

    assert remote["transport"] == "streamable-http"
    assert remote["headers"] == {"Authorization": "Bearer ${MCP_SERVICE_TOKEN}"}
    assert stdio["transport"] == "stdio"
    assert stdio["env"] == {"TOOL_MODE": "read-only"}


def test_cookbook_skill_passes_strict_validation(tmp_path: Path) -> None:
    skill = tmp_path / "svc-cli"
    (skill / "evals" / "environment").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: svc-cli\n"
        "description: Read project and usage information from the Service API with the service-cli tool. "
        "Use when the user asks which Service projects they can access.\n---\n\n# Service CLI\n\nUse service-cli.\n",
        encoding="utf-8",
    )
    for relative in ("environment/Dockerfile", "config.yml", "evals.json"):
        block = _fenced_block("cookbook-authenticated-cli", f"svc-cli/evals/{relative}")
        (skill / "evals" / relative).write_text(block + "\n", encoding="utf-8")

    result = CliRunner().invoke(cli, ["tier3", "validate", str(skill), "--strict"])

    assert result.exit_code == 0, result.output
    dataset = json.loads((skill / "evals" / "evals.json").read_text(encoding="utf-8"))
    assert [case["expected_skill"] for case in dataset["evals"]] == ["svc-cli", "svc-cli", None]


def _section(stem: str, heading: str) -> str:
    """One level-two section of a page: from its heading to the next level-two heading."""
    page = _page_text(stem)
    start = page.find(f"\n## {heading}\n")
    assert start != -1, f"docs/{stem}.mdx has no '## {heading}' section"
    end = page.find("\n## ", start + 1)
    return page[start:] if end == -1 else page[start:end]


def _validate_commands(text: str) -> list[list[str]]:
    """The arguments of every ``skillevaluator validate`` command in the shell blocks of ``text``."""
    commands = []
    for block in FENCE.finditer(text):
        if block["lang"] not in {"bash", "sh", "shell"}:
            continue
        for line in re.sub(r"\\\n\s*", " ", block["body"]).splitlines():
            words = shlex.split(line, comments=True)
            if words[:2] == ["skillevaluator", "validate"]:
                commands.append(words[2:])
    return commands


def _create_named_paths(args: list[str]) -> None:
    """Create, relative to the working directory, what an example's target and path options must name."""
    options = {
        name: parameter
        for parameter in validate.params
        if isinstance(parameter, click.Option)
        for name in parameter.opts
    }
    named: list[tuple[str, click.Path]] = []
    index = 0
    while index < len(args):
        parameter = options.get(args[index])
        if parameter is None:
            if not args[index].startswith("-"):
                named.append((args[index], click.Path(file_okay=False)))
            index += 1
        elif parameter.is_flag or parameter.count:
            index += 1
        else:
            if isinstance(parameter.type, click.Path) and parameter.type.exists:
                named.append((args[index + 1], parameter.type))
            index += 2
    for name, kind in named:
        path = Path(name)
        if kind.file_okay:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        else:
            path.mkdir(parents=True, exist_ok=True)


BUNDLE_RUN_FLAGS = {
    "--plugin-load",
    "--lift-mode",
    "--probe-mcp",
    "--no-probe-mcp",
    "--probe-mcp-env",
    "--trial-retries",
}


def test_bundle_gate_examples_parse_with_the_real_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    commands = _validate_commands(_section("bundle-evaluation", "Use it in the combined gate"))
    # The command reference shows the new options in its own examples too.
    reference = _validate_commands(_section("cli-reference", "validate"))
    commands += [args for args in reference if BUNDLE_RUN_FLAGS & set(args)]

    assert commands, "docs/bundle-evaluation.mdx shows no validate command in its combined gate section"
    asks_for_tier_3 = []
    for index, args in enumerate(commands):
        # Each example gets a folder of its own, so one example's files cannot make another one parse.
        folder = tmp_path / f"example-{index}"
        folder.mkdir()
        monkeypatch.chdir(folder)
        _create_named_paths(args)
        context = validate.make_context("validate", list(args))
        params = context.params
        asks_for_tier_3.append(bool(params["agent_eval"] or params["full"]) or "3" in (params["tiers"] or ""))
    assert any(asks_for_tier_3), "none of the examples asks for Tier 3"


def test_tier1_reference_lists_the_packaged_semgrep_rules() -> None:
    """The code-integrity page names exactly the packaged rules, and reports every match as HIGH."""
    rules = yaml.safe_load((ROOT / "src" / "skillevaluator" / "config" / "semgrep_rules.yaml").read_text("utf-8"))
    documented = set(
        re.findall(r"`(skillevaluator\.(?:python|javascript|bash)\.[a-z-]+)`", _page_text("tier1-reference"))
    )

    assert documented == {rule["id"] for rule in rules["rules"]}
    # Semgrep ERROR maps to a HIGH finding, which fails the check.
    assert {rule["severity"] for rule in rules["rules"]} == {"ERROR"}


def test_docs_timeout_table_matches_the_generated_task_budgets(tmp_path: Path) -> None:
    """The budgets in the Tier 3 run reference are the ones a generated task and Harbor actually use."""
    import importlib

    from harbor.models.task.config import TaskConfig
    from tests.conftest import load_harbor_eval_template

    from skillevaluator.tier3.harbor import DOCKER_AGENT_IMPORT_PATHS
    from skillevaluator.tier3.harbor.adapter import _write_task_toml

    _write_task_toml(tmp_path, {"id": "budget-test", "expected_skill": "demo"}, has_skill=True, runtime_env={})
    config = TaskConfig.model_validate_toml((tmp_path / "task.toml").read_text(encoding="utf-8"))

    def setup_budget(agent: str) -> float:
        module_name, _, class_name = DOCKER_AGENT_IMPORT_PATHS[agent].partition(":")
        return getattr(importlib.import_module(module_name), class_name).DEFAULT_SETUP_TIMEOUT_SEC

    section = _page_text("tier3-run-reference").split("### Timeouts and concurrency", 1)[1].split("### Baseline", 1)[0]
    rows = {
        cells[0]: cells[1]
        for line in section.splitlines()
        if line.startswith("| ") and not line.startswith(("| Phase", "| ---"))
        for cells in [[cell.strip() for cell in line.strip("|").split("|")]]
    }
    budget = {
        "Environment build and start": config.environment.build_timeout_sec,
        "Agent run, for each attempt": config.agent.timeout_sec,
        "Verifier, which runs all grading": config.verifier.timeout_sec,
    }
    for phase, seconds in budget.items():
        assert rows[phase].startswith(f"{seconds:g} seconds"), (phase, rows[phase])
    setup_row = rows["Agent setup, such as installing the agent CLI"]
    assert setup_row == f"{setup_budget('codex'):g} seconds (`hermes`: {setup_budget('hermes'):g})"
    # Claude Code, OpenCode and pi share Codex's setup budget, so one row covers them.
    assert {setup_budget(agent) for agent in ("claude-code", "opencode", "pi")} == {setup_budget("codex")}

    # Three judge budgets and the one-minute reserve make up the verifier timeout the grading page describes.
    judge_budget = load_harbor_eval_template("harbor_template_docs_budget")._JUDGE_WALL_TIME_BUDGET_SEC
    assert 3 * judge_budget + 60 == config.verifier.timeout_sec
    grading = " ".join(_page_text("tier3-grading").split())
    assert f"({judge_budget:g} seconds by default)" in grading
    assert f"can use {3 * judge_budget:g} seconds" in grading


def test_openai_compatible_provider_recipes_unset_openai_custom_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every openai-compatible provider recipe clears inherited OpenAI account and custom-header env vars."""
    import httpx
    import openai

    section = _section("configuration", "Provider recipes")
    indented_fence = re.compile(
        r"^[ \t]*```(?P<lang>\w*)(?: title=\"(?P<title>[^\"]+)\")?\n(?P<body>.*?)\n[ \t]*```$",
        re.DOTALL | re.MULTILINE,
    )
    cleared = (
        "OPENAI_CUSTOM_HEADERS",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "SKILL_EVAL_LLM_EXTRA_HEADERS",
        "SKILL_EVAL_EMBEDDING_PROVIDER",
        "SKILL_EVAL_EMBEDDING_BASE_URL",
        "SKILL_EVAL_EMBEDDING_API_KEY",
    )
    recipes = [
        (block["title"] or "<untitled>", block["body"])
        for block in indented_fence.finditer(section)
        if block["lang"] == "bash" and "export SKILL_EVAL_LLM_PROVIDER=openai-compatible" in block["body"]
    ]
    assert len(recipes) >= 5
    assert any(title == "AI API through openai-compatible" for title, _ in recipes)

    aiapi_env: dict[str, str] = {}
    for title, body in recipes:
        env = dict.fromkeys(cleared, "inherited-value")
        env["OPENAI_CUSTOM_HEADERS"] = "X-Legacy-Route: openai-default\nAuthorization: Bearer openai-test-key"
        for line in re.sub(r"\\\n\s*", " ", body).splitlines():
            words = shlex.split(line, comments=True)
            if not words:
                continue
            if words[0] == "skillevaluator":
                break
            if words[0] == "unset":
                for name in words[1:]:
                    env.pop(name, None)
            elif words[0] == "export":
                for assignment in words[1:]:
                    key, _, value = assignment.partition("=")
                    env[key] = value
        leaked = {name: env[name] for name in cleared if name in env}
        assert not leaked, (title, leaked)
        if title == "AI API through openai-compatible":
            aiapi_env = env

    captured_headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers)
        if request.url.path.endswith("/embeddings"):
            body = {
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
            }
        else:
            body = {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "deepseek-v4.1-flash",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            }
        return httpx.Response(200, json=body)

    for key in cleared:
        if key in aiapi_env:
            monkeypatch.setenv(key, aiapi_env[key])
        else:
            monkeypatch.delenv(key, raising=False)
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = openai.OpenAI(
            api_key=aiapi_env["SKILL_EVAL_LLM_API_KEY"],
            base_url=aiapi_env["SKILL_EVAL_LLM_BASE_URL"],
            http_client=http_client,
            max_retries=0,
        )
        client.chat.completions.create(
            model=aiapi_env["SKILL_EVAL_LLM_MODEL"], messages=[{"role": "user", "content": "hi"}]
        )
        client.embeddings.create(model=aiapi_env["SKILL_EVAL_EMBEDDING_MODEL"], input="hi")

    assert [h["Authorization"] for h in captured_headers] == ["Bearer your-aiapi-key", "Bearer your-aiapi-key"]
    for headers in captured_headers:
        assert "X-Legacy-Route" not in headers
        assert "OpenAI-Organization" not in headers
        assert "OpenAI-Project" not in headers


def test_documented_author_notes_stay_out_of_both_arms(tmp_path: Path) -> None:
    """The notes layout in the dataset guide validates cleanly and is not staged; a README in the skill folder is."""
    from skillevaluator.tier3.harbor.adapter import generate_harbor_tasks

    notes = "AUTHOR NOTES"
    section = _page_text("eval-datasets").split("\n### Where to keep author notes\n", 1)[1].split("\n## ", 1)[0]
    parents: list[str] = []
    for line in section.split("<FileTree>\n", 1)[1].split("\n</FileTree>", 1)[0].splitlines():
        indent, name = line.split("- ", 1)
        parents[len(indent) // 2 :] = [name.rstrip("/")]
        path = tmp_path.joinpath(*parents)
        if name.endswith("/"):
            path.mkdir()
        else:
            path.write_text(notes, encoding="utf-8")
    skill = tmp_path / "skills" / "my-skill"
    manifest = "---\nname: my-skill\ndescription: Count widgets. Use when asked for a count.\n---\n# Count widgets\n"
    (skill / "SKILL.md").write_text(manifest, encoding="utf-8")
    case = {"id": "count-1", "prompt": "Count the widgets", "expected_output": "3"}
    dataset = json.dumps({"skill_name": "my-skill", "evals": [case]})
    (skill / "evals" / "evals.json").write_text(dataset, encoding="utf-8")
    result = CliRunner().invoke(cli, ["tier3", "validate", str(skill), "--strict"])
    assert result.exit_code == 0, result.output

    def staged_notes(*, with_skill: bool) -> set[str]:
        (task,) = generate_harbor_tasks(skill, tmp_path / f"tasks-{with_skill}", with_skill=with_skill)
        files = (path for path in task.rglob("*") if path.is_file())
        return {path.relative_to(task).as_posix() for path in files if notes in path.read_text(encoding="utf-8")}

    readme = "environment/skills/my-skill/README.md"
    (skill / "README.md").write_text(notes, encoding="utf-8")
    assert staged_notes(with_skill=True) == {readme}
    (skill / "SKILL.md").write_text(f"{manifest}See ../my-skill-notes.md.\n", encoding="utf-8")
    assert staged_notes(with_skill=True) == {readme, "environment/repo/my-skill-notes.md"}
    assert staged_notes(with_skill=False) == set()
