# SPDX-License-Identifier: Apache-2.0
"""The host probe options of the bundle command: parsed, bounded and refused before any tier or request.

Grants are checked when the command line is parsed, a grant without the probe is a usage error before the
bundle is read, only the flag turns the probe on (an authored config cannot), and the active policy decides
whether a private host is probed. The engine behind the command is replaced; a refused run that reaches it, or
a probe that was not asked for, fails the test.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.evaluation import EvaluationService
from skillevaluator.tier3 import plugin_evidence
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_public_plugin_workflow import _plugin, _scored_run

TOKEN = "PROBE_TOKEN"
INVALID = {
    "empty": ("", "is not an environment variable name"),
    "missing-name": ("=host.example", "is not an environment variable name"),
    "missing-host": ("TOKEN=", "is not an environment variable name"),
    "host-with-port": ("TOKEN=host.example:443", "give the host without a port"),
    "missing-server": ("TOKEN@", "is not an environment variable name"),
    "control-character": ("TOKEN@server\nname", "is not an environment variable name"),
    "oversized": ("A" * 513, "each grant is at most 512 characters; got one of 513"),
    "provider-credential": ("OPENAI_API_KEY", "names a model-provider, agent or cloud credential, which cannot be"),
    "azure-openai-credential": ("AZURE_OPENAI_API_KEY", "names a model-provider, agent or cloud credential"),
    "codex-credential": ("CODEX_API_KEY", "names a model-provider, agent or cloud credential"),
    "gemini-credential": ("GEMINI_API_KEY@docs", "names a model-provider, agent or cloud credential"),
    "openrouter-credential": (
        "openrouter_api_key=docs.example.com",
        "names a model-provider, agent or cloud credential",
    ),
}


@pytest.fixture(autouse=True)
def _default_results_location(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)
    monkeypatch.setattr("skillevaluator.cli._offer_local_runtime_install", lambda _agents: None)


def _invoke(bundle: Path, *args: str):
    return CliRunner().invoke(
        cli, ["tier3", "evaluate-plugin", str(bundle), "-a", "opencode", "--progress", "off", *args]
    )


def _grants(*grants: str) -> list[str]:
    return [part for grant in grants for part in ("--probe-mcp-env", grant)]


def _no_engine(monkeypatch) -> None:
    def never(*_args, **_kwargs):
        pytest.fail("A refused run reached the engine")

    monkeypatch.setattr(EvaluationService, "evaluate", never)
    monkeypatch.setattr(EvaluationService, "evaluate_plugin", never)


def _capture_options(monkeypatch) -> list:
    """Replace the workflow with a stub that records the options the command built for it."""
    captured: list = []

    def evaluate_plugin(self, options, *, plugin_options=None, progress_reporter=None):
        captured.append(plugin_options)
        return {"execution_status": "succeeded"}

    monkeypatch.setattr(EvaluationService, "evaluate_plugin", evaluate_plugin)
    return captured


def _url_bundle(root: Path, url: str) -> Path:
    """A bundle with one member skill and one URL MCP server."""
    _plugin(root)
    manifest = root / ".claude-plugin/plugin.json"
    server = {"type": "http", "url": url}
    manifest.write_text(json.dumps({"name": "demo", "mcpServers": {"docs": server}}), encoding="utf-8")
    return root


def _fake_engine(monkeypatch, run_dir: Path) -> None:
    """Replace the Harbor engine behind the real workflow with one that returns a scored run."""
    _scored_run(run_dir)

    def engine(self, options, *, progress_reporter=None):
        return {
            "execution_status": "succeeded",
            "run_id": run_dir.name,
            "run_dir": str(run_dir),
            "agents": {"opencode": {"with_skill": {}}},
        }

    monkeypatch.setattr(EvaluationService, "evaluate", engine)


# The options --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flags,expected",
    [
        ((), None),
        (("--probe-mcp",), True),
        (("--no-probe-mcp",), False),
        (("--probe-mcp", "--no-probe-mcp"), False),
        (("--no-probe-mcp", "--probe-mcp"), True),
    ],
    ids=["unset", "on", "off", "last-flag-off", "last-flag-on"],
)
def test_the_probe_is_off_unless_the_last_flag_turns_it_on(tmp_path, monkeypatch, flags, expected):
    captured = _capture_options(monkeypatch)

    assert _invoke(_plugin(tmp_path / "bundle"), *flags).exit_code == 0

    assert captured[0].probe_mcp is expected
    assert captured[0].probe_mcp_env == ()


# Grants ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "grants",
    [
        (TOKEN, f"{TOKEN}=docs.example.com", f"{TOKEN}@docs"),
        (f"{TOKEN}=MCP.Example.com", f"{TOKEN}=[::1]", f"{TOKEN}=10.1.2.3", f"{TOKEN}@docs server"),
        ("A" * 512,),
        tuple(f"TOKEN_{index}" for index in range(64)),
    ],
    ids=["all-three-forms", "host-and-server-spellings", "longest-grant", "most-grants"],
)
def test_each_grant_form_is_accepted_and_reaches_the_workflow_as_given(tmp_path, monkeypatch, grants):
    captured = _capture_options(monkeypatch)

    outcome = _invoke(_plugin(tmp_path / "bundle"), "--probe-mcp", *_grants(*grants))

    assert outcome.exit_code == 0, outcome.output
    assert captured[0].probe_mcp is True and captured[0].probe_mcp_env == grants


@pytest.mark.parametrize("grant,message", INVALID.values(), ids=INVALID.keys())
def test_a_malformed_grant_is_a_usage_error_before_anything_runs(tmp_path, monkeypatch, grant, message):
    _no_engine(monkeypatch)
    monkeypatch.setattr(
        "skillevaluator.plugin_inventory.plugin_inventory_for_root",
        lambda *_a, **_k: pytest.fail("A refused grant reached the bundle"),
    )

    outcome = _invoke(_plugin(tmp_path / "bundle"), "--probe-mcp", *_grants(grant))

    assert outcome.exit_code == 2, outcome.output
    output = " ".join(outcome.output.split())
    assert "Invalid value for '--probe-mcp-env'" in output and message in output
    assert "Traceback" not in output


def test_more_than_64_grants_are_refused(tmp_path, monkeypatch):
    _no_engine(monkeypatch)

    outcome = _invoke(_plugin(tmp_path / "bundle"), "--probe-mcp", *_grants(*(f"TOKEN_{index}" for index in range(65))))

    assert outcome.exit_code == 2, outcome.output
    assert "at most 64 grants are accepted; got 65" in " ".join(outcome.output.split())


@pytest.mark.parametrize(
    "flags",
    [(), ("--no-probe-mcp",), ("--probe-mcp", "--no-probe-mcp")],
    ids=["probe-absent", "probe-off", "probe-turned-off-later"],
)
def test_a_grant_without_the_probe_is_a_usage_error_before_the_bundle_is_read(tmp_path, monkeypatch, flags):
    _no_engine(monkeypatch)
    # A policy that cannot load would stop the run with exit 1 if anything were read first.
    policy = tmp_path / "policy.yaml"
    policy.write_text("not: [a valid policy", encoding="utf-8")

    outcome = _invoke(_plugin(tmp_path / "bundle"), *flags, *_grants(TOKEN), "--policy", str(policy))

    assert outcome.exit_code == 2, outcome.output
    assert "--probe-mcp-env requires --probe-mcp" in outcome.output


# Only the flag turns the probe on ---------------------------------------------------------------------


def test_an_authored_config_cannot_turn_the_probe_on(tmp_path, monkeypatch):
    bundle = _url_bundle(tmp_path / "bundle", "https://docs.example.invalid/mcp")
    (bundle / "evals").mkdir()
    (bundle / "evals/config.yml").write_text(
        yaml.safe_dump({"schema_version": 1, "plugin": {"probe_mcp": True}}), encoding="utf-8"
    )
    _no_engine(monkeypatch)
    monkeypatch.setattr(
        plugin_evidence, "probe_mcp_servers", lambda *_a, **_k: pytest.fail("A config turned the probe on")
    )

    outcome = _invoke(bundle)

    # A config the command cannot read is a usage error, and the unknown key is named.
    assert outcome.exit_code == 2, outcome.output
    assert "unknown plugin key" in " ".join(outcome.output.split())


# The policy decides which private hosts are probed ---------------------------------------------------


def _policy(tmp_path: Path, hosts: list[str]) -> Path:
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump({"mcp": {"allowed_private_hosts": hosts}}), encoding="utf-8")
    return path


def test_the_policys_private_hosts_reach_the_probe_and_without_one_none_do(tmp_path, monkeypatch):
    bundle = _url_bundle(tmp_path / "bundle", "https://docs.example.invalid/mcp")
    _fake_engine(monkeypatch, tmp_path / "results" / "bundle" / "20261110_010001")
    seen: list[tuple] = []

    def probe(targets, *, allowed_private_hosts=(), **_kwargs):
        seen.append(tuple(allowed_private_hosts))
        return {"docs": {"status": "reachable-host", "tools": [], "detail": "initialize and tools/list succeeded"}}

    monkeypatch.setattr(plugin_evidence, "probe_mcp_servers", probe)

    assert _invoke(bundle, "--probe-mcp", "--results-dir", str(tmp_path / "r1")).exit_code == 0
    policy = _policy(tmp_path, ["10.1.2.3", "localhost"])
    assert _invoke(bundle, "--probe-mcp", "--policy", str(policy), "--results-dir", str(tmp_path / "r2")).exit_code == 0

    assert seen == [(), ("10.1.2.3", "localhost")]


def test_a_private_host_is_refused_without_the_policy_with_the_reason_recorded_and_printed(tmp_path, monkeypatch):
    # The real probe: a private literal address is refused by the endpoint policy before any connection.
    bundle = _url_bundle(tmp_path / "bundle", "https://10.1.2.3:8443/mcp")
    _fake_engine(monkeypatch, tmp_path / "results" / "bundle" / "20261110_010001")
    # Nothing may connect: a private address is refused before the client library is imported.
    monkeypatch.setattr(socket.socket, "connect", lambda *_a, **_k: pytest.fail("The probe opened a connection"))

    outcome = _invoke(bundle, "--probe-mcp", "--policy", str(_policy(tmp_path, [])))

    assert outcome.exit_code == 0, outcome.output
    output = " ".join(outcome.output.split())
    assert "MCP proof docs: declared (not probed: host '10.1.2.3' is a private (RFC 1918) address" in output
    assert "allowlist it with mcp.allowed_private_hosts to probe it" in output
    assert "MCP proof: 0 of 1 URL MCP server proven reachable" in output


# The proof lines ---------------------------------------------------------------------------------------


def _report(rows, notes=("1 of 1 URL MCP server proven reachable",)) -> dict:
    return {"plugin_runtime_report": {"sections": [{"key": "mcp", "rows": rows, "notes": list(notes)}]}}


def test_a_proof_line_never_carries_terminal_controls_or_a_credential():
    from skillevaluator.cli_plugin_evaluation import print_mcp_proof

    said: list[str] = []
    row = ["docs\x1b[31m", "unreachable", "", "failed: token sk-ant-api03-" + "A" * 40 + "\x07"]

    print_mcp_proof(said.append, _report([row]))

    text = "\n".join(said)
    assert "\x1b" not in text and "\x07" not in text and "A" * 40 not in text
    assert said[0].startswith("MCP proof docs") and said[-1] == "MCP proof: 1 of 1 URL MCP server proven reachable"
