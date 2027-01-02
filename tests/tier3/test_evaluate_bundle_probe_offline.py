# SPDX-License-Identifier: Apache-2.0
"""The Tier 3 command with the host probe, driven through the real engine without a live agent or server.

Only the Harbor launch, provider resolution, prerequisites, the model probe and the host probe itself are
faked, as in the other offline tests of the command. Task emission, collection, the evidence observer, the
signals and every report writer are real. The fake probe answers for three URL servers (one reachable, one
unreachable, one refused by the endpoint policy); nothing here shows that a real server answers, that a
header grant reaches one, or that the endpoint policy and the pinned client behave as the fake claims. The
real client is tested against a loopback server in test_mcp_proof.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3 import plugin_evidence
from skillevaluator.tier3.results_location import ENV_RESULTS_DIR
from tier3.test_private_runtime_report_acceptance import SNAPSHOT, _offline_engine, _prepared

ARGS = ["-a", "claude-code", "--env-mode", "docker", "--n-attempts", "2", "--n-concurrent", "2", "--max-cases", "5"]
SECRET = "sk-probe-offline-sentinel-0000"
PROBE_STARTED = "FAKE PROBE STARTED"
HEADLINE = "1 of 3 URL MCP servers proven reachable"
SERVERS = {
    "fixture": {
        "type": "http",
        "url": "https://fixture.example.invalid/mcp",
        "headers": {"Authorization": "Bearer ${FIXTURE_TOKEN}"},
    },
    "down": {"type": "http", "url": "https://down.example.invalid/mcp", "headers": {"X-Api-Key": "${DOWN_TOKEN}"}},
    "private": {
        "type": "http",
        "url": "https://private.example.invalid/mcp",
        "headers": {"X-Shared": "${SHARED_TOKEN}"},
    },
}
GRANTS = ("FIXTURE_TOKEN=fixture.example.invalid", "DOWN_TOKEN@down", "SHARED_TOKEN")
# What the fake trials send to the fixture server: one string argument named ``query``.
SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.delenv(ENV_RESULTS_DIR, raising=False)
    # The run itself must approve a header variable before it stages the server (the guide explains this); the
    # probe grants are separate. The values are never read by the fake probe and must never be printed.
    monkeypatch.setenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", "FIXTURE_TOKEN,DOWN_TOKEN,SHARED_TOKEN")
    monkeypatch.setenv(
        "SKILLEVALUATOR_ALLOWED_MCP_HOSTS", "fixture.example.invalid,down.example.invalid,private.example.invalid"
    )
    for name in ("FIXTURE_TOKEN", "DOWN_TOKEN", "SHARED_TOKEN"):
        monkeypatch.setenv(name, SECRET)


def _bundle(tmp_path: Path) -> Path:
    """The acceptance fixture with its one URL server replaced by three, each with a header variable."""
    root = tmp_path / "bundle"
    _prepared(root)
    manifest = root / ".claude-plugin/plugin.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["mcpServers"] = SERVERS
    manifest.write_text(json.dumps(document), encoding="utf-8")
    (root / "evals").mkdir()
    (root / "evals/config.yml").write_text(
        "schema_version: 1\nharbor:\n  runtime_env:\n    - FIXTURE_TOKEN\n    - DOWN_TOKEN\n    - SHARED_TOKEN\n",
        encoding="utf-8",
    )
    return root


def _fake_probe(monkeypatch, schema: dict | None = SCHEMA) -> list[dict]:
    """Replace the host probe with one that records its arguments and answers for the three servers."""
    calls: list[dict] = []

    def probe(targets, *, allowed_private_hosts=(), expand_env=(), environ=None, resolver=None, total_timeout=20.0):
        # Written into the command's own output stream, so a test can see what was said before the probe.
        click.echo(PROBE_STARTED)
        calls.append(
            {
                "targets": [dict(target) for target in targets],
                "allowed_private_hosts": tuple(allowed_private_hosts),
                "expand_env": tuple(expand_env),
            }
        )
        reachable = {
            "status": "reachable-host",
            "tools": ["search"],
            "detail": "initialize and tools/list succeeded over streamable-http; granted FIXTURE_TOKEN for "
            "fixture.example.invalid",
        }
        if schema is not None:
            reachable["input_schemas"] = {"search": schema}
        return {
            "fixture": reachable,
            "down": {"status": "unreachable", "tools": [], "detail": "streamable-http: ConnectError"},
            "private": {
                "status": "declared",
                "tools": [],
                "detail": "not probed: host 'private.example.invalid' is a private address; allowlist it with "
                "mcp.allowed_private_hosts to probe it",
            },
        }

    monkeypatch.setattr(plugin_evidence, "probe_mcp_servers", probe)
    return calls


def _run(bundle: Path, results: Path, *extra: str):
    return CliRunner().invoke(
        cli,
        ["tier3", "evaluate-plugin", str(bundle), *ARGS, "--progress", "off", "--results-dir", str(results), *extra],
    )


def _grants(*grants: str) -> list[str]:
    return ["--probe-mcp", *(part for grant in grants for part in ("--probe-mcp-env", grant))]


def _run_dir(results: Path) -> Path:
    (run_dir,) = (path for path in (results / "bundle").iterdir() if path.is_dir() and not path.is_symlink())
    return run_dir


def _sections(run_dir: Path) -> dict[str, dict]:
    snapshot = json.loads((run_dir / SNAPSHOT).read_text(encoding="utf-8"))
    return {section["key"]: section for section in snapshot["sections"]}


def _signal(run_dir: Path, name: str) -> list:
    rows = [row for row in _sections(run_dir)["signals"]["rows"] if row[:3] == ["claude-code", "with_skill", name]]
    assert len(rows) == 1, rows
    return rows[0]


def test_the_probe_run_says_what_it_would_send_before_it_probes_and_prints_one_proof_line_per_server(
    tmp_path, monkeypatch
):
    bundle = _bundle(tmp_path)
    _offline_engine(monkeypatch)
    calls = _fake_probe(monkeypatch)

    outcome = _run(bundle, tmp_path / "results", *_grants(*GRANTS))

    assert outcome.exit_code == 0, outcome.output
    output = outcome.output
    # The probe received the grants as given and no private-host allowance.
    (call,) = calls
    assert call["expand_env"] == GRANTS and call["allowed_private_hosts"] == ()
    assert [target["name"] for target in call["targets"]] == ["fixture", "down", "private"]
    # Before the probe: which names go to which host, by name only, and a warning for the bare grant.
    plan = [
        "Host probe (--probe-mcp): 3 URL MCP servers will be contacted from this host",
        "Header variables the probe would send (names only; this plan never shows values):",
        "  fixture -> fixture.example.invalid: FIXTURE_TOKEN",
        "  down -> down.example.invalid: DOWN_TOKEN",
        "  private -> private.example.invalid: SHARED_TOKEN",
        "Warning: a bare grant (SHARED_TOKEN) can go to every URL MCP server with a fully granted header",
    ]
    for line in plan:
        assert line in output, line
        assert output.index(line) < output.index(PROBE_STARTED), line
    # After the run: one proof line per server, then the headline. The agent's successful call upgrades the
    # fixture server from reachable-host to used-successfully.
    assert "MCP proof fixture: used-successfully (" in output
    assert "MCP proof down: unreachable (streamable-http: ConnectError)" in output
    assert "MCP proof private: declared (not probed: host 'private.example.invalid' is a private address" in output
    assert f"MCP proof: {HEADLINE}" in output
    assert output.index(PROBE_STARTED) < output.index("MCP proof fixture:")
    # Variable values are never printed, whatever the probe sends.
    assert SECRET not in output


def test_the_run_reports_hold_the_proof_rows_and_headline_and_replay_in_every_format(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    _offline_engine(monkeypatch)
    _fake_probe(monkeypatch)
    results = tmp_path / "results"
    assert _run(bundle, results, *_grants(*GRANTS)).exit_code == 0
    run_dir = _run_dir(results)

    section = _sections(run_dir)["mcp"]
    status = {row[0]: row[1] for row in section["rows"]}
    assert status == {"fixture": "used-successfully", "down": "unreachable", "private": "declared"}
    assert section["notes"] == [HEADLINE]
    # The run's own documents carry the section and the headline.
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "MCP proof" in html and HEADLINE in html
    assert HEADLINE in (run_dir / "tier3-benchmark.md").read_text(encoding="utf-8")
    # The saved run replays the same headline in every format without the bundle or a probe.
    monkeypatch.setattr(plugin_evidence, "probe_mcp_servers", lambda *_a, **_k: pytest.fail("replay must not probe"))
    for report_format in ("cli", "json", "markdown", "html", "sarif", "benchmark"):
        out = tmp_path / f"out-{report_format}"
        replay = CliRunner().invoke(cli, ["tier3", "report-plugin", str(run_dir), "-r", report_format, "-o", str(out)])
        assert replay.exit_code == 0, (report_format, replay.output)
        text = replay.output if report_format == "cli" else next(out.iterdir()).read_text(encoding="utf-8")
        assert HEADLINE in " ".join(text.split()), report_format
    # Nothing the run kept or replayed holds a header variable's value.
    for path in [*run_dir.rglob("*"), *tmp_path.glob("out-*/*")]:
        if path.is_file():
            assert SECRET.encode() not in path.read_bytes(), path


@pytest.mark.parametrize(
    "required,rate",
    [(["query"], 1.0), (["query", "limit"], 0.0)],
    ids=["call-satisfies-schema", "call-misses-a-required-argument"],
)
def test_probed_tool_schemas_reach_the_argument_signal(tmp_path, monkeypatch, required, rate):
    bundle = _bundle(tmp_path)
    _offline_engine(monkeypatch)
    _fake_probe(monkeypatch, schema={**SCHEMA, "required": required})
    results = tmp_path / "results"

    assert _run(bundle, results, "--probe-mcp").exit_code == 0

    # The fake trials call the fixture server's search tool with a ``query`` string and nothing else, so the
    # pass rate is that of the probed schema, which no dataset rule states.
    _agent, _arm, _name, state, scored, _skipped, value = _signal(_run_dir(results), "arguments")
    assert (state, value) == ("scored", rate) and scored > 0


def test_a_default_run_never_probes_and_leaves_the_servers_no_agent_reached_declared(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    # The offline engine replaces the host probe with one that fails the test when it is called.
    _offline_engine(monkeypatch)
    results = tmp_path / "results"

    outcome = _run(bundle, results)

    assert outcome.exit_code == 0, outcome.output
    assert "Host probe" not in outcome.output and "MCP proof" not in outcome.output
    run_dir = _run_dir(results)
    section = _sections(run_dir)["mcp"]
    statuses = {row[0]: row[1] for row in section["rows"]}
    # Declared servers the agent never reached stay declared; only an agent call can prove one without a probe.
    assert statuses["down"] == statuses["private"] == "declared"
    assert all("pass --probe-mcp to request one" in row[3] for row in section["rows"] if row[1] == "declared")
    # An argument signal needs the probed schemas, so none is scored.
    assert _signal(run_dir, "arguments")[3] == "not_applicable"
