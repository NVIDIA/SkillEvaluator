# SPDX-License-Identifier: Apache-2.0
"""The MCP proof section opens with how many declared URL servers were shown to answer."""

from __future__ import annotations

from test_private_runtime_projection import api, sample, sections

from skillevaluator.reporting.plugin_runtime import PROVEN_MCP_STATUSES
from skillevaluator.reporting.plugin_runtime_io import runtime_report_from_payload
from skillevaluator.tier3.mcp_proof import MCP_PROOF_STATUSES, PROVEN_STATUSES

NO_OBSERVATIONS = ["No retained observations for this section."]


def _proof(*statuses: str) -> dict:
    return {f"server-{index}": {"status": status, "tools": [], "detail": ""} for index, status in enumerate(statuses)}


def _section(proof: object) -> dict:
    result = sample()
    result["runtime_evidence"]["mcp_proof"] = proof
    payload = api().project_plugin_runtime(result, provenance={"plugin": "fixture", "complete": True}).payload()
    return sections(payload)["mcp"]


def test_the_report_and_the_probe_agree_on_which_statuses_prove_a_server_reachable():
    assert PROVEN_MCP_STATUSES == PROVEN_STATUSES
    assert set(MCP_PROOF_STATUSES) >= PROVEN_MCP_STATUSES


def test_the_headline_counts_a_host_answer_and_a_successful_call_over_all_listed_servers():
    statuses = [
        "reachable-host",
        "used-successfully",
        "declared",
        "unreachable",
        "unsupported",
        "called-no-success",
        "not-loaded-in-agent",
    ]

    section = _section(_proof(*statuses))

    # Only the first two prove a server reachable; none of the five other statuses does.
    assert section["notes"] == ["2 of 7 URL MCP servers proven reachable"]
    assert [row[1] for row in section["rows"]] == statuses


def test_a_run_with_no_url_server_has_no_headline():
    section = _section({})

    assert section["rows"] == [] and section["notes"] == NO_OBSERVATIONS


def test_the_headline_survives_the_saved_snapshot():
    result = sample()
    result["runtime_evidence"]["mcp_proof"] = _proof("reachable-host", "declared")
    payload = api().project_plugin_runtime(result, provenance={"plugin": "fixture", "complete": True}).payload()

    replayed = runtime_report_from_payload(payload).payload()

    assert sections(replayed)["mcp"]["notes"] == ["1 of 2 URL MCP servers proven reachable"]
