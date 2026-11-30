# SPDX-License-Identifier: Apache-2.0
"""What the host probe says it will do, and which header variables it would send where, before it sends anything."""

from __future__ import annotations

from skillevaluator.tier3.plugin_preflight import probe_plan_lines

SECRET = "sk-plan-sentinel-0000"
SERVERS = [
    {"name": "docs", "url": "https://docs.example.com/mcp", "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"}},
    {
        "name": "wiki",
        "url": "https://wiki.example.com/mcp",
        "headers": {"X-Key": "${WIKI_KEY}", "X-Both": "$DOCS_TOKEN"},
    },
    {"name": "plain", "url": "https://plain.example.com/mcp", "headers": {"X-Client": "skilleval"}},
]
SENDS = "Header variables the probe would send (names only; this plan never shows values):"


def test_a_bundle_with_no_url_server_has_nothing_to_contact():
    assert probe_plan_lines([], ["DOCS_TOKEN"]) == [
        "Host probe (--probe-mcp): the bundle declares no URL MCP server, so nothing will be contacted."
    ]


def test_without_a_grant_no_variable_is_sent():
    lines = probe_plan_lines(SERVERS, [])

    assert lines[1:] == ["No variable is granted (--probe-mcp-env), so no header variable is sent."]


def test_a_host_grant_goes_only_to_servers_at_that_host():
    lines = probe_plan_lines(SERVERS, ["DOCS_TOKEN=docs.example.com", "WIKI_KEY=docs.example.com"])

    assert lines[1:] == [SENDS, "  docs -> docs.example.com: DOCS_TOKEN"]


def test_a_server_grant_goes_only_to_that_server():
    # wiki's X-Both header also references DOCS_TOKEN, which is granted to docs only: that header sends nothing.
    lines = probe_plan_lines(SERVERS, ["WIKI_KEY@wiki", "DOCS_TOKEN@docs"])

    assert lines[1:] == [SENDS, "  docs -> docs.example.com: DOCS_TOKEN", "  wiki -> wiki.example.com: WIKI_KEY"]


def test_a_header_with_an_ungranted_variable_does_not_qualify_for_the_send_plan():
    server = {**SERVERS[0], "headers": {"X-Both": "${DOCS_TOKEN}/${OTHER_TOKEN}"}}

    lines = probe_plan_lines([server], ["DOCS_TOKEN@docs"])

    assert lines[1:] == ["No server header has a complete set of grants, so no header variable is sent."]


def test_a_bare_grant_goes_to_every_server_that_references_it_and_draws_a_warning():
    lines = probe_plan_lines(SERVERS, ["DOCS_TOKEN", "DOCS_TOKEN"])

    assert lines[1:] == [
        SENDS,
        "  docs -> docs.example.com: DOCS_TOKEN",
        # The blast radius of a bare grant: wiki's header references the same variable.
        "  wiki -> wiki.example.com: DOCS_TOKEN",
        "Warning: a bare grant (DOCS_TOKEN) can go to every URL MCP server with a fully granted header that references it. "
        "Prefer NAME=HOST or NAME@SERVER.",
    ]


def test_the_plan_never_reads_a_variable_value(monkeypatch):
    monkeypatch.setenv("DOCS_TOKEN", SECRET)

    assert SECRET not in "\n".join(probe_plan_lines(SERVERS, ["DOCS_TOKEN"]))


def test_a_server_name_from_the_manifest_is_cut_and_printable():
    server = {"name": "docs\x1b[31m" + "x" * 500, "url": "https://docs.example.com/mcp", "headers": {"A": "${T}"}}

    text = "\n".join(probe_plan_lines([server], ["T"]))

    assert "\x1b" not in text and "x" * 200 not in text


def test_the_plan_lists_at_most_the_servers_the_probe_contacts():
    servers = [{"name": f"s{index}", "url": f"https://h{index}.example.com/mcp"} for index in range(40)]

    assert "32 URL MCP servers will be contacted" in probe_plan_lines(servers, [])[0]
