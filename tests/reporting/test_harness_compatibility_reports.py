# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility evidence must survive direct reporting, even without findings."""

import json
import re

import pytest

from skillevaluator.models.result import ValidationResult
from skillevaluator.reporting.html import HTMLReporter
from skillevaluator.reporting.json_reporter import JSONReporter
from skillevaluator.reporting.retained import RetainedReportError, retained_results
from skillevaluator.reporting.sarif_reporter import SARIFReporter
from skillevaluator.validators.harness import HarnessValidator


def test_clean_plugin_compatibility_survives_all_reporters(tmp_path):
    plugin = tmp_path / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin/plugin.json").write_text('{"name":"demo"}')
    (plugin / "commands").mkdir()
    (plugin / "commands/hello.md").write_text("---\ndescription: Say hello.\n---\nSay hello.\n")
    result = HarnessValidator(harnesses="claude-code").validate(plugin)
    block = result.metadata["harness_compatibility"]
    assert block and not result.findings
    data = json.loads(JSONReporter(include_timestamp=False).render(result))
    assert data["harness_compatibility"] == block
    data = json.loads(JSONReporter(include_timestamp=False).render_all([result]))
    assert data["harness_compatibility"] == block
    assert data["results"][0]["harness_compatibility"] == block
    restored = retained_results(data)
    assert restored[0].metadata["harness_compatibility"] == block
    assert json.loads(JSONReporter().render_all(restored))["harness_compatibility"] == block
    assert 'id="harness-compatibility"' in HTMLReporter().render_all(restored)
    assert json.loads(SARIFReporter().render_all(restored))["runs"][0]["properties"]["harness_compatibility"] == block
    sarif = json.loads(SARIFReporter(include_timestamp=False).render(result))
    assert sarif["runs"][0]["properties"]["harness_compatibility"] == block
    assert sarif["runs"][0]["results"] == []
    html = HTMLReporter().render(result)
    assert 'id="harness-compatibility"' in html
    assert "claude-code" in html and str(plugin / ".claude-plugin/plugin.json") in html
    embedded = re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert embedded is not None
    assert json.loads(embedded.group(1))["harness_compatibility"] == block


def test_html_escapes_compatibility_source_and_marks_unassessed():
    source = '<script>alert("untrusted")</script>'
    result = ValidationResult(validator_name="Harness Compatibility")
    result.metadata["harness_compatibility"] = {
        source: [{"harness": "custom", "status": "degraded", "coverage": "unassessed", "artifact_type": "plugin"}]
    }
    html = HTMLReporter().render(result)
    assert source not in html
    assert "&lt;script&gt;" in html
    assert "unassessed" in html
    assert "Plugin package" in html


def test_reports_without_harness_keep_existing_shape():
    result = ValidationResult(validator_name="Schema")
    assert "harness_compatibility" not in json.loads(JSONReporter().render(result))
    assert "harness_compatibility" not in json.loads(SARIFReporter().render(result))["runs"][0]["properties"]
    assert 'id="harness-compatibility"' not in HTMLReporter().render(result)


@pytest.mark.parametrize("rows", [None, {}, [None], [{}], [{"harness": "x", "status": "unknown"}]])
def test_retained_report_rejects_malformed_compatibility(rows):
    result = ValidationResult(validator_name="Harness Compatibility")
    payload = json.loads(JSONReporter().render_all([result]))
    payload["results"][0]["harness_compatibility"] = {"plugin": rows}
    with pytest.raises(RetainedReportError, match="harness_compatibility"):
        retained_results(payload)
