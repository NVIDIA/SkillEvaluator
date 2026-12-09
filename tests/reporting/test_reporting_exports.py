# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``skillevaluator.reporting`` exports the saved bundle report loader and renderers."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys

import pytest

from skillevaluator import reporting

EXPORTS = {
    "load_plugin_runtime_report": "skillevaluator.reporting.plugin_runtime_io",
    "render_plugin_runtime_reports": "skillevaluator.reporting.plugin_runtime_render",
    "render_plugin_static_reports": "skillevaluator.reporting.plugin_static_render",
}


def test_bundle_report_helpers_import_from_the_package():
    from skillevaluator.reporting import (
        load_plugin_runtime_report,
        render_plugin_runtime_reports,
        render_plugin_static_reports,
    )

    imported = {
        "load_plugin_runtime_report": load_plugin_runtime_report,
        "render_plugin_runtime_reports": render_plugin_runtime_reports,
        "render_plugin_static_reports": render_plugin_static_reports,
    }
    assert set(imported) == set(EXPORTS)
    for name, function in imported.items():
        assert function is getattr(importlib.import_module(EXPORTS[name]), name)


@pytest.mark.parametrize("name", sorted(EXPORTS))
def test_bundle_report_helpers_are_listed_and_described(name):
    assert name in reporting.__all__
    assert name in (reporting.__doc__ or "")


def test_every_name_in_all_is_defined():
    assert len(set(reporting.__all__)) == len(reporting.__all__)
    assert all(hasattr(reporting, name) for name in reporting.__all__)


# Prints the Tier 3, validator and inference modules that importing the package loads. With "stubbed", the three
# defining modules are stand-ins, so the output is what the package loads without them.
_LOADED = """
import json, sys, types

FORBIDDEN = ('skillevaluator.inference', 'skillevaluator.tier3', 'skillevaluator.validators')
if sys.argv[1] == 'stubbed':
    for module, name in json.loads(sys.argv[2]).items():
        stand_in = types.ModuleType(module)
        setattr(stand_in, name, None)
        sys.modules[module] = stand_in
import skillevaluator.reporting
print(json.dumps(sorted(name for name in sys.modules if name.startswith(FORBIDDEN))))
"""


def _loaded(mode: str) -> set[str]:
    by_module = {module: name for name, module in EXPORTS.items()}
    # Generous: a cold interpreter under coverage can take most of 20 seconds.
    completed = subprocess.run(
        [sys.executable, "-c", _LOADED, mode, json.dumps(by_module)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    return set(json.loads(completed.stdout.strip().splitlines()[-1]))


def test_the_exports_add_no_tier3_validator_or_inference_module_to_a_fresh_import():
    real = _loaded("real")

    assert not {name for name in real if name.startswith(("skillevaluator.inference", "skillevaluator.validators"))}
    # The reporters already load light Tier 3 helpers; the three exports must not add any.
    assert real == _loaded("stubbed")
