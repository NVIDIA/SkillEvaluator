# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prove the base install runs Tier 1 without Harbor or LLM extras.

A subprocess installs an import blocker for every extras-only top-level module,
then imports the CLI and runs static validation. This isolates from any heavy
modules other tests may have already imported into the parent interpreter.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests" / "fixtures" / "skills" / "simple"

_SUBPROCESS = r"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

BLOCKED = {
    "anthropic", "boto3", "botocore", "harbor", "openai", "litellm",
    "langgraph", "langgraph_checkpoint", "opentelemetry",
}


class _Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"blocked extras-only module: {name}", name=name)
        return None


sys.meta_path.insert(0, _Blocker())

from click.testing import CliRunner

from skillevaluator.cli import cli
from skillevaluator.tier3.mcp_proof import parse_env_grant

assert parse_env_grant("DOCS_TOKEN@docs").name == "DOCS_TOKEN"
try:
    parse_env_grant("GEMINI_API_KEY@docs")
except ValueError as exc:
    assert "names a model-provider" in str(exc)
else:
    raise AssertionError("protected grant was accepted")

help_result = CliRunner().invoke(cli, ["--help"])
assert help_result.exit_code == 0, help_result.output

for name in (
    "SKILL_EVAL_LLM_PROVIDER", "SKILL_EVAL_LLM_MODEL",
    "SKILL_EVAL_LLM_API_KEY", "SKILL_EVAL_LLM_BASE_URL",
    "NVIDIA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
):
    os.environ.pop(name, None)

models_result = CliRunner().invoke(cli, ["models"])
assert models_result.exit_code == 1, models_result.output
assert "No provider is configured" in models_result.output, models_result.output

with tempfile.TemporaryDirectory() as temporary_directory:
    temporary_root = Path(temporary_directory)
    skill = temporary_root / "simple"
    shutil.copytree(FIXTURE, skill)
    private_state = temporary_root / "private-state"
    private_state.mkdir(mode=0o700)
    os.environ["SKILLEVALUATOR_OUTPUT_PROVENANCE_KEY_FILE"] = str(private_state / "key")
    previous_directory = Path.cwd()
    os.chdir(skill)
    try:
        validate_result = CliRunner().invoke(
            cli,
            [
                "validate",
                ".",
                "--no-llm",
                "--tiers",
                "1",
                "--checks",
                "schema,quality,lint",
                "--report",
                "json",
            ],
        )
    finally:
        os.chdir(previous_directory)
    assert validate_result.exit_code == 0, validate_result.output
    assert not (skill / "reports").exists()
    assert (temporary_root / "simple-reports" / "BENCHMARK.md").is_file()

    autopilot = CliRunner().invoke(cli, ["tier3", "evaluate", str(skill), "--autopilot", "--progress", "off"])
    assert "Install skillevaluator[tier3]" in autopilot.output, (autopilot.output, autopilot.exception)
    assert not (skill / "evals").exists()

    for mode, flags, expected in (
        ("docker", [], 0),
        ("local", ["--env-mode", "local"], 0),
        ("blocking", ["--block-on-agent-eval"], 1),
    ):
        with patch("skillevaluator.cli._offer_local_runtime_install") as offer:
            combined = CliRunner().invoke(
                cli,
                [
                    "validate", str(skill), "--tiers", "1,3", "--no-llm", "--checks", "schema",
                    "-o", str(temporary_root / mode), *flags,
                ],
                terminal_width=160,
            )
        offer.assert_not_called()
        assert combined.exit_code == expected, (combined.output, combined.exception)
        assert "Install skillevaluator[tier3]" in combined.output, combined.output
        assert "no valid task source" not in combined.output
        assert "running with-skill and baseline trials" not in combined.output
        assert not (skill / "evals").exists()

        report = json.loads(next((temporary_root / mode).glob("*.json")).read_text(encoding="utf-8"))
        assert report["tier3_applicability"]["source_kind"] == "missing"
        assert report["tier3_applicability"]["reason_code"] == "tier3_extra_missing"
        assert report["tier3"]["reason_code"] == "tier3_extra_missing"

    bundle = temporary_root / "bundle"
    manifest = bundle / ".claude-plugin" / "plugin.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"name":"bundle","version":"1.0.0","description":"Sample bundle"}', encoding="utf-8")
    shutil.copytree(FIXTURE, bundle / "skills" / "simple")
    for target in (bundle, manifest):
        output = temporary_root / f"{target.name}-reports"
        result = CliRunner().invoke(cli, [
            "validate", str(target), "--tiers", "1,3", "--checks", "schema", "--no-llm",
            "--report", "json", "-o", str(output),
        ])
        assert result.exit_code == 0, (result.output, result.exception)
        report = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
        assert report["tier3"]["skill_name"] == "bundle"
        assert report["tier3"]["reason_code"] == "tier3_extra_missing"

    generated = CliRunner().invoke(cli, ["create-eval-dataset", str(skill), "--no-llm", "--grounding", "skill"])
    assert generated.exit_code == 0, (generated.output, generated.exception)
    assert (skill / "evals" / "evals.json").is_file()
    checked = CliRunner().invoke(cli, ["tier3", "validate", str(skill), "--json"])
    assert checked.exit_code == 0, (checked.output, checked.exception)

    for command, extra, artifact in (
        ("init-custom-grader", [], "grader.py"),
        ("init-harbor-task", ["--with-config"], "harbor/dataset.toml"),
    ):
        target = temporary_root / command
        shutil.copytree(FIXTURE, target)
        scaffold = CliRunner().invoke(cli, [command, str(target), *extra])
        assert scaffold.exit_code == 0, (scaffold.output, scaffold.exception)
        assert (target / "evals" / artifact).is_file()

    for args in (
        ["tier3", "doctor"],
        ["tier3", "evaluate", str(skill)],
        ["tier3", str(skill)],
        [
            "tier3", "interact", str(temporary_root / "init-custom-grader"),
            str(temporary_root / "init-harbor-task"), "--eval-source", str(skill),
        ],
    ):
        live = CliRunner().invoke(cli, args)
        assert live.exit_code == 1, (live.output, live.exception)
        assert "Install skillevaluator[tier3]" in live.output, (live.output, live.exception)
    assert not (temporary_root / "interaction-results").exists()

    # Simulate an installed package failing to import, including a missing dependency.
    BLOCKED.remove("harbor")
    for module, code, message in (
        ("runtime", "raise RuntimeError('backend initialization failed')", "backend initialization failed"),
        ("syntax", "raise SyntaxError('invalid backend syntax')", "invalid backend syntax"),
        ("broken", "raise ImportError('broken Harbor install')", "broken Harbor install"),
        ("dependency", "import missing_harbor_dependency", "No module named 'missing_harbor_dependency'"),
    ):
        stub = temporary_root / module
        stub.mkdir()
        (stub / "harbor.py").write_text(code, encoding="utf-8")
        output = temporary_root / f"{module}-reports"
        with patch.object(sys, "path", [str(stub), *sys.path]):
            check = CliRunner().invoke(cli, [
                "validate", str(skill), "--tiers", "1,3", "--no-llm", "--checks", "schema",
                "--report", "json", "-o", str(output),
            ])
            assert check.exit_code == 0, (check.output, check.exception)
            report = json.loads(next(output.glob("*.json")).read_text(encoding="utf-8"))
            assert report["results"][0]["passed"]
            assert report["tier3"]["reason_code"] == "harbor_import_error"
            assert report["tier3_applicability"]["reason_code"] == "harbor_import_error"
            expected_error = f"Harbor could not be imported: {message}"
            assert expected_error in report["results"][-1]["skip_reason"]
            direct = CliRunner().invoke(cli, ["tier3", str(skill)])
            assert direct.exit_code == 1, (direct.output, direct.exception)
            assert expected_error in direct.output, (direct.output, direct.exception)
            assert "Install skillevaluator[tier3]" not in direct.output
    BLOCKED.add("harbor")

for tier in ("tier1", "tier2", "tier3"):
    help_result = CliRunner().invoke(cli, [tier, "--help"])
    assert help_result.exit_code == 0, help_result.output

direct_result = CliRunner().invoke(
    cli, ["tier1", FIXTURE, "--no-llm", "--checks", "schema,quality,lint", "--report", "cli"]
)
assert direct_result.exit_code == 0, direct_result.output

tier1_doctor = CliRunner().invoke(cli, ["doctor", "--tier", "1", "--checks", "schema,quality,lint"])
assert tier1_doctor.exit_code == 0, tier1_doctor.output
tier2_doctor = CliRunner().invoke(cli, ["doctor", "--tier", "2", "--verify-models"])
assert tier2_doctor.exit_code == 1, tier2_doctor.output
assert "Tier 2 extra" in tier2_doctor.output, tier2_doctor.output

leaked = sorted(m for m in BLOCKED if m in sys.modules)
assert not leaked, f"base path imported extras-only modules: {leaked}"
print("BASE_OK")
"""


def test_base_install_runs_tier1_without_extras() -> None:
    code = _SUBPROCESS.replace("FIXTURE", repr(str(FIXTURE)))
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "BASE_OK" in proc.stdout
