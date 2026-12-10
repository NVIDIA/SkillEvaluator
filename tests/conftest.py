# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pytest configuration and fixtures for SkillEvaluator tests.

Based on SkillEvaluator HOW_TO_CONTRIBUTE_SKILLS.md and HOW_TO_CONTRIBUTE_WORKFLOW_RULES.md specifications.
"""

from __future__ import annotations

import importlib.util
import io
import ipaddress
import json
import ssl
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

# The pytest plugin tests drive a nested pytest session through the pytester fixture.
pytest_plugins = ["pytester"]


@pytest.fixture
def loopback_tls(tmp_path: Path) -> tuple[ssl.SSLContext, Path]:
    """Create a loopback TLS context and the certificate clients can trust."""
    x509 = pytest.importorskip("cryptography.x509")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.now(UTC) - timedelta(days=1))
        .not_valid_after(datetime.now(UTC) + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "certificate.pem", tmp_path / "key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    return context, cert_path


@pytest.fixture(autouse=True)
def _isolate_output_provenance_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test away from the developer's persistent provenance key."""
    monkeypatch.setenv(
        "SKILLEVALUATOR_OUTPUT_PROVENANCE_KEY_FILE",
        str(tmp_path / ".skillevaluator-state" / "output-provenance.key"),
    )


@pytest.fixture(autouse=True)
def _isolate_operator_vertex_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from host operator Vertex AI routing environment variables."""
    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCP_PROJECT", raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_GKE_ALLOW_WORKLOAD_IDENTITY", raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_GKE_AUTOPILOT", raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_GKE_METADATA_PROBE_IMAGE", raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_ALLOWED_MCP_HOSTS", raising=False)
    monkeypatch.delenv("SKILLEVALUATOR_ALLOWED_MCP_SECRETS", raising=False)


@pytest.fixture(autouse=True)
def _isolate_operator_judge_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests on the default judge policies and refusal fallback even when the host shell sets others."""
    monkeypatch.delenv("LLM_JUDGE_FALLBACK_POLICY", raising=False)
    monkeypatch.delenv("LLM_JUDGE_RETRY_POLICY", raising=False)
    monkeypatch.delenv("SKILL_EVAL_LLM_REFUSAL_FALLBACK_MODEL", raising=False)


# =============================================================================
# SKILLS FIXTURES
# =============================================================================


@pytest.fixture
def default_int_digit_limit():
    """Pin Python's default 4,300-digit limit for converting text to an int.

    A test built on ``YAML_DIRECTIVE_VALUE_ERROR`` needs it: with ``PYTHONINTMAXSTRDIGITS`` changed,
    the over-long ``%YAML`` number is a valid directive and the scanner raises no ``ValueError``.
    """
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4_300)
    yield
    sys.set_int_max_str_digits(previous)


@pytest.fixture
def sample_skill_dir(tmp_path: Path) -> Path:
    """Create a sample valid skill directory per SkillEvaluator spec.

    Structure: skills/sample-skill/SKILL.md
    Required fields: name, description
    Metadata: author, tags, languages, frameworks, domain
    """
    # Create proper structure: skills/<skill-name>/
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    skill_dir = skills_dir / "sample-skill"
    skill_dir.mkdir()

    # Create valid SKILL.md per SkillEvaluator spec
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: sample-skill
description: A sample skill for testing SkillEvaluator validation. Use when demonstrating validation workflows.
metadata:
  author: Test User <testuser@example.com>
  tags:
    - testing
    - sample
  languages:
    - python
  frameworks:
    - pytest
  domain: testing
---

# Sample Skill

This is a sample skill for testing purposes.

## Instructions

1. Run the validator
2. Check the results
3. Fix any reported issues

## Examples

```bash
skillevaluator validate skills/sample-skill/
```
""")

    return skill_dir


@pytest.fixture
def invalid_skill_dir(tmp_path: Path) -> Path:
    """Create a skill directory with invalid SKILL.md (name format violation)."""
    skill_dir = tmp_path / "invalid-skill"
    skill_dir.mkdir()

    # Create invalid SKILL.md - name uses underscore (not kebab-case)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: Invalid_Skill_Name
description: A skill with invalid name format for testing validation
---

# Invalid Skill
""")

    return skill_dir


@pytest.fixture
def skill_with_forbidden_fields(tmp_path: Path) -> Path:
    """Create a skill directory with forbidden fields (alwaysApply, globs)."""
    skill_dir = tmp_path / "forbidden-fields"
    skill_dir.mkdir()

    # Create SKILL.md with forbidden fields
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: forbidden-fields
description: A skill that uses forbidden fields per SkillEvaluator spec
alwaysApply: true
globs:
  - "*.py"
---

# Forbidden Fields Skill
""")

    return skill_dir


@pytest.fixture
def skill_with_name_mismatch(tmp_path: Path) -> Path:
    """Create a skill where directory name doesn't match frontmatter name."""
    skill_dir = tmp_path / "directory-name"
    skill_dir.mkdir()

    # Create SKILL.md where name doesn't match directory
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: different-name
description: A skill where directory name and frontmatter name don't match
---

# Name Mismatch Skill
""")

    return skill_dir


@pytest.fixture
def skill_with_pii(tmp_path: Path) -> Path:
    """Create a skill directory with PII violations."""
    skill_dir = tmp_path / "pii-skill"
    skill_dir.mkdir()

    # Create SKILL.md with PII
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: pii-skill
description: A skill that contains PII for testing detection
---

# PII Test Skill

Contact: john.doe@personal-email.com
Path: /Users/johndoe/projects/secret/
Phone: 555-123-4567
""")

    return skill_dir


@pytest.fixture
def skill_with_security_issues(tmp_path: Path) -> Path:
    """Create a skill directory with security vulnerabilities."""
    skill_dir = tmp_path / "insecure-skill"
    skill_dir.mkdir()

    # Create SKILL.md
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: insecure-skill
description: A skill with security issues for testing detection
---

# Insecure Skill

This skill has security issues.
""")

    # Create Python file with vulnerabilities
    script_py = skill_dir / "script.py"
    api_key = "sk-" + "1234567890abcdef1234567890abcdef12345678"
    script_py.write_text(f"""
import os
import subprocess

# Hardcoded credentials
api_key = "{api_key}"
password = "MySecretPassword123"

# Dangerous code patterns
def run_command(cmd):
    os.system(cmd)  # Command injection risk
    subprocess.call(cmd, shell=True)  # shell=True risk
    eval(cmd)  # Code injection risk
""")

    return skill_dir


@pytest.fixture
def team_skill_dir(tmp_path: Path) -> Path:
    """Create a valid team-specific skill directory.

    Structure: team-skills/<team-name>/<skill-name>/SKILL.md
    """
    team_skills_dir = tmp_path / "team-skills"
    team_skills_dir.mkdir()
    team_dir = team_skills_dir / "example-team"
    team_dir.mkdir()
    skill_dir = team_dir / "langraph-debugging"
    skill_dir.mkdir()

    # Create valid team skill SKILL.md
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("""---
name: langraph-debugging
description: Debugging workflows for LangGraph applications in Example Team projects. Use when troubleshooting LangGraph mini-graphs.
metadata:
  author: Example Team <team@example.com>
  tags:
    - langraph
    - debugging
    - example-team
  languages:
    - python
  frameworks:
    - langraph
  domain: ai-ml
---

# LangGraph Debugging Workflow

## Overview

This skill provides debugging workflows for LangGraph applications.

## Instructions

1. Identify the failing LangGraph node
2. Enable debug logging
3. Inspect the state transitions

## Examples

```python
graph.invoke({"input": "test"}, config={"debug": True})
```
""")

    return skill_dir


# =============================================================================
# RULES FIXTURES
# =============================================================================


@pytest.fixture
def sample_rule_file(tmp_path: Path) -> Path:
    """Create a sample valid .mdc rule file per SkillEvaluator spec.

    Structure: team-rules/<team-name>/<rule-name>.mdc
    Required fields: alwaysApply, title, description
    Metadata: tags, language, team, domain
    """
    team_rules_dir = tmp_path / "team-rules" / "sample-team"
    team_rules_dir.mkdir(parents=True)

    rule_file = team_rules_dir / "python-standards.mdc"
    rule_file.write_text("""---
alwaysApply: false
title: "Python Coding Standards"
description: "Best practices for Python development in sample-team projects"
globs:
  - '*.py'
metadata:
  tags:
    - python
    - best-practices
    - sample-team
  language: python
  team: sample-team
  domain: backend
---

# Python Coding Standards

## Overview

This rule defines Python coding standards.

## Guidelines

### Do This

- Use type hints
- Write docstrings
- Follow PEP 8

### Don't Do This

- Ignore linter warnings
- Skip tests
""")

    return rule_file


@pytest.fixture
def invalid_rule_file(tmp_path: Path) -> Path:
    """Create a rule file missing required fields."""
    rule_file = tmp_path / "invalid-rule.mdc"
    rule_file.write_text("""---
title: "Missing Required Fields"
description: "This rule is missing alwaysApply"
---

# Invalid Rule
""")

    return rule_file


@pytest.fixture
def team_rule_dir(tmp_path: Path) -> Path:
    """Create a team-rules directory with multiple rule files."""
    team_rules_dir = tmp_path / "team-rules" / "example-team"
    team_rules_dir.mkdir(parents=True)

    # Create multiple rule files
    for name, title in [("error-handling", "Error Handling"), ("testing", "Testing Standards")]:
        rule_file = team_rules_dir / f"{name}.mdc"
        rule_file.write_text(f"""---
alwaysApply: false
title: "{title}"
description: "Guidelines for {name.replace("-", " ")}"
globs:
  - '*.py'
metadata:
  tags:
    - {name}
    - example-team
  language: python
  team: example-team
---

# {title}

## Guidelines

Follow these {name.replace("-", " ")} guidelines.
""")

    return team_rules_dir


# =============================================================================
# WORKFLOWS FIXTURES
# =============================================================================


@pytest.fixture
def sample_workflow_dir(tmp_path: Path) -> Path:
    """Create a sample valid workflow directory per SkillEvaluator spec.

    Structure: workflows/<workflow-name>/
    Required files: README.md, workflow-rules.mdc
    Required dirs: references/ with at least one .mdc file
    """
    workflows_dir = tmp_path / "workflows"
    workflows_dir.mkdir()
    workflow_dir = workflows_dir / "sample-workflow"
    workflow_dir.mkdir()

    # Create README.md
    readme = workflow_dir / "README.md"
    readme.write_text("""# Sample Workflow

## Overview

A sample workflow for testing SkillEvaluator validation.

## Prerequisites

- Python 3.11+

## Quick Start

1. Run validation
2. Check results
""")

    # Create workflow-rules.mdc
    manifest = workflow_dir / "workflow-rules.mdc"
    manifest.write_text("""---
alwaysApply: false
title: "Sample Workflow"
description: "A sample workflow for testing purposes"
globs:
  - '*.py'
metadata:
  author: "Test User <testuser@example.com>"
  tags:
    - testing
    - sample
  language: python
  domain: testing
---

# Sample Workflow

## Overview

This is a sample workflow.

## Step 1: Setup

Configure the environment.

## Step 2: Run

Execute the workflow.
""")

    # Create references directory
    refs_dir = workflow_dir / "references"
    refs_dir.mkdir()

    # Create reference file
    ref_file = refs_dir / "setup-guide.mdc"
    ref_file.write_text("""---
alwaysApply: false
title: "Setup Guide"
description: "Detailed setup instructions"
parent_workflow: "sample-workflow"
---

# Setup Guide

## Installation

Follow these installation steps.
""")

    return workflow_dir


@pytest.fixture
def invalid_workflow_dir(tmp_path: Path) -> Path:
    """Create a workflow directory missing required components."""
    workflow_dir = tmp_path / "invalid-workflow"
    workflow_dir.mkdir()

    # Only create workflow-rules.mdc, missing README.md and references/
    manifest = workflow_dir / "workflow-rules.mdc"
    manifest.write_text("""---
alwaysApply: false
title: "Invalid Workflow"
description: "Missing required files"
metadata:
  author: "Test <test@example.com>"
---

# Invalid Workflow
""")

    return workflow_dir


@pytest.fixture
def team_workflow_dir(tmp_path: Path) -> Path:
    """Create a valid team-specific workflow directory.

    Structure: team-workflows/<team-name>/<workflow-name>/
    """
    team_workflows_dir = tmp_path / "team-workflows" / "example-team"
    team_workflows_dir.mkdir(parents=True)
    workflow_dir = team_workflows_dir / "langraph-debugging"
    workflow_dir.mkdir()

    # Create README.md
    readme = workflow_dir / "README.md"
    readme.write_text("""# LangGraph Debugging Workflow

## Overview

Debugging workflows for LangGraph applications in Example Team.
""")

    # Create workflow-rules.mdc
    manifest = workflow_dir / "workflow-rules.mdc"
    manifest.write_text("""---
alwaysApply: false
title: "LangGraph Debugging"
description: "Debugging workflows for LangGraph applications"
metadata:
  author: "Example Team <team@example.com>"
  tags:
    - langraph
    - debugging
    - example-team
  language: python
  framework: langraph
  team: example-team
  project: skill_evaluator
---

# LangGraph Debugging

## Overview

Debug LangGraph applications effectively.
""")

    # Create references directory
    refs_dir = workflow_dir / "references"
    refs_dir.mkdir()

    ref_file = refs_dir / "common-errors.mdc"
    ref_file.write_text("""---
alwaysApply: false
title: "Common Errors"
description: "Common LangGraph errors and solutions"
parent_workflow: "langraph-debugging"
---

# Common Errors

## State Issues

Handle state management problems.
""")

    return workflow_dir


# =============================================================================
# HARBOR VERIFIER & URLLIB TEST HELPERS
# =============================================================================

_HARBOR_EVAL_TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent / "src/skillevaluator/tier3/harbor/templates/eval.py"
)


def load_harbor_eval_template(module_name: str = "harbor_eval_template") -> ModuleType:
    """Load the standalone Harbor verifier template module dynamically."""
    spec = importlib.util.spec_from_file_location(module_name, _HARBOR_EVAL_TEMPLATE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def harbor_eval_template_loader() -> Callable[[str], ModuleType]:
    """Expose the loader without importing pytest's ambiguous conftest name."""
    return load_harbor_eval_template


class MockUrllibResponse:
    """Mock a urllib response context manager returning serialized JSON or raw bytes."""

    def __init__(self, payload: Any) -> None:
        """Initialize the mock response with a JSON-serializable object, string, or bytes."""
        if isinstance(payload, bytes):
            self._body = payload
        elif isinstance(payload, str):
            self._body = payload.encode("utf-8")
        else:
            self._body = json.dumps(payload).encode("utf-8")
        self._stream = io.BytesIO(self._body)

    def read(self, size: int = -1) -> bytes:
        """Return the next ``size`` body bytes, then ``b""`` once the body is used up."""
        return self._stream.read(size)

    def __enter__(self) -> MockUrllibResponse:
        """Enter the response context manager; each ``with`` reads the body from the start."""
        self._stream = io.BytesIO(self._body)
        return self

    def __exit__(self, *args: object) -> bool:
        """Exit the response context manager without suppressing exceptions."""
        return False


@pytest.fixture
def harbor_eval_template() -> ModuleType:
    """Return a freshly loaded standalone Harbor verifier template module."""
    return load_harbor_eval_template()


@pytest.fixture
def make_urllib_json_response() -> Callable[[Any], MockUrllibResponse]:
    """Return a factory that builds MockUrllibResponse instances from payloads."""
    return MockUrllibResponse
