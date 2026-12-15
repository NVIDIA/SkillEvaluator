# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public-package regression checks for the OSS edition."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from importlib.metadata import metadata
from pathlib import Path

import yaml
from click.testing import CliRunner
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from skillevaluator.cli import cli
from skillevaluator.provider_config import CHAT_DEFAULT_ANTHROPIC, CHAT_DEFAULT_OPENAI
from skillevaluator.tier3_environments import (
    HARBOR_ENVIRONMENT_ALIAS_KWARGS,
    HARBOR_ENVIRONMENT_EXTRAS,
    HARBOR_ENVIRONMENT_TYPE_ALIASES,
    HARBOR_ENVIRONMENTS,
    HARBOR_NATIVE_ENV_MODES,
    HARBOR_VERSION,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLIC_REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "GOVERNANCE.md",
    "SUPPORT.md",
    "CHANGELOG.md",
    "CITATION.cff",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/ISSUE_TEMPLATE/feature_request.yml",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/workflows/ci.yml",
    ".github/workflows/security.yml",
)
PUBLIC_TEXT_SUFFIXES = {"", ".json", ".md", ".mdx", ".py", ".sh", ".toml", ".txt", ".yml", ".yaml", ".j2"}
PACKAGED_NVIDIA_BUILD_RUNTIME_FILES = {
    "skillevaluator/tier3/harbor/local_agents.py",
    "skillevaluator/tier3/harbor/nvidia_build_bridge.py",
    "skillevaluator/tier3/harbor/secure_docker_environment.py",
    "skillevaluator/tier3/harbor/sensitive_stdin.py",
}
PACKAGED_CHART_FILES = {
    "skillevaluator/reporting/assets/chart.umd.min.js",
    "skillevaluator/reporting/assets/Chart.js-LICENSE.md",
    "skillevaluator/reporting/assets/kurkle-color-LICENSE.md",
    "skillevaluator/reporting/assets/README.md",
}
SOURCE_SCAN_EXCLUDED_DIRS = {
    ".git",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".smoke-venv",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "log",
    "node_modules",
    "reports",
    "results",
}


def _project() -> dict:
    with (REPO_ROOT / "pyproject.toml").open("rb") as project_file:
        return tomllib.load(project_file)


def _lock() -> dict:
    with (REPO_ROOT / "uv.lock").open("rb") as lock_file:
        return tomllib.load(lock_file)


def _public_source_files(repo_root: Path) -> list[Path]:
    tracked: list[Path] | None = None
    if (repo_root / ".git").exists():
        try:
            result = subprocess.run(
                ["git", "ls-files", "-z"],
                cwd=repo_root,
                check=False,
                capture_output=True,
            )
        except OSError:
            result = None
        if result is not None and result.returncode == 0:
            tracked = [repo_root / relative for relative in result.stdout.decode("utf-8").split("\0") if relative]

    candidates = tracked if tracked is not None else list(repo_root.rglob("*"))
    return sorted(
        path
        for path in candidates
        if path.is_file()
        and path.suffix in PUBLIC_TEXT_SUFFIXES
        and not any(
            part in SOURCE_SCAN_EXCLUDED_DIRS or part.endswith(".egg-info")
            for part in path.relative_to(repo_root).parts
        )
    )


def test_pytest_plugin_entry_point_is_declared_without_a_pytest_dependency() -> None:
    project = _project()["project"]
    base = {canonicalize_name(Requirement(value).name) for value in project["dependencies"]}

    assert "pytest" not in base
    assert project["entry-points"] == {"pytest11": {"skillevaluator": "skillevaluator.pytest_plugin"}}
    ini = _project().get("tool", {}).get("pytest", {}).get("ini_options", {})
    assert "skillevaluator_paths" not in ini


def test_public_package_has_no_private_package_indexes() -> None:
    project = _project()

    assert "extra-index-url" not in project.get("tool", {}).get("uv", {})


def test_registry_driver_is_opt_in() -> None:
    project = _project()["project"]
    extras = project["optional-dependencies"]
    for group in (project["dependencies"], extras["llm"], extras["tier2"], extras["all"]):
        assert all(canonicalize_name(Requirement(value).name) != "psycopg" for value in group)
    registry = [Requirement(value) for value in extras["registry"]]
    assert any(requirement.name == "psycopg" and requirement.extras == {"binary"} for requirement in registry)


def test_public_extras_use_public_dependency_sources() -> None:
    project = _project()
    extras = project["project"]["optional-dependencies"]
    requirements = [Requirement(value) for values in extras.values() for value in values]

    assert "internal" not in extras
    assert all(
        requirement.url is None or requirement.url.startswith("git+https://github.com/") for requirement in requirements
    )


def test_harbor_dependency_contract_keeps_base_install_isolated() -> None:
    project = _project()
    extras = project["project"]["optional-dependencies"]
    base_requirements = [Requirement(raw) for raw in project["project"]["dependencies"]]
    llm_requirements = [Requirement(raw) for raw in extras["llm"]]
    tier3_requirements = [Requirement(raw) for raw in extras["tier3"]]

    base_names = {canonicalize_name(requirement.name) for requirement in base_requirements}
    harbor_requirements = [
        requirement for requirement in tier3_requirements if canonicalize_name(requirement.name) == "harbor"
    ]
    litellm_requirements = [
        requirement for requirement in llm_requirements if canonicalize_name(requirement.name) == "litellm"
    ]

    assert base_names.isdisjoint({"boto3", "harbor", "litellm"})
    aws_sdk = next(requirement for requirement in llm_requirements if requirement.name == "boto3")
    assert aws_sdk.specifier == SpecifierSet(">=1.44.0")
    assert len(harbor_requirements) == 1
    assert harbor_requirements[0].extras == {"gke"}
    assert HARBOR_VERSION == "0.27.0"
    assert str(harbor_requirements[0].specifier) == f"=={HARBOR_VERSION}"
    assert len(litellm_requirements) == 1
    litellm_specifier = litellm_requirements[0].specifier
    assert not litellm_specifier.contains(Version("1.93.2"), prereleases=True)
    assert litellm_specifier.contains(Version("1.110.2"), prereleases=True)
    assert not litellm_specifier.contains(Version("1.111.0.dev0"), prereleases=True)
    declared_names = base_names | {
        canonicalize_name(Requirement(raw).name) for requirements in extras.values() for raw in requirements
    }
    assert "claude-agent-sdk" not in declared_names

    lock = _lock()
    locked_versions = {
        name: [Version(package["version"]) for package in lock["package"] if package["name"] == name]
        for name in ("boto3", "botocore", "harbor", "litellm")
    }
    assert locked_versions["harbor"] == [Version(HARBOR_VERSION)]
    for name in ("boto3", "botocore"):
        assert len(locked_versions[name]) == 1
        assert locked_versions[name][0] >= Version("1.44.0")
    assert len(locked_versions["litellm"]) == 1
    assert litellm_specifier.contains(locked_versions["litellm"][0], prereleases=True)

    root_lock = next(package for package in lock["package"] if package["name"] == "skillevaluator")
    locked_requirements = root_lock["metadata"]["requires-dist"]
    locked_harbor = [requirement for requirement in locked_requirements if requirement["name"] == "harbor"]
    locked_litellm = [requirement for requirement in locked_requirements if requirement["name"] == "litellm"]
    assert [requirement["specifier"] for requirement in locked_harbor] == [f"=={HARBOR_VERSION}"]
    assert [SpecifierSet(requirement["specifier"]) for requirement in locked_litellm] == [litellm_specifier]


def test_harbor_environment_extra_mapping_matches_installed_metadata() -> None:
    provided_extras = set(metadata("harbor").get_all("Provides-Extra") or ())
    system_or_base_backends = {"docker", "kata", "openshift", "apple-container", "singularity"}

    assert len(HARBOR_ENVIRONMENTS) == 27
    assert len(HARBOR_NATIVE_ENV_MODES) == 26
    assert frozenset(HARBOR_ENVIRONMENTS) - {"local"} == HARBOR_NATIVE_ENV_MODES
    assert set(HARBOR_ENVIRONMENT_EXTRAS) == HARBOR_NATIVE_ENV_MODES
    assert {mode for mode, extra in HARBOR_ENVIRONMENT_EXTRAS.items() if extra is None} == system_or_base_backends
    assert {extra for extra in HARBOR_ENVIRONMENT_EXTRAS.values() if extra is not None} <= provided_extras
    assert {
        mode: extra for mode, extra in HARBOR_ENVIRONMENT_EXTRAS.items() if extra is not None and extra != mode
    } == {"ack": "gke", "wandb": "cwsandbox"}
    assert HARBOR_ENVIRONMENT_EXTRAS["ack"] == "gke"
    # Harbor 0.24 merged its W&B sandbox into the cwsandbox extra.
    assert "wandb" not in provided_extras
    assert HARBOR_ENVIRONMENT_TYPE_ALIASES == {"wandb": "cwsandbox"}


def _harbor_environment_kwargs_from_installed_source() -> dict[str, frozenset[str]]:
    """Read the pinned Harbor sources without importing optional backend SDKs."""
    harbor_spec = importlib.util.find_spec("harbor")
    assert harbor_spec is not None and harbor_spec.origin is not None
    environments_root = Path(harbor_spec.origin).parent / "environments"

    source_trees: dict[Path, ast.Module] = {
        path: ast.parse(path.read_text(encoding="utf-8")) for path in environments_root.rglob("*.py")
    }
    class_index = {
        node.name: node for tree in source_trees.values() for node in tree.body if isinstance(node, ast.ClassDef)
    }

    def options_model(class_name: str) -> str:
        class_node = class_index[class_name]
        for node in class_node.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "options_model" for target in node.targets
            ):
                assert isinstance(node.value, ast.Name)
                return node.value.id
        (base,) = class_node.bases
        assert isinstance(base, ast.Name)
        return options_model(base.id)

    def option_fields(model_name: str) -> frozenset[str]:
        model = class_index[model_name]
        fields = {
            node.target.id
            for node in model.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        for base in model.bases:
            if isinstance(base, ast.Name) and base.id in class_index:
                fields.update(option_fields(base.id))
        return frozenset(fields)

    factory_tree = source_trees[environments_root / "factory.py"]
    registry = next(
        node.value
        for node in factory_tree.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "_ENVIRONMENT_REGISTRY"
    )
    assert isinstance(registry, ast.Dict)

    from harbor.models.environment_type import EnvironmentType

    contract: dict[str, frozenset[str]] = {}
    for key, value in zip(registry.keys, registry.values, strict=True):
        assert isinstance(key, ast.Attribute)
        assert isinstance(value, ast.Call)
        class_name_node = value.args[1]
        assert isinstance(class_name_node, ast.Constant) and isinstance(class_name_node.value, str)
        contract[EnvironmentType[key.attr].value] = option_fields(options_model(class_name_node.value))
    return contract


def test_harbor_environment_kwarg_contract_matches_installed_source() -> None:
    from skillevaluator import tier3_environments

    contract = getattr(tier3_environments, "HARBOR_ENVIRONMENT_KWARGS", None)
    registry = _harbor_environment_kwargs_from_installed_source()

    assert contract is not None
    # Aliases are SkillEvaluator modes, not Harbor registry types.
    assert HARBOR_ENVIRONMENT_TYPE_ALIASES.keys().isdisjoint(registry)
    assert {
        mode: kwargs for mode, kwargs in contract.items() if mode not in HARBOR_ENVIRONMENT_TYPE_ALIASES
    } == registry
    for alias, harbor_type in HARBOR_ENVIRONMENT_TYPE_ALIASES.items():
        alias_kwargs = HARBOR_ENVIRONMENT_ALIAS_KWARGS[alias]
        assert alias_kwargs.keys() <= registry[harbor_type]
        assert contract[alias] == registry[harbor_type] - alias_kwargs.keys()


def test_public_docs_match_harbor_environment_and_kwarg_contract() -> None:
    agents = (REPO_ROOT / "docs" / "agents-and-sandboxes.mdx").read_text(encoding="utf-8")
    cli_reference = (REPO_ROOT / "docs" / "cli-reference.mdx").read_text(encoding="utf-8")
    configuration = (REPO_ROOT / "docs" / "configuration.mdx").read_text(encoding="utf-8")
    tier3 = (REPO_ROOT / "docs" / "tier3-runtime.mdx").read_text(encoding="utf-8")
    eval_config = (REPO_ROOT / "docs" / "eval-datasets.mdx").read_text(encoding="utf-8")
    public_docs = f"{agents}\n{cli_reference}\n{configuration}\n{tier3}\n{eval_config}"
    normalized_docs = " ".join(public_docs.split())

    assert "27 environment modes" in public_docs
    assert "26 Harbor-native backends" in public_docs
    assert "All 16 values" not in public_docs
    assert "same 16 values" not in public_docs
    assert "14 additional Harbor-native backends" not in public_docs
    assert all(f"`{mode}`" in agents for mode in HARBOR_ENVIRONMENTS)
    for mode, extra in HARBOR_ENVIRONMENT_EXTRAS.items():
        if extra is not None:
            assert f"| `{mode}` | Harbor-native | `harbor[{extra}]=={HARBOR_VERSION}`" in agents
    assert f"`harbor[cloud]=={HARBOR_VERSION}`" not in public_docs
    assert "not exposed until SkillEvaluator can project the complete task bundle" in normalized_docs
    assert "does not contact AWS" in normalized_docs
    assert "does not contact the GKE cluster" in normalized_docs
    assert "no harbor python extra" in agents.lower()
    assert "`--environment-kwarg`, `--ek`" in cli_reference
    assert "repeatable" in cli_reference
    assert "harbor.environment_kwargs" not in eval_config
    assert all(name in public_docs for name in ("cluster_name", "registry_location", "ami_id", "instance_id"))
    assert "never pass secrets" in public_docs
    assert "only for Harbor-native non-Docker backends" in normalized_docs
    assert "`docker` and `local` reject any environment kwargs" in normalized_docs
    assert "operator-only" in normalized_docs
    assert "skill-owned `evals/config.yml` cannot set" in normalized_docs
    assert "Harbor runtime policy" in normalized_docs
    assert all(
        name in public_docs
        for name in ("override_cpus", "mounts", "network_policy", "extra_docker_compose", "keep_containers")
    )
    kwarg_examples = [
        block
        for document in (agents, cli_reference, configuration, tier3, eval_config)
        for block in re.findall(r"```(?:bash|shell|yaml)[^\n]*\n.*?```", document, flags=re.DOTALL)
        if "--environment-kwarg " in block or "--ek " in block
    ]
    assert kwarg_examples
    assert all(re.search(r"--env-mode (?:ec2|gke|ack)\b", block) for block in kwarg_examples)


def test_public_extras_exclude_internal_runtime_dependencies() -> None:
    project = _project()
    extras = project["project"]["optional-dependencies"]
    dependency_text = "\n".join(requirement.lower() for requirements in extras.values() for requirement in requirements)

    assert "py" + "mil" + "vus" not in dependency_text  # oss-boundary-anchor: public-extra-vector-db
    assert "sandbox" + "-k8s" not in dependency_text  # oss-boundary-anchor: public-extra-cluster-runtime
    assert "ipp" + "bot" not in dependency_text  # oss-boundary-anchor: public-extra-retired-product


def test_public_sources_exclude_retired_internal_runtime_paths() -> None:
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in (REPO_ROOT / "src").rglob("*.py"))
    retired_terms = (
        "NVI" + "DIA" + "_INFERENCE_KEY",  # oss-boundary-anchor: source-retired-credential
        "as" + "tra_sandbox",  # oss-boundary-anchor: source-retired-executor
        "inter" + "_skill",
        "py" + "mil" + "vus",  # oss-boundary-anchor: source-retired-vector-store
    )

    for term in retired_terms:
        assert term not in source_text


def test_public_docs_explain_the_single_nvidia_credential_skillspector_path() -> None:
    configuration = (REPO_ROOT / "docs" / "configuration.mdx").read_text(encoding="utf-8")

    assert "SkillSpector's OpenAI-compatible provider path" in configuration
    assert "does not create a second NVIDIA credential name" in configuration
    assert "Only the selected provider settings and basic process environment" in configuration


def test_security_extra_uses_pip_audit_without_bundling_safety() -> None:
    project = _project()
    security = project["project"]["optional-dependencies"]["security"]
    lock_names = {package["name"] for package in _lock()["package"]}

    assert any(requirement.startswith("pip-audit") for requirement in security)
    assert not any(requirement.startswith("safety") for requirement in security)
    assert any(requirement.startswith("bandit") for requirement in project["project"]["dependencies"])
    assert "safety" not in lock_names
    assert "safety-schemas" not in lock_names
    assert "nltk" not in lock_names


def test_security_extra_does_not_bundle_external_or_unused_scanner_dependencies() -> None:
    security = [Requirement(raw) for raw in _project()["project"]["optional-dependencies"]["security"]]
    lock_names = {package["name"] for package in _lock()["package"]}

    for external_scanner in ("semgrep", "skillspector"):
        assert not any(canonicalize_name(requirement.name) == external_scanner for requirement in security)
        assert external_scanner not in lock_names
    for unused_dependency in ("langchain-core", "langsmith"):
        assert not any(canonicalize_name(requirement.name) == unused_dependency for requirement in security)
        assert unused_dependency not in lock_names
    assert {
        frozenset(str(specifier) for specifier in requirement.specifier)
        for requirement in security
        if canonicalize_name(requirement.name) == canonicalize_name("pip-audit")
    } == {frozenset({">=2.10.0"})}


def test_third_party_notices_do_not_list_removed_safety_dependency() -> None:
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert "Safety (MIT)" not in notices


def test_third_party_notices_list_each_group_with_its_direct_dependencies() -> None:
    project = _project()["project"]
    extras = project["optional-dependencies"]
    groups = {
        "Base": project["dependencies"],
        "LLM": extras["llm"],
        "Tier 3": extras["tier3"],
        "Security": extras["security"],
        "Dashboard": extras["dashboard"],
        "Registry overlap": extras["registry"],
    }
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", notices, flags=re.MULTILINE))

    for group, raw_requirements in groups.items():
        declared = {canonicalize_name(Requirement(raw).name) for raw in raw_requirements} - {"skillevaluator"}
        listed = {canonicalize_name(name) for name in re.findall(r"([A-Za-z0-9._-]+) \(", rows[group])}
        assert listed == declared, f"{group} row does not match pyproject.toml"


def test_idna_is_a_bounded_direct_dependency_with_a_license_notice() -> None:
    dependencies = [Requirement(raw) for raw in _project()["project"]["dependencies"]]
    idna_requirements = [requirement for requirement in dependencies if canonicalize_name(requirement.name) == "idna"]
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert len(idna_requirements) == 1
    assert str(idna_requirements[0].specifier) == "<4,>=3.10"
    assert "IDNA (BSD-3-Clause)" in notices


def test_uv_is_a_base_dependency_so_plain_pip_can_provision_skillspector() -> None:
    project = _project()
    dependencies = [Requirement(raw) for raw in project["project"]["dependencies"]]
    extras = [Requirement(raw) for values in project["project"]["optional-dependencies"].values() for raw in values]
    uv_requirements = [requirement for requirement in dependencies if canonicalize_name(requirement.name) == "uv"]
    lock_names = {package["name"] for package in _lock()["package"]}
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    installation = (REPO_ROOT / "docs" / "installation-options.mdx").read_text(encoding="utf-8")

    assert len(uv_requirements) == 1
    assert str(uv_requirements[0].specifier) == ">=0.11.27"
    assert uv_requirements[0].marker is None
    assert "uv" in lock_names
    assert "uv (Apache-2.0 or MIT)" in notices
    # uv runs SkillSpector in its own environment; SkillSpector itself stays out of the dependency set.
    assert not any(canonicalize_name(requirement.name) == "skillspector" for requirement in [*dependencies, *extras])
    assert "skillspector" not in lock_names
    assert "uv is installed with SkillEvaluator" in installation
    assert "The first run needs uv" not in installation


def test_tier3_direct_dependencies_have_complete_license_notices() -> None:
    tier3 = [Requirement(raw) for raw in _project()["project"]["optional-dependencies"]["tier3"]]
    direct_packages = {
        canonicalize_name(requirement.name)
        for requirement in tier3
        if canonicalize_name(requirement.name) != "skillevaluator"
    }
    expected_notices = {
        "harbor": "Harbor (Apache-2.0)",
        "mcp": "MCP (MIT)",
        "oauthlib": "OAuthLib (BSD-3-Clause)",
        "pyjwt": "PyJWT (MIT)",
        "python-dotenv": "python-dotenv (BSD-3-Clause)",
    }
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert direct_packages == expected_notices.keys()
    assert all(notice in notices for notice in expected_notices.values())


def test_public_docker_docs_explain_project_dotenv_rejection() -> None:
    agents_and_sandboxes = (REPO_ROOT / "docs" / "agents-and-sandboxes.mdx").read_text(encoding="utf-8")

    assert "Docker Compose project `.env` files are rejected before startup" in agents_and_sandboxes
    assert "`harbor.runtime_env`" in agents_and_sandboxes


def test_release_lock_avoids_accidental_prereleases_and_known_fixed_versions() -> None:
    project = _project()
    lock = _lock()
    versions = {package["name"]: Version(package["version"]) for package in lock["package"]}

    assert "prerelease" not in project.get("tool", {}).get("uv", {})
    prerelease_guarded = {"cyclonedx-python-lib", "numpy", "pydantic", "wrapt"}
    for package in lock["package"]:
        if package["name"] in prerelease_guarded:
            assert Version(package["version"]).is_prerelease is False
    assert versions["cryptography"] >= Version("48.0.1")
    assert versions["msgpack"] >= Version("1.2.3")
    assert versions["pydantic-settings"] >= Version("2.14.2")


def test_release_lock_enforces_nspect_remediation_floors_without_removed_telemetry_stack() -> None:
    project = _project()
    extras = project["project"]["optional-dependencies"]
    tier3 = extras["tier3"]
    all_lock_versions: dict[str, list[Version]] = {}
    for package in _lock()["package"]:
        all_lock_versions.setdefault(package["name"], []).append(Version(package["version"]))

    assert "mcp>=2.3.0,<3" in tier3
    assert "pyjwt[crypto]>=2.13.0" in tier3
    assert "oauthlib>=4.0.1" in tier3
    assert {"aiohttp>=3.14.4,<4", "fsspec>=2026.6.0", "urllib3>=2.8.0,<3"} <= set(extras["llm"])
    assert {"msgpack>=1.2.3", "urllib3>=2.8.0,<3"} <= set(extras["security"])
    assert {"filelock>=4.2.1,<5", "multidict>=6.9.1,<7"} <= set(extras["llm"])
    assert {"certifi>=2026.10.19", "filelock>=4.2.1,<5", "pip>=26.2.2"} <= set(extras["security"])
    assert "telemetry" not in extras
    assert all(
        "protobuf" not in requirement.lower() for requirements in extras.values() for requirement in requirements
    )
    assert all(
        "opentelemetry" not in requirement.lower() for requirements in extras.values() for requirement in requirements
    )
    assert all(version >= Version("2.3.0") for version in all_lock_versions["mcp"])
    assert all(version >= Version("2.13.0") for version in all_lock_versions["pyjwt"])
    assert all(version >= Version("2026.10.19") for version in all_lock_versions["certifi"])
    assert all(version >= Version("4.2.1") for version in all_lock_versions["filelock"])
    assert all(version >= Version("6.9.1") for version in all_lock_versions["multidict"])
    assert all(version >= Version("26.2.2") for version in all_lock_versions["pip"])
    # The optional dashboard uses Streamlit's protobuf transport. It does not
    # restore the removed evaluator telemetry integration or its dependencies.
    protobuf_consumers = {
        package["name"]
        for package in _lock()["package"]
        if any(dependency["name"] == "protobuf" for dependency in package.get("dependencies", []))
    }
    assert protobuf_consumers == {"streamlit"}
    # Older Streamlit releases silently ignore the launcher's server.allowedHosts setting.
    assert extras["dashboard"] == ["streamlit>=1.61,<2", "urllib3>=2.8.0,<3"]
    assert all(version >= Version("1.61") for version in all_lock_versions["streamlit"])
    assert not any("streamlit" in dependency for dependency in project["project"]["dependencies"])
    assert all(version >= Version("4.0.1") for version in all_lock_versions["oauthlib"])
    # Harbor's MCP stack uses the API without installing the SDK or exporters.
    assert {name for name in all_lock_versions if name.startswith("opentelemetry")} == {"opentelemetry-api"}


def test_public_docs_declare_support_and_security_sections() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    support = (REPO_ROOT / "SUPPORT.md").read_text(encoding="utf-8")

    assert "\n## Support\n" in readme
    assert "\n## Security\n" in readme
    assert "Support level: **Experimental**" in readme
    assert "Support level: **Experimental**" in support


def test_public_readme_is_a_concise_docs_landing_page() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # Keep the landing-page boundaries and public links without freezing the
    # prose or requiring every advanced setup path to be duplicated here.
    assert "https://docs.nvidia.com/skills/skillevaluator/" in readme
    assert "https://github.com/NVIDIA/skills" in readme
    assert "https://github.com/NVIDIA/SkillSpector" in readme
    assert "\n## Three-tier overview\n" in readme
    assert "docs/assets/three-tier-overview.svg" in readme
    assert "\n## Quickstart\n" in readme
    assert "\n## Run the combined pipeline\n" in readme
    assert "\n## Run from a source checkout\n" in readme
    assert "\n## Tier 1:" not in readme
    assert "Skill Evaluator" not in readme
    assert "Skillevaluator" not in readme
    # Leave room for compact repository CI onboarding alongside the quickstart.
    assert len(readme.split()) <= 1500


def test_release_metadata_is_public_facing_and_version_consistent() -> None:
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version = _project()["project"]["version"]

    assert "must be reconciled" not in notices.lower()
    assert f'version: "{version}"' in citation


def test_public_sources_use_the_public_nvidia_build_contract() -> None:
    provider_config = (REPO_ROOT / "src" / "skillevaluator" / "provider_config.py").read_text(encoding="utf-8")

    assert '"NVIDIA_API_KEY"' in provider_config
    assert "https://integrate.api.nvidia.com/v1" in provider_config


def test_public_distributions_include_nvidia_build_runtime_bridges(tmp_path: Path) -> None:
    runtime_files = PACKAGED_NVIDIA_BUILD_RUNTIME_FILES | {"skillevaluator/config/skillspector-openai-model-registry.yaml"}
    result = subprocess.run(
        [sys.executable, "-m", "build", "--outdir", str(tmp_path)],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"distribution build failed:\n{result.stdout}\n{result.stderr}"

    wheels = list(tmp_path.glob("*.whl"))
    sdists = list(tmp_path.glob("*.tar.gz"))
    assert len(wheels) == 1
    assert len(sdists) == 1

    with zipfile.ZipFile(wheels[0]) as archive:
        wheel_members = set(archive.namelist())
        metadata_member = next(member for member in wheel_members if member.endswith(".dist-info/METADATA"))
        wheel_metadata = archive.read(metadata_member).decode("utf-8")
        entry_points_member = next(member for member in wheel_members if member.endswith(".dist-info/entry_points.txt"))
        wheel_entry_points = archive.read(entry_points_member).decode("utf-8")
    missing_from_wheel = runtime_files - wheel_members
    assert not missing_from_wheel, f"wheel is missing runtime bridge files: {sorted(missing_from_wheel)}"
    assert wheel_members >= PACKAGED_CHART_FILES
    assert not any(member.startswith("skillevaluator/telemetry/") for member in wheel_members)
    assert "Provides-Extra: telemetry" not in wheel_metadata
    assert "Requires-Dist: protobuf" not in wheel_metadata
    assert "Requires-Dist: opentelemetry-" not in wheel_metadata
    # Pytest stays in the dev extra. The base install must not require it.
    assert not any(
        line.startswith("Requires-Dist: pytest") and "extra ==" not in line for line in wheel_metadata.splitlines()
    )
    assert "[pytest11]" in wheel_entry_points
    assert "skillevaluator = skillevaluator.pytest_plugin" in wheel_entry_points
    assert "skillevaluator/pytest_plugin.py" in wheel_members
    assert "skillevaluator/testing.py" in wheel_members

    with tarfile.open(sdists[0], "r:gz") as archive:
        sdist_members = {member.name.partition("/")[2] for member in archive.getmembers()}
    expected_sdist_members = {f"src/{path}" for path in runtime_files}
    missing_from_sdist = expected_sdist_members - sdist_members
    assert not missing_from_sdist, f"sdist is missing runtime bridge files: {sorted(missing_from_sdist)}"
    assert {f"src/{path}" for path in PACKAGED_CHART_FILES} <= sdist_members
    assert "src/skillevaluator/pytest_plugin.py" in sdist_members
    assert "src/skillevaluator/testing.py" in sdist_members
    assert not any(member.startswith("src/skillevaluator/telemetry/") for member in sdist_members)


def test_removed_benchmark_authoring_surface_stays_absent() -> None:
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in _public_source_files(REPO_ROOT)).lower()
    forbidden = (
        "convert" + "-benchmark",
        "convert" + "_benchmark",
        "benchmark" + "-conversion",
        "benchmark" + "_conversion",
        "benchmark" + "_staging",
        "benchmark" + "_conversion_report",
    )

    for term in forbidden:
        assert term not in source_text
    assert not (REPO_ROOT / "src/skillevaluator/tier3" / ("benchmark" + "_conversion.py")).exists()
    assert not (REPO_ROOT / "src/skillevaluator/tier3" / ("benchmark" + "_staging.py")).exists()


def test_public_release_includes_plc_template_work_products() -> None:
    missing = [path for path in PUBLIC_REQUIRED_FILES if not (REPO_ROOT / path).is_file()]

    assert not missing, f"missing public release work products: {', '.join(missing)}"


def test_public_docker_image_uses_only_public_dependencies() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    private_terms = (
        "NV_" + "SHARED_PIP_INDEX_URL",
        "IPP" + "BOT_SDK_PIP_INDEX_URL",
        ".[" + "internal]",
        "SKILLEVALUATOR_" + "EDITION",
    )

    for term in private_terms:
        assert term not in dockerfile
    assert '".[all]"' in dockerfile


def test_public_slim_docker_image_uses_only_distribution_dependencies() -> None:
    project = _project()
    extras = project["project"]["optional-dependencies"]
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "skillevaluator[tier2,tier3,security]" in extras["all"]
    base = re.search(r"^FROM (python:(3\.12\.\d+)-slim@sha256:[a-f0-9]{64})$", dockerfile, flags=re.MULTILINE)
    assert base is not None
    assert Version(base[2]) >= Version("3.12.16")
    gitlab = REPO_ROOT / "ci" / "gitlab"
    all_tiers = yaml.safe_load((gitlab / "all-tiers.yml").read_text(encoding="utf-8"))
    feedback = list(yaml.safe_load_all((gitlab / "feedback.yml").read_text(encoding="utf-8")))[-1]
    assert all_tiers[".skill-evaluation-tools"]["image"] == base[1]
    assert feedback["skill-evaluation-feedback"]["image"] == base[1]

    public_install = 'python -m pip install --no-cache-dir ".[all]"'
    install_run = next(
        run
        for run in re.findall(r"^RUN\s+(.*?)(?=^[A-Z]+\s|\Z)", dockerfile, flags=re.MULTILINE | re.DOTALL)
        if public_install in run
    )
    assert "apt-get" not in install_run
    assert "git+" not in install_run


def test_public_source_files_fall_back_without_git_metadata(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "src" / "package.py"
    source.parent.mkdir()
    source.write_text("public source", encoding="utf-8")
    ignored = tmp_path / ".venv" / "private.py"
    ignored.parent.mkdir()
    ignored.write_text("generated dependency", encoding="utf-8")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **_kwargs: subprocess.CompletedProcess(args[0], 128, stdout=b"", stderr=b"fatal"),
    )

    assert _public_source_files(tmp_path) == [source]


def test_public_release_has_no_internal_repository_metadata() -> None:
    source_text = "\n".join(path.read_text(encoding="utf-8") for path in _public_source_files(REPO_ROOT))
    forbidden = (
        "P4" + "USER",
        "NV_" + "SHARED_PIP_INDEX_URL",
        "IPP" + "BOT_SDK_PIP_INDEX_URL",
    )

    for term in forbidden:
        assert term not in source_text
    assert not (REPO_ROOT / ".nspect-allowlist.toml").exists()
    assert not (REPO_ROOT / (".git" + "lab-ci.yml")).exists()
    assert not (REPO_ROOT / ".p4config").exists()


def test_public_tree_has_no_legacy_root_version_module() -> None:
    assert not (REPO_ROOT / "version.py").exists()


def _personal_staging_reference(path: Path, line: str) -> bool:
    handle = "@chris" + "knvidia"
    if handle not in line.casefold():
        return False
    # A credited PR author in a versioned release is not a staging assignment.
    # Only the author position is exempt. Keep checking the title and the rest of the file.
    if re.fullmatch(r"docs/releases/v[0-9]+\.[0-9]+\.[0-9]+\.md", path.as_posix()):
        credit = re.fullmatch(
            rf"- (.+) by {re.escape(handle)} in \[#([1-9][0-9]*)\]\(https://github\.com/NVIDIA/SkillEvaluator/pull/\2\)",
            line,
        )
        if credit and handle not in credit[1].casefold():
            return False
    return True


def test_release_credits_preserve_the_staging_ownership_check() -> None:
    path = Path("docs/releases/v1.5.0.md")
    handle = "@chris" + "knvidia"
    credit = f"- Improve reports by {handle} in [#123](https://github.com/NVIDIA/SkillEvaluator/pull/123)"
    assert not _personal_staging_reference(path, credit)
    assert _personal_staging_reference(Path("README.md"), credit)
    assert _personal_staging_reference(path, credit.replace("pull/123", "pull/124"))
    assert _personal_staging_reference(path, credit.replace("NVIDIA", "fork"))
    assert _personal_staging_reference(path, credit.replace("Improve reports", f"Assign staging to {handle}"))
    assert _personal_staging_reference(path, f"Stage with {handle.upper()}.")


def test_public_docs_have_no_personal_staging_ownership() -> None:
    source_files = set(_public_source_files(REPO_ROOT)) - {REPO_ROOT / ".github" / "CODEOWNERS"}
    for path in sorted(source_files):
        relative = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8")
        if ("@chris" + "knvidia") in text.casefold():
            for number, line in enumerate(text.splitlines(), 1):
                assert not _personal_staging_reference(relative, line), f"{relative}:{number}"
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert ("MAINTAINERS" + ".md") not in readme
    assert ("[CODE" + "OWNERS]") not in readme


def test_github_actions_are_pinned_to_commit_shas() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    workflow_paths = sorted((*workflows_dir.glob("*.yml"), *workflows_dir.glob("*.yaml")))
    action_refs: list[tuple[Path, str]] = []

    for workflow_path in workflow_paths:
        workflow = workflow_path.read_text(encoding="utf-8")
        refs = re.findall(r"^\s*-\s+uses:\s+[^@\s]+@([^\s#]+)", workflow, flags=re.MULTILINE)
        action_refs.extend((workflow_path, ref) for ref in refs)

    assert workflow_paths
    assert action_refs
    for workflow_path, ref in action_refs:
        assert re.fullmatch(r"[0-9a-f]{40}", ref), f"{workflow_path.relative_to(REPO_ROOT)}: unpinned ref {ref}"


def test_ci_scans_source_and_built_distributions_for_oss_boundary_violations() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    scanner_command = "python scripts/check_oss_boundary.py"
    source_scan = f"{scanner_command} --root . --allowlist config/oss_boundary_allowlist.json"
    artifact_scan = f"{source_scan} --archive dist/*.whl --archive dist/*.tar.gz"

    assert source_scan in workflow
    assert artifact_scan in workflow
    assert workflow.index("uv build --python 3.13 --no-sources") < workflow.index(artifact_scan)


def test_ci_installs_the_built_tier3_wheel_on_supported_python_versions() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    package_job = workflow.split("  package:\n", 1)[1].split("\n  tier3-macos:\n", 1)[0]

    assert "for python_version in 3.12 3.13 3.14; do" in package_job
    assert 'uv venv --python "$python_version" "$venv"' in package_job
    assert 'uv pip install --python "$venv/bin/python" "${wheel}[tier3]"' in package_job


def test_retired_private_upload_artifact_is_not_part_of_public_gitignore() -> None:
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    retired_artifact = "." + "harbor" + "-viewer-upload/"  # oss-boundary-anchor: gitignore-retired-upload-artifact

    assert retired_artifact not in gitignore


def test_public_package_metadata_has_no_personal_email_addresses() -> None:
    project = _project()

    assert all("email" not in author for author in project["project"].get("authors", []))


def test_public_cli_exposes_both_tier_two_workflows_without_a_service() -> None:
    runner = CliRunner()

    root_help = runner.invoke(cli, ["--help"])
    similarity_help = runner.invoke(cli, ["similarity-check", "--help"])
    dedup_help = runner.invoke(cli, ["dedup-scan", "--help"])

    assert root_help.exit_code == 0
    assert similarity_help.exit_code == 0
    assert dedup_help.exit_code == 0
    assert "inter-skill-check" not in root_help.output
    assert "--save-catalog" in similarity_help.output
    assert "--catalog" in similarity_help.output
    assert "--catalog" in dedup_help.output
    assert "--save-catalog" not in dedup_help.output


def test_public_docs_show_tier_two_collection_and_catalog_workflows() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    guide = (REPO_ROOT / "docs" / "tier2-deduplication.mdx").read_text(encoding="utf-8")
    guide += "\n" + (REPO_ROOT / "docs" / "tier2-reference.mdx").read_text(encoding="utf-8")
    public_docs = f"{readme}\n{guide}"

    assert "similarity-check ./skills" in public_docs
    assert "--save-catalog" in public_docs
    assert "--catalog" in public_docs
    assert "dedup-scan` is an alias" in public_docs
    assert "No external vector database or catalog service" in public_docs
    assert "sends skill names and descriptions" in public_docs
    assert "sends each discovered `SKILL.md` in full" in public_docs
    assert "Only candidate clusters found by the embedding stage are" in public_docs
    assert "sent to the configured chat LLM for classification" in public_docs
    # One unchanged skill with invalid frontmatter stops the CI comparison catalog.
    ci_catalog = "`name: 2048`, `name: yes`, or `description: [Draft]`, stops that catalog"
    assert ci_catalog in " ".join(guide.split())
    # CI builds that catalog only from more than one skill; the release note says so too.
    condition = "When the configured skill roots hold more than one skill, CI"
    assert condition in " ".join(guide.split())
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    lead = "- All-tier CI now says when a skill's frontmatter stops the Tier 2 comparison catalog"
    entries = [" ".join(entry.split()) for entry in re.split(r"\n(?=- )|\n\s*\n", changelog)]
    catalog_entries = [entry for entry in entries if entry.startswith(lead)]
    assert len(catalog_entries) == 1
    assert f"{condition} builds the catalog from all of them" in catalog_entries[0]
    assert "With one skill there is no catalog, and such frontmatter does not stop Tier 2." in catalog_entries[0]
    # The edge-case table states the same condition.
    assert "In [automatic CI](#tier-2-in-automatic-ci) with more than one skill, stops the comparison catalog" in guide
    # A limit error stops at its own skill, so CI then names no invalid skill.
    unnamed = "no skill, not even one whose frontmatter is invalid"
    assert f"the diagnostics then name {unnamed}" in " ".join(guide.split())
    assert f"the log then names {unnamed}." in catalog_entries[0]
    # A SKILL.md that is not UTF-8 is named with them, under the same reason.
    encoding = "that is not valid UTF-8, such as one saved as UTF-16 or as Windows-1252 with an accented letter"
    assert f"{encoding}, stops the catalog with the same reason and is named the same way" in " ".join(guide.split())
    assert f"{encoding}, stops the catalog with the same reason and is named the same way" in catalog_entries[0]
    assert "NVI" + "DIA" + "_INFERENCE_KEY" not in public_docs  # oss-boundary-anchor: docs-retired-credential


def test_public_docs_name_every_bundle_match_verdict() -> None:
    from skillevaluator.deduplication.plugin.llm_analyzer import VALID_VERDICTS

    reference = (REPO_ROOT / "docs" / "tier2-reference.mdx").read_text(encoding="utf-8")
    section = reference.split("### Bundle match names and severities", 1)[1].split("\n## ", 1)[0]

    # Every verdict the model may return, and the names a bundle match takes without one
    # (DISTINCT needs a `similarity-check --threshold` below 0.50).
    for name in (*sorted(VALID_VERDICTS), "DISTINCT", "MEMBER_OVERLAP", "NAME_COLLISION"):
        assert f"| `{name}` |" in section, name


def test_public_docs_show_external_nvidia_build_harness_paths_only() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    configuration = (REPO_ROOT / "docs" / "configuration.mdx").read_text(encoding="utf-8")
    tier3 = (REPO_ROOT / "docs" / "tier3-run-reference.mdx").read_text(encoding="utf-8")
    runtime = (REPO_ROOT / "docs" / "tier3-runtime.mdx").read_text(encoding="utf-8")
    public_docs = f"{readme}\n{configuration}\n{tier3}\n{runtime}"

    assert f"`{CHAT_DEFAULT_OPENAI}`" in public_docs
    assert "gpt-5.4-mini" in public_docs
    assert f"`{CHAT_DEFAULT_ANTHROPIC}`" in public_docs
    assert "nvidia/nemotron-3.5-lightning-30b-a3b" in public_docs
    assert "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b" in public_docs
    assert "Nemotron 3.5 Lightning" in public_docs
    assert "meta/llama-3.1-8b-instruct" in public_docs
    assert "--agent-model opencode=nvidia/nvidia/nemotron-3.5-lightning-30b-a3b" in public_docs
    assert "--agent-model codex=nvidia/nemotron-3.5-lightning-30b-a3b" in public_docs
    assert "--agent-model claude-code=nvidia/nemotron-3.5-lightning-30b-a3b" in public_docs
    assert "--agent-model opencode=nvidia/meta/llama-3.1-8b-instruct" in public_docs
    assert "skillevaluator tier3 evaluate ./my-skill --agents opencode --env-mode docker\n" in tier3
    assert "skillevaluator tier3 evaluate ./my-skill --agents codex --env-mode docker\n" in tier3
    assert "skillevaluator tier3 evaluate ./my-skill --agents claude-code --env-mode docker\n" in tier3
    assert "Explicit model overrides are preserved exactly" in public_docs
    assert "OpenCode renders it as" in public_docs
    assert "in-container (Docker and Kata) or local compatibility bridge" in public_docs
    assert "experimental Claude Code" in public_docs


def test_ci_installs_the_security_wheel_on_rhel8() -> None:
    workflow = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    rhel8_job = workflow.split("  rhel8-security-install:\n", 1)[1].split("\n  package:\n", 1)[0]

    assert "container: rockylinux/rockylinux:8.10" in rhel8_job
    assert 'getconf GNU_LIBC_VERSION)" = "glibc 2.28"' in rhel8_job
    assert "uv build --wheel --python 3.12 --no-sources" in rhel8_job
    assert '"${wheel}[security]"' in rhel8_job
    assert 'Version(version("pip-audit")) >= Version("2.10.0")' in rhel8_job
    assert ".rhel8-security-venv/bin/bandit --version" in rhel8_job
    assert ".rhel8-security-venv/bin/semgrep --version" not in rhel8_job


def test_fern_docs_use_the_verified_skills_basepath_and_launch_positioning() -> None:
    fern = (REPO_ROOT / "fern" / "docs.yml").read_text(encoding="utf-8")
    overview = (REPO_ROOT / "docs" / "index.mdx").read_text(encoding="utf-8")
    normalized_overview = " ".join(overview.split())

    positioning = (
        "SkillEvaluator is an open-source, multi-tier framework for evaluating AI agent artifacts, "
        "starting with agent skills: deterministic quality gates, semantic overlap detection, "
        "synthetic eval dataset generation, and live agent evaluation."
    )
    assert "url: nvidia-skillevaluator.docs.buildwithfern.com/skills/skillevaluator" in fern
    assert "custom-domain: docs.nvidia.com/skills/skillevaluator" in fern
    assert "docs.nvidia.com/skillevaluator" not in fern
    assert positioning in normalized_overview
    assert "https://github.com/NVIDIA/skills" in overview
    assert "https://github.com/NVIDIA/SkillSpector" in overview


def test_tier3_docs_explain_cost_controls_and_local_mode_tradeoffs() -> None:
    tier3 = (REPO_ROOT / "docs" / "tier3-run-reference.mdx").read_text(encoding="utf-8")
    normalized = " ".join(tier3.split())

    assert "eval cases \u00d7 agents \u00d7 attempts \u00d7 arms" in normalized
    assert "--skip-baseline" in tier3
    assert "cannot produce Skill Lift" in normalized
    assert "--n-concurrent" in tier3
    assert "--max-agents" in tier3
    assert "do not reduce the total planned trials" in tier3
    assert "--env-mode local" in tier3
    assert "does **not** automatically eliminate model charges" in tier3
    assert "weaker isolation than Docker" in tier3


def test_tier3_docs_name_the_supported_harbor_backend_version() -> None:
    tier3 = (REPO_ROOT / "docs" / "tier3-runtime.mdx").read_text(encoding="utf-8")
    normalized = " ".join(tier3.split())

    assert (
        f"The `tier3` extra installs Harbor {HARBOR_VERSION} when you install SkillEvaluator from GitHub main."
        in normalized
    )
    assert "The exact Harbor pin is deliberate" in normalized
    assert f"stable Harbor {HARBOR_VERSION} release" in normalized
    assert "litellm>=1.110.2,<1.111.0.dev0" in normalized
    assert "keeps Harbor out of static Tier 1 installs" in normalized
    assert "0.13.2" not in normalized
    assert "0.22.0" not in normalized


def test_tier3_docs_describe_the_current_nvidia_build_docker_handoff() -> None:
    sandboxes = (REPO_ROOT / "docs" / "agents-and-sandboxes.mdx").read_text(encoding="utf-8")
    normalized = " ".join(sandboxes.split())

    assert "host-only key file" not in normalized
    assert "trusted parent process over stdin" in normalized
    assert "short-lived, container-only stdin handoff" in normalized


def test_launch_docs_address_scanner_and_naming_ambiguities() -> None:
    quickstart = (REPO_ROOT / "docs" / "quickstart.mdx").read_text(encoding="utf-8")
    ci = (REPO_ROOT / "docs" / "ci-integration.mdx").read_text(encoding="utf-8")
    environment = (REPO_ROOT / "docs" / "environment-variables.mdx").read_text(encoding="utf-8")
    # Scanner installation lives in the installation guide, linked from the
    # optional full-static section, rather than blocking the first quality run.
    assert "Semgrep, SkillSpector, and Gitleaks" in quickstart
    assert "most often Gitleaks" not in ci
    assert "Semgrep, SkillSpector, and Gitleaks are all separate executables" in " ".join(ci.split())
    assert "`SKILL_EVAL_*` covers provider and model configuration" in " ".join(environment.split())
    assert "`SKILLEVALUATOR_*` covers product-level validation" in " ".join(environment.split())
    assert "are not interchangeable" in environment


SKILLSPECTOR_RELEASE = "v2.13.7"
# Tag commit of SKILLSPECTOR_RELEASE. The Tier 1 CI image installs this commit's
# source archive, so it must move together with the install instructions.
SKILLSPECTOR_RELEASE_COMMIT = "c323ad4c43e3c8f2de051572cc25b2711d11e648"


def test_skillspector_install_instructions_pin_one_release() -> None:
    from skillevaluator.utils.scanner_install import SKILLSPECTOR_VERSION

    assert f"v{SKILLSPECTOR_VERSION}" == SKILLSPECTOR_RELEASE

    sources = [
        REPO_ROOT / "README.md",
        *(REPO_ROOT / "docs").rglob("*.mdx"),
        *(REPO_ROOT / "src" / "skillevaluator").rglob("*.py"),
    ]
    install_specs = {
        spec
        for path in sources
        for spec in re.findall(
            r"git\+https://github\.com/NVIDIA/SkillSpector\.git[^\s`\"]*", path.read_text(encoding="utf-8")
        )
    }
    ci_locks = sorted((REPO_ROOT / "ci" / "requirements").glob("skillspector*.*"))
    archive_refs = {
        ref
        for path in ci_locks
        for ref in re.findall(
            r"github\.com/NVIDIA/SkillSpector/archive/([^\s/]+)\.tar\.gz", path.read_text(encoding="utf-8")
        )
    }
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    notice_rows = re.findall(
        r"^\| SkillSpector \| \[([^\]]+)\]\(https://github\.com/NVIDIA/SkillSpector/tree/([^)\s]+)\) \|",
        notices,
        flags=re.MULTILINE,
    )

    tag_spec = f"git+https://github.com/NVIDIA/SkillSpector.git@{SKILLSPECTOR_RELEASE}"
    commit_spec = f"git+https://github.com/NVIDIA/SkillSpector.git@{SKILLSPECTOR_RELEASE_COMMIT}"
    ci_recipe_specs = set(
        re.findall(
            r"git\+https://github\.com/NVIDIA/SkillSpector\.git[^\s`\"]*",
            (REPO_ROOT / "docs" / "ci-integration.mdx").read_text(encoding="utf-8"),
        )
    )
    # The copy-paste CI recipe pins the release commit so a moved tag cannot change what a job installs;
    # everything else pins the release tag. Both name the same release.
    assert ci_recipe_specs == {commit_spec}
    assert install_specs == {tag_spec, commit_spec}
    assert archive_refs == {SKILLSPECTOR_RELEASE_COMMIT}
    assert notice_rows == [(SKILLSPECTOR_RELEASE_COMMIT[:7], SKILLSPECTOR_RELEASE_COMMIT)]


def test_ci_sarif_merge_uses_uv_tool_python() -> None:
    ci = (REPO_ROOT / "docs" / "ci-integration.mdx").read_text(encoding="utf-8")

    assert 'skillevaluator_python="$(dirname "$(readlink -f "$(command -v skillevaluator)")")/python"' in ci
    assert "\"$skillevaluator_python\" - <<'PY'" in ci
    assert "python3 - <<'PY'" not in ci


def test_harbor_atif_and_agent_eval_alias_are_defined() -> None:
    harbor_url = "https://github.com/harbor-framework/harbor"
    harbor_pages = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "docs" / "agents-and-sandboxes.mdx",
        REPO_ROOT / "docs" / "cli-reference.mdx",
        REPO_ROOT / "docs" / "configuration.mdx",
        REPO_ROOT / "docs" / "custom-graders.mdx",
        REPO_ROOT / "docs" / "developer-guide.mdx",
        REPO_ROOT / "docs" / "environment-variables.mdx",
        REPO_ROOT / "docs" / "eval-datasets.mdx",
        REPO_ROOT / "docs" / "installation-options.mdx",
        REPO_ROOT / "docs" / "reports.mdx",
        REPO_ROOT / "docs" / "tier3-results.mdx",
    ]

    for path in harbor_pages:
        content = path.read_text(encoding="utf-8")
        assert f"[Harbor]({harbor_url})" in content, path
        assert "open-source agent evaluation framework" in " ".join(content.split()), path

    for name in ("custom-graders.mdx", "environment-variables.mdx"):
        content = (REPO_ROOT / "docs" / name).read_text(encoding="utf-8")
        assert "Agent Trajectory Interchange Format (ATIF)" in content

    for name in ("cli-reference.mdx", "tier3-runtime.mdx"):
        content = (REPO_ROOT / "docs" / name).read_text(encoding="utf-8")
        assert "--agent-eval" in content
        assert "--tier3" in content
        assert "alias" in content


def test_public_product_branding_uses_the_canonical_name() -> None:
    paths = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "CHANGELOG.md",
        REPO_ROOT / "CITATION.cff",
        REPO_ROOT / "CODE_OF_CONDUCT.md",
        REPO_ROOT / "SECURITY.md",
        REPO_ROOT / "SUPPORT.md",
        REPO_ROOT / "Dockerfile",
        REPO_ROOT / "sonar-project.properties",
        *(REPO_ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"),
        *(REPO_ROOT / "docs").rglob("*.mdx"),
        *(REPO_ROOT / "src" / "skillevaluator").rglob("*.py"),
        *(REPO_ROOT / "src" / "skillevaluator").rglob("*.j2"),
        *(REPO_ROOT / "src" / "skillevaluator").rglob("SKILL.md"),
    ]

    for path in paths:
        content = path.read_text(encoding="utf-8")
        assert "Skill Evaluator" not in content, path
        assert "Skillevaluator" not in content, path
