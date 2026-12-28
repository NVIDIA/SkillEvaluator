# SPDX-License-Identifier: Apache-2.0
"""Keep provider-backed image verification outside the protected registry publisher."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).parents[2] / ".github/workflows"


@pytest.mark.parametrize("tier", [2, 3])
def test_image_verifies_pull_requests_without_registry_write(tier):
    workflow = yaml.load((WORKFLOWS / f"verify-tier{tier}-image.yml").read_text(), Loader=yaml.BaseLoader)
    assert workflow["permissions"] == {"contents": "read"}
    assert "ci/**" in workflow["on"]["pull_request"]["paths"]
    assert workflow["on"]["push"]["branches"] == ["main"]
    steps = workflow["jobs"]["verify"]["steps"]
    build = next(step for step in steps if "docker/build-push-action@" in step.get("uses", ""))
    assert build["with"]["file"] == f"ci/Dockerfile.tier{tier}"
    assert build["with"]["load"] == "true"
    assert "push" not in build["with"]
    assert "github.event_name != 'pull_request'" in build["with"]["cache-to"]
    assert any(f"ci/smoke_tier{tier}_image.py" in step.get("run", "") for step in steps)


@pytest.mark.parametrize("tier", [2, 3])
def test_release_publishes_only_a_smoked_reviewed_revision(tier):
    workflow = yaml.load((WORKFLOWS / f"release-tier{tier}-image.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_dispatch", "workflow_call"}
    call = workflow["on"]["workflow_call"]
    assert call["inputs"]["source_sha"] == {"type": "string", "required": "true"}
    assert call["outputs"]["image_digest"]["value"] == "${{ jobs.qualify.outputs.image_digest }}"
    publish = workflow["jobs"]["publish"]
    assert publish["environment"] == "release-image"
    assert "github.event_name == 'workflow_dispatch'" in publish["if"]
    for caller in ("release", f"release-tier{tier}-image"):
        assert (
            f"github.workflow_ref == 'NVIDIA/SkillEvaluator/.github/workflows/{caller}.yml@refs/heads/main'"
            in publish["if"]
        )
    assert "github.ref == 'refs/heads/main'" in publish["if"]
    assert "github.repository == 'NVIDIA/SkillEvaluator'" in publish["if"]
    assert publish["env"]["IMAGE"] == f"ghcr.io/nvidia/skillevaluator-tier{tier}"
    steps = [step.get("run", "") for step in publish["steps"]]
    ancestry = next(i for i, step in enumerate(steps) if "git rev-list --first-parent" in step)
    smoke = next(i for i, step in enumerate(steps) if f"ci/smoke_tier{tier}_image.py" in step)
    push = next(i for i, step in enumerate(steps) if "docker push" in step)
    assert ancestry < smoke < push
    assert "${{ github.run_id }}-${{ github.run_attempt }}" in publish["env"]["PUSH_TAG"]
    qualify = workflow["jobs"]["qualify"]
    assert qualify["needs"] == "publish"
    assert qualify["permissions"] == {"contents": "read"}
    assert any('docker pull "$IMAGE_DIGEST"' in step.get("run", "") for step in qualify["steps"])
    assert qualify["outputs"]["image_digest"] == "${{ steps.verified.outputs.image_digest }}"
    proof = next(step["run"] for step in qualify["steps"] if step.get("id") == "verified")
    assert proof.index("docker inspect") < proof.index(f"smoke_tier{tier}_image.py") < proof.index("$GITHUB_OUTPUT")


@pytest.mark.parametrize("tier", [2, 3])
def test_bundle_waits_for_both_public_images_and_propagates_exact_digests(tier):
    release = yaml.load((WORKFLOWS / "release.yml").read_text(), Loader=yaml.BaseLoader)["jobs"]
    workflow = yaml.load((WORKFLOWS / "release-tier1-image.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"][f"tier{tier}"]
    assert job["uses"] == f"./.github/workflows/release-tier{tier}-image.yml"
    assert job["with"] == {"source_sha": "${{ inputs.source_sha }}"}
    assert job["permissions"] == {"contents": "read", "packages": "write"}
    gate = workflow["jobs"]["onboarding"]
    assert set(gate["needs"]) == {"publish", "tier2", "tier3"} and "if" not in gate
    assert gate["env"][f"TIER{tier}_IMAGE"] == f"${{{{ needs.tier{tier}.outputs.image_digest }}}}"
    script = next(step["run"] for step in gate["steps"] if step.get("id") == "bundle")
    assert f'--tier{tier}-image "$TIER{tier}_IMAGE"' in script
    outputs = workflow["on"]["workflow_call"]["outputs"]
    assert outputs[f"tier{tier}_image"]["value"] == f"${{{{ jobs.tier{tier}.outputs.image_digest }}}}"
    for name, step_id in (("bundle-pr", "pin"), ("bundle-merge", "reviewed")):
        step = next(s for s in release[name]["steps"] if s.get("id") == step_id)
        assert step["env"][f"RELEASE_TIER{tier}_IMAGE"] == f"${{{{ needs.image.outputs.tier{tier}_image }}}}"
