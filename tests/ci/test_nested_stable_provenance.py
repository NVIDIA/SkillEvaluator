# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from test_publish_reports import (
    SECOND_WRAPPER,
    TAG_WRAPPER,
    WRAPPER,
    DelegatedAPI,
    approve_delegation,
    publisher,
    trusted_workflow_pins,  # noqa: F401 -- shared signed-receipt fixture
)


class NestedStableAPI(DelegatedAPI):
    stable_path = ".github/workflows/skill-checks-stable.yml"
    stable_ref = f"NVIDIA/SkillEvaluator/{stable_path}@stable"
    stable_sha = "f" * 40

    def __init__(self, *, delegate, stable_leaf_sha):
        super().__init__(delegate=delegate, event="pull_request")
        self.record["referenced_workflows"].insert(
            1, {"path": self.stable_ref, "ref": "refs/tags/stable", "sha": self.stable_sha}
        )
        stable_leaf = self.leaf.rsplit("@", 1)[0] + "@" + stable_leaf_sha
        self.stable_contents = f"jobs:\n  tier1:\n    uses: {stable_leaf}\n".encode()

    def read_stable_scan(self, sha):
        assert sha == self.stable_sha
        self.paths.append(sha)
        return self.stable_contents


@pytest.mark.parametrize("delegate", [TAG_WRAPPER, WRAPPER])
def test_delegated_component_can_follow_the_historical_stable_scan(monkeypatch, delegate):
    api = NestedStableAPI(delegate=delegate, stable_leaf_sha="d" * 40)
    monkeypatch.setattr(publisher, "_read_public_stable_scan", api.read_stable_scan)
    approve_delegation(monkeypatch, api)
    monkeypatch.setenv("TRUSTED_WRAPPER_WORKFLOWS", f"{delegate},{api.stable_ref}")
    monkeypatch.delenv("TRUSTED_EVALUATOR_SHA")

    provenance = publisher._validate_workflow_provenance(api, "owner/consumer", api.record)

    assert provenance["evaluator_sha"] == "d" * 40
    assert provenance["wrapper_workflows"] == sorted([delegate, api.stable_ref])
    assert api.stable_sha in api.paths


@pytest.mark.parametrize("failure", ["wrong_stable_leaf", "unapproved_stable", "stable_branch", "extra_wrapper"])
def test_delegated_component_rejects_unverified_stable_scan(monkeypatch, failure):
    api = NestedStableAPI(delegate=TAG_WRAPPER, stable_leaf_sha=("a" if failure == "wrong_stable_leaf" else "d") * 40)
    monkeypatch.setattr(publisher, "_read_public_stable_scan", api.read_stable_scan)
    approve_delegation(monkeypatch, api)
    trusted = [api.delegate]
    if failure != "unapproved_stable":
        trusted.append(api.stable_ref)
    if failure == "stable_branch":
        api.record["referenced_workflows"][1]["ref"] = "refs/heads/stable"
    if failure == "extra_wrapper":
        trusted.append(SECOND_WRAPPER)
        api.record["referenced_workflows"].append({"path": SECOND_WRAPPER, "sha": "a" * 40})
    monkeypatch.setenv("TRUSTED_WRAPPER_WORKFLOWS", ",".join(trusted))
    monkeypatch.delenv("TRUSTED_EVALUATOR_SHA")
    message = "does not pin" if failure == "wrong_stable_leaf" else None
    with pytest.raises(publisher.PublicationError, match=message):
        publisher._validate_workflow_provenance(api, "owner/consumer", api.record)
