# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001 -- standalone release helper.

"""Render Stable CI configurations from verified release and runtime pins."""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import subprocess
from pathlib import Path
from zipfile import BadZipFile, ZipFile

try:
    import github_api
    import release_image
except ModuleNotFoundError:
    from ci import github_api, release_image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "ci/templates/stable"
GITHUB_OUTPUT = ROOT / ".github/workflows"
GITLAB_INCLUDE = "stable-tier1.yml"
COMMENTS_WORKFLOW = "comment-skill-checks-stable.yml"
WORKFLOWS = ("skill-checks-stable.yml", "publish-skill-reports-stable.yml", COMMENTS_WORKFLOW)
ALL_TIER_PINS = "ci/stable-images.json"
ALL_TIER_WORKFLOW = "skill-checks-all-tiers-stable.yml"
ALL_TIER_INCLUDE = "stable-all-tiers.yml"
STABLE_PATHS = {
    **{name: f".github/workflows/{name}" for name in WORKFLOWS},
    GITLAB_INCLUDE: f"ci/gitlab/{GITLAB_INCLUDE}",
}
ALL_TIER_PATHS = {
    ALL_TIER_WORKFLOW: f".github/workflows/{ALL_TIER_WORKFLOW}",
    ALL_TIER_INCLUDE: f"ci/gitlab/{ALL_TIER_INCLUDE}",
}
RELEASE_HEADER = "# SkillEvaluator release: "
VERSION = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
OFFICIAL_IMAGE = re.compile(r"ghcr\.io/nvidia/skillevaluator-tier1@sha256:[a-f0-9]{64}")

# Local verification of the immutable bundle that predates nested stable
# comments. Promotion verifies the selected release's own templates.
ARCHIVED_COMMENTERS = {
    "1.3.0": (
        "bbd32be11fc77243fe342e65031ecf6b54101fbf4c0b96b42a06bc9b9304dbe4",
        "b824b7a3e91c776f603dbd245658c54aa35991ab2e2c5e93d495ddfcd7e16c94",
    ),
}


def parse_all_tier_pins(raw: bytes) -> dict[str, str]:
    pins = github_api.strict_json(raw, message="The all-tier Stable pins must be valid JSON.")
    if (
        not isinstance(pins, dict)
        or pins.keys() != {"tools_ref", "tier2_image", "tier3_image"}
        or any(not isinstance(value, str) for value in pins.values())
        or not github_api.COMMIT_SHA.fullmatch(pins["tools_ref"])
        or any(
            not re.fullmatch(
                rf"ghcr\.io/nvidia/skillevaluator-tier{tier}@sha256:[a-f0-9]{{64}}", pins[f"tier{tier}_image"]
            )
            for tier in (2, 3)
        )
    ):
        raise ValueError("The all-tier Stable pins require a full tools SHA and official Tier 2 and Tier 3 digests.")
    return pins


def read_all_tier_pins(path: Path | None, templates: Path) -> bytes | None:
    template_files = tuple(templates / name for name in ALL_TIER_PATHS)
    if (path is None or not path.exists()) and not any(file.exists() for file in template_files):
        return None
    if path is None or not path.is_file() or not all(file.is_file() for file in template_files):
        raise ValueError("The all-tier Stable pins and both templates are required together.")
    return path.read_bytes()


def check_release_images(manifest: dict, pins: dict[str, str]) -> None:
    """Require the three published image identities to share one reviewed revision."""
    if pins["tools_ref"] != manifest["image_source_commit"] or any(
        pins[key] != manifest.get(key) for key in ("tier2_image", "tier3_image")
    ):
        raise ValueError("Rebuild all three CI images and include their verified pins in the release.")


def verify_all_tier_images(pins: dict[str, str]) -> None:
    for tier in (2, 3):
        try:
            release_image.verify_public_digest(pins[f"tier{tier}_image"], pins["tools_ref"])
        except release_image.ReleaseImageError as exc:
            raise ValueError(f"Tier {tier} Stable image verification failed. {exc}") from exc


def render(
    bundle: Path,
    *,
    templates: Path = TEMPLATES,
    include_gitlab: bool = True,
    include_comments: bool = True,
    all_tier_pins: bytes | None = None,
) -> dict[str, str]:
    if not VERSION.fullmatch(bundle.name):
        raise ValueError("A stable channel bundle must have a numeric major.minor.patch version.")
    release = github_api.strict_json((bundle / "release.json").read_bytes())
    receipt = github_api.strict_json((bundle / "verification-receipt.json").read_bytes())
    if not isinstance(release, dict) or release.get("repository") != "NVIDIA/SkillEvaluator":
        raise ValueError("An official NVIDIA/SkillEvaluator bundle is required.")
    for key in ("workflow_ref", "publisher_ref"):
        if not github_api.COMMIT_SHA.fullmatch(str(release.get(key))):
            raise ValueError(f"The release {key} must be a full commit SHA.")
    image = release.get("image")
    if not isinstance(image, str) or not OFFICIAL_IMAGE.fullmatch(image):
        raise ValueError("The release image must use the official Tier 1 GHCR repository and an immutable digest.")
    # The image can come from an earlier verified release when only workflows change.
    if (
        not isinstance(receipt, dict)
        or receipt.get("all_verified") is not True
        or receipt.get("public_manifest_matches_smoke_tested_image") is not True
        or receipt.get("anonymous_pull_verified") is not True
        or receipt.get("image") != image
        or not github_api.COMMIT_SHA.fullmatch(str(receipt.get("source_revision")))
    ):
        raise ValueError("The image must match the release's public verification receipt.")

    names = tuple(name for name in WORKFLOWS if include_comments or name != COMMENTS_WORKFLOW)
    if include_gitlab:
        names = (*names, GITLAB_INCLUDE)
    substitutions = {
        "RELEASE_TAG": f"v{bundle.name}",
        "RELEASE_WORKFLOW_SHA": release["workflow_ref"],
        "RELEASE_PUBLISHER_SHA": release["publisher_ref"],
        "RELEASE_IMAGE": image,
    }
    if all_tier_pins is not None:
        pins = parse_all_tier_pins(all_tier_pins)
        names = (*names, *ALL_TIER_PATHS)
        substitutions.update(
            ALL_TIERS_TOOLS_SHA=pins["tools_ref"],
            RELEASE_TIER2_IMAGE=pins["tier2_image"],
            RELEASE_TIER3_IMAGE=pins["tier3_image"],
        )
    placeholders = re.compile("|".join(substitutions))
    return {
        name: placeholders.sub(lambda match: substitutions[match[0]], (templates / name).read_text(encoding="utf-8"))
        for name in names
    }


def verify_publication(
    bundle: Path,
    manifest_path: Path,
    release_commit: str,
    digest: str,
    size: int,
    zip_digest: str,
    zip_size: int,
    *,
    include_gitlab: bool = False,
    include_comments: bool = False,
    all_tier_pins: bytes | None = None,
) -> None:
    """Tie the verified CI bundle and its runtime refs to the immutable GitHub release."""
    raw = manifest_path.read_bytes()
    if len(raw) != size or f"sha256:{hashlib.sha256(raw).hexdigest()}" != digest:
        raise ValueError("The published artifact manifest does not match its GitHub size and digest.")
    manifest = github_api.strict_json(raw)
    release = github_api.strict_json((bundle / "release.json").read_bytes())
    receipt = github_api.strict_json((bundle / "verification-receipt.json").read_bytes())
    if not github_api.COMMIT_SHA.fullmatch(release_commit):
        raise ValueError("The published release must resolve to a full commit SHA.")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.PIPE).strip()

    if not isinstance(manifest, dict) or any(
        manifest.get(key) != value
        for key, value in {
            "version": bundle.name,
            "source_commit": release_commit,
            "source_tree": git("rev-parse", f"{release_commit}^{{tree}}"),
            "image_source_commit": receipt["source_revision"],
            "image": release["image"],
        }.items()
    ):
        raise ValueError("The published artifact manifest does not match the tagged CI release.")
    filename = f"skillevaluator-ci-{bundle.name}.zip"
    archive = (bundle / filename).read_bytes()
    checksum = hashlib.sha256(archive).hexdigest()
    if len(archive) != zip_size or f"sha256:{checksum}" != zip_digest:
        raise ValueError("The checked-in CI archive does not match the published GitHub asset.")
    if manifest.get("ci_bundle") != {"filename": filename, "size": zip_size, "sha256": checksum}:
        raise ValueError("The published artifact manifest does not match the checked-in CI archive.")
    with ZipFile(io.BytesIO(archive)) as zip_file:
        names = zip_file.namelist()
        for name in ("release.json", "verification-receipt.json"):
            expected = (bundle / name).read_bytes()
            if (
                names.count(name) != 1
                or zip_file.getinfo(name).file_size != len(expected)
                or zip_file.read(name) != expected
            ):
                raise ValueError(f"The published CI archive's {name} differs from the tagged CI bundle.")

    sources = [
        (release["workflow_ref"], ".github/workflows/evaluate-skills.yml"),
        (release["publisher_ref"], ".github/workflows/publish-skill-reports.yml"),
        (receipt["source_revision"], "ci/Dockerfile.tier1"),
    ]
    if include_gitlab:
        sources.append((release["workflow_ref"], "ci/gitlab/skill-evaluation.yml"))
    if include_comments:
        sources.append((release["publisher_ref"], ".github/workflows/comment-skill-checks.yml"))
    pins = None
    if all_tier_pins is not None:
        committed_pins = subprocess.check_output(
            ["git", "cat-file", "blob", f"{release_commit}:{ALL_TIER_PINS}"], cwd=ROOT, stderr=subprocess.PIPE
        )
        if all_tier_pins != committed_pins:
            raise ValueError("The all-tier Stable pins differ from the tagged release.")
        pins = parse_all_tier_pins(all_tier_pins)
        tools_ref = pins["tools_ref"]
        sources.extend(
            (
                (release["workflow_ref"], ".github/workflows/evaluate-all-tiers.yml"),
                (release["workflow_ref"], "ci/gitlab/all-tiers.yml"),
                (tools_ref, "ci/Dockerfile.tier2"),
                (tools_ref, "ci/Dockerfile.tier3"),
                (tools_ref, "ci/run_tier2_image.py"),
                (tools_ref, "ci/install_tier3_image.py"),
            )
        )
    # Older immutable releases have no Tier 2/3 identities in either document.
    if "all_tier_pins" in receipt or "tier2_image" in manifest or "tier3_image" in manifest:
        if pins is None or pins != receipt.get("all_tier_pins"):
            raise ValueError("The Stable image pins differ from the published verification receipt.")
        check_release_images(manifest, pins)
    for ref, path in sources:
        try:
            git("merge-base", "--is-ancestor", ref, release_commit)
            git("cat-file", "-e", f"{ref}:{path}")
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"The published release does not contain its pinned source for {path}.") from exc
    if pins is not None:
        verify_all_tier_images(pins)


# The one CI-only backport for the immutable v1.5.0 release. The existing
# Stable tag may be rechecked, never moved, through this exception.
V150_REFRESH = (
    "29deb79c358789b415f474922db81139fb5b1f3e",  # Published release
    "a810cec6e0b21c2fd91c311afd2320fc1db0624c",  # Stable backport
    "83cb4549211a4397b3bef6a5fbc0c1710ffc95dc",  # Reviewed change on main (#1144)
)


def verify_existing_refresh(bundle: Path, templates: Path, release: str, current: str, main: str) -> None:
    """Verify an already promoted CI refresh after checking the original release."""
    original, refresh, reviewed = V150_REFRESH
    if bundle.name != "1.5.0" or release != original or current != refresh or not github_api.COMMIT_SHA.fullmatch(main):
        raise ValueError(f"The existing stable tag for v{bundle.name} points to a different commit.")

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.PIPE)

    git("merge-base", "--is-ancestor", reviewed, main)
    if git("rev-list", "--parents", "-1", current).decode().split() != [current, release]:
        raise ValueError("The Stable refresh must be a direct child of v1.5.0.")
    paths = {ALL_TIER_PINS, *ALL_TIER_PATHS.values()}
    changes = git("diff", "--name-only", "--no-renames", "-z", release, current).decode().split("\0")
    if set(changes[:-1]) != paths:
        raise ValueError("The Stable refresh must change only the three reviewed files.")
    git("diff", "--exit-code", reviewed, current, "--", *sorted(paths))
    raw = git("cat-file", "blob", f"{current}:{ALL_TIER_PINS}")
    pins = parse_all_tier_pins(raw)
    if pins["tools_ref"] != release:
        raise ValueError("The refresh must run the published v1.5.0 source.")
    rendered = render(bundle, templates=templates, all_tier_pins=raw)
    for name, path in ALL_TIER_PATHS.items():
        if git("cat-file", "blob", f"{current}:{path}") != rendered[name].encode():
            raise ValueError(f"{path} differs from the v1.5.0 templates rendered with the reviewed pins.")
    verify_all_tier_images(pins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Versioned CI bundle directory")
    parser.add_argument("--output", type=Path, default=GITHUB_OUTPUT, help="GitHub workflow output directory")
    parser.add_argument("--templates", type=Path, default=TEMPLATES, help="Directory containing stable templates")
    parser.add_argument(
        "--gitlab-output", type=Path, help="GitLab include path (defaults to ci/gitlab or the custom output directory)"
    )
    parser.add_argument("--all-tier-pins", type=Path, help="Read all-tier pins from this immutable checkout copy")
    parser.add_argument("--check", action="store_true", help="Verify the outputs without changing any files")
    parser.add_argument(
        "--publication", nargs=6, metavar=("MANIFEST", "COMMIT", "DIGEST", "SIZE", "ZIP_DIGEST", "ZIP_SIZE")
    )
    parser.add_argument("--existing-refresh", nargs=2, metavar=("STABLE", "MAIN"))
    args = parser.parse_args()
    if args.existing_refresh and not (args.check and args.publication):
        parser.error("--existing-refresh requires --check and --publication")
    gitlab_dir = ROOT / "ci/gitlab" if args.output == GITHUB_OUTPUT else args.output
    gitlab_output = args.gitlab_output or gitlab_dir / GITLAB_INCLUDE
    all_tier_gitlab_output = gitlab_output.with_name(ALL_TIER_INCLUDE)
    # A historical release can omit an entry point it predates. A partially
    # present entry point is invalid, and new bundles must include both files.
    historical = args.check and args.publication is not None
    gitlab_files = ((args.templates / GITLAB_INCLUDE).is_file(), gitlab_output.is_file())
    comment_files = (
        (args.templates / COMMENTS_WORKFLOW).is_file(),
        (args.output / COMMENTS_WORKFLOW).is_file(),
    )
    include_gitlab = not historical or any(gitlab_files)
    include_comments = not historical or any(comment_files)
    try:
        # Promotion reads only files extracted from the tag, including when the
        # historical tag has no pins and the local checkout already has them.
        pins_path = args.all_tier_pins
        if pins_path is not None and not pins_path.is_file():
            raise ValueError("The supplied all-tier Stable pins file is missing.")
        if pins_path is None and not historical:
            pins_path = ROOT / ALL_TIER_PINS
        all_tier_data = read_all_tier_pins(pins_path, args.templates)
        if args.check:
            all_tier_outputs = (args.output / ALL_TIER_WORKFLOW, all_tier_gitlab_output)
            if all_tier_data is None and any(path.exists() for path in all_tier_outputs):
                raise ValueError("The all-tier Stable pins and templates are required for the generated files.")
            if all_tier_data is not None and not all(path.is_file() for path in all_tier_outputs):
                raise ValueError("Both generated all-tier Stable files are required.")
        if args.check and include_gitlab and not all(gitlab_files):
            raise ValueError("The GitLab stable template and generated include are both required.")
        if args.check and include_comments and not all(comment_files):
            raise ValueError("The stable comments template and generated workflow are both required.")
        workflows = render(
            args.bundle,
            templates=args.templates,
            include_gitlab=include_gitlab,
            include_comments=include_comments,
            all_tier_pins=all_tier_data,
        )
        if args.publication:
            manifest, commit, digest, size, zip_digest, zip_size = args.publication
            verify_publication(
                args.bundle,
                Path(manifest),
                commit,
                digest,
                int(size),
                zip_digest,
                int(zip_size),
                include_gitlab=include_gitlab,
                include_comments=include_comments,
                all_tier_pins=all_tier_data,
            )
            if args.existing_refresh:
                verify_existing_refresh(args.bundle, args.templates, commit, *args.existing_refresh)
        archived = ARCHIVED_COMMENTERS.get(args.bundle.name)
        archived_commenter = None
        if (
            args.check
            and not historical
            and args.templates.resolve() == TEMPLATES
            and archived is not None
            and hashlib.sha256((args.bundle / "release.json").read_bytes()).hexdigest() == archived[0]
        ):
            archived_commenter = archived[1]
        for name, content in workflows.items():
            target = {
                GITLAB_INCLUDE: gitlab_output,
                ALL_TIER_INCLUDE: all_tier_gitlab_output,
            }.get(name, args.output / name)
            expected = content.encode("utf-8")
            if not args.check:
                target.write_bytes(expected)
                continue
            actual = target.read_bytes()
            if name == COMMENTS_WORKFLOW and archived_commenter is not None:
                matches = hashlib.sha256(actual).hexdigest() == archived_commenter
            else:
                matches = actual == expected
            if not matches:
                raise ValueError(f"{name} differs from the verified release bundle.")
    except (OSError, ValueError, BadZipFile, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
