#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolve and verify GHCR release images."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import github_api
except ModuleNotFoundError:
    from ci import github_api

GHCR_REPOSITORY = re.compile(r"ghcr\.io/[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)+")
BLOB_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
IMAGE_MANIFEST_TYPES = (
    "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
)
METADATA_LIMIT = 4 * 1024 * 1024


class ReleaseImageError(RuntimeError):
    """A registry response cannot establish the release identity."""


def resolve_digest(image: str, revision: str, *, token: str = "", actor: str = "") -> str | None:
    if not GHCR_REPOSITORY.fullmatch(image):
        raise ReleaseImageError("Expected a lowercase GHCR repository")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ReleaseImageError("Expected a full source revision")
    repository = image.removeprefix("ghcr.io/")
    scope = urllib.parse.urlencode({"service": "ghcr.io", "scope": f"repository:{repository}:pull"})
    headers = {}
    if token:
        credentials = base64.b64encode(f"{actor}:{token}".encode()).decode()
        headers["Authorization"] = f"Basic {credentials}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"https://ghcr.io/token?{scope}", headers=headers), timeout=30
        ) as response:
            authorization = json.loads(response.read(65536)).get("token")
        if not isinstance(authorization, str) or not authorization:
            raise ReleaseImageError("Registry did not return a pull token")
        request = urllib.request.Request(
            f"https://ghcr.io/v2/{repository}/manifests/sha-{revision}",
            headers={
                "Authorization": f"Bearer {authorization}",
                "Accept": (
                    "application/vnd.oci.image.index.v1+json, "
                    "application/vnd.oci.image.manifest.v1+json, "
                    "application/vnd.docker.distribution.manifest.list.v2+json, "
                    "application/vnd.docker.distribution.manifest.v2+json"
                ),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                manifest = response.read(METADATA_LIMIT + 1)
                digest = response.headers.get("Docker-Content-Digest", "")
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            payload = json.loads(error.read(65536))
            codes = {entry.get("code") for entry in payload.get("errors", []) if isinstance(entry, dict)}
            if codes and codes <= {"MANIFEST_UNKNOWN", "NAME_UNKNOWN"}:
                return None
            raise ReleaseImageError("Registry 404 did not identify a missing manifest") from error
        if len(manifest) > METADATA_LIMIT or digest != "sha256:" + hashlib.sha256(manifest).hexdigest():
            raise ReleaseImageError("Registry manifest digest did not match its content")
        return f"{image}@{digest}"
    except urllib.error.HTTPError as error:
        raise ReleaseImageError(f"Registry lookup failed with HTTP {error.code}.") from error
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise ReleaseImageError("Registry lookup could not verify the image revision.") from error


class _RegistryRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        if (
            url.scheme != "https"
            or url.hostname not in {"ghcr.io", "pkg-containers.githubusercontent.com"}
            or url.port not in (None, 443)
            or url.username is not None
            or url.password is not None
        ):
            raise ReleaseImageError("GHCR redirected image metadata outside its HTTPS endpoints.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_public_digest(image: str, revision: str) -> None:
    """Check the exact public manifest and Linux amd64 image config without pulling layers."""
    repository, _, digest = image.partition("@")
    if not GHCR_REPOSITORY.fullmatch(repository) or not BLOB_DIGEST.fullmatch(digest):
        raise ReleaseImageError("Expected an immutable GHCR image digest.")
    if not github_api.COMMIT_SHA.fullmatch(revision):
        raise ReleaseImageError("Expected a full source revision.")
    repository = repository.removeprefix("ghcr.io/")
    scope = urllib.parse.urlencode({"service": "ghcr.io", "scope": f"repository:{repository}:pull"})
    opener = urllib.request.build_opener(_RegistryRedirect())

    def get(request, *, limit=METADATA_LIMIT, expected_digest=None):
        with opener.open(request, timeout=20) as response:
            raw = github_api.bounded_read(response, limit, ReleaseImageError, "GHCR metadata exceeds its size limit.")
        if expected_digest is not None and expected_digest != "sha256:" + hashlib.sha256(raw).hexdigest():
            raise ReleaseImageError("GHCR image metadata does not match its digest.")
        document = github_api.strict_json(raw, ReleaseImageError, "GHCR returned invalid image metadata.")
        if not isinstance(document, dict):
            raise ReleaseImageError("GHCR returned invalid image metadata.")
        return document

    def image_metadata(path, expected_digest, *, accept):
        request = urllib.request.Request(f"https://ghcr.io/v2/{repository}/{path}", headers={"Accept": accept})
        # Config blobs can redirect to GitHub's signed storage URL.
        request.add_unredirected_header("Authorization", f"Bearer {authorization}")
        return get(request, expected_digest=expected_digest)

    try:
        authorization = get(urllib.request.Request(f"https://ghcr.io/token?{scope}"), limit=65536).get("token")
        if not isinstance(authorization, str) or not authorization:
            raise ReleaseImageError("GHCR did not return an anonymous pull token.")
        manifest = image_metadata(f"manifests/{digest}", digest, accept=IMAGE_MANIFEST_TYPES)
        descriptor = manifest.get("config")
        config_digest = descriptor.get("digest") if isinstance(descriptor, dict) else None
        if (
            manifest.get("schemaVersion") != 2
            or not isinstance(config_digest, str)
            or not BLOB_DIGEST.fullmatch(config_digest)
        ):
            raise ReleaseImageError("GHCR did not return a single-platform image manifest with a config digest.")
        config = image_metadata(f"blobs/{config_digest}", config_digest, accept="application/octet-stream")
    except urllib.error.HTTPError as error:
        raise ReleaseImageError(f"Public GHCR lookup failed with HTTP {error.code}.") from error
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise ReleaseImageError("Public GHCR lookup could not verify the image metadata.") from error

    if (config.get("os"), config.get("architecture")) != ("linux", "amd64"):
        raise ReleaseImageError("The public image must support linux/amd64.")
    runtime = config.get("config")
    labels = runtime.get("Labels") if isinstance(runtime, dict) else None
    if not isinstance(labels, dict) or labels.get("org.opencontainers.image.revision") != revision:
        raise ReleaseImageError("The public image revision does not match the pinned tools SHA.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require", action="store_true")
    args = parser.parse_args()
    try:
        digest = resolve_digest(
            args.image, args.revision, token=os.environ.get("GHCR_TOKEN", ""), actor=os.environ.get("GITHUB_ACTOR", "")
        )
        if args.require and not digest:
            raise ReleaseImageError("The published revision tag was not found")
        with args.output.open("a") as output:
            output.write(f"exists={'true' if digest else 'false'}\nimage_digest={digest or ''}\n")
    except (ReleaseImageError, OSError) as error:
        sys.stderr.write(f"Release image verification failed: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
