# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for skillevaluator.utils module."""

import errno
import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath
from unittest.mock import Mock, patch

import pytest

from skillevaluator._ci_onboarding_git import repository_root
from skillevaluator.tier3.grader_validation import _verifier_git_provenance
from skillevaluator.tier3.results_location import git_root_for
from skillevaluator.utils import find_skills_in_directory, get_skill_name_from_path
from skillevaluator.utils.helpers import (
    _ssh_to_https,
    resolve_git_remote_url,
    resolve_git_root,
)
from skillevaluator.utils.path_security import find_git_repo_root


class TestFindSkillsInDirectory:
    """Tests for find_skills_in_directory function."""

    def test_find_skill_from_skill_md_file_names(self, tmp_path: Path):
        """Both accepted skill manifest casings resolve to their parent skill dir."""
        for filename, dirname in (("SKILL.md", "upper-skill-md"), ("skill.md", "lower-skill-md")):
            skill_dir = tmp_path / dirname
            skill_dir.mkdir()
            skill_md = skill_dir / filename
            skill_md.write_text("---\nname: my-skill\n---\n")

            result = find_skills_in_directory(skill_md)
            assert len(result) == 1, filename
            assert result[0] == skill_dir, filename

    def test_find_no_skills_from_non_skill_file(self, tmp_path: Path):
        """Test that non-SKILL.md files return empty list."""
        other_file = tmp_path / "README.md"
        other_file.write_text("# README")

        result = find_skills_in_directory(other_file)
        assert len(result) == 0

    def test_find_skills_in_directory_recursive(self, tmp_path: Path):
        """Test finding multiple skills recursively."""
        # Create nested skill structure
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        skill1 = skills_dir / "skill-one"
        skill1.mkdir()
        (skill1 / "SKILL.md").write_text("---\nname: skill-one\n---\n")

        skill2 = skills_dir / "skill-two"
        skill2.mkdir()
        (skill2 / "SKILL.md").write_text("---\nname: skill-two\n---\n")

        result = find_skills_in_directory(skills_dir)
        assert len(result) == 2
        assert skill1 in result
        assert skill2 in result

    def test_find_skills_mixed_case(self, tmp_path: Path):
        """Test finding skills with both SKILL.md and skill.md."""
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        skill1 = skills_dir / "skill-upper"
        skill1.mkdir()
        (skill1 / "SKILL.md").write_text("---\nname: skill-upper\n---\n")

        skill2 = skills_dir / "skill-lower"
        skill2.mkdir()
        (skill2 / "skill.md").write_text("---\nname: skill-lower\n---\n")

        result = find_skills_in_directory(skills_dir)
        assert len(result) == 2

    def test_find_no_skills_in_empty_directory(self, tmp_path: Path):
        """Test that empty directory returns empty list."""
        result = find_skills_in_directory(tmp_path)
        assert len(result) == 0


class TestGetSkillNameFromPath:
    """Tests for get_skill_name_from_path function."""

    def test_get_name_from_supported_path_shapes(self, tmp_path: Path):
        """Directories, manifest files, and nested dirs all use the skill directory name."""
        skill_dir = tmp_path / "my-awesome-skill"
        skill_dir.mkdir()

        file_skill_dir = tmp_path / "my-skill"
        file_skill_dir.mkdir()
        skill_md = file_skill_dir / "SKILL.md"
        skill_md.write_text("content")

        nested_dir = tmp_path / "team-skills" / "my-team" / "deep-skill"
        nested_dir.mkdir(parents=True)

        cases = [
            (skill_dir, "my-awesome-skill"),
            (skill_md, "my-skill"),
            (nested_dir, "deep-skill"),
        ]
        for path, expected in cases:
            assert get_skill_name_from_path(path) == expected, path


class TestSshToHttps:
    """Tests for _ssh_to_https credential stripping and URL conversion."""

    def test_url_conversion(self):
        cases = [
            # HTTPS with CI token credentials
            (
                "https://github-actions:example-token@github.com/example/project.git",
                "https://github.com/example/project",
            ),
            # HTTPS with generic user:password credentials
            (
                "https://user:password@github.com/group/repo.git",
                "https://github.com/group/repo",
            ),
            # HTTPS with token-only credential (oauth2)
            (
                "https://oauth2:some-token-value@github.com/org/project",
                "https://github.com/org/project",
            ),
            # HTTPS with credentials and a port keeps the port
            (
                "https://gitlab-ci-token:example-token@gitlab.example.com:8443/group/repo.git",
                "https://gitlab.example.com:8443/group/repo",
            ),
            # Plain HTTPS without credentials (unchanged)
            (
                "https://github.com/example/project.git",
                "https://github.com/example/project",
            ),
            (
                "https://github.com/example/project",
                "https://github.com/example/project",
            ),
            # SSH URL (existing behaviour, no credentials to strip)
            (
                "ssh://git@github.com/example/project.git",
                "https://github.com/example/project",
            ),
            # Git accepts an empty SSH port. Both forms link to the same web path.
            ("ssh://git@host:/group/repo.git", "https://host/group/repo"),
            ("ssh://git@host:2222/group/repo.git", "https://host/group/repo"),
            ("ssh://git@host:bad/group/repo.git", None),
            ("me@box/dir:x", None),
            # git@ shorthand
            (
                "git@github.com:example/project.git",
                "https://github.com/example/project",
            ),
            # Unsupported scheme returns None
            ("ftp://host/path", None),
        ]
        for remote_url, expected in cases:
            assert _ssh_to_https(remote_url) == expected, remote_url

    _SCOPED = "https://github.com/org/@scope/repo"
    _WITH_AUTH = "https://gh:tok@github.com/org/@scope/repo.git"
    _PKG = "gitlab.example.com/team/@pkg/repo"
    _PORT = "gitlab.example.com:8443/team/@pkg/repo"
    _PROJECT = "https://github.com/org/repo"
    _GITLAB = "https://gitlab.example.org/team/repo"

    @pytest.mark.parametrize(
        ("remote_url", "expected"),
        [
            (f"{_SCOPED}.git", _SCOPED),
            (f"{_SCOPED}/", _SCOPED),
            ("https://github.com/@org/team/@repo.git", "https://github.com/@org/team/@repo"),
            (_WITH_AUTH, _SCOPED),
            ("https://u:p@ss@github.com/org/@scope/repo.git", _SCOPED),
            (f"https://u:pass@{_PORT}.git", f"https://{_PORT}"),
            ("https://[::1]/org/@scope/repo.git", "https://[::1]/org/@scope/repo"),
            ("https://u:p@ss@[2001:db8::1]:8443/org/@scope/repo.git", "https://[2001:db8::1]:8443/org/@scope/repo"),
            (f"{_PROJECT}?owner=a@b.com", f"{_PROJECT}?owner=a@b.com"),
            (f"{_PROJECT}#release@1.0", f"{_PROJECT}#release@1.0"),
            ("https://u:sec@github.com/org/repo?owner=a@b.com#v1@2", f"{_PROJECT}?owner=a@b.com#v1@2"),
            ("https://@github.com/org/@scope/repo.git", _SCOPED),
            ("HTTPS://github.com/org/@scope/repo.git", _SCOPED),
            ("Https://tok@github.com/org/@scope/repo.git", _SCOPED),
            ("  https://github.com/org/@scope/repo.git  ", _SCOPED),
            ("https://deploy:1234/cdEF@git.example.com/team/skills.git", None),
            ("https://tok/en@host/team/skills.git", None),
            ("https://deploy:1234?ab@host/team/skills.git", None),
            ("https://proxy.example/https://user:example@git.example.com/org/repo.git", None),
            ("https://proxy.example/repo?url=https://user:example@git.example.com/org/repo.git", None),
            ("https://git:1234/team/repo.git", "https://git:1234/team/repo"),
            ("https://host.example:bad/team@mirror/project", None),
            ("https://host.example:bad?owner=dev@mirror", None),
            ("https://host.example:bad#tag@mirror", None),
            ("https://host.example:65536/project", None),
            ("https://host.example:/project", None),
            ("https://host.example/a b", None),
            ("https://host.example/a\nb", None),
            ("https://host.example/repo?x=a\nb", None),
            ("https://host.example/repo.git?ref=dev", "https://host.example/repo?ref=dev"),
            ("https://host.example/repo#tag.git", "https://host.example/repo#tag.git"),
            ("https://[::1]:8443/org/repo.git", "https://[::1]:8443/org/repo"),
            ("https://", None),
            ("https://@", None),
            ("https:///org/repo.git", None),
            ("https://?ref=main", None),
            ("https://#frag", None),
            ("https://user@", None),
            ("https://user@/", None),
            ("https://user@/org/repo.git", None),
            ("https://user@?ref=main", None),
            ("https://user@#frag", None),
            ("https://user@@", None),
            ("HTTPS://user:pass@/org/repo.git", None),
            ("ssh://git@github.com/org/@scope/repo.git", _SCOPED),
            ("ssh://git@github.com:2222/org/@scope/repo.git", _SCOPED),
            ("git@github.com:org/@scope/repo.git", _SCOPED),
            ("https://github.com:443/org/repo.git", "https://github.com:443/org/repo"),
            ("https://github.com/", "https://github.com"),
            ("http://github.com/org/repo.git", None),
            ("git://github.com/org/repo.git", None),
            ("", None),
        ],
    )
    def test_remote_url_components(self, remote_url, expected):
        assert _ssh_to_https(remote_url) == expected

    @pytest.mark.parametrize(
        ("remote_url", "subdir", "expected"),
        [
            (f"{_SCOPED}.git", None, _SCOPED),
            (f"{_SCOPED}.git", "skills/helper", f"{_SCOPED}/tree/master/skills/helper"),
            (_WITH_AUTH, "skills/@scoped/helper", f"{_SCOPED}/tree/master/skills/%40scoped/helper"),
            ("HTTPS://github.com/org/@scope/repo.git", "skills/helper", f"{_SCOPED}/tree/master/skills/helper"),
            (f"https://tok@{_PKG}.git", "skills/helper", f"https://{_PKG}/-/tree/master/skills/helper"),
            ("https://deploy:1234/cdEF@git.example.com/team/skills.git", "skills/helper", None),
            ("https://proxy.example/repo#https://user:example@git.example.com/org/repo.git", "skills/helper", None),
            ("https://host.example:bad/team@mirror/project", "skills/helper", None),
            ("https://host.example:bad?owner=dev@mirror", "skills/helper", None),
            ("https://host.example:bad#tag@mirror", "skills/helper", None),
            ("https://host.example/a\nb", "skills/helper", None),
            ("https://host.example/repo?x=a\nb", "skills/helper", None),
            ("https://user@/org/repo.git", None, None),
            (_PROJECT, "my skill", f"{_PROJECT}/tree/master/my%20skill"),
            (f"{_PROJECT}?owner=docs", "my skill", f"{_PROJECT}/tree/master/my%20skill?owner=docs"),
            (f"{_PROJECT}#notes", "my skill", f"{_PROJECT}/tree/master/my%20skill#notes"),
            (f"{_PROJECT}.git?q=a@b#v@2", "dir", f"{_PROJECT}/tree/master/dir?q=a@b#v@2"),
            (f"{_GITLAB}.git/?v=1#docs", "a/b", f"{_GITLAB}/-/tree/master/a/b?v=1#docs"),
            (f"{_PROJECT}.git?view=a.git", "", f"{_PROJECT}?view=a.git"),
            (f"{_PROJECT}.git#page/", "", f"{_PROJECT}#page/"),
        ],
    )
    def test_report_link_preserves_remote_components(self, tmp_path, remote_url, subdir, expected):
        repo_dir = tmp_path / "repo"
        _init_git_repo(repo_dir, remote_url)
        target = repo_dir / subdir if subdir else repo_dir
        target.mkdir(parents=True, exist_ok=True)
        with patch.dict("os.environ", _clean_ci_env(GITHUB_REF_NAME="master"), clear=True):
            assert resolve_git_remote_url(target) == expected


class TestMakeTimestampedBasename:
    """Tests for ``make_timestamped_basename`` filename construction."""


_CI_ENV_KEYS = ("GITHUB_REF_NAME", "GITHUB_SHA", "GITHUB_REPOSITORY")


def _clean_ci_env(**overrides: str) -> dict[str, str]:
    """Build an os.environ patch that clears CI vars except the given overrides."""
    import os

    env = {k: os.environ[k] for k in os.environ if k not in _CI_ENV_KEYS}
    env.update(overrides)
    return env


def _init_git_repo(path: Path, remote_url: str) -> str:
    """Create a repository with one commit and return its HEAD revision."""
    path.mkdir()
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test User"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True)
    (path / "README.md").write_text("test repository\n")
    subprocess.run(["git", "-C", str(path), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "Initial commit"], check=True)
    subprocess.run(["git", "-C", str(path), "remote", "add", "origin", remote_url], check=True)
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


_REAL_CHECK_OUTPUT = subprocess.check_output


def _cp1252_locale_check_output(*args, **kwargs):
    """Run the real command, decoding text output as a Windows cp1252 locale would."""
    if kwargs.get("text") and kwargs.get("encoding") is None:
        kwargs["encoding"] = "cp1252"
    return _REAL_CHECK_OUTPUT(*args, **kwargs)


_REAL_RUN = subprocess.run


def _cp1252_locale_run(*args, **kwargs):
    """Run the real command, decoding text output as a Windows cp1252 locale would."""
    if kwargs.get("text") and kwargs.get("encoding") is None:
        kwargs["encoding"] = "cp1252"
    return _REAL_RUN(*args, **kwargs)


def _fake_git_output(outputs: dict[str, bytes]):
    """Return a check_output stand-in that emits raw git bytes decoded like a cp1252 locale."""

    def fake(cmd, **kwargs):
        raw = outputs[" ".join(cmd[1:])]
        if not kwargs.get("text"):
            return raw
        return raw.decode(kwargs.get("encoding") or "cp1252", kwargs.get("errors") or "strict")

    return fake


class TestResolveGitRoot:
    """Tests for lightweight repository-root discovery used by base reports."""

    def test_resolves_nested_directory_and_file(self, tmp_path: Path) -> None:
        repo_root = tmp_path / "repo"
        _init_git_repo(repo_root, "git@github.com:example/project.git")
        nested = repo_root / "skills" / "demo"
        nested.mkdir(parents=True)
        manifest = nested / "SKILL.md"
        manifest.write_text("---\nname: demo\n---\n", encoding="utf-8")

        assert resolve_git_root(nested) == repo_root.resolve()
        assert resolve_git_root(manifest) == repo_root.resolve()

    def test_returns_none_outside_git_repository(self, tmp_path: Path) -> None:
        assert resolve_git_root(tmp_path) is None

    @pytest.mark.parametrize("folder", ["café-skills", "Ýōrk-skills"])
    def test_non_ascii_root_decodes_git_output_as_utf8(self, tmp_path: Path, monkeypatch, folder: str) -> None:
        """Git prints UTF-8 paths; a cp1252 locale must neither garble them nor raise UnicodeDecodeError."""
        repo_root = tmp_path / folder
        _init_git_repo(repo_root, "git@github.com:example/project.git")
        monkeypatch.setattr(subprocess, "check_output", _cp1252_locale_check_output)

        assert resolve_git_root(repo_root) == repo_root.resolve()

    @pytest.mark.skipif(sys.platform == "win32", reason="non-UTF-8 path bytes are a POSIX filesystem case")
    def test_non_utf8_root_bytes_round_trip(self, tmp_path: Path, monkeypatch) -> None:
        """Undecodable path bytes are kept losslessly instead of raising or being replaced."""
        raw_root = os.fsencode(str(tmp_path.resolve())) + b"/repo-\xff"
        monkeypatch.setattr(
            subprocess, "check_output", _fake_git_output({"rev-parse --show-toplevel": raw_root + b"\n"})
        )

        root = resolve_git_root(tmp_path)

        assert root is not None
        assert os.fsencode(str(root)) == raw_root


@pytest.mark.parametrize("lookup", [resolve_git_root, find_git_repo_root, git_root_for], ids=lambda f: f.__name__)
def test_every_git_root_lookup_names_a_non_ascii_root(tmp_path: Path, monkeypatch, lookup) -> None:
    """Each repository-root lookup decodes git's path bytes as file names, not with the locale code page."""
    repo_root = tmp_path / "café-skills"
    _init_git_repo(repo_root, "git@github.com:example/project.git")
    (repo_root / "skills").mkdir()
    monkeypatch.setattr(subprocess, "check_output", _cp1252_locale_check_output)
    monkeypatch.setattr(subprocess, "run", _cp1252_locale_run)

    assert lookup(repo_root / "skills") == repo_root.resolve()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows strips trailing whitespace in directory names")
@pytest.mark.parametrize("folder", ["repo ", "repo\t", "repo\n", "repo\r"])
@pytest.mark.parametrize("lookup", [resolve_git_root, find_git_repo_root, git_root_for], ids=lambda f: f.__name__)
def test_every_git_root_lookup_preserves_trailing_whitespace(tmp_path: Path, folder: str, lookup) -> None:
    repo_root = tmp_path / folder
    _init_git_repo(repo_root, "git@github.com:example/project.git")
    skill_dir = repo_root / "skills"
    skill_dir.mkdir()

    assert lookup(skill_dir) == repo_root.resolve()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows strips trailing whitespace in directory names")
@pytest.mark.parametrize("folder", ["repo ", "repo\t", "repo\n", "repo\r"])
@pytest.mark.parametrize("consumer", ["ci-onboarding", "verifier-provenance"])
def test_additional_git_root_consumers_preserve_trailing_whitespace(tmp_path: Path, folder: str, consumer) -> None:
    repo_root = tmp_path / folder
    commit = _init_git_repo(repo_root, "git@github.com:example/project.git")
    if consumer == "ci-onboarding":
        assert repository_root(repo_root) == repo_root.resolve()
    else:
        tracked = repo_root / "README.md"
        assert _verifier_git_provenance([tracked]) == {"verifier_git_commit": commit, "verifier_git_dirty": False}
        tracked.write_text("changed content\n")
        assert _verifier_git_provenance([tracked]) == {"verifier_git_commit": commit, "verifier_git_dirty": True}


class TestResolveGitRemoteUrl:
    """Tests for the Git remote URL resolver used in HTML report links."""

    def test_returns_none_for_non_git_path(self, tmp_path: Path):
        """A path outside any git repo (and no source_url) returns ``None``."""
        assert resolve_git_remote_url(tmp_path) is None

    @pytest.mark.parametrize(
        ("remote", "tree_segment"),
        [
            ("https://github.com/example/project.git", "/tree/"),
            ("https://gitlab.com/example/project.git", "/-/tree/"),
        ],
    )
    def test_source_link_quotes_ref_and_relative_path(self, tmp_path: Path, remote: str, tree_segment: str) -> None:
        repo_root = tmp_path / "repo"
        _init_git_repo(repo_root, remote)
        subprocess.run(["git", "checkout", "-b", "feature/#100%"], cwd=repo_root, check=True, capture_output=True)
        sub_dir = repo_root / "skills" / "café #100%"
        sub_dir.mkdir(parents=True)

        with patch.dict("os.environ", _clean_ci_env(), clear=True):
            url = resolve_git_remote_url(sub_dir)

        assert url == f"{remote.removesuffix('.git')}{tree_segment}feature/%23100%25/skills/caf%C3%A9%20%23100%25"

    def test_source_link_uses_forward_slashes_for_windows_relative_paths(self, tmp_path: Path) -> None:
        local_path = Mock()
        local_path.resolve.return_value.relative_to.return_value = PureWindowsPath("skills", "my skill")
        with (
            patch("skillevaluator.utils.helpers.resolve_git_root", return_value=tmp_path),
            patch("skillevaluator.utils.helpers._git_output", return_value="https://github.com/example/project.git"),
            patch.dict("os.environ", _clean_ci_env(GITHUB_REF_NAME="main"), clear=True),
        ):
            url = resolve_git_remote_url(local_path)

        assert url == "https://github.com/example/project/tree/main/skills/my%20skill"

    def test_source_link_quotes_surrogate_escaped_branch_bytes(self, tmp_path: Path) -> None:
        repo_root = tmp_path / "repo"
        _init_git_repo(repo_root, "https://github.com/example/project.git")
        sub_dir = repo_root / "skills"
        sub_dir.mkdir()
        with patch.dict("os.environ", _clean_ci_env(GITHUB_REF_NAME="feature-\udcff"), clear=True):
            url = resolve_git_remote_url(sub_dir)

        assert url == "https://github.com/example/project/tree/feature-%FF/skills"

    @pytest.mark.skipif(sys.platform == "win32", reason="non-UTF-8 path bytes are a POSIX filesystem case")
    def test_source_link_quotes_original_filename_bytes(self, tmp_path: Path) -> None:
        repo_root = tmp_path / "repo"
        _init_git_repo(repo_root, "https://github.com/example/project.git")
        sub_dir = repo_root / os.fsdecode(b"skill-\xff")
        try:
            sub_dir.mkdir()
        except OSError as exc:
            if exc.errno == errno.EILSEQ:
                pytest.skip("filesystem rejects non-UTF-8 filename bytes")
            raise

        with patch.dict("os.environ", _clean_ci_env(GITHUB_REF_NAME="main"), clear=True):
            url = resolve_git_remote_url(sub_dir)

        assert url == "https://github.com/example/project/tree/main/skill-%FF"

    @patch("skillevaluator.utils.helpers.subprocess.check_output")
    def test_builds_https_tree_url_from_ssh_remote(self, mock_check_output, tmp_path: Path):
        """GitHub SSH origin + local branch + relative path => tree URL."""
        repo_root = tmp_path / "repo"
        sub_dir = repo_root / "skills"
        sub_dir.mkdir(parents=True)

        mock_check_output.side_effect = [
            f"{repo_root}\n",
            "git@github.com:example/project.git\n",
            "main\n",
        ]
        with patch.dict("os.environ", _clean_ci_env(), clear=True):
            url = resolve_git_remote_url(sub_dir)

        assert url == "https://github.com/example/project/tree/main/skills"

    @patch("skillevaluator.utils.helpers.subprocess.check_output")
    def test_ci_branch_overrides_detached_head(self, mock_check_output, tmp_path: Path):
        """GITHUB_REF_NAME takes precedence when the checkout is detached."""
        repo_root = tmp_path / "repo"
        sub_dir = repo_root / "src"
        sub_dir.mkdir(parents=True)
        mock_check_output.side_effect = [
            f"{repo_root}\n",
            "git@github.com:g/r.git\n",
        ]
        env = _clean_ci_env(
            GITHUB_REF_NAME="feature/x",
            GITHUB_SHA="deadbeef",
            GITHUB_REPOSITORY="g/r",
        )
        with patch.dict("os.environ", env, clear=True):
            url = resolve_git_remote_url(sub_dir)
        # Branch wins over the SHA because the scan is same-repo.
        assert url == "https://github.com/g/r/tree/feature/x/src"

    def test_pull_request_merge_ref_uses_local_head_without_valid_github_sha(self, tmp_path: Path):
        """A missing or malformed workflow SHA cannot replace the checked-out revision."""
        repo_root = tmp_path / "repo"
        head = _init_git_repo(repo_root, "git@github.com:g/r.git")
        sub_dir = repo_root / "src"
        sub_dir.mkdir()

        for github_sha in (None, "not-a-commit"):
            env = _clean_ci_env(GITHUB_REF_NAME="58/merge", GITHUB_REPOSITORY="g/r")
            if github_sha is not None:
                env["GITHUB_SHA"] = github_sha
            with patch.dict("os.environ", env, clear=True):
                url = resolve_git_remote_url(sub_dir)

            assert url == f"https://github.com/g/r/tree/{head}/src"

    def test_pull_request_merge_ref_uses_secondary_checkout_head(self, tmp_path: Path):
        """Source links use the target checkout even when workflow metadata describes another repository."""
        repo_root = tmp_path / "secondary"
        head = _init_git_repo(repo_root, "https://github.com/example/secondary.git")
        skill_dir = repo_root / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        workflow_sha = "a" * 40
        assert head != workflow_sha
        env = _clean_ci_env(
            GITHUB_REF_NAME="58/merge",
            GITHUB_SHA=workflow_sha,
            GITHUB_REPOSITORY="NVIDIA/SkillEvaluator",
        )

        with patch.dict("os.environ", env, clear=True):
            url = resolve_git_remote_url(skill_dir)

        assert url == f"https://github.com/example/secondary/tree/{head}/skills/demo"

    def test_non_ascii_remote_and_branch_decode_as_utf8(self, tmp_path: Path, monkeypatch) -> None:
        """Remote URL and branch names from git are UTF-8 regardless of the locale code page."""
        repo_root = tmp_path / "repo"
        sub_dir = repo_root / "skills"
        sub_dir.mkdir(parents=True)
        outputs = {
            "rev-parse --show-toplevel": f"{repo_root.resolve()}\n".encode(),
            "remote get-url origin": "https://github.com/example/Ýōrk.git\n".encode(),
            "rev-parse --abbrev-ref HEAD": "feature/café\n".encode(),
        }
        monkeypatch.setattr(subprocess, "check_output", _fake_git_output(outputs))

        with patch.dict("os.environ", _clean_ci_env(), clear=True):
            url = resolve_git_remote_url(sub_dir)

        assert url == "https://github.com/example/Ýōrk/tree/feature/caf%C3%A9/skills"
