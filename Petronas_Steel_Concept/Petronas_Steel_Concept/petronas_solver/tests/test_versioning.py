import subprocess
from datetime import date
from pathlib import Path
import shutil

import pytest

from petronas_solver.versioning import (
    classify_commit_message,
    next_version,
    process_commit,
)


@pytest.mark.parametrize(
    ("message", "expected"),
    (
        ("major: redesign analysis workflow", "major"),
        ("feat(results): add comparison report", "minor"),
        ("feat!: change saved model format", "major"),
        ("fix: correct reaction recovery", "patch"),
        ("docs: clarify version policy", "patch"),
        ("release notes\n\nBREAKING CHANGE: remove old format", "major"),
        ("Update comparison report", "patch"),
    ),
)
def test_commit_message_selects_revision_level(message, expected):
    assert classify_commit_message(message) == expected


@pytest.mark.parametrize(
    ("current", "bump_kind", "expected"),
    (
        ("3.6.4", "patch", "3.6.5"),
        ("3.6.4", "minor", "3.7.0"),
        ("3.6.4", "major", "4.0.0"),
    ),
)
def test_next_version_resets_lower_components(current, bump_kind, expected):
    assert next_version(current, bump_kind) == expected


def test_post_commit_hook_bumps_metadata_and_is_idempotent(tmp_path):
    repository_root = tmp_path / "repo"
    package_directory = repository_root / "petronas_solver"
    package_directory.mkdir(parents=True)
    subprocess.run(
        ["git", "init", str(repository_root)],
        check=True,
        capture_output=True,
        text=True,
    )
    version_path = package_directory / "version.py"
    version_path.write_text('APP_VERSION = "3.6.0"\n', encoding="utf-8")
    changelog_path = package_directory / "CHANGELOG.md"
    changelog_path.write_text(
        "# Version history\n\n## 3.6.0 - 2026-11-30\n\n- Current baseline.\n",
        encoding="utf-8",
    )
    commit_hash = "a" * 40
    message = "feat(results): add detailed comparison\n\nReport metrics by case.\n"

    version = process_commit(
        repository_root,
        commit_hash,
        message,
        package_directory=package_directory,
        today=date(2026, 11, 30),
    )

    assert version == "3.7.0"
    assert 'APP_VERSION = "3.7.0"' in version_path.read_text(encoding="utf-8")
    changelog = changelog_path.read_text(encoding="utf-8")
    assert changelog.index("## 3.7.0") < changelog.index("## 3.6.0")
    assert "- feat(results): add detailed comparison" in changelog
    assert f"<!-- versioning-commit:{commit_hash} -->" in changelog
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert staged == ["petronas_solver/CHANGELOG.md", "petronas_solver/version.py"]

    assert process_commit(
        repository_root,
        commit_hash,
        message,
        package_directory=package_directory,
        today=date(2026, 11, 30),
    ) is None
    assert 'APP_VERSION = "3.7.0"' in version_path.read_text(encoding="utf-8")


def test_git_commit_runs_hook_and_commits_version_metadata(tmp_path):
    source_package = Path(__file__).resolve().parents[1]
    source_root = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(source_package),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    repository_root = tmp_path / "repo"
    package_directory = (
        repository_root
        / "Petronas_Steel_Concept"
        / "Petronas_Steel_Concept"
        / "petronas_solver"
    )
    package_directory.mkdir(parents=True)
    hook_directory = repository_root / ".githooks"
    hook_directory.mkdir()
    shutil.copy2(source_package / "version.py", package_directory / "version.py")
    shutil.copy2(source_package / "CHANGELOG.md", package_directory / "CHANGELOG.md")
    shutil.copy2(source_package / "versioning.py", package_directory / "versioning.py")
    hook_path = hook_directory / "post-commit"
    shutil.copy2(
        Path(source_root) / ".githooks" / "post-commit", hook_path
    )
    hook_path.chmod(0o755)
    subprocess.run(
        ["git", "init", str(repository_root)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Versioning Test"],
        cwd=str(repository_root),
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "versioning-test@example.invalid"],
        cwd=str(repository_root),
        check=True,
    )
    subprocess.run(
        ["git", "add", "."],
        cwd=str(repository_root),
        check=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "baseline"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "core.hooksPath", ".githooks"],
        cwd=str(repository_root),
        check=True,
    )

    subprocess.run(
        ["git", "commit", "--allow-empty", "-m", "feat: hook integration"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    )

    version = (package_directory / "version.py").read_text(encoding="utf-8")
    first_commit_files = subprocess.run(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    staged_after_first_commit = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert 'APP_VERSION = "3.7.0"' in version
    assert first_commit_files == ""
    assert "Petronas_Steel_Concept/Petronas_Steel_Concept/petronas_solver/version.py" in staged_after_first_commit
    assert "Petronas_Steel_Concept/Petronas_Steel_Concept/petronas_solver/CHANGELOG.md" in staged_after_first_commit

    subprocess.run(
        ["git", "commit", "--allow-empty", "-m", "fix: next commit"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    )
    committed_files = subprocess.run(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    committed_version = subprocess.run(
        [
            "git",
            "show",
            "HEAD:Petronas_Steel_Concept/Petronas_Steel_Concept/petronas_solver/version.py",
        ],
        cwd=str(repository_root),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    version_after_second_commit = (package_directory / "version.py").read_text(
        encoding="utf-8"
    )
    assert "Petronas_Steel_Concept/Petronas_Steel_Concept/petronas_solver/version.py" in committed_files
    assert 'APP_VERSION = "3.7.0"' in committed_version
    assert 'APP_VERSION = "3.7.1"' in version_after_second_commit
