"""Automatic semantic-version updates for Git commit messages."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import subprocess
import sys
from typing import Optional, Tuple


_VERSION_ASSIGNMENT = re.compile(
    r'(?m)^APP_VERSION\s*=\s*"(?P<version>\d+\.\d+\.\d+)"\s*$'
)
_CONVENTIONAL_SUBJECT = re.compile(
    r"^(?P<kind>[a-z][a-z0-9-]*)(?:\([^)\r\n]+\))?(?P<breaking>!)?:\s+.+$",
    re.IGNORECASE,
)


def _commit_subject(message: str) -> str:
    for line in message.splitlines():
        subject = line.strip()
        if subject and not subject.startswith("#"):
            return subject
    raise ValueError("Commit message has no subject; version cannot be updated.")


def classify_commit_message(message: str) -> str:
    """Classify a commit as major, minor, or patch from its commit message."""
    subject = _commit_subject(message)
    match = _CONVENTIONAL_SUBJECT.match(subject)
    if re.search(r"(?im)^BREAKING CHANGE:", message):
        return "major"
    if match is None:
        return "patch"
    kind = match.group("kind").lower()
    if kind == "major" or match.group("breaking"):
        return "major"
    if kind in {"feat", "feature", "minor"}:
        return "minor"
    return "patch"


def next_version(current: str, bump_kind: str) -> str:
    """Return the next MAJOR.MINOR.PATCH version for a classified change."""
    try:
        major, minor, patch = (int(part) for part in current.split("."))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid semantic version: {current!r}") from error
    if bump_kind == "major":
        return f"{major + 1}.0.0"
    if bump_kind == "minor":
        return f"{major}.{minor + 1}.0"
    if bump_kind == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown version bump kind: {bump_kind!r}")


def process_commit(
    repository_root: Path,
    commit_hash: str,
    message: str,
    *,
    package_directory: Optional[Path] = None,
    today: Optional[date] = None,
) -> Optional[str]:
    """Update and stage version metadata for a completed Git commit."""
    repository_root = repository_root.resolve()
    package_directory = (
        package_directory.resolve()
        if package_directory is not None
        else Path(__file__).resolve().parent
    )
    last_processed = subprocess.run(
        ["git", "config", "--local", "--get", "petronas.versioning.lastProcessed"],
        cwd=str(repository_root),
        capture_output=True,
        text=True,
    )
    if last_processed.returncode not in (0, 1):
        last_processed.check_returncode()
    if last_processed.stdout.strip() == commit_hash:
        return None

    subject = _commit_subject(message)
    version_path = package_directory / "version.py"
    version_source = version_path.read_text(encoding="utf-8")
    matches = tuple(_VERSION_ASSIGNMENT.finditer(version_source))
    if len(matches) != 1:
        raise ValueError(f"Expected one APP_VERSION assignment in {version_path}.")

    current = matches[0].group("version")
    version = next_version(current, classify_commit_message(message))
    updated_source = _VERSION_ASSIGNMENT.sub(
        f'APP_VERSION = "{version}"', version_source, count=1
    )
    changelog_path = package_directory / "CHANGELOG.md"
    version_relative = version_path.relative_to(repository_root).as_posix()
    changelog_relative = changelog_path.relative_to(repository_root).as_posix()
    changelog = changelog_path.read_text(encoding="utf-8")
    commit_marker = f"<!-- versioning-commit:{commit_hash} -->"
    if commit_marker in changelog:
        subprocess.run(
            ["git", "add", "--", version_relative, changelog_relative],
            cwd=str(repository_root),
            check=True,
        )
        subprocess.run(
            [
                "git",
                "config",
                "--local",
                "petronas.versioning.lastProcessed",
                commit_hash,
            ],
            cwd=str(repository_root),
            check=True,
        )
        return None
    entry = (
        f"## {version} - {(today or date.today()).isoformat()}\n\n"
        f"- {subject}\n\n{commit_marker}\n\n"
    )
    first_entry = changelog.find("## ")
    if first_entry < 0:
        updated_changelog = changelog.rstrip() + "\n\n" + entry
    else:
        updated_changelog = (
            changelog[:first_entry] + entry + changelog[first_entry:]
        )

    version_path.write_text(updated_source, encoding="utf-8")
    changelog_path.write_text(updated_changelog, encoding="utf-8")
    subprocess.run(
        ["git", "add", "--", version_relative, changelog_relative],
        cwd=str(repository_root),
        check=True,
    )
    subprocess.run(
        [
            "git",
            "config",
            "--local",
            "petronas.versioning.lastProcessed",
            commit_hash,
        ],
        cwd=str(repository_root),
        check=True,
    )
    print(f"Version updated: {current} -> {version} ({subject})")
    return version


def main(argv: Optional[Tuple[str, ...]] = None) -> int:
    arguments = tuple(sys.argv[1:] if argv is None else argv)
    if arguments:
        print("Usage: versioning.py", file=sys.stderr)
        return 2
    repository = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    message = subprocess.run(
        ["git", "log", "-1", "--format=%B"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    process_commit(Path(repository), commit_hash, message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
