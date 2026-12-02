# Version history

Version tracking begins at `1.0.0`; older development history is not available
as tagged releases and is not reconstructed here.

Versions use `MAJOR.MINOR.PATCH`:

- **Major**: a major project milestone or a breaking workflow change.
- **Minor**: a new user-facing feature or significant capability.
- **Patch**: a bug fix, refinement, or small improvement.

The `.githooks/post-commit` hook updates `APP_VERSION` in `version.py` and
stages the version and changelog for the next commit. A `feat:` or `minor:`
subject increments the minor version; `major:`, `!`, or a `BREAKING CHANGE:`
footer increments the major version. Other commits increment the patch
version. New minor versions reset patch to zero; new major versions reset minor
and patch to zero.

To enable the hook in a fresh clone, run `git config core.hooksPath .githooks`.

## 3.6.1 - 2026-12-03

- initial commit

<!-- versioning-commit:d55f3cb0b663003c8a32dc03cab46fabbf1e857b -->

## 1.0.0 - 2026-11-30

- Established the initial tracked version and displayed it in the application header.

## 3.6.0 - 2026-11-30

- Updated the current tracked version to `3.6.0`; intermediate revisions were not reconstructed.
