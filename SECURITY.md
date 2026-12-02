# Security

This repository is public. Secrets, prompts, plans and state are never committed here.

## Rules (checked by `tests/test_security.py` on every pull request)

| Rule | Why |
|---|---|
| Workflow triggers are `workflow_dispatch`, `schedule`, `pull_request`, `push` only | `pull_request_target`, `workflow_run` and `issue_comment` hand secrets to outside input |
| Every workflow declares `permissions`, and none is more than `contents: read` | state is pushed to the private operations repository with its own deploy key, not with this repository's token |
| Actions are GitHub's own (`actions/*`), pinned to a 40-character commit | a tag can be moved |
| A secret reaches only the `run` step that uses it; never a workflow or job `env`, an action input, or a step that installs or downloads | an installed package or downloaded file cannot read it |
| A workflow that runs on `pull_request` references no secret | a fork's pull request runs its own code |
| No `${{ }}` inside a `run` script; values come through `env` | shell injection |
| Dependencies install from `requirements.lock` with `--require-hashes` | |
| No token-shaped text in any committed file; `.env.example` holds no values | |
| Logs go through the masking in `core/log.py` | GitHub masks only registered secrets |
| No artifact is uploaded, and the daily run writes its output to the private state | artifacts and logs of a public repository are public |

Checkout never keeps its token (`persist-credentials: false`).

## Repository settings

- Pull requests from outside collaborators need approval before any workflow runs.
- `main` takes pull requests only; force pushes and deletion are blocked.
- Secret scanning and push protection are on.

## Reporting

Report a vulnerability through GitHub's private vulnerability reporting on this repository, not in a public issue.
