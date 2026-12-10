# price-tag-atlas-pipeline

A pipeline that turns public statistics into short explainer videos: it plans a video with the Claude API, computes
every number in code, renders with FFmpeg, reviews the result, and uploads through the YouTube Data API.

This repository is the engine only. Prompts, publishing policy, targets, experiment definitions, plans and saved state
are operating data and live elsewhere; the engine reads them from the directory named by `PTA_OPS_DIR`. Without that
variable it uses the small sample in `ops.sample/`, which is enough to run the tests and render the sample plans.

No license is granted. All rights reserved.

## Layout

| Path | What it is |
|---|---|
| `src/pta/agents/` | planner, producer, reviewer, editor, packager, publisher, analyst, learner, scorecard, daily run |
| `src/pta/adapters/` | every outside call: Claude API, YouTube, Telegram, datasets (BLS, Census, HUD), Kokoro TTS |
| `src/pta/render/` | frames, scenes, captions, audio, thumbnails; the fixed look is `render/style.py` |
| `src/pta/core/` | config, SQLite, cost ledger and caps, idempotent jobs, masked logging |
| `contracts/plan.schema.json` | the plan format |
| `ops.sample/` | sample operating data: `config/`, `prompts/`, `plans/` |
| `rights/ledger.json` | license record for every font, model, voice and dataset the engine uses |
| `.github/workflows/` | tests, and the daily run |

## Run locally

Python 3.12 or later and FFmpeg.

```
pip install --require-hashes -r requirements.lock && pip install --no-deps --no-build-isolation -e .
pytest -q -m "not slow"        # quick suite, a few seconds
pytest -q                      # with rendering, about 10 minutes
scripts/get_models.sh          # Kokoro voice model, needed only for a real render
pta init
pta produce ops.sample/plans/s001-cpi-100-dollars.json
```

`APP_ENV` is `dev` (fake uploader, the default), `test` (real upload, always private) or `prod`.

## The daily run

A manual run of `daily.yml` must name itself: `test=yes` for a manual test, or an operation (`confirm`, `audit`, `verdict`, `chapters`, `metric`, or `production=yes`). A run with no input is refused. Without `PTA_AUTORUN=true` only `test=yes` and the read-only operations start; `PTA_AUTORUN` is read once when the job starts and is not a live kill switch (the in-run stop is the database kill switch).

`.github/workflows/daily.yml` clones a private operations repository into `ops/`, restores state from its `pta-state`
branch, runs, and pushes the state back. State handling fails closed (`scripts/state.sh`): a remote that cannot be read,
a missing or damaged state, or a state left by a run that did not finish saving stops the run before any paid call, and
nothing resets by itself. A state saved by a run that did not finish keeps a lease branch (`pta-state-open`); the next
run stops until the owner has compared the cost and publication records and sets `PTA_STATE_RECONCILE=<run id>@<lease sha12>`
(the stop message prints it) and `PTA_STATE_RECONCILE_EVIDENCE=<what was compared>`, and that run must be finished according to
GitHub. The approval fits that one lease only. `PTA_STATE_INIT=yes` allows creating the very first state once. Leave all three
empty otherwise. It needs:

- repository variable `PTA_OPS_REPO` (`owner/name` of the operations repository) and, to switch the production
  schedule on, `PTA_AUTORUN=true`;
- secret `OPS_TOKEN` (a fine-grained personal access token limited to that repository, Contents: read and write)
  or `OPS_DEPLOY_KEY` (the private half of a deploy key of that repository, with write access);
- secrets `ANTHROPIC_API_KEY`, `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`, `YT_CHANNEL_ID`,
  `BLS_API_KEY`, `CENSUS_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_OWNER_CHAT_ID`.

The run page of a public repository is public, so the run writes its output to a log file kept with the private
state and uploads no artifacts here. Inputs typed into a manual run are visible on the run page.

Security rules are in `SECURITY.md`.
