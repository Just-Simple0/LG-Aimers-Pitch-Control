# LG-Aimers-Phase2 agent rules

## Scope and ownership

- Working root: `/Users/admin/Project/LG-Aimers-Phase2`.
- `/Users/admin/.codex/worktrees/f076/LG-Aimers-Phase2` is archive/reference only; do not start new work there.
- Preserve dirty files and user-generated files. Do not reset, clean, revert, stash, overwrite, or delete them.
- Use `apply_patch` for edits and `rg`/`rg --files` for discovery. Keep logs, diffs, and tool output small.
- Material changes use a `codex/` branch and reviewable commits. Never force-push or commit/push directly to `main`.
- Integrate every accepted source, configuration, documentation, or governance change through a GitHub pull request: push the `codex/` branch, create the PR, verify its checks/diff, and merge the PR into `main`.
- Every experiment starts on a new dedicated `codex/` branch. Merge a `keep` experiment through a PR; delete a `discard` experiment branch after recording its local ledger result.
- Commit every intentional source, configuration, and documentation change so the code audit trail is complete. Record every `keep`, `discard`, `crash`, and `invalid` outcome in the local append-only `results.tsv`, but never stage, commit, or push that file. Do not commit secrets, official/local data, caches, large generated artifacts, or long raw logs; record their immutable paths and provenance in the local ledger instead.
- Do not expose secrets or commit credentials.

## Objective and fixed references

- The project objective is a Dacon score of 1200.
- R35 is the champion reference (`925.5406511304`); R26 is the rollback reference (`919.8912804847`).
- Treat both reference packages/artifacts as immutable: never overwrite them.

## Dacon data contract

- Development uses expanding chronological folds for evaluation years 2021, 2022, and 2023.
- 2024 is confirmation-only: never use it for candidate choice, tuning, thresholds, or weights.
- Use official data only. No external/API data, pretrained models, public checkpoints, or imported weights unless the user explicitly changes this rule; models are random-init by default.
- Do not aggregate, update sequences with, or derive features from test rows. Do not leak future or same-evaluation-row information.
- Training/validation/test boundaries and fold cutoffs are strict. Row order and duplicate rows must not change inference output.
- Privileged labels, post-pitch/Trackman fields, targets, season labels, and teacher/domain heads are training-only unless a candidate contract explicitly permits a frozen inference input.

## Dacon submission and inference rules

- The submission schema is exactly `row_id,control_success`: preserve every evaluation `row_id` once, emit one probability per row in `[0, 1]`, and write the package result to `output/submission.csv` with no extra index or columns.
- At inference, every evaluation row is independent. Never use another evaluation row for counts, frequencies, distributions, rolling/expanding statistics, target encoding, ordering, calibration, or feature construction.
- Candidate inference may use only the official pre-pitch inputs permitted by the frozen candidate contract. Never use the current pitch's actual location, result, pitch type, or Trackman measurement, nor information that becomes known after the pitch.
- Trackman-derived features must be causal and cutoff-safe: use only records available before the target pitch, never use 2025 Trackman data, and never assume a direct main-row/Trackman-row join unless a verified contract establishes it.
- Before a submission candidate is promoted, smoke-test its ZIP against the expected input-path discovery and verify the top-level package layout, exact `row_id` alignment, probability range, and row/duplicate independence.

## Runtime and dependency reproducibility

- The canonical runtime is the Docker base image `python:3.11-slim`. Record the image/build arguments, device, requirement-file SHA256 values, source commit, and package artifact hash in experiment provenance.
- Core training dependencies are exact-pinned in `baseline/requirements-train.txt`: `numpy==1.26.4`, `pandas==2.0.3`, `scipy==1.15.3`, `scikit-learn==1.8.0`, `joblib==1.5.3`, `threadpoolctl==3.6.0`, `catboost==1.2.8`, `lightgbm==4.6.0`, and `xgboost==3.0.2`.
- Optional torch variants are exact-pinned: CPU `torch==2.7.1+cpu` in `baseline/requirements-torch.txt`; CUDA 12.8 `torch==2.7.1+cu128` in `baseline/requirements-torch-cu128.txt`; and optional `tabicl==2.1.1` in `baseline/requirements-tabicl.txt`. Any pretrained checkpoint remains prohibited unless the user explicitly approves it and its source, license, version, and hash are recorded.
- Do not add, upgrade, or loosen a dependency pin inside a candidate experiment. Dependency/runtime changes are separate audited changes with updated requirement files, Docker verification, provenance, and an explicit compatibility check.

## Autoresearch ledger and experiment discipline

- `AUTORESEARCH.md` defines the operating contract; root `results.tsv` is the authoritative append-only ledger.
- `results.tsv` is local-run state, is ignored by Git, and must never be staged, committed, or pushed. Its commit/source columns link each local result to the corresponding reviewable code commit.
- Every experiment has one hypothesis, deterministic experiment/record IDs, a source/commit hash, provenance, and a bounded scope. Record `keep`, `discard`, `crash`, `invalid`, or `planned`; never infer missing values.
- Keep/discard/crash is the normal experiment outcome vocabulary; `invalid` records contract, alignment, or provenance failure, and `planned` means not run.
- `results.tsv` is append-only. An exact duplicate record is an idempotent no-op; a conflicting duplicate is a hard error.
- Keep the fixed harness/contracts/tests/Make boundary stable. Candidate code is the mutable surface; do not silently alter evaluation or gate logic to help a candidate.
- Long logs belong in artifact paths; summaries and ledger rows should remain concise. Raw and protected predictions are separate scopes and must not be mixed.
- Leaderboard values are champion confirmation only, never a selection or tuning signal.

## Protected gate and package rules

- Candidate delta is `candidate Brier - reference Brier`; negative is better.
- A protected screen/gate requires all folds non-worse, mean Brier improvement at least `1e-5`, stable pre-registered slices, and no disallowed regression.
- Blends require a pre-registered protected weight of at least `0.10`; do not tune weights or thresholds after seeing evaluation results.
- Record runtime and memory. Package/inference must meet the project limit of at most 10 minutes and 28 GB, with an offline CPU/MPS/CUDA-safe path.
- The promotion order is screen → protected gate → full OOF → package → submission. A failed gate stops the line and is recorded as `discard` or `invalid`; do not run package/submission after failure.

## Compute and execution

- Screens are bounded to at most 100k rows per fold, one fixed seed/profile, and no sweep unless the user explicitly authorizes otherwise.
- Keep CPU/tabular and torch runs lightweight. The user has explicitly authorized the agent to run the pre-registered bounded audit, Docker build, screen, and protected-gate commands for the continuous autoresearch queue, including newly discovered successor hypotheses that obey this contract.
- Full OOF, 2024 confirmation, package, submission, dependency changes, unbounded training, and non-screen GPU jobs still require separate explicit user approval.
- Run each authorized long command in one persistent foreground execution session, redirect long output to its artifact log, and wake on process completion. Do not use frequent polling; a sparse fallback automation may recover interrupted sessions without launching duplicates.
- Choose the lowest sufficient model and reasoning effort separately for implementation, review, documentation, and simple integration. Consider difficulty, quality risk, latency, and usage; raise effort only for a genuinely difficult new structure or after an evidenced failure. Record model, effort, selection reason, wall time, document/tool-output bytes, duplicate document bytes, and retry count in local candidate metadata.
- Reuse one persistent implementation worker across the continuous queue with `followup_task` when its context remains compact and relevant. Replace it only after worker failure, context loss, a clear specialty split, or deliberate context compaction; record the reason and compact-handoff hash. Do not create a subagent for documentation, Make, ledger, or simple orchestration.

## Low-token worker context and audit

- Give each implementation worker one compact `task_packet.json` or `.md`, never long conversation history. It contains only the hypothesis, frozen config, allowed/forbidden actions, code symbols/line anchors, acceptance checks, artifact paths, and source hashes.
- `AGENTS.md` is supplied by the execution environment; workers must not read the file again. Record the injected hash metadata without reopening it. Hash `AUTORESEARCH.md`, `README.md`, and `docs/**/*.md` before use and read only changed files or candidate-relevant line ranges. An unchanged document must not re-enter the same worker context.
- Store document access attempts in an append-only local JSONL under the candidate artifact directory with `agent_run_id`, `worker_id`, candidate, path, content SHA256, bytes, timestamp, purpose, and first/duplicate classification. At candidate end, write concise per-document read/duplicate counts, duplicate bytes, and estimated duplicate-token range.
- If a new worker is necessary, pass the prior worker's hash-bearing compact handoff plus changed documents only. At a candidate boundary, replace an overgrown persistent context instead of retaining it indefinitely; record the handoff hash and replacement reason.
- Discover code with `rg`, then inspect symbols or bounded line ranges. Review diff stat/name-only and changed hunks, not whole files or full diffs. The orchestrator checks the worker commit's contract-critical changed hunks and supplied evidence; it does not reread unchanged documents or rerun identical checks unless evidence is missing.
- Bundle targeted tests, `py_compile`, Make dry-run, and `git diff --check` into one bounded verification command. Redirect stdout/stderr to a local artifact log and expose only exit codes plus concise JSON to the orchestrator. Never put raw Docker/training logs into model context; use summary JSON, or on failure one bounded tail and an error signature.
- Keep a local append-only research digest containing URL, retrieval date, content hash, key claim, and apply/prohibit decision. Do not reopen an unchanged source; investigate only the literature delta needed by a new hypothesis.
- Use `baseline.phase2.agent_run_audit` for the minimal task-packet, document/digest, and candidate-summary contracts. These local audit artifacts are ignored and must never be staged or committed. None of these token-saving rules may weaken data, fold, sample, seed, profile, gate, test, or stop conditions.

## Repository layout and path stability

- `baseline/` contains runtime and phase2 code; preserve its Python import contract.
- `docs/` contains indexes and project/research/phase2 narrative documents; update local links when moving documentation.
- `artifacts/` contains generated experiment outputs and is ignored/local; do not casually relocate or overwrite it.
- `data/` contains official input data and is local/ignored; do not copy, mutate, or reorganize it casually.
- `README.md`, `Makefile`, `Dockerfile`, `AUTORESEARCH.md`, and the local root `results.tsv` are operational entry points. Keep their paths stable unless all consumers are updated and tested.
- Generated caches, locks, logs, packages, and legacy files remain non-authoritative unless explicitly registered; preserve them and do not stage them accidentally.

## Verification and handoff

- Prefer targeted unit/static tests, `py_compile`, `git diff --check`, and Make dry-runs. Do not rerun expensive model jobs merely for verification.
- Validate cutoff/provenance, alignment, probability range, F identity for R-only protected overlays, and order/duplicate independence before considering a candidate usable.
- Report changed files, commit/status, tests, artifact/ledger paths, and the next user-run command. Do not claim a screen, gate, package, or submission was run without evidence.

## Key entry points

- `README.md`
- `AUTORESEARCH.md`
- `results.tsv`
- `docs/README.md`
- `docs/phase2/README.md`
- `docs/phase2/PHASE2_NEXT_EXECUTION.md`
