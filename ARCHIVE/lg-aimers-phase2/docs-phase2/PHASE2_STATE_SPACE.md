# Phase 2 Track A — `main_only_chronological_state_space/v1`

Status: implementation and unit-test stage only.  No 100k screen, Docker job,
full OOF, 2024 selection, or gate was run in this track.  The parent
coordinator adds the shared Makefile entry during integration; this
candidate-only document intentionally leaves shared coordination files untouched
during the parallel implementation.

## Research audit and new axis

The existing temporal-looking candidates were audited before implementation.
`baseline/phase2/sequence_distill.py` builds a PCA/transition representation
from Trackman pitch physics and trains a Trackman teacher before emitting a
main-only student.  Its screen was rejected by the protected gate (mean delta
`-1.3888e-05`).  `baseline/phase2/player_state.py` builds a frozen PCA
trajectory/profile from historical Trackman mappings; its screen was also
rejected (mean delta `-3.0566e-05`).  Their artifacts are under
`artifacts/phase2/sequence_distill/trackman_temporal` and
`artifacts/phase2/player_state/frozen_trajectory`.

This candidate does not read a Trackman file, failure label, or external
source.  Its new axis is a self-supervised transition objective over the
official-main pre-pitch state itself:

1. Sort the cutoff history by official chronology (`game_date`/event order
   when present, otherwise the stable official `row_id`).
2. Build global, game-if-available, pitcher, batter, and matchup prefix
   counters/sums.  Every row's state uses a strict prior prefix; the current
   row is not included.
3. Fit one fixed ridge model to the next same-season pre-pitch state delta.
   This is target-free temporal representation learning, not a static average
   or a Trackman sequence embedding.
4. Fit a small row-local success ridge head on official pre-pitch/ASOF numeric
   fields, frozen prefix state, and the predicted transition delta.  Hard
   success Brier loss is primary; an existing chronological R35 student OOF
   cache is an optional fixed-weight (`0.15`) training-only soft target.  A
   missing cache is recorded as hard-only and never replaced with in-sample
   predictions.

The supplied `train.csv` has no game ID or game date.  The implementation
records `none_official_game_identifier_in_schema` and does not fabricate one
from target, failure, Trackman, or score fields.  Consequently, on this data
it uses global row chronology plus official player/matchup prefixes.  Frames
that genuinely provide an official game key activate game prefixes without a
code change.

## Registered data and inference contract

- Folds are exactly `2020 -> 2021`, `2021 -> 2022`, and `2022 -> 2023`.
  History is `season < evaluation_year`; 2024 is never selected.
- Prefix lookup fitting, transition targets, hard labels, and any R35 soft
  target use cutoff history only.  Validation/test rows are never grouped,
  counted, or used to update the state.
- Inference receives current official-main pre-pitch/ASOF fields and a
  cutoff-frozen player/game lookup.  `season` is ignored, and target,
  failure-type, pitch/Trackman, and domain/external fields do not enter the
  feature matrix.  Duplicate or shuffled query rows therefore produce the
  same row-local result.
- A missing pitcher/batter prefix is a cold/OOV row.  The raw student records a
  deterministic prior fallback; the promoted protected candidate falls back
  exactly to R35 on that row.
- The protected output is fixed in advance: R rows use `0.75 * R35 + 0.25 *
  raw_student`; F rows remain byte-for-byte R35 reference identity.  Overall,
  R/F, and causal-state-known/unknown (`aligned`/`unaligned`) scorecards keep
  reference, raw, protected Brier, and deltas.

The artifact uses the shared `FoldSpec`, `DataContract`, and
`PredictionArtifact` contracts.  `PHASE2_STATE_SPACE.md` calls the two
state slices “aligned” and “unaligned” only with respect to the frozen
official player-prefix lookup; they are not Trackman alignment slices.

## Compute and stopping rules

The single registered profile uses seed `42`, a maximum 100,000-row cutoff
history fit sample, season-stratified deterministic row-ID hash train/tune
split, ridge alpha `1.0` for transitions, ridge alpha `10.0` for success, and
one closed-form fit (no sweep).  A screen must first pass static/unit checks,
then run one fold at a time with a saved manifest.  Stop before any gate or
long run if cutoff/provenance, probability, F-identity, or row-alignment
checks fail, if the transition target has no finite rows, or if any candidate
requires a missing privileged artifact.  The code does not provide a
pre-gate `full`/`package` path.

Expected screen artifacts are
`artifacts/phase2/main_only_chronological_state_space/v1/screen/` plus
`screen_summary.json`.  Each fold manifest records cutoff/prefix audit,
history/fit/evaluation rows, optimizer rows/epochs/steps, transition loss and
coverage, R35 soft-cache coverage/fallback, raw/protected scorecards,
probability checks, R/F identity, and runtime.  The next integrated commands
should be `make phase2-state-space-screen` followed by the protected gate
only if all three folds meet the pre-registered improvement and slice rules.

## Verification completed in this track

`baseline/tests/test_phase2_main_only_chronological_state_space.py` covers:

- strict current-row exclusion and next-state transition finiteness;
- cutoff filtering and no query-prefix updates;
- stable season-stratified splitting;
- shuffled/duplicate-independent inference and cold/OOV reference fallback;
- nullable game-type scorecard, probability bounds, and exact F identity;
- privileged-column/season-label independence of the inference path; and
- chronological R35 cache validation with hard-only absence fallback.

Only `py_compile` and this dedicated unit test are intended for this track;
full Phase 2 tests and any screen execution belong to the integration owner.
