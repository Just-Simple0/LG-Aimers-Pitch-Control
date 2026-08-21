# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Dacon competition entry for **"Aimers 9기: 투구 제구 성공 확률 예측 AI 온라인 해커톤"**
(LG AI Research / Dacon). Each row is one KBO pitch; the task is to predict
`control_success` — the probability (0–1) that the pitch was a "controlled" pitch —
using only information available **before** the pitch is thrown.

There is no application code yet, only baseline notebooks and the competition's
raw data/rules. Work here is almost entirely data science: feature engineering,
model training, and producing a submission zip that the grading server executes.

## Data

All data lives in `data/` and is described column-by-column in
[data_description.md](data_description.md) — read it before adding features.

- `train.csv` — 1,475,092 rows × 49 cols, seasons 2019–2024, includes the target `control_success`.
- `test.csv` — schema-only in this repo (5 sample rows, 48 cols). The real eval set
  (245,789 rows, season 2025) is injected by the grading server at the same path.
- `trackman_history.csv` — 1,793,078 rows × 30 cols of raw 2019–2024 Trackman logs
  (pitch velocity, spin, movement, etc.), **not** used by the baseline. Not joinable
  1:1 with train/test — it's a source for building your own historical features.
- `sample_submission.csv` — submission schema: `row_id, control_success`.

**Feature set is driven by `test.csv`'s columns, not `train.csv`'s.** The baseline
reads `test.csv` header first and trains only on columns present there
(`train.csv` has extra columns that don't exist at inference time and must not be used).

### Hard anti-leakage rules (from data_description.md)

These are competition rules, not suggestions — violating them invalidates a submission:

- Never use information that is only known after the current pitch resolves (actual
  location/course, actual result/call, actual pitch type, current-pitch Trackman
  measurements, 2025 Trackman data).
- Every row of `test.csv` must be predicted **independently**. Never compute
  aggregates, frequencies, target encodings, or rolling/expanding stats across rows
  of `test.csv` itself — only the provided `asof_*` columns (pre-computed,
  as-of-pitch-time stats) and `trackman_history.csv` (2019–2024 only) may be used
  for historical features.

## Evaluation metric

Brier Skill Score, scaled to 0–100000:

```
BrierScore     = mean((p_i - y_i) ** 2)
baseline_brier = r * (1 - r)          # r = mean control_success rate of the eval set
Score           = max(0, 100000 * (1 - BrierScore / baseline_brier))
```

Because scoring is on raw Brier Score, **probability calibration matters as much as
ranking/AUC** — a well-ranked but poorly-calibrated model scores worse than a
calibrated one. Validate with this exact formula (see the training notebook, section 5)
before trusting local improvements.

- Public score == Private score (same 100% of eval data, no train/test leaderboard split).
- Certification (수료) threshold: Public Score ≥ 549.51.
- Top ~100 teams undergo a second-stage code/PPT audit.

## Submission format (what the grading server runs)

Submissions are a **code** zip, not a predictions CSV. `baseline_submit.zip` is a
reference example with this layout:

```
model/rf.pkl        # trained pipeline (pickled via joblib)
script.py           # inference entrypoint the server executes as-is
requirements.txt    # pip packages needed by script.py
```

`script.py` must, on a fresh offline machine: load `./model/*`, read
`./data/test.csv` + `./data/sample_submission.csv`, predict `control_success` for
every `row_id` in submission order, and write `./output/submission.csv`.

### Grading environment constraints

- Full inference over 245,789 rows must finish in ≤ 10 minutes; package install ≤ 10 minutes.
- Zip ≤ 10GB (≤ 32GB unpacked). Runs fully offline except for the initial `pip install`.
- Runtime: 6 vCPU / 28GB RAM / L4 GPU (22.4GiB VRAM).
- Only models/weights under a license that is publicly available and at least
  non-commercial-use-permitting (MIT, Apache-2.0, etc.) may be used. No remote-API
  models (OpenAI, Gemini, etc.) — everything must run and be reproducible locally.
- Submission language is Python only; max 5 leaderboard submissions/day.

## Baseline pipeline (current code)

Two notebooks implement a full train → submit cycle; `script.py` inside
`baseline_submit.zip` is the inference notebook's cells concatenated as a plain script.

1. **[Baseline_Train]...ipynb** — reads `test.csv` header to fix `FEATURES`, trains a
   `sklearn.Pipeline` (`ColumnTransformer` doing `OrdinalEncoder` on
   `top_bottom`/`game_type`/`base_state` + median `SimpleImputer` on the rest, feeding
   a shallow `RandomForestClassifier`), validates by holding out season 2024, then
   refits on all seasons and saves to `./model/rf.pkl` via `joblib.dump`.
2. **[Baseline_Inference]...ipynb** — loads `./model/rf.pkl`, reads
   `./data/test.csv` + `./data/sample_submission.csv`, drops only `row_id` before
   predicting (all other preprocessing lives inside the pickled pipeline), merges
   predictions back onto `sample_submission`'s `row_id` order (unmatched rows keep
   the placeholder value), and writes `./output/submission.csv`.

Because preprocessing is bundled inside the pickled `Pipeline`, any new feature
engineering done outside that pipeline in the training notebook must be replicated
in `script.py`'s `build_features()`, or inference will silently diverge from training.

To produce a submission: run the train notebook to (re)generate `model/rf.pkl`, put
it with `script.py` and `requirements.txt` into a zip matching the layout above.
