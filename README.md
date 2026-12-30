<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg"><img src="docs/assets/banner-light.svg" width="100%" alt="Pitch control success probability model"></picture>

**English** | [한국어](README.ko.md)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square&logoColor=black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

My entry for the LG Aimers 9th online hackathon on Dacon. Each row is one KBO pitch, and the model predicts the probability that the pitch is "controlled", using only what is known before the pitch is thrown.

| At a glance | |
|---|---|
| Metric | Brier Skill Score, scaled to 0-100,000 (calibration matters as much as ranking) |
| Model | LightGBM + CatBoost, five seeds each, stacked with logistic regression |
| Features | 111 |
| Best leaderboard score | **1029.23** (v34), up from 848.64 in v1. The completion threshold was 549.51 |

## Score history

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/scores-dark.svg"><img src="docs/assets/scores-light.svg" width="100%" alt="Leaderboard score from 848.64 (v1) to 1029.23 (v34)"></picture>

Only the steps that raised the measured leaderboard score are shown. More than 20 later candidates were rejected.

## Pipeline

```mermaid
flowchart TD
  A["One pitch, pre-pitch information only"] --> B["Row features<br/>count, leverage, cycles"]
  A --> C["Season decomposition<br/>current-season form"]
  T[("Trackman 2019-2024")] --> D["League lookup by count state"]
  U["Team x pitcher success lookup"] --> F
  B --> F["111 features"]
  C --> F
  D --> F
  F --> G["LightGBM x5 seeds"]
  F --> H["CatBoost x5 seeds"]
  G --> I["Logistic regression meta-learner"]
  H --> I
  I --> P(["P(control success)"])
```

## What I learned

- **A better local score is not a better real score.** A validation design that looked more rigorous raised the local score for three versions while the leaderboard score fell. Since then, a candidate is adopted only after resubmission.
- **One holdout season is not representative.** Rolling holdouts over 2022, 2023 and 2024 rejected five candidates that would otherwise have been adopted.
- **Data you cannot join can still help.** Trackman logs share no player IDs with the competition data, but a league-level lookup by balls, strikes and outs added signal without breaking the leakage rules.
- **Outside code review caught real bugs,** including season information leaking into a lookup.
- **The biggest jump came from porting an idea** from a sister experiment: season decomposition, +72.34.

## Safeguards

- No information that is only known after the pitch, and every test row is predicted on its own.
- An AST check keeps the feature code identical across the training notebook, the inference notebook and `src/script.py`.
- A pre-submission script checks meta-learner balance, the prediction distribution and two local gates.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | Training and inference notebooks |
| `src/` | Inference entry point used in the submission |
| `docs/` | Data notes, diagnostics and the [detailed project notes](docs/PROJECT_NOTES.ko.md) (Korean) |
| `submissions/` | Submitted model archives by version |
| `ARCHIVE/` | Research notes from two sister experiments |

The competition data is not in this repository, so reproducing the training needs access to it. Steps are in the [project notes](docs/PROJECT_NOTES.ko.md).
