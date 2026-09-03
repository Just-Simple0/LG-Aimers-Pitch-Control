# R35 regime-safe calibration audit

`r35_regime_safe_calibration_audit_v1` is a read-only design audit for the
R35 probability regime. It is deliberately not a 2021--2023 candidate screen.
The only prediction input is the existing immutable
`r35_components_2020.npz`, whose manifest asserts that all four components
were fit with a 2019 cutoff. The audit joins those predictions to official
2020 train rows, restricts metrics to regular (`R`) games, and never reads test
rows or uses 2021--2024 outcomes for configuration.

## Fixed contract

- R35 is reconstructed with the fixed weights
  `base_lightgbm=0.10`, `pitcher_hgb=0.15`, `both_hgb=0.50`, and
  `r35_consensus=0.25`. No weights are fit here.
- Calibration uses ten fixed probability bins `[0,.1), ..., [.9,1]` and
  reports Brier, reliability, resolution, uncertainty, and the grouped-bin
  remainder.
- The 2020 schedule windows are fixed as early `May--June`, mid `July--August`,
  and late `September--October`. Early/late direction must be deterministic;
  no random split or observed-year threshold is allowed.
- Support/OOV uses fixed pitcher and batter history bins (`0`, `1--19`,
  `20--99`, `100--299`, `300--999`, `1000--2999`, `3000+`). Numeric-bin
  direction is reported only for available `li`, pitcher support, and batter
  support columns.
- Every component pair is reported. The audit never selects a best component,
  slice, threshold, blend weight, or test-distribution rule.

The preregistered signals are separate: R-only calibration plus early/late
stability, all-pair component disagreement, limited-support/OOV evidence, and
stable numeric-bin direction. A `go` signal only permits a separately
preregistered follow-up; it is not a screen, protected gate, package, or
submission decision. 2024 confirmation remains out of scope.

## Command and artifacts

Run after the user has approved the normal Docker build:

```bash
make phase2-r35-regime-safe-calibration-audit
```

The target writes under
`artifacts/phase2/r35_regime_safe_calibration_audit_v1/`:

- `design_manifest.json` — fixed input, bins, windows, thresholds, and output
  contract;
- `calibration_summary.csv` and `calibration_bins.csv` — R-only fixed-bin
  calibration/decomposition;
- `component_metrics.csv` and `component_disagreement.csv` — component and
  all-pair diagnostics;
- `support_metrics.csv`, `numeric_bin_metrics.csv`, and
  `numeric_stability.csv` — support/OOV and early/late direction tables;
- `audit_summary.json` and `report.md` — concise diagnostic result;
- `ledger_terminal.json` — deterministic terminal-row identity and append-only
  policy.

The command appends one deterministic `audit_terminal` row to the local
`results.tsv` ledger through the shared ledger API. Existing rows are never
rewritten; rerunning the same source hash is an idempotent no-op. Ledger
`keep` means that at least one preregistered follow-up signal is supported by
the 2020 diagnostic, not that any candidate was promoted.

Only targeted tests, `py_compile`, `git diff --check`, and a Make dry-run are
appropriate before this audit is approved. Do not run a development-fold
screen, full OOF, gate, package, submission, or 2024 confirmation as part of
this command.
