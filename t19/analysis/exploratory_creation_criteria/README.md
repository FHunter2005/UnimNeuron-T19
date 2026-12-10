# Exploratory, post-results analyses (10 Dec 2026)

Not part of the frozen protocol (`protocol-m6-freeze`). Both analyses only read the
model; no definition, threshold, model setting or H1–H4 verdict changed. H3 remains
"not testable". Recorded in the change log of `t19/PROTOCOL.md` (section 13).

## 1. Rule-creation criterion (`creation_criteria.py`)

`_update_one` creates a rule when either
- **range**: the observation's Chebyshev distance to the global mean lies outside the
  [min, max] range of the rule centres' distances (`range_low` / `range_high`), or
- **distance** (`far`): otherwise, the nearest rule is at Chebyshev distance >= sigma_g.

The code tests the range criterion first; for range creations we also record whether
the distance criterion would have held. One more instance-level wrapper sits on top of
the `RuleObserver` wrapper of `_create_rule` and recomputes the same quantities as
`_update_one` (it asserts that the sigma passed equals the recomputed sigma_g). The
model source is unchanged.

All 36 main/sweep configurations were re-run without H2 (Python 3.11.2, NumPy 2.2.6,
River 0.27.0, SciPy 1.17.1). Every run matched the frozen runs in
`t19/results_protocol/main` (final metrics, confusion matrix, full churn summary,
clipping, label check; `output/parity.csv`), and the 14 earlier `h3_steps.csv`
records were identical.

## 2. H3 sensitivity (`analyse.py`)

Per-run AUC of the top rule's pre-label purity for top-rule correctness
(preferred class == label), from the same `h3_steps.csv` records: with no 0.5
threshold, and restricted to steps where the top normalized activation is >= 1.5/R.
95% block-bootstrap intervals (block 500, 1000 resamples, seed 0) and an exact
one-sided Wilcoxon test over the five Agrawal seeds (exploratory, uncorrected).

## Reproduce (from the repo root)

    python t19/analysis/exploratory_creation_criteria/creation_criteria.py   # ~1 h, writes t19/results_protocol/exploratory_creation_criteria/
    python t19/analysis/exploratory_creation_criteria/analyse.py             # writes output/*.csv

## Outputs (`output/`)

- `parity.csv`: re-run vs frozen runs
- `criteria_per_run.csv`, `criteria_by_budget.csv`, `criteria_by_phase_agrawal.csv`
- `h3_auc_per_run.csv`, `h3_auc_by_budget.csv`
