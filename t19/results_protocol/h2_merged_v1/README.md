# Integrated H2 replay archive

This archive contains the pilot and all 36 protocol runs with the integrated H2
recorder enabled. All 36 match the published final metrics, confusion matrices,
retained rule counts and churn summaries under [main/](../main/).

| Runs | Checkout recorded in manifests | Python | NumPy | River | SciPy |
| --- | --- | --- | --- | --- | --- |
| All 36 plus the pilot, re-run on 10 Dec 2026 | c7b6fec | 3.11.4 | 2.2.6 | 0.27.0 | 1.17.1 |

These are the versions of the main runs. The replays were first published in d898172
(32 runs and the pilot: Python 3.12.14, NumPy 2.5.2, River 0.26.1, SciPy 1.18.1,
checkout a0dfde7) and 40adf54 (four unbounded FULL runs: Python 3.11.4, NumPy 2.3.4,
River 0.27.0, SciPy 1.15.2, checkout 8a4029e). Re-running them in the main-run
environment gave identical results, H2 effects and churn; only the manifests and the
run times in each `summary.json` changed.

See the [full scorecard](../../scorecard/output/scorecard.md) and the
[planned five-rule exclusion analysis](../../h2_redundancy/output/main_simple/H2_RESULTS.md).
