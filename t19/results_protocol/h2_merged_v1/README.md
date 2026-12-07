# Integrated H2 replay archive

This archive contains the pilot and all 36 protocol runs with the integrated H2
recorder enabled. All 36 match the published final metrics, confusion matrices,
retained rule counts and churn summaries under [main/](../main/).

| Runs | Checkout recorded in manifests | Python | NumPy | River | SciPy |
| --- | --- | --- | --- | --- | --- |
| Original 32 plus the pilot, published in d898172 | a0dfde7 | 3.12.14 | 2.5.2 | 0.26.1 | 1.18.1 |
| Four unbounded FULL runs, added in 40adf54 | 8a4029e | 3.11.4 | 2.3.4 | 0.27.0 | 1.15.2 |

The four later replays cover Agrawal seeds 27, 37 and 47 and the Elec2 stream.
See the [full scorecard](../../scorecard/output/scorecard.md) and the
[planned five-rule exclusion analysis](../../h2_redundancy/output/main_simple/H2_RESULTS.md).
