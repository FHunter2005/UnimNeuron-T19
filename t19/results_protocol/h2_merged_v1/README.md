# Integrated H2 replay archive

This archive contains the pilot and 32 of the 36 protocol runs with the integrated
H2 recorder enabled. Each of the 32 comparable runs matches the published final
predictive metrics, confusion matrix, retained rule count and churn summary.

The manifests record `a0dfde7` as the checkout at run time, with `h2_enabled` set
to `true`. The integrated recorder and these outputs were subsequently published
in `d898172`. The manifests record Python 3.12.14, NumPy 2.5.2, River 0.26.1 and
SciPy 1.18.1 for this archive.

The four unbounded FULL runs absent from this archive are Agrawal seeds 27,
37 and 47 and the single Elec2 run. The manifests do not record a reason for
these omissions. Their original results are available under [`main/`](../main/)
and included in the [full scorecard](../../analysis/output/h4/scorecard.md).
The planned five-rule exclusion analysis is in the
[reference-budget H2 report](../h2/main_simple/H2_RESULTS.md).
