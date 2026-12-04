# Reproducing the T19 results

The protocol and settings are recorded in [PROTOCOL.md](PROTOCOL.md) and
[protocol_config.json](protocol_config.json). The tag `protocol-m6-freeze` marks
the locked configuration. Use the repository checkout containing the final
analysis and the published output folders listed below. The
[data provenance](data/README.md) documents the two input streams.

## Environment

Use Python 3.11. The published baseline-variant and budget runs record Python
3.11.4, NumPy 2.2.6, River 0.27.0 and SciPy 1.17.1 in their manifests. The H4
replay reproduced the published confusion matrices, final rule counts and churn
using Python 3.11.2 with the same NumPy and River versions. Install the pinned
T19 dependencies with the commands below. The root `requirements-lock.txt`
belongs to the earlier UnimNeuron environment and pins River 0.26.1.

From the repository root, in PowerShell:

```powershell
py -3.11 -m venv .venv
$t19Python = '.\.venv\Scripts\python.exe'
& $t19Python -m pip install -r t19/requirements-reproduction.txt
& $t19Python -m pip check
```

On macOS or Linux, create the environment with `python3.11 -m venv .venv` and
use `./.venv/bin/python` in place of `& $t19Python`. Set shell variables without
the leading `$` or spaces around `=` (for example, `out='t19/h4_outputs/m10'`).
Git is needed for the tests that compare the baseline source against `baseline-original`.
River fetches Elec2 on first use and then reads it from its local dataset cache.

## Rebuild the scorecard from the saved evidence

This route uses the published measurement tables. It rebuilds the H4 decision,
the final scorecard, the LaTeX table and the structural activity figure without
rerunning the streams. The output directories should be new.

```powershell
$out = 't19/h4_outputs/m10'
$measured = 't19/analysis/output/h4/run_summaries.csv'
& $t19Python t19/analyze_h4.py --input $measured --output "$out/h4"
& $t19Python t19/analysis/build_scorecard.py --measurements $measured --output "$out/scorecard"
```

Expected H4 assessment: `not_supported` for Agrawal and `descriptive_only` for
Elec2. The scorecard contains 36 runs in 12 groups. Published inputs and results:

| Area | Files |
| --- | --- |
| H1 and predictive results | [Per-run metrics](analysis/output/main/runs.csv), [survival](analysis/output/main/survival.md) |
| H2 | [Reference-budget report with exclusion results and exploratory diagnostics](results_protocol/h2/main_simple/H2_RESULTS.md) |
| H3 | [Activation by budget](analysis/output/h3/h3_dominance_by_budget.csv), [per-run activation](analysis/output/h3/h3_dominance_per_run.csv) |
| H4 and final scorecard | [Paired budget comparisons](analysis/output/h4/budget_comparisons.csv), [scorecard](analysis/output/h4/scorecard.md), [indicator guide](analysis/output/h4/scorecard_indicators.md), [figure](analysis/output/h4/activity_by_budget.pdf) |
| Reference-budget profiles | [Rule changes and activation dominance](analysis/output/main/reference_profiles/reference_rule_profiles.csv), [feature weights](analysis/output/main/reference_profiles/reference_feature_weights.csv), [LaTeX table](analysis/output/main/reference_profiles/reference_rule_profiles.tex) |

The [integrated H2 replay archive](results_protocol/h2_merged_v1/README.md) contains
32 matching main and budget runs plus the pilot. Use the reference-budget H2
report for the planned exclusion analysis and the full 36-run tables above for
the H4 assessment and scorecard. The archive documents its environment and the
four unbounded runs for which it has no replay summary.

## Rerun the streams

Run the pilot, the 12 main runs and the 24 additional FULL budget runs into a
fresh output root. The sweep reuses the budget-five runs from the main phase.
The shared runner now enables H2 by default. The commands below use `--no-h2`
for the original protocol runs and run the standalone H2 analysis at the
reference budget to produce the H2 report. Omit `--no-h2` when collecting the
shared runner's additional H2 diagnostics.

```powershell
$out = 't19/h4_outputs/m10-rerun'
& $t19Python t19/run_protocol.py --phase pilot --no-h2 --output-dir "$out/runs"
& $t19Python t19/run_protocol.py --phase main --no-h2 --output-dir "$out/runs"
& $t19Python t19/run_protocol.py --phase sweep --no-h2 --output-dir "$out/runs"
& $t19Python t19/analysis/summarise.py --results "$out/runs/main" --out "$out/h1"
& $t19Python t19/run_h2.py --mode main --output-dir "$out/h2"
& $t19Python t19/h3_exploratory.py --results "$out/runs/main" --out "$out/h3"
& $t19Python t19/h3_figure.py --table "$out/h3/h3_dominance_by_budget.csv"
& $t19Python t19/analysis/reference_rule_profiles.py --results "$out/runs/main" --out "$out/profiles"
```

The reference-profile script uses the end of warm-up and each complete scored
checkpoint in the 12 five-rule runs. Counts record retained IDs whose centers,
histograms or weights differ from their warm-up values at an observed checkpoint.
Activation dominance uses all scored observations in each of those runs.

To regenerate the H4 redundancy measurements, run the replay below. It checks
against the published confusion matrices, final rule counts and block churn.
It uses the same fixed redundancy thresholds as H2 and writes the redundancy
measurements for each complete block. This step replays the 36 runs independently.

```powershell
& $t19Python t19/measure_h4_redundancy.py --workers 4 --output "$out/replay"
& $t19Python t19/analyze_h4.py --input "$out/replay/run_summaries.csv" --output "$out/h4"
& $t19Python t19/analysis/build_scorecard.py --measurements "$out/replay/run_summaries.csv" --structure "$out/h1/runs.csv" --activation "$out/h3/h3_dominance_per_run.csv" --output "$out/scorecard"
```

H3 yielded insufficient contrast at the fixed 0.5 threshold. The exploratory
activation comparison describes top-rule dominance relative to a uniform share
and leaves the original eligibility criterion in place. H4 uses the practical
decision rule in protocol section 9. The analysis reports no H4 p-value because
section 10 does not specify the endpoint and comparison for that test.

## Quick check

```powershell
& $t19Python -m unittest discover -s t19/tests -v
& $t19Python t19/run_protocol.py --phase pilot --limit 1200 --output-dir t19/h4_outputs/m10-smoke
```

The reduced run checks the environment and writes to `smoke/`. Use the
full-length commands above for reportable results.
