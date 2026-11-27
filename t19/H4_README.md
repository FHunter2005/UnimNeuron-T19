# H4 budget analysis

This is David's proposed analysis component for the T19 project. It consumes run
summaries from the future runner; it does not train a model or implement the
logger, H2 pair detection or H3. The input contract below still needs agreement
with the runner and H2 owners. The original model, protocol and baseline results
are unchanged.

## What the code does

- Reads thresholds and comparison order from `protocol_config.json`.
- Selects FULL and pairs Agrawal runs by seed for consecutive budgets.
- Applies the practical H4 criteria in protocol section 9.
- Reports Elec2 descriptively, without interpreting its single run as replicates.
- Exports normalized inputs, paired differences, comparisons, a report and plots.
- Marks artificial fixtures in every CSV, the report, JSON and all plot titles.

There are no experimental findings in this contribution. The demo constructs
numbers to exercise the pipeline; it runs neither Agrawal nor UnimNeuron.

## Proposed runner contract

Supply a UTF-8 CSV with one row per completed run, not one row per checkpoint.
Column names and stream/variant names are case-sensitive. Extra columns are
allowed but not used. Rows may be in any order.

| Column | Meaning |
|---|---|
| `data_kind` | `experimental` for actual completed experiments, or `synthetic_fixture` for artificial examples. Never mix kinds. This is an upstream declaration, not independent verification by the analyzer. |
| `protocol_sha256` | SHA-256 of the exact bytes of the JSON config used by the run. All rows must match the supplied config. |
| `stream` | `agrawal` or `elec2`. |
| `seed` | A configured main Agrawal seed; blank for Elec2. Pilot runs are excluded. |
| `variant` | `FULL` or `NO_W`. Valid NO_W rows are counted and excluded from H4. |
| `max_rules` | A configured integer budget as text, or `unbounded`. |
| `n_scored` | Scored observations excluding warm-up: currently 19,800 for Agrawal and 9,800 for Elec2. |
| `macro_f1` | Final cumulative binary Macro-F1 on scored observations, in [0,1]. Follow the zero-division convention in the protocol. |
| `retained_rules_final` | Actual retained rule count after the last observation, not the configured cap. |
| `mean_redundant_pair_share` | Arithmetic mean of the H4 redundant-pair shares over measured complete blocks, in [0,1]. Blank when no block can be measured. |
| `n_complete_blocks` | Number of full scored blocks, excluding the final partial block: currently 39 for Agrawal and 19 for Elec2. |
| `n_redundancy_blocks` | Number of those blocks with an available redundancy share. Report missing measurements rather than silently encoding them as zero. |
| `churn_per_1000` | 1,000 * (scored-period creations + removals) / `n_scored`. An immediate creation-and-discard contributes two events. Includes the final partial block; excludes warm-up. |

For the block redundancy metric, agree the following operational details with
the H2 owner before producing main results:

- Measure redundancy on the block used to identify pairs, using the existing
  correlation and class-distribution criteria in the config. H4 uses the pair
  measure; it does not require H2's exclusion/control experiment to succeed.
- Specify the rule population and denominator when rules appear or disappear
  within a block. Both must be consistent across seeds and budgets.
- The protocol assigns share zero to blocks with fewer than two rules. Those
  are measured zeros. When correlations are undefined with at least two rules,
  distinguish unavailable measurements from observed absence of redundancy.
- Average block shares equally, rather than pooling pair counts across blocks
  and thereby weighting large rule populations more heavily.

The analyzer reports incomplete redundancy coverage explicitly. It conservatively
withholds a final sweep assessment if runs or block measurements are missing;
it does not treat missing evidence as H4 being false. Partial paired differences
remain available descriptively.

A matching config hash does not by itself establish matching code, datasets or
environments. The runner's run manifests must retain these details and establish
the fairness of comparisons. Do not round summary metrics before export.

## Practical decision rule

For each adjacent budget pair in config order:

1. Compute larger-budget minus smaller-budget differences for each matched seed.
2. Require the mean Macro-F1 gain to be strictly below `macro_f1_margin`, and at
   least `min_seeds_below_margin` individual gains to be strictly below it.
3. Require either an increase in the seed-mean redundant-pair share of at least
   `redundancy_increase_abs`, or a churn increase meeting **both** the relative
   and absolute thresholds. Apply the relative threshold to the lower-budget
   seed-mean churn, not to an average of per-seed percentage changes.
4. Agrawal supports the practical H4 criterion if any adjacent pair qualifies,
   once the full sweep is available. Elec2 remains descriptive.

When lower-budget churn is zero, a positive increase must still reach the
absolute threshold. Threshold comparisons allow 1e-12 absolute numerical
round-off; this does not change the scientific margins. A performance decrease
also falls below the gain margin: this is "no meaningful gain", not a claim of
equivalence or a demonstrated plateau.

**Protocol question for M6:** section 10 also names an H4 Wilcoxon test, whereas
section 9 defines a practical criterion without its test endpoint, null or
choice across multiple budget comparisons. This component implements section 9
and produces no H4 p-values. Resolve the discrepancy with the team before
freezing the protocol; neither the protocol nor its thresholds are changed here.

## Run the artificial demonstration

From the repository root, using a Python environment with the project's
Matplotlib dependency installed:

```powershell
python t19/make_h4_demo.py --output t19/h4_outputs/demo_input.csv
python t19/analyze_h4.py --input t19/h4_outputs/demo_input.csv --output t19/h4_outputs/demo --allow-fixture
```

For tables and reports without Matplotlib, add `--no-plots`; the analysis core
and demo generator require only the Python standard library.

The output directory must be new or empty, and the demo generator does not
overwrite an existing input file. To repeat, use different input/output names.
Generated files under `t19/h4_outputs/` are ignored by Git.

## Analyze experimental summaries later

```powershell
python t19/analyze_h4.py --input t19/results_protocol/run_summaries.csv --output t19/h4_outputs/main
```

This command is for future integration: the upstream runner and its summary CSV
do not exist as part of this component. The default config is resolved relative
to the script, not the working directory. An alternative config can be supplied
with `--config path/to/protocol_config.json`.

Outputs:

- `selected_runs.csv`: validated FULL rows used by the analysis.
- `paired_effects.csv`: seed-level differences and missing-data status.
- `budget_comparisons.csv`: adjacent-budget criteria and paired means.
- `h4_report.md`: readable report, assumptions and unresolved protocol question.
- `analysis.json`: assessments, thresholds, input/config/source hashes and the
  analyzer's Git HEAD. The source hash also identifies uncommitted code changes.
- `budget_scorecard_<stream>.png/.pdf`: predictive metrics, actual final rule
  count, redundancy and churn by budget.
- `tradeoffs_<stream>.png/.pdf`: Macro-F1 against redundancy and churn. Small
  points are individual runs; outlined points are available-run means. These are
  descriptive plots, without confidence intervals or a claimed Pareto frontier.

Plot means use available runs at each budget and show their counts. With an
incomplete sweep, these means may involve different seed sets; only the CSV
paired comparisons are suitable for matched comparisons.

## Checks

```powershell
python -m unittest discover -s t19/tests -p "test_h4_analysis.py" -v
```

The checks cover seed pairing, decision thresholds, missing runs, incomplete
redundancy coverage, duplicate runs, config mismatches, fixture separation,
Elec2 handling and the command-line report output.

## Integration and contribution

First agree this input contract with the runner/H2 owners. Then connect their
actual summaries, inspect paired effects, and write the interpretation from
executed experiments. Everyone should be able to explain the distinction
between a budget cap, retained count, redundancy and churn.

This component was prepared with AI assistance. David should review and
understand the code before committing it under his identity. Creating this
component does not claim that the other team members' modules are implemented.
