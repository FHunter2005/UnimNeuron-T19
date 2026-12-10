# T19 structural scorecard

Start with the [protocol](PROTOCOL.md), [reproduction guide](REPRODUCE.md)
and [data provenance](data/README.md). The [final scorecard](scorecard/output/scorecard.md)
and [indicator guide](scorecard/output/scorecard_indicators.md) summarise the 36
published runs. The [project proposal](paper/Project%20Proposal%2013-Nov%20Updated.pdf)
and manuscript material are in [paper/](paper/).

Run the commands below from the repository root in the pinned Python 3.11
environment. Use a fresh path in place of each example output directory.
Paths under `t19/h4_outputs/` are ignored by Git.

## Shared runner and baseline

[Common code](common/) contains the prequential runner, the stable-ID rule
logger, the parity check and the original-baseline wrapper. Raw run CSVs
such as `metrics.csv`, `events.csv`, `checkpoints.csv` and `h3_steps.csv`
require running the streams. Published manifests and JSON summaries are in
[results_protocol/](results_protocol/), with a separate [H2 replay archive](results_protocol/h2_merged_v1/README.md)
and [baseline results](results_baseline/).

```powershell
python t19/common/run_protocol.py --phase pilot --limit 600 --output-dir t19/h4_outputs/check
python t19/common/parity.py --limit 600
```

Use [the original dependency environment](../requirements-lock.txt) for
`python t19/common/run_baseline.py --mode prelim`. The latter runs the M3 baseline
and writes to `t19/results_baseline/prelim/`.

## H1 · Hidden structural activity

Do blocks with a constant retained rule count still contain structural events?
[The survival module](h1_hidden_activity/h1_survival.py) supplies the lifetime and
survival calculations. The [survival table](scorecard/output/survival.md),
[event counts by phase](scorecard/output/phases_structure.md) and
[rule-count and churn timeline](scorecard/output/timeline.pdf) are published.
The [H1 notes](h1_hidden_activity/README.md) give the rerun command.

## H2 · Functional redundancy

Does excluding a redundant rule affect the class scores less than excluding a
matched control? The [recorder](h2_redundancy/h2_redundancy.py),
[standalone runner](h2_redundancy/h2_run.py) and [analysis](h2_redundancy/h2_analysis.py)
produce the [published H2 report and comparison summaries](h2_redundancy/output/main_simple/).
Rerun the five-rule analysis into a fresh folder:

```powershell
python t19/h2_redundancy/h2_run.py --mode main --output-dir t19/h4_outputs/h2-rerun
```

## H3 · Purity and reliability

Is higher pre-label rule purity associated with higher predictive reliability
when a rule activates strongly? The [recorder](h3_purity_reliability/h3_recorder.py)
collects prequential diagnostics. The [exploratory script](h3_purity_reliability/h3_exploratory.py)
and [figure script](h3_purity_reliability/h3_figure.py) produce the published
[dominance tables and figure](h3_purity_reliability/output/).
Use the run folder from a full protocol replay to regenerate them:

```powershell
python t19/h3_purity_reliability/h3_exploratory.py --results t19/h4_outputs/m10-rerun/runs/main --out t19/h4_outputs/h3-rerun
python t19/h3_purity_reliability/h3_figure.py --table t19/h4_outputs/h3-rerun/h3_dominance_by_budget.csv
```

## H4 · Rule budget and trade-off

Does increasing the budget add churn or redundancy for a gain below the
prespecified Macro-F1 margin? The [replay](h4_budget_tradeoff/h4_redundancy_replay.py)
produces redundancy measurements. The [analyzer](h4_budget_tradeoff/h4_analysis.py)
applies the practical decision rule. The [H4 guide](h4_budget_tradeoff/README.md)
documents the replay and the [published results](h4_budget_tradeoff/output/).

```powershell
python t19/h4_budget_tradeoff/h4_analysis.py --input t19/h4_budget_tradeoff/output/run_summaries.csv --output t19/h4_outputs/h4-check
```

## Scorecard

[The summariser](scorecard/summarise.py) combines predictive results and
structural diagnostics. [The scorecard builder](scorecard/build_scorecard.py)
joins the structural, redundancy and activation tables. The
[reference-profile script](scorecard/reference_rule_profiles.py) compares the
retained-rule checkpoints in the five-rule runs. See the [published outputs](scorecard/output/)
and [regeneration steps](REPRODUCE.md).

```powershell
python t19/scorecard/build_scorecard.py --measurements t19/h4_budget_tradeoff/output/run_summaries.csv --output t19/h4_outputs/scorecard-check
```

## Tests

```powershell
python -m unittest discover -s t19 -t . -p "test_*.py" -v
```

Tests live alongside [common](common/tests/), [H1](h1_hidden_activity/tests/),
[H2](h2_redundancy/tests/), [H3](h3_purity_reliability/tests/),
[H4](h4_budget_tradeoff/tests/) and [scorecard](scorecard/tests/) code.

## Paper figures

[`paper/make_figures.py`](paper/make_figures.py) rebuilds three of the paper figures
(Figs. 1, 3 and 4) in [paper/figures/](paper/figures/) from the published scorecard
tables and the seed-17 prediction log in [paper/data/](paper/data/).
Fig. 2, [`paper/figures/h1_timeline.pdf`](paper/figures/h1_timeline.pdf), is the
budget timeline drawn by `budget_figure` in [the summariser](scorecard/summarise.py)
with the teal budget ramp. It needs the raw run CSVs, so regenerate it with the
`summarise.py` command in the [reproduction guide](REPRODUCE.md) after rerunning the
streams; it is written there as `budgets_timeline.pdf`. The colour rule shared by the
paper and the slides is in [paper/COLOURS.md](paper/COLOURS.md).

```powershell
python t19/paper/make_figures.py
```
