# H1 · Hidden structural activity

[The survival module](h1_survival.py) computes rule lifetimes, Kaplan–Meier
survival and survival across checkpoints. The [shared summariser](../scorecard/summarise.py)
writes these diagnostics alongside the predictive and structural results.

See the published [survival table](../scorecard/output/survival.md),
[Kaplan–Meier curves](../scorecard/output/survival_km.pdf), and
[structural activity by phase](../scorecard/output/phases_structure.md).
To regenerate them after a full run, use the run root from the
[reproduction guide](../REPRODUCE.md).

```powershell
python t19/scorecard/summarise.py --results t19/h4_outputs/m10-rerun/runs/main --out t19/h4_outputs/h1-rerun
python -m unittest t19.h1_hidden_activity.tests.test_survival -v
```
