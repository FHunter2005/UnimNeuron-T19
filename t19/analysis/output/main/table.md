**Preliminary results (frozen protocol)**

| Stream | Variant | Budget | Runs | Acc | Macro-F1 | Majority acc | Pred. class 1 | Rules (final) | Creations /1000 | Churn /1000 | Discarded share | H1 primary | H1 strict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agrawal | FULL | 5 | 5 | 0.539 ± 0.005 | 0.443 ± 0.013 | 0.549 ± 0.003 | 0.864 ± 0.029 | 5 | 962.6 ± 13.1 | 1925.1 ± 26.2 | 1.000 ± 0.000 | 5/5 | 0/5 |
| Agrawal | NO_W | 5 | 5 | 0.539 ± 0.005 | 0.443 ± 0.011 | 0.549 ± 0.003 | 0.864 ± 0.025 | 5 | 962.6 ± 13.1 | 1925.1 ± 26.2 | 1.000 ± 0.000 | 5/5 | 0/5 |
| Elec2 | FULL | 5 | 1 | 0.590 | 0.579 | 0.568 | 0.407 | 5 | 1000.0 | 2000.0 | 1.000 | 1/1 | 0/1 |
| Elec2 | NO_W | 5 | 1 | 0.601 | 0.570 | 0.568 | 0.302 | 5 | 1000.0 | 2000.0 | 1.000 | 1/1 | 0/1 |

Agrawal: mean ± sd over seeds 7, 17, 27, 37, 47; Elec2: one run. Safe model. Creations and churn per 1,000 scored observations. H1: runs with at least one constant-count block of 500 containing a primary (any removal) / strict (evict_prior or merge_removal) event.
