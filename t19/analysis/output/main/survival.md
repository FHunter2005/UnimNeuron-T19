**Rule lifetimes and survival**

| Stream | Variant | Budget | Runs | Rules created | Discarded | Retained new rules | Censored | KM median lifetime | Checkpoint survival | Min. checkpoint survival |
|---|---|---|---|---|---|---|---|---|---|---|
| Agrawal | FULL | 3 | 5 | 19550.4 ± 190.0 | 19550.4 ± 190.0 | 0.0 ± 0.0 | 3.0 ± 0.0 | 3.8 ± 1.3 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Agrawal | FULL | 5 | 5 | 19058.6 ± 259.6 | 19058.6 ± 259.6 | 0.0 ± 0.0 | 5.0 ± 0.0 | 14.0 ± 6.7 (1 not reached) | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Agrawal | FULL | 10 | 5 | 17311.2 ± 824.2 | 17301.2 ± 826.3 | 10.0 ± 4.3 | 10.0 ± 0.0 | 4531.0 ± 4438.8 (1 not reached) | 0.990 ± 0.003 | 0.900 ± 0.000 |
| Agrawal | FULL | 20 | 5 | 11326.0 ± 2141.3 | 11283.2 ± 2137.2 | 42.8 ± 9.1 | 20.0 ± 0.0 | 894.0 ± 1251.2 | 0.991 ± 0.001 | 0.949 ± 0.001 |
| Agrawal | FULL | ∞ | 5 | 121.2 ± 42.5 | 0.0 ± 0.0 | 121.2 ± 42.5 | 134.6 ± 43.7 | not reached (5/5) | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Agrawal | NO_W | 5 | 5 | 19058.6 ± 259.6 | 19058.6 ± 259.6 | 0.0 ± 0.0 | 5.0 ± 0.0 | 14.0 ± 6.7 (1 not reached) | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Elec2 | FULL | 3 | 1 | 9800.0 | 9800.0 | 0.0 | 3.0 | 3.0 | 1.000 | 1.000 |
| Elec2 | FULL | 5 | 1 | 9800.0 | 9800.0 | 0.0 | 5.0 | 8.0 | 1.000 | 1.000 |
| Elec2 | FULL | 10 | 1 | 4487.0 | 4485.0 | 2.0 | 10.0 | 144.0 | 0.995 | 0.900 |
| Elec2 | FULL | 20 | 1 | 553.0 | 466.0 | 87.0 | 20.0 | 63.0 | 0.945 | 0.700 |
| Elec2 | FULL | ∞ | 1 | 38.0 | 0.0 | 38.0 | 61.0 | not reached (1/1) | 1.000 | 1.000 |
| Elec2 | NO_W | 5 | 1 | 9800.0 | 9800.0 | 0.0 | 5.0 | 8.0 | 1.000 | 1.000 |

Counts are per run (mean ± sd over Agrawal seeds). Rules created / discarded: in scored steps. Retained new rules: created in scored steps and not discarded at once. Censored: alive at stream end. KM median lifetime: Kaplan–Meier median, in steps, over all rules that were ever retained (not reached = more than half survive to the end). Checkpoint survival: share of rules present at one checkpoint (end of warm-up, then every 500 scored observations) still present at the next.
