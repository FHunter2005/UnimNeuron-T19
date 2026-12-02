**Rule lifetimes and survival**

| Stream | Variant | Budget | Runs | Rules created | Discarded | Retained new rules | Censored | KM median lifetime | Checkpoint survival | Min. checkpoint survival |
|---|---|---|---|---|---|---|---|---|---|---|
| Agrawal | FULL | 5 | 5 | 19058.6 ± 259.6 | 19058.6 ± 259.6 | 0.0 ± 0.0 | 5.0 ± 0.0 | 14.0 ± 6.7 (1 not reached) | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Agrawal | NO_W | 5 | 5 | 19058.6 ± 259.6 | 19058.6 ± 259.6 | 0.0 ± 0.0 | 5.0 ± 0.0 | 14.0 ± 6.7 (1 not reached) | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Elec2 | FULL | 5 | 1 | 9800.0 | 9800.0 | 0.0 | 5.0 | 8.0 | 1.000 | 1.000 |
| Elec2 | NO_W | 5 | 1 | 9800.0 | 9800.0 | 0.0 | 5.0 | 8.0 | 1.000 | 1.000 |

Counts are per run (mean ± sd over Agrawal seeds). Rules created / discarded: in scored steps. Retained new rules: created in scored steps and not discarded at once. Censored: alive at stream end. KM median lifetime: Kaplan–Meier median, in steps, over all rules that were ever retained (not reached = more than half survive to the end). Checkpoint survival: share of rules present at one checkpoint (end of warm-up, then every 500 scored observations) still present at the next.
