# T19 structural scorecard

| Stream | Variant | Limit | Macro-F1 | Final rules | Churn | Immediate discards | Retained removals | Survival | Redundancy (%) | Top to uniform |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Agrawal | FULL | 3 | 0.445 ± 0.013 | 3 | 1974.8 | 987.4 | 0.0 | 1.000 | 6.84 | 1.001 |
| Agrawal | FULL | 5 | 0.443 ± 0.013 | 5 | 1925.1 | 962.6 | 0.0 | 1.000 | 6.21 | 1.001 |
| Agrawal | FULL | 10 | 0.441 ± 0.011 | 10 | 1748.6 | 873.8 | 0.5 | 0.990 | 5.79 | 1.453 |
| Agrawal | FULL | 20 | 0.432 ± 0.014 | 20 | 1143.7 | 569.9 | 1.8 | 0.991 | 1.10 | 1.402 |
| Agrawal | FULL | unbounded | 0.425 ± 0.013 | 134.6 | 6.1 | 0.0 | 0.0 | 1.000 | 0.17 | 1.324 |
| Agrawal | NO_W | 5 | 0.443 ± 0.011 | 5 | 1925.1 | 962.6 | 0.0 | 1.000 | 6.21 | 1.005 |
| Elec2 | FULL | 3 | 0.488 | 3 | 2000.0 | 1000.0 | 0.0 | 1.000 | 0.00 | 1.027 |
| Elec2 | FULL | 5 | 0.579 | 5 | 2000.0 | 1000.0 | 0.0 | 1.000 | 0.00 | 1.029 |
| Elec2 | FULL | 10 | 0.573 | 10 | 915.7 | 457.7 | 0.2 | 0.995 | 0.00 | 1.616 |
| Elec2 | FULL | 20 | 0.583 | 20 | 112.9 | 47.6 | 8.9 | 0.945 | 0.18 | 1.580 |
| Elec2 | FULL | unbounded | 0.573 | 61 | 3.9 | 0.0 | 0.0 | 1.000 | 1.22 | 1.504 |
| Elec2 | NO_W | 5 | 0.570 | 5 | 2000.0 | 1000.0 | 0.0 | 1.000 | 0.00 | 1.183 |

Agrawal uses five seeds and Elec2 is one descriptive replay. Macro-F1 is mean and sample SD where applicable. Churn, immediate discards and retained removals are per 1,000 scored observations. An immediate discard counts once in the discard column and twice in churn. Survival is mean checkpoint survival. Redundancy is the mean block share of assessable pairs flagged as redundant. Top to uniform is the median of run-level medians of the top activation divided by the uniform reference.

[What each indicator measures](scorecard_indicators.md)
