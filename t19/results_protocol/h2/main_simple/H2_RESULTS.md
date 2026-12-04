# H2 results

These results were produced by the H2 runner. Pilot and reduced runs are diagnostic only.

Budgets are shown separately. The planned seed test uses only the configured reference budget; other budgets are descriptive here.

| Stream | Variant | Mode | Seed | Budget | Accuracy | Macro-F1 | Redundant pairs across blocks | Eligible comparisons | Target L1 | Control L1 | L1 effect |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agrawal | FULL | main | 17 | 5 | 0.5441 | 0.4494 | 37 | 57 | 8.08047e-05 | 7.41e-05 | 6.7047e-06 |
| agrawal | FULL | main | 27 | 5 | 0.5410 | 0.4294 | 43 | 71 | 8.01813e-05 | 7.00178e-05 | 1.01635e-05 |
| agrawal | FULL | main | 37 | 5 | 0.5313 | 0.4614 | 7 | 12 | 0.000100757 | 0.000119689 | -1.89317e-05 |
| agrawal | FULL | main | 47 | 5 | 0.5366 | 0.4405 | 34 | 66 | 0.000885423 | 0.000894958 | -9.53441e-06 |
| agrawal | FULL | main | 7 | 5 | 0.5418 | 0.4351 | 0 | 0 | unavailable | unavailable | unavailable |
| agrawal | NO_W | main | 17 | 5 | 0.5440 | 0.4493 | 37 | 57 | 0.000411033 | 0.000377004 | 3.40289e-05 |
| agrawal | NO_W | main | 27 | 5 | 0.5410 | 0.4295 | 43 | 71 | 0.000407426 | 0.000356022 | 5.1404e-05 |
| agrawal | NO_W | main | 37 | 5 | 0.5317 | 0.4558 | 7 | 12 | 0.0005121 | 0.000611257 | -9.91571e-05 |
| agrawal | NO_W | main | 47 | 5 | 0.5366 | 0.4479 | 34 | 66 | 0.000457718 | 0.000469231 | -1.15137e-05 |
| agrawal | NO_W | main | 7 | 5 | 0.5411 | 0.4336 | 0 | 0 | unavailable | unavailable | unavailable |
| elec2 | FULL | main | None | 5 | 0.5900 | 0.5791 | 0 | 0 | unavailable | unavailable | unavailable |
| elec2 | NO_W | main | None | 5 | 0.6005 | 0.5701 | 0 | 0 | unavailable | unavailable | unavailable |

Target L1 and control L1 give the mean score changes for the two exclusions. Each eligible target–block comparison receives equal weight. The L1 effect is target L1 minus control L1. Negative effects favour H2. Accuracy and Macro-F1 effects are signed changes.

- FULL, reference budget 5: insufficient_contrast; p=None; H2 supported=None.
  Seed effects: seed 7: None, seed 17: 6.704700657320849e-06, seed 27: 1.0163482871116912e-05, seed 37: -1.893171816003981e-05, seed 47: -9.534414793960243e-06.
  Missing seeds: []; insufficient contrast: [7]; duplicates: []; significance level: 0.05.
- NO_W, reference budget 5: insufficient_contrast; p=None; H2 supported=None.
  Seed effects: seed 7: None, seed 17: 3.402888590932087e-05, seed 27: 5.1404009256417164e-05, seed 37: -9.915712813222086e-05, seed 47: -1.151366602660118e-05.
  Missing seeds: []; insufficient contrast: [7]; duplicates: []; significance level: 0.05.

## Exploratory activation and eligibility diagnostics

These diagnostics do not change H2 selection thresholds or establish H2 support. Only complete scored blocks contribute. Activations are measured before learning; future information is not used to construct current inputs or selections.

R is the actual rule count at prediction time, not the configured budget. Normalized contributions sum to one: their uniform baseline is 1/R. A lower normalized contribution alone does not demonstrate weaker raw activation. Concentration is the sum of squared normalized contributions (uniform: 1/R; single contributor: 1).

Pair counts are pair–block occurrences. A pair can supply two targets, and observations may recur across comparisons. Discovery counts include the last complete block, whose selections may have no following evaluation block. Partial evaluation blocks are reported separately and excluded from H2 effects.

### agrawal / FULL / main / seed 17 / budget 5

[Run summary](agrawal_FULL_seed_17/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.553472 | 0.555515 | 0.200747 | 0.200011 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 37 |
| discovery pairs pass both | 37 |
| discovery redundant targets | 60 |
| discovery targets with control | 60 |
| discovery targets without control | 0 |
| full block matched comparisons | 57 |
| eligible comparisons | 57 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 3 |

### agrawal / FULL / main / seed 27 / budget 5

[Run summary](agrawal_FULL_seed_27/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.553572 | 0.555509 | 0.200708 | 0.20001 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 43 |
| discovery pairs pass both | 43 |
| discovery redundant targets | 73 |
| discovery targets with control | 73 |
| discovery targets without control | 0 |
| full block matched comparisons | 71 |
| eligible comparisons | 71 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 2 |

### agrawal / FULL / main / seed 37 / budget 5

[Run summary](agrawal_FULL_seed_37/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.552663 | 0.555488 | 0.201033 | 0.200016 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 7 |
| discovery pairs pass both | 7 |
| discovery redundant targets | 14 |
| discovery targets with control | 14 |
| discovery targets without control | 0 |
| full block matched comparisons | 12 |
| eligible comparisons | 12 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 2 |

### agrawal / FULL / main / seed 47 / budget 5

[Run summary](agrawal_FULL_seed_47/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.617305 | 0.872667 | 0.281743 | 0.209279 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 34 |
| discovery pairs pass both | 34 |
| discovery redundant targets | 68 |
| discovery targets with control | 68 |
| discovery targets without control | 0 |
| full block matched comparisons | 66 |
| eligible comparisons | 66 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 2 |

### agrawal / FULL / main / seed 7 / budget 5

[Run summary](agrawal_FULL_seed_7/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.607453 | 0.823285 | 0.270307 | 0.206854 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 0 |
| discovery pairs pass both | 0 |
| discovery redundant targets | 0 |
| discovery targets with control | 0 |
| discovery targets without control | 0 |
| full block matched comparisons | 0 |
| eligible comparisons | 0 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 0 |

### agrawal / NO_W / main / seed 17 / budget 5

[Run summary](agrawal_NO_W_seed_17/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.981249 | 0.999631 | 0.204007 | 0.200315 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 37 |
| discovery pairs pass both | 37 |
| discovery redundant targets | 60 |
| discovery targets with control | 60 |
| discovery targets without control | 0 |
| full block matched comparisons | 57 |
| eligible comparisons | 57 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 3 |

### agrawal / NO_W / main / seed 27 / budget 5

[Run summary](agrawal_NO_W_seed_27/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.982145 | 0.999579 | 0.203782 | 0.200291 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 43 |
| discovery pairs pass both | 43 |
| discovery redundant targets | 73 |
| discovery targets with control | 73 |
| discovery targets without control | 0 |
| full block matched comparisons | 71 |
| eligible comparisons | 71 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 2 |

### agrawal / NO_W / main / seed 37 / budget 5

[Run summary](agrawal_NO_W_seed_37/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.97397 | 0.999391 | 0.205514 | 0.200467 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 7 |
| discovery pairs pass both | 7 |
| discovery redundant targets | 14 |
| discovery targets with control | 14 |
| discovery targets without control | 0 |
| full block matched comparisons | 12 |
| eligible comparisons | 12 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 2 |

### agrawal / NO_W / main / seed 47 / budget 5

[Run summary](agrawal_NO_W_seed_47/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.979678 | 0.999613 | 0.204294 | 0.200368 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 34 |
| discovery pairs pass both | 34 |
| discovery redundant targets | 68 |
| discovery targets with control | 68 |
| discovery targets without control | 0 |
| full block matched comparisons | 66 |
| eligible comparisons | 66 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 2 |

### agrawal / NO_W / main / seed 7 / budget 5

[Run summary](agrawal_NO_W_seed_7/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 19500 | 19500 | 0.983076 | 0.999437 | 0.203498 | 0.200288 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 390 |
| discovery pairs complete history | 390 |
| discovery pairs defined correlation | 390 |
| discovery pairs pass correlation | 0 |
| discovery pairs pass both | 0 |
| discovery redundant targets | 0 |
| discovery targets with control | 0 |
| discovery targets without control | 0 |
| full block matched comparisons | 0 |
| eligible comparisons | 0 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 0 |

### elec2 / FULL / main / seed None / budget 5

[Run summary](elec2_FULL_seed_original/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 9500 | 9500 | 0.518143 | 0.532015 | 0.205356 | 0.200086 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 190 |
| discovery pairs complete history | 190 |
| discovery pairs defined correlation | 190 |
| discovery pairs pass correlation | 0 |
| discovery pairs pass both | 0 |
| discovery redundant targets | 0 |
| discovery targets with control | 0 |
| discovery targets without control | 0 |
| full block matched comparisons | 0 |
| eligible comparisons | 0 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 0 |

### elec2 / NO_W / main / seed None / budget 5

[Run summary](elec2_NO_W_seed_original/run_summary.json)

| Actual R | Observations | Defined normalized observations | Mean raw activation | Mean maximum raw activation | Mean maximum contribution | Mean concentration | Uniform 1/R |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 9500 | 9500 | 0.645141 | 0.756116 | 0.23473 | 0.203689 | 0.2 |

| Eligibility stage or exclusion reason | Count |
|---|---:|
| discovery pairs total | 190 |
| discovery pairs complete history | 190 |
| discovery pairs defined correlation | 190 |
| discovery pairs pass correlation | 0 |
| discovery pairs pass both | 0 |
| discovery redundant targets | 0 |
| discovery targets with control | 0 |
| discovery targets without control | 0 |
| full block matched comparisons | 0 |
| eligible comparisons | 0 |
| insufficient joint observations | 0 |
| missing survival observations | 0 |
| undefined exclusion observations | 0 |
| matched targets without following block | 0 |
| partial block comparisons | 0 |
