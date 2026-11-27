# H2 results

These results were produced by the H2 runner. Pilot and reduced runs are diagnostic only.

| Stream | Variant | Mode | Seed | Accuracy | Macro-F1 | Redundant pairs across blocks | Eligible comparisons | L1 effect |
|---|---|---|---:|---:|---:|---:|---:|---:|
| agrawal | FULL | main | 17 | 0.5441 | 0.4494 | 37 | 57 | 0.000007 |
| agrawal | FULL | main | 27 | 0.5410 | 0.4294 | 43 | 71 | 0.000010 |
| agrawal | FULL | main | 37 | 0.5313 | 0.4614 | 7 | 12 | -0.000019 |
| agrawal | FULL | main | 47 | 0.5366 | 0.4405 | 34 | 66 | -0.000010 |
| agrawal | FULL | main | 7 | 0.5418 | 0.4351 | 0 | 0 | unavailable |
| agrawal | NO_W | main | 17 | 0.5440 | 0.4493 | 37 | 57 | 0.000034 |
| agrawal | NO_W | main | 27 | 0.5410 | 0.4295 | 43 | 71 | 0.000051 |
| agrawal | NO_W | main | 37 | 0.5317 | 0.4558 | 7 | 12 | -0.000099 |
| agrawal | NO_W | main | 47 | 0.5366 | 0.4479 | 34 | 66 | -0.000012 |
| agrawal | NO_W | main | 7 | 0.5411 | 0.4336 | 0 | 0 | unavailable |
| elec2 | FULL | main | None | 0.5900 | 0.5791 | 0 | 0 | unavailable |
| elec2 | NO_W | main | None | 0.6005 | 0.5701 | 0 | 0 | unavailable |

Negative L1 effects favour H2. Accuracy and Macro-F1 effects are signed changes, not assumed losses.

- FULL: insufficient_contrast; p=None; H2 supported=None.
  Seed effects: seed 7: None, seed 17: 6.704700657320849e-06, seed 27: 1.0163482871116912e-05, seed 37: -1.893171816003981e-05, seed 47: -9.534414793960243e-06.
  Missing seeds: []; insufficient contrast: [7]; duplicates: []; significance level: 0.05.
- NO_W: insufficient_contrast; p=None; H2 supported=None.
  Seed effects: seed 7: None, seed 17: 3.402888590932087e-05, seed 27: 5.1404009256417164e-05, seed 37: -9.915712813222086e-05, seed 47: -1.151366602660118e-05.
  Missing seeds: []; insufficient contrast: [7]; duplicates: []; significance level: 0.05.
