# H2 results

These results were produced by the H2 runner. Pilot and reduced runs are diagnostic only.

| Stream | Variant | Mode | Seed | Accuracy | Macro-F1 | Redundant pairs across blocks | Eligible comparisons | L1 effect |
|---|---|---|---:|---:|---:|---:|---:|---:|
| agrawal | FULL | pilot | 0 | 0.5375 | 0.4402 | 9 | 18 | -0.000027 |

Negative L1 effects favour H2. Accuracy and Macro-F1 effects are signed changes, not assumed losses.

- FULL: incomplete_or_duplicate_seed_set; p=None; H2 supported=None.
  Seed effects: no main runs.
  Missing seeds: [7, 17, 27, 37, 47]; insufficient contrast: []; duplicates: []; significance level: 0.05.
- NO_W: incomplete_or_duplicate_seed_set; p=None; H2 supported=None.
  Seed effects: no main runs.
  Missing seeds: [7, 17, 27, 37, 47]; insufficient contrast: []; duplicates: []; significance level: 0.05.
