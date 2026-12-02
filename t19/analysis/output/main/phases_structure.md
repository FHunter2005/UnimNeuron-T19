**Agrawal structural activity by phase**

| Variant | Budget | Churn/1000 pre | Churn/1000 transition | Churn/1000 post | Replacements/1000 pre | Replacements/1000 transition | Replacements/1000 post | Strict H1 blocks pre | Strict H1 blocks transition | Strict H1 blocks post |
|---|---|---|---|---|---|---|---|---|---|---|
| FULL | 3 | 1897.3 ± 77.4 | 1963.2 ± 35.3 | 1983.7 ± 12.6 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/20 | 0/10 | 0/165 |
| FULL | 5 | 1712.7 ± 160.1 | 1840.4 ± 84.0 | 1952.6 ± 12.5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/20 | 0/10 | 0/165 |
| FULL | 10 | 1373.8 ± 215.2 | 1734.8 ± 55.8 | 1789.1 ± 80.8 | 1.33 ± 1.60 | 0.60 ± 0.89 | 0.41 ± 0.15 | 3/18 | 0/8 | 1/154 |
| FULL | 20 | 132.1 ± 143.2 | 802.4 ± 588.7 | 1270.9 ± 236.0 | 1.56 ± 1.54 | 1.60 ± 3.05 | 1.87 ± 0.58 | 0/7 | 0/9 | 4/138 |
| FULL | ∞ | 8.2 ± 4.2 | 10.2 ± 4.1 | 5.7 ± 2.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/2 | 0/0 | 0/21 |
| NO_W | 5 | 1712.7 ± 160.1 | 1840.4 ± 84.0 | 1952.6 ± 12.5 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0/20 | 0/10 | 0/165 |

pre: t < 2000, transition: 2000 ≤ t < 3000, post: t ≥ 3000 (scored observations only; 1,800 / 1,000 / 17,000 observations). Mean ± sd over seeds. Replacements: removals of previously retained rules (evict_prior + merge_removal). Strict H1 blocks: constant-count blocks containing a replacement / all constant-count blocks, summed over seeds; a block belongs to the phase containing its midpoint.
