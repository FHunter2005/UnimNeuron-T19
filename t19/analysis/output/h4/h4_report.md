# H4 budget comparison

Assessment of the practical criteria in protocol section 9.

Protocol version: `m6-freeze`.
Config SHA-256: `1b65aeb95920854df1df7637715cde53286f982c1ac5c5ace71b03a45f2b5ef7`.

A positive gain means the larger budget has higher final cumulative Macro-F1.
A gain below the practical margin includes performance decreases; it is not proof of equivalence.
Means and differences use matched seeds only. Missing runs or redundancy coverage make the assessment incomplete.

| Stream | Budgets | Complete pairs | Mean F1 gain | Seeds below margin | Redundancy change | Churn change / 1,000 | Practical condition |
|---|---|---:|---:|---:|---:|---:|---|
| agrawal | 3 -> 5 | 5/5 | -0.001666 | 5 | -0.006325 | -49.676768 | False |
| agrawal | 5 -> 10 | 5/5 | -0.001794 | 5 | -0.004160 | -176.505051 | False |
| agrawal | 10 -> 20 | 5/5 | -0.009774 | 5 | -0.046923 | -604.898990 | False |
| agrawal | 20 -> unbounded | 5/5 | -0.006775 | 5 | -0.009287 | -1137.585859 | False |
| elec2 | 3 -> 5 | 1/1 | 0.091487 | 0 | 0.000000 | 0.000000 | False |
| elec2 | 5 -> 10 | 1/1 | -0.005808 | 1 | 0.000000 | -1084.285714 | False |
| elec2 | 10 -> 20 | 1/1 | 0.009723 | 1 | 0.001779 | -802.857143 | False |
| elec2 | 20 -> unbounded | 1/1 | -0.010211 | 1 | 0.010432 | -108.979592 | False |

## Assessments

- agrawal: Practical assessment: **not_supported**.
- elec2: Practical assessment: **descriptive_only**.

## Scope and unresolved protocol choices

- Elec2 is a single chronological replay and is descriptive only.
- No H4 p-values are calculated. The assessment uses section 9's practical rule. Section 10 mentions Wilcoxon without a specified H4 endpoint, null or choice of budget comparison.
- This analyzer consumes upstream metrics; it does not establish logger parity, verify model learning or independently reconstruct the streams.
- Redundancy in the project replay uses the H2 assessable-pair denominator. Blocks with fewer than two rules have share zero. Blocks with two or more rules and no assessable pairs are marked unavailable.
- Validated NO_W rows excluded from H4: 6.
