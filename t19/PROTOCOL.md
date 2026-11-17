# T19 Experimental Protocol (M6 freeze)

**Project:** Beyond Rule Count: a structural interpretability scorecard for evolving neuro-fuzzy classifiers
**Status:** DRAFT for team review. Target freeze: 20 November 2026.
**Freeze mechanism:** once approved, commit this file together with `t19/protocol_config.json`, then tag `protocol-m6-freeze`. After the tag, any change is logged in section 13 as a deviation.

Values marked **[PROPOSED]** were not fixed in the 13 November proposal. They were chosen here from the design alone, before any scorecard result exists, and need team sign-off. Everything else is taken from the proposal or from the preserved baseline code.

---

## 1. Baseline and variants

| Item | Specification |
|---|---|
| Reference model | `EvolvingNeuroFuzzyUnimSafe` ("Safe FULL"), `max_rules=5`. Source file unchanged. |
| Exploratory variant | Safe NO_W: stored feature weights set to 1, using the policy of `enforce_no_w` in `exp_ablation.py`. No directional hypothesis. |
| H4 sweep (phase 2) | Safe FULL with `max_rules` in {3, 5, 10, 20, None}. |
| Preserved baseline | `exp_sota_comparison.py`, `ENF_UnimNeuron_*.py`, `results_exp/`, `results_exp2/`, `t19/results_baseline/` are never edited. New code lives under `t19/`. |

**Hyperparameters (identical for every variant and budget except `max_rules`).** Copied from the baseline call in `exp_sota_comparison.py`:
`alpha_add=0.3`, `tau_merge=0.62`, `e=0.5`, `act_min_update=0.3`, `dist_safe_factor=3.0`, `forget_counts=0.99`, `min_rules_for_merge=5`, `min_support_for_merge=10`, `buffer_size_separability=200`, `random_state=0`.
The baseline also passes `safe_threshold=0.07`, `min_firing_for_update=0.05` and `drift_sensitivity=0.35`. The Safe constructor swallows these through `**kwargs` and never uses them, so they have no effect. We pass them anyway for parity with the baseline and state in the report that they are inert.

**Consequence of the budget on merging.** `_maybe_merge_last_rule` returns immediately when the rule count is at most `min_rules_for_merge` (5). With `max_rules` of 3 or 5, the budget evicts first, so merging is never reached. Merge events can only occur for budgets 10, 20 and unbounded. The logger records them as a separate event type.

## 2. Streams

| Stream | Specification |
|---|---|
| Elec2 | `river.datasets.Elec2`, first 10,000 observations, original order, no shuffling. Run once. |
| Agrawal | 20,000 observations. `ConceptDriftStream(stream=Agrawal(classification_function=0, seed=s), drift_stream=Agrawal(classification_function=2, seed=s+1000), position=2500, width=1000, seed=s)`. `balance_classes=False`, `perturbation=0.0`. |
| Agrawal seeds | s in {7, 17, 27, 37, 47}. Both variants and all budgets see the identical stream for a given s. |
| Pilot seed | s = 0 (not one of the main seeds). Pilot output is never pooled into main results. |

Stream positions are 0-based indices in the raw stream, called *absolute index t*. The Agrawal concept change is centred at t = 2500, so the transition runs over t = 2000..3000. For reporting, an Agrawal observation is **pre** if t < 2000, **transition** if 2000 <= t < 3000, and **post** if t >= 3000.

The pilot must confirm that the labels really change function. Compare the labels of the drift stream against a pure function-0 stream and a pure function-2 stream, before and after the transition. This check is a gate for the main run, not a tuning step.

## 3. Preprocessing and evaluation loop

1. Observations t = 0..199 are the **warm-up**. The model learns from them with `partial_fit`, and they are not predicted or scored.
2. Min-max scaling is fitted **only** on the warm-up (per feature minimum and maximum). **[PROPOSED]** Later values are clipped to [0, 1], and the fraction of clipped values per feature is logged. A zero range is replaced by 1.
3. From t = 200 onward, each observation is **predicted first, then learned** (prequential). The first scored prediction is made from a model that has already seen 200 observations.
4. Scored observations: Elec2 9,800, Agrawal 19,800.
5. Labels are mapped to integers 0 and 1.

Events that occur during the warm-up are logged and flagged `warmup=True`. They are excluded from all event counts, churn and H1.

## 4. Blocks and checkpoints

**[PROPOSED]** The scored period is divided into consecutive, non-overlapping **blocks of 500 scored observations**. Block b covers scored indices 500b to 500b+499, which is absolute t = 200+500b to 699+500b. A checkpoint is the end of each block.

- Elec2: 19 full blocks plus a final partial block of 300 observations.
- Agrawal: 39 full blocks plus a final partial block of 300 observations.
- The final partial block is reported descriptively but is excluded from H1, H2 and H3 block-based analyses.
- "Recent window" metrics use the most recent 500 scored observations.

## 5. Metrics

- **Accuracy and Macro-F1.** Cumulative (since the first scored observation) and recent-window (last 500). Macro-F1 is the unweighted mean of the per-class F1 over classes {0, 1}, with F1 = 0 when a class has no true or predicted positives.
- **Retained rule count** after every step (after budget enforcement and merging).
- **Churn per 1,000 scored observations** = (creations + removals) / scored observations x 1000. A rule created and discarded in the same step counts as one creation and one removal.
- **Feature-weight profiles.** Each rule's `w` vector is recorded at every checkpoint.
- **Rule purity, lifetime, checkpoint survival.** See sections 6 to 9.
- **Time.** Model time (`predict` + `partial_fit`) and observer/diagnostic time measured separately with `time.perf_counter`.
- **Rule IDs.** Each rule receives an integer ID at creation, never reused. A merge keeps the surviving older rule's ID. The absorbed rule is logged as a `merge_removal`.

**Event types** logged per step: `create_retained`, `create_discarded` (created and removed in the same step), `evict_prior` (a previously retained rule removed by the budget), `merge_removal`. A step in which a new rule is retained and an older rule is evicted is logged as `create_retained` plus `evict_prior` (a replacement).

**Lifetime** = steps from creation to removal. Rules alive at stream end are right-censored. **Checkpoint survival** at checkpoint c = fraction of the rules present at c that are still present at c+1.

## 6. H1: hidden structural activity

- A block has a **constant retained rule count** if the count after every step inside the block is the same value. **[PROPOSED]**
- **Primary criterion:** H1 is supported if at least one full 500-observation block has a constant retained rule count and contains at least one event of type `create_discarded`, `evict_prior` or `merge_removal`.
- **Reported separately:** the count of blocks satisfying the criterion when only `evict_prior` and `merge_removal` count (that is, excluding immediate create-and-discard). This shows whether support comes only from immediate discards.
- Also reported: event frequencies per type, lifetime distribution with censoring, and checkpoint survival.
- H1 is evaluated per stream and per seed. For Agrawal, report the number of seeds (out of 5) in which it holds.

## 7. H2: functional redundancy

All values **[PROPOSED]**.

- **Pair identification** uses the preceding block (500 scored observations) and every pair of rules alive at its end. A pair is **redundant** if both conditions hold:
  1. Pearson correlation of the two rules' activations over that block is at least 0.90. Undefined correlation (constant activation) means the pair is not eligible.
  2. Total variation distance between the two rules' normalized class histograms is at most 0.10.
- **Normalized contribution** of a rule = its mean share of the summed activation over the block.
- **Control rule** for a target rule: a rule that belongs to no redundant pair and whose normalized contribution is within 20% (relative) of the target's. If several qualify, take the closest. If none, the target is reported as "insufficient controls".
- **Evaluation block:** the next block. Only observations where the target, its partner and its control are all alive (same IDs) are used. A pair is analyzed only if at least 100 such observations exist, otherwise it is reported as ineligible.
- **Diagnostic exclusion:** shadow inference on the same observation with the target rule removed and the remaining contributions renormalized. The normal learning process is never modified.
- **Outcomes** per observation: L1 change in the class-score vector, and whether the predicted label changed. Aggregated per pair, then per run, as mean over pairs. Predictive-metric differences (accuracy, Macro-F1 on the shadow predictions) are reported too.
- **Test (Agrawal):** for each seed, the effect is (redundant-target outcome) minus (control outcome). H2 predicts it is negative. One exact one-sided Wilcoxon signed-rank test across the 5 seeds at alpha = 0.05. The smallest attainable one-sided p with n = 5 is 1/32 = 0.031, so the test can reject only if all 5 seeds have the same sign. Per-seed values are always shown.
- **Elec2:** descriptive only.
- Report lack of contrast explicitly when correlations are undefined, controls are missing, or too few pairs exist.

## 8. H3: purity and reliability

All values **[PROPOSED]**.

- **Pre-label record** at every scored step, before the label is used: for each rule its normalized activation (activation divided by the sum over rules), its purity (the largest share in its normalized stored class histogram), and its preferred class (the argmax of that histogram).
- **Strongly activated rule:** the rule with the largest normalized activation, provided that value is at least 0.5.
- **Rule correctness:** 1 if the strongly activated rule's preferred class equals the observed label, else 0. This is separate from the accuracy of the whole model.
- **Association:** the AUC of purity for separating correct from incorrect events (Mann-Whitney form), computed per run. Also report reliability by purity bin: below 0.7, 0.7 to 0.9, and at least 0.9, and report everything stratified by the rule's preferred class.
- **Inference (Agrawal):** per-seed AUC compared with 0.5, one exact one-sided Wilcoxon signed-rank test across the 5 seeds at alpha = 0.05. Observations and checkpoints within a run are not treated as independent repetitions.
- **Elec2:** descriptive, with AUC and a moving-block bootstrap 95% interval (block length 500, 1,000 resamples, seed 0).
- **Eligibility:** a run is reported as "insufficient contrast" if there are fewer than 200 strong-activation events, or if either class of correctness has fewer than 30 events. The threshold is not retuned in that case.

## 9. H4: accuracy-structure trade-off (phase 2)

All values **[PROPOSED]**.

- Compare consecutive budgets in the order 3, 5, 10, 20, None, with every other setting fixed.
- Report per budget: retained rule count, final cumulative Macro-F1, mean proportion of redundant rule pairs over blocks, and churn per 1,000 observations.
- **Practical margin:** a Macro-F1 gain below **0.01** (one percentage point of final cumulative Macro-F1).
- **Increased structure:** for the larger budget, the mean redundant-pair proportion is at least 0.05 higher (absolute), **or** churn per 1,000 is at least 25% higher and at least 1.0 events per 1,000 higher. The proportion of redundant pairs is taken as 0 when fewer than two rules exist.
- **Support for H4 (Agrawal):** at least one consecutive budget step where the mean Macro-F1 gain over seeds is below 0.01, the gain is below 0.01 in at least 4 of 5 seeds, and the increased-structure condition holds on the seed mean. Seeds are paired.
- **Elec2:** descriptive.
- If no step qualifies, report H4 as not supported. Do not adjust the margin afterwards.

## 10. Statistical analysis summary

- The unit of replication is the **run** (an Agrawal seed). The pairing key is the seed.
- All inferential tests are exact one-sided Wilcoxon signed-rank tests across the 5 seeds, alpha = 0.05, used for H2, H3 and H4 where stated. No multiple-testing correction is applied; the three hypotheses are separate pre-stated questions, and this is stated in the report.
- FULL versus NO_W is **exploratory and descriptive**: paired per-seed differences and effect sizes, no p-values, no claim of superiority.
- With n = 5 the tests have little power. Per-seed values are always shown next to any test.
- Elec2 is a single run: no variability estimate is possible, so no inference is made.

## 11. Repetitions and run matrix

| Phase | Runs |
|---|---|
| Pilot | Agrawal seed 0, FULL, budget 5 (plus parity checks). |
| Main | {FULL, NO_W} x {Agrawal seeds 7, 17, 27, 37, 47; Elec2 once} = 12 runs. |
| H4 sweep | FULL x budgets {3, 5, 10, 20, None} x {5 Agrawal seeds; Elec2 once} = 30 runs. The budget-5 runs are reused from the main phase. |

## 12. Pilot gates (checked before the freeze tag)

The pilot verifies mechanics only. Passing or failing a gate may fix a bug but may not change a threshold.

1. **Logging parity.** With the logger on versus off, predictions are identical at every step. The rule list (centers, sigmas, supports, `w`, class counts, in order) is exactly equal after every step (`np.array_equal`). It also equals a direct run of the unmodified baseline model.
2. **Immediate-removal accounting.** At every step, `retained_count_after = retained_count_before + creations - removals`, and every `create_discarded` event appears as both a creation and a removal.
3. **Shadow inference is side-effect free.** Model state is unchanged after diagnostic exclusions.
4. **Concept change present.** The label check in section 2 shows the function-0 to function-2 change.
5. **Eligibility.** The pilot produces some redundancy candidate pairs (H2) and some strong-activation events (H3). The counts are reported only to confirm the pipeline works. If they are low, say so in the report. Do not retune thresholds on this basis.

## 13. Reproducibility and deviations

- Environment pinned by `requirements-lock.txt`. Each run writes a manifest with the package versions, the git commit, the config hash and the seeds.
- All thresholds above live in `t19/protocol_config.json`, so the runner contains no hard-coded constants.
- Output goes to `t19/results_protocol/`, separate from every baseline folder.
- **Deviation log:** any change after the freeze tag is recorded here with the date, the reason, and whether the main results had been seen at the time. Results produced under a deviation are labelled as such.

| Date | Change | Reason | Results seen? |
|---|---|---|---|
| (none yet) | | | |
