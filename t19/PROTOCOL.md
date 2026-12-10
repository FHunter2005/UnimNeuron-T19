# T19 Experimental Protocol

Beyond Rule Count: a structural interpretability scorecard for evolving neuro-fuzzy classifiers.
Frozen 27 November 2026 (tag protocol-m6-freeze), before any main-evaluation run. Any later change is recorded in section 13.

## 1. Models

- Reference: the Safe model (`EvolvingNeuroFuzzyUnimSafe`) with `max_rules=5`, called FULL. Its source file is never changed.
- Exploratory variant: NO_W, which sets every stored feature weight to 1 after each learning step, as `enforce_no_w` does in `exp_ablation.py`. We make no claim about which variant is better.
- Budget sweep (phase 2): FULL with `max_rules` of 3, 5, 10, 20 and unbounded.
- Everything else is identical across variants and budgets. We use the hyperparameters of the baseline call in `exp_sota_comparison.py`: `alpha_add=0.3`, `tau_merge=0.62`, `e=0.5`, `act_min_update=0.3`, `dist_safe_factor=3.0`, `forget_counts=0.99`, `min_rules_for_merge=5`, `min_support_for_merge=10`, `buffer_size_separability=200`, `random_state=0`.
- The baseline also passes `safe_threshold`, `min_firing_for_update` and `drift_sensitivity`. The Safe constructor ignores them, so they have no effect. We pass them anyway to match the baseline.
- Merging only happens when a model holds more than 5 rules. With a budget of 3 or 5 it never happens, so merge events can only appear at budgets 10, 20 and unbounded.
- The baseline code and results (`exp_sota_comparison.py`, `ENF_UnimNeuron_*.py`, `results_exp/`, `results_exp2/`, `t19/results_baseline/`) are not edited.

## 2. Streams

- Elec2: the first 10,000 observations in their original order, run once.
- Agrawal: 20,000 observations, generated with seeds 7, 17, 27, 37 and 47. Class depends on function 0 at first and on function 2 later, with the change centred at observation 2,500 and a width of 1,000. Both generators use the same seed plus an offset of 1,000 for the second, and `balance_classes` and `perturbation` stay at their defaults. Both variants see identical data for a given seed.
- Stream positions are 0-based. For reporting, Agrawal observations before 2,000 are "pre", 2,000 to 2,999 "transition", and 3,000 onward "post".
- The pilot uses seed 0, which is not one of the five main seeds. Its results are never pooled with the main runs.
- The ConceptDriftStream mixing seed (which generator each observation comes from) equals the run seed. It is recorded in each run's manifest.
- river blends the two concepts with a sigmoid, so the "pre" phase is about 98% function 0 and "post" about 99.8% function 2. The label check compares each label with its own generator's function.

## 3. Preprocessing and evaluation loop

- The first 200 observations are a warm-up. The model learns from them, but they are not predicted or scored.
- Min-max scaling is fitted on the warm-up only. Later values are clipped to [0, 1], and the fraction clipped is logged. A feature with zero range in the warm-up uses a range of 1.
- From observation 200 on, each observation is predicted first and then used for learning.
- Labels are mapped to 0 and 1.
- That leaves 9,800 scored observations for Elec2 and 19,800 for Agrawal.
- Events during the warm-up are logged but excluded from event counts, churn and H1.

## 4. Blocks and checkpoints

The scored period is split into consecutive blocks of 500 scored observations. Each block end is a checkpoint. The last block, which is shorter than 500, is reported descriptively and left out of the block-based analyses. "Recent" metrics use the last 500 scored observations.

## 5. Metrics

- Accuracy and Macro-F1, both cumulative and over the recent window. Macro-F1 is the mean of the two class F1 scores, with F1 set to 0 when a class has no true or predicted positives.
- Retained rule count after every step.
- Churn per 1,000 scored observations: creations plus removals. A rule created and discarded in the same step counts as one of each.
- Feature weights of each rule at every checkpoint.
- Rule purity, lifetime and checkpoint survival (see below).
- Model time and observer/diagnostic time, measured separately.

Every rule gets an integer ID when it is created and IDs are never reused. A merge keeps the older rule's ID. Four event types are logged:

- create_retained: a new rule that stays.
- create_discarded: a new rule removed in the step it was created.
- evict_prior: a previously retained rule removed because of the budget.
- merge_removal: a rule absorbed into an older one.
- merges are flagged absorbed_not_newest when the absorbed rule is not the most recently created one (possible after an eviction at budgets above 5).

When a new rule is kept and an older one is evicted in the same step, that is a replacement and is logged as create_retained plus evict_prior.

A rule's lifetime runs from its creation to its removal. Rules still present at the end of the stream are censored. Checkpoint survival is the share of rules present at one checkpoint that are still present at the next.

## 6. H1: hidden structural activity

A block has a constant rule count if the retained count after every step in the block is the same. H1 holds if at least one full block with a constant count contains a create_discarded, evict_prior or merge_removal event. We also report how many blocks qualify when create_discarded is left out, to show whether support comes only from immediate discards. Event frequencies, lifetimes and survival are reported per stream and per seed. For Agrawal we report in how many of the 5 seeds H1 holds.

From the pilot smoke run, we expect almost all events at budget 5 to be create_discarded, so the strict count may be zero. This is stated before the main evaluation.

## 7. H2: functional redundancy

Pairs are found on one block and tested on the next.

- A pair is redundant if the Pearson correlation of the two rules' activations over the block is at least 0.90 and the total variation distance between their normalized class histograms is at most 0.10. A constant activation makes the correlation undefined, and the pair is not eligible.
- A rule's normalized contribution is its mean share of the total activation over the block.
- The control for a rule is a rule that belongs to no redundant pair and whose normalized contribution is within 20% of the target's. If several qualify, we take the closest. If none does, the target is reported as having insufficient controls.
- In the evaluation block we use only observations where the target, its partner and its control are all still present, and we need at least 100 of them. Otherwise the pair is reported as ineligible.
- Each exclusion is a shadow prediction with the rule removed and the remaining contributions renormalized. The normal learning process is not touched.
- Outcomes are the L1 change in the class scores, the share of changed predictions, and the difference in accuracy and Macro-F1.
- For Agrawal, the effect for each seed is the redundant-rule outcome minus the control outcome, and H2 predicts it is negative. We test it with an exact one-sided Wilcoxon signed-rank test across the 5 seeds at 0.05. With 5 seeds the smallest possible p-value is 1/32 = 0.031, so the test can only reject if all 5 seeds have the same sign. Elec2 is descriptive.
- Undefined correlations, missing controls and too few pairs are reported as lack of contrast.

## 8. H3: purity and reliability

- Before each label is used, we record every rule's normalized activation, its purity (the largest share in its class histogram) and its preferred class (the class with that share).
- A rule is strongly activated if it has the largest normalized activation and that value is at least 0.5.
- The rule is correct if its preferred class matches the observed label. This is separate from the accuracy of the whole model.
- The association is the AUC of purity for separating correct from incorrect events, computed per run. We also show reliability for purity below 0.7, from 0.7 to 0.9, and 0.9 or higher, and split everything by preferred class.
- For Agrawal we compare the per-seed AUC with 0.5 using the same exact one-sided Wilcoxon test across the 5 seeds. Observations and checkpoints inside a run are not treated as independent repetitions.
- For Elec2 we report the AUC with a 95% moving-block bootstrap interval (blocks of 500, 1,000 resamples, seed 0).
- A run is reported as insufficient contrast if it has fewer than 200 strong-activation events or fewer than 30 events in either the correct or incorrect group. We do not change the threshold in that case.

## 9. H4: accuracy and structure (phase 2)

We compare consecutive budgets in the order 3, 5, 10, 20, unbounded, with everything else fixed. For each budget we report the retained rule count, final cumulative Macro-F1, the mean share of redundant rule pairs over blocks, and churn per 1,000 observations.

- The practical margin is a Macro-F1 gain below 0.01.
- Structure counts as increased if the larger budget has at least 0.05 more redundant pairs on average (absolute), or churn that is at least 25% higher and at least 1.0 events per 1,000 higher. The redundant share is taken as 0 when fewer than two rules exist.
- H4 is supported on Agrawal if at least one consecutive step has a mean Macro-F1 gain below 0.01 across seeds, a gain below 0.01 in at least 4 of the 5 seeds, and increased structure on the seed average. Seeds are paired.
- Elec2 is descriptive. If no step qualifies, H4 is reported as not supported, and we do not adjust the margin afterwards.

## 10. Statistics

- The unit of replication is the Agrawal seed, and seeds are the pairing key.
- The tests for H2, H3 and H4 are exact one-sided Wilcoxon signed-rank tests across the 5 seeds at 0.05, with no multiple-testing correction. They are three separate questions stated in advance.
- See the H4 implementation decision in §13. The final H4 assessment uses the practical rule in §9.
- FULL versus NO_W is descriptive only: per-seed paired differences and effect sizes, with no p-values.
- With 5 seeds the tests have little power, so per-seed values are always shown next to any test.
- Elec2 is a single run, so we make no inference from it.

## 11. Runs

- Pilot: Agrawal seed 0, FULL, budget 5.
- Main: FULL and NO_W on the 5 Agrawal seeds and on Elec2, which is 12 runs.
- Budget sweep: FULL at budgets 3, 5, 10, 20 and unbounded on the same streams, which is 30 runs. The budget-5 runs are reused from the main phase.

## 12. Pilot checks

The pilot checks mechanics only. A failed check may lead to a bug fix, but never to a changed threshold.

1. Logging parity: with the logger on and off, predictions and the full rule state are identical at every step, and match a run of the unmodified baseline model.
2. Accounting: at every step, the retained count after equals the count before plus creations minus removals, and each create_discarded event appears as both a creation and a removal.
3. Shadow predictions leave the model state unchanged.
4. The Agrawal labels follow function 0 before the transition and function 2 after it.
5. The pilot produces some redundant-pair candidates (H2) and strong-activation events (H3). The counts only confirm the pipeline works, and we do not retune thresholds if they are low.

## 13. Reproducibility and changes

- The T19 reproduction environment is pinned in [`requirements-reproduction.txt`](requirements-reproduction.txt). The [reproduction guide](REPRODUCE.md) explains how it relates to the original `requirements-lock.txt`. The protocol runner saves package versions, git commit, config hash and seeds in each run manifest.
- All thresholds live in `protocol_config.json`, so the runner has no hard-coded constants.
- Outputs go to `t19/results_protocol/`, separate from every baseline folder.
- Any change after the freeze tag is recorded below with its date, reason, and whether main results had been seen. Results produced after a change are labelled as such.

| Date | Change | Reason | Results seen? |
|---|---|---|---|
| 2 Dec 2026 | Added rule snapshots at each checkpoint (`checkpoints.csv`) and per-rule lifetimes (`lifetimes.csv`) to the logger and runner; added `survival.py` for Kaplan–Meier and checkpoint survival. No definition, threshold or model setting changed. | §5 already specifies feature weights at every checkpoint, rule lifetimes with censoring, and checkpoint survival, but these were not yet implemented when the main runs were made. | Yes (main runs) |
| 2 Dec 2026 | Added an exploratory H3 analysis of top normalized activation relative to the uniform share `1 / n_rules` across rule budgets (`95c1237`). The threshold and eligibility criteria in §8 were retained. | The main results had insufficient contrast to evaluate the prespecified association. The new analysis describes how concentrated rule activation is for each budget. | Yes (main runs) |
| 4 Dec 2026 | Applied the practical H4 decision rule in §9 and reported no H4 p-value (`ccc7baf`). The frozen wording of §10 is retained above for the record. | §10 mentions Wilcoxon without specifying the H4 endpoint, null hypothesis or budget contrast. The margins and budget comparisons in §9 were retained. | Yes (main and budget runs) |
| 4–7 Dec 2026 | Added H2-enabled replays of the 36 main/sweep conditions. The manifests originally recorded Python 3.12.14 and River 0.26.1 for the first 32 replays, and Python 3.11.4 and River 0.27.0 for the final four unbounded replays (superseded on 10 Dec, see below). The frozen configuration and thresholds were retained; other package versions are recorded in each manifest. | Collect H2 exclusion effects and eligibility diagnostics across rule budgets. Additional-budget H2 results are descriptive. | Yes (main and budget results) |
| 7 Dec 2026 | Moved T19 code, tests and derived outputs into per-hypothesis folders and renamed scripts; no definition, threshold, model setting or result changed. | readability for the final submission | Yes |
| 10 Dec 2026 | Re-ran all 36 H2 replays and the pilot in the main-run environment (Python 3.11.4, NumPy 2.2.6, River 0.27.0, SciPy 1.17.1) and replaced their manifests and summaries in `h2_merged_v1`. All values, including every H2 effect and count, were identical to the earlier replays and to the main runs; only the manifests (versions, checkout, date) and the run times in each `summary.json` changed. This supersedes the environments recorded for the 4–7 Dec replays. | Keep the whole H2 archive in the same environment as the main runs. | Yes (main and budget results) |
| 10 Dec 2026 | Added two exploratory, post-results analyses that only read the model (`t19/analysis/exploratory_creation_criteria/`): (a) an instance-level wrapper logging which creation branch (range / distance) fired at each rule creation, re-running all 36 configurations without H2, with outputs identical to the frozen runs; (b) a per-run AUC of top-rule purity vs correctness with no 0.5 threshold and with a 1.5/R relative threshold, from the H3 records. No definition, threshold, model setting or verdict changed; H3 remains not testable. | Feedback asked to separate immediate discards from real structural renewal, and the cap-driven churn mechanism had only been inferred from code. H3 could not answer its question under the prespecified threshold. | Yes (main and budget results) |
