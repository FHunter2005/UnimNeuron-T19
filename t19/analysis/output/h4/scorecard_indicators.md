# Reading the T19 structural scorecard

Use this guide with the [scorecard values](scorecard.md). The structural indicators describe
model behaviour on the evaluated streams. They do not measure human understanding.

FULL and NO_W see the same ordered labelled observations at the five-rule limit.
Safe uses distances, geometric similarity and support to decide when rules are
created, evicted or merged. The stored feature weights affect activation and class
histogram updates. The paired variants therefore have the same rule IDs and structural
event sequence by design. Predictive scores, redundancy and activation dominance
can differ between the variants. Pearson correlation is unchanged by a positive
affine rescaling of the raw activations. Thresholded redundancy can therefore stay
the same despite changes in the underlying activations or class histograms.

| Indicator | What it measures | What it adds beyond rule count | Use |
|---|---|---|---|
| Final rules | Retained rules at the end of the run | Reference measure of the size of the rule base | H1, H4 |
| Churn | Rule creations plus removals per 1,000 scored observations | Detects structural activity at a constant rule count. An immediate discard contributes two events. | H1, H4 |
| Immediate discards | New rules removed in their creation step per 1,000 observations | Identifies creation attempts that leave the retained rule set unchanged. | H1 |
| Retained creations | New rules that survive the creation call per 1,000 observations | Identifies rules that joined the retained set. Any later merge is recorded separately. Available in the CSV. | H1 |
| Retained removals | Evictions and merge removals per 1,000 observations | Identifies rules lost from the retained set. The logger links an eviction to the new rule that replaced it. | H1 |
| Survival | Mean fraction of rules present at a checkpoint that are still present at the next | Shows whether the same rule IDs persist. Survival can be high while the rule base grows. | H1 |
| Redundancy (%) | Mean block share of assessable pairs flagged by activation correlation and class-histogram similarity | Estimates potential overlap among rules. The H2 exclusion test separately measures whether the overlap corresponds to a smaller predictive contribution. | H2, H4 |
| Top/uniform | Top normalized activation divided by the equal-share reference for the same number of rules, summarised by medians | Shows how concentrated the activations are relative to the rule count. A ratio near one indicates nearly equal activations. | Exploratory H3 |
| Strong-event count and maximum top activation | Number of recorded strong events and largest top normalized activation. Available in the CSV. | Shows how often the fixed strong-activation criterion yields observations for H3. Eligibility also depends on the counts in each correctness group. | H3 |
| Accuracy | Share of correct predictions. Available in the CSV. | Quantifies predictive performance for comparison with the majority-class reference. | Predictive context |
| Macro-F1 | Mean of the two class F1 scores | Gives both classes equal weight when comparing predictive performance across budgets. | H4 |
