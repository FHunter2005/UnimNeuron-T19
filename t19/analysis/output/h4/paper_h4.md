# H4 and the structural scorecard

## Methods

We evaluated Safe FULL at rule budgets of 3, 5, 10, 20 and unbounded. Agrawal comparisons paired the same five seeds across consecutive budgets. Elec2 was one chronological replay. For each complete block of 500 scored observations, we computed the share of assessable pairs flagged as redundant using the H2 criteria. A pair was assessable when both rules were retained at the end of the block, both had activation histories covering the block, and their Pearson correlation was defined. We applied the original thresholds for activation correlation and class-distribution distance, then averaged the block shares within each run. All 1,284 complete blocks across the 36 runs had a redundancy measurement. Six of these runs were the exploratory cap-five NO_W comparisons reported separately in the scorecard.

## Results

H4 was not supported under the protocol's practical decision rule. In Agrawal, mean Macro-F1 declined at every increase in the budget, from 0.445 at a budget of 3 to 0.425 with no cap. Mean churn also declined, from 1,974.8 to 6.1 events per 1,000 scored observations. The mean share of redundant pairs decreased from 6.84% to 0.17%. The higher budgets therefore increased the number of retained rules while reducing both structural indicators used to assess H4.

Elec2 illustrates why the scorecard separates immediate discards from changes to the retained rule base. At a budget of 5, 9,800 newly created rules were discarded immediately, and none of the five retained rules was removed during scoring. At a budget of 20, immediate discards fell to 466 and 87 retained rules were removed through budget evictions or merges. Churn fell from 2,000 to 112.9 events per 1,000 scored observations, while Macro-F1 changed from 0.579 to 0.583. In this replay, lower churn coexisted with more renewal of the retained rule base.

## Figure caption

Safe FULL performance and structural activity across rule budgets. The thin lines in the Agrawal panel show individual seeds. The points show the mean for Agrawal and the observed value for Elec2. The bars separate events from rules created and discarded in the same step from creations and removals that change the retained rule base. An immediate discard contributes one creation and one removal to churn.

## Reporting note

The H4 verdict uses the practical rule in protocol section 9. Section 10 also names Wilcoxon but leaves the H4 test endpoint and comparison unspecified. No H4 p-value is reported. The rule-budget comparisons in Elec2 remain descriptive.
