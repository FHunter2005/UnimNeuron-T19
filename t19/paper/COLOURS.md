# T19 colour rule (paper and slides)

One colour keeps one meaning in every figure and slide.

| Role | Colour | HEX |
|---|---|---|
| The model's own output (accuracy, Macro-F1, predictions) | Teal | #009683 |
| Genuine renewal of retained rules (retained creations, evictions, merges) | Purple | #9058B8 |
| Hidden churn (rules created and discarded in the same step) | Grey, solid | #9AA3AD |
| References (majority class, labels, thresholds) | Grey, dashed | #9AA3AD |
| Titles and text | Navy | #0B2F4F |
| Secondary text and axes | Dark grey | #5B6670 |

Rule budgets, from smallest to largest: 3 = #8FD3C7, 5 = #4FB8A6, 10 = #009683, 20 = #00705F, unbounded = #004A3F (used in `t19/scorecard/summarise.py`).

Agrawal and Elec2 are separated by panel or marker shape (Agrawal filled circle, Elec2 open square), never by colour.

Teal and purple pass the colour-vision-deficiency and normal-vision separation checks and have at least 3:1 contrast on white.

Regenerate the four paper figures with `python t19/paper/make_figures.py`.
