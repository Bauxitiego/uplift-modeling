# S, T and X-learners on the Criteo data

20 August 2026

The three methods were trained with 3 million rows and evaluated with 1 million rows that were not used for training. All of them use
XGBoost. The table shows the Qini coefficient, where a higher value is better.

| Method | Visit | Conversion |
|---|---|---|
| S-learner (baseline) | 2938.00 | 337.96 |
| T-learner | 2803.43 | 315.67 |
| X-learner | 2938.39 | 319.43 |
| Random targeting | 188.69 | -7.78 |

In the test data, 4.68% of the users visited the site and 0.29% converted.

## Discussion

The three methods are far above random targeting on both outcomes. The effect of the advert is therefore different between users, and
the methods identify part of that difference.

However, the T-learner and the X-learner do not improve on the S-learner. The X-learner has almost the same value on visits and a lower
one on conversions. The T-learner has the lowest value in both cases. It trains one model for each group, and the control group has only
about 450,000 rows, compared with 2.55 million in the treated group. The X-learner was designed for groups of different size, and its
result is better than the T-learner in both cases.

A known weakness of the S-learner is that its single model can ignore the treatment column. A possible explanation for its good result is
that XGBoost, with 200 trees and this amount of data, already learns the interactions between the treatment and the features. This
explanation was not tested.

No confidence intervals were calculated, so small differences, such as the one between the S-learner and the X-learner on visits, should
not be interpreted.
