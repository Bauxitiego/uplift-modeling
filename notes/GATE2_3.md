# Gate 2 + 3 — classical baseline, T-learner, X-learner on real Criteo data

20 Aug 2026. 3M training rows, 1M held-out test rows, XGBoost base learner for all three.

## Visit (4.68% base rate)

| method | Qini coefficient |
|---|---|
| S-learner (baseline) | 2938.00 |
| T-learner | 2803.43 |
| X-learner | 2938.39 |
| random targeting | 188.69 |

## Conversion (0.29% base rate, the harder/rarer target)

| method | Qini coefficient |
|---|---|
| S-learner (baseline) | 337.96 |
| T-learner | 315.67 |
| X-learner | 319.43 |
| random targeting | -7.78 |

## Reading this honestly

All three methods beat random targeting by roughly an order of magnitude on both outcomes -
real, substantial heterogeneity exists in this data and all three methods find some of it.
That's not in question.

What is worth reporting plainly: none of the more sophisticated methods clearly beat the
naive S-learner baseline on either target. T-learner is the worst of the three both times -
consistent with its known weakness, since this dataset's 85/15 treatment/control split means
the control-arm model is fit on roughly 450,000 rows against the treated model's 2.55
million, and T-learner has no mechanism to share information across that imbalance.
X-learner exists specifically to correct that weakness, and it does recover ground T-learner
lost - X beats T on both targets, exactly the direction the theory predicts - but it only
ties the S-learner baseline on visit and stays behind it on conversion.

The likely explanation isn't that the meta-learner framework is wrong, it's that the
S-learner's textbook weakness (a shared model implicitly discounting the treatment column)
needs a base learner that's prone to under-using that column, and XGBoost with 200 trees and
enough data per arm doesn't have much trouble finding real treatment-covariate interactions
even sharing one model. The theoretical case for T/X-learners is strongest when arms are
severely imbalanced AND the base learner is weak enough to miss interactions in a shared
model - only the first condition holds here.

Same shape of finding as the QEC decoder's distance-3 result: the simpler approach wins, and
the honest reason is that the extra structure the more sophisticated method offers doesn't
have room to pay for itself in this specific regime.
