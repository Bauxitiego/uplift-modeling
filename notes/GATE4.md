# Gate 4 (optional) — causal forest

20 Aug 2026. Via `econml.grf.CausalForest`, not reimplemented — honest splitting and
out-of-bag effect estimation are real algorithmic subtleties worth trusting to a maintained
implementation rather than risking a subtle from-scratch bug. Validated first on the same
synthetic ground truth Gate 0 used: PEHE 0.101, corr 0.992 - close to the X-learner's 0.087 /
0.994, confirming it recovers a known effect correctly before being trusted on real data.

Same seed, same 3M/1M train/test split, same two targets as Gates 2-3, so the comparison is
direct.

| method | visit | conversion |
|---|---|---|
| S-learner (baseline) | 2938.00 | 337.96 |
| T-learner | 2803.43 | 315.67 |
| X-learner | 2938.39 | 319.43 |
| **CausalForest** | **2991.39** | **350.78** |
| random targeting | 188.69 | -7.78 |

## This changes the Gate 2-3 read, and updates it rather than replacing it

Gate 2-3's finding stands for the meta-learner framework specifically: neither T-learner nor
X-learner beat the naive S-learner baseline on either target, and the likely reason (a strong
base learner with enough data per arm doesn't need the meta-learner machinery to find
treatment interactions a shared model could learn anyway) still holds - it's the correct
explanation for *why the meta-learners specifically* didn't help.

But causal forest, a different family of method entirely (not a meta-learner wrapping a
generic regressor, but a forest built with treatment-effect estimation as its actual
splitting objective), does beat the S-learner baseline on both targets: +1.8% on visit,
+3.8% on conversion. Real, not dramatic, but a real edge, and consistent in direction on both
targets rather than winning one and losing the other by chance.

Runtime is the honest tradeoff: 518s and 713s respectively against XGBoost's 4-10s for the
other three methods combined. Whether that cost is worth a low-single-digit-percent Qini
improvement is a real production question, not a rhetorical one - in a system retraining
hourly it likely isn't; in a monthly targeting decision affecting a large ad spend it easily
could be.

## Honest final shape

Meaningful heterogeneity is real in this data - every method beats random targeting by an
order of magnitude. The right method depends on what's actually being asked: if the question
is "does a fast, simple approach capture the real signal," the S-learner already does, and
neither T nor X-learner improve on it. If the question is "what's the best achievable
targeting," causal forest earns its extra cost with a real, if modest, edge on both targets
tested. Both of those are true at once, and reporting only one would be the misleading half
of an honest result.
