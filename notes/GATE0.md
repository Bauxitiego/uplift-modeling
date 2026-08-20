# Gate 0 — synthetic CATE validation

20 Aug 2026.

## Meta-learners recover a known effect

Synthetic data (`src/synthetic.py`): true CATE is a smooth sigmoid function of one
covariate plus a linear term in a second, four further covariates are pure noise the
learners have to learn to ignore. Train n=10,000, held-out test n=5,000, gradient-boosted
trees as the base learner for all three meta-learners.

| learner | PEHE | corr(tau_hat, tau_true) |
|---|---|---|
| ATE-only (naive constant) | 0.793 | n/a |
| S-learner | 0.178 | 0.978 |
| T-learner | 0.149 | 0.983 |
| X-learner | 0.087 | 0.994 |

All three meta-learners dramatically beat the naive "predict the average effect for
everyone" floor (PEHE 0.793, matching the true effect's own standard deviation, exactly
what a constant prediction should cost). The ordering, S-learner worst, X-learner best,
matches the meta-learner literature's own expectation for this kind of moderate-
heterogeneity setting - not a coincidence, but a real signal the implementations are doing
what they claim.

## The Qini metric itself is correct, checked directly

Gate 2 onward has no ground truth to check predictions against on real data, so the Qini
curve/coefficient has to be trustworthy before it's the only tool left. Four direct tests
(`tests/test_pipeline.py`):

- PEHE is exactly zero for a perfect prediction.
- Ranking by the true synthetic effect gives a strictly higher Qini coefficient than
  ranking by pure noise, and a positive one - the core claim the metric exists to support.
- The Qini curve's endpoint (100% of the population) matches the direct treated-vs-scaled-
  control outcome gap, independent of ranking - a scale/formula sanity check.
- A constant (uninformative) score gives a Qini coefficient near zero, not a spurious
  positive or negative reading.

All pass. Moving to Gate 1 with actual confidence in both the models and the metric that
will judge them on data where nothing can be checked directly.
