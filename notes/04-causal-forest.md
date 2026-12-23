# Causal forest

20 August 2026

The causal forest is the implementation of `econml.grf.CausalForest`. It was first tested with the synthetic data described in
[`01-synthetic-validation.md`](01-synthetic-validation.md). Its PEHE is 0.101 and its correlation with the real effect is 0.992, close to
the X-learner (0.087 and 0.994).

It was then trained with the Criteo data, using the same seed, the same division of 3 million and 1 million rows, and the same outcomes as
the other methods.

| Method | Visit | Conversion |
|---|---|---|
| S-learner (baseline) | 2938.00 | 337.96 |
| T-learner | 2803.43 | 315.67 |
| X-learner | 2938.39 | 319.43 |
| Causal forest | 2991.39 | 350.78 |
| Random targeting | 188.69 | -7.78 |

The causal forest is the only method above the S-learner on both outcomes, with an increase of 1.8% on visits and 3.8% on conversions. The
other learners use a general regression model, while the trees of the causal forest are divided in order to separate users with different
treatment effects. This is a possible reason for the difference.

Its training took 518 s for visits and 713 s for conversions. The other three methods together took between 4 s and 10 s. The additional time
can be acceptable if the model is trained occasionally, and it is less convenient if it has to be trained often.

Only one division of the data was used and no confidence intervals were calculated. The improvement is small and should be confirmed with
other divisions.
