---
license: apache-2.0
tags:
  - causal-inference
  - uplift-modeling
  - heterogeneous-treatment-effects
  - synthetic
task_categories:
  - tabular-regression
---

# Synthetic uplift data with a known treatment effect

This dataset has 100,000 rows for training and 20,000 for validation. It was generated for the
[uplift-modeling](https://github.com/Bauxitiego/uplift-modeling) project in order to verify that the S, T and X-learners recover a known
treatment effect before applying them to real data.

In real data, the effect of a treatment on one person cannot be observed, because the same person cannot both
receive it and not receive it. Here the effect of each row is known, and it is given in the column `true_cate`.
The data can also be used to test other implementations.

## Columns

| Column | Description |
|---|---|
| `x0` to `x5` | Six covariates with a standard normal distribution. The treatment effect depends only on `x0` and `x1` |
| `treatment` | 0 or 1, assigned at random with probability 0.5 |
| `outcome` | Observed outcome: a nonlinear function of `x0` and `x1`, plus `treatment * true_cate`, plus noise |
| `true_cate` | Exact treatment effect of the row: a sigmoid function of `x0` plus a linear term in `x1` |

The effect is a continuous function of the covariates. An effect with a step would be easier to recover for
models based on trees.

## Generation

The data was generated with `generate(n, seed=seed)` in
[`src/synthetic.py`](https://github.com/Bauxitiego/uplift-modeling/blob/main/src/synthetic.py). The seed is 1 for the training data and 2
for the validation data.

## License

Apache 2.0. The data is completely synthetic and does not contain personal information.
