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

# Synthetic uplift benchmark with known ground-truth treatment effect

100,000 training rows, 20,000 validation rows, generated for
[uplift-modeling](https://github.com/Bauxitiego/uplift-modeling)'s Gate 0: checking that
meta-learners (S/T/X-learner) actually recover a real treatment effect before trusting them
on data where no individual ground truth is ever available - which is true of essentially
all real causal-inference data, by the fundamental problem of causal inference (nobody
observes both potential outcomes for the same unit).

This dataset exists specifically because that real ground truth is missing everywhere else.
`true_cate` is the exact, closed-form conditional average treatment effect used to generate
each row - not an estimate, the actual number. Useful for validating any uplift-modeling
implementation the same way Gate 0 validated the ones in that repo, not just this project's.

## Columns

| column | meaning |
|---|---|
| `x0`-`x5` | six covariates, standard normal. Only `x0` and `x1` drive the treatment effect; `x2`-`x5` are pure noise a learner has to learn to ignore. |
| `treatment` | 0 or 1, assigned by a fair coin independent of the covariates - literally randomized. |
| `outcome` | observed outcome: baseline (nonlinear in x0, x1) plus `treatment * true_cate` plus noise. |
| `true_cate` | the exact treatment effect for this row, a smooth sigmoid function of x0 plus a linear term in x1. Never available on real data - this is the entire point of the dataset. |

## Why the effect is smooth, not a step function

A discontinuous treatment effect (e.g. positive above a threshold, negative below) is
trivially recoverable by a tree-based T-learner and wouldn't test anything real. The sigmoid
keeps the effect boundary soft, so recovering it actually requires the learner to model a
continuous function of the covariates, not just find a split point.

## Generation code

`src/synthetic.py` in the parent repo, `generate(n, seed)`. Train uses seed 1, validation
uses seed 2 - different seeds, not a held-out slice of the same draw, so there's no leakage
in the usual sense (both are i.i.d. samples from the same generating process) but the split
is real and reproducible.

## License

Apache 2.0. Fully synthetic - no real user, ad, or personal data of any kind.
