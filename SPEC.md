# Uplift modeling: design

## Purpose

The purpose of this project is to estimate which users respond to an advert. A model that predicts conversions does not answer
this question, because some users would convert without seeing the advert. The quantity of interest is the difference between
both situations for each user, known as the conditional average treatment effect (CATE).

This effect cannot be observed, because the same user cannot both see the advert and not see it. The predictions on real data
can therefore not be compared with a correct value for each user, and this determines the design of the validation.

## Previous work

The S, T and X-learners were described by Künzel et al. (2019), and causal forests by Athey and Wager (2019). None of the methods
is new. The three learners were implemented in this repository. The causal forest is taken from the `econml` library, because
its method for dividing the data is difficult to implement correctly.

## Data

- **Synthetic data**, generated with a known effect. It is used only to verify that the methods recover it.
- **Real data**, the Criteo uplift dataset ([`criteo/criteo-uplift`](https://huggingface.co/datasets/criteo/criteo-uplift)). It has
  13,979,592 rows from a randomised experiment and was released at the AdKDD 2018 workshop. The columns are 12 anonymous features
  (`f0` to `f11`), `treatment`, `conversion`, `visit` and `exposure`.

## Method

1. The three learners are trained with the synthetic data and the estimated effect is compared with the real one.
2. The randomisation of the Criteo data is verified by comparing the features of the treated and control groups.
3. The S-learner is evaluated on the real data with the Qini coefficient, and its result is the baseline.
4. The T-learner and the X-learner are evaluated in the same way.
5. The causal forest is evaluated with the same division of the data.

The results of each step are in the following files:

| Step | File |
|---|---|
| 1 | [`notes/01-synthetic-validation.md`](notes/01-synthetic-validation.md) |
| 2 | [`notes/02-criteo-balance.md`](notes/02-criteo-balance.md) |
| 3 and 4 | [`notes/03-meta-learners.md`](notes/03-meta-learners.md) |
| 5 | [`notes/04-causal-forest.md`](notes/04-causal-forest.md) |
