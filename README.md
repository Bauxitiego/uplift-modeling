# Uplift modeling

This project estimates which users respond to an advert. In order to do that, four methods are
compared on the [Criteo uplift dataset](https://huggingface.co/datasets/criteo/criteo-uplift),
which contains 13,979,592 rows from a randomised advertising experiment and was released at the
AdKDD 2018 workshop. Each row says whether a user was assigned to see the advert, and whether
that user later visited the site or converted.

## Results

Three million rows were used for training and one million were held out for testing. The methods
were compared using the Qini coefficient. A higher value means that the method ranks first the
users who respond more to the advert.

| Method | Visit | Conversion |
|---|---|---|
| S-learner (baseline) | 2938.00 | 337.96 |
| T-learner | 2803.43 | 315.67 |
| X-learner | 2938.39 | 319.43 |
| Causal forest | 2991.39 | 350.78 |
| Random targeting | 188.69 | -7.78 |

All the methods rank users much better than random targeting. However, the T-learner and the
X-learner do not improve on the S-learner, the simplest of the four. The causal forest is the
only method above the baseline on both outcomes: 1.8% on visits and 3.8% on conversions. Its
training took 518 s and 713 s for the two outcomes, while the other three methods together took
between 4 s and 10 s.

A possible reason for the T-learner result is the size of the control group. Only 15% of the
users were not shown the advert, therefore the control model was trained with about 450,000 rows
and the treated model with 2.55 million. The full numbers are in
[`notes/03-meta-learners.md`](notes/03-meta-learners.md) and [`notes/04-causal-forest.md`](notes/04-causal-forest.md).

## Method

The real effect of an advert on one person cannot be observed, because the same person cannot
both see it and not see it. For this reason, every method was first tested on synthetic data
where the effect is known. The Qini implementation has its own tests.

The S, T and X-learners (Künzel et al., 2019) were implemented in this repository with XGBoost as
the base model. The causal forest (Athey and Wager, 2019) comes from the `econml` library. None of
these methods is new.

## Limitations

Only one dataset and one train and test split were used, and no confidence intervals were
calculated. The difference between the causal forest and the baseline is small and could change
with another split.

## How to run it

```bash
python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

./.venv/bin/python scripts/gate0_synthetic_validation.py   # check on synthetic data
./.venv/bin/pytest tests/                                   # metric correctness tests

./.venv/bin/python scripts/cache_criteo.py                  # downloads the Criteo dataset
./.venv/bin/python scripts/gate1_balance_check.py            # randomisation check
./.venv/bin/python scripts/gate2_3_real_data.py               # S, T and X-learner
./.venv/bin/python scripts/gate4_causal_forest.py               # causal forest
```

## Models and data

The S-learner and causal forest models are on
[Hugging Face](https://huggingface.co/Bauxitiego/uplift-modeling). The
[synthetic dataset](https://huggingface.co/datasets/Bauxitiego/uplift-modeling-synthetic-benchmark)
is published as well. It has 100,000 rows and includes the true effect as a column.

## License

The code is under Apache 2.0. The Criteo dataset has its own terms, described in its
[dataset card](https://huggingface.co/datasets/criteo/criteo-uplift).
