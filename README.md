# Uplift Modeling

Heterogeneous treatment effect estimation on real randomized ad-exposure data —
[Criteo's uplift benchmark](https://huggingface.co/datasets/criteo/criteo-uplift),
13,979,592 rows from an actual randomized incrementality test, released at the AdKDD 2018
workshop. Given a treatment (shown an ad, or not) and an outcome (visited, converted, or
not), the question isn't whether the treatment works on average — it's *who* it works on.
See [`SPEC.md`](SPEC.md) for the full honest-novelty statement and gates, and
[`notes/`](notes/) for the per-gate results.

## Result, stated plainly

Real, substantial heterogeneity exists in this data — every method tested beats random
targeting by roughly 10x on both outcomes measured (`visit` and `conversion`). But the
methods split into two different stories:

**Meta-learners (T-learner, X-learner) don't beat the naive S-learner baseline.** Neither
does on either outcome. X-learner does recover ground T-learner loses, exactly the direction
the theory predicts, but it only ties the baseline. Likely reason: the meta-learner
framework's advantage needs a base learner weak enough to miss treatment interactions in a
shared model, and XGBoost with 3M rows doesn't have that problem here.

**Causal forest does beat the baseline, on both outcomes** — modest (+1.8% visit, +3.8%
conversion) but consistent in direction, at a real cost (500-700s of training vs 4-10s for
the other three combined). See [`notes/GATE4.md`](notes/GATE4.md) for the full numbers and
the honest read on when that cost is worth paying.

Trained S-learner and causal forest models (the two ends of the finding — the baseline
nothing but the forest beat, and the one method that did) published on Hugging Face:
[Bauxitiego/uplift-modeling](https://huggingface.co/Bauxitiego/uplift-modeling). T-learner
and X-learner aren't published as models since they lost to the baseline on both targets —
their numbers stay in the honest record, just not offered as something to deploy.

The Gate 0 synthetic benchmark — the one dataset in this project that's actually mine to
publish, since Criteo's real data isn't — is also on Hugging Face:
[Bauxitiego/uplift-modeling-synthetic-benchmark](https://huggingface.co/datasets/Bauxitiego/uplift-modeling-synthetic-benchmark),
100,000 rows with a known, closed-form ground-truth treatment effect included as a column.
Useful for validating any uplift-modeling implementation, not just this one.

## What this proves, and what it doesn't

S/T/X meta-learners are Künzel et al. 2019's framework; causal forests are Athey & Wager
2019's method, reached here via `econml` rather than reimplemented — honest splitting and
out-of-bag effect estimation are real algorithmic subtleties worth trusting to a maintained
implementation. Nothing architecturally new in either.

What's here: the meta-learners implemented directly rather than called from a pre-built
uplift library, validated first against synthetic data with a known ground-truth effect
(Gate 0) before being trusted on real data where — by the fundamental problem of causal
inference — no individual ground truth is ever available to check against. The Qini curve,
the metric used for all real-data evaluation, was itself verified correct with dedicated
tests before being relied on as the only judge.

## Reproduce it

```bash
python3.12 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

./.venv/bin/python scripts/gate0_synthetic_validation.py   # Gate 0: known-ground-truth check
./.venv/bin/pytest tests/                                   # metric correctness tests

./.venv/bin/python scripts/cache_criteo.py                  # pulls the 14M-row real dataset
./.venv/bin/python scripts/gate1_balance_check.py            # Gate 1: randomization verified
./.venv/bin/python scripts/gate2_3_real_data.py               # Gate 2+3: baseline, T/X-learner
./.venv/bin/python scripts/gate4_causal_forest.py               # Gate 4: causal forest
```

## License

Apache 2.0 for code. The Criteo dataset is released for research use — see the
[dataset card](https://huggingface.co/datasets/criteo/criteo-uplift) for its own terms.
