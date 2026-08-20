# uplift-modeling

## What this is

Heterogeneous treatment effect estimation (uplift modeling) on real randomized ad-exposure
data: given a treatment (shown an ad, or not) and an outcome (converted, or not), predict
*which users* respond to the treatment, not just whether the treatment works on average.
Validated first against synthetic data with a known ground-truth effect, then applied to
Criteo's real 13.98M-row uplift benchmark.

## Why this exists

Fills a real gap, not a quantum-computing one. The other three projects on this account are
all deep learning applied to a quantum-computing-flavored problem. This one is deliberately
different: causal inference and experimentation is a completely unrepresented area of the
portfolio, and it happens to be the actual discipline behind Diego's day job in ad tech.
That overlap is the point. Most candidates can't point to lived professional expertise behind
a causal-inference portfolio piece; this one is provably not performative.

## Honest novelty ceiling

Meta-learners (S-learner, T-learner, X-learner) are Künzel et al. 2019's framework. Causal
forests, if attempted as an extension, are Athey & Wager 2019's method, most commonly
reached via the `econml` library rather than reimplemented (honest splitting and
out-of-bag effect estimation are easy to get subtly wrong from scratch, unlike a metric or a
decode step). Nothing architecturally new here.

What's mine: implementing the meta-learners directly rather than calling a pre-built uplift
library, and being rigorous about validation on a problem where validation is structurally
hard. The fundamental problem of causal inference is that you never observe both potential
outcomes for the same unit, so there is no per-individual ground truth to check predictions
against on real data. That's the actual difficulty this project has to face honestly, not
optimizer tuning or architecture search.

## Data

- **Synthetic**: generated with a known, closed-form conditional average treatment effect
  (CATE), used exclusively to check the meta-learners actually recover a true effect before
  they're trusted on data where nobody can check.
- **Real**: `criteo/criteo-uplift` on Hugging Face. Verified live (20 Aug 2026): 13,979,592
  rows, features f0-f11 (anonymized, continuous), `treatment`, `conversion`, `visit`,
  `exposure`. From an actual randomized incrementality test run by Criteo, released at the
  AdKDD 2018 workshop. This is the standard real benchmark in the uplift-modeling literature,
  not a toy dataset assembled for this project.

## Method

1. Synthetic ground-truth check: generate data where the true CATE is a known function of
   covariates, fit S/T/X-learners, measure how well predicted CATE tracks true CATE (e.g.
   correlation, or a PEHE-style error metric where ground truth is available).
2. Real-data balance check: before trusting Criteo's "randomized" label, verify covariate
   balance between treatment and control arms directly - a real, standard causal-inference
   sanity check, not assumed from the dataset description.
3. Classical baseline on real data: naive single model with treatment as a feature (closest
   thing to an S-learner done carelessly), evaluated via the Qini curve - the standard
   uplift-modeling metric, since there's no individual ground truth to score against directly
   on real data. This is the floor.
4. T-learner and X-learner on real data, same Qini-curve evaluation against the baseline.
5. Optional extension, stated upfront as optional: causal forest via `econml`, same
   evaluation, only attempted after 1-4 give a complete, honestly-reported result on their
   own.
6. Report: where predicted heterogeneity is real and exploitable (a meaningfully non-flat
   Qini curve, holding up on held-out data) versus where it collapses to noise, with the
   practical read - who's worth targeting, who isn't - stated plainly.

## Gates

- **Gate 0** - synthetic validation: meta-learners recover a known synthetic CATE reasonably
  well. This has to pass before real data is trusted at all.
- **Gate 1** - real data verified: Criteo data loads, covariate balance confirmed between
  treatment and control (the actual check that "randomized" claims are true), features and
  labels behave as documented.
- **Gate 2** - classical baseline on real data: naive single-model Qini curve, the number
  everything else has to beat.
- **Gate 3** - T-learner and X-learner beat the baseline on real data, or honestly don't -
  reported either way, family/segment-level if the pooled number would be misleading.
- **Gate 4** (optional) - causal forest via econml, same evaluation.

## What "done" looks like

Repo public on GitHub, one blog post, honest report on where heterogeneity is real in this
data and where it isn't. Same publication shape as the other three projects: real data,
stated novelty ceiling, gates, negative results kept in the record rather than dropped.
