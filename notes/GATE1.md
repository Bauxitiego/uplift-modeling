# Gate 1 — real Criteo data verified

20 Aug 2026.

13,979,592 rows loaded from `criteo/criteo-uplift` on Hugging Face, cached locally as
parquet. Treatment ratio 0.850 (11,882,655 treated, 2,096,937 control) - not 50/50, which is
exactly why the X-learner's propensity-weighted blending step matters here and wasn't just
theoretical. Conversion rate 0.292%, visit rate 4.70%, exposure rate 3.06% - a rare-outcome
setting, consistent with real ad conversion data.

## Balance check on all 12 features

Standardized mean difference (SMD) between treated and control, the standard causal-
inference randomization check: worst |SMD| across all 12 features is 0.049 (`f3`), well under
the conventional 0.1 imbalance threshold. All 12 pass.

Worth stating plainly since it's a real trap: every single feature's t-test comes back
significant at p < 0.001, several at p ≈ 0. At 14 million rows, a mean difference of 0.02
standard deviations is enough to blow past any p-value threshold - the test is answering "is
this difference exactly zero," and at this scale the answer is almost always no, regardless
of whether the difference matters. SMD answers the actual question, "is this difference big
enough to matter," and by that measure every feature is genuinely balanced. This is the exact
distinction chapter 3 of the handbook (hypothesis testing) and chapter 17 (causal inference)
both turn on, and it's worth having found it live in real data rather than just read about it.

Randomization confirmed. Moving to Gate 2 with actual grounds to trust the treatment
assignment, not just Criteo's description of it.
