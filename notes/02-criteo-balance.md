# Verification of the Criteo data

20 August 2026

The dataset has 13,979,592 rows. Of these, 11,882,655 are in the treated group and 2,096,937 in the control group, so 85.0% of the
users were treated. The conversion rate is 0.292%, the visit rate is 4.70% and the exposure rate is 3.06%.

## Balance between the groups

If the treatment was assigned at random, both groups should have similar features. This was measured with the standardised mean
difference (SMD) of each feature. The highest value is 0.049, for `f3`. The usual limit is 0.1, therefore the 12 features are balanced.

A t-test was also calculated for each feature, and all of them give p < 0.001. This does not contradict the previous result. With 14
million rows, a very small difference is statistically significant. The SMD measures the size of the difference and does not depend on
the number of rows, so it is more adequate in this case.

The results are consistent with a random assignment.
