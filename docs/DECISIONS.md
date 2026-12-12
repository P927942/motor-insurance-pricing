# Decisions log

One entry per decision: what we found, what we did, and why. Numbers come from the notebooks.

## Data cleaning (notebooks 01 and 03)

| # | Finding | Numbers | Decision | Reason |
|---|---|---|---|---|
| 1 | Severity rows of policies that are not in the frequency file | 195 rows, 6 policies, cost 788,714 | Dropped | Cannot be linked to risk features |
| 2 | Claims with no severity record | 9,116 policies with claims in the frequency file but no amount; 1 policy with fewer records than claims | `ClaimNb` redefined as the number of **paid** claims (36,102 claims become 26,405 after caps) | Keeps frequency x severity consistent. Assumption: zero-payout claims. These policies have shorter exposure (0.51 vs 0.69 years) and newer vehicles (4.1 vs 7.4 years), so the assumption is plausible but unproven |
| 3 | Exposure above 1 year | 1,224 policies, max 2.01 | Capped at 1 | Impossible for yearly policies |
| 4 | Very high claim counts | 8 policies above 4, max 16 | Capped at 4, average cost per claim kept | A few policies would dominate |
| 5 | Heavy tail of claim cost | Median 1,172; mean 2,279; max 4.08 million; top 100 claims = 31% of cost | Each claim capped at 100,000 (41 claims, 17.7% of total cost) | Stabilises severity. Models price normal claims; large losses are out of scope |
| 6 | Extreme feature values | VehAge up to 100 (1,116 above 30), DrivAge up to 100 (401 above 90), BonusMalus up to 230 (209 above 150) | Capped at 30, 90, 150 | Rare values, unstable estimates |
| 7 | Skewed density | skewness 4.7 | `LogDensity` (skewness 0.0) | Better for linear models |
| 8 | Duplicate severity rows | 255 | Kept | Repeated amounts (for example 1,204 appears 4,792 times) look like standard payments, not errors |
| 9 | Very short policies have high claim rates | under 0.05 years: about 0.31 claims per year; full year: 0.054 | Kept; documented as limitation | Removing them would change the portfolio; the standard model assumes claims are proportional to time |

## Splitting (notebook 03)

- 20% final test set (135,603 policies), stratified on "has a claim", seed 42. Used once in notebook 06.
- Remaining 80% (542,410 policies) in 5 stratified folds. All models use the same folds.

## Feature decisions (notebooks 02 and 04)

- Driver age and vehicle age become bands for the GLM. Gradient boosting gets the plain numbers.
- Bonus-malus is by far the strongest feature (it alone reduces deviance by 0.0144; all other features together by about 0.0035).
- `LogDensity` and `VehPower` add almost nothing once the other features are in the GLM, but were kept (no harm, cheap).
- Interaction seen in EDA: the effect of driver age depends on bonus-malus. Boosting can use it, the GLM cannot.

## Modelling decisions (notebooks 04 to 06)

- Frequency: Poisson loss on the claim rate, weighted by exposure.
- Severity: Gamma loss on the average cost per claim, weighted by the number of claims, only on policies with a paid claim.
- GLM regularisation for severity is strong (alpha 1.0) because only about 20,000 policies have claims.
- **Final model: gradient boosting for frequency x one average cost per claim.** The three boosting combinations are statistically the same, and severity models do not beat the average in a reliable way (better in only 3 of 5 folds), so the simplest one is chosen.
- A direct Tweedie GLM is kept as a cross-check, because it does not depend on how claims are counted.

## Results summary

| | CV Tweedie deviance | Test Tweedie deviance | Test Gini |
|---|---|---|---|
| Baseline | 77.77 | 77.69 | 0.03 |
| GLM x GLM | 73.86 | 74.36 | 0.30 |
| GBM x average severity (final) | 72.74 | 73.21 | 0.34 |
| Tweedie GLM | 74.03 | 74.45 | 0.29 |

## Open questions

- Is the zero-payout explanation for the 9,116 policies correct? Check the freMTPL2 documentation.
- Is a 100,000 cap right? Test 50,000 and 200,000 by changing `severity_cap` and rerunning notebooks 03 to 06.
- Would an exposure effect (claims per year higher for short policies) change the ranking if modelled? Not tested.
- Age 22-25 is overpriced on the test set (predicted 1.42x actual, 284 claims). Check on more data before acting.
