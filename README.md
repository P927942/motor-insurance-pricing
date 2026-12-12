# Motor Insurance: Claim Frequency, Severity and Pure Premium

Estimate the **expected yearly claim cost of each policyholder** on the French motor third-party liability data (freMTPL2, about 678,000 policies).

```
pure premium (cost per year) = expected claims per year  x  expected cost per claim
```

The project compares a classic statistical approach (Poisson and Gamma GLMs) with gradient boosting, and measures both fairly: cross-validation on a fixed set of folds, a final test set touched once, ranking quality (Gini), calibration, and a simple business simulation.

## Results in one table

Final test set (135,603 policies, never used while building):

| Model | Tweedie deviance (lower is better) | Gini (higher is better) |
|---|---|---|
| Baseline: everyone pays the average | 77.69 | 0.03 |
| Poisson GLM x Gamma GLM | 74.36 | 0.30 |
| **Gradient boosting (frequency) x average cost per claim** | **73.21** | **0.34** |
| Direct Tweedie GLM (cross-check) | 74.45 | 0.29 |

- **Frequency carries almost all the signal.** Bonus-malus is by far the strongest feature.
- **Claim cost (severity) is barely predictable** from these features: no severity model beats the plain average in a reliable way.
- Gradient boosting beats the GLM in every cross-validation fold. In a simulation, a company that prices flat, or with the GLM, loses customers to a boosting competitor and its loss ratio climbs from 80% to 139% and 100%.
- Gains are modest (about 6% in deviance). Most claim cost is chance.

## Project structure

```
configs/config.yaml       all settings (seed, caps, split sizes, loading)
data/raw/                 the two original CSV files (you provide them)
data/processed/           clean train/test tables (created by notebook 03)
docs/DECISIONS.md         every data and modelling decision, with numbers
models/                   saved models (created by notebooks 04-06)
notebooks/                01 data understanding  -> 07 model explanation
results/                  tables created by the notebooks
src/preprocessing.py      cleaning, features, train/test split, folds
src/frequency.py          frequency models (baseline, GLM, boosting)
src/severity.py           severity models (baseline, GLM, boosting)
src/evaluation.py         deviance, Gini, calibration, cross-validation, plots
src/prediction.py         combine models, save/load, price one policy
tests/                    unit tests (pytest)
app.py                    Streamlit pricing app
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# put freMTPL2freq.csv and freMTPL2sev.csv in data/raw/
# run the notebooks in order: 01, 02, 03, 04, 05, 06, 07
pytest                             # run the tests
streamlit run app.py               # open the pricing app
```

Notebooks 03 to 06 create the files that the later notebooks and the app need, so run them in order. Notebooks 04 and 06 take about one to two minutes each.

## The notebooks

| Notebook | What it does |
|---|---|
| 01 data understanding | Audits the raw files: consistency, exposure, claim amounts, extreme values |
| 02 eda | Claim frequency and cost by every feature, with error bars; interactions |
| 03 preprocessing | Applies the cleaning rules, sets the test set aside, creates the 5 folds |
| 04 frequency model | Baseline vs Poisson GLM vs boosting, feature ablation, calibration |
| 05 severity model | Baseline vs Gamma GLM vs boosting |
| 06 model comparison | Pure premium comparison, final test, loss ratio and adverse selection simulation |
| 07 model explanation | GLM multipliers, feature importance, effect curves, fairness checks |

## Key decisions (details in `docs/DECISIONS.md`)

1. **Claim count = number of paid claims.** 9,116 policies have claims in the frequency file but no amount in the severity file. We treat them as claims closed without payment, so frequency and severity describe the same claims. A direct Tweedie model confirms the result does not depend on this.
2. **Each claim is capped at 100,000** (about 18% of total cost). The models price normal claims, not large losses. Change `severity_cap` in the config to test other values.
3. **Exposure is handled properly.** Models learn the claim rate per year and weight each policy by its exposure.
4. **Everything is measured on the same folds**, and the test set is used once.

## Limitations

- The zero-payout explanation for the 9,116 policies is an assumption. Check the dataset documentation.
- Policies that lasted only a few days have much higher claims per year than full-year policies; the model assumes claims grow in proportion to time.
- The cost cap leaves out large losses.
- The business simulation uses simple assumptions (customers move for a 5% price saving).
- Group-level calibration for cost is noisy because of heavy-tailed claims.
- This is a learning project, not a production pricing system.
