

# Balanced but Misleading? Effects of Class-Imbalance Corrections on Calibration and Shapley Explanations for SARS-CoV-2 Test Positivity: A Case Study and Plasmode Simulation

Simulation code for the paper *"Balanced but Misleading? A Joint Evaluation of Class-Imbalance Corrections on
Discrimination, Calibration, and SHAP Explanations"* (Mollazehi, Hussein and Abdel-Salam).

This repository contains the **plasmode simulation study** only: ten class-imbalance strategies (no correction,
threshold tuning, class weighting, random undersampling and oversampling, SMOTE, SMOTE-NC and SMOTE with Platt,
isotonic or prior-correction recalibration) compared across logistic regression, random forest and XGBoost against
a known true model, including exact grouped Shapley values, and the simulation experiments on why oversampling
distorts explanations. The real-data analyses are not included.

## Data

The simulation draws predictor rows from an analysis file and simulates the outcome from a known model
(plasmode design). The patient data used in the paper (Primary Health Care Corporation, Qatar) **cannot be
shared**. `02_code/00_make_synthetic_data.py` creates a **synthetic example dataset** with the same structure,
generated from published summary statistics only (Table 3 of the paper); it contains no patient records. With it,
all scripts run, but results will differ from those in the paper.

## Requirements

Python 3.10 or later (the analyses were run with Python 3.14):

| Package | Version | Specification |
| :--- | :--- | :--- |
| **numpy** | `2.4.6` | Exact (`==`) |
| **pandas** | `3.0.3` | Exact (`==`) |
| **scikit-learn** | `1.9.0` | Exact (`==`) |
| **xgboost** | `3.4.1` | Exact (`==`) |
| **imbalanced-learn** | `0.14.2` | Exact (`==`) |
| **scipy** | `1.11` | Minimum (`>=`) |
| **matplotlib** | `3.8` | Minimum (`>=`) |
| **joblib** | `1.3` | Minimum (`>=`) |
| **openpyxl** | `3.1` | Minimum (`>=`) |

```
pip install -r requirements.txt
```

## Running

Each script has a `SETTINGS` section; run with `QUICK_TEST = True` first, then the full analysis.

| Order | Script | Purpose |
|---|---|---|
| 0 | `00_make_synthetic_data.py` | Synthetic example dataset; copy `01_data/synthetic/vitd_covid_analysis.csv` to `01_data/clean/vitd_covid_analysis.csv` |
| 1 | `04_simulation.py` | Main simulation: 27 scenarios (prevalence 2%, 10%, 23%; true AUC 0.55, 0.70, 0.85; three training sizes) x 100 repetitions, run in parallel |
| 2 | `06_sim_analysis.py` | Warning signs (stability, disagreement), variance decomposition, training size |
| 3 | `08_sim_checks.py` | Sensitivity, specificity and predictive values of the disagreement check; wrong directions at different cut-offs |
| 4 | `09_mechanism_simulation.py` | Oversampling variants (k, interpolated columns, noise, partial balancing, ADASYN, Borderline-SMOTE, regularised XGBoost) in the weak-signal scenarios |
| 5 | `10_lattice_simulation.py` | Confirmation: synthetic values rounded to the measurement resolution |
| 6 | `12_rf_tuned_simulation.py` | The same mechanism with random forest, and with XGBoost tuned by cross-validation (resampling inside the training folds only) |
| 7 | `14_mechanism_tests.py` | Tests of the explanation: effect size of 25(OH)D, BMI coarsened with different true effects, and the null scenario |

Shared modules (not run directly): `imbalance_core.py` (encoding, resampling, models, metrics, exact grouped
Shapley values), `sim_core.py` (one simulation repetition, true model), `mech_core.py` (oversampling variants, random forest and tuned XGBoost).

The main simulation takes about 7.5 hours on an 8-core, 16-thread desktop with the full data; it writes one file
per scenario and can be stopped and restarted. Scripts 09, 10 and 12 read the scenario parameters written by
`04_simulation.py`.

## Reproducibility

The summaries use repetitions 1-100 of every scenario. Age is left out of the wrong-direction counts because its
true effect is non-monotone, so a single direction is not a meaningful target for it.

Repetitions use the seed `100000 x scenario + repetition`; scripts 09, 10 and 12 use the same seeds as the main
simulation. Hyperparameters are fixed in `imbalance_core.py`.

## Licence

See `LICENSE`.

## Citation

Please cite the paper (details to be added on publication).
