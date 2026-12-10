[![DOI](https://zenodo.org/badge/github/1485051031.svg)](https://doi.org/10.5281/zenodo.25073099)


# Balanced but Misleading? Simulation code

Simulation code for the paper *"Balanced but Misleading? Effects of Class-Imbalance Corrections on Calibration and
Shapley Explanations for SARS-CoV-2 Test Positivity: A Case Study and Plasmode Simulation"* (Mollazehi, Hussein and
Abdel-Salam).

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
all scripts run, but results will differ from those in the paper. It is included as
`01_data/synthetic/vitd_covid_analysis.csv` and can be recreated with the same seed.

### What this repository does and does not reproduce

- **Demonstrating the workflow (possible with this repository).** With the synthetic dataset, every script runs in
  the documented order and produces the same kinds of tables and figures as in the paper. This shows how the
  simulation, the explanations and the checks were computed.
- **Reproducing the published numbers (not possible with this repository alone).** The values in the paper come
  from the plasmode simulation built on the real patient data. Because the synthetic dataset only matches published
  summary statistics, the simulated scenarios, and therefore every number in the results, differ from those in the
  paper. Reproducing the published values requires the original data, which are available only with approval from
  the Primary Health Care Corporation (PHCC), as the data custodian, and the relevant ethics authorities.
- **Real-data analyses (not included).** The code for the real-data case study is available from the corresponding
  author on reasonable request.

## Requirements

Python 3.11 or later; the pinned versions in `requirements.txt` (NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0,
XGBoost 3.4.1, imbalanced-learn 0.14.2) are those used for the paper, which was run with Python 3.14.6. Either

```
pip install -r requirements.txt
```

or, with conda,

```
conda env create -f environment.yml
conda activate imbalance-shap
```

## Running

From the repository folder, one command runs every step in order:

```
python run_all.py --quick     # every step with a few repetitions: checks the whole workflow in minutes
python run_all.py --full      # the full analysis (many hours: the main simulation alone takes about 7.5 h
                              # on an 8-core, 16-thread desktop)
```

- **Data.** The scripts use `01_data/clean/vitd_covid_analysis.csv` if it exists (the original data, not shared),
  otherwise the synthetic example `01_data/synthetic/vitd_covid_analysis.csv`. If neither exists, `run_all.py`
  first creates the synthetic dataset with `00_make_synthetic_data.py`. No file needs to be copied by hand.
- **Quick and full runs are kept apart.** Quick runs write to `03_outputs/*_quicktest` folders, so they never
  overwrite the results of a full run.
- **Stopping and continuing.** The run stops at the first step that fails and says how to continue
  (`python run_all.py --full --from <script>`). Long steps save one file per scenario and skip finished ones.
- **Workers.** All cores but one, at most 14; change with `--workers N`. The number of workers does not change
  the results.
- **Log.** Package versions and the time of each step are written to `03_outputs/logs/run_all_<mode>.txt`.
- **Running one script** (for example in Spyder): set `QUICK_DEFAULT` in `02_code/config.py`, then run the
  scripts in this order:

| Order | Script | Purpose |
|---|---|---|
| 0 | `00_make_synthetic_data.py` | Synthetic example dataset (only needed if it is missing) |
| 1 | `04_simulation.py` | Main simulation: 27 scenarios (prevalence 2%, 10%, 23%; true AUC 0.55, 0.70, 0.85; three training sizes) x 100 repetitions |
| 2 | `06_sim_analysis.py` | Warning signs (stability, disagreement), drop in R² by design factor, training size |
| 3 | `08_sim_checks.py` | Sensitivity, specificity and predictive values of the disagreement check; wrong directions at different cut-offs |
| 4 | `09_mechanism_simulation.py` | Oversampling variants (k, interpolated columns, noise, partial balancing, ADASYN, Borderline-SMOTE, regularised XGBoost) |
| 5 | `10_lattice_simulation.py` | Synthetic values rounded to the measurement resolution |
| 6 | `12_rf_tuned_simulation.py` | The same mechanism with random forest, and with XGBoost tuned by cross-validation |
| 7 | `14_mechanism_tests.py` | Effect size of 25(OH)D, BMI coarsened with different true effects, and the null scenario |

Steps 4–7 read the scenario file written by step 1 in the same mode.

## Scripts, tables and figures

The table lists which simulation results of the paper each script produces. Run with the synthetic dataset, the
scripts reproduce the workflow and the layout of these results, not their exact values.

| Script | Simulation results in the paper |
|---|---|
| `04_simulation.py` | Table 2 (scenarios and minimum sample sizes); the repetition-level results behind Tables 6, 7 and S8 and Figures 4, 5, S1 and S2 |
| `06_sim_analysis.py` | Tables S10 and S18; Figure 7 (panel A), Figures S3 and S4 |
| `08_sim_checks.py` | Tables S9 and S19; Figure 7 (panel B) |
| `09_mechanism_simulation.py` | Simulation columns of Table S13 (oversampling variants, ADASYN, Borderline-SMOTE, regularised XGBoost) |
| `10_lattice_simulation.py` | Simulation columns of Table 8 and of the rounded variants in Table S13; Figure 6 (panel C) |
| `12_rf_tuned_simulation.py` | Simulation columns of Table S14 (random forest and tuned XGBoost) |
| `14_mechanism_tests.py` | Tables S16 and S17 (effect size of 25(OH)D, coarsened BMI, null scenario) |

Not included: the real-data results (Tables 3–5, S1–S7, S11 and S12; Figures 1–3, S5 and S6, and the real-data
columns of Tables 8 and S13–S15), the simulation columns of Table S15, which were produced together with real-data
analyses, and the script that draws the published figures from these result tables.

Shared modules (not run directly): `config.py` (quick or full mode, data file, workers, output folders), `imbalance_core.py` (encoding, resampling, models, metrics, exact grouped
Shapley values), `sim_core.py` (one simulation repetition, true model), `mech_core.py` (oversampling variants, random forest and tuned XGBoost).


## Reproducibility

- **Same numbers on the synthetic data.** All randomness is seeded: the synthetic dataset uses seed 2026, each
  simulation repetition uses the seed `100000 x scenario + repetition`, and every resampling step and model gets
  a seed derived from it. With the package versions in `requirements.txt`, running the workflow on another computer
  therefore gives the same numbers on the synthetic data. Differences in the last decimal places are possible
  between operating systems or processors, because of floating-point rounding in the numerical libraries.
- **The published numbers need the original data.** The simulation draws predictor rows from the analysis file,
  so the same seeds applied to the synthetic data give different numbers from those in the paper. Reproducing the
  published values requires the original data (approval from PHCC and the ethics authorities) and the real-data
  cleaning code, which is available from the corresponding author on request.
- The summaries use repetitions 1-100 of every scenario. Age is left out of the wrong-direction counts because its
  true effect is non-monotone, so a single direction is not a meaningful target for it.
- Hyperparameters are fixed in `imbalance_core.py`; shared settings (mode, data file, workers) are in `config.py`.

## Licence

See `LICENSE`.

## Citation

Please cite the paper (details to be added on publication).
