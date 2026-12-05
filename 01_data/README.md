# Data

The patient data (Primary Health Care Corporation, Qatar) cannot be shared and are not included.

- `raw/` and `clean/` are excluded from version control (see `.gitignore`).
- `synthetic/` holds the synthetic example created by `02_code/00_make_synthetic_data.py`, generated from
  published summary statistics only. It contains no patient records.

The simulation scripts read `01_data/clean/vitd_covid_analysis.csv`; copy the synthetic file there to run them.
Columns used: age, bmi, vitd (25(OH)D, ng/mL), female, diabetes, hypertension, cvd, respiratory, liver, kidney,
rheumatic, dermatitis, current_smoker, any_steroid, nationality_region, pcr (0/1).
