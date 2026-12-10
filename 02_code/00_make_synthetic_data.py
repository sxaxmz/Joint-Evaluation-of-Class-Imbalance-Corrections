# -*- coding: utf-8 -*-
"""
00_make_synthetic_data.py  -  Creates a SYNTHETIC example dataset with the same structure as the analysis file,
so that the analysis scripts can be run without access to the patient data.

The patient data cannot be shared. This script does NOT read them: every value is generated from published
summary statistics only (Table 3 of the paper: means, SDs and percentages), with a simple outcome model.
No synthetic row corresponds to a real patient. Results obtained with this file will NOT reproduce the paper;
the file only allows the code to be run and checked.

Kept on purpose: age and 25(OH)D are whole numbers and BMI has two decimals, as in the real data, because the
measurement resolution matters for the mechanism studied in the paper.

Writes: 01_data/synthetic/vitd_covid_analysis.csv
The analysis scripts use it automatically when 01_data/clean/vitd_covid_analysis.csv (original data) is absent.
"""
from pathlib import Path
import numpy as np
import pandas as pd

N = 20000                 # number of synthetic records
SEED = 2026
PREVALENCE = 0.23         # target share of positive results

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
OUT = ROOT / '01_data' / 'synthetic'; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)

# ---- published summary statistics (Table 3 of the paper)
age = np.clip(np.round(rng.normal(42.0, 14.3, N)), 18, 95).astype(int)
bmi_mu, bmi_sd = 29.8, 6.3
s2 = np.log(1 + (bmi_sd / bmi_mu) ** 2)
bmi = np.clip(np.round(rng.lognormal(np.log(bmi_mu) - s2 / 2, np.sqrt(s2), N), 2), 12, 70)
shape = (21.6 / 11.8) ** 2; scale = 11.8 ** 2 / 21.6
vitd = np.clip(np.round(rng.gamma(shape, scale, N)), 1, 150).astype(int)

def bern(p, shift=None):
    if shift is None:
        return (rng.random(N) < p).astype(int)
    lp = np.log(p / (1 - p)) + shift
    return (rng.random(N) < 1 / (1 + np.exp(-lp))).astype(int)

za = (age - 42.0) / 14.3
female = bern(0.644)
current_smoker = bern(0.006)
diabetes = bern(0.302, 0.8 * za)               # more common with age (illustrative)
hypertension = bern(0.279, 0.9 * za)
cvd = bern(0.053, 0.9 * za)
respiratory = bern(0.132)
liver = bern(0.010)
kidney = bern(0.029, 0.6 * za)
rheumatic = bern(0.011)
dermatitis = bern(0.280)
any_steroid = bern(0.092)
regions = ['Qatari', 'Other GCC', 'Other MENA', 'South Asia', 'East Asia & Pacific', 'Sub-Saharan Africa',
           'Europe & Central Asia', 'North America, Australia & NZ', 'Latin America & Caribbean']
shares = np.array([39.7, 2.4, 28.4, 17.7, 4.2, 5.2, 1.5, 0.8, 0.1]); shares = shares / shares.sum()
region = rng.choice(regions, N, p=shares)

# ---- outcome: weak effects in the directions seen in Table 3 (illustrative, not estimated from patient data)
lin = (-0.10 * za + 0.08 * (np.log(bmi) - np.log(29.8)) / 0.21 - 0.10 * (np.log(vitd) - np.log(18)) / 0.6
       + 0.20 * (region == 'South Asia') - 0.40 * (region == 'Europe & Central Asia')
       - 0.30 * (region == 'North America, Australia & NZ') - 0.15 * (region == 'East Asia & Pacific')
       + 0.10 * any_steroid - 0.10 * hypertension)
b0 = np.log(PREVALENCE / (1 - PREVALENCE))
for _ in range(50):                               # adjust the intercept to the target prevalence
    b0 += np.log(PREVALENCE / (1 - PREVALENCE)) - np.log((p := 1 / (1 + np.exp(-(b0 + lin)))).mean() / (1 - p.mean()))
pcr = (rng.random(N) < 1 / (1 + np.exp(-(b0 + lin)))).astype(int)

chronic = np.c_[diabetes, hypertension, cvd, respiratory, liver, kidney, rheumatic, dermatitis]
d = pd.DataFrame(dict(
    person_id=np.arange(1, N + 1), age=age, sex=np.where(female == 1, 'Female', 'Male'), female=female,
    nationality_region=region, qatari=(region == 'Qatari').astype(int), bmi=bmi, current_smoker=current_smoker,
    pcr=pcr, pcr_excl_reactive=pcr, reactive=0, vitd=vitd,
    vitd_status=pd.cut(vitd, [0, 19.999, 29.999, 1000], labels=['deficient (<20)', 'insufficient (20-29)',
                                                               'sufficient (>=30)']).astype(str),
    diabetes=diabetes, hypertension=hypertension, cvd=cvd, respiratory=respiratory, liver=liver, kidney=kidney,
    rheumatic=rheumatic, dermatitis=dermatitis, n_chronic=chronic.sum(axis=1), any_chronic=(chronic.sum(axis=1) > 0).astype(int),
    any_steroid=any_steroid))
d.to_csv(OUT / 'vitd_covid_analysis.csv', index=False)
print(f'{N:,} synthetic records, {pcr.mean():.1%} positive -> {OUT / "vitd_covid_analysis.csv"}')
print(f'distinct values: age {d.age.nunique()}, 25(OH)D {d.vitd.nunique()}, BMI {d.bmi.nunique()}')
