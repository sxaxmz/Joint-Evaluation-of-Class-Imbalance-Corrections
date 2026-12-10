# -*- coding: utf-8 -*-
"""
SIMULATION-ONLY VERSION for the public repository: the real-data part of the published analysis is not included.
The plasmode simulation draws predictor rows from 01_data/clean/vitd_covid_analysis.csv; with the synthetic
example dataset (00_make_synthetic_data.py) the code runs, but results will differ from the paper.

10_lattice_simulation.py  -  Confirms the mechanism found in 09_mechanism_experiments.py (XGBoost only).

Hypothesis: age and 25(OH)D are recorded in whole numbers (83 and 110 distinct values). Oversampling creates
values in between (e.g. 23.4 ng/mL) that only synthetic POSITIVE cases have, so a tree model learns to
recognise synthetic cases from these values instead of learning risk -> the 25(OH)D direction is distorted.
Test: the same oversamplers, but with synthetic age and 25(OH)D rounded back to whole numbers.
If the hypothesis is right, the distortion should largely disappear after rounding.

Variants: no correction | SMOTE | SMOTE with age and 25(OH)D rounded | SMOTE with all values made real-like
          (age, 25(OH)D rounded + binary and region values rounded) | exact copies (ROS) | ROS + noise |
          ROS + noise rounded | ROS + noise added to ALL training patients (then real cases are no longer on
          whole numbers either, so synthetic cases cannot be recognised from their values)

Simulation: true AUC 0.55; prevalence 2%, 10%, 23%; 100 repetitions, as in 09_mechanism_simulation.py.
Needs in 02_code: imbalance_core.py, sim_core.py, mech_core.py (the NEW version sent with this script).
Writes: 03_outputs/tables/mech3_*.csv, mech3_results_all.xlsx, 03_outputs/lattice_simulation/,
        03_outputs/logs/mech3_run_info.txt
Run time: about 45-75 min with 14 workers. Set QUICK_TEST = True first.
"""
import sys, time, platform, warnings
from pathlib import Path
import sys as _sys
try:
    _CODE = Path(__file__).resolve().parent
except NameError:                                   # run interactively without a file name
    _CODE = Path.cwd() / '02_code' if (Path.cwd() / '02_code').exists() else Path.cwd()
_sys.path.insert(0, str(_CODE))
import config as cfg                                # shared settings: quick/full mode, data file, workers
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

# =============================================================================
# SETTINGS
# =============================================================================
RUN_SIM = True
N_SPLITS = 10
N_EXPLAIN, N_BACKGROUND, N_BOOT = 300, 200, 1000      # real data (as in 08_revision_checks.py)
SIM_SCENARIOS = [2, 11, 20]                           # true AUC 0.55, size 1x, prevalence 2% / 10% / 23%
SIM_REPS = 100
SIM_TEST, SIM_EXPLAIN, SIM_BACKGROUND = 20000, 100, 30  # as in 04_simulation.py
N_WORKERS = cfg.N_WORKERS           # all cores but one (config.py)
QUICK_TEST = cfg.QUICK               # set in config.py, or with run_all.py --quick / --full

if QUICK_TEST:
    N_SPLITS, N_EXPLAIN, N_BACKGROUND, N_BOOT, SIM_REPS = 1, 40, 20, 100, 4

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / '02_code'))
import imbalance_core as core
import mech_core as mc

DATA = cfg.DATA                     # original data if present, otherwise the synthetic example
if __name__ == '__main__':
    cfg.check_data()
TAB, LOG = cfg.TAB_DIR, ROOT / '03_outputs' / 'logs'
SIMDIR = ROOT / '03_outputs' / ('lattice_simulation_quicktest' if QUICK_TEST else 'lattice_simulation')
for p in (TAB, LOG, SIMDIR):
    p.mkdir(parents=True, exist_ok=True)
FEATS = ['Age', 'BMI', 'Vitamin D']
T0 = time.time()
def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

VARIANTS = mc.LATTICE_VARIANTS


def direction_ci(x, s, rng):
    rho = mc.spearman(x, s); n = len(x); bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, n, n); bs[b] = mc.spearman(x[i], s[i])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, lo, hi, ('negative' if hi < 0 else 'positive' if lo > 0 else 'uncertain')


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    B, y, REGIONS = core.load(DATA, 'pcr')
    n_bin = len(core.BIN)
    RAW_RANGE = {c: (B[:, j].min(), B[:, j].max()) for j, c in enumerate(core.CONT)}
    say('distinct values: ' + ', '.join(f'{c} {len(np.unique(B[:, j]))}' for j, c in enumerate(core.CONT)))
    say(f'{len(y):,} patients | variants: {len(VARIANTS)} | xgboost = {core.HAVE_XGB} | imblearn = {mc.HAVE_IMB}')
    if not core.HAVE_XGB:
        raise SystemExit('xgboost is required for this script')

    real, real_sum = pd.DataFrame(), pd.DataFrame()      # simulation-only version: no real-data part

    # =========================================================================
    # PART 2  small simulation with known truth
    # =========================================================================
    sim_sum = pd.DataFrame()
    if RUN_SIM:
        scen = (cfg.check_scenarios(), pd.read_csv(cfg.SCEN_FILE))[1]
        scen = scen[scen.scenario.isin(SIM_SCENARIOS)]
        encA = core.Encoder(REGIONS).fit(B); encA.raw_range = RAW_RANGE; Z_all = encA.scale(B); X_all = encA.onehot(Z_all)
        for sc in scen.to_dict('records'):
            fout = SIMDIR / f"lattice_scenario_{int(sc['scenario']):02d}.csv"
            if fout.exists():
                say(f"simulation scenario {int(sc['scenario'])}: already done, skipped"); continue
            t = time.time()
            out = Parallel(n_jobs=N_WORKERS, backend='loky')(
                delayed(mc.sim_rep)(sc, rep, X_all, Z_all, encA, SIM_TEST, SIM_EXPLAIN, SIM_BACKGROUND, VARIANTS, [])
                for rep in range(1, SIM_REPS + 1))
            rows = [r for o in out for r in o[0]]; errs = [o[1] for o in out if o[1]]
            if errs:
                (SIMDIR / f"lattice_scenario_{int(sc['scenario']):02d}_errors.txt").write_text('\n'.join(errs))
                say(f'  {len(errs)} repetition(s) failed - see the errors file')
            pd.DataFrame(rows).to_csv(fout, index=False)
            say(f"simulation scenario {int(sc['scenario'])} (prevalence {sc['prevalence']:.0%}): "
                f"{(time.time() - t) / 60:.1f} min")
        files = sorted(SIMDIR.glob('lattice_scenario_*.csv'))
        files = [f for f in files if not f.name.endswith('_errors.txt')]
        if files:
            sim = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            sim_sum = sim.groupby(['prevalence', 'model', 'variant'], sort=False).agg(
                runs=('rep', 'size'), AUC_change=('AUC_change', 'mean'), Cal_intercept=('Cal_intercept', 'mean'),
                explanation_accuracy=('attribution_corr', 'mean'), impossible_pct=('impossible_pct', 'mean'),
                wrong_vitd_pct=('wrong01_Vitamin D', lambda s: 100 * s.mean()),
                wrong_vitd_anysign_pct=('wrong_Vitamin D', lambda s: 100 * s.mean()),
                wrong_bmi_pct=('wrong01_BMI', lambda s: 100 * s.mean()),
                wrong_age_pct=('wrong01_Age', lambda s: 100 * s.mean())).reset_index()
            sim_sum.to_csv(TAB / 'mech3_sim_summary.csv', index=False)

    # =========================================================================
    # SAVE + PRINT
    # =========================================================================
    try:
        with pd.ExcelWriter(TAB / 'mech3_results_all.xlsx') as xw:
            if len(real_sum): real_sum.round(3).to_excel(xw, sheet_name='Real_summary', index=False)
            if len(sim_sum): sim_sum.round(2).to_excel(xw, sheet_name='Sim_summary', index=False)
            if len(real): real.round(4).to_excel(xw, sheet_name='Real_by_split', index=False)
    except Exception as e:
        say('Excel not written:', e)
    pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
    if len(real_sum):
        print('\nREAL DATA (means over splits; 25(OH)D direction classes from bootstrap CIs)')
        print(real_sum[['model', 'variant', 'AUC_change', 'Cal_intercept', 'impossible_pct', 'nn_distance_ratio',
                        'PD_corr_vitd', 'rho_Vitamin D_mean', 'n_negative_Vitamin D', 'n_uncertain_Vitamin D',
                        'n_positive_Vitamin D']].round(3).to_string(index=False))
    if len(sim_sum):
        print('\nSIMULATION (true AUC 0.55): % of runs with a wrong 25(OH)D direction (|rho| > 0.1)')
        print(sim_sum.pivot_table(index=['model', 'variant'], columns='prevalence', values='wrong_vitd_pct', sort=False)
              .round(0).to_string())
    with open(LOG / 'mech3_run_info.txt', 'w') as fh:
        fh.write(f'10_lattice_confirmation.py {time.strftime("%Y-%m-%d %H:%M")}\n'
                 f'python {platform.python_version()} | xgboost {core.HAVE_XGB} | imblearn {mc.HAVE_IMB}\n'
                 f'variants={VARIANTS}\nreal: splits={N_SPLITS} explain={N_EXPLAIN} background={N_BACKGROUND} boot={N_BOOT}\n'
                 f'sim: scenarios={SIM_SCENARIOS} reps={SIM_REPS} test={SIM_TEST} explain={SIM_EXPLAIN} '
                 f'background={SIM_BACKGROUND}\nquick_test={QUICK_TEST} runtime_min={(time.time() - T0) / 60:.1f}\n')
    say(f'Done in {(time.time() - T0) / 60:.1f} min.')
