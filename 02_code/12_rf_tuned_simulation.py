# -*- coding: utf-8 -*-
"""
SIMULATION-ONLY VERSION for the public repository: the real-data part of the published analysis is not included.
The plasmode simulation draws predictor rows from 01_data/clean/vitd_covid_analysis.csv; with the synthetic
example dataset (00_make_synthetic_data.py) the code runs, but results will differ from the paper.

12_rf_tuned_simulation.py  -  Two reviewer checks on the mechanism (concerns 3 and 4).

Concern 4  Does the mechanism also hold for RANDOM FOREST?
           Random forest (settings of the main analysis) with the same variants as 10_lattice_confirmation.py:
           no correction | SMOTE | SMOTE with age and 25(OH)D rounded | SMOTE with all values real-like |
           exact copies (ROS) | ROS + noise | ROS + noise rounded | noise added to all training patients
Concern 3  Is the reversal an artefact of FIXED XGBoost settings?
           XGBoost tuned separately for every variant by 3-fold cross-validated AUC over 6 settings
           (depth 2-6, min child weight 1-50, lambda 1-10). The resampling is applied inside the training folds
           only, and every validation fold contains real patients only.
           Variants: no correction | SMOTE | SMOTE with age and 25(OH)D rounded | ROS

Simulation with known truth: true AUC 0.55, prevalence 2%, 10%, 23%, 100 repetitions
        (same data and synthetic cases as 10_lattice_confirmation.py)
Age is reported but left out of the wrong-direction summaries: its true effect is non-monotone.

Needs in 02_code: imbalance_core.py, sim_core.py, mech_core.py (the NEW version sent with this script).
Writes: 03_outputs/tables/mech4_*.csv, mech4_results_all.xlsx, 03_outputs/rf_tuned_simulation/,
        03_outputs/logs/mech4_run_info.txt
Run time: about 3-5 h with 14 workers. Run QUICK_TEST = True first (about 10 min).
Part 2 saves one file per scenario and model, so an interrupted run continues where it stopped.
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
RUN_REAL = False                                      # real-data part not included in this repository
RUN_SIM = True
N_SPLITS = 10
N_EXPLAIN, N_BACKGROUND, N_BOOT = 300, 200, 1000      # real data (as in 08 and 10)
SIM_SCENARIOS = [2, 11, 20]                           # true AUC 0.55, size 1x, prevalence 2% / 10% / 23%
SIM_REPS = 100
SIM_TEST, SIM_EXPLAIN, SIM_BACKGROUND = 20000, 100, 30  # as in 04_simulation.py
N_WORKERS = cfg.N_WORKERS           # all cores but one (config.py)
QUICK_TEST = cfg.QUICK               # set in config.py, or with run_all.py --quick / --full

if QUICK_TEST:
    N_SPLITS, N_EXPLAIN, N_BACKGROUND, N_BOOT, SIM_REPS = 2, 40, 20, 100, 4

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
SIMDIR = ROOT / '03_outputs' / ('rf_tuned_simulation_quicktest' if QUICK_TEST else 'rf_tuned_simulation')
for p in (TAB, LOG, SIMDIR):
    p.mkdir(parents=True, exist_ok=True)
FEATS = ['Age', 'BMI', 'Vitamin D']
SUM_FEATS = ['BMI', 'Vitamin D']
PLAN = {'Random forest': mc.RF_VARIANTS, 'Tuned XGBoost': mc.TUNED_VARIANTS}
T0 = time.time()
def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def direction_ci(x, s, rng):
    rho = mc.spearman(x, s); n = len(x); bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, n, n); bs[b] = mc.spearman(x[i], s[i])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, lo, hi, ('negative' if hi < 0 else 'positive' if lo > 0 else 'uncertain')


def real_split(seed, B, y, REGIONS, RAW_RANGE):
    """One train/test split of the real data: every model and variant in PLAN."""
    warnings.filterwarnings('ignore')
    core.N_JOBS = 1
    n_bin = len(core.BIN); rows = []
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=seed)
    enc = core.Encoder(REGIONS).fit(B[itr]); enc.raw_range = RAW_RANGE
    Xtr, Xte = enc.onehot(enc.scale(B[itr])), enc.onehot(enc.scale(B[ite]))
    ytr, yte = y[itr], y[ite]; gidx = enc.group_index()
    rb = np.random.default_rng(seed + 11)                    # same explained patients as 08 and 10
    XE = Xte[rb.choice(len(Xte), N_EXPLAIN, replace=False)]
    XB = Xtr[rb.choice(len(Xtr), N_BACKGROUND, replace=False)]
    for model, variants in PLAN.items():
        auc0, rho0 = np.nan, {}
        for v in variants:
            t = time.time()
            mod, best, new = mc.fit_model(model, v, Xtr, ytr, seed, n_bin, enc)
            f = lambda X, m=mod: m.predict_proba(X)[:, 1]
            p = f(Xte); auc = roc_auc_score(yte, p)
            if v == 'none':
                auc0 = auc
            phi = core.grouped_shapley(f, XE, XB, gidx)
            row = dict(seed=seed, model=model, variant=mc.VLABEL[v], settings=mc.settings_label(best),
                       n_synthetic=len(new), AUC=auc, AUC_change=auc - auc0,
                       Cal_intercept=core.cal_intercept(yte, p), Cal_slope=core.cal_slope(yte, p),
                       Mean_predicted_risk=p.mean())
            rboot = np.random.default_rng(seed + 99)
            for g in FEATS:
                rho, lo, hi, cls = direction_ci(XE[:, gidx[g][0]], phi[:, core.GN.index(g)], rboot)
                if v == 'none':
                    rho0[g] = (rho, cls)
                r0, c0 = rho0[g]
                row.update({f'rho_{g}': rho, f'ci_low_{g}': lo, f'ci_high_{g}': hi, f'class_{g}': cls,
                            f'reversed_ci_{g}': int({c0, cls} == {'negative', 'positive'}),
                            f'sign_differs_{g}': int(np.sign(rho) != np.sign(r0))})
            row['minutes'] = (time.time() - t) / 60
            rows.append(row)
    return rows


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    B, y, REGIONS = core.load(DATA, 'pcr')
    RAW_RANGE = {c: (B[:, j].min(), B[:, j].max()) for j, c in enumerate(core.CONT)}
    say(f'{len(y):,} patients | xgboost = {core.HAVE_XGB} | imblearn = {mc.HAVE_IMB} | quick_test = {QUICK_TEST}')
    if not core.HAVE_XGB:
        raise SystemExit('xgboost is required for this script')

    # =========================================================================
    # PART 1  real data (splits run in parallel)
    # =========================================================================
    real, real_sum = pd.DataFrame(), pd.DataFrame()
    if RUN_REAL:
        out = Parallel(n_jobs=min(N_WORKERS, N_SPLITS), backend='loky')(
            delayed(real_split)(seed, B, y, REGIONS, RAW_RANGE) for seed in range(1, N_SPLITS + 1))
        real = pd.DataFrame([r for o in out for r in o])
        say(f'real data: {N_SPLITS} splits done')
        agg = dict(AUC=('AUC', 'mean'), AUC_change=('AUC_change', 'mean'), Cal_intercept=('Cal_intercept', 'mean'),
                   Cal_slope=('Cal_slope', 'mean'), Mean_predicted_risk=('Mean_predicted_risk', 'mean'))
        for g in SUM_FEATS:
            agg.update({f'rho_{g}_mean': (f'rho_{g}', 'mean'),
                        f'n_negative_{g}': (f'class_{g}', lambda s: int((s == 'negative').sum())),
                        f'n_uncertain_{g}': (f'class_{g}', lambda s: int((s == 'uncertain').sum())),
                        f'n_positive_{g}': (f'class_{g}', lambda s: int((s == 'positive').sum())),
                        f'n_reversed_ci_{g}': (f'reversed_ci_{g}', 'sum'),
                        f'n_sign_differs_{g}': (f'sign_differs_{g}', 'sum')})
        real_sum = real.groupby(['model', 'variant'], sort=False).agg(**agg).reset_index()
        real.to_csv(TAB / 'mech4_real_by_split.csv', index=False)
        real_sum.to_csv(TAB / 'mech4_real_summary.csv', index=False)

    # =========================================================================
    # PART 2  simulation with known truth (one file per scenario and model)
    # =========================================================================
    sim, sim_sum, tuned = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if RUN_SIM:
        scen = (cfg.check_scenarios(), pd.read_csv(cfg.SCEN_FILE))[1]
        scen = scen[scen.scenario.isin(SIM_SCENARIOS)]
        encA = core.Encoder(REGIONS).fit(B); encA.raw_range = RAW_RANGE; X_all = encA.onehot(encA.scale(B))
        for sc in scen.to_dict('records'):
            for model, variants in PLAN.items():
                tag = f"scenario_{int(sc['scenario']):02d}_{model.replace(' ', '_')}"
                fout = SIMDIR / f'{tag}.csv'
                if fout.exists():
                    say(f'{tag}: already done, skipped'); continue
                t = time.time()
                out = Parallel(n_jobs=N_WORKERS, backend='loky')(
                    delayed(mc.sim_rep_models)(sc, rep, X_all, encA, SIM_TEST, SIM_EXPLAIN, SIM_BACKGROUND,
                                               {model: variants})
                    for rep in range(1, SIM_REPS + 1))
                rows = [r for o in out for r in o[0]]; errs = [o[1] for o in out if o[1]]
                if errs:
                    (SIMDIR / f'{tag}_errors.txt').write_text('\n'.join(errs))
                    say(f'  {len(errs)} repetition(s) failed - see the errors file')
                pd.DataFrame(rows).to_csv(fout, index=False)
                say(f"{tag} (prevalence {sc['prevalence']:.0%}): {(time.time() - t) / 60:.1f} min")
        files = sorted(SIMDIR.glob('scenario_*.csv'))
        if files:
            sim = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            sim_sum = sim.groupby(['prevalence', 'model', 'variant'], sort=False).agg(
                runs=('rep', 'size'), AUC_change=('AUC_change', 'mean'), Cal_intercept=('Cal_intercept', 'mean'),
                explanation_accuracy=('attribution_corr', 'mean'),
                wrong_vitd_pct=('wrong01_Vitamin D', lambda s: 100 * s.mean()),
                wrong_vitd_anysign_pct=('wrong_Vitamin D', lambda s: 100 * s.mean()),
                wrong_bmi_pct=('wrong01_BMI', lambda s: 100 * s.mean())).reset_index()
            sim_sum.to_csv(TAB / 'mech4_sim_summary.csv', index=False)
            tuned = sim[sim.model == 'Tuned XGBoost'].groupby(['variant', 'settings'], sort=False) \
                .size().rename('runs').reset_index()

    # settings chosen by the tuning (real data and simulation)
    tuned_real = real[real.model == 'Tuned XGBoost'].groupby(['variant', 'settings'], sort=False).size() \
        .rename('splits').reset_index() if len(real) else pd.DataFrame()

    # =========================================================================
    # SAVE + PRINT
    # =========================================================================
    try:
        with pd.ExcelWriter(TAB / 'mech4_results_all.xlsx') as xw:
            if len(real_sum): real_sum.round(3).to_excel(xw, sheet_name='Real_summary', index=False)
            if len(sim_sum): sim_sum.round(2).to_excel(xw, sheet_name='Sim_summary', index=False)
            if len(tuned_real): tuned_real.to_excel(xw, sheet_name='Tuned_settings_real', index=False)
            if len(tuned): tuned.to_excel(xw, sheet_name='Tuned_settings_sim', index=False)
            if len(real): real.round(4).to_excel(xw, sheet_name='Real_by_split', index=False)
    except Exception as e:
        say('Excel not written:', e)
    pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
    if len(real_sum):
        print('\nREAL DATA (means over splits; 25(OH)D direction classes from bootstrap CIs)')
        print(real_sum[['model', 'variant', 'AUC', 'AUC_change', 'Cal_intercept', 'rho_Vitamin D_mean',
                        'n_negative_Vitamin D', 'n_uncertain_Vitamin D', 'n_positive_Vitamin D',
                        'n_reversed_ci_Vitamin D', 'n_sign_differs_Vitamin D']].round(3).to_string(index=False))
    if len(sim_sum):
        print('\nSIMULATION (true AUC 0.55): % of runs with a wrong 25(OH)D direction (|rho| > 0.1)')
        print(sim_sum.pivot_table(index=['model', 'variant'], columns='prevalence', values='wrong_vitd_pct', sort=False)
              .round(0).to_string())
    with open(LOG / 'mech4_run_info.txt', 'w') as fh:
        fh.write(f'12_rf_tuned_checks.py {time.strftime("%Y-%m-%d %H:%M")}\n'
                 f'python {platform.python_version()} | xgboost {core.HAVE_XGB} | imblearn {mc.HAVE_IMB}\n'
                 f'plan={PLAN}\ntune_grid={mc.TUNE_GRID}\n'
                 f'real: splits={N_SPLITS} explain={N_EXPLAIN} background={N_BACKGROUND} boot={N_BOOT}\n'
                 f'sim: scenarios={SIM_SCENARIOS} reps={SIM_REPS} test={SIM_TEST} explain={SIM_EXPLAIN} '
                 f'background={SIM_BACKGROUND}\nquick_test={QUICK_TEST} runtime_min={(time.time() - T0) / 60:.1f}\n')
    say(f'Done in {(time.time() - T0) / 60:.1f} min.')
