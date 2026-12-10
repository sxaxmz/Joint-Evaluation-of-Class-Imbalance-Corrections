# -*- coding: utf-8 -*-
"""
04_simulation.py  -  Plasmode simulation with known truth (runs in parallel; works from Spyder with F5).

Design (27 scenarios):
  positive rate        2%, 10%, 23%           (2% as Carriero et al. 2025; 23% = our data)
  true AUC (signal)    0.55, 0.70, 0.85       (0.55 = our data; 0.70 acceptable; 0.85 as Carriero et al.)
  training size        0.5x, 1x, 2x the minimum required sample size (Riley et al. 2020), capped at N_CAP
  repetitions          N_REPS per scenario
Each repetition: training and test rows drawn from the 86,907 real patients, outcome simulated from the true
model, 4 models x 10 strategies evaluated on an independent test set, explanations compared with the TRUE
Shapley values.

Needs in 02_code: imbalance_core.py, sim_core.py. Reads 01_data/clean/vitd_covid_analysis.csv.
Writes: 03_outputs/simulation/  (one file per scenario -> safe to stop and restart)
        03_outputs/tables/sim_*.csv, sim_results_all.xlsx
        03_outputs/figures/sim_fig*.png

STEP 1: set QUICK_TEST = True, press F5 (about 10-20 min). It checks everything and prints the projected time.
STEP 2: set QUICK_TEST = False, press F5, leave it overnight. Re-running skips scenarios already finished.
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
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

# =============================================================================
# SETTINGS
# =============================================================================
QUICK_TEST = cfg.QUICK               # set in config.py, or with run_all.py --quick / --full
N_REPS = 100                    # repetitions per scenario (full run)
N_WORKERS = cfg.N_WORKERS           # all cores but one (config.py)
PREVALENCES = [0.02, 0.10, 0.23]
TARGET_AUCS = [0.55, 0.70, 0.85]
SIZE_MULTIPLES = [0.5, 1.0, 2.0]
N_CAP = 50000                   # maximum training size (weak-signal / rare-outcome scenarios need far more)
N_MIN_FLOOR = 500               # minimum training size
N_TEST = 20000                  # independent test set per repetition
N_EXPLAIN, N_BACKGROUND = 100, 30
CV_FOLDS = 3                    # folds for the threshold / recalibration models
N_PARAMS = 22                   # model parameters, for the minimum sample size

if QUICK_TEST:
    N_REPS = 2

# =============================================================================
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / '02_code'))
import imbalance_core as core
import sim_core

DATA = cfg.DATA                     # original data if present, otherwise the synthetic example
if __name__ == '__main__':
    cfg.check_data()
SIM = cfg.SIM_DIR
TAB, FIG, LOG = cfg.TAB_DIR, cfg.FIG_DIR, ROOT / '03_outputs' / 'logs'
for p in (SIM, TAB, FIG, LOG):
    p.mkdir(parents=True, exist_ok=True)
PRE = 'simquick_' if QUICK_TEST else 'sim_'


def riley_min_n(r2cs, prev, P=N_PARAMS):
    """Riley et al. (BMJ 2020) minimum sample size for a binary outcome: max of criteria 1-3."""
    s1 = 0.9
    n1 = P / ((s1 - 1) * np.log(1 - r2cs / s1))
    max_r2 = 1 - (prev ** prev * (1 - prev) ** (1 - prev)) ** 2
    s2 = r2cs / (r2cs + 0.05 * max_r2)
    n2 = P / ((s2 - 1) * np.log(1 - r2cs / s2))
    n3 = (1.96 / 0.05) ** 2 * prev * (1 - prev)
    return int(np.ceil(max(n1, n2, n3)))


def calibrate_truth(tm, X_all, prev, auc):
    """Find slope k and intercept b0 so that the true model has the target prevalence and expected AUC."""
    lin = tm.lin(X_all)
    def b0_for(k):
        return brentq(lambda b: (1 / (1 + np.exp(-(b + k * lin)))).mean() - prev, -40, 40)
    def exp_auc(k):
        p = 1 / (1 + np.exp(-(b0_for(k) + k * lin)))
        return roc_auc_score(np.r_[np.zeros(len(p)), np.ones(len(p))], np.r_[p, p], sample_weight=np.r_[1 - p, p])
    k = brentq(lambda k: exp_auc(k) - auc, 0.01, 15); b0 = b0_for(k)
    p = 1 / (1 + np.exp(-(b0 + k * lin)))
    ll = np.mean(p * np.log(p) + (1 - p) * np.log(1 - p)); ll0 = prev * np.log(prev) + (1 - prev) * np.log(1 - prev)
    return k, b0, 1 - np.exp(-2 * (ll - ll0))


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    T0 = time.time()
    B, _, REGIONS = core.load(DATA, 'pcr')
    enc = core.Encoder(REGIONS).fit(B)
    Z_all = enc.scale(B); X_all = enc.onehot(Z_all)
    tm = sim_core.TrueModel(enc.cols, X_all)

    # ---------------- scenarios
    rows, sid = [], 0
    for prev in PREVALENCES:
        for auc in TARGET_AUCS:
            k, b0, r2 = calibrate_truth(tm, X_all, prev, auc)
            nmin = riley_min_n(r2, prev)
            for mult in SIZE_MULTIPLES:
                sid += 1
                n = int(max(N_MIN_FLOOR, round(mult * nmin)))
                rows.append(dict(scenario=sid, prevalence=prev, target_auc=auc, size_multiple=mult,
                                 riley_min_n=nmin, n_train=min(n, N_CAP), capped=int(n > N_CAP),
                                 true_k=k, true_b0=b0, true_R2_CoxSnell=r2))
    scen = pd.DataFrame(rows)
    scen.to_csv(TAB / f'{PRE}scenarios.csv', index=False)
    print(scen[['scenario', 'prevalence', 'target_auc', 'size_multiple', 'riley_min_n', 'n_train', 'capped']]
          .to_string(index=False))
    print(f'\n{len(scen)} scenarios x {N_REPS} repetitions, {N_WORKERS} parallel workers | '
          f'gradient boosting = {"XGBoost" if core.HAVE_XGB else "HistGradientBoosting"} | '
          f'imbalanced-learn = {core.HAVE_IMB}\n', flush=True)

    # ---------------- run (one file per scenario; finished scenarios are skipped)
    timing = []
    for scd in scen.to_dict('records'):
        scd['scenario'], scd['n_train'] = int(scd['scenario']), int(scd['n_train'])
        sc = pd.Series(scd)
        f_perf, f_expl = SIM / f"scenario_{scd['scenario']:02d}_perf.csv", SIM / f"scenario_{scd['scenario']:02d}_expl.csv"
        if f_perf.exists() and f_expl.exists():
            print(f"scenario {scd['scenario']:2d}: already done, skipped", flush=True); continue
        t = time.time()
        out = Parallel(n_jobs=N_WORKERS, backend='loky')(
            delayed(sim_core.run_rep_safe)(scd, rep, X_all, Z_all, sc.true_k, sc.true_b0, enc,
                                      N_TEST, N_EXPLAIN, N_BACKGROUND, CV_FOLDS)
            for rep in range(1, N_REPS + 1))
        perf = pd.DataFrame([r for o in out for r in o[0]]); expl = pd.DataFrame([r for o in out for r in o[1]])
        errors = [o[2] for o in out if o[2]]
        if errors:
            with open(SIM / f"scenario_{scd['scenario']:02d}_errors.txt", 'w') as fh:
                fh.write('\n'.join(errors))
            print(f"    {len(errors)} repetition(s) failed and were skipped - see scenario_{scd['scenario']:02d}_errors.txt")
        perf.to_csv(f_perf, index=False); expl.to_csv(f_expl, index=False)
        dt = time.time() - t; timing.append(dict(scenario=scd['scenario'], n_train=scd['n_train'], seconds=dt))
        print(f"scenario {scd['scenario']:2d}/{len(scen)} (prev {scd['prevalence']:.0%}, AUC {scd['target_auc']}, "
              f"n={scd['n_train']:,}): {dt / 60:.1f} min"
              f" | total {(time.time() - T0) / 60:.0f} min", flush=True)

    if QUICK_TEST and timing:
        tdf = pd.DataFrame(timing)
        # time per repetition ~ proportional within a scenario; workers run N_WORKERS reps at once
        per_rep = tdf.seconds / np.ceil(N_REPS / N_WORKERS)
        proj = (per_rep * np.ceil(200 / N_WORKERS)).sum() / 3600
        print(f'\nProjected full run (200 repetitions): about {proj:.1f} hours '
              f'(rough: the quick test cannot use all workers).')

    # ---------------- combine and summarise
    perf = pd.concat([pd.read_csv(f) for f in sorted(SIM.glob('scenario_*_perf.csv'))], ignore_index=True)
    expl = pd.concat([pd.read_csv(f) for f in sorted(SIM.glob('scenario_*_expl.csv'))], ignore_index=True)
    perf, expl = perf[perf.rep <= N_REPS], expl[expl.rep <= N_REPS]      # same number of repetitions everywhere
    keys = ['scenario', 'prevalence', 'target_auc', 'size_multiple', 'n_train', 'capped', 'model', 'strategy']
    pm = ['AUC', 'AUC_change', 'oracle_AUC', 'AP', 'Brier', 'Cal_slope', 'Cal_intercept', 'Mean_predicted_risk',
          'Risk_MAE_vs_truth', 'Sensitivity', 'Specificity', 'F1', 'Net_benefit_at_prev']
    g = perf.groupby(keys)
    perf_sum = g[pm].mean().add_suffix('_mean').join(g[pm].std().add_suffix('_sd'))
    perf_sum['n_reps'] = g.size()
    perf_sum['AUC_change_MCSE'] = perf_sum['AUC_change_sd'] / np.sqrt(perf_sum['n_reps'])
    perf_sum['AUC_lower_than_none_%'] = g['AUC_change'].apply(lambda s: 100 * (s < -1e-12).mean())
    perf_sum = perf_sum.reset_index()
    em = ['tau_vs_truth', 'attribution_corr', 'attribution_error_rel', 'top_feature_correct', 'n_directions_wrong'] + \
         [f'flip_{x}' for x in sim_core.SINGLE] + [f'dir_{x}' for x in sim_core.SINGLE]
    ge = expl.groupby(keys)
    expl_sum = ge[em].mean().reset_index()
    for c in ['top_feature_correct'] + [f'flip_{x}' for x in sim_core.SINGLE]:
        expl_sum[c] = 100 * expl_sum[c]
    expl_sum = expl_sum.rename(columns={c: c + '_%' for c in ['top_feature_correct'] +
                                        [f'flip_{x}' for x in sim_core.SINGLE]})
    perf_sum.to_csv(TAB / f'{PRE}performance_summary.csv', index=False)
    expl_sum.to_csv(TAB / f'{PRE}explanations_summary.csv', index=False)
    try:
        with pd.ExcelWriter(TAB / f'{PRE}results_all.xlsx') as xw:
            scen.to_excel(xw, sheet_name='Scenarios', index=False)
            perf_sum.round(4).to_excel(xw, sheet_name='Performance_summary', index=False)
            expl_sum.round(3).to_excel(xw, sheet_name='Explanations_summary', index=False)
    except Exception as e:
        print('Excel workbook skipped:', e)
    with open(LOG / f'{PRE}run_info.txt', 'w') as fh:
        fh.write(f'quick_test={QUICK_TEST}; reps={N_REPS}; workers={N_WORKERS}; cap={N_CAP}; test={N_TEST}; '
                 f'explain={N_EXPLAIN}; background={N_BACKGROUND}; cv_folds={CV_FOLDS}\n'
                 f'true weights={sim_core.TRUE_WEIGHTS}; age^2={sim_core.AGE_SQ}; bmi x diabetes={sim_core.BMI_X_DIAB}\n'
                 f'XGBoost={core.HAVE_XGB}; imbalanced-learn={core.HAVE_IMB}; python={platform.python_version()}; '
                 f'runtime_min={(time.time() - T0) / 60:.1f}\n')

    # ---------------- figures (averaged over the three training sizes)
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
    GBL = 'XGBoost' if core.HAVE_XGB else 'GB'
    MLAB = {'LR': 'LR', 'RF': 'RF', 'GB': GBL}
    def heat(df, value, strategies, fname, title, cmap, center=None, fmt='{:.3f}'):
        models = sim_core.MODELS
        fig, axs = plt.subplots(len(strategies), len(models), figsize=(3.1 * len(models), 2.5 * len(strategies)),
                                squeeze=False)
        sub = df[df.strategy.isin([core.LABEL[s] for s in strategies])]
        vmax = np.nanmax(np.abs(sub[value])) if center is not None else np.nanmax(sub[value])
        vmin = -vmax if center is not None else np.nanmin(sub[value])
        for i, s in enumerate(strategies):
            for j, m in enumerate(models):
                ax = axs[i, j]
                t = df[(df.model == m) & (df.strategy == core.LABEL[s])] \
                    .groupby(['prevalence', 'target_auc'])[value].mean().unstack()
                ax.imshow(t.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
                for a in range(t.shape[0]):
                    for b in range(t.shape[1]):
                        ax.text(b, a, fmt.format(t.values[a, b]), ha='center', va='center', fontsize=8.5)
                ax.set_xticks(range(t.shape[1]), [f'AUC {c}' for c in t.columns], fontsize=8)
                ax.set_yticks(range(t.shape[0]), [f'{r:.0%}' for r in t.index], fontsize=8)
                if i == 0: ax.set_title(MLAB[m], fontsize=10)
                if j == 0: ax.set_ylabel(f'{core.LABEL[s]}\npositive rate', fontsize=8.5)
        fig.suptitle(title, x=0.01, ha='left', weight='bold')
        fig.tight_layout(); fig.savefig(FIG / fname, dpi=200); plt.close(fig)
    heat(perf_sum.rename(columns={'AUC_change_mean': 'v'}), 'v', ['weight', 'smote', 'smotenc'],
         f'{PRE}fig1_auc_change.png', 'AUC change vs no correction (mean over repetitions)', 'RdBu', center=0)
    heat(expl_sum, 'flip_Vitamin D_%', ['none', 'smote', 'smote+platt'], f'{PRE}fig2_vitd_flips.png',
         '% of repetitions where the vitamin D direction is WRONG (vs the true model)', 'Reds', fmt='{:.0f}')
    heat(expl_sum, 'attribution_error_rel', ['none', 'smote', 'smote+platt'], f'{PRE}fig3_attribution_error.png',
         'Explanation error vs the true Shapley values (relative; 0 = perfect)', 'Reds', fmt='{:.2f}')
    heat(expl_sum, 'attribution_corr', ['none', 'smote', 'smote+platt'], f'{PRE}fig5_attribution_pattern.png',
         'Correlation between model and true Shapley values (pattern only; 1 = perfect)', 'Greens', fmt='{:.2f}')
    heat(perf_sum.rename(columns={'Cal_intercept_mean': 'v'}), 'v', ['none', 'smote', 'smote+platt'],
         f'{PRE}fig4_calibration_intercept.png', 'Calibration intercept (0 = correct average risk)', 'RdBu',
         center=0, fmt='{:.2f}')
    print(f'\nDone in {(time.time() - T0) / 60:.1f} min. Tables: {TAB} | figures: {FIG}')
