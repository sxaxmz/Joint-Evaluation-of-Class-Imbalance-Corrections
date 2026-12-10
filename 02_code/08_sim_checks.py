# -*- coding: utf-8 -*-
"""
08_sim_checks.py  -  Checks on the existing simulation files (no new simulation; simulation-only repository version).
  - sensitivity, specificity, PPV and NPV of the disagreement check (corrected vs uncorrected model)
  - percentage of wrong directions at cut-offs 0, 0.05, 0.10 and 0.20
Reads : 03_outputs/simulation/scenario_*_expl.csv (from 04_simulation.py)
Writes: 03_outputs/tables/rev_sim_disagreement_check.csv, rev_sim_wrong_by_cutoff.csv
"""
import time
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

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
SIM_DIR = cfg.SIM_DIR               # simulation or simulation_quicktest, matching the mode
TAB = cfg.TAB_DIR; TAB.mkdir(parents=True, exist_ok=True)
MODELS = ['LR', 'RF', 'GB']
MLAB = {'LR': 'Logistic regression', 'RF': 'Random forest', 'GB': 'XGBoost'}
FEATS = ['BMI', 'Vitamin D']   # age excluded: its true effect is non-monotone, so a single direction is not a valid target
CUTS = [0.0, 0.05, 0.10, 0.20]
T0 = time.time()
def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)

# =============================================================================
# PART E  (existing simulation files)
# =============================================================================
sim_conf, sim_cut = pd.DataFrame(), pd.DataFrame()
files = sorted(SIM_DIR.glob('scenario_*_expl.csv'))
if files:
    ex = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ex = ex[ex.model.isin(MODELS) & (ex.rep <= 100)]   # scenarios 1-2 had 200 repetitions; keep 1-100 everywhere
    k = ['scenario', 'rep', 'model']
    b0 = ex[ex.strategy == 'No correction'][k + [f'dir_{g}' for g in FEATS]]
    conf_rows, cut_rows = [], []
    for s in [x for x in ex.strategy.unique() if x not in ('No correction', 'Threshold tuning')]:
        mm = ex[ex.strategy == s].merge(b0, on=k, suffixes=('', '_none'))
        for g in FEATS:
            dd, d0, t = mm[f'dir_{g}'], mm[f'dir_{g}_none'], mm[f'true_dir_{g}']
            ok = dd.notna() & d0.notna() & t.notna() & (t.abs() > 0.1)
            for mdl in MODELS:
                for auc_lvl in ['all'] + sorted(mm.target_auc.unique()):
                    sel = ok & (mm.model == mdl) & ((mm.target_auc == auc_lvl) if auc_lvl != 'all' else True)
                    if sel.sum() == 0:
                        continue
                    wrong = (np.sign(dd[sel]) != np.sign(t[sel])).values
                    flag = (np.sign(dd[sel]) != np.sign(d0[sel])).values
                    tp, fp = (wrong & flag).sum(), (~wrong & flag).sum()
                    fn, tn = (wrong & ~flag).sum(), (~wrong & ~flag).sum()
                    conf_rows.append(dict(model=MLAB[mdl], strategy=s, feature=g, true_auc=auc_lvl, runs=int(sel.sum()),
                                          wrong_pct=100 * wrong.mean(), flagged_pct=100 * flag.mean(),
                                          sensitivity=100 * tp / (tp + fn) if tp + fn else np.nan,
                                          specificity=100 * tn / (tn + fp) if tn + fp else np.nan,
                                          PPV=100 * tp / (tp + fp) if tp + fp else np.nan,
                                          NPV=100 * tn / (tn + fn) if tn + fn else np.nan))
                # wrong direction at different cut-offs (both |model| and |truth| above the cut-off)
                for prev in sorted(mm.prevalence.unique()):
                    for auc_lvl in sorted(mm.target_auc.unique()):
                        sel = (mm.model == mdl) & (mm.prevalence == prev) & (mm.target_auc == auc_lvl) & dd.notna() & t.notna()
                        if sel.sum() == 0:
                            continue
                        row = dict(model=MLAB[mdl], strategy=s, feature=g, prevalence=prev, true_auc=auc_lvl, runs=int(sel.sum()))
                        for c in CUTS:
                            row[f'wrong_pct_cut_{c:.2f}'] = 100 * ((np.sign(dd[sel]) != np.sign(t[sel])) &
                                                                    (dd[sel].abs() > c) & (t[sel].abs() > c)).mean()
                        cut_rows.append(row)
    sim_conf, sim_cut = pd.DataFrame(conf_rows), pd.DataFrame(cut_rows)
    say(f'simulation files read: {len(files)} | disagreement and cut-off tables built')
else:
    say('no simulation files found in 03_outputs/simulation - part E skipped')


sim_conf.to_csv(TAB / 'rev_sim_disagreement_check.csv', index=False)
sim_cut.to_csv(TAB / 'rev_sim_wrong_by_cutoff.csv', index=False)
if len(sim_conf):
    pd.set_option('display.width', 220)
    print(sim_conf[(sim_conf.feature == 'Vitamin D') & (sim_conf.model == 'XGBoost')].round(1).to_string(index=False))
    try:
        with pd.ExcelWriter(TAB / 'rev_sim_checks_100runs.xlsx') as xw:
            sim_conf.round(1).to_excel(xw, sheet_name='E_disagreement_check', index=False)
            sim_cut.round(1).to_excel(xw, sheet_name='E_wrong_by_cutoff', index=False)
    except Exception as e:
        say('Excel not written:', e)
