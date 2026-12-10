# -*- coding: utf-8 -*-
"""
06_sim_analysis.py  -  Extra analyses of the finished simulation (no new simulation; reads saved files).

PART 1  Warning signs: can a practitioner tell when a SHAP direction is wrong, without knowing the truth?
  1a. Stability: is the direction consistent across repeated samples? (cell level, across repetitions)
  1b. Disagreement check: when the corrected model and the uncorrected model disagree on a feature's
      direction, which one is usually right? (repetition level - something anyone can do on their own data)
PART 2  Which conditions matter most? Variance decomposition (ANOVA-type) of
      explanation accuracy, AUC change and calibration intercept over the simulation factors.
PART 3  Does more data protect against the damage? (training size x strategy)

Reads : 03_outputs/simulation/scenario_*_perf.csv and scenario_*_expl.csv  (from 04_simulation.py)
Writes: 03_outputs/tables/simanalysis_*.csv (+ simanalysis_results_all.xlsx)
        03_outputs/figures/simanalysis_fig*.png
Run with F5 (about 1 minute).
"""
import sys, itertools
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
import matplotlib
import matplotlib.pyplot as plt

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
SIM_DIR = cfg.SIM_DIR               # simulation or simulation_quicktest, matching the mode
TAB, FIG = cfg.TAB_DIR, cfg.FIG_DIR
for p in (TAB, FIG):
    p.mkdir(parents=True, exist_ok=True)
MODELS = ['LR', 'RF', 'GB']
FEATS = ['BMI', 'Vitamin D']   # sex excluded: true effect too small; age excluded: its true effect is non-monotone,
                                # so a single direction (Spearman sign) is not a meaningful target for it
GBL = 'XGBoost'
MLAB = {'LR': 'LR', 'RF': 'RF', 'GB': GBL}

perf = pd.concat([pd.read_csv(f) for f in sorted(SIM_DIR.glob('scenario_*_perf.csv'))], ignore_index=True)
expl = pd.concat([pd.read_csv(f) for f in sorted(SIM_DIR.glob('scenario_*_expl.csv'))], ignore_index=True)
perf, expl = perf[perf.model.isin(MODELS)].copy(), expl[expl.model.isin(MODELS)].copy()
# scenarios 1-2 were run with 200 repetitions; keep repetitions 1-100 so every scenario has the same weight
perf, expl = perf[perf.rep <= 100].copy(), expl[expl.rep <= 100].copy()
assert perf.groupby('scenario').rep.nunique().max() <= 100
print(f'{perf.scenario.nunique()} scenarios, {perf.rep.nunique()} repetitions, models {MODELS}')
CELL = ['scenario', 'prevalence', 'target_auc', 'size_multiple', 'model', 'strategy']

# =============================================================================
# PART 1a  Stability across repetitions vs being wrong
# =============================================================================
rows = []
for f in FEATS:
    d, t = expl[f'dir_{f}'], expl[f'true_dir_{f}']
    ok = d.notna() & t.notna() & (t.abs() > 0.1)          # truth must have a clear direction
    e = expl[ok].assign(sign_wrong=(np.sign(d[ok]) != np.sign(t[ok])).astype(int), pos=(d[ok] > 0).astype(int))
    g = e.groupby(CELL)
    c = g.agg(wrong_rate=('sign_wrong', 'mean'), share_positive=('pos', 'mean'), n=('pos', 'size')).reset_index()
    c['consistency'] = np.maximum(c.share_positive, 1 - c.share_positive)   # 0.5 = coin flip, 1 = always same sign
    c['feature'] = f
    rows.append(c)
stab = pd.concat(rows, ignore_index=True)
bins = [0.5, 0.7, 0.9, 0.99, 1.0001]
stab['consistency_band'] = pd.cut(stab.consistency, bins, right=False,
                                  labels=['50-69% (unstable)', '70-89%', '90-98%', '99-100% (stable)'])
band = stab.groupby('consistency_band', observed=True).agg(
    cells=('wrong_rate', 'size'), mean_wrong_rate_pct=('wrong_rate', lambda s: 100 * s.mean()),
    cells_mostly_wrong=('wrong_rate', lambda s: int((s > 0.5).sum()))).reset_index()
stable_wrong = stab[(stab.consistency >= 0.8) & (stab.wrong_rate > 0.5)] \
    .sort_values('wrong_rate', ascending=False)
print('\n1a. direction consistency vs being wrong'); print(band.round(1).to_string(index=False))
print(f'cells that are STABLE (>=80% same sign) but MOSTLY WRONG: {len(stable_wrong)}')
print(stable_wrong[['feature', 'model', 'strategy', 'prevalence', 'target_auc', 'size_multiple',
                    'consistency', 'wrong_rate']].head(10).round(2).to_string(index=False))

# =============================================================================
# PART 1b  Disagreement with the uncorrected model (same data, same repetition)
# =============================================================================
CORR = ['Class weighting', 'Random undersampling', 'Random oversampling', 'SMOTE', 'SMOTE-NC',
        'SMOTE + Platt', 'SMOTE + isotonic', 'SMOTE + prior correction']
key = ['scenario', 'rep', 'model']
base = expl[expl.strategy == 'No correction'][key + [f'dir_{f}' for f in FEATS] + [f'true_dir_{f}' for f in FEATS]]
rows = []
for s in CORR:
    m = expl[expl.strategy == s][key + ['prevalence', 'target_auc'] + [f'dir_{f}' for f in FEATS]] \
        .merge(base, on=key, suffixes=('', '_none'))
    for f in FEATS:
        d, d0, t = m[f'dir_{f}'], m[f'dir_{f}_none'], m[f'true_dir_{f}']
        ok = d.notna() & d0.notna() & t.notna() & (t.abs() > 0.1)
        dd, dd0, tt = d[ok], d0[ok], t[ok]
        wrong, wrong0 = np.sign(dd) != np.sign(tt), np.sign(dd0) != np.sign(tt)
        disagree = np.sign(dd) != np.sign(dd0)
        for mdl in MODELS:
            sel = (m.loc[ok, 'model'] == mdl).values
            n_wrong = int(wrong[sel].sum())
            rows.append(dict(strategy=s, feature=f, model=mdl, runs=int(sel.sum()),
                             corrected_wrong_pct=100 * wrong[sel].mean(),
                             uncorrected_wrong_pct=100 * wrong0[sel].mean(),
                             disagree_pct=100 * disagree[sel].mean(),
                             corrected_wrong_flagged_by_disagreement_pct=(100 * (wrong[sel] & disagree[sel]).sum() / n_wrong)
                             if n_wrong else np.nan,
                             when_disagree_uncorrected_right_pct=(100 * (disagree[sel] & ~wrong0[sel]).sum() /
                                                                  disagree[sel].sum()) if disagree[sel].sum() else np.nan))
dis = pd.DataFrame(rows)
dis_main = dis[dis.strategy.isin(['SMOTE', 'SMOTE + Platt', 'Class weighting'])]
print('\n1b. disagreement with the uncorrected model'); print(dis_main.round(1).to_string(index=False))

# =============================================================================
# PART 2  Variance decomposition over the simulation factors
# =============================================================================
def design(df, terms):
    """Dummy-coded design matrix for main effects and two-way interactions of categorical factors."""
    cols = [np.ones(len(df))]
    for t in terms:
        parts = t.split(':')
        dums = [pd.get_dummies(df[p].astype(str), drop_first=True, dtype=float).to_numpy() for p in parts]
        if len(dums) == 1:
            cols.append(dums[0])
        else:
            cols.append(np.column_stack([a * b for a in dums[0].T for b in dums[1].T]))
    return np.column_stack(cols)

def r2(Xm, yv):
    beta, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    res = yv - Xm @ beta; return 1 - res.var() / yv.var()

FACT = ['prevalence', 'target_auc', 'size_multiple', 'model', 'strategy']
TERMS = FACT + [f'{a}:{b}' for a, b in itertools.combinations(FACT, 2)]
NAMES = {'prevalence': 'Positive rate', 'target_auc': 'Signal strength (true AUC)', 'size_multiple': 'Training size',
         'model': 'Model', 'strategy': 'Correction strategy'}
nice = lambda t: ' x '.join(NAMES[p] for p in t.split(':'))
outcomes = {
    'Explanation accuracy (pattern correlation)': (expl, 'attribution_corr'),
    'Explanation ranking (tau vs truth)': (expl, 'tau_vs_truth'),
    'AUC change vs no correction': (perf[perf.strategy != 'No correction'], 'AUC_change'),
    'Calibration intercept': (perf, 'Cal_intercept')}
rows = []
for oname, (df, col) in outcomes.items():
    d = df[df[col].notna()].copy(); yv = d[col].to_numpy(float)
    full = r2(design(d, TERMS), yv)
    for t in TERMS:   # unique contribution: drop the term (and the interactions containing it, for main effects)
        keep = [u for u in TERMS if u != t and not (':' not in t and t in u.split(':'))]
        rows.append(dict(outcome=oname, factor=nice(t), unique_R2_pct=100 * (full - r2(design(d, keep), yv)),
                         full_model_R2_pct=100 * full))
anova = pd.DataFrame(rows).sort_values(['outcome', 'unique_R2_pct'], ascending=[True, False])
print('\n2. share of variance explained (unique R2, %), top 6 per outcome')
print(anova.groupby('outcome').head(6).round(1).to_string(index=False))

# =============================================================================
# PART 3  Does more training data protect explanations?
# =============================================================================
size = expl[expl.strategy.isin(['No correction', 'SMOTE', 'SMOTE + Platt', 'Class weighting'])] \
    .groupby(['model', 'strategy', 'target_auc', 'size_multiple'])['attribution_corr'].mean().unstack('size_multiple') \
    .reset_index()
print('\n3. pattern correlation by training size'); print(size.round(3).head(12).to_string(index=False))

# =============================================================================
# SAVE
# =============================================================================
stab.to_csv(TAB / 'simanalysis_1a_stability_cells.csv', index=False)
band.to_csv(TAB / 'simanalysis_1a_stability_bands.csv', index=False)
dis.to_csv(TAB / 'simanalysis_1b_disagreement.csv', index=False)
anova.to_csv(TAB / 'simanalysis_2_variance_decomposition.csv', index=False)
size.to_csv(TAB / 'simanalysis_3_training_size.csv', index=False)
try:
    with pd.ExcelWriter(TAB / 'simanalysis_results_all.xlsx') as xw:
        band.round(2).to_excel(xw, sheet_name='1a_stability_bands', index=False)
        stable_wrong.round(3).to_excel(xw, sheet_name='1a_stable_but_wrong', index=False)
        dis.round(2).to_excel(xw, sheet_name='1b_disagreement', index=False)
        anova.round(2).to_excel(xw, sheet_name='2_variance_decomposition', index=False)
        size.round(3).to_excel(xw, sheet_name='3_training_size', index=False)
        stab.round(3).to_excel(xw, sheet_name='1a_all_cells', index=False)
except Exception as e:
    print('Excel workbook skipped:', e)

# =============================================================================
# FIGURES
# =============================================================================
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
C = {'No correction': '#6b6b6b', 'Class weighting': '#00b894', 'Random undersampling': '#9ad0c2',
     'Random oversampling': '#f2a600', 'SMOTE': '#f47230', 'SMOTE-NC': '#c0392b', 'SMOTE + Platt': '#257de0',
     'SMOTE + isotonic': '#7fb2ea', 'SMOTE + prior correction': '#6a4ce2'}

# Fig 1: consistency vs wrong rate
fig, axs = plt.subplots(1, len(FEATS), figsize=(4.2 * len(FEATS), 4), sharey=True)
for ax, f in zip(axs, FEATS):
    s = stab[stab.feature == f]
    for st, grp in s.groupby('strategy'):
        ax.scatter(grp.consistency, 100 * grp.wrong_rate, s=14, alpha=0.75, color=C.get(st, '#999'), label=st)
    ax.axvline(0.9, color='#999', lw=0.8, ls='--')
    ax.set_title(f, loc='left'); ax.set_xlabel('Direction consistency across samples')
axs[0].set_ylabel('% of runs with the WRONG direction')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=8)
fig.suptitle('Unstable directions are often wrong; some stable directions are wrong too',
             x=0.01, ha='left', weight='bold')
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(FIG / 'simanalysis_fig1_stability_vs_error.png', dpi=200); plt.close(fig)

# Fig 2: variance decomposition (top factors per outcome)
outs = list(outcomes)
fig, axs = plt.subplots(1, len(outs), figsize=(4.4 * len(outs), 4.2))
for ax, o in zip(axs, outs):
    a = anova[anova.outcome == o].head(6)[::-1]
    ax.barh(a.factor, a.unique_R2_pct, color='#257de0')
    ax.set_title(o, loc='left', fontsize=9.5); ax.set_xlabel('Unique share of variance, %')
    ax.tick_params(axis='y', labelsize=8)
fig.suptitle('Which simulation factors drive each result', x=0.01, ha='left', weight='bold')
fig.tight_layout(); fig.savefig(FIG / 'simanalysis_fig2_variance_decomposition.png', dpi=200); plt.close(fig)

# Fig 3: training size
fig, axs = plt.subplots(1, len(MODELS), figsize=(4.2 * len(MODELS), 3.8), sharey=True)
for ax, m in zip(axs, MODELS):
    for st in ['No correction', 'Class weighting', 'SMOTE', 'SMOTE + Platt']:
        v = expl[(expl.model == m) & (expl.strategy == st)].groupby('size_multiple').attribution_corr.mean()
        ax.plot(v.index, v.values, '-o', color=C[st], lw=2, label=st)
    ax.set_xticks([0.5, 1, 2], ['0.5x', '1x', '2x']); ax.set_xlabel('Training size (x minimum required)')
    ax.set_title(MLAB[m], loc='left')
axs[0].set_ylabel('Correlation with true Shapley values'); axs[0].legend(fontsize=8)
fig.suptitle('More data does not close the gap between SMOTE and no correction', x=0.01, ha='left', weight='bold')
fig.tight_layout(); fig.savefig(FIG / 'simanalysis_fig3_training_size.png', dpi=200); plt.close(fig)
print('\nDone. Tables:', TAB, '| figures:', FIG)
