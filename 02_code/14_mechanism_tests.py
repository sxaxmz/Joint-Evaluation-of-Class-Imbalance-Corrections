# -*- coding: utf-8 -*-
"""
14_mechanism_tests.py  -  Tests of the proposed explanation for the reversal (simulation only).

Hypothesis: off-grid synthetic values add a positive effect for a predictor recorded on a whole-number grid;
the direction reverses only when the true effect of that predictor is weak relative to this added effect.

PART D  Effect size of 25(OH)D. True weight of 25(OH)D = -0.2, -0.4 (main simulation), -0.8, -1.2.
        Prediction: the stronger the true effect, the fewer reversals.
PART E  BMI on a grid with different true effects. BMI coarsened to whole numbers for every patient; true BMI
        weight = 0.4 (main simulation), 0.1, -0.1, -0.4 (the BMI x diabetes interaction is unchanged).
        Prediction: if the artefact adds a positive effect, positive BMI effects are kept (or strengthened),
        whereas negative BMI effects, especially the weak one, are reversed like 25(OH)D.
PART F  Null scenario, redone with null-appropriate measures: true 25(OH)D weight = 0. For each model:
        bootstrap 95% CI of the direction (significantly positive / negative / uncertain) and the size of the
        25(OH)D Shapley values (mean |SHAP| and its share of all mean |SHAP|). XGBoost only.

All parts: XGBoost with the settings of the main analysis; true AUC 0.55, training size 1x minimum;
no correction | SMOTE (| SMOTE with 25(OH)D rounded in part F); 100 repetitions per scenario.
Parts D and E: prevalence 2% and 10% (where reversals occur). Part F: 2%, 10% and 23%.

Needs in 02_code: imbalance_core.py, sim_core.py, mech_core.py.
Writes: 03_outputs/tables/mechanism_tests_results_all.xlsx, 03_outputs/mechanism_tests/ (one csv per part and
        scenario; an interrupted run continues where it stopped), 03_outputs/logs/mechanism_tests_run_info.txt
Run time with 14 workers: about 1 h. Run QUICK_TEST = True first (about 5 min).
"""
import sys, time, platform, warnings, importlib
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
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed

# =============================================================================
# SETTINGS
# =============================================================================
RUN_D, RUN_E, RUN_F = True, True, True
VITD_WEIGHTS = [-0.2, -0.4, -0.8, -1.2]
BMI_WEIGHTS = [0.4, 0.1, -0.1, -0.4]
SCEN_DE = [2, 11]          # true AUC 0.55, size 1x, prevalence 2% and 10%
SCEN_F = [2, 11, 20]       # + prevalence 23%
SIM_REPS = 100
SIM_TEST, SIM_EXPLAIN, SIM_BACKGROUND = 20000, 100, 30
N_BOOT = 500
N_WORKERS = cfg.N_WORKERS           # all cores but one (config.py)
QUICK_TEST = cfg.QUICK               # set in config.py, or with run_all.py --quick / --full
if QUICK_TEST:
    SIM_REPS, N_BOOT = 3, 50

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / '02_code'))
import imbalance_core as core
import sim_core
import mech_core as mc
mc = importlib.reload(mc)

DATA = cfg.DATA                     # original data if present, otherwise the synthetic example
if __name__ == '__main__':
    cfg.check_data()
TAB, LOG = cfg.TAB_DIR, ROOT / '03_outputs' / 'logs'
OUT = ROOT / '03_outputs' / ('mechanism_tests_quicktest' if QUICK_TEST else 'mechanism_tests')
for p in (TAB, LOG, OUT):
    p.mkdir(parents=True, exist_ok=True)
FEATS = ['Age', 'BMI', 'Vitamin D']
J = {c: core.CONT.index(c) for c in core.CONT}
VLAB = {'none': 'No correction', 'smote': 'SMOTE', 'smote_round_vitd': 'SMOTE, 25(OH)D rounded'}
T0 = time.time()
def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def data_version(B, version):
    B = B.copy()
    if version == 'bmi_coarse':
        B[:, J['bmi']] = np.round(B[:, J['bmi']])
    return B


def raw_range(B):
    return {c: (B[:, j].min(), B[:, j].max()) for c, j in J.items()}


def resample(v, X, y, rng, enc):
    if v == 'none':
        return X, y
    _, _, new = mc.smote_custom(X, y, rng, k=5)
    if v == 'smote_round_vitd':
        new = mc.to_lattice(new, enc, cols=('vitd',))
    return np.r_[X, new], np.r_[y, np.ones(len(new), int)]


def boot_class(x, s, rng):
    rho = mc.spearman(x, s)
    if rho != rho:
        return rho, 'undefined'
    n = len(x); bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, n, n); bs[b] = mc.spearman(x[i], s[i])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return rho, ('negative' if hi < 0 else 'positive' if lo > 0 else 'uncertain')


def sim_rep(part, sc, rep, X_all, enc, settings):
    """settings: list of (weight_name, weight, variant). One data draw per repetition, shared by all settings."""
    warnings.filterwarnings('ignore')
    try:
        core.N_JOBS = 1
        seed = 100000 * int(sc['scenario']) + rep
        N = len(X_all); gidx = enc.group_index(); rows = []
        for wname, w in sorted({(a, b) for a, b, _ in settings}, key=lambda t: t[1]):
            rng = np.random.default_rng(seed)                       # same patients for every weight
            tm = sim_core.TrueModel(enc.cols, X_all)
            tm.beta[enc.cols.index(wname)] = w
            raw = tm._raw(X_all); tm.m, tm.s = raw.mean(), raw.std()
            tm.k, tm.b0 = sc['true_k'], sc['true_b0']
            itr = rng.integers(0, N, int(sc['n_train'])); ite = rng.integers(0, N, SIM_TEST)
            Xtr, Xte = X_all[itr], X_all[ite]
            ytr = (rng.random(len(itr)) < tm.prob(Xtr)).astype(int)
            yte = (rng.random(len(ite)) < tm.prob(Xte)).astype(int)
            if ytr.sum() < 12 or yte.sum() < 12:
                continue
            ri = rng.permutation(len(Xte))
            XE = Xte[ri[:SIM_EXPLAIN]]; XB = Xtr[rng.choice(len(Xtr), SIM_BACKGROUND, replace=False)]
            phi_t = core.grouped_shapley(tm.prob, XE, XB, gidx)
            mabs_t = np.abs(phi_t).mean(0)
            for a, b, v in settings:
                if (a, b) != (wname, w):
                    continue
                Xr, yr = resample(v, Xtr, ytr, np.random.default_rng(seed + 1), enc)
                mod = mc.make_xgb(seed % 2 ** 31); mod.fit(Xr, yr)
                f = lambda X, m=mod: m.predict_proba(X)[:, 1]
                p = f(Xte); phi = core.grouped_shapley(f, XE, XB, gidx); mabs = np.abs(phi).mean(0)
                row = dict(part=part, scenario=int(sc['scenario']), prevalence=sc['prevalence'], rep=rep,
                           weight_of=wname, true_weight=w, variant=VLAB[v],
                           observed_prevalence=ytr.mean(), true_auc=roc_auc_score(yte, tm.prob(Xte)),
                           AUC=roc_auc_score(yte, p), Cal_intercept=core.cal_intercept(yte, p),
                           attribution_corr=np.corrcoef(phi.ravel(), phi_t.ravel())[0, 1])
                rb = np.random.default_rng(seed + 99)
                for g in FEATS:
                    gi = core.GN.index(g)
                    rho, cls = boot_class(XE[:, gidx[g][0]], phi[:, gi], rb)
                    dt = core.direction(phi_t, XE, gidx, g)
                    row.update({f'rho_{g}': rho, f'class_{g}': cls, f'true_rho_{g}': dt,
                                f'wrong01_{g}': int(rho == rho and dt == dt and np.sign(rho) != np.sign(dt)
                                                    and abs(rho) > 0.1 and abs(dt) > 0.1),
                                f'mabs_{g}': mabs[gi], f'share_{g}': mabs[gi] / mabs.sum(),
                                f'true_mabs_{g}': mabs_t[gi], f'true_share_{g}': mabs_t[gi] / mabs_t.sum()})
                rows.append(row)
        return rows, ''
    except Exception as e:
        import traceback
        return [], f'rep {rep}: {type(e).__name__}: {e} | {traceback.format_exc(limit=3)}'


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    B, y, REGIONS = core.load(DATA, 'pcr')
    scen = (cfg.check_scenarios(), pd.read_csv(cfg.SCEN_FILE))[1]
    ENC, XALL = {}, {}
    for ver in ['recorded', 'bmi_coarse']:
        Bv = data_version(B, ver); e = core.Encoder(REGIONS).fit(Bv); e.raw_range = raw_range(Bv)
        ENC[ver], XALL[ver] = e, e.onehot(e.scale(Bv))
    say(f'{len(y):,} patients | quick_test = {QUICK_TEST} | base weights: vitd '
        f'{sim_core.TRUE_WEIGHTS["vitd"]}, bmi {sim_core.TRUE_WEIGHTS["bmi"]}')

    PARTS = [('D', RUN_D, 'recorded', SCEN_DE, [('vitd', w, v) for w in VITD_WEIGHTS for v in ['none', 'smote']]),
             ('E', RUN_E, 'bmi_coarse', SCEN_DE, [('bmi', w, v) for w in BMI_WEIGHTS for v in ['none', 'smote']]),
             ('F', RUN_F, 'recorded', SCEN_F, [('vitd', 0.0, v) for v in ['none', 'smote', 'smote_round_vitd']])]
    for part, run, ver, sids, settings in PARTS:
        if not run:
            continue
        for sc in scen[scen.scenario.isin(sids)].to_dict('records'):
            fout = OUT / f"{part}_scenario_{int(sc['scenario']):02d}.csv"
            if fout.exists():
                say(f'{fout.name}: already done, skipped'); continue
            t = time.time()
            out = Parallel(n_jobs=N_WORKERS, backend='loky')(
                delayed(sim_rep)(part, sc, rep, XALL[ver], ENC[ver], settings) for rep in range(1, SIM_REPS + 1))
            errs = [o[1] for o in out if o[1]]
            if errs:
                (OUT / f'{fout.stem}_errors.txt').write_text('\n'.join(errs))
                say(f'  {len(errs)} repetition(s) failed - see the errors file')
            pd.DataFrame([r for o in out for r in o[0]]).to_csv(fout, index=False)
            say(f"part {part}, scenario {int(sc['scenario'])} (prevalence {sc['prevalence']:.0%}): "
                f"{(time.time() - t) / 60:.1f} min")

    # ---------------- summaries
    sheets = {}
    def pct(col, val):
        return (col, lambda s: 100 * (s == val).mean())
    for part, feat in [('D', 'Vitamin D'), ('E', 'BMI'), ('F', 'Vitamin D')]:
        files = sorted(OUT.glob(f'{part}_scenario_*.csv'))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        agg = dict(runs=('rep', 'size'), true_auc=('true_auc', 'mean'), prevalence_obs=('observed_prevalence', 'mean'),
                   true_rho=(f'true_rho_{feat}', 'mean'), mean_rho=(f'rho_{feat}', 'mean'),
                   sig_positive_pct=pct(f'class_{feat}', 'positive'), sig_negative_pct=pct(f'class_{feat}', 'negative'),
                   uncertain_pct=pct(f'class_{feat}', 'uncertain'),
                   mean_abs_shap=(f'mabs_{feat}', 'mean'), share_of_abs_shap=(f'share_{feat}', 'mean'),
                   true_share_of_abs_shap=(f'true_share_{feat}', 'mean'),
                   explanation_accuracy=('attribution_corr', 'mean'), AUC=('AUC', 'mean'),
                   Cal_intercept=('Cal_intercept', 'mean'))
        if part != 'F':
            agg['wrong_pct'] = (f'wrong01_{feat}', lambda s: 100 * s.mean())
        sheets[f'{part}_{feat.replace(" ", "")}'] = d.groupby(['prevalence', 'true_weight', 'variant'], sort=False) \
            .agg(**agg).reset_index()
    for k, v in sheets.items():
        v.to_csv(TAB / f'mechanism_tests_{k}.csv', index=False)
    try:
        with pd.ExcelWriter(TAB / ('mechanism_tests_quicktest.xlsx' if QUICK_TEST else 'mechanism_tests_results_all.xlsx')) as xw:
            for k, v in sheets.items():
                v.round(3).to_excel(xw, sheet_name=k, index=False)
    except Exception as e:
        say('Excel not written:', e)
    pd.set_option('display.width', 230); pd.set_option('display.max_columns', 30)
    for k, v in sheets.items():
        print(f'\n{k}\n', v.round(2).to_string(index=False))
    with open(LOG / 'mechanism_tests_run_info.txt', 'w') as fh:
        fh.write(f'14_mechanism_tests.py {time.strftime("%Y-%m-%d %H:%M")}\npython {platform.python_version()}\n'
                 f'vitd_weights={VITD_WEIGHTS} bmi_weights={BMI_WEIGHTS} scen_DE={SCEN_DE} scen_F={SCEN_F}\n'
                 f'reps={SIM_REPS} boot={N_BOOT} quick_test={QUICK_TEST} runtime_min={(time.time() - T0) / 60:.1f}\n')
    say(f'Done in {(time.time() - T0) / 60:.1f} min.')
