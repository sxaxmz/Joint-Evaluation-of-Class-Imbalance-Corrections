# -*- coding: utf-8 -*-
"""
mech_core.py  -  oversampling variants for the mechanism experiments (used by 09_mechanism_experiments.py).
Not run directly.

Each variant changes ONE thing about how synthetic positive cases are made, so that the cause of the
explanation distortion can be isolated:
  SMOTE (k = 5)                 standard SMOTE on the encoded matrix (reference)
  SMOTE, k = 1 / k = 20         more or less local interpolation
  SMOTE, binary rounded         SMOTE, then binary and region values rounded back to valid 0/1 values
  SMOTE, continuous only        only age, BMI and 25(OH)D are interpolated; binary and region copied from the seed patient
  SMOTE, binary only            only binary and region values are interpolated (fractional); continuous copied
  Random oversampling           exact copies (reference)
  ROS + noise (SD 0.1 / 0.3)    copies with Gaussian noise added to the standardised continuous predictors
  SMOTE, partial (1:2)          SMOTE until positives = half the negatives instead of equal numbers
  ADASYN, Borderline-SMOTE      other common oversamplers (imbalanced-learn)
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
import imbalance_core as core

try:
    from imblearn.over_sampling import ADASYN, BorderlineSMOTE
    HAVE_IMB = True
except ImportError:
    HAVE_IMB = False

VARIANTS = ['none', 'smote_k5', 'smote_k1', 'smote_k20', 'smote_round', 'smote_cont', 'smote_bin',
            'ros', 'ros_noise_0.1', 'ros_noise_0.3', 'smote_partial', 'adasyn', 'borderline']
VLABEL = {'none': 'No correction', 'smote_k5': 'SMOTE (k = 5)', 'smote_k1': 'SMOTE, k = 1', 'smote_k20': 'SMOTE, k = 20',
          'smote_round': 'SMOTE, binary rounded', 'smote_cont': 'SMOTE, continuous only',
          'smote_bin': 'SMOTE, binary only', 'ros': 'Random oversampling', 'ros_noise_0.1': 'ROS + noise (SD 0.1)',
          'ros_noise_0.3': 'ROS + noise (SD 0.3)', 'smote_partial': 'SMOTE, partial (1:2)', 'adasyn': 'ADASYN',
          'borderline': 'Borderline-SMOTE',
          'smote_lattice': 'SMOTE, age and 25(OH)D rounded to whole numbers',
          'smote_realistic': 'SMOTE, all values rounded to real-like values',
          'ros_noise_0.1_lattice': 'ROS + noise (SD 0.1), rounded to whole numbers',
          'noise_all_0.1': 'ROS + noise (SD 0.1) added to all training patients'}
LATTICE_VARIANTS = ['none', 'smote_k5', 'smote_lattice', 'smote_realistic', 'ros', 'ros_noise_0.1',
                    'ros_noise_0.1_lattice', 'noise_all_0.1']
REG_VARIANTS = ['none', 'smote_k5']          # also fitted with a regularised XGBoost


def _new_count(y, ratio):
    return max(int(round(ratio * (y == 0).sum())) - int((y == 1).sum()), 0)


def smote_custom(X, y, rng, k=5, cols='all', ratio=1.0, n_cont=core.NC):
    """SMOTE written out so that the interpolated columns can be chosen.
    cols = 'all' (standard), 'cont' (continuous only) or 'bin' (binary and region only)."""
    P = X[y == 1]; n_new = _new_count(y, ratio)
    if n_new == 0:
        return X, y, np.empty((0, X.shape[1]))
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P)
    base = rng.integers(0, len(P), n_new); nb = idx[base, rng.integers(1, k + 1, n_new)]
    u = rng.random((n_new, 1))
    new = P[base].copy()
    sel = slice(None) if cols == 'all' else (slice(0, n_cont) if cols == 'cont' else slice(n_cont, None))
    new[:, sel] = P[base][:, sel] + u * (P[nb][:, sel] - P[base][:, sel])
    return np.r_[X, new], np.r_[y, np.ones(n_new, int)], new


def round_categorical(S, n_bin, n_cont=core.NC):
    """Round binary columns to 0/1 and region dummies to one valid category (reference = all zeros)."""
    S = S.copy()
    b = slice(n_cont, n_cont + n_bin); S[:, b] = (S[:, b] >= 0.5).astype(float)
    R = S[:, n_cont + n_bin:]
    if R.shape[1]:
        full = np.c_[1 - R.sum(axis=1), R]              # column 0 = reference region
        k = full.argmax(axis=1); R[:] = 0
        R[k > 0, k[k > 0] - 1] = 1.0; S[:, n_cont + n_bin:] = R
    return S


def ros_noise(X, y, rng, sd, n_cont=core.NC):
    P = X[y == 1]; n_new = _new_count(y, 1.0)
    new = P[rng.integers(0, len(P), n_new)].copy()
    if sd > 0:
        new[:, :n_cont] += rng.normal(0, sd, (n_new, n_cont))
    return np.r_[X, new], np.r_[y, np.ones(n_new, int)], new


def to_lattice(S, enc, cols=('age', 'vitd')):
    """Put synthetic age and 25(OH)D back on the whole-number values recorded for real patients:
    undo the scaling (and the log for 25(OH)D), round, clip to the observed range, scale again."""
    S = S.copy(); sc = enc.sc
    for c in cols:
        j = core.CONT.index(c)
        raw = S[:, j] * sc.scale_[j] + sc.mean_[j]
        if c in ('bmi', 'vitd'):
            raw = np.exp(raw)
        lo, hi = enc.raw_range[c]
        raw = np.clip(np.round(raw), lo, hi)
        if c in ('bmi', 'vitd'):
            raw = np.log(raw)
        S[:, j] = (raw - sc.mean_[j]) / sc.scale_[j]
    return S


def resample(variant, X, y, rng, n_bin, enc=None):
    """X = one-hot training matrix. Returns training X, y and the synthetic rows (for diagnostics)."""
    if variant == 'none':
        return X, y, np.empty((0, X.shape[1]))
    if variant.startswith('smote_k'):
        return smote_custom(X, y, rng, k=int(variant[7:]))
    if variant == 'smote_round':
        Xr, yr, new = smote_custom(X, y, rng, k=5)
        new = round_categorical(new, n_bin); return np.r_[X, new], np.r_[y, np.ones(len(new), int)], new
    if variant in ('smote_lattice', 'smote_realistic', 'ros_noise_0.1_lattice'):
        if variant == 'ros_noise_0.1_lattice':
            _, _, new = ros_noise(X, y, rng, 0.1)
        else:
            _, _, new = smote_custom(X, y, rng, k=5)
        new = to_lattice(new, enc)
        if variant == 'smote_realistic':
            new = round_categorical(new, n_bin)
        return np.r_[X, new], np.r_[y, np.ones(len(new), int)], new
    if variant == 'noise_all_0.1':
        Xr, yr, new = ros_noise(X, y, rng, 0.1)
        Xr = Xr.copy(); Xr[:len(X), :core.NC] += rng.normal(0, 0.1, (len(X), core.NC))
        return Xr, yr, Xr[len(X):]
    if variant == 'smote_cont':
        return smote_custom(X, y, rng, k=5, cols='cont')
    if variant == 'smote_bin':
        return smote_custom(X, y, rng, k=5, cols='bin')
    if variant == 'smote_partial':
        return smote_custom(X, y, rng, k=5, ratio=0.5)
    if variant == 'ros':
        return ros_noise(X, y, rng, 0.0)
    if variant.startswith('ros_noise_'):
        return ros_noise(X, y, rng, float(variant.split('_')[-1]))
    if variant in ('adasyn', 'borderline'):
        if not HAVE_IMB:
            raise RuntimeError('imbalanced-learn not installed')
        s = int(rng.integers(1e9))
        sm = ADASYN(random_state=s) if variant == 'adasyn' else BorderlineSMOTE(random_state=s)
        Xr, yr = sm.fit_resample(X, y)
        return Xr, yr, Xr[len(X):]
    raise ValueError(variant)


def make_xgb(seed, regularised=False):
    if not regularised:
        return core.make('GB', seed)
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=2, min_child_weight=50,
                             reg_lambda=10.0, subsample=0.8, colsample_bytree=0.8, eval_metric='logloss',
                             n_jobs=core.N_JOBS, random_state=seed)


def impossible_pct(new, n_bin, n_cont=core.NC, tol=1e-6):
    """Share of synthetic rows with a fractional binary value or an invalid region coding."""
    if len(new) == 0:
        return np.nan
    B = new[:, n_cont:n_cont + n_bin]; R = new[:, n_cont + n_bin:]
    bad_b = ((B > tol) & (B < 1 - tol)).any(axis=1)
    bad_r = ((R > tol) & (R < 1 - tol)).any(axis=1) | (R.sum(axis=1) > 1 + tol) if R.shape[1] else np.zeros(len(new), bool)
    return 100 * (bad_b | bad_r).mean()


def nn_distance_ratio(X, y, new, rng, n=2000):
    """Median distance of synthetic rows to the nearest real positive, divided by the median distance
    between real positives and their nearest other real positive (1 = as spread out as real data)."""
    if len(new) == 0:
        return np.nan
    P = X[y == 1]
    nnm = NearestNeighbors(n_neighbors=2).fit(P)
    ps = P[rng.choice(len(P), min(n, len(P)), replace=False)]
    d_real = np.median(nnm.kneighbors(ps)[0][:, 1])
    ns = new[rng.choice(len(new), min(n, len(new)), replace=False)]
    d_syn = np.median(nnm.kneighbors(ns, n_neighbors=1)[0][:, 0])
    return d_syn / d_real if d_real > 0 else np.nan


def partial_dependence(f, Xref, col, grid):
    out = []
    for g in grid:
        Z = Xref.copy(); Z[:, col] = g; out.append(core.logit(f(Z)).mean())
    return np.array(out)


def spearman(a, b):
    from scipy.stats import rankdata
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return np.corrcoef(ra, rb)[0, 1]


# ----------------------------------------------------------------------------- one simulation repetition
def sim_rep(scen, rep, X_all, Z_all, enc, n_test, n_explain, n_background, variants, reg_variants=None):
    """One plasmode repetition (same seeds as 04_simulation.py): XGBoost with each variant,
    directions of age, BMI and 25(OH)D compared with the TRUE Shapley values."""
    import warnings
    warnings.filterwarnings('ignore')
    import sim_core
    from sklearn.metrics import roc_auc_score
    try:
        core.N_JOBS = 1
        seed = 100000 * int(scen['scenario']) + rep
        rng = np.random.default_rng(seed)
        tm = sim_core.TrueModel(enc.cols, X_all); tm.k, tm.b0 = scen['true_k'], scen['true_b0']
        N = len(X_all)
        itr = rng.integers(0, N, int(scen['n_train'])); ite = rng.integers(0, N, n_test)
        Xtr, Xte = X_all[itr], X_all[ite]
        ytr = (rng.random(len(itr)) < tm.prob(Xtr)).astype(int); yte = (rng.random(len(ite)) < tm.prob(Xte)).astype(int)
        if ytr.sum() < 12 or yte.sum() < 12:
            return [], ''
        gidx = enc.group_index(); ri = rng.permutation(len(Xte))
        XE = Xte[ri[:n_explain]]; XB = Xtr[rng.choice(len(Xtr), n_background, replace=False)]
        phi_true = core.grouped_shapley(tm.prob, XE, XB, gidx)
        dir_true = {g: core.direction(phi_true, XE, gidx, g) for g in ['Age', 'BMI', 'Vitamin D']}
        n_bin = len(core.BIN); rows = []; auc0 = {}
        for v in variants:
            for reg in ([False, True] if v in (REG_VARIANTS if reg_variants is None else reg_variants) else [False]):
                Xr, yr, new = resample(v, Xtr, ytr, np.random.default_rng(seed + 1), n_bin, enc)
                mod = make_xgb(seed % 2 ** 31, reg).fit(Xr, yr)
                p = mod.predict_proba(Xte)[:, 1]; auc = roc_auc_score(yte, p)
                if v == 'none':
                    auc0[reg] = auc
                phi = core.grouped_shapley(lambda X, m=mod: m.predict_proba(X)[:, 1], XE, XB, gidx)
                row = dict(scenario=int(scen['scenario']), prevalence=scen['prevalence'], target_auc=scen['target_auc'],
                           rep=rep, variant=VLABEL[v], model='Regularised XGBoost' if reg else 'XGBoost',
                           AUC=auc, AUC_change=auc - auc0.get(reg, np.nan),
                           Cal_intercept=core.cal_intercept(yte, p), Mean_predicted_risk=p.mean(),
                           attribution_corr=np.corrcoef(phi.ravel(), phi_true.ravel())[0, 1],
                           impossible_pct=impossible_pct(new, n_bin))
                for g, dt in dir_true.items():
                    d = core.direction(phi, XE, gidx, g)
                    row[f'dir_{g}'] = d; row[f'true_dir_{g}'] = dt
                    row[f'wrong_{g}'] = int(d == d and dt == dt and np.sign(d) != np.sign(dt))
                    row[f'wrong01_{g}'] = int(d == d and dt == dt and np.sign(d) != np.sign(dt) and abs(d) > 0.1 and abs(dt) > 0.1)
                rows.append(row)
        return rows, ''
    except Exception as e:
        import traceback
        return [], f'rep {rep}: {type(e).__name__}: {e} | {traceback.format_exc(limit=3)}'


# ============================================================================= random forest and tuned XGBoost
# Used by 12_rf_tuned_checks.py: does the mechanism also hold for random forest, and does it survive
# hyperparameter tuning of XGBoost?
TUNE_GRID = [dict(max_depth=2, min_child_weight=10, reg_lambda=1.0), dict(max_depth=2, min_child_weight=50, reg_lambda=10.0),
             dict(max_depth=3, min_child_weight=10, reg_lambda=1.0), dict(max_depth=4, min_child_weight=1, reg_lambda=1.0),
             dict(max_depth=4, min_child_weight=50, reg_lambda=10.0), dict(max_depth=6, min_child_weight=10, reg_lambda=1.0)]
RF_VARIANTS = LATTICE_VARIANTS
TUNED_VARIANTS = ['none', 'smote_k5', 'smote_lattice', 'ros']


def _xgb(params, seed):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             eval_metric='logloss', n_jobs=core.N_JOBS, random_state=seed, **params)


def tuned_xgb(variant, X, y, seed, n_bin, enc=None, folds=3):
    """Choose XGBoost settings by cross-validated AUC. The resampling is applied to the training folds only;
    every validation fold holds real patients only. Returns the model refitted on the full resampled data,
    the chosen settings and the resampled synthetic rows."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    score = np.zeros(len(TUNE_GRID))
    for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed % 2 ** 31).split(X, y)):
        Xa, ya, _ = resample(variant, X[a], y[a], np.random.default_rng(seed + 100 + k), n_bin, enc)
        for i, g in enumerate(TUNE_GRID):
            score[i] += roc_auc_score(y[b], _xgb(g, seed % 2 ** 31).fit(Xa, ya).predict_proba(X[b])[:, 1]) / folds
    best = TUNE_GRID[int(np.argmax(score))]
    Xr, yr, new = resample(variant, X, y, np.random.default_rng(seed + 1), n_bin, enc)
    return _xgb(best, seed % 2 ** 31).fit(Xr, yr), best, new


def fit_model(model, variant, X, y, seed, n_bin, enc=None):
    """model = 'Random forest' (settings of the main analysis) or 'Tuned XGBoost'."""
    if model == 'Random forest':
        Xr, yr, new = resample(variant, X, y, np.random.default_rng(seed + 1), n_bin, enc)
        return core.make('RF', seed % 2 ** 31).fit(Xr, yr), None, new
    if model == 'Tuned XGBoost':
        return tuned_xgb(variant, X, y, seed, n_bin, enc)
    raise ValueError(model)


def settings_label(best):
    return '' if best is None else f"depth {best['max_depth']}, min child {best['min_child_weight']}, lambda {best['reg_lambda']:g}"


def sim_rep_models(scen, rep, X_all, enc, n_test, n_explain, n_background, plan):
    """One plasmode repetition (same seeds, data and synthetic cases as 04_simulation.py and 10_lattice_confirmation.py).
    plan = {model name: [variants]}. Directions are compared with the TRUE Shapley values."""
    import warnings
    warnings.filterwarnings('ignore')
    import sim_core
    from sklearn.metrics import roc_auc_score
    try:
        core.N_JOBS = 1
        seed = 100000 * int(scen['scenario']) + rep
        rng = np.random.default_rng(seed)
        tm = sim_core.TrueModel(enc.cols, X_all); tm.k, tm.b0 = scen['true_k'], scen['true_b0']
        N = len(X_all)
        itr = rng.integers(0, N, int(scen['n_train'])); ite = rng.integers(0, N, n_test)
        Xtr, Xte = X_all[itr], X_all[ite]
        ytr = (rng.random(len(itr)) < tm.prob(Xtr)).astype(int); yte = (rng.random(len(ite)) < tm.prob(Xte)).astype(int)
        if ytr.sum() < 12 or yte.sum() < 12:
            return [], ''
        gidx = enc.group_index(); ri = rng.permutation(len(Xte))
        XE = Xte[ri[:n_explain]]; XB = Xtr[rng.choice(len(Xtr), n_background, replace=False)]
        phi_true = core.grouped_shapley(tm.prob, XE, XB, gidx)
        dir_true = {g: core.direction(phi_true, XE, gidx, g) for g in ['Age', 'BMI', 'Vitamin D']}
        n_bin = len(core.BIN); rows = []
        for model, variants in plan.items():
            auc0 = np.nan
            for v in variants:
                mod, best, new = fit_model(model, v, Xtr, ytr, seed, n_bin, enc)
                p = mod.predict_proba(Xte)[:, 1]; auc = roc_auc_score(yte, p)
                if v == 'none':
                    auc0 = auc
                phi = core.grouped_shapley(lambda X, m=mod: m.predict_proba(X)[:, 1], XE, XB, gidx)
                row = dict(scenario=int(scen['scenario']), prevalence=scen['prevalence'], target_auc=scen['target_auc'],
                           rep=rep, model=model, variant=VLABEL[v], settings=settings_label(best),
                           AUC=auc, AUC_change=auc - auc0, Cal_intercept=core.cal_intercept(yte, p),
                           Mean_predicted_risk=p.mean(),
                           attribution_corr=np.corrcoef(phi.ravel(), phi_true.ravel())[0, 1])
                for g, dt in dir_true.items():
                    d = core.direction(phi, XE, gidx, g)
                    row[f'dir_{g}'] = d; row[f'true_dir_{g}'] = dt
                    row[f'wrong_{g}'] = int(d == d and dt == dt and np.sign(d) != np.sign(dt))
                    row[f'wrong01_{g}'] = int(d == d and dt == dt and np.sign(d) != np.sign(dt) and abs(d) > 0.1 and abs(dt) > 0.1)
                rows.append(row)
        return rows, ''
    except Exception as e:
        import traceback
        return [], f'rep {rep}: {type(e).__name__}: {e} | {traceback.format_exc(limit=3)}'
