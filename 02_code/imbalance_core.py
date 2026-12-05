# -*- coding: utf-8 -*-
"""
imbalance_core.py  -  shared methods for the imbalance study (used by 03b_repeated_splits.py and later scripts).
Same methods as 03_analysis_real.py: encoding, resampling, models, metrics, grouped Shapley values.
Not run directly.
"""
import math, itertools
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

try:
    import xgboost as xgb; HAVE_XGB = True
except ImportError:
    HAVE_XGB = False
try:
    from imblearn.over_sampling import SMOTE as IMB_SMOTE, SMOTENC as IMB_SMOTENC; HAVE_IMB = True
except ImportError:
    HAVE_IMB = False

CONT = ['age', 'bmi', 'vitd']
BIN = ['female', 'diabetes', 'hypertension', 'cvd', 'respiratory', 'liver', 'kidney', 'rheumatic',
       'dermatitis', 'current_smoker', 'any_steroid']
NC = len(CONT)
N_JOBS = -1          # threads per model; the simulation sets this to 1 inside each parallel worker
GROUPS = {'Age': ['age'], 'Sex': ['female'], 'Nationality region': ['__region__'], 'BMI': ['bmi'],
          'Vitamin D': ['vitd'],
          'Comorbidities': ['diabetes', 'hypertension', 'cvd', 'respiratory', 'liver', 'kidney', 'rheumatic',
                            'dermatitis'],
          'Smoking / steroids': ['current_smoker', 'any_steroid']}
GN = list(GROUPS)
LABEL = {'none': 'No correction', 'threshold': 'Threshold tuning', 'weight': 'Class weighting',
         'rus': 'Random undersampling', 'ros': 'Random oversampling', 'smote': 'SMOTE', 'smotenc': 'SMOTE-NC',
         'smote+platt': 'SMOTE + Platt', 'smote+isotonic': 'SMOTE + isotonic',
         'smote+prior': 'SMOTE + prior correction'}


# ----------------------------------------------------------------------------- data
def load(path, outcome='pcr', rare_region_min=200):
    """Returns base matrix B (continuous, binary, region code), outcome y, region list (Qatari first)."""
    d = pd.read_csv(path, low_memory=False)
    d = d[d[outcome].notna()].copy()
    reg = d['nationality_region'].fillna('Unknown / other')
    small = reg.value_counts()[lambda s: s < rare_region_min].index
    reg = reg.where(~reg.isin(small), 'Other regions')
    regions = ['Qatari'] + sorted(r for r in reg.unique() if r != 'Qatari')
    d['region_code'] = reg.map({r: i for i, r in enumerate(regions)}).astype(int)
    B = d[CONT + BIN + ['region_code']].astype(float).to_numpy()
    return B, d[outcome].astype(int).to_numpy(), regions


class Encoder:
    """log BMI and vitamin D, standardise continuous columns, one-hot region (first region = reference)."""
    def __init__(self, regions):
        self.regions = regions
        self.cols = CONT + BIN + [f'region_{r}' for r in regions[1:]]
    def fit(self, Bm):
        self.sc = StandardScaler().fit(self._log(Bm)[:, :NC]); return self
    @staticmethod
    def _log(Bm):
        Z = Bm.copy(); Z[:, 1] = np.log(Z[:, 1]); Z[:, 2] = np.log(Z[:, 2]); return Z
    def scale(self, Bm):
        Z = self._log(Bm); Z[:, :NC] = self.sc.transform(Z[:, :NC]); return Z
    def onehot(self, Zs):
        rc = Zs[:, -1].round().astype(int)
        oh = np.stack([(rc == k).astype(float) for k in range(1, len(self.regions))], axis=1)
        return np.c_[Zs[:, :-1], oh]
    def group_index(self):
        gi = {}
        for g, cols in GROUPS.items():
            gi[g] = [self.cols.index(c) for c in cols if c in self.cols] + \
                    ([i for i, c in enumerate(self.cols) if c.startswith('region_')] if '__region__' in cols else [])
        return gi


# ----------------------------------------------------------------------------- resampling
def rus(Z, y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    i = np.r_[pos, rng.choice(neg, len(pos), replace=False)]; return Z[i], y[i]

def ros(Z, y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    i = np.r_[neg, pos, rng.choice(pos, len(neg) - len(pos), replace=True)]; return Z[i], y[i]

def smote_plain(X, y, rng, k=5):
    if HAVE_IMB:
        return IMB_SMOTE(k_neighbors=k, random_state=int(rng.integers(1e9))).fit_resample(X, y)
    P = X[y == 1]; n_new = int((y == 0).sum() - (y == 1).sum())
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P)
    base = rng.integers(0, len(P), n_new); nb = idx[base, rng.integers(1, k + 1, n_new)]
    new = P[base] + rng.random((n_new, 1)) * (P[nb] - P[base])
    return np.r_[X, new], np.r_[y, np.ones(n_new, int)]

def smote_nc(Z, y, rng, n_regions, k=5):
    cat = list(range(NC, Z.shape[1]))
    if HAVE_IMB:
        return IMB_SMOTENC(categorical_features=cat, k_neighbors=k,
                           random_state=int(rng.integers(1e9))).fit_resample(Z, y)
    P = Z[y == 1]; n_new = int((y == 0).sum() - (y == 1).sum())
    med = np.median(P[:, :NC].std(axis=0))
    emb = np.c_[P[:, :NC], P[:, NC:-1] * med, np.eye(n_regions)[P[:, -1].astype(int)] * med / np.sqrt(2)]
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(emb).kneighbors(emb)
    base = rng.integers(0, len(P), n_new); nb = idx[base, rng.integers(1, k + 1, n_new)]
    new = P[base].copy()
    new[:, :NC] = P[base, :NC] + rng.random((n_new, 1)) * (P[nb, :NC] - P[base, :NC])
    neigh = P[idx[base, 1:]]
    new[:, NC:-1] = (neigh[:, :, NC:-1].mean(axis=1) >= 0.5)
    new[:, -1] = [np.bincount(r.astype(int)).argmax() for r in neigh[:, :, -1]]
    return np.r_[Z, new], np.r_[y, np.ones(n_new, int)]


# ----------------------------------------------------------------------------- models
def make(name, seed, pos_weight=None):
    cw = 'balanced' if pos_weight else None
    if name == 'LR':
        return LogisticRegression(max_iter=3000, class_weight=cw)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=N_JOBS, class_weight=cw,
                                      random_state=seed)
    if name == 'GB':
        if HAVE_XGB:
            return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8,
                                     colsample_bytree=0.8, eval_metric='logloss', n_jobs=N_JOBS,
                                     scale_pos_weight=pos_weight or 1.0, random_state=seed)
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight=cw, random_state=seed)
    raise ValueError(name)

def fit(name, strat, Zs, enc, yv, rng, seed):
    """Zs = scaled base-space training data; the fitted model works on one-hot matrices (enc.onehot)."""
    oh = enc.onehot
    if strat in ('none', 'threshold'):
        return make(name, seed).fit(oh(Zs), yv)
    if strat == 'weight':
        w = (yv == 0).sum() / (yv == 1).sum()
        return make(name, seed, pos_weight=w).fit(oh(Zs), yv)
    if strat == 'rus': Zr, yr = rus(Zs, yv, rng); return make(name, seed).fit(oh(Zr), yr)
    if strat == 'ros': Zr, yr = ros(Zs, yv, rng); return make(name, seed).fit(oh(Zr), yr)
    if strat == 'smote': Xr, yr = smote_plain(oh(Zs), yv, rng); return make(name, seed).fit(Xr, yr)
    if strat == 'smotenc': Zr, yr = smote_nc(Zs, yv, rng, len(enc.regions)); return make(name, seed).fit(oh(Zr), yr)
    raise ValueError(strat)


# ----------------------------------------------------------------------------- metrics
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def cal_slope(yv, p):
    """Calibration slope; NaN when it is undefined (e.g. the model gives everyone the same probability)."""
    lp = logit(p)
    if np.std(lp) < 1e-8 or yv.min() == yv.max():
        return np.nan
    a, b = 0.0, 1.0
    try:
        for _ in range(50):
            m = 1 / (1 + np.exp(-(a + b * lp))); w = m * (1 - m) + 1e-12
            g = np.array([np.sum(yv - m), np.sum((yv - m) * lp)])
            H = np.array([[w.sum(), (w * lp).sum()], [(w * lp).sum(), (w * lp * lp).sum()]])
            s = np.linalg.solve(H, g); a += s[0]; b += s[1]
            if np.abs(s).max() < 1e-8: break
    except np.linalg.LinAlgError:
        return np.nan
    return b if np.isfinite(b) else np.nan

def cal_intercept(yv, p):
    """Calibration-in-the-large; NaN when it cannot be computed."""
    lp = logit(p)
    try:
        return brentq(lambda a: np.sum(yv - 1 / (1 + np.exp(-(a + lp)))), -20, 20)
    except ValueError:
        return np.nan

def ece(yv, p, bins=10):
    e = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, e) - 1, 0, bins - 1)
    return sum((idx == b).mean() * abs(p[idx == b].mean() - yv[idx == b].mean())
               for b in range(bins) if (idx == b).any())

def cls(yv, p, t):
    pr = p >= t; tp = (pr & (yv == 1)).sum(); fp = (pr & (yv == 0)).sum()
    fn = (~pr & (yv == 1)).sum(); tn = (~pr & (yv == 0)).sum()
    sens = tp / (tp + fn); spec = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return sens, spec, prec, f1, (tp + tn) / len(yv)

def net_benefit(yv, p, t):
    pr = p >= t; return ((pr & (yv == 1)).sum() - (pr & (yv == 0)).sum() * t / (1 - t)) / len(yv)

def youden_threshold(yv, p):
    ts = np.linspace(0.02, 0.8, 157)
    return ts[int(np.argmax([sum(cls(yv, p, t)[:2]) - 1 for t in ts]))]


# ----------------------------------------------------------------------------- explanations
def grouped_shapley(f, XE, XB, gidx):
    """Exact interventional Shapley values for feature groups (positive-class probability)."""
    G = len(GN); ne, nb = len(XE), len(XB); v = {}
    for r in range(G + 1):
        for S in itertools.combinations(range(G), r):
            Z = np.repeat(XB[None], ne, axis=0)
            for g in S:
                Z[:, :, gidx[GN[g]]] = XE[:, None, gidx[GN[g]]]
            v[S] = f(Z.reshape(-1, XE.shape[1])).reshape(ne, nb).mean(axis=1)
    phi = np.zeros((ne, G))
    for j in range(G):
        others = [k for k in range(G) if k != j]
        for r in range(G):
            w = math.factorial(r) * math.factorial(G - r - 1) / math.factorial(G)
            for S in itertools.combinations(others, r):
                phi[:, j] += w * (v[tuple(sorted(S + (j,)))] - v[S])
    return phi

def direction(phi, XE, gidx, g):
    """Spearman correlation between a single-column feature and its Shapley value (sign = direction of effect)."""
    cols = gidx[g]
    if len(cols) != 1: return np.nan
    x = XE[:, cols[0]]
    return spearmanr(x, phi[:, GN.index(g)]).statistic if np.std(x) > 0 else np.nan
