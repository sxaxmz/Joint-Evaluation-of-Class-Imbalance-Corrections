# -*- coding: utf-8 -*-
"""
sim_core.py  -  one simulation repetition (used by 04_simulation.py; not run directly).

Plasmode design: feature rows are drawn from the real patients; the outcome is simulated from a known
("true") logistic model, so the true probabilities and the true Shapley values are known.
"""
import warnings
import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import imbalance_core as core

MODELS = ['LR', 'RF', 'GB']
TRAIN_STRATS = ['none', 'weight', 'rus', 'ros', 'smote', 'smotenc']
ALL_STRATS = ['none', 'threshold', 'weight', 'rus', 'ros', 'smote', 'smotenc',
              'smote+platt', 'smote+isotonic', 'smote+prior']
EXPL_STRATS = ['none', 'weight', 'rus', 'ros', 'smote', 'smotenc', 'smote+platt', 'smote+isotonic', 'smote+prior']
SINGLE = ['Age', 'Sex', 'BMI', 'Vitamin D']        # groups with one column -> direction is defined

# true model: weights on the encoded features (standardised continuous, binary, region dummies)
TRUE_WEIGHTS = {'age': -0.5, 'bmi': 0.4, 'vitd': -0.4, 'female': -0.1, 'diabetes': 0.2, 'hypertension': -0.1,
                'kidney': 0.2, 'liver': 0.15, 'any_steroid': 0.15, 'current_smoker': -0.2,
                'region_South Asia': 0.4, 'region_Sub-Saharan Africa': 0.2, 'region_Other MENA': 0.1,
                'region_Europe & Central Asia': -0.5, 'region_North America, Australia & NZ': -0.4,
                'region_East Asia & Pacific': -0.15}
AGE_SQ, BMI_X_DIAB = 0.2, 0.3                      # curved age effect and BMI x diabetes interaction


class TrueModel:
    def __init__(self, cols, X_all):
        self.beta = np.zeros(len(cols))
        for k, v in TRUE_WEIGHTS.items():
            if k in cols:
                self.beta[cols.index(k)] = v
        self.i_age, self.i_bmi, self.i_diab = cols.index('age'), cols.index('bmi'), cols.index('diabetes')
        raw = self._raw(X_all); self.m, self.s = raw.mean(), raw.std()
        self.k, self.b0 = 1.0, 0.0
    def _raw(self, X):
        return X @ self.beta + AGE_SQ * X[:, self.i_age] ** 2 + BMI_X_DIAB * X[:, self.i_bmi] * X[:, self.i_diab]
    def lin(self, X):
        return (self._raw(X) - self.m) / self.s
    def prob(self, X):
        return 1 / (1 + np.exp(-(self.b0 + self.k * self.lin(X))))


def run_rep(scen, rep, X_all, Z_all, true_k, true_b0, enc, n_test, n_explain, n_background, cv_folds):
    """One repetition. Returns (performance rows, explanation rows)."""
    warnings.filterwarnings('ignore')
    core.N_JOBS = 1                                  # one thread per model: parallelism comes from the workers
    seed = 100000 * scen['scenario'] + rep
    rng = np.random.default_rng(seed)
    tm = TrueModel(enc.cols, X_all); tm.k, tm.b0 = true_k, true_b0
    N = len(X_all)
    itr = rng.integers(0, N, scen['n_train']); ite = rng.integers(0, N, n_test)
    Ztr, Xte = Z_all[itr], X_all[ite]
    ptr, pte_true = tm.prob(X_all[itr]), tm.prob(Xte)
    ytr = (rng.random(len(itr)) < ptr).astype(int); yte = (rng.random(len(ite)) < pte_true).astype(int)
    if ytr.sum() < 12 or yte.sum() < 12:
        return [], []
    prev = ytr.mean()

    preds, models, recal, thr = {}, {}, {}, {}
    skf = StratifiedKFold(cv_folds, shuffle=True, random_state=seed % 2 ** 31)
    for m in MODELS:
        for s in TRAIN_STRATS:
            mod = core.fit(m, s, Ztr, enc, ytr, np.random.default_rng(seed), seed % 2 ** 31)
            models[(m, s)] = mod; preds[(m, s)] = mod.predict_proba(Xte)[:, 1]
            if s in ('none', 'smote'):
                oof = np.zeros(len(ytr))
                for a, b in skf.split(Ztr, ytr):
                    oof[b] = core.fit(m, s, Ztr[a], enc, ytr[a], np.random.default_rng(seed), seed % 2 ** 31) \
                        .predict_proba(enc.onehot(Ztr[b]))[:, 1]
                if s == 'none':
                    thr[m] = core.youden_threshold(ytr, oof); preds[(m, 'threshold')] = preds[(m, 'none')]
                else:
                    pl = LogisticRegression(C=1e6).fit(core.logit(oof)[:, None], ytr)
                    iso = IsotonicRegression(out_of_bounds='clip', y_min=1e-4, y_max=1 - 1e-4).fit(oof, ytr)
                    r = prev / (1 - prev)
                    recal[(m, 'smote+platt')] = lambda p, pl=pl: pl.predict_proba(core.logit(p)[:, None])[:, 1]
                    recal[(m, 'smote+isotonic')] = lambda p, iso=iso: iso.predict(p)
                    recal[(m, 'smote+prior')] = lambda p, r=r: p * r / (p * r + (1 - p))
                    for k in ('smote+platt', 'smote+isotonic', 'smote+prior'):
                        preds[(m, k)] = recal[(m, k)](preds[(m, 'smote')])

    base = dict(scenario=scen['scenario'], prevalence=scen['prevalence'], target_auc=scen['target_auc'],
                size_multiple=scen['size_multiple'], n_train=scen['n_train'], capped=scen['capped'], rep=rep)
    oracle_auc = roc_auc_score(yte, pte_true)
    perf = []
    for m in MODELS:
        auc0 = roc_auc_score(yte, preds[(m, 'none')])
        for s in ALL_STRATS:
            p = preds[(m, s)]; t = thr[m] if s == 'threshold' else 0.5; sv = core.cls(yte, p, t)
            auc = roc_auc_score(yte, p)
            perf.append(dict(base, model=m, strategy=core.LABEL[s], AUC=auc, AUC_change=auc - auc0,
                             oracle_AUC=oracle_auc, AP=average_precision_score(yte, p), Brier=brier_score_loss(yte, p),
                             Cal_slope=core.cal_slope(yte, p), Cal_intercept=core.cal_intercept(yte, p),
                             Mean_predicted_risk=p.mean(), Observed_rate=yte.mean(),
                             Risk_MAE_vs_truth=np.abs(p - pte_true).mean(),
                             Sensitivity=sv[0], Specificity=sv[1], F1=sv[3],
                             Net_benefit_at_prev=core.net_benefit(yte, p, scen['prevalence'])))

    # explanations vs the TRUE Shapley values
    gidx = enc.group_index(); ri = rng.permutation(len(Xte))
    XE = Xte[ri[:n_explain]]; XB = enc.onehot(Ztr[rng.choice(len(Ztr), n_background, replace=False)])
    phi_true = core.grouped_shapley(tm.prob, XE, XB, gidx)
    imp_true = np.abs(phi_true).mean(axis=0)
    dir_true = {g: core.direction(phi_true, XE, gidx, g) for g in SINGLE}
    expl = []
    for m in MODELS:
        for s in EXPL_STRATS:
            if s in TRAIN_STRATS:
                f = lambda X, mod=models[(m, s)]: mod.predict_proba(X)[:, 1]
            else:
                f = lambda X, mod=models[(m, 'smote')], g=recal[(m, s)]: g(mod.predict_proba(X)[:, 1])
            phi = core.grouped_shapley(f, XE, XB, gidx)
            imp = np.abs(phi).mean(axis=0)
            row = dict(base, model=m, strategy=core.LABEL[s],
                       tau_vs_truth=kendalltau(imp, imp_true).statistic,
                       attribution_error_rel=np.abs(phi - phi_true).mean() / np.abs(phi_true).mean(),
                       attribution_corr=np.corrcoef(phi.ravel(), phi_true.ravel())[0, 1],   # pattern, scale-free
                       top_feature_correct=int(np.argmax(imp) == np.argmax(imp_true)))
            wrong = 0
            for g in SINGLE:
                d = core.direction(phi, XE, gidx, g); dt = dir_true[g]
                row[f'dir_{g}'] = d; row[f'true_dir_{g}'] = dt
                flip = int(d == d and dt == dt and np.sign(d) != np.sign(dt) and abs(d) > 0.1 and abs(dt) > 0.1)
                row[f'flip_{g}'] = flip; wrong += flip
            row['n_directions_wrong'] = wrong
            for j, g in enumerate(core.GN):
                row[f'imp_{g}'] = imp[j]; row[f'true_imp_{g}'] = imp_true[j]
            expl.append(row)
    return perf, expl


def run_rep_safe(*args):
    """run_rep, but a failure in one repetition is recorded instead of stopping the whole scenario."""
    try:
        return run_rep(*args) + ('',)
    except Exception as e:
        import traceback
        return [], [], f'rep {args[1]}: {type(e).__name__}: {e} | {traceback.format_exc(limit=2)}'
