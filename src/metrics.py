"""Metrics with bootstrap confidence intervals, thresholds, calibration."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, roc_curve

from . import config as C


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def per_class_auc(y, p):
    return np.array([roc_auc_score(y[:, k], p[:, k]) if 0 < y[:, k].sum() < len(y) else np.nan
                     for k in range(y.shape[1])])


def macro_auc(y, p):
    return float(np.nanmean(per_class_auc(y, p)))


def bootstrap_idx(n, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def ci(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def auc_with_ci(y, p, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    """Macro and per-class AUROC, each with a percentile-bootstrap 95% CI over records."""
    point_pc = per_class_auc(y, p)
    boots = np.array([per_class_auc(y[i], p[i]) for i in bootstrap_idx(len(y), n_boot, seed)])
    out = {"macro": float(np.nanmean(point_pc)), "macro_ci": ci(np.nanmean(boots, axis=1)), "per_class": {}}
    for k, c in enumerate(C.CLASSES[:y.shape[1]]):
        out["per_class"][c] = {"auc": float(point_pc[k]), "ci": ci(boots[:, k])}
    return out


def paired_delta_ci(y, p_a, p_b, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    """Macro AUC(b) - AUC(a) with a paired bootstrap CI (same resampled records for both)."""
    d = [macro_auc(y[i], p_b[i]) - macro_auc(y[i], p_a[i]) for i in bootstrap_idx(len(y), n_boot, seed)]
    return {"delta": macro_auc(y, p_b) - macro_auc(y, p_a), "ci": ci(d)}


def youden_thresholds(y, p):
    """Per class, the threshold maximising sensitivity + specificity - 1 (on validation)."""
    th = []
    for k in range(y.shape[1]):
        fpr, tpr, t = roc_curve(y[:, k], p[:, k])
        j = np.argmax(tpr - fpr)
        th.append(float(min(t[j], 1.0)))
    return np.array(th)


def sens_spec(y, p, th):
    pred = p >= th
    sens = (pred & (y == 1)).sum(0) / np.maximum((y == 1).sum(0), 1)
    spec = (~pred & (y == 0)).sum(0) / np.maximum((y == 0).sum(0), 1)
    return sens, spec


def sens_spec_with_ci(y, p, th, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    s, sp = sens_spec(y, p, th)
    bs = np.array([np.concatenate(sens_spec(y[i], p[i], th)) for i in bootstrap_idx(len(y), n_boot, seed)])
    K = y.shape[1]
    return {c: {"threshold": float(th[k]), "sensitivity": float(s[k]), "sens_ci": ci(bs[:, k]),
                "specificity": float(sp[k]), "spec_ci": ci(bs[:, K + k])}
            for k, c in enumerate(C.CLASSES[:K])}


# ---- calibration --------------------------------------------------------------------------
def ece(y, p, bins=C.ECE_BINS):
    """Expected calibration error for binary probabilities, pooled over all classes' outputs."""
    y, p = np.ravel(y), np.ravel(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def brier(y, p):
    return float(np.mean((np.ravel(p) - np.ravel(y)) ** 2))


def bce(y, z):
    p = np.clip(sigmoid(z), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_temperature(y, z):
    """One scalar T > 0 minimising validation log loss of sigmoid(z / T). Does not change AUROC."""
    r = minimize_scalar(lambda t: bce(y, z / t), bounds=(0.05, 20), method="bounded")
    return float(r.x)


def reliability(y, p, bins=10):
    y, p = np.ravel(y), np.ravel(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.any():
            rows.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def binary_entropy(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def record_uncertainty(p):
    """One number per record for multi-label output: mean binary entropy over the 5 classes."""
    return binary_entropy(p).mean(1)
