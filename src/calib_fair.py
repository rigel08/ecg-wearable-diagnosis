"""Calibration (ECE, Brier, temperature scaling), selective prediction, and subgroup fairness.

All fitted quantities (temperature, referral cutoff, thresholds) come from validation (fold 9).
"""
import numpy as np

from . import config as C
from . import metrics as M
from .common import ensemble_logits, save_json, style
from .data import age_band
from .evaluate import main_members


def load():
    d = np.load(C.PROCESSED / "ptbxl100.npz")
    from .data import split_indices
    tr, va, te = split_indices(d["fold"])
    return d, va, te


def selective(yt, pt, ut, cutoff):
    keep = ut <= cutoff
    return keep, {"referred_fraction": float(1 - keep.mean()), "n_kept": int(keep.sum()),
                  "kept": M.auc_with_ci(yt[keep], pt[keep], n_boot=500),
                  "referred": M.auc_with_ci(yt[~keep], pt[~keep], n_boot=500)}


def main():
    d, va, te = load()
    yv, yt = d["y"][va], d["y"][te]
    zv, zt = ensemble_logits(main_members())
    out = {"members": main_members()}

    # ---- calibration ----
    T = M.fit_temperature(yv, zv)
    pv, pt, pts = M.sigmoid(zv), M.sigmoid(zt), M.sigmoid(zt / T)
    out["temperature"] = T
    def cal(y, p):
        return {"ece": M.ece(y, p), "brier": M.brier(y, p),
                "ece_per_class": {c: M.ece(y[:, k], p[:, k]) for k, c in enumerate(C.CLASSES)},
                "brier_per_class": {c: M.brier(y[:, k], p[:, k]) for k, c in enumerate(C.CLASSES)}}
    out["calibration_test"] = {"before": cal(yt, pt), "after_temperature": cal(yt, pts)}
    # bootstrap CI on ECE and Brier (before / after)
    bi = M.bootstrap_idx(len(yt), 500)
    for tag, p in [("before", pt), ("after_temperature", pts)]:
        out["calibration_test"][tag]["ece_ci"] = M.ci([M.ece(yt[i], p[i]) for i in bi])
        out["calibration_test"][tag]["brier_ci"] = M.ci([M.brier(yt[i], p[i]) for i in bi])

    # ---- selective prediction: refer the 10 % least confident ----
    uv, ut = M.record_uncertainty(M.sigmoid(zv / T)), M.record_uncertainty(pts)
    cutoff = float(np.quantile(uv, 1 - C.REFER_FRACTION))
    keep, sel = selective(yt, pts, ut, cutoff)
    sel["cutoff_mean_entropy_bits"] = cutoff
    sel["all"] = M.auc_with_ci(yt, pts, n_boot=500)
    th = M.youden_thresholds(yv, M.sigmoid(zv / T))
    s_all, sp_all = M.sens_spec(yt, pts, th)
    s_k, sp_k = M.sens_spec(yt[keep], pts[keep], th)
    sel["sens_spec_all"] = {c: [float(s_all[k]), float(sp_all[k])] for k, c in enumerate(C.CLASSES)}
    sel["sens_spec_kept"] = {c: [float(s_k[k]), float(sp_k[k])] for k, c in enumerate(C.CLASSES)}
    # error rate at the operating point: share of records with >=1 wrong class decision
    wrong = ((pts >= th) != (yt == 1)).any(1)
    sel["records_with_any_error"] = {"all": float(wrong.mean()), "kept": float(wrong[keep].mean()),
                                     "referred": float(wrong[~keep].mean())}
    # coverage curve
    curve = []
    for frac in [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]:
        c = np.quantile(ut, 1 - frac) if frac > 0 else np.inf
        k = ut <= c
        curve.append({"referred": frac, "macro_auc_kept": M.macro_auc(yt[k], pts[k]),
                      "any_error_kept": float(wrong[k].mean())})
    sel["coverage_curve_test"] = curve
    out["selective_prediction"] = sel

    # ---- fairness ----
    sex = d["sex"][te]
    age = d["age"][te]
    bands = np.array([age_band(a) if a >= 0 else "unknown" for a in age])
    groups = {"sex=male": sex == 0, "sex=female": sex == 1}
    for b in sorted(set(bands)):
        groups[f"age={b}"] = bands == b
    fair = {}
    for g, m in groups.items():
        r = M.auc_with_ci(yt[m], pts[m], n_boot=500)
        r["n"] = int(m.sum())
        r["prevalence"] = {c: int(yt[m, k].sum()) for k, c in enumerate(C.CLASSES)}
        r["ece"] = M.ece(yt[m], pts[m])
        s, sp = M.sens_spec(yt[m], pts[m], th)
        r["sens_spec"] = {c: [float(s[k]), float(sp[k])] for k, c in enumerate(C.CLASSES)}
        fair[g] = r
    # paired male-vs-female gap with bootstrap (resample within each group)
    rng = np.random.default_rng(C.BOOT_SEED)
    mi, fi = np.where(sex == 0)[0], np.where(sex == 1)[0]
    g = []
    for _ in range(500):
        a, b = rng.choice(mi, len(mi)), rng.choice(fi, len(fi))
        g.append(M.macro_auc(yt[a], pts[a]) - M.macro_auc(yt[b], pts[b]))
    fair["gap_male_minus_female"] = {"delta": fair["sex=male"]["macro"] - fair["sex=female"]["macro"], "ci": M.ci(g)}
    out["fairness"] = fair
    save_json(out, "calibration_fairness.json")
    plot(out, yt, pt, pts)
    print("T", T, "ECE", out["calibration_test"]["before"]["ece"], "->", out["calibration_test"]["after_temperature"]["ece"])
    print("selective kept", sel["kept"]["macro"], "referred", sel["referred"]["macro"])


def plot(out, yt, pt, pts):
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for p, lab, col in [(pt, "before", "#e63946"), (pts, f"after T={out['temperature']:.2f}", "#1d3557")]:
        r = M.reliability(yt, p, 10)
        ax.plot([a for a, _, _ in r], [b for _, b, _ in r], "o-", color=col, label=f"{lab} (ECE {M.ece(yt, p):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="predicted probability", ylabel="observed frequency", title="Reliability (all 5 outputs pooled)")
    ax.legend(fontsize=8)
    ax = axes[1]
    cc = out["selective_prediction"]["coverage_curve_test"]
    ax.plot([c["referred"] * 100 for c in cc], [c["macro_auc_kept"] for c in cc], "o-", color="#1d3557", label="macro AUROC on kept")
    ax2 = ax.twinx()
    ax2.plot([c["referred"] * 100 for c in cc], [c["any_error_kept"] for c in cc], "s--", color="#e63946", label="records with any wrong label")
    ax2.set_ylabel("share of kept records with >=1 error", color="#e63946")
    ax.axvline(10, color="grey", ls=":")
    ax.set(xlabel="% least-confident records referred to a cardiologist", ylabel="macro AUROC (kept)",
           title="Selective prediction")
    ax = axes[2]
    f = out["fairness"]
    keys = [k for k in f if "=" in k]
    y = [f[k]["macro"] for k in keys]
    lo = [f[k]["macro"] - f[k]["macro_ci"][0] for k in keys]
    hi = [f[k]["macro_ci"][1] - f[k]["macro"] for k in keys]
    ax.errorbar(range(len(keys)), y, yerr=[lo, hi], fmt="o", color="#1d3557", capsize=3)
    ax.set_xticks(range(len(keys)), [f"{k.split('=')[1]}\nn={f[k]['n']}" for k in keys], fontsize=8)
    ax.axhline(out["selective_prediction"]["all"]["macro"], color="grey", ls="--", lw=0.8)
    ax.set(ylabel="macro AUROC (95% CI)", title="Subgroups (sex, age band)")
    fig.tight_layout()
    fig.savefig(C.FIGS / "calibration_selective_fairness.png")


if __name__ == "__main__":
    main()
