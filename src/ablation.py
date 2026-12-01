"""Headline experiment: can a smartwatch replace a hospital ECG?

From the 12-lead hospital ECG down to the single Lead I of a smartwatch (and Lead II alone).
Three ways to get a reduced-lead model, all on the same test records (fold 10):
  (a) zero-out: the 12-lead model, with missing leads set to a flat line at test time
  (b) dedicated: a separate model trained from scratch on only those leads (seeds ensembled)
  (c) lead-dropout: one model trained with reduced lead sets mixed in, then read like (a)
All ablation models use the same architecture (ABL_ARCH) so the comparison is like for like.

Per *condition* (PTB-XL diagnostic subclass, e.g. inferior MI, LBBB, LVH) we score the parent
superclass output: positives = records with that subclass, negatives = records without the parent
superclass. "Retained" = (AUROC_k - 0.5) / (AUROC_12 - 0.5): the share of above-chance
discrimination that survives with k leads.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C
from . import metrics as M
from .common import CLASS_COLORS, ensemble_logits, infer, run_name, save_json, seeds_for, style
from .data import PTBXL

ABL_ARCH = "resnet1d_wang"
MIN_POS = 20   # conditions with fewer test positives are not reported (CIs would be meaningless)
SUBCLASS_PARENT = {"IMI": "MI", "AMI": "MI", "LMI": "MI",
                   "STTC": "STTC", "NST_": "STTC", "ISC_": "STTC", "ISCA": "STTC", "ISCI": "STTC",
                   "LAFB/LPFB": "CD", "IRBBB": "CD", "CRBBB": "CD", "CLBBB": "CD", "_AVB": "CD", "IVCD": "CD",
                   "LVH": "HYP", "LAO/LAE": "HYP", "NORM": "NORM"}
SUBCLASS_NAME = {"IMI": "inferior MI", "AMI": "anterior MI", "LMI": "lateral MI", "STTC": "ST/T change (other)",
                 "NST_": "non-specific ST change", "ISC_": "ischaemia (non-specific)", "ISCA": "anterior ischaemia",
                 "ISCI": "inferior ischaemia", "LAFB/LPFB": "fascicular block", "IRBBB": "incomplete RBBB",
                 "CRBBB": "complete RBBB", "CLBBB": "complete LBBB", "_AVB": "AV block", "IVCD": "IV conduction delay",
                 "LVH": "LV hypertrophy", "LAO/LAE": "left atrial enlargement", "NORM": "normal ECG"}


def auprc_with_ci(y, p, n_boot=500):
    pt = [average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1])]
    bs = np.array([[average_precision_score(y[i, k], p[i, k]) for k in range(y.shape[1])]
                   for i in M.bootstrap_idx(len(y), n_boot)])
    return {"macro": float(np.mean(pt)), "macro_ci": M.ci(bs.mean(1)),
            "per_class": {c: {"auprc": float(pt[k]), "ci": M.ci(bs[:, k]), "prevalence": float(y[:, k].mean())}
                          for k, c in enumerate(C.CLASSES)}}


def condition_table(yt, sub, preds, n_boot=500):
    """preds: {label: probabilities (N, 5)}; first entry is the 12-lead reference."""
    rows, ref_key = [], next(iter(preds))
    idx = M.bootstrap_idx(len(yt), n_boot)
    for s, parent in SUBCLASS_PARENT.items():
        k = C.CLASSES.index(parent)
        pos = np.array([s in x for x in sub])
        neg = yt[:, k] == 0
        if pos.sum() < MIN_POS:
            continue
        m = pos | neg
        row = {"condition": s, "name": SUBCLASS_NAME[s], "parent": parent, "n_pos": int(pos.sum()), "n_neg": int(neg.sum())}
        y = pos[m].astype(int)
        for key, p in preds.items():
            row[f"auc_{key}"] = float(roc_auc_score(y, p[m, k]))
            row[f"auprc_{key}"] = float(average_precision_score(y, p[m, k]))
        # bootstrap CIs (records resampled once, shared by all lead settings -> paired)
        bs = {key: [] for key in preds}
        for i in idx:
            mi, yi = m[i], pos[i][m[i]].astype(int)
            if 0 < yi.sum() < len(yi):
                for key, p in preds.items():
                    bs[key].append(roc_auc_score(yi, p[i][mi, k]))
        for key in preds:
            row[f"auc_{key}_ci"] = M.ci(bs[key])
            if key != ref_key:
                d = np.array(bs[key]) - np.array(bs[ref_key])
                row[f"delta_{key}"] = row[f"auc_{key}"] - row[f"auc_{ref_key}"]
                row[f"delta_{key}_ci"] = M.ci(d)
                row[f"retained_{key}"] = (row[f"auc_{key}"] - 0.5) / (row[f"auc_{ref_key}"] - 0.5)
        rows.append(row)
    return rows


def main():
    ds = PTBXL()
    yt, yv = ds.y[ds.test], ds.y[ds.val]
    xt = ds.raw(ds.test)
    meta = pd.read_csv(C.PROCESSED / "meta.csv", index_col=0)
    sub = meta.loc[ds.ecg_id[ds.test], "subclasses"].apply(json.loads).values
    m12 = [run_name(ABL_ARCH, "12", s) for s in seeds_for(ABL_ARCH, "12")]
    mdrop = [run_name(ABL_ARCH, "12", s, "_leaddrop") for s in seeds_for(ABL_ARCH, "12", "_leaddrop")]
    ref = infer(m12, xt, ds)                                 # 12-lead reference logits
    out = {"arch": ABL_ARCH, "n_test": int(len(yt)), "configs": {}, "members_12": m12}
    probs = {}
    for L in C.LEAD_SET_ORDER:
        leads = C.LEAD_SETS[L]
        r = {"leads": leads, "n_leads": len(leads)}
        za = infer(m12, xt, ds, leads_present=leads)
        r["zero_out"] = M.auc_with_ci(yt, M.sigmoid(za))
        r["zero_out"]["delta_vs_12"] = M.paired_delta_ci(yt, M.sigmoid(ref), M.sigmoid(za))
        probs[f"zero_{L}"] = M.sigmoid(za)
        ded = [run_name(ABL_ARCH, L, s) for s in seeds_for(ABL_ARCH, L)]
        if ded:
            zvb, zb = ensemble_logits(ded)
            pb = M.sigmoid(zb)
            r["dedicated"] = M.auc_with_ci(yt, pb)
            r["dedicated"]["seeds"] = len(ded)
            r["dedicated"]["members"] = ded
            r["dedicated"]["delta_vs_12"] = M.paired_delta_ci(yt, M.sigmoid(ref), pb)
            r["dedicated"]["auprc"] = auprc_with_ci(yt, pb)
            th = M.youden_thresholds(yv, M.sigmoid(zvb))
            r["dedicated"]["operating_points_test"] = M.sens_spec_with_ci(yt, pb, th, n_boot=300)
            probs[f"ded_{L}"] = pb
        if mdrop:
            zc = infer(mdrop, xt, ds, leads_present=leads)
            r["lead_dropout"] = M.auc_with_ci(yt, M.sigmoid(zc))
            r["lead_dropout"]["delta_vs_12"] = M.paired_delta_ci(yt, M.sigmoid(ref), M.sigmoid(zc))
        out["configs"][L] = r
        print(L, {k: round(r[k]["macro"], 4) for k in ("zero_out", "dedicated", "lead_dropout") if k in r}, flush=True)
    # condition-level table: dedicated 12 vs 2 vs Lead I (vs Lead II if trained)
    sel = {"12": probs["ded_12"]}
    for L in ("2", "1-leadI", "1-leadII"):
        if f"ded_{L}" in probs:
            sel[L] = probs[f"ded_{L}"]
    out["conditions_dedicated"] = condition_table(yt, sub, sel)
    out["conditions_zero_out"] = condition_table(yt, sub, {"12": probs["zero_12"], "2": probs["zero_2"],
                                                            "1-leadI": probs["zero_1-leadI"]})
    save_json(out, "lead_ablation.json")
    plot(out)
    plot_conditions(out)


LABELS = {"12": "12 leads\n(hospital)", "6-limb": "6 limb\nleads", "3": "3 leads\nI, II, V2", "2": "2 leads\nI, II",
          "1-leadI": "Lead I\n(smartwatch)", "1-leadII": "Lead II\nonly"}


def plot(out):
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    order = C.LEAD_SET_ORDER
    xs = np.arange(len(order))
    styles = {"dedicated": ("#1d3557", "o", "(b) dedicated model per lead set"),
              "lead_dropout": ("#2a9d8f", "s", "(c) one model trained with lead dropout"),
              "zero_out": ("#e63946", "^", "(a) 12-lead model, missing leads zeroed")}
    for key, (col, mk, lab) in styles.items():
        pts = [(i, out["configs"][L][key]) for i, L in enumerate(order) if key in out["configs"][L]]
        if not pts:
            continue
        i, r = zip(*pts)
        y = np.array([q["macro"] for q in r])
        lo, hi = np.array([q["macro_ci"][0] for q in r]), np.array([q["macro_ci"][1] for q in r])
        off = {"dedicated": -0.1, "lead_dropout": 0.0, "zero_out": 0.1}[key]
        ax.errorbar(np.array(i) + off, y, yerr=[y - lo, hi - y], color=col, marker=mk, capsize=3, label=lab,
                    lw=1.4, ls="none" if key != "dedicated" else "-")
    ax.axhline(C.PUBLISHED_BENCHMARK["resnet1d_wang"], color="grey", ls="--", lw=0.8)
    ax.text(len(order) - 0.6, C.PUBLISHED_BENCHMARK["resnet1d_wang"] + 0.004, "published 12-lead benchmark 0.930",
            fontsize=7, color="grey", ha="right")
    ax.set_xticks(xs, [LABELS[L] for L in order], fontsize=8)
    ax.set(ylabel="macro AUROC (5 superclasses), 95% CI", title="How much diagnosis survives as leads are removed")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    key = "dedicated"
    have = [L for L in order if key in out["configs"][L]]
    for c in C.CLASSES:
        y = [out["configs"][L][key]["per_class"][c]["auc"] for L in have]
        ax.plot(range(len(have)), y, marker="o", color=CLASS_COLORS[c], label=c)
    ax.set_xticks(range(len(have)), [LABELS[L].split("\n")[0] for L in have], fontsize=8)
    ax.set(ylabel="AUROC", title="Per superclass (dedicated models)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGS / "lead_ablation.png")


def plot_conditions(out):
    """Headline figure: per-condition AUROC, 12 leads vs Lead I (dedicated models)."""
    plt = style()
    rows = [r for r in out["conditions_dedicated"] if "auc_1-leadI" in r]
    rows.sort(key=lambda r: r["delta_1-leadI"])
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(rows) + 1.4))
    for j, r in enumerate(rows):
        col = CLASS_COLORS[r["parent"]]
        a12, a1 = r["auc_12"], r["auc_1-leadI"]
        ax.plot([a1, a12], [j, j], color="#999999", lw=1.5, zorder=1)
        ax.errorbar(a12, j, xerr=[[a12 - r["auc_12_ci"][0]], [r["auc_12_ci"][1] - a12]], fmt="o", color="#1d3557",
                    ms=6, capsize=2, zorder=2, label="12 leads (hospital)" if j == 0 else None)
        ax.errorbar(a1, j, xerr=[[a1 - r["auc_1-leadI_ci"][0]], [r["auc_1-leadI_ci"][1] - a1]], fmt="D",
                    color="#e63946", ms=6, capsize=2, zorder=3, label="Lead I only (smartwatch)" if j == 0 else None)
        if "auc_2" in r:
            ax.plot(r["auc_2"], j, "|", color="#2a9d8f", ms=12, mew=2, zorder=2,
                    label="2 leads (I, II)" if j == 0 else None)
        ax.text(1.005, j, f"{r['retained_1-leadI'] * 100:.0f}%", va="center", fontsize=8, color=col)
    ax.set_yticks(range(len(rows)), [f"{r['name']} ({r['parent']}, n={r['n_pos']})" for r in rows], fontsize=8)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC of the parent superclass output (95% CI)")
    ax.set_title("Which diagnoses survive the move to a watch?\n(right: share of above-chance AUROC kept with Lead I)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(C.FIGS / "watch_conditions.png")


if __name__ == "__main__":
    main()
