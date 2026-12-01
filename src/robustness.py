"""Robustness of the main model (and the lead-dropout model) to realistic recording problems.

Noise is added to the raw test signals (mV) at fixed SNRs with a fixed random seed; the model,
thresholds and normaliser are unchanged. Reports macro AUROC with CI and the paired drop vs clean.
"""
import numpy as np

from . import config as C
from . import metrics as M
from .common import infer, run_name, save_json, seeds_for, style
from .data import PTBXL
from .evaluate import main_members
from .noise import add_noise, disconnect_leads, swap_arm_leads

NB = 200   # bootstrap resamples per condition (many conditions; CIs are for orientation)


def evaluate(members, ds, xt, yt, ref, noise=True):
    res = {"clean": M.auc_with_ci(yt, M.sigmoid(ref), n_boot=NB)}

    def score(key, x):
        z = infer(members, x, ds)
        r = M.auc_with_ci(yt, M.sigmoid(z), n_boot=NB)
        r["delta_vs_clean"] = M.paired_delta_ci(yt, M.sigmoid(ref), M.sigmoid(z), n_boot=NB)
        res[key] = r
        print(key, round(r["macro"], 4), flush=True)

    for kind in (C.NOISE_TYPES if noise else []):
        for snr in C.SNRS_DB:
            score(f"{kind}@{snr}dB", add_noise(xt, kind, snr, np.random.default_rng(1000 + snr)))
    for lead in C.LEADS:
        score(f"disconnect:{lead}", disconnect_leads(xt, [lead]))
    rng = np.random.default_rng(7)
    for k in (2, 4, 6):   # k random leads off per record
        x = xt.copy()
        for i in range(len(x)):
            x[i] = disconnect_leads(x[i:i + 1], list(rng.choice(C.LEADS, k, replace=False)))[0]
        score(f"disconnect:random{k}", x)
    score("disconnect:all_precordial", disconnect_leads(xt, C.LEADS[6:]))
    score("arm_lead_reversal", swap_arm_leads(xt))
    return res


def main():
    ds = PTBXL()
    xt, yt = ds.raw(ds.test), ds.y[ds.test]
    out = {}
    main_m = main_members()
    out["main"] = {"members": main_m}
    out["main"].update(evaluate(main_m, ds, xt, yt, infer(main_m, xt, ds)))
    drop = [run_name("resnet1d_wang", "12", s, "_leaddrop") for s in seeds_for("resnet1d_wang", "12", "_leaddrop")]
    if drop:
        out["lead_dropout"] = {"members": drop}
        out["lead_dropout"].update(evaluate(drop, ds, xt, yt, infer(drop, xt, ds), noise=False))  # electrode problems only
    save_json(out, "robustness.json")
    plot(out)


def plot(out):
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    m = out["main"]
    cols = {"baseline_wander": "#457b9d", "emg": "#e63946", "powerline": "#f4a261"}
    names = {"baseline_wander": "baseline wander", "emg": "muscle (EMG)", "powerline": "powerline 50 Hz"}
    for kind, col in cols.items():
        y = [m[f"{kind}@{s}dB"]["macro"] for s in C.SNRS_DB]
        lo = [m[f"{kind}@{s}dB"]["macro_ci"][0] for s in C.SNRS_DB]
        hi = [m[f"{kind}@{s}dB"]["macro_ci"][1] for s in C.SNRS_DB]
        ax.plot(C.SNRS_DB, y, "o-", color=col, label=names[kind])
        ax.fill_between(C.SNRS_DB, lo, hi, color=col, alpha=0.15)
    ax.axhline(m["clean"]["macro"], color="k", ls="--", lw=0.8, label=f"clean {m['clean']['macro']:.3f}")
    ax.invert_xaxis()
    ax.set(xlabel="signal-to-noise ratio (dB)  -> noisier", ylabel="macro AUROC", title="Noise (main model)")
    ax.legend(fontsize=8)
    ax = axes[1]
    keys = [f"disconnect:{l}" for l in C.LEADS] + ["disconnect:random2", "disconnect:random4", "disconnect:random6",
                                                   "disconnect:all_precordial", "arm_lead_reversal"]
    labs = [k.split(":")[-1].replace("random", "any ") for k in keys]
    labs[-2], labs[-1] = "V1-V6", "arm swap"
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [m[k]["delta_vs_clean"]["delta"] for k in keys], 0.4, color="#e63946", label="main model")
    if "lead_dropout" in out:
        d = out["lead_dropout"]
        ax.bar(x + 0.2, [d[k]["delta_vs_clean"]["delta"] for k in keys], 0.4, color="#2a9d8f",
               label="lead-dropout model")
    ax.set_xticks(x, labs, rotation=60, fontsize=8)
    ax.set(ylabel="change in macro AUROC vs clean", title="Electrode problems")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGS / "robustness.png")


if __name__ == "__main__":
    main()
