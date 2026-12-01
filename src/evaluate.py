"""Core results: per-architecture and ensemble AUROC with CIs, benchmark comparison, thresholds.

Writes results/main_results.json and figures/roc_main.png. The "main" architecture is chosen by
mean validation macro AUROC (config.MAIN_MODEL_RULE) before the test set is looked at.
"""
import numpy as np
from sklearn.metrics import roc_curve

from . import config as C
from . import metrics as M
from .common import CLASS_COLORS, ensemble_logits, load_logits, run_name, runs, save_json, seeds_for, style


def labels():
    d = np.load(C.PROCESSED / "ptbxl100.npz")
    from .data import split_indices
    tr, va, te = split_indices(d["fold"])
    return d["y"][va], d["y"][te]


def main_arch():
    rs = runs()
    archs = sorted({r["model"] for r in rs.values() if r["leads"] == "12" and not r["lead_dropout"]})
    score = {}
    for a in archs:
        vals = [rs[run_name(a, "12", s)]["val_macro_auc"] for s in seeds_for(a)]
        score[a] = float(np.mean(vals))
    return max(score, key=score.get), score


def main_members():
    a, _ = main_arch()
    return [run_name(a, "12", s) for s in seeds_for(a)]


def main():
    yv, yt = labels()
    rs = runs()
    arch, val_scores = main_arch()
    out = {"main_arch": arch, "selection_rule": C.MAIN_MODEL_RULE, "val_macro_auc_by_arch": val_scores,
           "architectures": {}}
    all12 = []
    for a in val_scores:
        names = [run_name(a, "12", s) for s in seeds_for(a)]
        all12 += names
        per_seed = {}
        for n in names:
            _, zt = load_logits(n)
            per_seed[n] = M.auc_with_ci(yt, M.sigmoid(zt))["macro"]
        zv, zt = ensemble_logits(names)
        out["architectures"][a] = {
            "seeds": len(names), "params": rs[names[0]]["params"],
            "minutes_per_run": float(np.mean([rs[n]["minutes"] for n in names])),
            "best_epochs": [rs[n]["best_epoch"] for n in names],
            "test_macro_auc_per_seed": per_seed,
            "test_macro_auc_mean": float(np.mean(list(per_seed.values()))),
            "test_macro_auc_sd": float(np.std(list(per_seed.values()), ddof=1)) if len(names) > 1 else None,
            "seed_ensemble": M.auc_with_ci(yt, M.sigmoid(zt)),
        }
    # cross-architecture ensemble (every 12-lead run)
    zv_all, zt_all = ensemble_logits(all12)
    out["all_arch_ensemble"] = {"members": all12, **M.auc_with_ci(yt, M.sigmoid(zt_all))}

    # main model = seed ensemble of the main architecture
    zv, zt = ensemble_logits(main_members())
    pv, pt = M.sigmoid(zv), M.sigmoid(zt)
    th = M.youden_thresholds(yv, pv)
    out["main"] = {"members": main_members(), "test": M.auc_with_ci(yt, pt),
                   "val_macro_auc": M.macro_auc(yv, pv),
                   "operating_points_test": M.sens_spec_with_ci(yt, pt, th),
                   "threshold_rule": C.THRESHOLD_RULE + " on validation (fold 9)"}
    # single seed-0 model (used for explanations and the demo's single-network option)
    _, z0 = load_logits(run_name(arch, "12", 0))
    out["main_single_seed0"] = M.auc_with_ci(yt, M.sigmoid(z0))
    out["published_benchmark"] = C.PUBLISHED_BENCHMARK
    out["n_test"] = int(len(yt))
    save_json(out, "main_results.json")

    plt = style()
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for k, c in enumerate(C.CLASSES):
        f, t, _ = roc_curve(yt[:, k], pt[:, k])
        r = out["main"]["test"]["per_class"][c]
        ax.plot(f, t, color=CLASS_COLORS[c], label=f"{c}  {r['auc']:.3f} ({r['ci'][0]:.3f}-{r['ci'][1]:.3f})")
        s, sp = out["main"]["operating_points_test"][c]["sensitivity"], out["main"]["operating_points_test"][c]["specificity"]
        ax.plot(1 - sp, s, "o", color=CLASS_COLORS[c], ms=5)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set(xlabel="1 - specificity", ylabel="sensitivity",
           title=f"PTB-XL test (fold 10, n={len(yt)}), {arch} x{len(main_members())} seeds\n"
                 f"macro AUROC {out['main']['test']['macro']:.3f}; dots = validation-chosen thresholds")
    ax.legend(loc="lower right", fontsize=8, title="AUROC (95% CI)")
    fig.tight_layout()
    fig.savefig(C.FIGS / "roc_main.png")

    print(f"main arch {arch}: macro AUC {out['main']['test']['macro']:.4f} {out['main']['test']['macro_ci']}")
    for a, r in out["architectures"].items():
        print(a, f"seeds {r['test_macro_auc_mean']:.4f} +- {r['test_macro_auc_sd']}", "ens", f"{r['seed_ensemble']['macro']:.4f}")
    print("all-arch ensemble", f"{out['all_arch_ensemble']['macro']:.4f}", out["all_arch_ensemble"]["macro_ci"])


if __name__ == "__main__":
    main()
