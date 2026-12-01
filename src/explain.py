"""Explainability with sanity checks.

* 1D Grad-CAM (time only: the first convolution mixes all leads, so Grad-CAM cannot say *which lead*)
* Integrated gradients (lead x time)
Sanity checks (quantitative, on the test set):
  1. Lead localisation: for correctly detected MI, is the MI attribution concentrated in the
     inferior leads (II, III, aVF) for inferior MI (IMI) and in V1-V4 for anterior MI (AMI)?
  2. Beat-phase localisation: is Grad-CAM mass for MI / STTC enriched in the QRS and ST-T phases?
  3. Model-randomisation test (Adebayo et al. 2018): maps from a randomly initialised network
     should look different from the trained one; if they do not, the map shows the input, not the model.
Explanations use one network (resnet1d_wang, seed 0) reading the full 10 s record in one pass.
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks
from scipy.stats import mannwhitneyu, spearmanr

from . import config as C
from . import metrics as M
from .common import load_model, run_name, save_json, style
from .data import PTBXL
from .models import build
from .train import device, predict_logits
from .viz import plot_ecg

ARCH = "resnet1d_wang"
LIMIT = int(__import__("os").environ.get("EXPLAIN_LIMIT", "0")) or None   # debugging only
INFERIOR, ANTERIOR = ["II", "III", "aVF"], ["V1", "V2", "V3", "V4"]


def gradcam(model, x, k):
    """x: (B, 12, T) tensor. Returns (B, T) non-negative Grad-CAM for class k on model.features."""
    acts = {}
    h = model.features.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    x = x.clone().requires_grad_(True)   # so activations carry a graph even with frozen weights
    out = model(x)
    a = acts["a"]
    g = torch.autograd.grad(out[:, k].sum(), a)[0]
    h.remove()
    cam = torch.relu((g.mean(-1, keepdim=True) * a).sum(1))          # (B, T')
    if cam.shape[-1] != x.shape[-1]:
        cam = torch.nn.functional.interpolate(cam[:, None], size=x.shape[-1], mode="linear")[:, 0]
    return cam.detach().cpu().numpy()


def integrated_gradients(model, x, k, steps=32):
    """x: (12, T) tensor. Baseline = all zeros = flat line at the training-set mean. Returns (12, T)."""
    alphas = torch.linspace(0, 1, steps, device=x.device)[:, None, None]
    xs = (alphas * x[None]).requires_grad_(True)
    out = model(xs)[:, k].sum()
    g = torch.autograd.grad(out, xs)[0].mean(0)
    return (x * g).detach().cpu().numpy()


def beat_masks(x_raw, fs=C.FS):
    """Rough R-peak detection on the sum of absolute slopes over all 12 leads, then phase masks:
    QRS = R +-60 ms, ST-T = R+80 ms .. R+400 ms, other = everything else (P wave, baseline)."""
    e = np.abs(np.diff(x_raw, axis=0)).sum(1)
    e = np.convolve(e, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(e, distance=int(0.3 * fs), height=0.4 * np.percentile(e, 99))
    T = x_raw.shape[0]
    qrs, st = np.zeros(T, bool), np.zeros(T, bool)
    for p in peaks:
        qrs[max(0, p - 6):min(T, p + 6)] = True
        st[min(T, p + 8):min(T, p + 40)] = True
    st &= ~qrs
    return qrs, st, peaks


def main():
    ds = PTBXL()
    dev = device()
    name = run_name(ARCH, "12", 0)
    model, _ = load_model(name, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    meta = pd.read_csv(C.PROCESSED / "meta.csv", index_col=0)
    if LIMIT:   # debugging only: a small slice of test and validation
        ds.test, ds.val = ds.test[:400], ds.val[:400]
    sub = meta.loc[ds.ecg_id[ds.test], "subclasses"].apply(json.loads).values
    xt_raw = ds.raw(ds.test)
    xt = ds.norm(xt_raw).astype(np.float32)
    yt = ds.y[ds.test]
    # predictions on the full 10 s record (one pass): report how this compares with the 7-window protocol
    z_full = predict_logits(model, xt, dev, crop=None)
    p_full = M.sigmoid(z_full)
    zv_full = predict_logits(model, ds.norm(ds.raw(ds.val)).astype(np.float32), dev, crop=None)
    th = M.youden_thresholds(ds.y[ds.val], M.sigmoid(zv_full))
    out = {"model": name, "full_record_test_macro_auc": M.macro_auc(yt, p_full)}
    MI, STTC = C.CLASSES.index("MI"), C.CLASSES.index("STTC")

    # ---- 1. lead localisation with integrated gradients ----
    li = {l: C.LEADS.index(l) for l in C.LEADS}
    rows = []
    for i in range(len(yt)):
        if LIMIT and len(rows) >= LIMIT:
            break
        s = set(sub[i]) & {"IMI", "AMI"}
        if yt[i, MI] == 1 and p_full[i, MI] >= th[MI] and len(s) == 1:
            ig = np.abs(integrated_gradients(model, torch.from_numpy(xt[i].T.copy()).to(dev), MI))
            share = ig.sum(1) / ig.sum()
            rows.append({"i": i, "type": s.pop(), "inferior": share[[li[l] for l in INFERIOR]].sum(),
                         "anterior": share[[li[l] for l in ANTERIOR]].sum(), **{l: share[li[l]] for l in C.LEADS}})
    df = pd.DataFrame(rows)
    loc = {"n_IMI": int((df.type == "IMI").sum()), "n_AMI": int((df.type == "AMI").sum()),
           "chance_share_inferior": 3 / 12, "chance_share_anterior": 4 / 12}
    for reg in ("inferior", "anterior"):
        a, b = df[df.type == "IMI"][reg], df[df.type == "AMI"][reg]
        loc[f"{reg}_share_median_IMI"] = float(a.median())
        loc[f"{reg}_share_median_AMI"] = float(b.median())
        loc[f"{reg}_mannwhitney_p"] = float(mannwhitneyu(a, b).pvalue)
    loc["mean_lead_share_IMI"] = {l: float(df[df.type == "IMI"][l].mean()) for l in C.LEADS}
    loc["mean_lead_share_AMI"] = {l: float(df[df.type == "AMI"][l].mean()) for l in C.LEADS}
    # case-level hit rate: is the expected region's share above its chance level?
    loc["IMI_cases_inferior_above_chance"] = float((df[df.type == "IMI"].inferior > 3 / 12).mean())
    loc["AMI_cases_anterior_above_chance"] = float((df[df.type == "AMI"].anterior > 4 / 12).mean())
    out["lead_localisation"] = loc
    print("lead localisation", json.dumps(loc, indent=1)[:600])

    # ---- 2. beat-phase enrichment of Grad-CAM ----
    phase = {}
    for cname, k in [("MI", MI), ("STTC", STTC), ("NORM", 0)]:
        idx = np.where((yt[:, k] == 1) & (p_full[:, k] >= th[k]))[0][:LIMIT or 300]
        cams = np.concatenate([gradcam(model, torch.from_numpy(xt[idx[j:j + 64]].transpose(0, 2, 1).copy()).to(dev), k)
                               for j in range(0, len(idx), 64)])
        enr = {"QRS": [], "ST-T": [], "other": []}
        for c_, i in zip(cams, idx):
            qrs, st, pk = beat_masks(xt_raw[i])
            if len(pk) < 3 or c_.sum() == 0:
                continue
            other = ~(qrs | st)
            m = c_ / c_.sum()
            for key, mask in (("QRS", qrs), ("ST-T", st), ("other", other)):
                enr[key].append(m[mask].sum() / mask.mean())   # >1 = more attention than its time share
        phase[cname] = {k_: {"median_enrichment": float(np.median(v)), "n": len(v)} for k_, v in enr.items()}
    out["beat_phase_enrichment_gradcam"] = phase
    print("phase", phase)

    # ---- 3. model randomisation test ----
    torch.manual_seed(0)
    rnd = build(ARCH, n_in=12).to(dev).eval()
    for p in rnd.parameters():
        p.requires_grad_(False)
    rho_ig, rho_cam = [], []
    for i in df.i.values[:40]:
        x = torch.from_numpy(xt[i].T.copy()).to(dev)
        a = np.abs(integrated_gradients(model, x, MI)).ravel()
        b = np.abs(integrated_gradients(rnd, x, MI)).ravel()
        rho_ig.append(spearmanr(a, b)[0])
        ca, cb = gradcam(model, x[None], MI)[0], gradcam(rnd, x[None], MI)[0]
        if cb.sum() > 0:
            rho_cam.append(spearmanr(ca, cb)[0])
    # "input x gradient" style maps share structure with the input itself; report that baseline too
    rho_input = [spearmanr(np.abs(xt[i].T).ravel(), np.abs(integrated_gradients(model, torch.from_numpy(xt[i].T.copy()).to(dev), MI)).ravel())[0]
                 for i in df.i.values[:40]]
    out["randomisation_test"] = {"spearman_trained_vs_random_IG": float(np.median(rho_ig)),
                                 "spearman_trained_vs_random_gradcam": float(np.median(rho_cam)) if rho_cam else None,
                                 "spearman_IG_vs_abs_input": float(np.median(rho_input)), "n": len(rho_ig)}
    print("randomisation", out["randomisation_test"])

    # ---- figures: honest examples ----
    plt = style()
    imi = df[df.type == "IMI"].sort_values("inferior", ascending=False)
    ami = df[df.type == "AMI"].sort_values("anterior", ascending=False)
    worst_imi = df[df.type == "IMI"].sort_values("inferior").i.values[:1]
    fn = np.where((yt[:, MI] == 1) & (p_full[:, MI] < th[MI]))[0]
    fn = fn[np.argsort(p_full[fn, MI])][:1]                      # most confidently missed MI
    fp = np.where((yt[:, MI] == 0) & (yt[:, 0] == 1) & (p_full[:, MI] >= th[MI]))[0]
    fp = fp[np.argsort(-p_full[fp, MI])][:1]                     # normal ECG most confidently called MI
    cases = [("ig_imi_success", imi.i.values[0], "Inferior MI, detected: attribution in II/III/aVF?"),
             ("ig_ami_success", ami.i.values[0], "Anterior MI, detected: attribution in V1-V4?"),
             ("ig_imi_mislocalised", worst_imi[0], "Inferior MI, detected, but attribution NOT in inferior leads (failure)"),
             ("ig_mi_missed", fn[0], "MI missed by the model (false negative)"),
             ("ig_norm_false_alarm", fp[0], "Normal ECG called MI (false positive)")]
    out["examples"] = {}
    for fname, i, desc in cases:
        x = torch.from_numpy(xt[i].T.copy()).to(dev)
        ig = np.abs(integrated_gradients(model, x, MI)).T
        labs = [c for k, c in enumerate(C.CLASSES) if yt[i, k]]
        probs = ", ".join(f"{c} {p_full[i, k]:.2f}" for k, c in enumerate(C.CLASSES))
        title = (f"{desc}\nPTB-XL ecg_id {ds.ecg_id[ds.test][i]} | labels: {'+'.join(labs)} "
                 f"(subclasses {'+'.join(sub[i])}) | model: {probs}")
        fig = plot_ecg(xt_raw[i], ig, title=title)
        fig.savefig(C.FIGS / f"{fname}.png")
        plt.close(fig)
        out["examples"][fname] = {"ecg_id": int(ds.ecg_id[ds.test][i]), "labels": labs, "subclasses": sub[i],
                                  "p_MI": float(p_full[i, MI])}
    # Grad-CAM example (time only) for an STTC case
    st_i = np.where((yt[:, STTC] == 1) & (p_full[:, STTC] >= th[STTC]))[0][0]
    cam = gradcam(model, torch.from_numpy(xt[st_i].T.copy()).to(dev)[None], STTC)[0]
    fig = plot_ecg(xt_raw[st_i], cam, title=f"1D Grad-CAM for STTC (time only, same map on every lead) | "
                   f"ecg_id {ds.ecg_id[ds.test][st_i]}, p(STTC)={p_full[st_i, STTC]:.2f}", cmap="Blues")
    fig.savefig(C.FIGS / "gradcam_sttc.png")
    plt.close(fig)
    # lead-share bar chart
    fig, ax = plt.subplots(figsize=(8, 3.4))
    xs = np.arange(12)
    ax.bar(xs - 0.2, [loc["mean_lead_share_IMI"][l] for l in C.LEADS], 0.4, color="#e63946", label=f"inferior MI (n={loc['n_IMI']})")
    ax.bar(xs + 0.2, [loc["mean_lead_share_AMI"][l] for l in C.LEADS], 0.4, color="#1d3557", label=f"anterior MI (n={loc['n_AMI']})")
    ax.axhline(1 / 12, color="grey", ls=":", lw=0.8)
    ax.set_xticks(xs, C.LEADS)
    ax.set(ylabel="share of |IG| for the MI output", title="Where does the model look for MI? (correctly detected test cases)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGS / "ig_lead_share.png")
    save_json(out, "explainability.json")


if __name__ == "__main__":
    main()
