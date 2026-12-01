"""External validation on the Georgia 12-lead ECG set (PhysioNet/CinC Challenge 2021, Emory, USA).

Georgia labels are SNOMED-CT codes, not PTB-XL SCP codes, so they are mapped to the five
superclasses by hand (table below, following the PTB-XL statement -> superclass assignment).
Georgia has only 7 records coded "myocardial infarction", so MI cannot be evaluated externally.
Records with none of the mapped labels are dropped, as PTB-XL drops records with no superclass.
Signals: 500 Hz -> 100 Hz with a polyphase anti-aliasing filter; first 10 s; shorter records padded.
Nothing is re-fitted: same normaliser, thresholds and temperature as on PTB-XL.
"""
import re

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from . import config as C
from . import metrics as M
from .common import ensemble_logits, infer, run_name, save_json, seeds_for, style
from .data import PTBXL, label_matrix
from .evaluate import main_members

SNOMED_TO_SUPERCLASS = {
    # STTC
    "164934002": "STTC",  # T wave abnormal
    "428750005": "STTC",  # nonspecific ST-T abnormality
    "111975006": "STTC",  # prolonged QT
    "164930006": "STTC",  # ST interval abnormal
    "425623009": "STTC",  # lateral ischaemia
    "425419005": "STTC",  # inferior ischaemia
    "426434006": "STTC",  # anterior ischaemia
    "413444003": "STTC",  # acute myocardial ischaemia
    "59931005": "STTC",   # T wave inversion
    "164931005": "STTC",  # ST elevation
    "429622005": "STTC",  # ST depression
    "55930002": "STTC",   # ST changes
    # CD
    "270492004": "CD",    # 1st degree AV block
    "59118001": "CD",     # RBBB
    "713427006": "CD",    # complete RBBB
    "713426002": "CD",    # incomplete RBBB
    "164909002": "CD",    # LBBB
    "251120003": "CD",    # incomplete LBBB
    "6374002": "CD",      # bundle branch block
    "698252002": "CD",    # nonspecific intraventricular conduction disorder
    "445118002": "CD",    # left anterior fascicular block
    "445211001": "CD",    # left posterior fascicular block
    "233917008": "CD",    # AV block
    "195042002": "CD",    # 2nd degree AV block
    "27885002": "CD",     # complete heart block
    "74390002": "CD",     # WPW
    # HYP
    "164873001": "HYP",   # LVH
    "89792004": "HYP",    # RVH
    "266249003": "HYP",   # ventricular hypertrophy
    "67741000119109": "HYP",  # left atrial enlargement
    "253352002": "HYP",   # left atrial abnormality
    "253339007": "HYP",   # right atrial abnormality
    "195126007": "HYP",   # atrial hypertrophy
    # MI (too rare in Georgia to evaluate, kept for completeness)
    "164865005": "MI",
}
SINUS_ONLY = {"426783006", "426177001", "427084000", "427393009"}   # sinus rhythm / brady / tachy / arrhythmia


def parse_header(path):
    txt = path.read_text()
    dx = re.search(r"# Dx: (.*)", txt).group(1).strip().split(",")
    first = txt.splitlines()[0].split()
    age = re.search(r"# Age: (.*)", txt).group(1).strip()
    sex = re.search(r"# Sex: (.*)", txt).group(1).strip()
    leads = [l.split()[-1] for l in txt.splitlines()[1:13]]
    gains = [float(l.split()[2].split("(")[0].split("/")[0]) for l in txt.splitlines()[1:13]]
    return {"fs": int(first[2]), "n": int(first[3]), "dx": dx, "age": age, "sex": sex, "leads": leads, "gains": gains}


def map_labels(dx):
    labs = {SNOMED_TO_SUPERCLASS[d] for d in dx if d in SNOMED_TO_SUPERCLASS}
    if not labs and set(dx) <= SINUS_ONLY and dx:
        labs = {"NORM"}
    return sorted(labs)


def load_georgia():
    cache = C.PROCESSED / "georgia100.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], d["ids"]
    X, Y, ids, skipped = [], [], [], {"no_mapped_label": 0, "bad_format": 0}
    for hea in sorted(C.GEORGIA.glob("g*/*.hea")):
        mat = hea.with_suffix(".mat")
        if not mat.exists():
            continue
        h = parse_header(hea)
        labs = map_labels(h["dx"])
        if not labs:
            skipped["no_mapped_label"] += 1
            continue
        if h["leads"] != C.LEADS or h["fs"] != 500:
            skipped["bad_format"] += 1
            continue
        sig = loadmat(mat)["val"].astype(np.float64) / np.array(h["gains"])[:, None]   # (12, n) mV
        sig = resample_poly(sig, 1, 5, axis=1)[:, :C.SIG_LEN]
        if sig.shape[1] < C.SIG_LEN:
            sig = np.pad(sig, ((0, 0), (0, C.SIG_LEN - sig.shape[1])))
        X.append(sig.T.astype(np.float16))
        Y.append(labs)
        ids.append(hea.stem)
    X, y = np.stack(X), label_matrix(Y)
    np.savez(cache, X=X, y=y, ids=np.array(ids), skipped=np.array([skipped]))
    print("Georgia loaded", X.shape, skipped)
    return X, y, np.array(ids)


def main():
    ds = PTBXL()
    X, y, ids = load_georgia()
    X = X.astype(np.float32)
    out = {"n_records": int(len(y)), "prevalence": {c: int(y[:, k].sum()) for k, c in enumerate(C.CLASSES)},
           "note": "MI not evaluable (too few cases); macro AUROC over NORM, STTC, CD, HYP"}
    ks = [C.CLASSES.index(c) for c in ("NORM", "STTC", "CD", "HYP")]
    yv = ds.y[ds.val]
    models = {"main_12lead": main_members(),
              "resnet_12lead": [run_name("resnet1d_wang", "12", s) for s in seeds_for("resnet1d_wang", "12")],
              "resnet_leadI_dedicated": [run_name("resnet1d_wang", "1-leadI", s) for s in seeds_for("resnet1d_wang", "1-leadI")]}
    for key, members in models.items():
        if not members:
            continue
        z = infer(members, X, ds)
        zv, _ = ensemble_logits(members)
        th = M.youden_thresholds(yv, M.sigmoid(zv))
        r = M.auc_with_ci(y[:, ks], M.sigmoid(z[:, ks]))
        r["per_class"] = {C.CLASSES[k]: r["per_class"][c] for c, k in zip(C.CLASSES, ks)}
        s, sp = M.sens_spec(y[:, ks], M.sigmoid(z[:, ks]), th[ks])
        r["sens_spec_at_ptbxl_thresholds"] = {C.CLASSES[k]: [float(a), float(b)] for k, a, b in zip(ks, s, sp)}
        # same four classes on PTB-XL test, for a like-for-like internal number
        _, zt = ensemble_logits(members)
        r["ptbxl_test_same4_macro"] = M.macro_auc(ds.y[ds.test][:, ks], M.sigmoid(zt[:, ks]))
        out[key] = r
        print(key, round(r["macro"], 4), r["macro_ci"], "internal same-4:", round(r["ptbxl_test_same4_macro"], 4))
    save_json(out, "external_georgia.json")
    plt = style()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    keys = [k for k in models if k in out]
    w = 0.8 / (2 * len(keys))
    cols = {"NORM": 0, "STTC": 1, "CD": 2, "HYP": 3}
    for j, k in enumerate(keys):
        _, zt = ensemble_logits(models[k])
        internal = M.auc_with_ci(ds.y[ds.test][:, ks], M.sigmoid(zt[:, ks]), n_boot=200)
        xs = np.arange(4) + (2 * j) * w - 0.4 + w / 2
        ax.bar(xs, [internal["per_class"][c]["auc"] for c in C.CLASSES[:4]], w, color="#bbbbbb",
               edgecolor="k", lw=0.3, label="PTB-XL test" if j == 0 else None)
        ext = [out[k]["per_class"][c]["auc"] for c in cols]
        lo = [out[k]["per_class"][c]["auc"] - out[k]["per_class"][c]["ci"][0] for c in cols]
        hi = [out[k]["per_class"][c]["ci"][1] - out[k]["per_class"][c]["auc"] for c in cols]
        ax.bar(xs + w, ext, w, yerr=[lo, hi], capsize=2, label=f"Georgia: {k}", alpha=0.85)
    ax.set_xticks(np.arange(4), list(cols))
    ax.set_ylim(0.5, 1)
    ax.set(ylabel="AUROC", title=f"External validation, Georgia (n={len(y)}), no re-fitting")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(C.FIGS / "external_georgia.png")


if __name__ == "__main__":
    main()
