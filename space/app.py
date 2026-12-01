"""Gradio demo: 12-lead ECG -> 5 diagnostic superclasses, with saliency, and a smartwatch (Lead I) mode.

Not a medical device. Research demo trained on PTB-XL (Wagner et al. 2020, CC BY 4.0).
Run locally:  python app.py        (Hugging Face Spaces runs the same file)
"""
import json
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ecg_lib.models import build  # noqa: E402
from ecg_lib.viz import LEADS, plot_ecg  # noqa: E402

HERE = Path(__file__).parent
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
NAMES = {"NORM": "Normal ECG", "MI": "Myocardial infarction", "STTC": "ST/T change",
         "CD": "Conduction disturbance", "HYP": "Hypertrophy"}
FS, T = 100, 1000
META = json.loads((HERE / "models" / "meta.json").read_text())


def load(name):
    ck = torch.load(HERE / "models" / f"{name}.pt", map_location="cpu", weights_only=False)
    m = build(ck["model"], n_in=len(ck["lead_names"]))
    m.load_state_dict(ck["state"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


MODES = {"12 leads (hospital)": "12", "2 leads: I + II (patch / 2-electrode device)": "2",
         "1 lead: Lead I (smartwatch)": "1-leadI"}
MODELS = {k: load(f"model_{k}") for k in MODES.values()}


def read_wfdb(files):
    """Accept a .hea plus its .dat/.mat. Resample to 100 Hz, take 10 s, reorder leads."""
    import wfdb
    from scipy.signal import resample_poly
    tmp = Path(tempfile.mkdtemp())
    hea = None
    for f in files:
        p = Path(f if isinstance(f, str) else f.name)
        (tmp / p.name).write_bytes(p.read_bytes())
        if p.suffix == ".hea":
            hea = tmp / p.name
    if hea is None:
        raise gr.Error("Please upload the .hea header together with its signal file (.dat or .mat).")
    rec = wfdb.rdrecord(str(hea.with_suffix("")))
    sig, names, fs = rec.p_signal, [n.upper() for n in rec.sig_name], rec.fs
    want = [l.upper() for l in LEADS]
    missing = [l for l in want if l not in names]
    if missing:
        raise gr.Error(f"Record lacks leads {missing}; need standard 12 leads named I, II, III, aVR, aVL, aVF, V1-V6.")
    sig = sig[:, [names.index(l) for l in want]]
    if fs != FS:
        from fractions import Fraction
        fr = Fraction(FS, int(fs)).limit_denominator(100)
        sig = resample_poly(sig, fr.numerator, fr.denominator, axis=0)
    sig = np.nan_to_num(sig[:T])
    if len(sig) < T:
        sig = np.pad(sig, ((0, T - len(sig)), (0, 0)))
    return sig.astype(np.float32)


def predict(x_raw, key):
    """x_raw (1000, 12) in mV. Returns probabilities and integrated-gradient saliency (1000, n_leads)."""
    m, ck = MODELS[key]
    idx = [LEADS.index(l) for l in ck["lead_names"]]
    x = (x_raw - ck["mean"]) / ck["std"]
    x = torch.from_numpy(x[:, idx].T.copy())
    # 7 overlapping 2.5 s windows, logits averaged (same protocol as the evaluation)
    wins = torch.stack([x[:, s:s + 250] for s in range(0, 751, 125)])
    with torch.no_grad():
        z = m(wins).mean(0) / ck["temperature"]
    p = torch.sigmoid(z).numpy()
    k = int(np.argmax(p))                                        # explain the most probable class
    alphas = torch.linspace(0, 1, 24)[:, None, None]
    xs = (alphas * x[None]).requires_grad_(True)
    g = torch.autograd.grad(m(xs)[:, k].sum(), xs)[0].mean(0)
    sal = np.abs((x * g).numpy()).T
    return p, k, sal, idx


def run(example, files, mode):
    key = MODES[mode]
    if files:
        x, label = read_wfdb(files), "uploaded record"
    elif example:
        e = np.load(HERE / "examples" / f"{example}.npz")
        x, label = e["x"].astype(np.float32), f"PTB-XL test record, cardiologist labels: {e['labels']}"
    else:
        raise gr.Error("Choose an example or upload a WFDB record.")
    p, k, sal, idx = predict(x, key)
    th = META[key]["thresholds"]
    title = (f"{mode} | {label}\n"
             f"red = integrated-gradients attribution for {CLASSES[k]}")
    fig = plot_ecg(x[:, idx], sal, title=title, leads=[LEADS[i] for i in idx])

    probs = {f"{c} - {NAMES[c]}": float(p[i]) for i, c in enumerate(CLASSES)}
    flagged = [c for i, c in enumerate(CLASSES) if p[i] >= th[i]]
    note = (f"**Flagged at validation-chosen thresholds:** {', '.join(flagged) or 'none'}  \n"
            f"Model: network trained on exactly these leads; test macro AUROC "
            f"{META[key]['auc']:.3f} on PTB-XL fold 10.  \n"
            "_Research demo, not a medical device. Do not use for diagnosis._")
    plt.close("all")
    return fig, probs, note


examples = sorted(p.stem for p in (HERE / "examples").glob("*.npz"))
with gr.Blocks(title="ECG: from 12 leads to a smartwatch") as demo:
    gr.Markdown("# 12-lead ECG diagnosis, and what survives on a smartwatch\n"
                "Five PTB-XL superclasses: normal, myocardial infarction, ST/T change, conduction disturbance, "
                "hypertrophy. Switch the **lead setting** to see the same record read the way a patch (I + II) or a "
                "smartwatch (Lead I) would record it.")
    with gr.Row():
        with gr.Column(scale=1):
            ex = gr.Dropdown(examples, value=next((e for e in examples if e.startswith("mi_")), examples[0]), label="Example (PTB-XL test set)")
            up = gr.File(file_count="multiple", label="...or upload WFDB (.hea + .dat/.mat)")
            wear = gr.Radio(list(MODES), value=list(MODES)[0], label="Lead setting")
            btn = gr.Button("Analyse", variant="primary")
            probs = gr.Label(num_top_classes=5, label="Probabilities (temperature-scaled)")
            note = gr.Markdown()
        with gr.Column(scale=3):
            plot = gr.Plot(label="ECG with attribution overlay")
    btn.click(run, [ex, up, wear], [plot, probs, note])
    wear.change(run, [ex, up, wear], [plot, probs, note])
    demo.load(run, [ex, up, wear], [plot, probs, note])   # show the first example on open

if __name__ == "__main__":
    demo.launch()
