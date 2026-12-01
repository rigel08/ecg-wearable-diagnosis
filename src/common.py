"""Shared helpers: loading runs, predictions, checkpoints; ensembling; plotting style."""
import json

import numpy as np
import torch

from . import config as C
from .data import lead_index
from .models import build
from .train import device, predict_logits


def run_name(model, leads="12", seed=0, tag=""):
    return f"{model}_L{leads}_s{seed}{tag}"


def runs():
    return {p.stem: json.loads(p.read_text()) for p in sorted((C.RESULTS / "runs").glob("*.json"))}


def seeds_for(model, leads="12", tag=""):
    return sorted(r["seed"] for n, r in runs().items()
                  if r["model"] == model and r["leads"] == leads and n == run_name(model, leads, r["seed"], tag))


def load_logits(name):
    d = np.load(C.PREDS / f"{name}.npz")
    return d["val_logits"], d["test_logits"]


def ensemble_logits(names):
    """Average logits over members (seeds and/or architectures)."""
    v, t = zip(*[load_logits(n) for n in names])
    return np.mean(v, 0), np.mean(t, 0)


def load_model(name, dev=None):
    ck = torch.load(C.CKPT / f"{name}.pt", map_location="cpu", weights_only=False)
    m = build(ck["model"], n_in=len(C.LEAD_SETS[ck["leads"]]))
    m.load_state_dict(ck["state"])
    return m.to(dev or device()).eval(), ck


def infer(names, x_raw, ds, leads_present=None, crop=C.CROP):
    """Ensemble logits for raw (mV) signals x_raw (N, T, 12).

    leads_present: if given, every other lead is set to 0 after normalisation (= flat line at the
    training mean): this is how a 12-lead model is asked to read a reduced-lead recording.
    Each model only receives the leads it was trained on.
    """
    xn = ds.norm(x_raw).astype(np.float32)
    if leads_present is not None:
        mask = np.zeros(12, dtype=np.float32)
        mask[lead_index(leads_present)] = 1
        xn = xn * mask
    out = []
    for n in names:
        m, ck = load_model(n)
        out.append(predict_logits(m, xn[:, :, lead_index(C.LEAD_SETS[ck["leads"]])], crop=crop))
        del m
    return np.mean(out, 0)


def save_json(obj, name):
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / name).write_text(json.dumps(obj, indent=2, default=float))


def load_json(name):
    return json.loads((C.RESULTS / name).read_text())


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.titlesize": 11, "axes.grid": True, "grid.alpha": 0.25})
    C.FIGS.mkdir(parents=True, exist_ok=True)
    return plt


CLASS_COLORS = {"NORM": "#2a9d8f", "MI": "#e63946", "STTC": "#f4a261", "CD": "#457b9d", "HYP": "#8d5fd3"}
