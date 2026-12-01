"""Train one model and save its validation and test predictions.

    python -m src.train --model resnet1d_wang --seed 0 --leads 12
    python -m src.train --model resnet1d_wang --seed 0 --leads 1-leadI      # dedicated reduced-lead model

Protocol (as in the PTB-XL benchmark): random 2.5 s crops for training; at test time the model
reads 7 overlapping 2.5 s windows of each 10 s record and the window probabilities are averaged.
The checkpoint kept is the epoch with the best *validation* macro AUROC.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from . import config as C
from .data import PTBXL, lead_index
from .models import build, n_params


REDUCED_MASKS = np.array([[1.0 if l in C.LEAD_SETS[k] else 0.0 for l in C.LEADS]
                          for k in ["6-limb", "3", "2", "1-leadI", "1-leadII"]], dtype=np.float32)


def device():
    import os
    if os.environ.get("ECG_DEVICE"):
        return torch.device(os.environ["ECG_DEVICE"])
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


def windows(x, crop=C.CROP, stride=C.EVAL_STRIDE):
    """(N, T, L) -> (N, W, crop, L) overlapping windows covering the whole record."""
    starts = list(range(0, x.shape[1] - crop + 1, stride))
    return np.stack([x[:, s:s + crop] for s in starts], axis=1)


@torch.no_grad()
def predict_logits(model, x, dev=None, bs=256, crop=C.CROP):
    """x: normalised (N, T, L) numpy -> (N, n_classes) logits averaged over the 7 windows.

    We average window *logits* (not probabilities), so a single temperature can later rescale
    the record-level output exactly. crop=None reads the full 10 s record in one pass."""
    dev = dev or device()
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        w = windows(x[i:i + bs], crop) if crop else x[i:i + bs][:, None]
        n, nw = w.shape[:2]
        t = torch.from_numpy(np.ascontiguousarray(w.reshape(n * nw, *w.shape[2:]).transpose(0, 2, 1))).to(dev)
        out.append(model(t).float().cpu().numpy().reshape(n, nw, -1).mean(1))
    return np.concatenate(out)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def macro_auc(y, p):
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def train(model_name, seed, leads="12", epochs=C.EPOCHS, tag="", lead_dropout=0.0, ds=None, log=print):
    set_seed(seed)
    dev = device()
    ds = ds or PTBXL()
    li = lead_index(C.LEAD_SETS[leads])
    xtr, ytr = ds.normed(ds.train, li).astype(np.float16), ds.y[ds.train]   # normalised; fp16 halves RAM
    xva = ds.normed(ds.val, li)
    model = build(model_name, n_in=len(li)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    steps = epochs * int(np.ceil(len(xtr) / C.BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=C.LR, total_steps=steps)
    rng = np.random.default_rng(seed)
    name = f"{model_name}_L{leads}_s{seed}{tag}"
    best, hist = -1, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(xtr))
        tot = 0.0
        for b in range(0, len(perm), C.BATCH):
            ix = perm[b:b + C.BATCH]
            st = rng.integers(0, C.SIG_LEN - C.CROP + 1, size=len(ix))
            xb = np.stack([xtr[i, s:s + C.CROP] for i, s in zip(ix, st)]).astype(np.float32)
            if lead_dropout > 0:   # structured lead dropout: with prob p, a sample keeps only
                masks = REDUCED_MASKS   # one of the reduced lead sets (6-limb, 3, 2, Lead I)
                pick = rng.integers(0, len(masks), len(ix))
                use = rng.random(len(ix)) < lead_dropout
                xb = np.where(use[:, None, None], xb * masks[pick][:, None, :], xb)
            xb = torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 2, 1))).to(dev)
            yb = torch.from_numpy(ytr[ix]).to(dev)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(ix)
        zv = predict_logits(model, xva, dev)
        auc = macro_auc(ds.y[ds.val], sigmoid(zv))
        hist.append({"epoch": ep + 1, "train_loss": tot / len(xtr), "val_macro_auc": auc,
                     "sec": round(time.time() - t0, 1)})
        log(f"{name} ep {ep + 1:02d} loss {tot / len(xtr):.4f} val AUC {auc:.4f} ({time.time() - t0:.0f}s)")
        if auc > best:
            best = auc
            C.CKPT.mkdir(exist_ok=True)
            torch.save({"state": model.state_dict(), "model": model_name, "leads": leads,
                        "mean": ds.mean, "std": ds.std, "epoch": ep + 1}, C.CKPT / f"{name}.pt")
    ck = torch.load(C.CKPT / f"{name}.pt", weights_only=False)
    model.load_state_dict(ck["state"])
    zv, zt = predict_logits(model, xva, dev), predict_logits(model, ds.normed(ds.test, li), dev)
    C.PREDS.mkdir(parents=True, exist_ok=True)
    np.savez(C.PREDS / f"{name}.npz", val_logits=zv, test_logits=zt)
    summary = {"name": name, "model": model_name, "seed": seed, "leads": leads, "params": n_params(model),
               "best_epoch": ck["epoch"], "val_macro_auc": macro_auc(ds.y[ds.val], sigmoid(zv)),
               "test_macro_auc": macro_auc(ds.y[ds.test], sigmoid(zt)), "minutes": (time.time() - t0) / 60,
               "lead_dropout": lead_dropout, "history": hist}
    (C.RESULTS / "runs").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "runs" / f"{name}.json").write_text(json.dumps(summary, indent=1))
    log(f"DONE {name}: best ep {ck['epoch']} val {summary['val_macro_auc']:.4f} "
        f"test {summary['test_macro_auc']:.4f} {summary['minutes']:.1f} min")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", default=["resnet1d_wang"])
    ap.add_argument("--seed", nargs="+", type=int, default=[0])
    ap.add_argument("--leads", nargs="+", default=["12"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--lead_dropout", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip_done", action="store_true")
    a = ap.parse_args()
    ds = PTBXL()
    for m in a.model:
        for L in a.leads:
            for s in a.seed:
                if a.skip_done and (C.RESULTS / "runs" / f"{m}_L{L}_s{s}{a.tag}.json").exists():
                    print("skip", m, L, s)
                    continue
                train(m, s, L, a.epochs, a.tag, a.lead_dropout, ds)
