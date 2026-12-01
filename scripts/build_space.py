"""Assemble space/ for Hugging Face Spaces: model code, two small checkpoints, a few examples.

    python scripts/build_space.py
Copies src/models.py and src/viz.py into space/ecg_lib/, exports the 12-lead and Lead-I
resnet1d_wang (seed 0) with their normaliser, temperature and validation thresholds, and
6 PTB-XL test records (CC BY 4.0) as examples. Does not deploy anything.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import metrics as M  # noqa: E402
from src.common import load_logits, load_json  # noqa: E402
from src.data import PTBXL  # noqa: E402

S = C.ROOT / "space"


def export(run, out_name):
    ck = torch.load(C.CKPT / f"{run}.pt", map_location="cpu", weights_only=False)
    zv, zt = load_logits(run)
    d = np.load(C.PROCESSED / "ptbxl100.npz")
    from src.data import split_indices
    _, va, te = split_indices(d["fold"])
    T = M.fit_temperature(d["y"][va], zv)
    th = M.youden_thresholds(d["y"][va], M.sigmoid(zv / T))
    auc = M.macro_auc(d["y"][te], M.sigmoid(zt))
    lead_names = C.LEAD_SETS[ck["leads"]]
    torch.save({"state": ck["state"], "model": ck["model"], "lead_names": lead_names,
                "mean": ck["mean"], "std": ck["std"], "temperature": T}, S / "models" / f"{out_name}.pt")
    return th.tolist(), auc


def main():
    (S / "ecg_lib").mkdir(parents=True, exist_ok=True)
    (S / "models").mkdir(exist_ok=True)
    (S / "examples").mkdir(exist_ok=True)
    for f in ("models.py", "viz.py"):
        shutil.copy(C.ROOT / "src" / f, S / "ecg_lib" / f)
    (S / "ecg_lib" / "__init__.py").write_text("")
    meta = {}
    for L in ("12", "2", "1-leadI"):
        th, auc = export(f"resnet1d_wang_L{L}_s0", f"model_{L}")
        meta[L] = {"thresholds": th, "auc": auc}
    (S / "models" / "meta.json").write_text(json.dumps(meta, indent=1))
    ds = PTBXL()
    meta = pd.read_csv(C.PROCESSED / "meta.csv", index_col=0)
    te = ds.test
    picks = {}
    for c in C.CLASSES:   # first test record whose only superclass is c
        k = C.CLASSES.index(c)
        i = next(i for i in te if ds.y[i, k] == 1 and ds.y[i].sum() == 1)
        picks[f"{c.lower()}_ecg{ds.ecg_id[i]}"] = i
    i = next(i for i in te if ds.y[i, 1] == 1 and ds.y[i, 3] == 1)
    picks[f"mi+cd_ecg{ds.ecg_id[i]}"] = i
    for name, i in picks.items():
        labs = "+".join(c for k, c in enumerate(C.CLASSES) if ds.y[i, k])
        np.savez_compressed(S / "examples" / f"{name}.npz", x=ds.raw([i])[0].astype(np.float16), labels=labs,
                            report=str(meta.loc[ds.ecg_id[i], "report"]))
    print("space built:", sorted(p.name for p in S.rglob("*") if p.is_file()))


if __name__ == "__main__":
    main()
