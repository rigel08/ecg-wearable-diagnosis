"""Data-integrity tests on the real PTB-XL cache (skipped if the data have not been downloaded)."""
import json

import numpy as np
import pytest

from src import config as C

CACHE = C.PROCESSED / "ptbxl100.npz"
pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="run `python -m src.data` first")


@pytest.fixture(scope="module")
def d():
    return np.load(CACHE)


def test_no_patient_in_two_splits(d):
    from src.data import patient_overlap, split_indices
    tr, va, te = split_indices(d["fold"])
    p = d["patient_id"]
    assert patient_overlap(p, tr, va) == set()
    assert patient_overlap(p, tr, te) == set()
    assert patient_overlap(p, va, te) == set()


def test_split_sizes_and_every_record_labelled(d):
    from src.data import split_indices
    tr, va, te = split_indices(d["fold"])
    assert len(tr) + len(va) + len(te) == len(d["y"]) == 21388
    assert (d["y"].sum(1) >= 1).all()
    assert d["X"].shape[1:] == (C.SIG_LEN, 12)


def test_cache_matches_raw_wfdb_record(d):
    import pandas as pd
    import wfdb
    meta = pd.read_csv(C.PROCESSED / "meta.csv", index_col=0)
    for j in (0, 5000, 21387):
        sig, _ = wfdb.rdsamp(str(C.PTBXL / meta.loc[d["ecg_id"][j], "filename_lr"]))
        assert np.allclose(sig, d["X"][j].astype(np.float64), atol=2e-3)   # float16 storage
        labs = json.loads(meta.loc[d["ecg_id"][j], "superclasses"])
        assert [C.CLASSES[k] for k in np.where(d["y"][j])[0]] == [c for c in C.CLASSES if c in labs]


def test_normaliser_uses_training_folds_only(d):
    from src.data import PTBXL
    ds = PTBXL()
    tr = ds.raw(ds.train[:3000])
    assert ds.mean.shape == (12,)
    # mean from all data including test should differ slightly from the train-only mean
    assert np.allclose(ds.mean, ds.raw(ds.train).mean((0, 1)), atol=1e-3)
    assert tr.dtype == np.float32
