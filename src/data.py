"""PTB-XL loading: labels, splits, signal cache, normalisation.

Run `python -m src.data` once to build data/processed/ptbxl100.npz (about 0.5 GB, float16).
"""
import ast
import json

import numpy as np
import pandas as pd

from . import config as C


def load_scp_map():
    """scp code -> diagnostic superclass, for diagnostic statements only."""
    scp = pd.read_csv(C.PTBXL / "scp_statements.csv", index_col=0)
    scp = scp[scp.diagnostic == 1]
    return scp.diagnostic_class.to_dict(), scp.diagnostic_subclass.to_dict()


def superclasses(codes: dict, code2class: dict) -> list:
    """Map one record's scp_codes dict to its set of superclasses.

    Follows the benchmark (Strodthoff et al. 2021): every diagnostic statement counts,
    whatever its likelihood value. Non-diagnostic statements (form, rhythm) are ignored.
    """
    return sorted({code2class[c] for c in codes if c in code2class})


def load_metadata():
    db = pd.read_csv(C.PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)
    code2class, code2sub = load_scp_map()
    db["superclasses"] = db.scp_codes.apply(lambda d: superclasses(d, code2class))
    db["subclasses"] = db.scp_codes.apply(lambda d: sorted({code2sub[c] for c in d if c in code2sub}))
    return db


def label_matrix(lists, classes=C.CLASSES):
    y = np.zeros((len(lists), len(classes)), dtype=np.float32)
    idx = {c: i for i, c in enumerate(classes)}
    for r, labs in enumerate(lists):
        for l in labs:
            if l in idx:
                y[r, idx[l]] = 1
    return y


def split_indices(folds):
    folds = np.asarray(folds)
    return (np.where(np.isin(folds, C.TRAIN_FOLDS))[0],
            np.where(folds == C.VAL_FOLD)[0],
            np.where(folds == C.TEST_FOLD)[0])


def patient_overlap(patients, a, b):
    """Patients that appear in both index sets a and b (should be empty)."""
    return set(np.asarray(patients)[a]) & set(np.asarray(patients)[b])


def age_band(age):
    """PTB-XL replaces ages above 89 by 300 for anonymity; those go in the oldest band."""
    for lo, hi in C.AGE_BANDS:
        if lo <= age < hi:
            return f"{lo}-{hi - 1}" if hi < 200 else f"{lo}+"
    return f"{C.AGE_BANDS[-1][0]}+" if age >= 200 else "unknown"


def build_cache():
    import wfdb
    from tqdm import tqdm
    db = load_metadata()
    n_all = len(db)
    db = db[db.superclasses.apply(len) > 0]          # drop records with no diagnostic superclass
    X = np.zeros((len(db), C.SIG_LEN, 12), dtype=np.float16)
    bad = []
    for i, fn in enumerate(tqdm(db.filename_lr, mininterval=10)):
        try:
            sig, meta = wfdb.rdsamp(str(C.PTBXL / fn))
            assert sig.shape == (C.SIG_LEN, 12)
            X[i] = sig
        except Exception as e:  # noqa: BLE001
            bad.append((fn, repr(e)))
    if bad:
        raise RuntimeError(f"{len(bad)} unreadable records, e.g. {bad[:3]} - rerun the download script")
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez(C.PROCESSED / "ptbxl100.npz", X=X,
             y=label_matrix(db.superclasses), ecg_id=db.index.values,
             patient_id=db.patient_id.values.astype(np.int64), fold=db.strat_fold.values,
             age=db.age.fillna(-1).values, sex=db.sex.values)
    db[["patient_id", "age", "sex", "strat_fold", "superclasses", "subclasses",
        "filename_lr", "report"]].assign(
        superclasses=lambda d: d.superclasses.apply(json.dumps),
        subclasses=lambda d: d.subclasses.apply(json.dumps)).to_csv(C.PROCESSED / "meta.csv")
    stats = {"records_total": int(n_all), "records_with_superclass": int(len(db)),
             "dropped_no_superclass": int(n_all - len(db))}
    tr, va, te = split_indices(db.strat_fold.values)
    p = db.patient_id.values
    stats.update(n_train=len(tr), n_val=len(va), n_test=len(te),
                 patients_train=len(set(p[tr])), patients_val=len(set(p[va])), patients_test=len(set(p[te])),
                 overlap_train_val=len(patient_overlap(p, tr, va)),
                 overlap_train_test=len(patient_overlap(p, tr, te)),
                 overlap_val_test=len(patient_overlap(p, va, te)))
    y = label_matrix(db.superclasses)
    for name, ix in [("train", tr), ("val", va), ("test", te)]:
        stats[f"prevalence_{name}"] = {c: int(y[ix, k].sum()) for k, c in enumerate(C.CLASSES)}
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


class PTBXL:
    """In-memory dataset: float32 signals (N, 1000, 12), labels, metadata, train-set normaliser."""

    def __init__(self, path=None):
        d = np.load(path or C.PROCESSED / "ptbxl100.npz")
        self.X16 = d["X"]                            # mV, float16 on purpose: 0.5 GB instead of 1 GB
        self.y = d["y"]
        self.ecg_id, self.patient_id, self.fold = d["ecg_id"], d["patient_id"], d["fold"]
        self.age, self.sex = d["age"], d["sex"]
        self.train, self.val, self.test = split_indices(self.fold)
        s, ss, n = np.zeros(12), np.zeros(12), 0
        for i in range(0, len(self.train), 2000):            # chunked: never a float32 copy of all
            tr = self.X16[self.train[i:i + 2000]].astype(np.float64)
            s += tr.sum((0, 1)); ss += (tr ** 2).sum((0, 1)); n += tr.shape[0] * tr.shape[1]
        self.mean = (s / n).astype(np.float32)                 # per lead, training folds only
        self.std = np.sqrt(ss / n - (s / n) ** 2).astype(np.float32)

    @property
    def X(self):
        """Raw signals as float32 (N, 1000, 12); index first (ds.X16[idx]) when memory matters."""
        return self.X16.astype(np.float32)

    def raw(self, idx):
        return self.X16[idx].astype(np.float32)

    def normed(self, idx, lead_idx=None):
        x = self.norm(self.raw(idx))
        return x if lead_idx is None else np.ascontiguousarray(x[:, :, lead_idx])

    def norm(self, x):
        return (x - self.mean) / self.std


def lead_index(names):
    return [C.LEADS.index(n) for n in names]


if __name__ == "__main__":
    build_cache()
