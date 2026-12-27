"""False-positive rate on human corpora that were never used in training or calibration (exploratory).

RWC Music Database (five subsets), IRMAS testing excerpts (one of at least 10 s per song) and MUSDB18-HQ mixtures (one per
artist). Detectors: the pooled R1+lp7 detectors of S1, S5, S6, S8 and S9 and the SpecTTTra variants, each with its threshold at
5% FPR on the calibration human clips of FMA and MTG-Jamendo. The clean human test probes are scored for reference.
Intervals: 2,000 replicates that resample lineage groups within the corpus (pieces for RWC), seed 20261216.
Output: extra_list.csv (list), extra_corpora.csv (analyse).
Usage: python an_extra_corpora.py list | analyse
"""
import sys

import joblib
import numpy as np
import pandas as pd

from an_common import AURIS_DROP, FEAT, OUT, REALS, SSL, inputs, layers, open_test, sample
from an_e12 import threshold

B, SEED = 2000, 20261216
INDEX = OUT / "extra_index.csv"
LIST = OUT / "extra_list.csv"


def make_list():
    d = pd.read_csv(INDEX)
    d = d[d.error.isna() & (d.stored_s >= 10)].copy()
    d["subset"] = np.where(d.corpus == "rwc", d.member.str.extract(r"RWC_([A-Z])", expand=False), "")
    # one item per lineage group: the longest stored window, ties broken by id
    d = d.sort_values(["group", "stored_s", "id"], ascending=[True, False, True]).drop_duplicates("group")
    d[["id", "canon_path", "corpus", "subset", "group"]].sort_values("id").to_csv(LIST, index=False)
    print(d.groupby("corpus").size().to_string())


def boot(hit, groups):
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(groups)
    by = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(by), len(by))
        out[b] = np.concatenate([hit[by[k]] for k in pick]).mean()
    return np.quantile(out, [0.025, 0.975])


def ssl_rows(system, name, ids):
    e = np.load(FEAT / f"{name}.npy", mmap_mode="r")
    idx = pd.read_csv(FEAT / f"{name}_index.csv").id
    pos = pd.Series(np.arange(len(idx)), index=idx).reindex(ids).to_numpy()
    return np.asarray(e[pos.astype(int), 0 if system == "S9" else layers()[system], :], dtype=np.float32)


def scores(system, ids, extra):
    if system.startswith("SpecTTTra"):
        v = ["alpha", "beta", "gamma"].index(system.split("-")[1])
        name = "extra_spectttra_r1_lp7" if extra else "e12_spectttra_r1_lp7"
        s = pd.Series(np.load(FEAT / f"{name}.npy")[:, v], index=pd.read_csv(FEAT / f"{name}_index.csv").id)
        return s.reindex(ids).to_numpy()
    h = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
    if not extra:
        return h.decision_function(inputs(system, "r1_lp7", ids))
    if system == "S1":
        t = pd.read_csv(FEAT / "extra_auris47_r1_lp7.csv").drop_duplicates("id").set_index("id")
        x = t[[c for c in t.columns if c not in AURIS_DROP]].reindex(ids).to_numpy(np.float32)
        return h.decision_function(x)
    return h.decision_function(ssl_rows(system, f"extra_{SSL[system]}_r1_lp7", ids))


def spectttra_threshold(v):
    d = sample()
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)].id
    return np.quantile(scores(f"SpecTTTra-{v}", cal, extra=False), 0.95)


def analyse():
    open_test("an_extra_corpora.py")
    lst = pd.read_csv(LIST)
    # RWC stores the movements of some pieces as separate files (RWC_C023A to E): 328 files, 315 pieces
    lst["group"] = lst.group.str.replace(r"^(rwc:RWC_[A-Z]\d+)[A-Z]$", r"\1", regex=True)
    assert lst[lst.corpus == "rwc"].group.nunique() == 315
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"]
    systems = ["S1", "S5", "S6", "S8", "S9", "SpecTTTra-alpha", "SpecTTTra-beta", "SpecTTTra-gamma"]
    rows = []
    for system in systems:
        t = spectttra_threshold(system.split("-")[1]) if system.startswith("SpecTTTra") else threshold(system, "r1_lp7")
        sets = [(f"E12 {src}", g.id, g.group, False) for src, g in th.groupby("source")]
        sets += [(c, g.id, g.group, True) for c, g in lst.groupby("corpus")]
        sets += [(f"rwc {s}", g.id, g.group, True) for s, g in lst[lst.corpus == "rwc"].groupby("subset")]
        for name, ids, groups, extra in sets:
            s = scores(system, ids, extra)
            hit = (s > t).astype(np.float64)
            lo, hi = boot(hit, groups.to_numpy())
            rows.append(dict(system=system, corpus=name, n=len(ids), fpr=hit.mean(), fpr_lo=lo, fpr_hi=hi))
        print(system, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "extra_corpora.csv", index=False)
    print(r.pivot_table(index="corpus", columns="system", values="fpr").round(3).to_string())


if __name__ == "__main__":
    {"list": make_list, "analyse": analyse}[sys.argv[1]]()
