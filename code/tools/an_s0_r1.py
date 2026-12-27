"""S0 after equalization (exploratory).

The registered S0 describes the delivered file, so it runs under R0 only. Here its 16 signal descriptors are measured on the
R1+lp7 window (extract_nuisance.py --regime r1+lp7), without the format descriptors. The same LightGBM head is trained on each
training pair and scored on every test pair (AUROC on the full test partitions).
Output: s0_r1_cells.csv, s0_r1_single.csv (AUROC of each descriptor alone on the training windows).
Usage: python an_s0_r1.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import FAKES, FEAT, NUIS_DROP, OUT, PAIRS, REALS, head, open_test, sample


def load():
    d = sample()
    t = pd.read_csv(FEAT / "nuisance_r1_lp7.csv").drop_duplicates("id").set_index("id")
    cols = [c for c in t.columns if c not in NUIS_DROP]
    return d, cols, t[cols].reindex(d.id).to_numpy(np.float32), d.y.to_numpy()


def single():
    """Training rows only, so it runs without opening the test partitions."""
    d, cols, x, y = load()
    tr = ((d.partition == "train") & d.source.isin(FAKES + REALS)).to_numpy()
    rows = []
    for j, c in enumerate(cols):
        v = x[tr, j]
        ok = ~np.isnan(v)
        a = roc_auc_score(y[tr][ok], v[ok])
        rows.append(dict(descriptor=c, auroc=max(a, 1 - a)))
    pd.DataFrame(rows).sort_values("auroc", ascending=False).to_csv(OUT / "s0_r1_single.csv", index=False)


def main():
    open_test("an_s0_r1.py")
    d, _, x, y = load()
    rows = []
    for fi, ri in PAIRS:
        m = ((d.partition == "train") & d.source.isin([fi, ri])).to_numpy()
        h = head("S0").fit(x[m], y[m])
        for fk, rl in PAIRS:
            k = ((d.partition == "test") & d.source.isin([fk, rl])).to_numpy()
            shift = {(True, True): "in", (False, True): "gen", (True, False): "real", (False, False): "joint"}[(fi == fk, ri == rl)]
            rows.append(dict(train=f"{fi}|{ri}", test=f"{fk}|{rl}", shift=shift,
                             auroc=roc_auc_score(y[k], h.decision_function(x[k]))))
        print(fi, ri, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "s0_r1_cells.csv", index=False)
    single()
    print(r.groupby("shift").auroc.agg(["mean", "min", "max"]).round(3).to_string())
    print(r[r["shift"] == "in"][["train", "auroc"]].round(3).to_string())


if __name__ == "__main__":
    main()
