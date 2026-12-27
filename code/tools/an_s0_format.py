"""S0 on one descriptor group alone, R0 (exploratory).

Groups: file format (sampling rate, channels, mean bit rate), stored 30-s excerpt (bandwidth, roll-off, loudness, clipping) and
the 16 signal descriptors of the 10-s window. The LightGBM head of S0 is trained on each group and each training pair and
scored on every test pair (AUROC on the full test partitions).
Output: s0_groups_cells.csv.
Usage: python an_s0_format.py
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import FEAT, NUIS_DROP, OUT, PAIRS, head, open_test, sample

FORMAT = ["src_sr", "src_channels", "src_avg_kbps"]
STORED = ["bw60_hz", "rolloff99_hz", "lufs", "clipped"]


def run(job):
    group, fi, ri = job
    d = sample()
    t = pd.read_csv(FEAT / "nuisance_r0.csv").drop_duplicates("id").set_index("id")
    window = [c for c in t.columns if c not in NUIS_DROP and c not in FORMAT + STORED]
    assert len(window) == 16
    cols = {"format": FORMAT, "stored": STORED, "window": window}[group]
    x, y = t[cols].reindex(d.id).to_numpy(np.float32), d.y.to_numpy()
    m = ((d.partition == "train") & d.source.isin([fi, ri])).to_numpy()
    h, rows = head("S0").fit(x[m], y[m]), []
    for fk, rl in PAIRS:
        k = ((d.partition == "test") & d.source.isin([fk, rl])).to_numpy()
        shift = {(True, True): "in", (False, True): "gen", (True, False): "real", (False, False): "joint"}[(fi == fk, ri == rl)]
        rows.append(dict(group=group, train=f"{fi}|{ri}", test=f"{fk}|{rl}", shift=shift,
                         auroc=roc_auc_score(y[k], h.decision_function(x[k]))))
    return rows


def main():
    open_test("an_s0_format.py")
    with Pool(4) as pool:
        out = pool.map(run, [(g, *p) for g in ("format", "stored", "window") for p in PAIRS], chunksize=1)
    r = pd.DataFrame([row for rows in out for row in rows])
    r.to_csv(OUT / "s0_groups_cells.csv", index=False)
    print(r.groupby(["group", "shift"]).auroc.agg(["mean", "min", "max"]).round(4).to_string())
    print(r[r["shift"] == "in"].pivot(index="train", columns="group", values="auroc").round(4).to_string())


if __name__ == "__main__":
    main()
