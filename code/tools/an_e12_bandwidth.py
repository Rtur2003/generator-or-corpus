"""60-dB bandwidth of the human test probes per processing condition.

Each probe is measured before equalization (R0 window of the processed file) and after it (R1+lp7 window). The definition of
the bandwidth is build_canon.bandwidth. Low-pass controls such as lp4k and lp6k are added on the command line.
Output: e12_bandwidth_rows.csv (one row per probe), e12_bandwidth.csv (summary per condition).
Usage: python an_e12_bandwidth.py [condition ...]
"""
import sys
from multiprocessing import Pool

import pandas as pd

from an_common import OUT
from an_e12_audio import CONDS, rel
from build_canon import bandwidth
from canon_io import STORE_SR, load_window

STAGES = {"before_eq": "r0", "after_r1_lp7": "r1+lp7"}
ROWS, SUMMARY = OUT / "e12_bandwidth_rows.csv", OUT / "e12_bandwidth.csv"


def one(task):
    cond, pid, path = task
    row = dict(condition=cond, id=pid)
    for stage, regime in STAGES.items():
        x = load_window(path, STORE_SR, regime)
        row[stage] = bandwidth(x, STORE_SR)[0]
    return row


def summary(rows):
    out = []
    for (cond, stage), g in rows.groupby(["condition", "stage"], sort=False):
        q1, med, q3 = g.hz.quantile([0.25, 0.5, 0.75])
        out.append(dict(condition=cond, stage=stage, median_hz=round(med, 1), iqr_hz=round(q3 - q1, 1), p25_hz=round(q1, 1),
                        p75_hz=round(q3, 1), n=len(g)))
    return pd.DataFrame(out)


def main():
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"]
    conds = ["clean"] + CONDS + sys.argv[1:]
    tasks = [(c, r.id, r.canon_path if c == "clean" else rel(c, r.id)) for c in conds for r in th.itertuples()]
    with Pool(6) as pool:
        rows = pd.DataFrame(pool.map(one, tasks, chunksize=8))
    rows.to_csv(ROWS, index=False)
    long = rows.melt(id_vars=["condition", "id"], value_vars=list(STAGES), var_name="stage", value_name="hz").dropna()
    s = summary(long)
    order = {c: i for i, c in enumerate(conds)}
    s = s.sort_values(["condition", "stage"], key=lambda c: c.map(order) if c.name == "condition" else c)
    s.to_csv(SUMMARY, index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
