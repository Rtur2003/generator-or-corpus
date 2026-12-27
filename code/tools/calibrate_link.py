"""Chance level of the Chromaprint link.

Every candidate pair of dedup_audit.py is aligned a second time with one print reversed in time: same lengths, same number of
shifts, but never the same recording. The best bit error rates of these pairs are the null distribution. LINK_BER is its 0.1%
quantile, rounded down to 0.01; the rule was fixed before the null was computed.
Output: link_null.csv (observed and null rate per candidate pair).
Usage: python calibrate_link.py [--workers 10]
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fingerprint import CACHE, best_ber
from paths import AUDIT

NULL_Q = 0.001


def null_ber(ab):
    a, b = ab
    return best_ber(a, b[::-1].copy())[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    d = pd.read_csv(AUDIT / "dedup_pairs.csv")
    with np.load(CACHE, allow_pickle=False) as z:
        keys, flat, offs = z["keys"].tolist(), z["flat"], z["offsets"]
    pos = {k: i for i, k in enumerate(keys)}
    pr = lambda k: flat[offs[pos[k]]:offs[pos[k] + 1]]
    with Pool(args.workers) as pool:
        d["null_ber"] = pool.map(null_ber, [(pr(a), pr(b)) for a, b in zip(d.a, d.b)], chunksize=32)
    d[["a", "b", "source_a", "source_b", "shared", "ber", "null_ber"]].to_csv(AUDIT / "link_null.csv", index=False)
    q = [0, 0.0001, 0.001, 0.01, 0.05, 0.5]
    print("null quantiles:", dict(zip(q, np.round(np.nanquantile(d.null_ber, q), 4))))
    t = np.floor(np.nanquantile(d.null_ber, NULL_Q) * 100) / 100
    print(f"LINK_BER by the rule: {t:.2f}")
    for thr in (0.05, 0.10, t, 0.20, 0.30):
        print(f"  at {thr:.2f}: observed links {int((d.ber <= thr).sum())}, null links {int((d.null_ber <= thr).sum())} "
              f"of {len(d)} candidate pairs")


if __name__ == "__main__":
    main()
