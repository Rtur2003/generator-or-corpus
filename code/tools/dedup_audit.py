"""Duplicate audit: one recording under two lineages.

A pair of prints is a candidate when it shares at least MIN_SHARED distinct items; items that occur in more than MAX_DF prints
are ignored. Candidates from different lineages are aligned (fingerprint.best_ber), and a bit error rate at or below LINK_BER
links the two lineages, so make_splits.py puts them in one group. LINK_BER = 0.09 comes from calibrate_link.py; the first value,
0.30, linked many pairs by chance. Silent windows (peak below 1e-4) are listed for exclusion.
Output: dedup_pairs.csv, lineage_links.csv, silent_windows.csv.
Usage: python dedup_audit.py [--workers 10]
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fingerprint import manifest_jobs, pair_ber, prints_for, shared_items
from paths import AUDIT, CANON

MANIFEST = CANON / "manifest_local.csv"
MAX_DF = 50
MIN_SHARED = 10
LINK_BER = 0.09


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    m = pd.read_csv(MANIFEST, low_memory=False, dtype={"member": str})
    silent = m.peak.fillna(0) < 1e-4
    m[silent][["id", "source", "label", "lineage", "peak", "lufs"]].to_csv(AUDIT / "silent_windows.csv", index=False)
    print(f"silent windows: {silent.sum()}", flush=True)
    m = m[~silent].reset_index(drop=True)
    prints = prints_for(manifest_jobs(m), a.workers)
    keep = m[m.id.map(lambda i: len(prints[i]) >= 8)].reset_index(drop=True)
    print(f"usable prints: {len(keep)} of {len(m)}; missing: "
          f"{m[~m.id.isin(keep.id)].groupby('source').size().to_dict()}", flush=True)
    qi, qj, shared = shared_items([prints[i] for i in keep.id], None, MAX_DF, MIN_SHARED)
    cand = pd.DataFrame({"a": keep.id.values[qi], "b": keep.id.values[qj], "shared": shared})
    meta = keep.set_index("id")[["source", "label", "lineage"]]
    for side in ("a", "b"):
        cand[f"source_{side}"] = cand[side].map(meta.source)
        cand[f"label_{side}"] = cand[side].map(meta.label)
        cand[f"lin_{side}"] = cand[side].map(meta.lineage)
    cand = cand[cand.lin_a != cand.lin_b].reset_index(drop=True)
    print(f"candidate pairs across lineages: {len(cand)}", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(pair_ber, [(prints[x], prints[y]) for x, y in zip(cand.a, cand.b)], chunksize=64)
    cand["ber"] = [r[0] for r in res]
    cand["shift_s"] = [r[1] for r in res]
    cand["linked"] = cand.ber <= LINK_BER
    cols = ["a", "b", "source_a", "source_b", "label_a", "label_b", "lin_a", "lin_b", "shared", "ber", "shift_s", "linked"]
    cand[cols].sort_values("ber").to_csv(AUDIT / "dedup_pairs.csv", index=False)
    links = cand[cand.linked]
    links = pd.DataFrame({"a": links.lin_a, "b": links.lin_b,
                          "reason": "chromaprint ber " + links.ber.astype(str) + " " + links.a + " " + links.b})
    links.drop_duplicates(["a", "b"]).to_csv(AUDIT / "lineage_links.csv", index=False)
    if len(cand):
        print("BER of candidate pairs (deciles):", np.round(np.nanpercentile(cand.ber, np.arange(0, 101, 10)), 3).tolist())
        print(cand[cand.linked].groupby(["source_a", "source_b", "label_a", "label_b"]).size().to_string(), flush=True)
    print(f"links written: {len(links.drop_duplicates(['a', 'b']))}", flush=True)


if __name__ == "__main__":
    main()
