"""Which clips of our earlier study are also in the data of this paper.

Each clip of the earlier pool is matched by Chromaprint against the whole original files of every source, as in dedup_audit.py.
A clip is `found` when its best match has a bit error rate at or below dedup_audit.LINK_BER.
Output: overlap_pool.csv, one row per clip of the pool.
Usage: python overlap_audit.py [--workers 10] [--limit N]
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from dedup_audit import LINK_BER, MAX_DF, MIN_SHARED
from fingerprint import manifest_jobs, pair_ber, prints_for, shared_items
from paths import AUDIT, CANON, EARLIER

POOL = EARLIER / "manifest.csv"
POOL_ROOT = f"{EARLIER}\\"  # the pool lists Windows paths
MANIFEST = CANON / "manifest_local.csv"
OUT = AUDIT / "overlap_pool.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="pool clips per pool generator, for tests")
    args = ap.parse_args()
    man = pd.read_csv(MANIFEST, low_memory=False, dtype={"member": str})
    pool = pd.read_csv(POOL)
    pool["pool_file"] = pool.file_path.str.replace(POOL_ROOT, "", regex=False).str.replace("\\", "/", regex=False)
    pool["key"] = "pool:" + pool.pool_file
    if args.limit:
        pool = pool.groupby("generator").head(args.limit)
    jobs = manifest_jobs(man) + [(k, "file", p, "", 1200) for k, p in zip(pool.key, pool.file_path)]
    prints = prints_for(jobs, args.workers)
    ref = man[man.id.map(lambda i: len(prints[i]) >= 8)].reset_index(drop=True)
    q = pool[pool.key.map(lambda k: len(prints[k]) >= 8)].reset_index(drop=True)
    print(f"pool clips with a print: {len(q)} of {len(pool)}; files of this study with a print: {len(ref)} of {len(man)}",
          flush=True)
    qi, rj, shared = shared_items([prints[k] for k in q.key], [prints[i] for i in ref.id], MAX_DF, MIN_SHARED)
    pairs = pd.DataFrame({"key": q.key.values[qi], "match_id": ref.id.values[rj], "shared": shared})
    print(f"candidate pairs: {len(pairs)}", flush=True)
    with Pool(args.workers) as workers:
        res = workers.map(pair_ber, [(prints[k], prints[i]) for k, i in zip(pairs.key, pairs.match_id)], chunksize=32)
    pairs["fp_ber"] = [r[0] for r in res]
    pairs["fp_shift_s"] = [r[1] for r in res]
    pairs = pairs.sort_values(["key", "fp_ber"])
    best = pairs.groupby("key").head(1).set_index("key")
    runner = pairs.groupby("key").fp_ber.apply(lambda s: s.iloc[1] if len(s) > 1 else np.nan)
    meta = man.set_index("id")[["source", "label", "lineage"]]
    out = pool[["pool_file", "key", "generator", "label"]].rename(columns={"generator": "pool_generator",
                                                                          "label": "pool_label"})
    out["n_candidates"] = out.key.map(pairs.groupby("key").size()).fillna(0).astype(int)
    for c in ("match_id", "shared", "fp_ber", "fp_shift_s"):
        out[c] = out.key.map(best[c])
    out["runner_up_ber"] = out.key.map(runner)
    out["match_source"] = out.match_id.map(meta.source)
    out["match_label"] = out.match_id.map(meta.label)
    out["match_lineage"] = out.match_id.map(meta.lineage)
    out["found"] = out.fp_ber <= LINK_BER
    out["no_print"] = ~out.key.isin(q.key)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.drop(columns="key").to_csv(OUT, index=False)
    print(out.groupby(["pool_generator", "found"]).size().unstack(fill_value=0).to_string())
    print(out[out.found].groupby(["pool_generator", "match_source"]).size().to_string())
    print(f"found clips whose pool label differs from the label here: {int((out.found & (out.pool_label != out.match_label)).sum())}")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
