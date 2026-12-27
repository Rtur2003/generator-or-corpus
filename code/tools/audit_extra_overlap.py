"""Do the extra human corpora share recordings with the store? (exploratory)

The originals behind extra_list.csv are fingerprinted as in dedup_audit.py and matched against every print of the store and
against each other, with the same candidate and link rules.
Output: extra_overlap.csv (every aligned candidate pair).
Usage: python audit_extra_overlap.py
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from dedup_audit import AUDIT, CANON, LINK_BER, MANIFEST, MAX_DF, MIN_SHARED
from fingerprint import CACHE, pair_ber, prints_for, shared_items
from paths import RESULTS

RES = RESULTS
EXTRA_CACHE = CANON / "chromaprint_extra.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    lst = pd.read_csv(RES / "extra_list.csv")
    idx = pd.read_csv(RES / "extra_index.csv").drop_duplicates("id").set_index("id")
    e = lst.join(idx[["root", "archive_rel", "member"]], on="id")
    jobs = [(r.id, "zip", f"{r.root}/{r.corpus}/{r.archive_rel}", r.member.split("/", 1)[1], 1200) for r in e.itertuples()]
    q = prints_for(jobs, a.workers, EXTRA_CACHE)
    e = e[e.id.map(lambda i: len(q[i]) >= 8)].reset_index(drop=True)
    print(f"usable extra prints: {len(e)} of {len(lst)}", flush=True)
    with np.load(CACHE, allow_pickle=False) as z:
        keys, flat, offs = z["keys"].tolist(), z["flat"], z["offsets"]
    ref = {k: flat[offs[i]:offs[i + 1]] for i, k in enumerate(keys) if offs[i + 1] - offs[i] >= 8}
    meta = pd.read_csv(MANIFEST, low_memory=False, usecols=["id", "source", "label"]).set_index("id")
    rk = [k for k in ref if k in meta.index]
    print(f"reference prints: {len(rk)} ({meta.loc[rk].source.value_counts().to_dict()})", flush=True)
    qi, rj, shared = shared_items([q[i] for i in e.id], [ref[k] for k in rk], MAX_DF, MIN_SHARED)
    store = pd.DataFrame({"a": e.id.values[qi], "b": np.array(rk)[rj], "shared": shared, "kind": "store"})
    qi, qj, shared = shared_items([q[i] for i in e.id], None, MAX_DF, MIN_SHARED)
    within = pd.DataFrame({"a": e.id.values[qi], "b": e.id.values[qj], "shared": shared, "kind": "extra"})
    cand = pd.concat([store, within], ignore_index=True)
    print(f"candidate pairs: {len(store)} with the store, {len(within)} inside the extra corpora", flush=True)
    pr = {**q, **{k: ref[k] for k in set(cand.b[cand.kind == "store"])}}
    with Pool(a.workers) as pool:
        res = pool.map(pair_ber, [(pr[x], pr[y]) for x, y in zip(cand.a, cand.b)], chunksize=16)
    cand["ber"] = [r[0] for r in res]
    cand["shift_s"] = [r[1] for r in res]
    cand["linked"] = cand.ber <= LINK_BER
    corpus = e.set_index("id").corpus
    cand["corpus_a"] = cand.a.map(corpus)
    cand["source_b"] = np.where(cand.kind == "store", cand.b.map(meta.source), cand.b.map(corpus))
    cand.sort_values("ber").to_csv(AUDIT / "extra_overlap.csv", index=False)
    print(cand[cand.linked].groupby(["corpus_a", "source_b"]).size().to_string() if cand.linked.any() else "no links",
          flush=True)


if __name__ == "__main__":
    main()
