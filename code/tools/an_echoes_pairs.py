"""Echoes audio-to-audio clips against their own FMA reference track (exploratory).

Score: the pooled detector under R1+lp7. Per system: mean of score(generated) - score(reference) with an interval from 2,000
replicates over reference tracks, share of pairs in which the generated clip scores higher, and a two-sided sign test on the
median difference per reference. Run with and without the references whose title occurs twice in FMA.
Output: echoes_pairs.csv.
Usage: python an_echoes_pairs.py
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from an_common import CANON, OUT, open_test
from paths import AUDIT

SYS = ["S1", "S5", "S6", "S8", "S9"]


def main():
    open_test("an_echoes_pairs.py")
    m = pd.read_csv(CANON / "manifest.csv", usecols=["id", "source", "subtype", "track_id", "ref_track_id"],
                    low_memory=False)
    m = m.merge(pd.read_csv(CANON / "splits.csv", usecols=["id", "partition"]), on="id")
    f = m[(m.source == "echoes") & (m.partition == "test") & (m.subtype == "ATA")]
    q = pd.read_csv(AUDIT / "echoes_refs_fma.csv")
    amb = set("fma:" + q[q.ambiguous.astype(str) == "True"].track_id.astype(str))
    rng, rows = np.random.default_rng(20261216), []
    for s in SYS:
        z = np.load(OUT / f"scores_{s}_r1_lp7.npz", allow_pickle=True)
        sc = pd.Series(z["scores"][list(z["pairs"]).index("pooled")], index=z["ids"])
        r = m[m.source.isin(["fma", "echoes_ref"]) & m.id.isin(sc.index)].drop_duplicates("track_id").set_index("track_id").id
        g = f[f.id.isin(sc.index) & f.ref_track_id.isin(r.index)]
        d = pd.DataFrame(dict(ref=g.ref_track_id.to_numpy(), d=sc[g.id].to_numpy() - sc[r[g.ref_track_id]].to_numpy()))
        for name, e in [("all", d), ("no ambiguous", d[~d.ref.isin(amb)])]:
            by = [v.d.to_numpy() for _, v in e.groupby("ref")]
            b = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(2000)]
            med = np.array([np.median(v) for v in by])
            rows.append(dict(system=s, set=name, clips=len(e), references=len(by), mean_diff=e.d.mean(), lo=np.quantile(b, .025),
                             hi=np.quantile(b, .975), share_higher=(e.d > 0).mean(), refs_higher=int((med > 0).sum()),
                             p_sign=binomtest(int((med > 0).sum()), int((med != 0).sum())).pvalue))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "echoes_pairs.csv", index=False)
    print(len(f), "ATA test clips", f.ref_track_id.nunique(), "references", len(amb), "ambiguous")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
