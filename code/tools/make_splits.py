"""Lineage splits, 60% training, 15% calibration, 25% test, and the analysis sample (registration and study design, section 2).

The partition of a file follows from its lineage group alone, through a salted SHA-256 of the group key. Groups are the connected
components of these links: files with the same lineage key (artist, prompt, reference track, MusicCaps caption), an Echoes clip
and the FMA artist of its reference track, and the pairs of lineage_links.csv.
Analysis sample: per source, label and partition, the files with the smallest salted hash of their ID, up to SAMPLE_CAP. FMA
tracks that are Echoes references are always in. `paper1_overlap` marks the groups shared with our earlier study.
Output: splits.csv (id, group, partition, in_sample, paper1_overlap), splits_summary.csv.
Usage: python make_splits.py
"""
import hashlib

import pandas as pd

from dedup_audit import LINK_BER
from paths import AUDIT, CANON

SALT = "fd115544078b7fc2"
CUTS = (("train", 0.60), ("calibration", 0.75), ("test", 1.0))
SAMPLE_CAP = {"train": 3000, "calibration": 750, "test": 1250}


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, a):
        self.parent.setdefault(a, a)
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def unit(key: str) -> float:
    return int(hashlib.sha256(f"{SALT}|{key}".encode()).hexdigest()[:15], 16) / 16 ** 15


def partition(key: str) -> str:
    u = unit(key)
    return next(name for name, cut in CUTS if u < cut)


def main() -> None:
    m = pd.read_csv(CANON / "manifest.csv", low_memory=False)
    g = Groups()
    for k in m.lineage:
        g.find(k)
    artist = m.dropna(subset=["track_id"]).set_index("track_id").lineage
    artist = artist[~artist.index.duplicated()]
    e = m[m.ref_track_id.notna() & (m.ref_track_id != "")]
    for lin, ref in zip(e.lineage, e.ref_track_id):
        if ref in artist.index:
            g.union(lin, artist[ref])
    links = AUDIT / "lineage_links.csv"
    if links.exists():
        for a, b in pd.read_csv(links)[["a", "b"]].itertuples(index=False):
            g.union(a, b)
    m["group"] = m.lineage.map(g.find)
    m["paper1_overlap"] = False
    pool = AUDIT / "overlap_pool.csv"
    if pool.exists():
        o = pd.read_csv(pool)
        m["paper1_overlap"] = m.group.isin({g.find(k) for k in o[o.fp_ber <= LINK_BER].match_lineage.dropna()})
    m["partition"] = m.group.map(partition)
    m["u_sample"] = m.id.map(lambda i: unit("sample|" + i))
    m["order"] = m.groupby(["source", "label", "partition"]).u_sample.rank(method="first")
    m["in_sample"] = m.order <= m.partition.map(SAMPLE_CAP)
    # the paired Echoes analysis needs every reference track that is in FMA medium
    m.loc[m.track_id.isin(set(e.ref_track_id)), "in_sample"] = True
    m[["id", "group", "partition", "in_sample", "paper1_overlap"]].to_csv(CANON / "splits.csv", index=False)
    s = (m.groupby(["source", "label", "partition"])
         .agg(files=("id", "size"), groups=("group", "nunique"), sample=("in_sample", "sum"),
              paper1_overlap=("paper1_overlap", "sum"))
         .unstack("partition").fillna(0).astype(int))
    s.to_csv(AUDIT / "splits_summary.csv")
    print(s.to_string())
    cross = m.groupby("group").source.nunique()
    print(f"groups spanning more than one source: {(cross > 1).sum()}")


if __name__ == "__main__":
    main()
