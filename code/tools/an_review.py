"""Exploratory analyses on unseen human corpora and new generators, R1+lp7 unless stated.

unseen  pooled detectors at 5% FPR on the calibration human clips of FMA and MTG-Jamendo: FPR per human set, TPR per fake
        source and per MUSIC8K generator. Sets that never train a detector use calibration and test partitions together.
        Intervals: 2,000 replicates that resample lineage groups within the set (seed 20261216).
ladder  heads trained on the SONICS Suno versions up to v2, v3 or v3.5 and the FMA and MTG-Jamendo training clips; TPR on
        the SONICS test clips of every version and on the MUSIC8K clips of Suno v5 and v5.5.
shares  mean AUROC per shift type, generator loss, real-corpus loss and share of the generator in the joint loss, per system
        and regime.
gens    TPR per generator at the 5% FPR threshold of the training pair, averaged over the pairs that do not train on the
        source of the generator.
Output: review_unseen.csv, review_ladder.csv, review_shares.csv, review_gens.csv.
Usage: python an_review.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import CANON, OUT, REALS, head, inputs, open_test, sample
from an_e12 import threshold

B, SEED = 2000, 20261216
SYS = ["S1", "S5", "S6", "S8", "S9"]
UNSEEN_HUMAN = ["song_describer", "musicnet", "aime_real", "echoes_ref"]
LADDER = [("v2", ["chirp-v2-xxl-alpha"]), ("v3", ["chirp-v2-xxl-alpha", "chirp-v3"]),
          ("v3.5", ["chirp-v2-xxl-alpha", "chirp-v3", "chirp-v3.5"])]
TEST_VERSIONS = [("v2", "chirp-v2-xxl-alpha"), ("v3", "chirp-v3"), ("v3.5", "chirp-v3.5"), ("v5", "suno_v5"),
                 ("v5.5", "suno_v5.5")]


def group_ci(hit, groups):
    rng = np.random.default_rng(SEED)
    codes, uniq = pd.factorize(pd.Series(groups))
    sums = np.bincount(codes, weights=hit, minlength=len(uniq))
    counts = np.bincount(codes, minlength=len(uniq))
    draws = rng.integers(0, len(uniq), (B, len(uniq)))
    est = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(est, [0.025, 0.975])


def music8k_suno_songs(meta):
    """Song groups for the MUSIC8K Suno files, whose names are <song>_<sample>.mp3. The frozen manifest read the sample
    index as the song, so these 670 files sit in two lineage groups; partitions stay as frozen (MUSIC8K never trains or
    calibrates), and intervals resample the songs instead."""
    idx = pd.read_csv(CANON / "index_local.csv", usecols=["id", "source", "member"], low_memory=False)
    idx = idx[(idx.source == "music8k") & idx.member.str.contains("/suno", regex=False)]
    song = "music8k_suno_song:" + idx.member.str.extract(r"(\d+)_\d+\.mp3$")[0]
    return meta.id.map(dict(zip(idx.id, song))).fillna(meta.group)


def unseen():
    meta = pd.read_csv(OUT / "eval_meta.csv")
    meta["group"] = music8k_suno_songs(meta)
    rows = []
    for system in SYS:
        z = np.load(OUT / f"scores_{system}_r1_lp7.npz", allow_pickle=True)
        s = z["scores"][list(z["pairs"]).index("pooled")]
        t = threshold(system, "r1_lp7")
        sets = [(src, (meta.source == src) & (meta.partition == "test")) for src in REALS]
        sets += [(src, meta.source == src) for src in UNSEEN_HUMAN]
        sets += [(src, (meta.source == src) & (meta.partition == "test")) for src in ["sonics", "fakemusiccaps", "echoes", "aime"]]
        sets += [(f"music8k:{g}", (meta.source == "music8k") & (meta.generator == g)) for g in sorted(meta[meta.source == "music8k"].generator.unique())]
        for name, k in sets:
            k = k.to_numpy()
            hit = (s[k] > t).astype(np.float64)
            lo, hi = group_ci(hit, meta.group[k].to_numpy())
            rows.append(dict(system=system, set=name, kind="human" if meta.y[k].iloc[0] == 0 else "fake", n=int(k.sum()),
                             rate=hit.mean(), lo=lo, hi=hi))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "review_unseen.csv", index=False)
    print(r.pivot_table(index=["kind", "set"], columns="system", values="rate").round(3).to_string())


def ladder():
    d = sample()
    train = (d.partition == "train").to_numpy()
    cal = ((d.partition == "calibration") & d.source.isin(REALS)).to_numpy()
    reals = d.source.isin(REALS).to_numpy()
    human_test = ((d.partition == "test") & d.source.isin(REALS)).to_numpy()
    y = d.y.to_numpy()
    rows = []
    for system in SYS:
        x = inputs(system, "r1_lp7", d.id)
        for upto, gens in LADDER:
            m = train & (reals | ((d.source == "sonics") & d.generator.isin(gens)).to_numpy())
            h = head(system).fit(x[m], y[m])
            t = np.quantile(h.decision_function(x[cal]), 0.95)
            s_human = h.decision_function(x[human_test])
            for label, g in TEST_VERSIONS:
                k = (d.generator == g).to_numpy() & ((d.source == "music8k").to_numpy() | (d.partition == "test").to_numpy())
                s = h.decision_function(x[k])
                rows.append(dict(system=system, trained_upto=upto, test_version=label, n=int(k.sum()),
                                 seen=label in [v for v, _ in LADDER[:[u for u, _ in LADDER].index(upto) + 1]],
                                 tpr=float((s > t).mean()),
                                 auroc=roc_auc_score(np.r_[np.zeros(len(s_human)), np.ones(len(s))], np.r_[s_human, s])))
        print(system, "ladder done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "review_ladder.csv", index=False)
    print(r.groupby(["trained_upto", "test_version"])[["tpr", "auroc"]].mean().round(3).to_string())


def shares():
    c = pd.read_csv(OUT / "cells.csv")
    m = c.groupby(["system", "regime", "shift"]).auroc.mean().unstack()
    m["loss_gen"], m["loss_real"], m["loss_joint"] = m["in"] - m["gen"], m["in"] - m["real"], m["in"] - m["joint"]
    m["gen_share"] = m.loss_gen / m.loss_joint
    m.reset_index().to_csv(OUT / "review_shares.csv", index=False)
    print(m.round(3).to_string())


def gens():
    h = pd.read_csv(OUT / "h3_generators.csv")
    h = h[(h.regime == "r1_lp7") & (h.train.str.split("|").str[0] != h.source)]
    g = h.groupby(["system", "source", "generator"]).agg(n=("n", "first"), tpr=("tpr", "mean"), tpr_min=("tpr", "min"),
                                                         tpr_max=("tpr", "max")).reset_index()
    g.to_csv(OUT / "review_gens.csv", index=False)
    print(g.pivot_table(index=["source", "generator"], columns="system", values="tpr").round(2).to_string())


if __name__ == "__main__":
    open_test("an_review.py")
    unseen()
    ladder()
    shares()
    gens()
