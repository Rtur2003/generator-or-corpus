"""Recompute published rates from the per-clip scores of this package and compare them with the tables in results/.

Covers the 704 cell AUROCs, the TPR on unseen generators, the FPR and TPR after processing, the extra human corpora and the
white-box attack. Needs numpy and pandas; no audio and no features. Usage: python check_package.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
S, R, M = HERE / "scores", HERE / "results", HERE / "manifests"
HUMAN = ["fma", "jamendo"]
failed = False


def report(name, got, want, tol=1e-6):
    global failed
    got, want = np.asarray(got, float), np.asarray(want, float)
    worst = np.abs(got - want).max()
    failed |= not (len(got) and worst <= tol)
    print(f"{'ok  ' if worst <= tol else 'FAIL'} {name}: {len(got)} values, largest difference {worst:.1e}")


def cell(sp, sn):
    """Mean AUROC of 20 balanced draws with at most 500 windows per class, seeds 0 to 19."""
    n, v = min(500, len(sp), len(sn)), []
    for k in range(20):
        r = np.random.default_rng(k)
        a, b = r.choice(len(sp), n, replace=False), r.choice(len(sn), n, replace=False)
        neg = np.sort(sn[b])
        v.append((np.searchsorted(neg, sp[a], "left") + np.searchsorted(neg, sp[a], "right")).mean() / (2 * n))
    return np.mean(v)


def main():
    w = pd.read_csv(R / "eval_meta.csv")
    test, cal = w.partition == "test", w.partition == "calibration"
    grid = {tuple(f.stem.split("_", 2)[1:]): pd.read_csv(f) for f in sorted(S.glob("scores_*.csv"))}
    assert all((d.id == w.id).all() for d in grid.values())

    pick = {s: np.flatnonzero(test & (w.source == s)) for s in w.source.unique()}
    c = pd.read_csv(R / "cells.csv")
    got = []
    for row in c.itertuples():
        s = grid[(row.system, row.regime)][row.train].to_numpy()
        f, h = row.test.split("|")
        got.append(cell(s[pick[f]], s[pick[h]]))
    report("cell AUROC (cells.csv)", got, c.auroc)

    g = pd.read_csv(R / "h3_generators.csv")
    got = []
    for row in g.itertuples():
        s = grid[(row.system, row.regime)][row.train].to_numpy()
        t = np.quantile(s[cal & (w.source == row.train.split("|")[1])].astype(np.float32), 0.95)
        got.append((s[test & (w.source == row.source) & (w.generator == row.generator)] > t).mean())
    report("TPR per generator (h3_generators.csv)", got, g.tpr)

    clips = pd.concat([pd.read_csv(f) for f in sorted(S.glob("clips_*.csv"))], ignore_index=True)
    thr = {k: np.quantile(d.pooled[cal & w.source.isin(HUMAN)].astype(np.float32), 0.95) for k, d in grid.items()}
    ids = set(w.id[cal & w.source.isin(HUMAN)])
    for k, d in clips[(clips.set == "clean") & clips.system.str.startswith("Spec")].groupby(["system", "regime"]):
        thr[k] = np.quantile(d.score[d.id.isin(ids)].astype(np.float32), 0.95)
    clips["flag"] = clips.score > clips.groupby(["system", "regime"]).score.transform(lambda s: thr[s.name])
    p = pd.read_csv(R / "e12_probes.csv").set_index("id").role
    clips["role"] = clips.id.map(p)
    rate = clips.groupby(["system", "regime", "set", "role"]).flag.mean()

    def rates(t, role):
        return [rate[(r.system, r.regime, r.condition, role)] for r in t.itertuples()]

    for name in ("e12_conditions", "e12_matched_lowpass", "e12_spectttra", "e12_matched_lowpass_spectttra"):
        t = pd.read_csv(R / f"{name}.csv")
        if "variant" in t:
            t["system"] = "SpecTTTra-" + t.variant
        report(f"FPR of human probes ({name}.csv)", rates(t, "test_human"), t.fpr)
        t = t[t.tpr_fake.notna()]
        report(f"TPR of generated probes ({name}.csv)", rates(t, "test_fake"), t.tpr_fake)

    t = pd.read_csv(R / "attack.csv")
    got = [rate[(r.scorer.replace("STT", "SpecTTTra"), "r1_lp7", "clean" if r.set == "clean" else f"attack_{r.set}", "test_fake")]
           for r in t.itertuples()]
    report("TPR under attack (attack.csv)", got, t.tpr)

    t = pd.read_csv(R / "extra_corpora.csv")
    t = t[t.corpus.isin(["rwc", "irmas", "musdb"])]
    x = clips[clips.set == "extra_corpora"].merge(pd.read_csv(M / "extra_corpora.csv", low_memory=False)[["id", "corpus", "scored"]], on="id")
    e = x[x.scored].groupby(["system", "corpus"]).flag.mean()
    report("FPR of the extra corpora (extra_corpora.csv)", [e[(r.system, r.corpus)] for r in t.itertuples()], t.fpr)

    a = pd.read_csv(R / "e12_auris47_explore.csv")
    a = a[a.system == "S1"]
    k = clips[(clips.system == "S1") & (clips.regime == "r1_lp7")]
    sub = set(k.id[k.set == "encodec_1.5"])
    v = k[k.id.isin(sub)].groupby("set").flag.mean()
    report("FPR of AURIS-47 (e12_auris47_explore.csv)", v[a.condition], a.fpr)

    m = pd.read_csv(M / "manifest.csv", usecols=["id"]).id
    sp = pd.read_csv(M / "splits.csv")
    ok = m.is_unique and set(m) == set(sp.id) and set(w.id) <= set(m) and set(p.index) <= set(m)
    failed_ids = not ok
    print(f"{'ok  ' if ok else 'FAIL'} manifest: {len(m)} files, {int(sp.in_sample.sum())} analyzed windows, {len(w)} scored windows")
    sys.exit(1 if failed or failed_ids else 0)


if __name__ == "__main__":
    main()
