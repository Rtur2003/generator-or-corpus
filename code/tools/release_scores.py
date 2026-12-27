"""Scores of the pooled detectors on the clean and processed probes, the extra human corpora and the attack sets, as CSV.

Usage: python release_scores.py <out folder> S1 | S5 | S6 | S8 | S9 | SpecTTTra
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from an_common import AURIS_DROP, FEAT, OUT, SSL, inputs, layers

VARIANTS = ["alpha", "beta", "gamma"]
SETS = [f"{a}_snr{s}" for a in ("S5", "S6", "S8", "noise") for s in (30, 40)]


def embedded(system, name, head):
    """Scores of every row of one embedding file, in blocks, with the ids of its index."""
    e = np.load(FEAT / f"{name}.npy", mmap_mode="r")
    ids = pd.read_csv(FEAT / f"{name}_index.csv").id
    layer = 0 if system == "S9" else layers()[system]
    s = [head.decision_function(np.asarray(e[k:k + 2000, layer, :], dtype=np.float32)) for k in range(0, len(e), 2000)]
    return pd.Series(np.concatenate(s), index=ids)


def table(name, head):
    t = pd.read_csv(FEAT / f"{name}.csv").drop_duplicates("id").set_index("id")
    x = t[[c for c in t.columns if c not in AURIS_DROP]].to_numpy(np.float32)
    return pd.Series(head.decision_function(x), index=t.index)


def spectttra(name):
    return pd.DataFrame(np.load(FEAT / f"{name}.npy"), columns=VARIANTS, index=pd.read_csv(FEAT / f"{name}_index.csv").id)


def tidy(s, system, regime, group):
    d = pd.DataFrame({"system": system, "regime": regime, "set": group, "id": s.index, "score": s.to_numpy(np.float64)})
    if group == "processed":  # keys are <condition>:<clip id>
        k = d.id.str.split(":", n=1, expand=True)
        d["set"], d["id"] = k[0], k[1]
    return d


def main():
    out, system = Path(sys.argv[1]), sys.argv[2]
    out.mkdir(parents=True, exist_ok=True)
    probes = pd.read_csv(OUT / "e12_probes.csv").id
    parts = []
    if system == "SpecTTTra":
        frames = [(spectttra(f"{p}_spectttra_{r}"), r, "processed") for p in ("e12", "e12m") for r in ("r1_lp7", "r0")]
        frames = [(f[f.index.str.contains(":")], r, g) for f, r, g in frames]
        frames += [(spectttra(f"eval_spectttra_{r}"), r, "clean") for r in ("r1_lp7", "r0")]
        frames += [(spectttra("extra_spectttra_r1_lp7"), "r1_lp7", "extra_corpora")]
        frames += [(spectttra(f"advstt_{a}"), "r1_lp7", f"attack_{a}") for a in SETS]
        parts = [tidy(f[v], f"SpecTTTra-{v}", r, g) for f, r, g in frames for v in VARIANTS]
    else:
        for regime in (["r1_lp7"] if system == "S1" else ["r1_lp7", "r0"]):
            h = joblib.load(OUT / "models" / f"{system}_{regime}_pooled.joblib")
            parts.append(tidy(pd.Series(h.decision_function(inputs(system, regime, probes)), index=probes), system, regime, "clean"))
            if system == "S1":
                parts += [tidy(table("e12_auris47_r1_lp7", h), system, regime, "processed"),
                          tidy(table("extra_auris47_r1_lp7", h), system, regime, "extra_corpora")]
                parts += [tidy(table(f"advauris_{a}", h), system, regime, f"attack_{a}") for a in SETS]
                continue
            parts += [tidy(embedded(system, f"{p}_{SSL[system]}_{regime}", h), system, regime, "processed") for p in ("e12", "e12m")]
            if regime == "r1_lp7":
                parts.append(tidy(embedded(system, f"extra_{SSL[system]}_{regime}", h), system, regime, "extra_corpora"))
                parts += [tidy(embedded(system, f"advemb_{SSL[system]}_{a}", h), system, regime, f"attack_{a}") for a in SETS]
    d = pd.concat(parts, ignore_index=True)
    assert d.score.notna().all() and not d.duplicated(["system", "regime", "set", "id"]).any()
    d.to_csv(out / f"clips_{system}.csv", index=False, float_format="%.9g")
    print(system, len(d), d.groupby("regime")["set"].nunique().to_dict(), flush=True)


if __name__ == "__main__":
    main()
