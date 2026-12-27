"""H1 contrast on the logit scale (exploratory), R1+lp7.

Contrast: (real-corpus loss - fake-source loss) of S1 minus the mean of the same difference over S5, S6, S8 and S9, computed
on the AUROC scale (reproduces H1 of tests_grid.csv) and on logit cell AUROC. Intervals use the replicates of an_metrics.py.
Output: h1_logit.csv.
Usage: python an_h1_logit.py
"""
import numpy as np
import pandas as pd

from an_common import OUT, open_test
from an_metrics import SSL_SYS, wauc

REGIME, EPS = "r1_lp7", 1e-4


def logit(a):
    a = np.clip(a, EPS, 1 - EPS)
    return np.log(a / (1 - a))


def main():
    open_test("an_h1_logit.py")
    meta = pd.read_csv(OUT / "eval_meta.csv", low_memory=False)
    test = meta[meta.partition == "test"].reset_index()
    src, W = test.source.to_numpy(), np.load(OUT / "boot_weights.npy")
    cells = pd.read_csv(OUT / "cells.csv")
    gap = {}
    for system in ["S1"] + SSL_SYS:
        c = cells[(cells.system == system) & (cells.regime == REGIME)]
        z = np.load(OUT / f"scores_{system}_{REGIME}.npz", allow_pickle=True)
        assert (z["ids"] == meta.id.to_numpy()).all() and len(c) == 64
        names, scores, boot = list(z["pairs"]), z["scores"][:, test["index"].to_numpy()], []
        for r in c.itertuples():
            s, (fake, real) = scores[names.index(r.train)], r.test.split("|")
            ip, ineg = np.flatnonzero(src == fake), np.flatnonzero(src == real)
            boot.append(wauc(s[ip], s[ineg], W[:, ip], W[:, ineg]))
        boot, kind = np.stack(boot), c["shift"].to_numpy()
        for scale, f in [("auroc", np.asarray), ("logit", logit)]:
            pt, bo = f(c.auroc.to_numpy()), f(boot)
            gap[(scale, system)] = (pt[kind == "gen"].mean() - pt[kind == "real"].mean(),
                                    bo[kind == "gen"].mean(0) - bo[kind == "real"].mean(0))
    rows = []
    for scale in ["auroc", "logit"]:
        est = gap[(scale, "S1")][0] - np.mean([gap[(scale, s)][0] for s in SSL_SYS])
        bo = gap[(scale, "S1")][1] - np.mean([gap[(scale, s)][1] for s in SSL_SYS], axis=0)
        rows.append(dict(scale=scale, stat=est, ci_lo=np.quantile(bo, 0.025), ci_hi=np.quantile(bo, 0.975)))
    out = pd.DataFrame(rows).set_index("scale")
    h1 = pd.read_csv(OUT / "tests_grid.csv").set_index("test").loc["H1"]
    assert np.allclose(out.loc["auroc"], h1[["stat", "ci_lo", "ci_hi"]].astype(float), atol=1e-6), (out, h1)
    out.to_csv(OUT / "h1_logit.csv")
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
