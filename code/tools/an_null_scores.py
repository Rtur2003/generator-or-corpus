"""Do the detectors of generated music separate the two human corpora? (exploratory)

AUROC of every detector score between the FMA and MTG-Jamendo test clips, in the better direction (max of AUROC and
1 - AUROC), per system, regime and training pair. 0.5 means that the score does not separate them.
Output: null_scores.csv.
Usage: python an_null_scores.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import OUT, REGIMES, SYSTEMS, open_test


def main():
    open_test("an_null_scores.py")
    meta = pd.read_csv(OUT / "eval_meta.csv", low_memory=False)
    k = ((meta.partition == "test") & meta.source.isin(["fma", "jamendo"])).to_numpy()
    y, rows = (meta.source[k] == "fma").to_numpy(), []
    for system in SYSTEMS:
        for regime in (["r0"] if system == "S0" else REGIMES):
            z = np.load(OUT / f"scores_{system}_{regime}.npz", allow_pickle=True)
            assert (z["ids"] == meta.id.to_numpy()).all()
            for pair, s in zip(z["pairs"], z["scores"]):
                a = roc_auc_score(y, s[k])
                rows.append(dict(system=system, regime=regime, train=pair, auroc_fma_higher=a, auroc=max(a, 1 - a)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "null_scores.csv", index=False)
    print(d[d.train != "pooled"].groupby(["system", "regime"]).auroc.agg(["min", "mean", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
