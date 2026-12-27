"""Processing audit for S1 (exploratory), R1+lp7.

FPR of 200 human test probes (100 FMA, 100 MTG-Jamendo) per condition for S1 and, on the same probes, for the four
frozen-encoder systems. Threshold, replicates and seed as in an_e12.py.
Output: e12_auris47_explore.csv.
Usage: python an_e12_auris.py
"""
import joblib
import numpy as np
import pandas as pd

from an_common import AURIS_DROP, FEAT, OUT, inputs, open_test
from an_e12 import SSL_SYS, boot_weights, e12_inputs, rate, threshold
from an_e12_audio import CONDS


def main():
    open_test("an_e12_auris.py")
    f = pd.read_csv(FEAT / "e12_auris47_r1_lp7.csv").drop_duplicates("id").set_index("id")
    f = f[[c for c in f.columns if c not in AURIS_DROP]]
    ids = pd.Series(f.index.str.split(":", n=1).str[1].unique())
    p = pd.read_csv(OUT / "e12_probes.csv").set_index("id")
    pr = p.loc[ids].reset_index()
    assert (pr.role == "test_human").all()
    w = boot_weights(pr)
    rows = []
    for system in ["S1"] + SSL_SYS:
        h = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
        t = threshold(system, "r1_lp7")
        clean = h.decision_function(inputs(system, "r1_lp7", pr.id))
        cb = rate((clean > t).astype(np.float32), w)
        for cond in ["clean"] + CONDS:
            if cond == "clean":
                s = clean
            else:
                keys = [f"{cond}:{i}" for i in pr.id]
                x = (f.reindex(keys).to_numpy(np.float32) if system == "S1" else e12_inputs(system, "r1_lp7", keys))
                assert not np.isnan(x).all(axis=1).any(), f"missing rows {system} {cond}"
                s = h.decision_function(x)
            hit = (s > t).astype(np.float32)
            fb = rate(hit, w)
            d = fb - cb
            rows.append(dict(system=system, condition=cond, n=len(pr), fpr=hit.mean(), fpr_lo=np.quantile(fb, .025),
                             fpr_hi=np.quantile(fb, .975), d_clean=hit.mean() - (clean > t).mean(),
                             d_lo=np.quantile(d, .025), d_hi=np.quantile(d, .975), flip=((s > t) & (clean <= t)).mean(),
                             logit_shift=float(np.mean(s - clean))))
        print(system, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e12_auris47_explore.csv", index=False)
    print(out.pivot(index="condition", columns="system", values="fpr").reindex(["clean"] + CONDS).round(3).to_string())


if __name__ == "__main__":
    main()
