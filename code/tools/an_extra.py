"""Exploratory analyses: human-against-human null task, threshold policies, mixed model on cell AUROC.

null      each system trained to separate FMA from MTG-Jamendo; AUROC on their test partitions.
policies  FPR and TPR per test cell under three threshold rules, R1+lp7:
          P2-5  5% FPR on the calibration human clips of the training corpus
          P3-5  5% FPR on the calibration human clips of the test corpus
          P4-k  Youden threshold on k labeled calibration clips of the test pair (k = 10, 25, 50, 100; 200 repeats)
mixed     logit(cell AUROC) ~ generator shift * real shift, random intercept per training pair, variance component per test
          pair (statsmodels MixedLM), one model per system, R1+lp7.
Output: null_task.csv, policies.csv, mixed_model.csv.
Usage: python an_extra.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import OUT, PAIRS, SYSTEMS, REGIMES, head, inputs, open_test, sample
from an_metrics import wauc

KS, REPS = (10, 25, 50, 100), 200


def null_task(d, meta):
    rows, W = [], np.load(OUT / "boot_weights.npy")
    pos = pd.Series(range(W.shape[1]), index=meta.id[meta.partition == "test"])
    for system in SYSTEMS:
        for regime in (["r0"] if system == "S0" else REGIMES):
            x = inputs(system, regime, d.id)
            y = (d.source == "fma").to_numpy().astype(int)
            tr = ((d.partition == "train") & d.source.isin(["fma", "jamendo"])).to_numpy()
            te = ((d.partition == "test") & d.source.isin(["fma", "jamendo"])).to_numpy()
            h = head(system).fit(x[tr], y[tr])
            s, fma, w = h.decision_function(x[te]), y[te] == 1, W[:, pos.loc[d.id[te]].to_numpy()]
            lo, hi = np.quantile(wauc(s[fma], s[~fma], w[:, fma], w[:, ~fma]), [0.025, 0.975])
            rows.append(dict(system=system, regime=regime, auroc=roc_auc_score(y[te], s), ci_lo=lo, ci_hi=hi))
            print("null", rows[-1], flush=True)
    return pd.DataFrame(rows)


def youden(s, y):
    o = np.sort(np.unique(s))
    best, thr = -2, o[0]
    for t in o:
        j = (s[y == 1] > t).mean() - (s[y == 0] > t).mean()
        if j > best:
            best, thr = j, t
    return thr


def policies(meta):
    rows = []
    rng = np.random.default_rng(7)
    for system in ["S1", "S5", "S6", "S8", "S9"]:
        z = np.load(OUT / f"scores_{system}_r1_lp7.npz", allow_pickle=True)
        names = list(z["pairs"])
        for tr in PAIRS:
            s = z["scores"][names.index(f"{tr[0]}|{tr[1]}")]
            cal = lambda src: s[((meta.partition == "calibration") & (meta.source == src)).to_numpy()]
            tst = lambda src: s[((meta.partition == "test") & (meta.source == src)).to_numpy()]
            p2 = np.quantile(cal(tr[1]), 0.95)
            for te in PAIRS:
                kind = {(True, True): "in", (False, True): "gen", (True, False): "real", (False, False): "joint"}[
                    (tr[0] == te[0], tr[1] == te[1])]
                pos, neg = tst(te[0]), tst(te[1])
                base = dict(system=system, train=f"{tr[0]}|{tr[1]}", test=f"{te[0]}|{te[1]}", shift=kind)
                for name, t in [("P2-5", p2), ("P3-5", np.quantile(cal(te[1]), 0.95))]:
                    rows.append(dict(base, policy=name, fpr=(neg > t).mean(), tpr=(pos > t).mean()))
                cf, cr = cal(te[0]), cal(te[1])
                for k in KS:
                    f, t_ = [], []
                    for _ in range(REPS):
                        a, b = rng.choice(cf, k // 2, replace=False), rng.choice(cr, k // 2, replace=False)
                        th = youden(np.r_[a, b], np.r_[np.ones(k // 2), np.zeros(k // 2)])
                        f.append((neg > th).mean())
                        t_.append((pos > th).mean())
                    rows.append(dict(base, policy=f"P4-{k}", fpr=np.mean(f), tpr=np.mean(t_),
                                     fpr_p90=np.quantile(f, 0.9), tpr_p10=np.quantile(t_, 0.1)))
        print("policies", system, flush=True)
    return pd.DataFrame(rows)


def mixed():
    import statsmodels.formula.api as smf
    c = pd.read_csv(OUT / "cells.csv")
    c = c[c.regime == "r1_lp7"].copy()
    c["logit"] = np.log(c.auroc.clip(1e-4, 1 - 1e-4) / (1 - c.auroc.clip(1e-4, 1 - 1e-4)))
    c["gen"] = c["shift"].isin(["gen", "joint"]).astype(int)
    c["real"] = c["shift"].isin(["real", "joint"]).astype(int)
    rows = []
    for system, g in c.groupby("system"):
        m = smf.mixedlm("logit ~ gen * real", g, groups="train", re_formula="1",
                        vc_formula={"test": "0 + C(test)"}).fit(reml=True)
        ci = m.conf_int()
        for term in ["gen", "real", "gen:real"]:
            rows.append(dict(system=system, term=term, coef=m.params[term], lo=ci.loc[term, 0], hi=ci.loc[term, 1]))
        rows.append(dict(system=system, term="var_train", coef=float(m.cov_re.iloc[0, 0])))
        rows.append(dict(system=system, term="var_test", coef=float(m.vcomp[0])))
        rows.append(dict(system=system, term="var_resid", coef=float(m.scale)))
    return pd.DataFrame(rows)


def main():
    open_test("an_extra.py")
    d = sample()
    meta = pd.read_csv(OUT / "eval_meta.csv")
    mixed().to_csv(OUT / "mixed_model.csv", index=False)
    pol = policies(meta)
    pol.to_csv(OUT / "policies.csv", index=False)
    print(pol.groupby(["policy", "shift"])[["fpr", "tpr"]].mean().round(3).unstack().to_string(), flush=True)
    null_task(d, meta).to_csv(OUT / "null_task.csv", index=False)


if __name__ == "__main__":
    main()
