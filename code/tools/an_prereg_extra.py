"""Registered secondary items (registration, sections 8, 9.2 and 9.4).

s0      S0 with the logistic head under R0, AUROC on the full test partitions; number of non-finite inputs per system.
hn SYS  hits per probe of the hard-negative detectors of one system for the twelve held-out tools, as in an_e12.remedy.
tests   H9a, H9b and H10a without the probes that belong to the bandwidth check. First reproduces tests_e12.csv with all
        probes.
Output: s0_logistic_cells.csv, nonfinite_inputs.csv, tests_e12_no_lowpass.csv.
Usage: python an_prereg_extra.py s0 | hn S5 | tests   (hn once per system, before tests)
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import FAKES, OUT, PAIRS, REALS, head, inputs, lr_head, open_test, sample
from an_e12 import CONDS, DELIVERY, MARGIN, SSL_SYS, TOOLS, boot_weights, e12_inputs, pval, rate, threshold
from paths import AUDIT

CHECK = AUDIT / "lowpass_check.csv"


def probes(role):
    p = pd.read_csv(OUT / "e12_probes.csv")
    return p[p.role == role].reset_index(drop=True)


def s0():
    d = sample()
    y = d.y.to_numpy()
    x = inputs("S0", "r0", d.id)
    rows = []
    for fi, ri in PAIRS:
        m = ((d.partition == "train") & d.source.isin([fi, ri])).to_numpy()
        h = lr_head().fit(x[m], y[m])
        for fk, rl in PAIRS:
            k = ((d.partition == "test") & d.source.isin([fk, rl])).to_numpy()
            shift = {(1, 1): "in", (0, 1): "gen", (1, 0): "real", (0, 0): "joint"}[(int(fi == fk), int(ri == rl))]
            rows.append(dict(train=f"{fi}|{ri}", test=f"{fk}|{rl}", shift=shift,
                             auroc=roc_auc_score(y[k], h.decision_function(x[k]))))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "s0_logistic_cells.csv", index=False)
    print(r.groupby("shift").auroc.agg(["mean", "min", "max"]).round(4).to_string())
    n = [dict(system=s, regime=g, rows=len(d), rows_nonfinite=int((~np.isfinite(v)).any(1).sum()),
              values_nonfinite=int((~np.isfinite(v)).sum()))
         for s, g in [("S0", "r0")] + [(s, g) for s in ["S1"] + SSL_SYS for g in ("r0", "r1_lp7")]
         for v in [inputs(s, g, d.id)]]
    pd.DataFrame(n).to_csv(OUT / "nonfinite_inputs.csv", index=False)
    print(pd.DataFrame(n).to_string(index=False))


def hn(system):
    d = sample()
    tr = d[(d.partition == "train") & d.source.isin(FAKES + REALS)]
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)]
    trh, th = probes("train_human"), probes("test_human")
    x0, y0, xc = inputs(system, "r1_lp7", tr.id), tr.y.to_numpy(), inputs(system, "r1_lp7", cal.id)
    proc = {c: e12_inputs(system, "r1_lp7", [f"{c}:{i}" for i in trh.id]) for c in CONDS}
    hits = {}
    for held in TOOLS:
        xs = [x0] + [proc[c] for c in CONDS if c != held]
        h = head(system).fit(np.concatenate(xs), np.r_[y0, np.zeros(sum(map(len, xs[1:])), dtype=y0.dtype)])
        t = np.quantile(h.decision_function(xc), 0.95)
        hits[held] = h.decision_function(e12_inputs(system, "r1_lp7", [f"{held}:{i}" for i in th.id])) > t
        print(system, held, round(float(hits[held].mean()), 4), flush=True)
    np.savez_compressed(OUT / f"hn_hits_{system}.npz", **hits)


def base_hits(th):
    out = {}
    for s in SSL_SYS:
        h, t = joblib.load(OUT / "models" / f"{s}_r1_lp7_pooled.joblib"), threshold(s, "r1_lp7")
        out[s, "clean"] = h.decision_function(inputs(s, "r1_lp7", th.id)) > t
        for c in TOOLS + DELIVERY + ["encodec_24", "encodec_1.5"]:
            out[s, c] = h.decision_function(e12_inputs(s, "r1_lp7", [f"{c}:{i}" for i in th.id])) > t
    return out


def run_tests(th, base, hard, keep):
    w = boot_weights(th[keep].reset_index(drop=True))
    b = {k: rate(v[keep].astype(np.float32), w) for k, v in base.items()}
    m = {k: v[keep].mean() for k, v in base.items()}
    ci = lambda v: dict(ci_lo=np.quantile(v, .025), ci_hi=np.quantile(v, .975))
    v = np.mean([b[s, "encodec_1.5"] - b[s, "encodec_24"] for s in SSL_SYS], axis=0)
    rows = [dict(test="H9a", stat=np.mean([m[s, "encodec_1.5"] - m[s, "encodec_24"] for s in SSL_SYS]), **ci(v),
                 p=pval(v, lambda z: z <= 0))]
    ps = [max(pval(z, lambda q: q <= -MARGIN), pval(z, lambda q: q >= MARGIN))
          for s in SSL_SYS for c in DELIVERY for z in [b[s, c] - b[s, "clean"]]]
    rows.append(dict(test="H9b", stat=sum(p <= 0.05 for p in ps), p=max(ps)))
    g = np.mean([b[s, c] - rate(hard[s][c][keep].astype(np.float32), w) for s in SSL_SYS for c in TOOLS], axis=0)
    rows.append(dict(test="H10a", stat=g.mean(), **ci(g), p=pval(g, lambda z: z <= 0)))
    return pd.DataFrame(rows).set_index("test")


def tests():
    th = probes("test_human")
    base, hard = base_hits(th), {s: dict(np.load(OUT / f"hn_hits_{s}.npz")) for s in SSL_SYS}
    full = run_tests(th, base, hard, np.ones(len(th), bool))
    ref = pd.read_csv(OUT / "tests_e12.csv").set_index("test").loc[full.index]
    print(full.round(4).to_string(), ref[["stat", "ci_lo", "ci_hi", "p"]].round(4).to_string(), sep="\n")
    assert np.allclose(full.loc[["H9a", "H10a"], ["stat", "ci_lo", "ci_hi", "p"]].astype(float),
                       ref.loc[["H9a", "H10a"], ["stat", "ci_lo", "ci_hi", "p"]].astype(float), atol=2e-3)
    keep = ~th.id.isin(pd.read_csv(CHECK).id).to_numpy()
    r = run_tests(th, base, hard, keep).assign(probes=int(keep.sum()))
    r.to_csv(OUT / "tests_e12_no_lowpass.csv")
    print(r.round(4).to_string())
    for s in SSL_SYS:
        (OUT / f"hn_hits_{s}.npz").unlink()


if __name__ == "__main__":
    open_test("an_prereg_extra.py")
    {"s0": s0, "hn": lambda: hn(sys.argv[2]), "tests": tests}[sys.argv[1]]()
