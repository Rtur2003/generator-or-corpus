"""Hard negatives with whole tool families held out (exploratory).

H10a holds out one condition at a time, so a held-out pitch shift still has other pitch shifts in training. Here the detector
sees no condition of the held-out family: pitch, tempo, band limiting, mastering, reverb, or all twelve tools at once.
Per family: FPR of the human test probes with and without hard negatives, mean over the conditions of the family and the four
frozen-encoder systems. Intervals: replicates of an_e12.boot_weights.
Output: e13_family.csv.
Usage: python an_e13_family.py
"""
import joblib
import numpy as np
import pandas as pd

from an_common import FAKES, OUT, REALS, head, inputs, open_test, sample
from an_e12 import SSL_SYS, boot_weights, e12_inputs, rate, threshold
from an_e12_audio import CONDS, TOOLS

TOOL_FAMILIES = {"pitch": ["pitch_up1", "pitch_up2", "pitch_dn2"], "tempo": ["stretch_0.9", "stretch_1.1"],
                 "band": ["lp8k", "lp16k", "bw12k", "lofi"], "mastering": ["master", "lufs_m14"], "reverb": ["reverb"],
                 "all tools": list(TOOLS)}


def main():
    open_test("an_e13_family.py")
    assert sorted(sum(list(TOOL_FAMILIES.values())[:-1], [])) == sorted(TOOLS)
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    trh = p[p.role == "train_human"]
    Wh = boot_weights(th)
    d = sample()
    tr = d[(d.partition == "train") & d.source.isin(FAKES + REALS)]
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)]
    acc = {}
    for system in SSL_SYS:
        base = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
        t0 = threshold(system, "r1_lp7")
        x0, y0 = inputs(system, "r1_lp7", tr.id), tr.y.to_numpy()
        xc = inputs(system, "r1_lp7", cal.id)
        proc = {cd: e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in trh.id]) for cd in CONDS}
        test = {cd: e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in th.id]) for cd in TOOLS}
        for fam, held in TOOL_FAMILIES.items():
            xs = [x0] + [proc[cd] for cd in CONDS if cd not in held]
            ys = np.r_[y0, np.zeros(sum(len(v) for v in xs[1:]), dtype=y0.dtype)]
            h = head(system).fit(np.concatenate(xs), ys)
            t = np.quantile(h.decision_function(xc), 0.95)
            for cd in held:
                hb = (base.decision_function(test[cd]) > t0).astype(np.float32)
                hh = (h.decision_function(test[cd]) > t).astype(np.float32)
                acc.setdefault(fam, []).append((rate(hb, Wh), rate(hh, Wh), hb.mean(), hh.mean()))
            print(system, fam, flush=True)
    rows = []
    for fam, v in acc.items():
        b, hn = np.mean([x[0] for x in v], 0), np.mean([x[1] for x in v], 0)
        g = b - hn
        rows.append(dict(family=fam, n_conditions=len(TOOL_FAMILIES[fam]), fpr_base=np.mean([x[2] for x in v]),
                         fpr_hn=np.mean([x[3] for x in v]), gain=float(np.mean(g)), gain_lo=np.quantile(g, .025),
                         gain_hi=np.quantile(g, .975)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "e13_family.csv", index=False)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
