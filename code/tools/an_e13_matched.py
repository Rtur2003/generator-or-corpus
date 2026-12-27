"""Is the gain of hard negatives more than a stricter threshold? (exploratory)

For every held-out tool and frozen-encoder system, the hard-negative detector of an_e12.remedy is compared with the base
detector (a) by the AUROC of human against generated probes, processed and clean, and (b) by the TPR at the same FPR: the base
threshold is raised until both detectors flag the same number of processed human probes.
Intervals: replicates of an_e12.boot_weights.
Output: e13_matched.csv, e13_matched_summary.csv.
Usage: python an_e13_matched.py
"""
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from an_common import FAKES, OUT, REALS, head, inputs, open_test, sample
from an_e12 import SSL_SYS, boot_weights, e12_inputs, rate, threshold
from an_e12_audio import CONDS, TOOLS


def auroc_boot(sh, sf_, wh, wf):
    """AUROC per replicate from integer weights; row 0 of the weights is the unweighted sample. Ties count one half."""
    s = np.r_[sh, sf_]
    u, inv = np.unique(s, return_inverse=True)
    h = np.zeros((len(wh), len(u)))
    f = np.zeros((len(wf), len(u)))
    for j, k in enumerate(inv[:len(sh)]):
        h[:, k] += wh[:, j]
    for j, k in enumerate(inv[len(sh):]):
        f[:, k] += wf[:, j]
    below = np.cumsum(h, 1) - h
    return (f * (below + 0.5 * h)).sum(1) / (h.sum(1) * f.sum(1))


def one(system):
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    trh = p[p.role == "train_human"]
    wh = np.vstack([np.ones(len(th)), boot_weights(th)])
    wf = np.vstack([np.ones(len(tf)), boot_weights(tf)])
    d = sample()
    tr = d[(d.partition == "train") & d.source.isin(FAKES + REALS)]
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)]
    base, t0 = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib"), threshold(system, "r1_lp7")
    x0, y0, xc = inputs(system, "r1_lp7", tr.id), tr.y.to_numpy(), inputs(system, "r1_lp7", cal.id)
    proc = {cd: e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in trh.id]) for cd in CONDS}
    ch, cf = inputs(system, "r1_lp7", th.id), inputs(system, "r1_lp7", tf.id)
    rows, boots = [], []
    for held in TOOLS:
        xs = [x0] + [proc[cd] for cd in CONDS if cd != held]
        ys = np.r_[y0, np.zeros(sum(len(v) for v in xs[1:]), dtype=y0.dtype)]
        hn = head(system).fit(np.concatenate(xs), ys)
        t1 = np.quantile(hn.decision_function(xc), 0.95)
        ph, pf = (e12_inputs(system, "r1_lp7", [f"{held}:{i}" for i in q.id]) for q in (th, tf))
        s = {k: h.decision_function(v) for k, (h, v) in dict(bh=(base, ph), bf=(base, pf), nh=(hn, ph), nf=(hn, pf),
             bch=(base, ch), bcf=(base, cf), nch=(hn, ch), ncf=(hn, cf)).items()}
        n_flag = int((s["nh"] > t1).sum())
        t_match = np.sort(s["bh"])[::-1][n_flag]          # n_flag probes lie strictly above this value
        b = dict(auc_base=auroc_boot(s["bh"], s["bf"], wh, wf), auc_hn=auroc_boot(s["nh"], s["nf"], wh, wf),
                 auc_base_clean=auroc_boot(s["bch"], s["bcf"], wh, wf), auc_hn_clean=auroc_boot(s["nch"], s["ncf"], wh, wf),
                 tpr_base=rate(s["bf"] > t0, wf), tpr_match=rate(s["bf"] > t_match, wf), tpr_hn=rate(s["nf"] > t1, wf),
                 tpr_match_clean=rate(s["bcf"] > t_match, wf), tpr_hn_clean=rate(s["ncf"] > t1, wf))
        boots.append(b)
        rows.append(dict(system=system, held_out=held, fpr_base=(s["bh"] > t0).mean(), fpr_hn=(s["nh"] > t1).mean(),
                         fpr_match=(s["bh"] > t_match).mean(), **{k: v[0] for k, v in b.items()}))
    return rows, boots


def main():
    open_test("an_e13_matched.py")
    res = Parallel(n_jobs=4)(delayed(one)(s) for s in SSL_SYS)
    r = pd.DataFrame([x for rows, _ in res for x in rows])
    r.to_csv(OUT / "e13_matched.csv", index=False)
    summ = []
    groups = {"all": SSL_SYS, "S5 S6 S8": ["S5", "S6", "S8"], **{s: [s] for s in SSL_SYS}}
    for g, sel in groups.items():
        k = [i for i, s in enumerate(SSL_SYS) if s in sel]
        m = {c: np.mean([[b[c] for b in res[i][1]] for i in k], axis=(0, 1)) for c in res[0][1][0]}
        for name, v in [("auc_gain", m["auc_hn"] - m["auc_base"]), ("auc_gain_clean", m["auc_hn_clean"] - m["auc_base_clean"]),
                        ("tpr_gain_matched", m["tpr_hn"] - m["tpr_match"]),
                        ("tpr_gain_matched_clean", m["tpr_hn_clean"] - m["tpr_match_clean"])]:
            summ.append(dict(systems=g, measure=name, stat=v[0], ci_lo=np.quantile(v[1:], .025), ci_hi=np.quantile(v[1:], .975)))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "e13_matched_summary.csv", index=False)
    print(r.groupby("system").mean(numeric_only=True).round(4).to_string())
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
