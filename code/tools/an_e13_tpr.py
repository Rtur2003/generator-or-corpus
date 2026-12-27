"""TPR cost of hard negatives (exploratory).

TPR of the generated test probes under the base detector minus the TPR under the hard-negative detectors of an_e12.remedy, on
clean audio and under each held-out condition. fpr_hn repeats the value of e13_remedy.csv as a check. Replicates as in an_e12.py.
Output: e13_tpr.csv (one row per system, held-out set and condition), e13_tpr_summary.csv.
Usage: python an_e13_tpr.py
"""
import joblib
import numpy as np
import pandas as pd

from an_common import OUT, REALS, FAKES, head, inputs, open_test, sample
from an_e12 import FAMILIES, SSL_SYS, boot_weights, e12_inputs, rate, threshold
from an_e12_audio import CONDS, TOOLS


def main():
    open_test("an_e13_tpr.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    trh = p[p.role == "train_human"]
    Wf = boot_weights(tf)
    d = sample()
    tr = d[(d.partition == "train") & d.source.isin(FAKES + REALS)]
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)]
    ref = pd.read_csv(OUT / "e13_remedy.csv").set_index(["system", "held_out", "condition"]).fpr_hn
    rows, boots = [], {}
    for system in SSL_SYS:
        def fake_x(cd):
            return inputs(system, "r1_lp7", tf.id) if cd == "clean" else e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in tf.id])

        base = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
        tb = threshold(system, "r1_lp7")
        xf = {cd: fake_x(cd) for cd in ["clean"] + CONDS}
        base_hit = {cd: (base.decision_function(x) > tb).astype(np.float32) for cd, x in xf.items()}
        xh_clean = inputs(system, "r1_lp7", th.id)
        x0, y0 = inputs(system, "r1_lp7", tr.id), tr.y.to_numpy()
        xc = inputs(system, "r1_lp7", cal.id)
        proc = {cd: e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in trh.id]) for cd in CONDS}
        held_sets = [(cd, [cd]) for cd in TOOLS] + [(f"family_{k}", v) for k, v in FAMILIES.items()]
        for name, held in held_sets:
            xs = [x0] + [proc[cd] for cd in CONDS if cd not in held]
            ys = np.r_[y0, np.zeros(sum(len(v) for v in xs[1:]), dtype=y0.dtype)]
            h = head(system).fit(np.concatenate(xs), ys)
            t = np.quantile(h.decision_function(xc), 0.95)
            hn_clean = (h.decision_function(xf["clean"]) > t).astype(np.float32)
            cc = rate(base_hit["clean"], Wf) - rate(hn_clean, Wf)
            fpr_clean = float((h.decision_function(xh_clean) > t).mean())
            for cd in held:
                fpr_hn = float((h.decision_function(e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in th.id])) > t).mean())
                hit = (h.decision_function(xf[cd]) > t).astype(np.float32)
                c = rate(base_hit[cd], Wf) - rate(hit, Wf)
                boots[(system, name, cd)] = (c, cc)
                rows.append(dict(system=system, held_out=name, condition=cd, fpr_hn=fpr_hn,
                                 fpr_hn_check=fpr_hn - ref[(system, name, cd)], fpr_hn_clean=fpr_clean,
                                 tpr_base=float(base_hit[cd].mean()), tpr_hn=float(hit.mean()),
                                 cost=float(base_hit[cd].mean() - hit.mean()), cost_lo=np.quantile(c, .025),
                                 cost_hi=np.quantile(c, .975), tpr_base_clean=float(base_hit["clean"].mean()),
                                 tpr_hn_clean=float(hn_clean.mean()),
                                 cost_clean=float(base_hit["clean"].mean() - hn_clean.mean()),
                                 cost_clean_lo=np.quantile(cc, .025), cost_clean_hi=np.quantile(cc, .975)))
            print(system, name, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e13_tpr.csv", index=False)

    summ = []
    for name, sel in [("tools", lambda k: not k[1].startswith("family"))] + \
                     [(f"family_{f}", lambda k, f=f: k[1] == f"family_{f}") for f in FAMILIES]:
        keys = [k for k in boots if sel(k)]
        for what, j in [("cost_held_out", 0), ("cost_clean", 1)]:
            # mean over the held-out conditions of a system, then over systems, as for H10a
            b = np.mean([np.mean([boots[k][j] for k in keys if k[0] == s], axis=0) for s in SSL_SYS], axis=0)
            st = out[[sel((r.system, r.held_out)) for r in out.itertuples()]]
            st = st.groupby("system")["cost" if j == 0 else "cost_clean"].mean().mean()
            summ.append(dict(set=name, measure=what, stat=float(st), ci_lo=np.quantile(b, .025), ci_hi=np.quantile(b, .975)))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "e13_tpr_summary.csv", index=False)
    print(s.to_string(index=False))
    print("max |fpr_hn - e13_remedy|", float(out.fpr_hn_check.abs().max()))


if __name__ == "__main__":
    main()
