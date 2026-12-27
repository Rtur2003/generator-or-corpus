"""Processing audit and hard-negative remedy: tests H9a, H9b and H10a, interval of H10b (registration, sections 5, 9.6, 9.7).

Threshold: 5% FPR on the clean calibration human clips of FMA and MTG-Jamendo. Intervals and p-values: 2,000 replicates that
resample probes (one per lineage group) within each source, seed 20261216, the same for every system and condition.
Input: pooled heads and scores of an_grid.py, embeddings of the processed probes.
Output: e12_conditions.csv, e13_remedy.csv, tests_e12.csv.
Usage: python an_e12.py
"""
import joblib
import numpy as np
import pandas as pd

from an_common import FEAT, FAKES, OUT, REALS, SSL, head, inputs, layers, open_test, sample
from an_e12_audio import CODECS, CONDS, TOOLS

B, SEED, MARGIN = 2000, 20261216, 0.01
SSL_SYS = ["S5", "S6", "S8", "S9"]
DELIVERY = ["mp3_64", "mp3_128", "aac_128", "opus_64"]
FAMILIES = {"lossy": [c for c in CODECS if c.split("_")[0] in ("mp3", "aac", "opus")],
            "neural": [c for c in CODECS if c.startswith(("encodec", "dac"))]}


def e12_inputs(system, regime, keys):
    name = f"e12_{SSL[system]}_{regime}"
    e = np.load(FEAT / f"{name}.npy", mmap_mode="r")
    idx = pd.read_csv(FEAT / f"{name}_index.csv").id
    pos = pd.Series(np.arange(len(idx)), index=idx).reindex(keys).to_numpy()
    assert not pd.isna(pos).any(), f"missing rows in {name}"
    return np.asarray(e[pos.astype(int), 0 if system == "S9" else layers()[system], :], dtype=np.float32)


def boot_weights(probes):
    rng = np.random.default_rng(SEED)
    w = np.zeros((B, len(probes)), dtype=np.uint8)
    for _, s in probes.groupby("source"):
        ix = s.index.to_numpy()
        for b in range(B):
            w[b, ix] = np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix))
    return w


def rate(hit, w):
    return (w * hit).sum(1) / np.maximum(w.sum(1), 1)


def pval(v, null_side):
    return (1 + int(null_side(v).sum())) / (B + 1)


def threshold(system, regime):
    z = np.load(OUT / f"scores_{system}_{regime}.npz", allow_pickle=True)
    meta = pd.read_csv(OUT / "eval_meta.csv")
    s = z["scores"][list(z["pairs"]).index("pooled")]
    return np.quantile(s[((meta.partition == "calibration") & meta.source.isin(REALS)).to_numpy()], 0.95)


def main():
    open_test("an_e12.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    Wh = boot_weights(th)
    rows, fpr_boot = [], {}
    for system in SSL_SYS:
        for regime in ("r1_lp7", "r0"):
            h = joblib.load(OUT / "models" / f"{system}_{regime}_pooled.joblib")
            t = threshold(system, regime)
            clean_h = h.decision_function(inputs(system, regime, th.id))
            clean_f = h.decision_function(inputs(system, regime, tf.id)) if regime == "r1_lp7" else None
            for cond in ["clean"] + CONDS:
                if cond == "clean":
                    sh, sf_ = clean_h, clean_f
                else:
                    sh = h.decision_function(e12_inputs(system, regime, [f"{cond}:{i}" for i in th.id]))
                    sf_ = (h.decision_function(e12_inputs(system, regime, [f"{cond}:{i}" for i in tf.id]))
                           if regime == "r1_lp7" else None)
                hit = (sh > t).astype(np.float32)
                fb = rate(hit, Wh)
                fpr_boot[(system, regime, cond)] = fb
                worst = th.assign(h=hit).groupby("source").h.mean()
                rows.append(dict(system=system, regime=regime, condition=cond, fpr=hit.mean(), fpr_lo=np.quantile(fb, .025),
                                 fpr_hi=np.quantile(fb, .975), flip=((sh > t) & (clean_h <= t)).mean(),
                                 logit_shift=float(np.mean(sh - clean_h)), worst_source=worst.idxmax(),
                                 worst_fpr=worst.max(), tpr_fake=np.nan if sf_ is None else float((sf_ > t).mean())))
            print(system, regime, "done", flush=True)
    cond_t = pd.DataFrame(rows)
    cond_t.to_csv(OUT / "e12_conditions.csv", index=False)

    tests = []
    d = np.mean([fpr_boot[(s, "r1_lp7", "encodec_1.5")] - fpr_boot[(s, "r1_lp7", "encodec_24")] for s in SSL_SYS], axis=0)
    c = cond_t[cond_t.regime == "r1_lp7"].set_index(["system", "condition"]).fpr
    st = np.mean([c[(s, "encodec_1.5")] - c[(s, "encodec_24")] for s in SSL_SYS])
    tests.append(dict(test="H9a", stat=st, ci_lo=np.quantile(d, .025), ci_hi=np.quantile(d, .975), p=pval(d, lambda v: v <= 0)))
    ps = []
    for s in SSL_SYS:
        for cd in DELIVERY:
            dd = fpr_boot[(s, "r1_lp7", cd)] - fpr_boot[(s, "r1_lp7", "clean")]
            pp = max(pval(dd, lambda v: v <= -MARGIN), pval(dd, lambda v: v >= MARGIN))
            ps.append(pp)
            tests.append(dict(test=f"H9b_{s}_{cd}", stat=c[(s, cd)] - c[(s, "clean")], ci_lo=np.quantile(dd, .025),
                              ci_hi=np.quantile(dd, .975), p=pp))
    tests.append(dict(test="H9b", stat=np.nan, p=max(ps)))

    tests += remedy(p, th, Wh, fpr_boot)
    t = pd.DataFrame(tests)
    t.to_csv(OUT / "tests_e12.csv", index=False)
    print(t.to_string(index=False))


def remedy(p, th, Wh, fpr_boot):
    """Hard negatives from the processed human training probes; leave-one-condition-out over the tools (H10a) and
    leave-one-family-out over the codecs (H10b, interval only)."""
    d = sample()
    tr = d[(d.partition == "train") & d.source.isin(FAKES + REALS)]
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)]
    trh = p[p.role == "train_human"]
    out, diffs, fam = [], [], {}
    for system in SSL_SYS:
        x0, y0 = inputs(system, "r1_lp7", tr.id), tr.y.to_numpy()
        xc = inputs(system, "r1_lp7", cal.id)
        proc = {cd: e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in trh.id]) for cd in CONDS}
        held_sets = [(cd, [cd]) for cd in TOOLS] + [(f"family_{k}", v) for k, v in FAMILIES.items()]
        for name, held in held_sets:
            xs = [x0] + [proc[cd] for cd in CONDS if cd not in held]
            ys = np.r_[y0, np.zeros(sum(len(v) for v in xs[1:]), dtype=y0.dtype)]
            h = head(system).fit(np.concatenate(xs), ys)
            t = np.quantile(h.decision_function(xc), 0.95)
            for cd in held:
                sh = h.decision_function(e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in th.id]))
                hit = (sh > t).astype(np.float32)
                gain = fpr_boot[(system, "r1_lp7", cd)] - rate(hit, Wh)
                out.append(dict(system=system, held_out=name, condition=cd, fpr_hn=hit.mean(), gain=float(np.median(gain))))
                (diffs if not name.startswith("family") else fam.setdefault(name, [])).append(gain)
            print(system, name, flush=True)
    pd.DataFrame(out).to_csv(OUT / "e13_remedy.csv", index=False)
    g = np.mean(diffs, axis=0)
    res = [dict(test="H10a", stat=float(np.mean(g)), ci_lo=np.quantile(g, .025), ci_hi=np.quantile(g, .975),
                p=pval(g, lambda v: v <= 0))]
    for name, v in fam.items():
        m = np.mean(v, axis=0)
        res.append(dict(test=f"H10b_{name}", stat=float(np.mean(m)), ci_lo=np.quantile(m, .025), ci_hi=np.quantile(m, .975),
                        p=np.nan))
    return res


if __name__ == "__main__":
    main()
