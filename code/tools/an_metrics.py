"""AUROC of every grid cell and the registered tests H1, H3, H4a and H4b (registration, sections 5 and 9.3 to 9.5).

Point value of a cell: mean AUROC over 20 class-balanced draws of min(500, smaller class) windows per class (seeds 0 to 19).
Intervals and p-values: 2,000 replicates that resample lineage groups within each test source (seed 20261215). All systems
share the replicates, and a replicate uses the group-weighted AUROC of the whole cell.
Output: cells.csv, h3_generators.csv, tests_grid.csv, boot_weights.npy (replicates x test windows).
Usage: python an_metrics.py [--exclude overlap | lowpass]
  overlap  leaves out the lineage groups shared with our earlier study
  lowpass  leaves out the windows of the bandwidth check (check_lowpass.py)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from an_common import OUT, PAIRS, open_test
from paths import AUDIT, CANON

B, DRAWS, CAP, SEED = 2000, 20, 500, 20261215
SSL_SYS = ["S5", "S6", "S8", "S9"]


def boot_weights(meta):
    rng = np.random.default_rng(SEED)
    w = np.zeros((B, len(meta)), dtype=np.uint8)
    for _, s in meta.groupby("source"):
        g = pd.factorize(s.group)[0]
        for b in range(B):
            c = np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1)
            w[b, s.index] = c[g]
    return w


def wauc(sp, sn, wp, wn):
    """Group-weighted AUROC per replicate: wp (B x nP), wn (B x nN) are window weights."""
    o = np.argsort(sn, kind="stable")
    sn, wn = sn[o], wn[:, o].astype(np.float32)
    cum = np.concatenate([np.zeros((wn.shape[0], 1), np.float32), np.cumsum(wn, axis=1)], axis=1)
    lt, le = np.searchsorted(sn, sp, "left"), np.searchsorted(sn, sp, "right")
    num = (wp * (cum[:, lt] + 0.5 * (cum[:, le] - cum[:, lt]))).sum(1)
    return num / (wp.sum(1) * cum[:, -1])


def point(sp, sn):
    n = min(CAP, len(sp), len(sn))
    vals = []
    for k in range(DRAWS):
        r = np.random.default_rng(k)
        a, b = r.choice(len(sp), n, replace=False), r.choice(len(sn), n, replace=False)
        vals.append(roc_auc_score(np.r_[np.ones(n), np.zeros(n)], np.r_[sp[a], sn[b]]))
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    fpr, tpr, _ = roc_curve(y, np.r_[sp, sn])
    eer = fpr[np.argmin(np.abs(fpr - (1 - tpr)))]
    return np.mean(vals), np.std(vals), np.interp(0.01, fpr, tpr), np.interp(0.05, fpr, tpr), eer


def shift(tr, te):
    (f, r), (f2, r2) = tr, te
    return {(True, True): "in", (False, True): "gen", (True, False): "real", (False, False): "joint"}[(f == f2, r == r2)]


def pval(stat_boot, null_side):
    return (1 + int(null_side(stat_boot).sum())) / (B + 1)


def main():
    excl = sys.argv[sys.argv.index("--exclude") + 1] if "--exclude" in sys.argv else ""
    sfx = f"_no_{excl}" if excl else ""
    open_test("an_metrics.py" + (f" --exclude {excl}" if excl else ""))
    meta = pd.read_csv(OUT / "eval_meta.csv")
    test = meta[meta.partition == "test"]
    if excl == "overlap":
        sp = pd.read_csv(CANON / "splits.csv", usecols=["id", "paper1_overlap"])
        test = test[~test.id.isin(sp[sp.paper1_overlap].id)]
    elif excl == "lowpass":
        test = test[~test.id.isin(pd.read_csv(AUDIT / "lowpass_check.csv").id)]
    elif excl:
        raise SystemExit(f"unknown exclusion {excl}")
    test = test.reset_index()
    print(f"test rows {len(test)}", flush=True)
    W = boot_weights(test)
    np.save(OUT / f"boot_weights{sfx}.npy", W)
    cells, gens, boots = [], [], {}
    runs = [("S0", "r0")] + [(s, r) for s in ["S1"] + SSL_SYS for r in ("r1_lp7", "r0")]
    for system, regime in runs:
        z = np.load(OUT / f"scores_{system}_{regime}.npz", allow_pickle=True)
        assert (z["ids"] == meta.id.to_numpy()).all()
        names = list(z["pairs"])
        for tr in PAIRS:
            s = z["scores"][names.index(f"{tr[0]}|{tr[1]}")]
            st = s[test["index"].to_numpy()]
            for te in PAIRS:
                ip, ineg = np.flatnonzero(test.source == te[0]), np.flatnonzero(test.source == te[1])
                if len(ip) == 0 or len(ineg) == 0:  # a source emptied by the exclusion (Echoes)
                    boots[(system, regime, tr, te)] = np.full(B, np.nan)
                    continue
                m, sd, t1, t5, eer = point(st[ip], st[ineg])
                bo = wauc(st[ip], st[ineg], W[:, ip], W[:, ineg])
                boots[(system, regime, tr, te)] = bo
                cells.append(dict(system=system, regime=regime, train=f"{tr[0]}|{tr[1]}", test=f"{te[0]}|{te[1]}",
                                  shift=shift(tr, te), auroc=m, draw_sd=sd, ci_lo=np.quantile(bo, 0.025),
                                  ci_hi=np.quantile(bo, 0.975), tpr_at_1fpr=t1, tpr_at_5fpr=t5, eer=eer))
            # H3: threshold at 5% FPR on the calibration human clips of the training pair
            cal = s[((meta.partition == "calibration") & (meta.source == tr[1])).to_numpy()]
            thr = np.quantile(cal, 0.95)
            held = test[(test.y == 1) & ~test.source.isin([tr[0]])]
            for (src, gen), g in held.groupby(["source", "generator"]):
                ix = g.index.to_numpy()
                hit = (st[ix] > thr).astype(np.float32)
                wb = W[:, ix].astype(np.float32)
                gens.append(dict(system=system, regime=regime, train=f"{tr[0]}|{tr[1]}", source=src, generator=gen,
                                 n=len(ix), tpr=hit.mean(), boot=(wb * hit).sum(1) / np.maximum(wb.sum(1), 1)))
    c = pd.DataFrame(cells)
    c.to_csv(OUT / f"cells{sfx}.csv", index=False)
    g = pd.DataFrame(gens)
    g.drop(columns="boot").to_csv(OUT / f"h3_generators{sfx}.csv", index=False)

    def mean_auc(system, regime, kind, boot):
        keys = [(tr, te) for tr in PAIRS for te in PAIRS if shift(tr, te) == kind]
        if boot:
            return np.nanmean([boots[(system, regime, tr, te)] for tr, te in keys], axis=0)
        sel = c[(c.system == system) & (c.regime == regime) & (c["shift"] == kind)]
        return sel.auroc.mean()

    def h1_gap(system, boot):
        a = mean_auc(system, "r1_lp7", "in", boot)
        return (a - mean_auc(system, "r1_lp7", "real", boot)) - (a - mean_auc(system, "r1_lp7", "gen", boot))

    tests = []
    st = h1_gap("S1", False) - np.mean([h1_gap(s, False) for s in SSL_SYS])
    bo = h1_gap("S1", True) - np.mean([h1_gap(s, True) for s in SSL_SYS], axis=0)
    tests.append(dict(test="H1", stat=st, ci_lo=np.quantile(bo, .025), ci_hi=np.quantile(bo, .975), p=pval(bo, lambda v: v <= 0)))
    ps = []
    for system in ["S1"] + SSL_SYS:
        gg = g[(g.system == system) & (g.regime == "r1_lp7")]
        mn = np.min(np.stack(gg.boot.to_list()), axis=0)
        ps.append(pval(mn, lambda v: v >= 0.5))
        tests.append(dict(test=f"H3_{system}", stat=gg.tpr.min(), ci_lo=np.quantile(mn, .025), ci_hi=np.quantile(mn, .975),
                          p=ps[-1]))
    tests.append(dict(test="H3", stat=np.nan, p=max(ps)))
    pp = []
    for tr in PAIRS:
        bo = boots[("S0", "r0", tr, tr)]
        if np.isnan(bo).all():
            continue
        pp.append(pval(bo, lambda v: v < 0.70))
        a = c[(c.system == "S0") & (c.train == f"{tr[0]}|{tr[1]}") & (c.test == f"{tr[0]}|{tr[1]}")].auroc.iloc[0]
        tests.append(dict(test=f"H4a_{tr[0]}|{tr[1]}", stat=a, ci_lo=np.quantile(bo, .025), ci_hi=np.quantile(bo, .975),
                          p=pp[-1]))
    tests.append(dict(test="H4a", stat=np.nan, p=min(1.0, 8 * min(pp))))
    st = mean_auc("S1", "r0", "in", False) - mean_auc("S1", "r1_lp7", "in", False)
    bo = mean_auc("S1", "r0", "in", True) - mean_auc("S1", "r1_lp7", "in", True)
    tests.append(dict(test="H4b", stat=st, ci_lo=np.quantile(bo, .025), ci_hi=np.quantile(bo, .975), p=pval(bo, lambda v: v <= 0)))
    t = pd.DataFrame(tests)
    t.to_csv(OUT / f"tests_grid{sfx}.csv", index=False)
    print(t.to_string(index=False))
    print(c.groupby(["system", "regime", "shift"]).auroc.mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
