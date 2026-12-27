"""Intervals for the mixed model of an_extra.py, R1+lp7, systems S1, S5, S6, S8 and S9.

Three 95% intervals per fixed effect:
  wald     from the fitted model.
  cluster  percentiles over 2,000 replicates; each one recomputes every cell AUROC with the lineage-group weights of
           an_metrics.py and refits the model.
  param    percentiles over 2,000 data sets simulated from the fitted model.
Blocks of the output: logit (coefficients), logit_implied_auroc (losses at the fitted in-domain logit, on the AUROC scale),
auroc (mean AUROC loss per shift type and share of the generator in the joint loss), crossed (crossed instead of nested
random effects for training and test pair; point values and Wald intervals only).
Output: mixed_model_boot.csv.
Usage: python an_mixed_boot.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
import statsmodels.formula.api as smf
from statsmodels.regression.mixed_linear_model import MixedLM, VCSpec

from an_common import OUT, open_test
from an_metrics import B, point, wauc

SYSTEMS = ["S1", "S5", "S6", "S8", "S9"]
REGIME = "r1_lp7"
NSIM, SEED, EPS = 2000, 20261217, 1e-4
COEFS = ["Intercept", "gen", "real", "gen:real"]
SHIFTS = ["in", "gen", "real", "joint"]


def prep(c):
    l = c.auroc.clip(EPS, 1 - EPS)
    return c.assign(logit=np.log(l / (1 - l)), gen=c["shift"].isin(["gen", "joint"]).astype(int),
                    real=c["shift"].isin(["real", "joint"]).astype(int))


def fit_formula(df, y, crossed=False):
    d = df.assign(logit=y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if crossed:
            return smf.mixedlm("logit ~ gen * real", d.assign(one=1), groups="one",
                               vc_formula={"train": "0 + C(train)", "test": "0 + C(test)"}).fit(reml=True)
        return smf.mixedlm("logit ~ gen * real", d, groups="train", re_formula="1",
                           vc_formula={"test": "0 + C(test)"}).fit(reml=True)


def design(gen, real, train, test):
    n = len(gen)
    X = np.column_stack([np.ones(n), gen, real, gen * real]).astype(float)
    codes = pd.factorize(pd.Series(train), sort=True)[0]
    levels = sorted(set(test))
    T = (np.asarray(test)[:, None] == np.array(levels)[None, :]).astype(float)
    ng = codes.max() + 1
    vc = VCSpec(["test"], [[levels] * ng], [[T[codes == g] for g in range(ng)]])
    return X, codes, vc


def child(inp, out, key):
    z = np.load(inp, allow_pickle=True)
    X, codes, vc = design(z["gen"], z["real"], z["train"], z["test"])
    rows = []
    for y in z[key]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = MixedLM(y, X, codes, exog_re=np.ones((len(y), 1)), exog_vc=vc).fit(reml=True)
            rows.append(np.r_[m.fe_params, float(m.converged)])
        except Exception:
            rows.append(np.full(len(COEFS) + 1, np.nan))
    np.save(out, np.array(rows))


def pct(v):
    v = v[~np.isnan(v)]
    return np.quantile(v, 0.025), np.quantile(v, 0.975), len(v)


def main():
    open_test("an_mixed_boot.py")
    meta = pd.read_csv(OUT / "eval_meta.csv")
    test = meta[meta.partition == "test"].reset_index()
    W = np.load(OUT / "boot_weights.npy")
    assert W.shape == (B, len(test)), W.shape
    cells = pd.read_csv(OUT / "cells.csv")
    cells = cells[(cells.regime == REGIME) & cells.system.isin(SYSTEMS)]
    rng = np.random.default_rng(SEED)
    tmp = Path(tempfile.mkdtemp(prefix="mixboot_"))
    rows, info, jobs = [], {}, []
    for system in SYSTEMS:
        c = cells[cells.system == system].reset_index(drop=True)
        z = np.load(OUT / f"scores_{system}_{REGIME}.npz", allow_pickle=True)
        assert (z["ids"] == meta.id.to_numpy()).all()
        names = list(z["pairs"])
        boot = {}
        for r in c.itertuples():
            te = r.test.split("|")
            s = z["scores"][names.index(r.train)]
            st = s[test["index"].to_numpy()]
            ip = np.flatnonzero(test.source.to_numpy() == te[0])
            ineg = np.flatnonzero(test.source.to_numpy() == te[1])
            assert abs(point(st[ip], st[ineg])[0] - r.auroc) < 1e-9, (system, r.train, r.test)
            boot[(r.train, r.test)] = wauc(st[ip], st[ineg], W[:, ip], W[:, ineg])
        Bm = np.stack([boot[(r.train, r.test)] for r in c.itertuples()], axis=1)
        print(system, "cells reproduced", flush=True)

        df = prep(c)
        m0 = fit_formula(df, df.logit)
        X = np.column_stack([np.ones(len(df)), df.gen, df.real, df.gen * df.real])
        codes = pd.factorize(df.train)[0]
        n, ntr = len(df), codes.max() + 1
        sd_tr, sd_te, sd_e = np.sqrt(m0.cov_re.iloc[0, 0]), np.sqrt(m0.vcomp[0]), np.sqrt(m0.scale)
        sim = X @ m0.fe_params[COEFS].to_numpy() + rng.normal(0, sd_tr, (NSIM, ntr))[:, codes] \
            + rng.normal(0, sd_te, (NSIM, n)) + rng.normal(0, sd_e, (NSIM, n))
        Bc = np.clip(Bm, EPS, 1 - EPS)
        inp = tmp / f"{system}.npz"
        np.savez(inp, gen=df.gen.to_numpy(), real=df.real.to_numpy(), train=df.train.to_numpy(),
                 test=df.test.to_numpy(), cluster=np.log(Bc / (1 - Bc)), param=sim)
        for key in ["cluster", "param"]:
            jobs.append((system, key, inp, tmp / f"{system}_{key}.npy"))
        info[system] = dict(m0=m0, Bm=Bm, c=c, mc=fit_formula(df, df.logit, crossed=True))

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs = [subprocess.Popen([sys.executable, "-X", "utf8", __file__, "--child", str(inp), str(outp), key], env=env)
             for system, key, inp, outp in jobs]
    for p in procs:
        assert p.wait() == 0, "refit child failed"
    got = {(s, k): np.load(outp) for s, k, _, outp in jobs}
    shutil.rmtree(tmp, ignore_errors=True)

    for system in SYSTEMS:
        m0, Bm, c, mc = info[system]["m0"], info[system]["Bm"], info[system]["c"], info[system]["mc"]
        fe, ci = m0.fe_params[COEFS], m0.conf_int()
        cl, pa = got[(system, "cluster")], got[(system, "param")]
        for term in ["gen", "real", "gen:real"]:
            j = COEFS.index(term)
            lo, hi, nc = pct(cl[:, j])
            plo, phi, npar = pct(pa[:, j])
            rows.append(dict(block="logit", system=system, term=term, estimate=fe[term], wald_lo=ci.loc[term, 0],
                             wald_hi=ci.loc[term, 1], cluster_lo=lo, cluster_hi=hi, param_lo=plo, param_hi=phi,
                             n_cluster=nc, n_param=npar))
        ci_c = mc.conf_int()
        for term in ["gen", "real", "gen:real"]:
            rows.append(dict(block="crossed", system=system, term=term, estimate=mc.fe_params[term],
                             wald_lo=ci_c.loc[term, 0], wald_hi=ci_c.loc[term, 1]))
        icpt = fe["Intercept"]
        for term, col in [("loss_gen", 1), ("loss_real", 2)]:
            est = expit(icpt) - expit(icpt + fe[COEFS[col]])
            v_cl = expit(cl[:, 0]) - expit(cl[:, 0] + cl[:, col])
            v_pa = expit(pa[:, 0]) - expit(pa[:, 0] + pa[:, col])
            lo, hi, nc = pct(v_cl)
            plo, phi, npar = pct(v_pa)
            rows.append(dict(block="logit_implied_auroc", system=system, term=term, estimate=est, cluster_lo=lo,
                             cluster_hi=hi, param_lo=plo, param_hi=phi, n_cluster=nc, n_param=npar))
        kinds = {k: c["shift"].to_numpy() == k for k in SHIFTS}
        loss = {k: Bm[:, kinds["in"]].mean(1) - Bm[:, kinds[k]].mean(1) for k in ["gen", "real", "joint"]}
        loss["share"] = loss["gen"] / loss["joint"]
        pm = {k: c[c["shift"] == k].auroc.mean() for k in SHIFTS}
        pt = {"gen": pm["in"] - pm["gen"], "real": pm["in"] - pm["real"], "joint": pm["in"] - pm["joint"]}
        pt["share"] = pt["gen"] / pt["joint"]
        for k in ["gen", "real", "joint", "share"]:
            lo, hi, nc = pct(loss[k])
            rows.append(dict(block="auroc", system=system, term=f"loss_{k}", estimate=pt[k], cluster_lo=lo,
                             cluster_hi=hi, n_cluster=nc))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mixed_model_boot.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        main()
