"""Split-conformal and Mondrian thresholds on the processing audit (exploratory; registration, section 5), R1+lp7.

Threshold: the k-th smallest score of the calibration human clips of FMA and MTG-Jamendo, k = ceil((n + 1)(1 - alpha)). A group
with k > n has no threshold, and its probes are never flagged. Mondrian groups come from the manifest of the original file:
  channel    MP3 below 160 kbit/s, MP3 at 160 kbit/s or more, lossless
  bandwidth  below 11 kHz, 11 to 16 kHz, 16 kHz or more
Worst group: highest FPR over all groups with at least 20 human probes. Replicates as in an_e12.py.
Output: e14_thresholds.csv, e14_conditions.csv.
Usage: python an_e14.py
"""
import math

import joblib
import numpy as np
import pandas as pd

from an_common import CANON, OUT, REALS, inputs, open_test
from an_e12 import SSL_SYS, boot_weights, e12_inputs, rate
from an_e12_audio import CONDS

ALPHAS = [0.05, 0.01]
MIN_GROUP = 20


def groups(ids):
    m = pd.read_csv(CANON / "manifest.csv", usecols=["id", "src_format", "src_avg_kbps", "bw60_hz"]).set_index("id").loc[ids]
    mp3 = m.src_format.eq("MP3").to_numpy()
    ch = np.where(~mp3, "lossless", np.where(m.src_avg_kbps.to_numpy() < 160, "mp3_lt160", "mp3_ge160"))
    bw = np.select([m.bw60_hz.to_numpy() < 11000, m.bw60_hz.to_numpy() < 16000], ["bw_lt11k", "bw_11k_16k"], "bw_ge16k")
    return {"channel": ch, "bandwidth": bw}


def conformal(scores, alpha):
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    return n, k, (np.sort(scores)[k - 1] if k <= n else np.inf)


def main():
    open_test("an_e14.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    Wh, Wf = boot_weights(th), boot_weights(tf)
    inn = th.source.isin(REALS).to_numpy().astype(np.float32)
    meta = pd.read_csv(OUT / "eval_meta.csv")
    cmask = ((meta.partition == "calibration") & meta.source.isin(REALS)).to_numpy()
    gc, gh, gf = groups(meta.id[cmask]), groups(th.id), groups(tf.id)
    trows, crows = [], []
    for system in SSL_SYS:
        z = np.load(OUT / f"scores_{system}_r1_lp7.npz", allow_pickle=True)
        assert z["scores"].shape[1] == len(meta)
        sc = z["scores"][list(z["pairs"]).index("pooled")][cmask]
        h = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
        sh = {cd: h.decision_function(inputs(system, "r1_lp7", th.id) if cd == "clean" else
                                      e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in th.id])) for cd in ["clean"] + CONDS}
        sf = {cd: h.decision_function(inputs(system, "r1_lp7", tf.id) if cd == "clean" else
                                      e12_inputs(system, "r1_lp7", [f"{cd}:{i}" for i in tf.id])) for cd in ["clean"] + CONDS}
        for alpha in ALPHAS:
            for method in ["split", "mondrian_channel", "mondrian_bandwidth"]:
                if method == "split":
                    n, k, t = conformal(sc, alpha)
                    trows.append(dict(system=system, alpha=alpha, method=method, group="all", n_cal=n, k=k, threshold=t,
                                      finite=bool(np.isfinite(t))))
                    th_h, th_f = np.full(len(th), t), np.full(len(tf), t)
                else:
                    part = method.split("_")[1]
                    th_h, th_f = np.full(len(th), np.inf), np.full(len(tf), np.inf)
                    for g in sorted(set(gc[part]) | set(gh[part]) | set(gf[part])):
                        n, k, t = conformal(sc[gc[part] == g], alpha)
                        trows.append(dict(system=system, alpha=alpha, method=method, group=g, n_cal=n, k=k, threshold=t,
                                          finite=bool(np.isfinite(t))))
                        th_h[gh[part] == g], th_f[gf[part] == g] = t, t
                for cd in ["clean"] + CONDS:
                    hh = (sh[cd] > th_h).astype(np.float32)
                    hf = (sf[cd] > th_f).astype(np.float32)
                    fb, fi, tb = rate(hh, Wh), rate(hh * inn, Wh * inn.astype(np.uint8)), rate(hf, Wf)
                    wg = [(f"{part}:{g}", int((gh[part] == g).sum()), float(hh[gh[part] == g].mean()))
                          for part in gh for g in sorted(set(gh[part])) if (gh[part] == g).sum() >= MIN_GROUP]
                    worst = max(wg, key=lambda v: v[2])
                    crows.append(dict(system=system, alpha=alpha, method=method, condition=cd, fpr=float(hh.mean()),
                                      fpr_lo=np.quantile(fb, .025), fpr_hi=np.quantile(fb, .975),
                                      fpr_in=float(hh[inn == 1].mean()), fpr_in_lo=np.quantile(fi, .025),
                                      fpr_in_hi=np.quantile(fi, .975), worst_group=worst[0], worst_group_n=worst[1],
                                      worst_group_fpr=worst[2], tpr=float(hf.mean()), tpr_lo=np.quantile(tb, .025),
                                      tpr_hi=np.quantile(tb, .975), no_threshold_human=float(np.isinf(th_h).mean()),
                                      no_threshold_fake=float(np.isinf(th_f).mean())))
        print(system, "done", flush=True)
    pd.DataFrame(trows).to_csv(OUT / "e14_thresholds.csv", index=False)
    c = pd.DataFrame(crows)
    c.to_csv(OUT / "e14_conditions.csv", index=False)
    v = c[(c.alpha == 0.05) & c.condition.isin(["clean", "encodec_24", "encodec_1.5", "mp3_64", "pitch_dn2"])]
    print(v.pivot_table(index=["condition", "method"], columns="system", values="fpr").round(3).to_string())


if __name__ == "__main__":
    main()
