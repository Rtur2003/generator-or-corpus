"""Low-pass controls of the processing audit (exploratory).

The clean test probes are low-passed at the median bandwidth that EnCodec 1.5, EnCodec 3 and DAC with 2 codebooks leave (rounded
to 0.5 kHz) and at 4 and 6 kHz, with the 5th-order Butterworth filter of the lp8k and lp16k conditions, and scored like the
other conditions.
  conds  prints the control conditions (needs e12_bandwidth_rows.csv)
  audio  writes the low-passed probes to canon/e12/<condition>/
  lists  writes the extraction lists e12m_list_r1.csv and e12m_list_r0.csv
  score  scores the embeddings (names e12m_*): e12_matched_lowpass.csv, e12_matched_lowpass_spectttra.csv
Usage: python an_e12_matched.py conds | audio | lists | score
"""
import sys

import joblib
import numpy as np
import pandas as pd

from an_common import FEAT, OUT, REALS, SSL, inputs, layers, open_test, sample
from an_e12 import boot_weights, rate, threshold
from an_e12_audio import rel, write_audio

SSL_SYS = ["S5", "S6", "S8", "S9"]
CODEC_REF = ["encodec_1.5", "encodec_3", "dac44_q2"]
ROWS = OUT / "e12_bandwidth_rows.csv"
VARIANTS = ["alpha", "beta", "gamma"]


def conditions():
    r = pd.read_csv(ROWS)
    med = r.groupby("condition").before_eq.median()
    cut = [round(med[c] / 500) * 500 for c in CODEC_REF] + [4000, 6000]
    return [f"lp{k / 1000:g}k" for k in sorted(set(cut))]


def probes():
    p = pd.read_csv(OUT / "e12_probes.csv")
    return p[p.role.isin(["test_human", "test_fake"])]


def lists(conds):
    p = probes()
    th, tf = p[p.role == "test_human"], p[p.role == "test_fake"]
    pd.DataFrame([dict(id=f"{c}:{i}", canon_path=rel(c, i)) for c in conds for i in pd.concat([th, tf]).id]).to_csv(
        OUT / "e12m_list_r1.csv", index=False)
    pd.DataFrame([dict(id=f"{c}:{i}", canon_path=rel(c, i)) for c in conds for i in th.id]).to_csv(
        OUT / "e12m_list_r0.csv", index=False)


def matched_inputs(system, regime, keys):
    name = f"e12m_{SSL[system]}_{regime}"
    e = np.load(FEAT / f"{name}.npy", mmap_mode="r")
    idx = pd.read_csv(FEAT / f"{name}_index.csv").id
    pos = pd.Series(np.arange(len(idx)), index=idx).reindex(keys).to_numpy()
    assert not pd.isna(pos).any(), f"missing rows in {name}"
    return np.asarray(e[pos.astype(int), 0 if system == "S9" else layers()[system], :], dtype=np.float32)


def score():
    open_test("an_e12_matched.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    conds = conditions()
    Wh = boot_weights(th)
    rows = []
    for system in SSL_SYS:
        for regime in ("r1_lp7", "r0"):
            h = joblib.load(OUT / "models" / f"{system}_{regime}_pooled.joblib")
            t = threshold(system, regime)
            clean_h = h.decision_function(inputs(system, regime, th.id))
            for cond in conds:
                sh = h.decision_function(matched_inputs(system, regime, [f"{cond}:{i}" for i in th.id]))
                sf_ = (h.decision_function(matched_inputs(system, regime, [f"{cond}:{i}" for i in tf.id]))
                       if regime == "r1_lp7" else None)
                hit = (sh > t).astype(np.float32)
                fb = rate(hit, Wh)
                worst = th.assign(h=hit).groupby("source").h.mean()
                rows.append(dict(system=system, regime=regime, condition=cond, fpr=hit.mean(), fpr_lo=np.quantile(fb, .025),
                                 fpr_hi=np.quantile(fb, .975), flip=((sh > t) & (clean_h <= t)).mean(),
                                 logit_shift=float(np.mean(sh - clean_h)), worst_source=worst.idxmax(),
                                 worst_fpr=worst.max(), tpr_fake=np.nan if sf_ is None else float((sf_ > t).mean())))
    pd.DataFrame(rows).to_csv(OUT / "e12_matched_lowpass.csv", index=False)
    score_spectttra(th, tf, conds, Wh)


def score_spectttra(th, tf, conds, Wh):
    d = sample()
    cal_ids = d[(d.partition == "calibration") & d.source.isin(REALS)].id
    rows = []
    for regime in ("r1_lp7", "r0"):
        base = pd.DataFrame(np.load(FEAT / f"e12_spectttra_{regime}.npy"), columns=VARIANTS,
                            index=pd.read_csv(FEAT / f"e12_spectttra_{regime}_index.csv").id)
        new = pd.DataFrame(np.load(FEAT / f"e12m_spectttra_{regime}.npy"), columns=VARIANTS,
                           index=pd.read_csv(FEAT / f"e12m_spectttra_{regime}_index.csv").id)
        for v in VARIANTS:
            t = np.quantile(base.loc[cal_ids, v], 0.95)
            for cond in conds:
                sh = new.loc[[f"{cond}:{i}" for i in th.id], v].to_numpy()
                sf_ = new.loc[[f"{cond}:{i}" for i in tf.id], v].to_numpy()
                hit = (sh > t).astype(np.float32)
                fb = rate(hit, Wh)
                worst = th.assign(h=hit).groupby("source").h.mean()
                rows.append(dict(variant=v, regime=regime, condition=cond, fpr=hit.mean(), fpr_lo=np.quantile(fb, .025),
                                 fpr_hi=np.quantile(fb, .975), tpr_fake=float((sf_ > t).mean()),
                                 worst_source=worst.idxmax(), worst_fpr=worst.max()))
    pd.DataFrame(rows).to_csv(OUT / "e12_matched_lowpass_spectttra.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "conds":
        print(" ".join(conditions()))
    elif cmd == "audio":
        write_audio(conditions(), probes(), OUT / "e12_audio_matched.csv")
    elif cmd == "lists":
        lists(conditions())
    elif cmd == "score":
        score()
