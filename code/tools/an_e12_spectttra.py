"""Processing audit and clean test sets for the published SpecTTTra detectors (exploratory).

Threshold per variant and regime at 5% FPR on the clean calibration human clips of FMA and MTG-Jamendo.
Output: e12_spectttra.csv (FPR and TPR of the probes per condition), e12_spectttra_auroc.csv (AUROC per fake source on the
clean probes), spectttra_eval.csv (rates and AUROC on the clean test sets).
Usage: python an_e12_spectttra.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import FAKES, OUT, REALS, open_test, sample
from an_e12 import boot_weights, rate
from an_e12_audio import CONDS
from extract_spectttra import FEAT, VARIANTS

FAKES_ALL = FAKES + ["music8k"]


def main():
    open_test("an_e12_spectttra.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    Wh = boot_weights(th)
    d = sample()
    cal_ids = d[(d.partition == "calibration") & d.source.isin(REALS)].id
    rows, aucs = [], []
    for regime in ["r1_lp7", "r0"]:
        s = pd.DataFrame(np.load(FEAT / f"e12_spectttra_{regime}.npy"), columns=VARIANTS,
                         index=pd.read_csv(FEAT / f"e12_spectttra_{regime}_index.csv").id)
        for v in VARIANTS:
            t = np.quantile(s.loc[cal_ids, v], 0.95)
            for cond in ["clean"] + CONDS:
                key = (lambda i: i) if cond == "clean" else (lambda i, c=cond: f"{c}:{i}")
                sh = s.loc[[key(i) for i in th.id], v].to_numpy()
                sf = s.loc[[key(i) for i in tf.id], v].to_numpy()
                hit = (sh > t).astype(np.float32)
                fb = rate(hit, Wh)
                rows.append(dict(variant=v, regime=regime, condition=cond, fpr=hit.mean(), fpr_lo=np.quantile(fb, .025),
                                 fpr_hi=np.quantile(fb, .975), tpr_fake=float((sf > t).mean()),
                                 worst_source=th.assign(h=hit).groupby("source").h.mean().idxmax(),
                                 worst_fpr=th.assign(h=hit).groupby("source").h.mean().max()))
            hs = s.loc[th.id, v].to_numpy()
            for src, g in tf.groupby("source"):
                y = np.r_[np.zeros(len(hs)), np.ones(len(g))]
                aucs.append(dict(variant=v, regime=regime, fake_source=src, n_fake=len(g),
                                 auroc=roc_auc_score(y, np.r_[hs, s.loc[g.id, v].to_numpy()])))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "e12_spectttra.csv", index=False)
    pd.DataFrame(aucs).to_csv(OUT / "e12_spectttra_auroc.csv", index=False)
    print(r.pivot_table(index=["regime", "condition"], columns="variant", values="fpr").round(3).to_string())
    print(pd.DataFrame(aucs).pivot_table(index=["regime", "fake_source"], columns="variant", values="auroc").round(3))


def evalsets():
    """Clean test sets under both regimes: FPR per human set and TPR per fake source at the clean threshold, and AUROC
    of each fake source against the FMA and MTG-Jamendo test reals. Output: spectttra_eval.csv."""
    meta = pd.read_csv(OUT / "eval_meta.csv")
    rows = []
    for regime in ["r1_lp7", "r0"]:
        s = pd.DataFrame(np.load(FEAT / f"eval_spectttra_{regime}.npy"), columns=VARIANTS,
                         index=pd.read_csv(FEAT / f"eval_spectttra_{regime}_index.csv").id)
        s = s.loc[meta.id].reset_index(drop=True)
        cal = ((meta.partition == "calibration") & meta.source.isin(REALS)).to_numpy()
        human_test = ((meta.partition == "test") & meta.source.isin(REALS)).to_numpy()
        sets = []
        for src in sorted(meta.source.unique()):
            k = (meta.source == src).to_numpy().copy()
            if src in REALS or src in FAKES_ALL:
                k &= (meta.partition == "test").to_numpy()
            sets.append((src, k))
        # SpecTTTra was trained on the SONICS training split, so SONICS test clips are also scored by their SONICS split.
        sp = meta.id.map(pd.read_csv(OUT / "sonics_official_split.csv").set_index("id").sonics_split)
        test_sonics = ((meta.source == "sonics") & (meta.partition == "test")).to_numpy()
        sets += [("sonics:heldout", test_sonics & (sp == "test").to_numpy()),
                 ("sonics:seen", test_sonics & sp.isin(["train", "valid"]).to_numpy())]
        sets += [(f"music8k:{g}", ((meta.source == "music8k") & (meta.generator == g)).to_numpy())
                 for g in sorted(meta.generator[meta.source == "music8k"].dropna().unique())]
        for v in VARIANTS:
            t = np.quantile(s[v][cal], 0.95)
            for src, k in sets:
                x = s[v][k].to_numpy()
                y1 = meta.y[k].iloc[0] == 1
                auc = roc_auc_score(np.r_[np.zeros(human_test.sum()), np.ones(len(x))], np.r_[s[v][human_test], x]) if y1 else np.nan
                rows.append(dict(variant=v, regime=regime, set=src, kind="fake" if y1 else "human", n=len(x),
                                 rate=float((x > t).mean()), auroc=auc))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "spectttra_eval.csv", index=False)
    print(r.pivot_table(index=["regime", "kind", "set"], columns="variant", values=["rate", "auroc"]).round(3).to_string())


if __name__ == "__main__":
    main()
    evalsets()
