"""Which signal descriptors carry the S0 separation after equalization (exploratory).

Head and inputs of an_s0_r1.py.
  gain      share of the LightGBM split gain per descriptor, in percent: mean over 80 models (ten seeds, eight training
            pairs), lo and hi are the 2.5 and 97.5 percentiles.
  single    in-domain AUROC of each descriptor alone, sign fixed on the training windows: mean over the eight pairs, lo and
            hi are the minimum and maximum, aux is the value on the training windows from s0_r1_single.csv.
  ablation  in-domain AUROC of the head refitted on subsets of the descriptors: mean over the eight pairs, lo and hi are the
            minimum and maximum.
hf_ratio_<k>k is the share of power at or above k kHz, not the power of a band.
Output: s0_r1_importance.csv.
Usage: python an_s0_importance.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from an_common import FEAT, NUIS_DROP, OUT, PAIRS, head, open_test, sample

BAND = ["hf_ratio_4k", "hf_ratio_6k", "hf_ratio_8k", "hf_ratio_12k", "hf_ratio_16k"]
BAND_LOW, BAND_HIGH = ["hf_ratio_4k", "hf_ratio_6k"], ["hf_ratio_8k", "hf_ratio_12k", "hf_ratio_16k"]
GROUP = {"peak_dbfs": "level", "rms_dbfs": "level", "crest_db": "crest", "clip_frac": "clipping", "dc_offset": "DC offset",
         "lead_silence_s": "silence", "trail_silence_s": "silence", "active_ratio": "silence",
         "noise_floor_dbfs": "noise floor", "loudness_range_db": "loudness range", "rolloff95_hz": "roll-off",
         **{b: "band energy" for b in BAND}}


def in_domain(x, y, d, cols, tr_pair, te_pair):
    m = ((d.partition == "train") & d.source.isin(tr_pair)).to_numpy()
    k = ((d.partition == "test") & d.source.isin(te_pair)).to_numpy()
    h = head("S0").fit(x[m][:, cols], y[m])
    return roc_auc_score(y[k], h.decision_function(x[k][:, cols]))


def main():
    open_test("an_s0_importance.py")
    d = sample()
    t = pd.read_csv(FEAT / "nuisance_r1_lp7.csv").drop_duplicates("id").set_index("id")
    names = [c for c in t.columns if c not in NUIS_DROP]
    assert len(names) == 16, names
    x = t[names].reindex(d.id).to_numpy(np.float32)
    y = d.y.to_numpy()
    allc = list(range(len(names)))
    sets = {"all16": allc,
            "no_band": [j for j, c in enumerate(names) if c not in BAND],
            "band_only": [j for j, c in enumerate(names) if c in BAND],
            "band_4_6k_only": [j for j, c in enumerate(names) if c in BAND_LOW],
            "band_8_12_16k_only": [j for j, c in enumerate(names) if c in BAND_HIGH]}
    gain, fits = {c: [] for c in names}, {}
    for fi, ri in PAIRS:
        tr = ((d.partition == "train") & d.source.isin([fi, ri])).to_numpy()
        h = head("S0").fit(x[tr], y[tr])
        for m in h.models:
            g = m.booster_.feature_importance(importance_type="gain")
            for j, c in enumerate(names):
                gain[c].append(g[j] / g.sum())
        print("gain", fi, ri, flush=True)
    for name, cols in sets.items():
        fits[name] = []
        for fi, ri in PAIRS:
            fits[name].append(in_domain(x, y, d, cols, (fi, ri), (fi, ri)))
        print("ablation", name, round(float(np.mean(fits[name])), 4), flush=True)
    cells = pd.read_csv(OUT / "s0_r1_cells.csv")
    ref = cells[cells["shift"] == "in"].auroc.to_numpy()
    assert np.allclose(np.array(fits["all16"]), ref, atol=1e-6), (fits["all16"], ref)
    single_tr = pd.read_csv(OUT / "s0_r1_single.csv").set_index("descriptor").auroc
    single = {}
    for j, c in enumerate(names):
        vals = []
        for fi, ri in PAIRS:
            tr = ((d.partition == "train") & d.source.isin([fi, ri])).to_numpy()
            k = ((d.partition == "test") & d.source.isin([fi, ri])).to_numpy()
            ok_tr = tr & ~np.isnan(x[:, j])
            ok_te = k & ~np.isnan(x[:, j])
            a = roc_auc_score(y[ok_tr], x[ok_tr, j])
            sign = 1 if a >= 0.5 else -1
            vals.append(roc_auc_score(y[ok_te], sign * x[ok_te, j]))
        single[c] = np.array(vals)
    rows = []
    for c in names:
        g = 100 * np.array(gain[c])
        rows.append(dict(kind="gain", name=c, group=GROUP[c], value=g.mean(), lo=np.quantile(g, 0.025),
                         hi=np.quantile(g, 0.975), aux=np.nan))
    for c in names:
        v = np.array(single[c])
        rows.append(dict(kind="single", name=c, group=GROUP[c], value=v.mean(), lo=v.min(), hi=v.max(),
                         aux=float(single_tr[c])))
    for name, cols in sets.items():
        f = np.array(fits[name])
        rows.append(dict(kind="ablation", name=name, group=f"{len(cols)} descriptors", value=f.mean(), lo=f.min(),
                         hi=f.max(), aux=np.nan))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "s0_r1_importance.csv", index=False)
    print(out.round(4).to_string(index=False))
    print(cells.groupby("shift").auroc.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
