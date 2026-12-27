"""Pilot P0: crossed real-source x fake-source design on the clips of our earlier study.

Real sources: gtzan, fma, sleepyjesse. Fake sources: echoes, suno_audio, aime.
Each source is cut once into halves (random, 10 repeats). A model is trained on one (real, fake) pair of
train halves and evaluated on every (real, fake) pair of test halves: 9 x 9 = 81 cells per system.
Cell types: in-domain, fake-shift (fake source changes), real-shift (real source changes), joint.
Systems: S1 AURIS-47, S1-noLoud (47 minus three level features), S0 nuisance-only descriptors.
Also the null tasks: real-vs-real and fake-vs-fake source identification.
No number of the paper comes from this script. The registration names it for the LightGBM settings of S1 (GBM_KW).
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
try:
    from lightgbm import LGBMClassifier as GBM
    GBM_KW = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, n_jobs=4)
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier as GBM
    GBM_KW = dict(max_iter=300, learning_rate=0.05)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from paths import DATA, EARLIER

POOL = EARLIER
RES = DATA / "results" / "pilot_p0"
REAL = ["gtzan", "fma", "sleepyjesse"]
FAKE = ["echoes", "suno_audio", "aime"]
AURIS = ["rms_energy", "rms_std", "spectral_centroid_mean", "spectral_centroid_std", "spectral_flatness_mean",
         "spectral_flatness_std", "spectral_bandwidth_mean", "spectral_bandwidth_std", "spectral_rolloff_mean",
         "spectral_rolloff_std", "spectral_contrast_mean", "spectral_contrast_std", "mfcc_variance", "mfcc_delta_var",
         "mfcc_delta2_var", "mel_flatness", "tempo_bpm", "tempo_stability", "tempo_cv", "zero_crossing_rate",
         "zero_crossing_std", "onset_strength_mean", "onset_strength_std", "rms_dynamic_range", "beat_count",
         "chroma_entropy", "chroma_std", "chroma_transition_rate", "harmonic_ratio", "tonnetz_std",
         "spectral_regularity", "temporal_patterns", "harmonic_structure", "has_vocals", "vocal_confidence",
         "vocal_ai_score", "pitch_stability_score", "vibrato_regularity_score", "formant_consistency_score",
         "breath_pattern_score", "vocal_texture_score", "pitch_mean_hz", "pitch_std_cents", "vibrato_rate_hz",
         "vibrato_extent_cents", "vocal_harmonic_ratio", "vocal_energy_ratio"]
assert len(AURIS) == 47
LEVEL = ["rms_energy", "rms_std", "rms_dynamic_range"]
NUIS = ["duration_s", "peak_dbfs", "rms_dbfs", "crest_db", "clip_frac", "dc_offset", "lead_silence_s",
        "trail_silence_s", "active_ratio", "noise_floor_dbfs", "loudness_range_db", "rolloff95_hz", "rolloff99_hz",
        "hf_ratio_4k", "hf_ratio_6k"]
SYSTEMS = {"S1_AURIS47": AURIS, "S1_noLevel": [c for c in AURIS if c not in LEVEL], "S0_nuisance": NUIS}


def load() -> pd.DataFrame:
    f = pd.read_csv(POOL / "features_with_meta.csv")
    n = pd.read_csv(RES / "nuisance.csv")[["file_path"] + NUIS]
    d = f.merge(n, on="file_path", how="inner")
    d = d[d["generator"].isin(REAL + FAKE)].reset_index(drop=True)
    d["label"] = d["generator"].isin(FAKE).astype(int)
    return d


def fit_predict(Xtr, ytr, Xte):
    m = GBM(**GBM_KW)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def crossed(d: pd.DataFrame, repeats: int = 10) -> pd.DataFrame:
    rows = []
    for rep in range(repeats):
        rng = np.random.default_rng(rep)
        half = {}
        for s in REAL + FAKE:
            idx = np.flatnonzero(d["generator"].values == s)
            rng.shuffle(idx)
            h = len(idx) // 2
            half[s] = (idx[:h], idx[h:])  # train half, test half
        for r_i, f_j in itertools.product(REAL, FAKE):
            ntr = min(len(half[r_i][0]), len(half[f_j][0]))
            tr_r = rng.choice(half[r_i][0], ntr, replace=False)
            tr_f = rng.choice(half[f_j][0], ntr, replace=False)
            tr = np.concatenate([tr_r, tr_f])
            ytr = d["label"].values[tr]
            for sysname, cols in SYSTEMS.items():
                Xall = d[cols].values.astype(float)
                m = GBM(**GBM_KW)
                m.fit(Xall[tr], ytr)
                for r_k, f_l in itertools.product(REAL, FAKE):
                    nte = min(len(half[r_k][1]), len(half[f_l][1]))
                    te_r = rng.choice(half[r_k][1], nte, replace=False)
                    te_f = rng.choice(half[f_l][1], nte, replace=False)
                    te = np.concatenate([te_r, te_f])
                    p = m.predict_proba(Xall[te])[:, 1]
                    auc = roc_auc_score(d["label"].values[te], p)
                    same_r, same_f = r_i == r_k, f_j == f_l
                    kind = ("in-domain" if same_r and same_f else "fake-shift" if same_r else
                            "real-shift" if same_f else "joint")
                    rows.append(dict(rep=rep, system=sysname, train_real=r_i, train_fake=f_j, test_real=r_k,
                                     test_fake=f_l, kind=kind, n_per_class=nte, auroc=auc))
    return pd.DataFrame(rows)


def null_tasks(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    groups = {"real-vs-real": REAL, "fake-vs-fake": FAKE}
    for task, srcs in groups.items():
        for a, b in itertools.combinations(srcs, 2):
            sub = d[d["generator"].isin([a, b])].reset_index(drop=True)
            n = min((sub["generator"] == a).sum(), (sub["generator"] == b).sum())
            sub = pd.concat([sub[sub["generator"] == s].sample(n, random_state=0) for s in (a, b)]).reset_index(drop=True)
            y = (sub["generator"] == b).astype(int).values
            for sysname, cols in SYSTEMS.items():
                X = sub[cols].values.astype(float)
                oof = np.zeros(len(sub))
                for tr, te in skf.split(X, y):
                    oof[te] = fit_predict(X[tr], y[tr], X[te])
                rows.append(dict(task=task, pair=f"{a} vs {b}", system=sysname, n_per_class=n,
                                 auroc=roc_auc_score(y, oof)))
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    print("pool for the grid:", d["generator"].value_counts().to_dict(), flush=True)
    g = crossed(d)
    g.to_csv(RES / "crossed_grid.csv", index=False)
    s = (g.groupby(["system", "kind"])["auroc"].agg(["mean", "std", "count"]).round(3))
    s.to_csv(RES / "crossed_summary.csv")
    print(s.to_string(), flush=True)
    inv = g.assign(inv=g["auroc"] < 0.5).groupby(["system", "kind"])["inv"].mean().round(3)
    inv.to_csv(RES / "crossed_inversion_rate.csv")
    print("share of cells with AUROC < 0.5:\n", inv.to_string(), flush=True)
    nt = null_tasks(d)
    nt.to_csv(RES / "null_tasks.csv", index=False)
    print(nt.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
