"""AURIS-47 features (S1) of the 10-s window at 22,050 Hz.

auris47.py computes the 33 acoustic and 14 vocal features. A failed vocal analysis is filled with zeros, as in our earlier
study, and reported in `vocal_error`. A file shorter than 10 s is analyzed at its own length.
Output: auris47_<regime>.csv (id, 47 features, errors).
Usage: python extract_auris.py --regime r1+lp7 [--list CSV --name NAME] [--workers 12]
"""
import argparse
import csv
import os
from multiprocessing import Pool

# one thread per worker process, so that sums run in a fixed order
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"

import pandas as pd

from auris47 import VOCAL, acoustic_features, vocal_features
from canon_io import load_window
from paths import CANON, FEATURES

OUT = FEATURES
SR = 22050
ACOUSTIC = ["rms_energy", "rms_std", "spectral_centroid_mean", "spectral_centroid_std", "spectral_flatness_mean",
            "spectral_flatness_std", "spectral_bandwidth_mean", "spectral_bandwidth_std", "spectral_rolloff_mean",
            "spectral_rolloff_std", "spectral_contrast_mean", "spectral_contrast_std", "mfcc_variance", "mfcc_delta_var",
            "mfcc_delta2_var", "mel_flatness", "tempo_bpm", "tempo_stability", "tempo_cv", "zero_crossing_rate",
            "zero_crossing_std", "onset_strength_mean", "onset_strength_std", "rms_dynamic_range", "beat_count",
            "chroma_entropy", "chroma_std", "chroma_transition_rate", "harmonic_ratio", "tonnetz_std",
            "spectral_regularity", "temporal_patterns", "harmonic_structure"]
FIELDS = ["id", "window_s"] + ACOUSTIC + VOCAL + ["vocal_error", "error"]


def work(args):
    cid, canon_path, regime = args
    row = dict.fromkeys(FIELDS, "")
    row["id"] = cid
    try:
        y = load_window(canon_path, SR, regime, pad=False)
        row["window_s"] = round(len(y) / SR, 3)
        row.update(acoustic_features(y, SR))
        try:
            row.update(vocal_features(y, SR))
        except Exception as e:
            row.update(dict.fromkeys(VOCAL, 0.0))
            row["vocal_error"] = f"{type(e).__name__}: {e}"[:200]
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"[:200]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--list", help="CSV with id and canon_path to extract instead of the analysis sample")
    ap.add_argument("--name", help="output name instead of auris47_<regime>")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.name or 'auris47_' + a.regime.replace('+', '_')}.csv"
    if a.list:
        m = pd.read_csv(a.list, usecols=["id", "canon_path"])
    else:
        m = pd.read_csv(CANON / "manifest_local.csv", usecols=["id", "canon_path"], low_memory=False)
        sp = pd.read_csv(CANON / "splits.csv")
        m = m.merge(sp[sp.in_sample][["id"]], on="id").sort_values("id")
    tasks = [(r.id, r.canon_path, a.regime) for r in m.itertuples()]
    with out.open("w", newline="", encoding="utf-8") as f, Pool(a.workers) as pool:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(pool.imap(work, tasks, chunksize=4))
    print(f"{out.name}: {len(tasks)} windows", flush=True)


if __name__ == "__main__":
    main()
