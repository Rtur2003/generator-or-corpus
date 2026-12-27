"""Descriptors of the nuisance baseline S0.

r0      7 values of the delivered file from the manifest (sampling rate, channels, mean bit rate, bandwidth, roll-off, loudness,
        clipping) and 16 signal descriptors of the raw 10-s window at 44.1 kHz (level, silence, noise floor, spectral balance;
        25-ms frames).
r1+lp7  the 16 signal descriptors of the equalized window only (exploratory).
Output: nuisance_<regime>.csv.
Usage: python extract_nuisance.py [--regime r1+lp7] [--workers 4]
"""
import argparse
from multiprocessing import Pool

import numpy as np
import pandas as pd

from canon_io import load_window
from paths import CANON, FEATURES

OUT = FEATURES
FIELDS = ["id", "peak_dbfs", "rms_dbfs", "crest_db", "clip_frac", "dc_offset", "lead_silence_s", "trail_silence_s",
          "active_ratio", "noise_floor_dbfs", "loudness_range_db", "rolloff95_hz", "hf_ratio_4k", "hf_ratio_6k",
          "hf_ratio_8k", "hf_ratio_12k", "hf_ratio_16k", "error"]
SR = 44100
FRAME = int(0.025 * SR)
FROM_MANIFEST = ["src_sr", "src_channels", "src_avg_kbps", "bw60_hz", "rolloff99_hz", "lufs", "clipped"]


def descriptors(args) -> dict:
    cid, path, regime = args
    d = {"id": cid}
    try:
        x = load_window(path, SR, regime, pad=regime != "r0")
        n = len(x)
        peak = float(np.max(np.abs(x)) + 1e-12)
        rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)
        d.update(peak_dbfs=20 * np.log10(peak), rms_dbfs=20 * np.log10(rms), crest_db=20 * np.log10(peak / rms),
                 clip_frac=float(np.mean(np.abs(x) > 0.999)), dc_offset=float(np.mean(x)))
        frames = x[: n // FRAME * FRAME].reshape(-1, FRAME)
        fr = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9)
        active = fr > -50
        idx = np.flatnonzero(active)
        d["lead_silence_s"] = (idx[0] * FRAME / SR) if len(idx) else n / SR
        d["trail_silence_s"] = ((len(fr) - 1 - idx[-1]) * FRAME / SR) if len(idx) else n / SR
        d["active_ratio"] = float(active.mean())
        d["noise_floor_dbfs"] = float(np.percentile(fr, 5))
        d["loudness_range_db"] = float(np.percentile(fr, 95) - np.percentile(fr, 10))
        nfft = 2048
        segs = x[: (n // nfft) * nfft].reshape(-1, nfft) * np.hanning(nfft)
        p = (np.abs(np.fft.rfft(segs, axis=1)) ** 2).mean(axis=0)
        cum = np.cumsum(p) / (p.sum() + 1e-20)
        freqs = np.fft.rfftfreq(nfft, 1 / SR)
        d["rolloff95_hz"] = float(freqs[np.searchsorted(cum, 0.95)])
        tot = p.sum() + 1e-20
        for k in (4000, 6000, 8000, 12000, 16000):
            d[f"hf_ratio_{k // 1000}k"] = float(p[freqs >= k].sum() / tot)
        d["error"] = ""
    except Exception as e:
        d["error"] = f"{type(e).__name__}: {e}"[:200]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regime", default="r0")
    a = ap.parse_args()
    keep = FROM_MANIFEST if a.regime == "r0" else []
    m = pd.read_csv(CANON / "manifest_local.csv", usecols=["id", "canon_path"] + keep, low_memory=False)
    sp = pd.read_csv(CANON / "splits.csv")
    m = m.merge(sp[sp.in_sample][["id"]], on="id").sort_values("id")
    with Pool(a.workers) as pool:
        rows = pool.map(descriptors, [(i, p, a.regime) for i, p in zip(m.id, m.canon_path)], chunksize=16)
    out = m.drop(columns="canon_path").merge(pd.DataFrame(rows, columns=FIELDS), on="id")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"nuisance_{a.regime.replace('+', '_')}.csv", index=False)
    print(out.shape, "errors:", int((out.error != "").sum()), flush=True)


if __name__ == "__main__":
    main()
