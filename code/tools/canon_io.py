"""Analysis window of a stored file under an equalization regime (study design, section 3.4).

Window `main` is the center 10 s of the stored excerpt, `alt` its first 10 s. Regimes, combined with "+":
  r0   as stored
  r1   silence trimmed at both ends (25-ms frames more than 60 dB below the loudest frame), loudness set to -14 LUFS
       (BS.1770), sample-peak limiter at -1 dBFS (gain: 10-ms moving average of a 20-ms moving minimum). A trimmed file
       shorter than 10 s is filled by repeating it, so padding cannot become a cue.
  lp7  low-pass by a round trip through 14 kHz: flat to 6.55 kHz, 60 dB down at 6.82 kHz, below the 7.25-kHz band edge
       of the narrowest sources
Order: trim, window, fill, lp7, loudness, limiter, resampling to the requested rate. The result is mono float32. With pad=True it
is exactly 10 s long; r0 pads with zeros.
"""

import numpy as np
import pyloudnorm
import soundfile as sf
import soxr
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from paths import CANON

STORE_SR = 44100
WIN_S = 10.0
PEAK = 10 ** (-1 / 20)
TRIM_FRAME = int(0.025 * STORE_SR)
TRIM_TOP_DB = 60.0
LIMIT_WIN = int(0.010 * STORE_SR)
LP_MID_SR = 14000
STEPS = {"r0", "r1", "lp7"}


def trim(x: np.ndarray) -> np.ndarray:
    n = len(x) // TRIM_FRAME
    if n == 0:
        return x
    db = 10 * np.log10(np.mean(x[:n * TRIM_FRAME].astype(np.float64).reshape(n, TRIM_FRAME) ** 2, axis=1) + 1e-20)
    act = np.flatnonzero(db > db.max() - TRIM_TOP_DB)
    end = len(x) if act[-1] == n - 1 else (act[-1] + 1) * TRIM_FRAME
    y = x[act[0] * TRIM_FRAME:end]
    # Inside the two edge frames, cut to the first and last sample above the same level.
    loud = np.flatnonzero(np.abs(y) > 10 ** ((db.max() - TRIM_TOP_DB) / 20))
    return y[loud[0]:loud[-1] + 1] if len(loud) else y


def limit(x: np.ndarray, ceiling: float = PEAK) -> np.ndarray:
    need = np.minimum(1.0, ceiling / np.maximum(np.abs(x.astype(np.float64)), 1e-12))
    if need.min() >= 1.0:
        return x
    gain = uniform_filter1d(minimum_filter1d(need, size=2 * LIMIT_WIN + 1, mode="nearest"), size=LIMIT_WIN, mode="nearest")
    return np.clip(x * gain, -ceiling, ceiling).astype(np.float32)


def load_window(canon_path: str, sr: int, regime: str = "r0", window: str = "main", pad: bool = True) -> np.ndarray:
    x, store_sr = sf.read(CANON / canon_path, dtype="float32")
    assert store_sr == STORE_SR
    steps = regime.split("+")
    if not set(steps) <= STEPS:
        raise ValueError(f"unknown regime step in {regime!r}; known: {sorted(STEPS)}")
    r1 = "r1" in steps
    if r1:
        x = trim(x)
    n = int(WIN_S * STORE_SR)
    if len(x) > n:
        start = (len(x) - n) // 2 if window == "main" else 0
        x = x[start:start + n]
    elif r1 and pad and 0 < len(x) < n:
        x = np.tile(x, -(-n // len(x)))[:n]
    if "lp7" in steps:
        x = soxr.resample(soxr.resample(x, STORE_SR, LP_MID_SR, quality="VHQ"), LP_MID_SR, STORE_SR, quality="VHQ")[:len(x)]
    if r1:
        try:
            lufs = pyloudnorm.Meter(STORE_SR).integrated_loudness(x.astype(np.float64))
        except ValueError:
            lufs = -np.inf
        if np.isfinite(lufs):
            x = x * np.float32(10 ** ((-14.0 - lufs) / 20))
        x = limit(x)
    if sr != STORE_SR:
        x = soxr.resample(x, STORE_SR, sr, quality="HQ")
    target = int(WIN_S * sr)
    if pad and len(x) < target:
        x = np.pad(x, (0, target - len(x)))
    return x[:target].astype(np.float32)
