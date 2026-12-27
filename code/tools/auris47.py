"""The 47 features of AURIS-47, the hand-crafted detector of our earlier study: 33 acoustic and 14 vocal.

Both functions take mono samples and return a dict of feature names and values. Constants, thresholds and weights are those of
the earlier study. The features that end in `_score`, and spectral_regularity, temporal_patterns and harmonic_structure, are
hand-set logistic scores between 0 and 1, higher for more regular signals.
"""
import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import detrend

HOP = 512
N_FFT = 2048


def logistic(x, mid, steep):
    z = max(-20.0, min(20.0, steep * (x - mid)))
    return 1.0 / (1.0 + np.exp(-z))


def bounded(score):
    return round(max(0.0, min(0.99, score)), 3)


def cents(f, ref):
    return 1200 * np.log2(f / ref)


# acoustic features

def spectral(y, sr):
    f = librosa.feature
    centroid = f.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]
    flatness = f.spectral_flatness(y=y, hop_length=HOP)[0]
    bandwidth = f.spectral_bandwidth(y=y, sr=sr, hop_length=HOP)[0]
    rolloff = f.spectral_rolloff(y=y, sr=sr, hop_length=HOP, roll_percent=0.85)[0]
    contrast = f.spectral_contrast(y=y, sr=sr, hop_length=HOP, n_bands=6)
    mfcc = f.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=HOP)
    rms = f.rms(y=y, hop_length=HOP)[0]
    mel = librosa.power_to_db(f.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=HOP), ref=np.max)
    out = {}
    for name, v in [("spectral_centroid", centroid), ("spectral_flatness", flatness), ("spectral_bandwidth", bandwidth),
                    ("spectral_rolloff", rolloff), ("spectral_contrast", contrast)]:
        out[f"{name}_mean"], out[f"{name}_std"] = float(np.mean(v)), float(np.std(v))
    for name, v in [("mfcc_variance", mfcc), ("mfcc_delta_var", f.delta(mfcc)), ("mfcc_delta2_var", f.delta(mfcc, order=2))]:
        out[name] = float(np.mean(np.var(v, axis=1)))
    out["rms_energy"], out["rms_std"] = float(np.mean(rms)), float(np.std(rms))
    out["mel_flatness"] = float(np.mean(np.std(mel, axis=0)))
    out["spectral_regularity"] = bounded(
        (1.0 - logistic(out["spectral_centroid_std"], 800, 0.003)) * 0.3
        + (1.0 - logistic(out["mfcc_variance"], 50, 0.03)) * 0.3
        + logistic(out["spectral_flatness_mean"], 0.02, 40) * 0.2
        + (1.0 - logistic(out["mel_flatness"], 10, 0.1)) * 0.2)
    return out


def temporal(y, sr):
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    times = librosa.frames_to_time(beats, sr=sr, hop_length=HOP)
    stability = cv = 0.0
    if len(times) > 2:
        gaps = np.diff(times)
        stability = float(np.std(gaps))
        cv = float(np.std(gaps) / np.mean(gaps)) if np.mean(gaps) > 0 else 0.0
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP)[0]
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    out = {"tempo_bpm": float(np.atleast_1d(tempo)[0]), "tempo_stability": stability, "tempo_cv": cv, "beat_count": len(beats),
           "onset_strength_mean": float(np.mean(onset)), "onset_strength_std": float(np.std(onset)),
           "zero_crossing_rate": float(np.mean(zcr)), "zero_crossing_std": float(np.std(zcr)),
           "rms_dynamic_range": float(np.max(rms) - np.min(rms))}
    out["temporal_patterns"] = bounded(
        (1.0 - logistic(cv, 0.06, 30)) * 0.35
        + (1.0 - logistic(out["onset_strength_std"], 1.5, 1.0)) * 0.25
        + (1.0 - logistic(out["rms_dynamic_range"], 0.15, 8)) * 0.2
        + (1.0 - logistic(out["zero_crossing_std"], 0.03, 30)) * 0.2)
    return out


def harmonic(y, sr):
    y_harm, _ = librosa.effects.hpss(y)
    total = float(np.sum(y ** 2))
    ratio = float(np.sum(y_harm ** 2)) / total if total > 0 else 0.5
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=HOP, n_chroma=12)
    p = np.mean(chroma, axis=1)
    p = p / (np.sum(p) + 1e-10)
    active = (chroma > np.median(chroma)).astype(float)
    out = {"harmonic_ratio": ratio,
           "chroma_entropy": float(-np.sum(p * np.log2(p + 1e-10))),
           "chroma_std": float(np.mean(np.std(chroma, axis=1))),
           "chroma_transition_rate": float(np.mean(np.abs(np.diff(active, axis=1)))),
           "tonnetz_std": float(np.mean(np.std(librosa.feature.tonnetz(y=y_harm, sr=sr), axis=1)))}
    out["harmonic_structure"] = bounded(
        (1.0 - logistic(out["chroma_entropy"], 3.2, 3)) * 0.3
        + (1.0 - logistic(out["chroma_transition_rate"], 0.15, 8)) * 0.25
        + (1.0 - logistic(out["tonnetz_std"], 0.15, 8)) * 0.25
        + logistic(ratio, 0.6, 5) * 0.2)
    return out


def acoustic_features(y, sr):
    return {**spectral(y, sr), **temporal(y, sr), **harmonic(y, sr)}


# vocal features

def vocal_band(y, sr):
    """Harmonic part of the signal between 80 Hz and 4 kHz, with a smoothed band edge."""
    y_harm, _ = librosa.effects.hpss(y, margin=3.0)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    mask = gaussian_filter1d(((freqs >= 80) & (freqs <= 4000)).astype(freqs.dtype), sigma=3)
    s = librosa.stft(y_harm, n_fft=N_FFT, hop_length=HOP)
    return librosa.istft(s * mask[:, np.newaxis], hop_length=HOP, length=len(y))


def pitch(v, sr):
    """Pitch contour, mean pitch, its spread in cents, and the score of a steady pitch."""
    f0, voiced, _ = librosa.pyin(v, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr, hop_length=HOP)
    f = f0[voiced]
    if len(f) < 10:
        return f0, 0.0, 0.0, 0.5
    mean = float(np.mean(f))
    spread = float(np.std(cents(f, mean)))
    if np.sum(voiced) / len(voiced) < 0.1:
        return f0, mean, spread, 0.5
    jitter = float(np.mean(np.abs(cents(f[1:], f[:-1]))))
    return f0, mean, spread, (1.0 - logistic(jitter, 12, 0.15)) * 0.6 + (1.0 - logistic(spread, 60, 0.03)) * 0.4


def vibrato(f0, sr):
    """Rate (strongest component between 3 and 10 Hz), extent in cents, and the score of a regular vibrato."""
    f = f0[~np.isnan(f0)]
    if len(f) < 20:
        return 0.0, 0.0, 0.5
    dev = detrend(cents(f, np.mean(f)))
    spec = np.abs(np.fft.rfft(dev))
    freqs = np.fft.rfftfreq(len(dev), d=1.0 / (sr / HOP))
    band = (freqs >= 3) & (freqs <= 10)
    peak = np.argmax(np.where(band, spec, 0))
    regularity = float(spec[peak] ** 2) / (float(np.sum(spec[band] ** 2)) + 1e-10)
    rate = float(freqs[peak])
    return rate, float(np.std(dev)) * 2, 0.5 if rate < 1 else float(logistic(regularity, 0.45, 6))


def formant_score(v, sr):
    """Score of steady formants: variation of the first two LPC formants over the first 200 frames."""
    n = (len(v) - N_FFT) // HOP
    tracks = []
    for i in range(min(n, 200) if n >= 5 else 0):
        frame = v[i * HOP:i * HOP + N_FFT]
        if np.max(np.abs(frame)) < 1e-6:
            continue
        try:
            roots = np.roots(librosa.lpc(frame * np.hamming(N_FFT), order=16))
        except Exception:  # no LPC solution for this frame
            continue
        hz = np.angle(roots[np.imag(roots) >= 0]) * (sr / (2 * np.pi))
        formants = sorted(f for f in hz if 200 < f < 5000)
        if len(formants) >= 3:
            tracks.append(formants[:2])
    if len(tracks) < 5:
        return 0.5
    variation = float(np.mean([np.std(t) / (np.mean(t) + 1e-10) for t in zip(*tracks)]))
    return 0.5 if variation == 0 else float(1.0 - logistic(variation, 0.10, 15))


def breath_score(v, sr):
    """Score of regular breathing: variation of the time between quiet passages of 0.1 to 1 s."""
    rms = librosa.feature.rms(y=v, hop_length=HOP)[0]
    quiet = np.concatenate([[0], (rms < np.mean(rms) * 0.15).astype(int), [0]])
    start, end = np.flatnonzero(np.diff(quiet) == 1), np.flatnonzero(np.diff(quiet) == -1)
    hop = HOP / sr
    breaths = [s * hop for s, e in zip(start, end) if 0.1 <= (e - s) * hop <= 1.0]
    if len(breaths) < 2:
        return 0.5 if breaths else 0.7
    gaps = np.diff(breaths)
    return float(1.0 - logistic(float(np.std(gaps) / (np.mean(gaps) + 1e-10)), 0.3, 5))


def texture(v, sr):
    """Harmonic share of the vocal band, and the score of a clean, constant timbre."""
    ratio = float(np.sum(librosa.effects.hpss(v)[0] ** 2)) / (float(np.sum(v ** 2)) + 1e-10)
    var = float(np.mean(np.var(librosa.feature.mfcc(y=v, sr=sr, n_mfcc=13, hop_length=HOP), axis=1)))
    return ratio, float(logistic(ratio, 0.65, 6) * 0.5 + (1.0 - logistic(var, 40, 0.04)) * 0.5)


VOCAL = ["has_vocals", "vocal_confidence", "vocal_ai_score", "pitch_stability_score", "vibrato_regularity_score",
         "formant_consistency_score", "breath_pattern_score", "vocal_texture_score", "pitch_mean_hz", "pitch_std_cents",
         "vibrato_rate_hz", "vibrato_extent_cents", "vocal_harmonic_ratio", "vocal_energy_ratio"]


def vocal_features(y, sr):
    """Vocal features. A clip with at most 5% of its energy in the vocal band gets zeros and its energy ratio."""
    v = vocal_band(y, sr)
    energy = float(np.sum(v ** 2)) / (float(np.sum(y ** 2)) + 1e-10)
    out = dict.fromkeys(VOCAL, 0.0)
    out["vocal_energy_ratio"] = out["vocal_confidence"] = energy
    if energy <= 0.05:
        return out
    f0, mean, spread, s_pitch = pitch(v, sr)
    rate, extent, s_vibrato = vibrato(f0, sr)
    s_formant, s_breath = formant_score(v, sr), breath_score(v, sr)
    ratio, s_texture = texture(v, sr)
    out.update(has_vocals=1.0, vocal_confidence=min(1.0, energy * 5), pitch_mean_hz=mean, pitch_std_cents=spread,
               vibrato_rate_hz=rate, vibrato_extent_cents=extent, vocal_harmonic_ratio=ratio,
               vocal_ai_score=bounded(s_pitch * 0.25 + s_vibrato * 0.20 + s_formant * 0.25 + s_breath * 0.15 + s_texture * 0.15),
               pitch_stability_score=round(s_pitch, 3), vibrato_regularity_score=round(s_vibrato, 3),
               formant_consistency_score=round(s_formant, 3), breath_pattern_score=round(s_breath, 3),
               vocal_texture_score=round(s_texture, 3))
    return out
