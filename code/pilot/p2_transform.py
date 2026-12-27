"""Processing conditions of the audit (registration, section 9.6): tools, lossy codecs and neural codecs.

Every condition takes and returns mono float32 audio at 44.1 kHz of unchanged length. Band limits lp<k>k are 5th-order
Butterworth low-pass filters, lufs_m14 sets the loudness to -14 LUFS with a limiter at -1 dBFS.
"""
import subprocess

import librosa
import numpy as np
import pyloudnorm
import torch
from pedalboard import Bitcrush, Compressor, Gain, Limiter, LowpassFilter, Pedalboard, PitchShift, Resample, Reverb, time_stretch
from scipy.signal import butter, correlate, sosfilt
from transformers import DacModel, EncodecModel

from paths import MODELS

SR = 44100
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BOARDS = {
    "master": lambda: Pedalboard([Compressor(threshold_db=-18, ratio=4), Gain(gain_db=6), Limiter(threshold_db=-1)]),
    "reverb": lambda: Pedalboard([Reverb(room_size=0.35, wet_level=0.2, dry_level=0.8)]),
    "pitch_up1": lambda: Pedalboard([PitchShift(semitones=1)]),
    "pitch_dn2": lambda: Pedalboard([PitchShift(semitones=-2)]),
    "pitch_up2": lambda: Pedalboard([PitchShift(semitones=2)]),
    "lofi": lambda: Pedalboard([LowpassFilter(cutoff_frequency_hz=3500), Bitcrush(bit_depth=8), Resample(target_sample_rate=11025)]),
}
STRETCH = {"stretch_0.9": 0.9, "stretch_1.1": 1.1}
# encoder, muxer, demuxer, extra output options
FFMPEG = {"mp3": ("libmp3lame", "mp3", "mp3", []), "aac": ("aac", "adts", "aac", []),
          "opus": ("libopus", "ogg", "ogg", ["-ar", "48000"])}


def fit(y: np.ndarray, n: int) -> np.ndarray:
    return np.pad(y, (0, max(0, n - len(y))))[:n].astype(np.float32)


def lossy(x: np.ndarray, codec: str, rate: str) -> np.ndarray:
    lib, mux, demux, extra = FFMPEG[codec]
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *extra, "-c:a",
                          lib, "-b:a", rate, "-f", mux, "pipe:1"], input=x.tobytes(), capture_output=True)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-f", demux, "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR),
                          "pipe:1"], input=enc.stdout, capture_output=True)
    y = np.frombuffer(dec.stdout, dtype=np.float32)
    # piped streams keep the encoder delay; remove it so that the window stays aligned with the clean condition
    seg = slice(SR, 3 * SR)
    lag = int(np.argmax(correlate(y[seg.start:seg.stop + 4096], x[seg], mode="valid", method="fft")))
    return fit(y[lag:], len(x))


class Codecs:
    """EnCodec and DAC round trips; each model is loaded at first use."""

    def __init__(self):
        self._encodec = self._dac = None

    @property
    def encodec(self):
        if self._encodec is None:
            self._encodec = EncodecModel.from_pretrained(MODELS / "encodec_24khz").to(DEV).eval()
        return self._encodec

    @property
    def dac(self):
        if self._dac is None:
            self._dac = DacModel.from_pretrained(MODELS / "dac_44khz").to(DEV).eval()
        return self._dac

    @torch.no_grad()
    def encodec_rt(self, x: np.ndarray, bw: float) -> np.ndarray:
        lo = librosa.resample(x, orig_sr=SR, target_sr=24000)
        enc = self.encodec.encode(torch.from_numpy(lo)[None, None].to(DEV), bandwidth=bw)
        y = self.encodec.decode(enc.audio_codes, enc.audio_scales)[0].reshape(-1).cpu().numpy()
        return fit(librosa.resample(fit(y, len(lo)), orig_sr=24000, target_sr=SR), len(x))

    @torch.no_grad()
    def dac_rt(self, x: np.ndarray, n_q: int | None = None) -> np.ndarray:
        pad = (-len(x)) % 512  # DAC hop length
        t = torch.from_numpy(np.pad(x, (0, pad)))[None, None].to(DEV)
        q = self.dac.encode(t, n_quantizers=n_q).quantized_representation
        return fit(self.dac.decode(quantized_representation=q).audio_values.reshape(-1).cpu().numpy(), len(x))


def transform(cond: str, x: np.ndarray, codecs: Codecs) -> np.ndarray:
    n = len(x)
    if cond == "bw12k":
        return fit(librosa.resample(librosa.resample(x, orig_sr=SR, target_sr=24000), orig_sr=24000, target_sr=SR), n)
    if cond.split("_")[0] in FFMPEG:
        codec, rate = cond.split("_")
        return lossy(x, codec, rate + "k")
    if cond.startswith("encodec_"):
        return codecs.encodec_rt(x, float(cond.split("_")[1]))
    if cond.startswith("dac44"):
        return codecs.dac_rt(x, int(cond.split("_q")[1]) if "_q" in cond else None)
    if cond in STRETCH:
        y = time_stretch(x, SR, stretch_factor=STRETCH[cond])[0]
        return fit(y[max(0, (len(y) - n) // 2):], n)
    if cond == "lufs_m14":
        loud = pyloudnorm.Meter(SR).integrated_loudness(x)
        return fit(Limiter(threshold_db=-1)(pyloudnorm.normalize.loudness(x, loud, -14.0).astype(np.float32), SR), n)
    if cond.startswith("lp"):
        return fit(sosfilt(butter(5, float(cond[2:-1]) * 1000, btype="low", fs=SR, output="sos"), x), n)
    return fit(BOARDS[cond]()(x, SR), n)
