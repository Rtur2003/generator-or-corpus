"""Probes and processed audio of the processing audit (registration, section 9.6).

Probes: one window per lineage group (seed 0) from the analysis sample. The stored 30-s window of each probe goes through every
condition of pilot/p2_transform.py and is written as 16-bit FLAC at 44.1 kHz to canon/e12/<condition>/, so the extractors cut
the 10-s window and apply the regime as they do for clean audio. EnCodec and DAC run on 10-s chunks with 1 s of context on each
side. A result that would clip is scaled to a peak of 0.999.
Output: e12_probes.csv; e12_audio_<part>.csv (gain and error per file); the extraction lists e12_list_r1.csv (all probes),
e12_list_r0.csv (human test probes) and e12_list_auris.csv (100 FMA and 100 MTG-Jamendo human test probes).
Usage: python an_e12_audio.py cpu | gpu   (cpu: tools and lossy codecs; gpu: EnCodec and DAC)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pilot"))
from p2_transform import SR, Codecs, transform

from an_common import CANON, OUT, sample

TOOLS = ["master", "lufs_m14", "reverb", "pitch_up1", "pitch_up2", "pitch_dn2", "stretch_0.9", "stretch_1.1", "lp8k", "lp16k",
         "lofi", "bw12k"]
CODECS = ["mp3_32", "mp3_64", "mp3_128", "aac_128", "opus_64", "encodec_1.5", "encodec_3", "encodec_6", "encodec_24", "dac44",
          "dac44_q2"]
CONDS = TOOLS + CODECS
NEURAL = ("encodec_", "dac44")
HUMAN_TEST = {"fma": 300, "jamendo": 300, "song_describer": None, "musicnet": None, "aime_real": None, "echoes_ref": None}
FAKE_TEST = {"sonics": 100, "fakemusiccaps": 100, "echoes": 100, "aime": 100, "music8k": 100}
HUMAN_TRAIN = {"fma": 300, "jamendo": 300}


def pick(d, partition, caps, role):
    parts = []
    for src, cap in caps.items():
        s = d[(d.partition == partition) & (d.source == src)]
        s = s.groupby("group", group_keys=False).sample(n=1, random_state=0).sample(frac=1, random_state=0)
        parts.append(s.head(cap).assign(role=role) if cap else s.assign(role=role))
    return pd.concat(parts)


def probes():
    d = sample()
    m = pd.read_csv(CANON / "manifest_local.csv", usecols=["id", "canon_path"], low_memory=False)
    p = pd.concat([pick(d, "test", HUMAN_TEST, "test_human"), pick(d, "test", FAKE_TEST, "test_fake"),
                   pick(d, "train", HUMAN_TRAIN, "train_human")])
    return p.merge(m, on="id", how="left", validate="one_to_one").reset_index(drop=True)


def chunked(f, x, n=10 * SR, ctx=SR):
    out = np.zeros_like(x)
    for s in range(0, len(x), n):
        a, b = max(0, s - ctx), min(len(x), s + n + ctx)
        k = min(n, len(x) - s)
        out[s:s + k] = f(x[a:b])[s - a:s - a + k]
    return out


def rel(cond, pid):
    return f"e12/{cond}/{pid}.flac"


_codecs = Codecs()


def one(task):
    """Process one probe under one condition; returns the log row."""
    cond, pid, path = task
    gain, err = 0.0, ""
    try:
        x, sr = sf.read(CANON / path, dtype="float32")
        assert sr == SR
        if cond.startswith(NEURAL):
            y = chunked(lambda v: transform(cond, v, _codecs), x)
        else:
            y = transform(cond, x, _codecs)
        peak = float(np.max(np.abs(y))) if len(y) else 0.0
        if not np.isfinite(peak):
            raise ValueError("non-finite output")
        if peak > 0.999:
            gain = 20 * np.log10(0.999 / peak)
            y = y * np.float32(0.999 / peak)
        sf.write(CANON / rel(cond, pid), y, SR, subtype="PCM_16")
    except Exception as e:  # failed files are reported in the log
        err = f"{type(e).__name__}: {e}"[:200]
    return dict(key=f"{cond}:{pid}", condition=cond, id=pid, gain_db=round(gain, 3), error=err)


def write_audio(conds, p, log, workers=6):
    """Every probe of p under every condition; workers=1 keeps the work in this process."""
    for c in conds:
        (CANON / "e12" / c).mkdir(parents=True, exist_ok=True)
    tasks = [(c, r.id, r.canon_path) for c in conds for r in p.itertuples()]
    if workers == 1:
        rows = [one(t) for t in tasks]
    else:
        with Pool(workers) as pool:
            rows = pool.map(one, tasks, chunksize=4)
    pd.DataFrame(rows).to_csv(log, index=False)
    print(f"{len(rows)} files, errors: {sum(r['error'] != '' for r in rows)}", flush=True)


def main():
    part = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    p = probes()
    p.to_csv(OUT / "e12_probes.csv", index=False)
    lists = {"r1": p, "r0": p[p.role == "test_human"],
             "auris": p[(p.role == "test_human") & p.source.isin(["fma", "jamendo"])].groupby("source").head(100)}
    for k, s in lists.items():
        pd.DataFrame([dict(id=f"{c}:{i}", canon_path=rel(c, i)) for c in CONDS for i in s.id]).to_csv(
            OUT / f"e12_list_{k}.csv", index=False)
    conds = [c for c in CONDS if c.startswith(NEURAL) == (part == "gpu")]
    write_audio(conds, p, OUT / f"e12_audio_{part}.csv", workers=1 if part == "gpu" else 6)


if __name__ == "__main__":
    main()
