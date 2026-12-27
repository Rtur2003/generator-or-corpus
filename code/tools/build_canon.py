"""Canonical audio store and measurements on the source files.

Every file of inventory.csv is read from its archive and stored as one FLAC: mono, 44.1 kHz, 16 bit, the center 30 s (the whole
file when shorter). The main 10-s window of the study is the center of this excerpt.
Measured before resampling: format, codec, sampling rate, channels, duration, mean bit rate, 60-dB bandwidth (highest frequency
within 60 dB of the spectral peak, Welch) and 99% roll-off. Loudness (BS.1770) is measured on the stored excerpt.
Left out: resource forks inside FakeMusicCaps.zip and Echoes files that its manifest does not list.
Output: canon/audio/<source>/<id[:2]>/<id>.flac, index_local.csv (one row per file). Stored files are skipped on a second run.
Usage: python build_canon.py [--limit N] [--workers N]
"""
import argparse
import csv
import hashlib
import io
import tarfile
import tempfile
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyloudnorm
import scipy.signal
import soundfile as sf
import soxr

from paths import AUDIT, CANON, RAW, STORE

RAW_ROOTS = (f"{RAW.as_posix()}/", f"{STORE.as_posix()}/raw/")
INVENTORY = AUDIT / "inventory.csv"
SR = 44100
WINDOW_S = 30.0
PAD_S = 0.05
FIELDS = ["id", "source", "root", "archive_rel", "member", "src_bytes", "src_sha256", "src_format", "src_subtype", "src_sr",
          "src_channels", "src_frames", "src_duration_s", "src_avg_kbps", "win_start_s", "stored_s", "bw60_hz",
          "rolloff99_hz", "peak", "clipped", "lufs", "pcm_sha256", "canon_path", "error"]


def split_root(path: str):
    for root in RAW_ROOTS:
        if path.startswith(root):
            return root[0], path[len(root):]
    raise ValueError(path)


def member_key(source: str, archive: str, member: str) -> str:
    """Archive-independent key: the member path, or for loose files the path below the raw root."""
    return split_root(member)[1] if archive == member else member


def make_id(source: str, key: str) -> str:
    return f"{source}_{hashlib.sha256(f'{source}|{key}'.encode()).hexdigest()[:16]}"


def bandwidth(x: np.ndarray, sr: int):
    if len(x) < 4096 or not np.any(x):
        return np.nan, np.nan
    f, p = scipy.signal.welch(x, sr, nperseg=4096)
    db = 10 * np.log10(p + 1e-30)
    bw60 = f[np.nonzero(db > db.max() - 60)[0][-1]]
    c = np.cumsum(p)
    roll = f[np.searchsorted(c, 0.99 * c[-1])]
    return float(bw60), float(roll)


def decode(data: bytes, key: str):
    try:
        return sf.info(io.BytesIO(data)), *sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        suffix = Path(key).suffix
        if not suffix:
            raise
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"member{suffix}"
            path.write_bytes(data)
            return sf.info(path), *sf.read(path, dtype="float32", always_2d=True)


def process(data: bytes, source: str, root: str, archive_rel: str, key: str) -> dict:
    cid = make_id(source, key)
    row = dict.fromkeys(FIELDS, "")
    row.update(id=cid, source=source, root=root, archive_rel=archive_rel, member=key, src_bytes=len(data),
               src_sha256=hashlib.sha256(data).hexdigest())
    try:
        info, x, sr = decode(data, key)
        n = len(x)
        dur = n / sr
        row.update(src_format=info.format, src_subtype=info.subtype, src_sr=sr, src_channels=x.shape[1], src_frames=n,
                   src_duration_s=round(dur, 3), src_avg_kbps=round(len(data) * 8 / dur / 1000, 1) if dur else "")
        mono = x.mean(axis=1)
        w = int(round(WINDOW_S * sr))
        start = (n - w) // 2 if n > w else 0
        seg = mono[start:start + w]
        bw60, roll = bandwidth(seg, sr)
        pad = int(PAD_S * sr)
        lo, hi = max(0, start - pad), min(n, start + len(seg) + pad)
        y = soxr.resample(mono[lo:hi], sr, SR, quality="VHQ") if sr != SR else mono[lo:hi]
        off = int(round((start - lo) * SR / sr))
        y = y[off:off + int(round(len(seg) * SR / sr))]
        q = np.rint(y * 32768.0)
        clipped = int(np.count_nonzero((q > 32767) | (q < -32768)))
        pcm = np.clip(q, -32768, 32767).astype(np.int16)
        try:
            lufs = pyloudnorm.Meter(SR).integrated_loudness(pcm.astype(np.float64) / 32768.0)
        except ValueError:
            lufs = np.nan
        out = CANON / "audio" / source / cid[len(source) + 1:][:2] / f"{cid}.flac"
        out.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out, pcm, SR, format="FLAC", subtype="PCM_16")
        row.update(win_start_s=round(start / sr, 3), stored_s=round(len(pcm) / SR, 3), bw60_hz=round(bw60),
                   rolloff99_hz=round(roll), peak=round(float(np.abs(y).max()), 4) if len(y) else "", clipped=clipped,
                   lufs=round(float(lufs), 2) if np.isfinite(lufs) else "",
                   pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(), canon_path=out.relative_to(CANON).as_posix())
    except Exception as e:  # every failure is recorded in the index
        row["error"] = f"{type(e).__name__}: {e}"[:300]
    return row


_open = {}


def read_member(kind: str, archive: str, member: str, offset: int, size: int) -> bytes:
    if kind == "loose":
        return Path(archive).read_bytes()
    if kind == "zip":
        z = _open.get(archive) or _open.setdefault(archive, zipfile.ZipFile(archive))
        return z.read(member)
    f = _open.get(archive) or _open.setdefault(archive, open(archive, "rb"))
    f.seek(offset)
    return f.read(size)


def work(task):
    source, kind, archive, member, offset, size = task
    root, archive_rel = split_root(archive)
    data = read_member(kind, archive, member, offset, size)
    return process(data, source, root, archive_rel, member_key(source, archive, member))


def echoes_listed(zip_path: str) -> set:
    with zipfile.ZipFile(zip_path) as z:
        m = pd.read_csv(io.BytesIO(z.read("Echoes/dataset_manifest.csv")))
    return {"Echoes/" + p for p in m.path_in_dataset}


def tasks(inv: pd.DataFrame, done: set, limit: int):
    inv = inv[~inv.member.str.contains("__MACOSX/") & ~inv.member.str.split("/").str[-1].str.startswith("._")]
    ech = inv[inv.source == "echoes"]
    if len(ech):
        listed = echoes_listed(ech.archive.iloc[0])
        inv = inv[(inv.source != "echoes") | inv.member.isin(listed)]
    inv = inv[inv.source != "musicnet"]
    if limit:
        inv = inv.groupby("source", group_keys=False).head(limit)
    offsets = {}
    for tar in inv.archive[inv.archive.str.endswith(".tar")].unique():
        with tarfile.open(tar) as t:
            for m in t.getmembers():
                offsets[tar, m.name] = (m.offset_data, m.size)
    out = []
    for r in inv.itertuples(index=False):
        if make_id(r.source, member_key(r.source, r.archive, r.member)) in done:
            continue
        if r.archive == r.member:
            out.append((r.source, "loose", r.archive, r.member, 0, 0))
        elif r.archive.endswith(".zip"):
            out.append((r.source, "zip", r.archive, r.member, 0, 0))
        else:
            off, size = offsets[r.archive, r.member]
            out.append((r.source, "tar", r.archive, r.member, off, size))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="members per source (test runs)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    CANON.mkdir(parents=True, exist_ok=True)
    index = CANON / "index_local.csv"
    done = set()
    if index.exists():
        prev = pd.read_csv(index, usecols=["id", "error"], dtype=str)
        done = set(prev.id[prev.error.isna()])
    inv = pd.read_csv(INVENTORY)
    todo = tasks(inv, done, args.limit)
    print(f"{len(todo)} members to write, {len(done)} already done", flush=True)
    new = not index.exists()
    with index.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        with Pool(args.workers) as pool:
            w.writerows(pool.imap_unordered(work, todo, chunksize=4))
        mn = inv[inv.source == "musicnet"]
        if len(mn):
            tar = mn.archive.iloc[0]
            root, rel = split_root(tar)
            wanted = {m for m in (mn.member[:args.limit] if args.limit else mn.member)
                      if make_id("musicnet", m) not in done}
            with tarfile.open(tar, "r|gz") as t:
                for m in t:
                    if not wanted:
                        break
                    if m.name in wanted:
                        wanted.discard(m.name)
                        w.writerow(process(t.extractfile(m).read(), "musicnet", root, rel, m.name))


if __name__ == "__main__":
    main()
