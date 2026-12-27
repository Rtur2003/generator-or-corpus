"""Chromaprint fingerprints (fpcalc 1.6.2, algorithm 2), candidate search and alignment.

One item covers 4096/3 samples at 11,025 Hz (about 0.124 s). Unrelated audio gives a bit error rate near 0.5 at one alignment,
the same recording a low rate even after resampling and re-encoding. The best of many shifts goes lower by chance, so the link
threshold comes from calibrate_link.py. Prints are taken from the whole original file (up to 1,200 s), because duplicates can
lie outside the stored 30-s excerpt.
"""
import subprocess
import tarfile
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import sparse

from paths import CANON, RAW as RAW_DIR, STORE

ITEM_S = 4096 / 3 / 11025
CACHE = CANON / "chromaprint.npz"
RAW = {"D": f"{RAW_DIR.as_posix()}/", "C": f"{STORE.as_posix()}/raw/"}
BLOCK = 10000
_zips = {}


def chromaprint(src, length_s: int = 1200):
    """Raw print of a file path, or of audio bytes passed on stdin."""
    data = src if isinstance(src, bytes) else None
    arg = "-" if data is not None else str(src)
    r = subprocess.run(["fpcalc", "-raw", "-plain", "-length", str(length_s), arg], input=data, capture_output=True,
                       timeout=300)
    v = [int(x) for x in r.stdout.decode().strip().split(",") if x] if r.returncode == 0 else []
    return np.array(v, dtype=np.uint32) if len(v) >= 8 else None


def manifest_jobs(m, length_s: int = 1200) -> list:
    """One job per manifest row (columns id, root, archive_rel, member): the whole original file."""
    jobs, offsets = [], {}
    for r in m.itertuples(index=False):
        archive = RAW[r.root] + r.archive_rel
        if r.archive_rel.endswith(".tar"):
            if archive not in offsets:
                with tarfile.open(archive) as t:
                    offsets[archive] = {x.name: (x.offset_data, x.size) for x in t.getmembers()}
            off, size = offsets[archive][r.member]
            jobs.append((r.id, "tar", archive, f"{off}:{size}", length_s))
        elif r.archive_rel.endswith(".tar.gz"):
            jobs.append((r.id, "targz", archive, r.member, length_s))
        elif r.archive_rel.endswith(".zip"):
            jobs.append((r.id, "zip", archive, r.member, length_s))
        else:
            jobs.append((r.id, "file", archive, "", length_s))
    return jobs


def source_bytes(kind: str, archive: str, member: str) -> bytes:
    if kind == "zip":
        z = _zips.get(archive) or _zips.setdefault(archive, zipfile.ZipFile(archive))
        return z.read(member)
    if kind == "tar":
        off, size = (int(v) for v in member.split(":"))
        with open(archive, "rb") as f:
            f.seek(off)
            return f.read(size)
    return Path(archive).read_bytes()


def _job(job):
    key, kind, archive, member, length_s = job
    try:
        return key, chromaprint(source_bytes(kind, archive, member), length_s)
    except Exception:  # a missing print is reported by the caller
        return key, None


def prints_for(jobs, workers: int, cache: Path = CACHE) -> dict:
    """Prints of the jobs (key, kind, archive, member, length_s), key -> print; an empty array where there is none.
    Computed prints are kept in the cache file and reused."""
    empty = np.zeros(0, dtype=np.uint32)
    have = {}
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            keys, flat, offs = z["keys"].tolist(), z["flat"], z["offsets"]
        have = {k: flat[offs[i]:offs[i + 1]] for i, k in enumerate(keys)}
    todo = [j for j in jobs if j[0] not in have]
    print(f"prints: {len(todo)} to compute, {len(jobs) - len(todo)} cached", flush=True)
    if todo:
        with Pool(workers) as pool:
            for k, fp in pool.imap_unordered(_job, [j for j in todo if j[1] != "targz"], chunksize=16):
                have[k] = empty if fp is None else fp
        for archive in {j[2] for j in todo if j[1] == "targz"}:  # .tar.gz can only be read in order
            want = {j[3]: j for j in todo if j[1] == "targz" and j[2] == archive}
            with tarfile.open(archive, "r|gz") as t:
                for x in t:
                    if x.name in want:
                        fp = chromaprint(t.extractfile(x).read(), want[x.name][4])
                        have[want[x.name][0]] = empty if fp is None else fp
        keys = list(have)
        np.savez(cache, keys=np.array(keys), flat=np.concatenate([have[k] for k in keys]),
                 offsets=np.cumsum([0] + [len(have[k]) for k in keys]))
    return {j[0]: have[j[0]] for j in jobs}


def item_matrix(prints: list, vocab: np.ndarray) -> sparse.csr_matrix:
    rows, cols = [], []
    for i, p in enumerate(prints):
        u = np.unique(p)
        pos = np.searchsorted(vocab, u)
        hit = (pos < len(vocab)) & (vocab[np.minimum(pos, len(vocab) - 1)] == u)
        rows.append(np.full(int(hit.sum()), i, dtype=np.int32))
        cols.append(pos[hit].astype(np.int32))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.int16), (rows, cols)), shape=(len(prints), len(vocab)))


def shared_items(query: list, ref, max_df: int, min_shared: int):
    """Pairs (q, r, shared) whose prints share at least min_shared distinct items; items in more than max_df reference
    prints (silence, steady tones) are not indexed. With ref=None the query set is compared with itself (pairs q < r).
    Queries go in blocks of BLOCK rows to bound memory."""
    pool = query if ref is None else ref
    vals, df = np.unique(np.concatenate([np.unique(p) for p in pool]), return_counts=True)
    vocab = vals[df <= max_df]
    r = item_matrix(pool, vocab).T.tocsr()
    out = []
    for b0 in range(0, len(query), BLOCK):
        co = (item_matrix(query[b0:b0 + BLOCK], vocab) @ r).tocoo()
        sel = co.data >= min_shared
        if ref is None:
            sel &= co.col > co.row + b0
        out.append((co.row[sel] + b0, co.col[sel], co.data[sel]))
    return tuple(np.concatenate(x) for x in zip(*out)) if out else (np.array([]),) * 3


def best_ber(a: np.ndarray, b: np.ndarray):
    """Lowest bit error rate of a against b over all shifts that overlap by at least half of the shorter print.

    Returns (ber, shift_s), shift_s being where a starts inside b; (nan, nan) if either print is missing.
    """
    if a is None or b is None or len(a) < 8 or len(b) < 8:
        return np.nan, np.nan
    n = min(len(a), len(b))
    best, shift = 1.0, 0
    for s in range(-(len(a) - n // 2), len(b) - n // 2 + 1):
        i0, j0 = max(0, -s), max(0, s)
        m = min(len(a) - i0, len(b) - j0)
        if m < n // 2:
            continue
        ber = int(np.bitwise_count(a[i0:i0 + m] ^ b[j0:j0 + m]).sum()) / (32 * m)
        if ber < best:
            best, shift = ber, s
    return round(best, 4), round(shift * ITEM_S, 1)


def pair_ber(ab):
    return best_ber(*ab)
