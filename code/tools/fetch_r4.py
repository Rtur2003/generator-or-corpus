"""FMA tracks behind the 296 reference titles of Echoes.

The manifest of Echoes names each reference as "<title> - <artist>". A title that FMA holds twice resolves to the copy in the
small or medium subset. If both copies are in the large subset, the shorter one with a top genre is kept and the row is flagged
`ambiguous`. References outside FMA medium are read from fma_full.zip by HTTP range requests.
Output: echoes_refs_fma.csv, the MP3 files, and rows with source `echoes_ref` in inventory.csv.
Usage: python fetch_r4.py
"""
import csv
import io
import zipfile

import pandas as pd
import requests

from paths import AUDIT, RAW

URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
OUT = RAW / "fma_full_refs"


class HttpRange(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url, self.block, self.pos = url, block, 0
        self.s = requests.Session()
        self.size = int(self.s.head(url, timeout=60).headers["Content-Length"])
        self.cache = (-1, b"")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _get(self, start, end):
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
                r.raise_for_status()
                if len(r.content) == end - start:
                    return r.content
            except requests.RequestException:
                if attempt == 4:
                    raise
        raise IOError(f"short read {start}-{end}")

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        start, data = self.cache
        if not (start <= self.pos and self.pos + n <= start + len(data)):
            start = self.pos
            data = self._get(start, min(self.size, start + max(n, self.block)))
            self.cache = (start, data)
        out = data[self.pos - start:self.pos - start + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def resolve() -> pd.DataFrame:
    with zipfile.ZipFile(RAW / "echoes/Echoes.zip") as z:
        m = pd.read_csv(io.BytesIO(z.read("Echoes/dataset_manifest.csv")))
    with zipfile.ZipFile(RAW / "fma/fma_metadata.zip") as z:
        r = pd.read_csv(io.BytesIO(z.read("fma_metadata/raw_tracks.csv")), low_memory=False,
                        usecols=["track_id", "track_title", "artist_name", "track_duration", "license_title"])
        t = pd.read_csv(io.BytesIO(z.read("fma_metadata/tracks.csv")), index_col=0, header=[0, 1], low_memory=False)
    refs = m[["original_audio", "genre"]].drop_duplicates("original_audio")
    refs["key"] = refs.original_audio.str.strip().str.lower()
    r["key"] = (r.track_title.astype(str).str.strip() + " - " + r.artist_name.astype(str).str.strip()).str.lower()
    j = refs.merge(r, on="key", how="left")
    j["subset"] = j.track_id.map(t[("set", "subset")])
    j["genre_top"] = j.track_id.map(t[("track", "genre_top")])
    j["artist_id"] = j.track_id.map(t[("artist", "id")])
    j["secs"] = j.track_duration.map(lambda s: sum(int(p) * 60 ** i for i, p in enumerate(reversed(str(s).split(":")))))
    j["local"] = j.subset.isin(["small", "medium"])
    j["n_ids"] = j.groupby("key").track_id.transform("nunique")
    j = j.sort_values(["key", "local", "genre_top", "secs"], ascending=[True, False, True, True], na_position="last")
    j["ambiguous"] = (j.n_ids > 1) & ~j.groupby("key").local.transform("any")
    j = j.drop_duplicates("key").drop(columns=["key"])
    if j.track_id.isna().any():
        raise SystemExit(f"unmatched references: {j.original_audio[j.track_id.isna()].tolist()}")
    j["track_id"] = j.track_id.astype(int)
    return j


def main() -> None:
    j = resolve()
    j.to_csv(AUDIT / "echoes_refs_fma.csv", index=False)
    need = j[~j.local]
    print(f"{len(j)} references: {j.local.sum()} in FMA small/medium, {len(need)} to read from fma_full.zip, "
          f"{j.ambiguous.sum()} ambiguous", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(HttpRange(URL)) as z:
        for tid in need.track_id:
            dst = OUT / f"{tid:06d}.mp3"
            if not dst.exists():
                data = z.read(f"fma_full/{tid // 1000:03d}/{tid:06d}.mp3")
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(dst)
                print(f"{tid} {len(data) / 1e6:.1f} MB", flush=True)
            rows.append(["echoes_ref", dst.as_posix(), dst.as_posix(), dst.stat().st_size, ".mp3"])
    inv = pd.read_csv(AUDIT / "inventory.csv")
    have = set(inv.member)
    with (AUDIT / "inventory.csv").open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(r for r in rows if r[2] not in have)
    print("done", flush=True)


if __name__ == "__main__":
    main()
