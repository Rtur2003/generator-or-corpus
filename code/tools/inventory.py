"""List every audio file inside the downloaded archives, without unpacking them.

One row per file: source, archive, member (path inside the archive, or the file itself), bytes, extension.
Output: inventory.csv, inventory_summary.csv (files and bytes per source and extension).
Usage: python inventory.py
"""
import csv
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

from paths import AUDIT, RAW, STORE

RAW_D = RAW
RAW_C = STORE / "raw"
OUT = AUDIT
AUDIO = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".au"}


def both(rel: str) -> list:
    """Every file matching a pattern under the same relative path on D: and C:."""
    return sorted(p for root in (RAW_D, RAW_C) for p in root.glob(rel))


def zip_members(path: Path):
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            if not i.is_dir():
                yield i.filename, i.file_size


def tar_members(path: Path):
    with tarfile.open(path, "r:*") as t:
        for m in t:
            if m.isfile():
                yield m.name, m.size


ARCHIVES = {
    "fma": ("fma/fma_medium.zip", zip_members),
    "jamendo": ("jamendo*/raw_30s_audio-low-*.tar", tar_members),
    "echoes": ("echoes/Echoes.zip", zip_members),
    "fakemusiccaps": ("fakemusiccaps/FakeMusicCaps.zip", zip_members),
    "sonics": ("sonics/fake_songs/part_*.zip", zip_members),
    "song_describer": ("song_describer/audio.zip", zip_members),
    "musicnet": ("musicnet/musicnet.tar.gz", tar_members),
}
LOOSE = {"music8k": "music8k/**/*", "aime": "aime/audio/**/*"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    count, size = Counter(), Counter()
    with (OUT / "inventory.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "archive", "member", "bytes", "ext"])

        def row(source, archive, member, n):
            ext = Path(member).suffix.lower()
            if ext in AUDIO:
                w.writerow([source, archive, member, n, ext])
                count[source, ext] += 1
                size[source, ext] += n

        for source, (pattern, lister) in ARCHIVES.items():
            paths = both(pattern)
            if not paths:
                raise SystemExit(f"missing archive for {source}: {pattern}")
            for p in paths:
                for member, n in lister(p):
                    row(source, p.as_posix(), member, n)
                print(f"listed {source} {p.name}", flush=True)
        for source, pattern in LOOSE.items():
            for p in both(pattern):
                if p.is_file():
                    row(source, p.as_posix(), p.as_posix(), p.stat().st_size)
            print(f"listed {source}", flush=True)
    with (OUT / "inventory_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "ext", "files", "gb"])
        for (source, ext), n in sorted(count.items()):
            w.writerow([source, ext, n, round(size[source, ext] / 1e9, 2)])
    print("done", flush=True)


if __name__ == "__main__":
    main()
