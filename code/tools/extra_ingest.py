"""Extra human corpora (RWC, IRMAS testing data, MUSDB18-HQ) for the canonical store (exploratory).

Files are stored as by build_canon.py. RWC: every piece. IRMAS: every testing excerpt, grouped by song. MUSDB18-HQ: the mixture
of every track, grouped by artist.
Output: extra_index.csv.
Usage: python extra_ingest.py rwc irmas musdb
"""
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from build_canon import process
from paths import RAW_EXTRA, RESULTS

RAW = RAW_EXTRA
INDEX = RESULTS / "extra_index.csv"


def members(corpus):
    for z in sorted((RAW / corpus).glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                if corpus == "musdb" and not m.endswith("/mixture.wav"):
                    continue
                if m.lower().endswith(".wav"):
                    yield z, m


def group(corpus, member):
    p = Path(member)
    if corpus == "rwc":
        return f"rwc:{p.stem}"
    if corpus == "irmas":
        return "irmas:" + re.sub(r"-\d+$", "", p.stem).strip().lower()
    return "musdb:" + p.parent.name.split(" - ")[0].strip().lower()


def main():
    rows = []
    for corpus in sys.argv[1:]:
        for z, m in members(corpus):
            with zipfile.ZipFile(z) as zf:
                data = zf.read(m)
            r = process(data, corpus, RAW.as_posix(), z.name, f"{corpus}/{m}")
            rows.append({**r, "corpus": corpus, "group": group(corpus, m)})
        print(corpus, "done", flush=True)
    pd.DataFrame(rows).to_csv(INDEX, index=False)


if __name__ == "__main__":
    main()
