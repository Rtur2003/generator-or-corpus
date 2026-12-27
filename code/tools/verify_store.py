"""Checks of the canonical store.

1. Every index row without an error has its FLAC file, and no ID occurs twice.
2. For a sample per source, the FLAC decodes to the PCM whose SHA-256 is in the index.
3. For a smaller sample, the source file is processed again and every hash and measured field must be identical.
Output: verify_store.csv; exit code 1 on any failure.
Usage: python verify_store.py
"""
import hashlib
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd
import soundfile as sf

import build_canon as B
from paths import AUDIT

SEED = 20261210
SAMPLE_READ = 50
SAMPLE_REBUILD = 10
COMPARE = ["src_sha256", "src_format", "src_subtype", "src_sr", "src_channels", "src_frames", "win_start_s", "stored_s",
           "bw60_hz", "rolloff99_hz", "peak", "clipped", "lufs", "pcm_sha256"]


def main() -> None:
    idx = pd.read_csv(B.CANON / "index_local.csv", dtype=str, keep_default_na=False)
    ok = idx[idx.error == ""]
    rows, fail = [], 0
    dup = ok.id.duplicated(keep=False)
    missing = ~ok.canon_path.map(lambda p: (B.CANON / p).is_file())
    failed = set(idx.id[idx.error != ""]) - set(ok.id)
    print(f"index rows {len(idx)}, without error {len(ok)}, members that never decoded {len(failed)}, "
          f"duplicate IDs {int(dup.sum())}, missing files {int(missing.sum())}", flush=True)
    fail += int(dup.sum()) + int(missing.sum())
    shuffled = ok.sample(frac=1, random_state=SEED)
    read = shuffled.groupby("source").head(SAMPLE_READ)
    for r in read.itertuples(index=False):
        pcm, sr = sf.read(B.CANON / r.canon_path, dtype="int16")
        good = (hashlib.sha256(pcm.tobytes()).hexdigest() == r.pcm_sha256 and sr == B.SR
                and abs(len(pcm) / B.SR - float(r.stored_s)) < 1e-3)
        rows.append(dict(id=r.id, source=r.source, check="read", ok=good, detail=""))
        fail += not good
    rebuild = shuffled[shuffled.source != "musicnet"].groupby("source").head(SAMPLE_REBUILD)
    with tempfile.TemporaryDirectory() as tmp:
        B.CANON = Path(tmp)
        for r in rebuild.itertuples(index=False):
            archive = f"{r.root}:/paper2_data/raw/{r.archive_rel}"
            if archive.endswith(".zip"):
                data = B.read_member("zip", archive, r.member, 0, 0)
            elif archive.endswith(".tar"):
                with tarfile.open(archive) as t:
                    m = t.getmember(r.member)
                data = B.read_member("tar", archive, r.member, m.offset_data, m.size)
            else:
                data = Path(archive).read_bytes()
            new = B.process(data, r.source, r.root, r.archive_rel, r.member)
            diff = [c for c in COMPARE if str(new[c]) != r._asdict()[c]]
            rows.append(dict(id=r.id, source=r.source, check="rebuild", ok=not diff and new["id"] == r.id,
                             detail=";".join(f"{c}:{r._asdict()[c]}->{new[c]}" for c in diff)[:300]))
            fail += bool(diff) or new["id"] != r.id
    out = pd.DataFrame(rows)
    out.to_csv(AUDIT / "verify_store.csv", index=False)
    print(out.groupby(["check", "source"]).ok.agg(["size", "sum"]).to_string())
    if fail:
        print(f"FAILED: {fail} problems; see verify_store.csv")
        print(out[~out.ok].head(10).to_string(index=False))
        sys.exit(1)
    print("store verified")


if __name__ == "__main__":
    main()
