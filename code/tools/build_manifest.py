"""Manifest: canonical index joined with the metadata of each source (label, generator, lineage, license, role).

Two sources share a lineage key where they hold the same artist or prompt: MTG-Jamendo and Song Describer use
`jamendo_artist:<id>`, the generated and human clips of AIME share `aime_prompt:<hash>`. Keys are hashes or public IDs.
Output: manifest_local.csv (with archive paths), manifest.csv (without paths).
Usage: python build_manifest.py
"""
import hashlib
import io
import re
import zipfile

import pandas as pd

from paths import AUDIT, CANON, RAW


LICENCE = {
    "sonics": "CC BY-NC 4.0 (dataset); Suno/Udio terms apply",
    "fakemusiccaps": "CC BY-NC 4.0",
    "echoes": "CC BY-SA 4.0",
    "aime": "CC BY 4.0 (generated)",
    "music8k": "CC BY 4.0",
    "jamendo": "per-track CC (MTG-Jamendo)",
    "musicnet": "CC BY 4.0",
}
ROLE = {"sonics": "fake_source", "fakemusiccaps": "fake_source", "echoes": "fake_source", "aime": "fake_source",
        "fma": "real_corpus", "echoes_ref": "real_corpus", "jamendo": "real_corpus", "music8k": "unseen_test",
        "musicnet": "hard_negative", "song_describer": "real_extra"}
# Human corpus of the crossed design: the reference tracks of Echoes count as FMA, the human clips of AIME as MTG-Jamendo.
CORPUS = {"echoes_ref": "fma"}
MUSIC8K_GEN = {"sunov5_new": "suno_v5"}


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def sonics(d):
    m = pd.read_csv(RAW / "sonics/fake_songs.csv", usecols=["filename", "algorithm", "label"])
    m = m.set_index("filename")
    stem = d.member.str.extract(r"([^/]+)\.mp3$")[0]
    d["generator"] = stem.map(m.algorithm)
    d["subtype"] = stem.map(m.label)
    d["lineage"] = "sonics_prompt:" + stem.str.extract(r"^fake_(\d+)")[0]
    return d


def fakemusiccaps(d):
    d["generator"] = d.member.str.split("/").str[0]
    d["lineage"] = "musiccaps:" + d.member.str.extract(r"([^/]+)\.wav$")[0]
    return d


def echoes(d):
    with zipfile.ZipFile(RAW / "echoes/Echoes.zip") as z:
        m = pd.read_csv(io.BytesIO(z.read("Echoes/dataset_manifest.csv")))
    # Three Cyrillic reference titles collapse to the same file name; such files have no unique reference.
    m = m[~m.path_in_dataset.duplicated(keep=False)]
    m = m.set_index("Echoes/" + m.path_in_dataset)
    keep = d.member.isin(m.index)
    if (~keep).any():
        print(f"echoes: {(~keep).sum()} files with an ambiguous reference left out: {d.member[~keep].tolist()}")
    d = d[keep].copy()
    d["generator"] = d.member.map(m.generator)
    d["subtype"] = d.member.map(m["type"])
    d["lineage"] = "echoes_ref:" + d.member.map(m.original_audio).map(h)
    refs = pd.read_csv(AUDIT / "echoes_refs_fma.csv").set_index("original_audio")
    d["ref_track_id"] = "fma:" + d.member.map(m.original_audio).map(refs.track_id).astype("Int64").astype(str)
    return d


def aime(d):
    m = pd.read_csv(RAW / "aime/metadata.csv")
    m["key"] = m.file.str.replace(r"^[CD]:/paper2_data/raw/", "", regex=True)
    m = m.set_index("key")
    d["generator"] = d.member.map(m.model)
    tags = d.member.map(m.description).map(lambda s: ",".join(sorted(t.strip() for t in s.split(","))))
    d["lineage"] = "aime_prompt:" + tags.map(h)
    real = d.generator == "MTG-Jamendo"
    d.loc[real, "label"] = "human"
    d.loc[real, "generator"] = "human"
    d.loc[real, "licence"] = "per-track CC (MTG-Jamendo, via AIME)"
    d.loc[real, "role"] = "real_corpus"
    d.loc[real, "corpus"] = "jamendo"
    return d


def music8k(d):
    rel = d.member.str.replace(r"^music8k/", "", regex=True)
    d["generator"] = rel.str.split("/").str[0].replace(MUSIC8K_GEN)
    d["lineage"] = "music8k_song:" + rel.str.extract(r"(?:song_)?(\d+)(?:/sample_\d+)?\.mp3$")[0]
    return d


def fma(d):
    with zipfile.ZipFile(RAW / "fma/fma_metadata.zip") as z:
        t = pd.read_csv(io.BytesIO(z.read("fma_metadata/tracks.csv")), index_col=0, header=[0, 1], low_memory=False)
    tid = d.member.str.extract(r"(\d+)\.mp3$")[0].astype(int)
    if d.source.iloc[0] == "echoes_ref":
        refs = pd.read_csv(AUDIT / "echoes_refs_fma.csv").set_index("track_id")
        d["subtype"] = tid.map(refs.ambiguous).map({True: "ambiguous", False: ""})
    d["lineage"] = "fma_artist:" + tid.map(t[("artist", "id")]).astype("Int64").astype(str)
    d["licence"] = tid.map(t[("track", "license")]).fillna("unknown")
    if d.source.iloc[0] == "fma":
        d["subtype"] = tid.map(t[("track", "genre_top")]).fillna("")
    d["track_id"] = "fma:" + tid.astype(str)
    return d


def jamendo(d):
    m = pd.read_csv(RAW / "jamendo/meta/raw_30s.tsv", sep="\t", usecols=[0, 1], names=["track", "artist"], skiprows=1)
    m["tid"] = m.track.str.extract(r"(\d+)$")[0].astype(int)
    art = m.set_index("tid").artist.str.extract(r"(\d+)$")[0].astype(int)
    tid = d.member.str.extract(r"(\d+)\.low\.mp3$")[0].astype(int)
    d["lineage"] = "jamendo_artist:" + tid.map(art).astype("Int64").astype(str)
    d["track_id"] = "jamendo:" + tid.astype(str)
    return d


def song_describer(d):
    m = pd.read_csv(RAW / "song_describer/audio_metadata.tsv", sep="\t", header=None, usecols=[0, 1],
                    names=["track", "artist"])
    art = m.set_index(m.track.str.extract(r"(\d+)$")[0].astype(int)).artist.str.extract(r"(\d+)$")[0].astype(int)
    lic = {}
    text = (RAW / "song_describer/audio_licenses.txt").read_text(encoding="utf-8")
    for block in text.split("--"):
        p = re.search(r"(\d+)\.mp3", block)
        u = re.search(r"license: (\S+)", block)
        if p and u:
            lic[int(p.group(1))] = u.group(1)
    tid = d.member.str.extract(r"/(\d+)\.2min\.mp3$")[0].astype(int)
    d["lineage"] = "jamendo_artist:" + tid.map(art).astype("Int64").astype(str)
    d["licence"] = tid.map(lic).fillna("unknown")
    d["track_id"] = "jamendo:" + tid.astype(str)
    return d


def musicnet(d):
    m = pd.read_csv(RAW / "musicnet/musicnet_metadata.csv").set_index("id")
    rid = d.member.str.extract(r"(\d+)\.wav$")[0].astype(int)
    d["lineage"] = "musicnet_work:" + (rid.map(m.composer) + "|" + rid.map(m.composition)).map(h)
    d["subtype"] = rid.map(m.ensemble)
    return d


JOIN = {"sonics": sonics, "fakemusiccaps": fakemusiccaps, "echoes": echoes, "aime": aime, "music8k": music8k,
        "fma": fma, "echoes_ref": fma, "jamendo": jamendo, "song_describer": song_describer, "musicnet": musicnet}
FAKE = {"sonics", "fakemusiccaps", "echoes", "aime", "music8k"}
PUBLIC = ["id", "source", "corpus", "label", "generator", "subtype", "lineage", "track_id", "ref_track_id", "licence",
          "role", "src_format",
          "src_subtype", "src_sr", "src_channels", "src_duration_s", "src_avg_kbps", "stored_s", "bw60_hz",
          "rolloff99_hz", "lufs", "clipped", "src_sha256", "pcm_sha256"]


def main() -> None:
    idx = pd.read_csv(CANON / "index_local.csv", dtype={"member": str})
    idx = idx.drop_duplicates("id", keep="last")
    err = idx.error.notna()
    if err.any():
        print(f"{err.sum()} members failed to decode; kept out of the manifest:")
        print(idx.loc[err, ["source", "member", "error"]].to_string(index=False))
    idx = idx[~err]
    parts = []
    for source, d in idx.groupby("source"):
        d = d.copy()
        d["label"] = "ai" if source in FAKE else "human"
        d["generator"] = "" if source in FAKE else "human"
        d["subtype"] = ""
        d["track_id"] = ""
        d["ref_track_id"] = ""
        d["corpus"] = CORPUS.get(source, source)
        d["licence"] = LICENCE.get(source, "")
        d["role"] = ROLE[source]
        parts.append(JOIN[source](d))
    m = pd.concat(parts, ignore_index=True).sort_values("id")
    for col in ("generator", "lineage", "licence"):
        bad = m[col].isna() | (m[col] == "") | m[col].astype(str).str.endswith(":<NA>")
        if bad.any():
            raise SystemExit(f"{bad.sum()} rows without {col}: {m.loc[bad, ['source', 'member']].head().to_dict('records')}")
    m.to_csv(CANON / "manifest_local.csv", index=False)
    m[PUBLIC].to_csv(CANON / "manifest.csv", index=False)
    s = m.groupby(["source", "label", "generator"]).agg(files=("id", "size"), lineages=("lineage", "nunique"))
    print(s.to_string())


if __name__ == "__main__":
    main()
