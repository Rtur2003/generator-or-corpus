"""Format and bandwidth census per source and generator.

A file counts as band-limited below 8.5 kHz when its source was at 16 kHz or was upsampled from it.
Output: e0_census.csv, e0_census.md.
Usage: python e0_census.py
"""

import pandas as pd

from paths import AUDIT, CANON

MANIFEST = CANON / "manifest.csv"
OUT = AUDIT


def q(s, p):
    return s.quantile(p)


def census(m: pd.DataFrame, keys: list) -> pd.DataFrame:
    g = m.groupby(keys)
    t = pd.DataFrame({
        "files": g.size(),
        "lineages": g.lineage.nunique(),
        "format": g.src_format.agg(lambda s: "/".join(sorted(s.unique()))),
        "sr_hz": g.src_sr.agg(lambda s: "/".join(str(v) for v in sorted(s.unique()))),
        "stereo_share": g.src_channels.agg(lambda s: round((s > 1).mean(), 3)),
        "dur_median_s": g.src_duration_s.median().round(1),
        "kbps_median": g.src_avg_kbps.median().round(0),
        "bw60_p10_hz": g.bw60_hz.agg(lambda s: q(s, 0.1)).round(0),
        "bw60_median_hz": g.bw60_hz.median().round(0),
        "bw60_p90_hz": g.bw60_hz.agg(lambda s: q(s, 0.9)).round(0),
        "share_bw_lt_8k5": g.bw60_hz.agg(lambda s: round((s < 8500).mean(), 3)),
        "share_bw_ge_16k": g.bw60_hz.agg(lambda s: round((s >= 16000).mean(), 3)),
        "lufs_median": g.lufs.median().round(1),
        "clipped_share": g.clipped.agg(lambda s: round((s > 0).mean(), 4)),
    })
    return t.reset_index()


def main() -> None:
    m = pd.read_csv(MANIFEST)
    m["generator"] = m.generator.fillna("")
    by_source = census(m, ["source", "label"])
    by_gen = census(m, ["source", "label", "generator"])
    OUT.mkdir(parents=True, exist_ok=True)
    by_gen.to_csv(OUT / "e0_census.csv", index=False)
    with (OUT / "e0_census.md").open("w", encoding="utf-8") as f:
        f.write("# E0 census\n\nPer source\n\n" + by_source.to_markdown(index=False) + "\n\nPer generator\n\n"
                + by_gen.to_markdown(index=False) + "\n")
    print(by_source.to_string(index=False))


if __name__ == "__main__":
    main()
