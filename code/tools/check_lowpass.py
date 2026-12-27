"""Does the low-pass of R1+lp7 remove the band edge as a shortcut? (registration, section 6)

SONICS and the 16-kHz generators of Echoes stop at 7.25 to 7.3 kHz, FakeMusicCaps at 8 kHz; the human corpora are full band. For
60 windows per source, the low-pass is applied as a round trip through 16 kHz (lp8) and 14 kHz (lp7). Two measures follow: the
60-dB bandwidth and the energy between 6.9 and 8 kHz relative to 0.1 to 6 kHz. AUROC of each measure for each fake source
against FMA and MTG-Jamendo: 0.5 means that nothing of the band edge is left.
Without --partitions the windows come from every partition, as in the first run, which came before the splits.
Output: lowpass_check.csv, or lowpass_check_<names>.csv with --partitions.
Usage: python check_lowpass.py [--partitions train,calibration]
"""
import argparse

import numpy as np
import pandas as pd
import scipy.signal
import soxr
from sklearn.metrics import roc_auc_score

from canon_io import CANON, STORE_SR, load_window
from paths import AUDIT

OUT = AUDIT / "lowpass_check.csv"
N = 60
SEED = 1
MIDS = {"lp8": 16000, "lp7": 14000}


def spectrum(x):
    return scipy.signal.welch(x, STORE_SR, nperseg=4096)


def bw60(f, p):
    db = 10 * np.log10(p + 1e-30)
    return f[np.nonzero(db > db.max() - 60)[0][-1]]


def band_db(f, p, lo, hi):
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() / p[(f >= 100) & (f < 6000)].sum() + 1e-30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partitions", default="", help="comma-separated partitions of canon/splits.csv, e.g. train,calibration")
    a = ap.parse_args()
    out = OUT
    m = pd.read_csv(CANON / "manifest_local.csv", low_memory=False, dtype={"member": str})
    m = m[m.peak > 1e-3]
    if a.partitions:
        parts = a.partitions.split(",")
        s = pd.read_csv(CANON / "splits.csv", usecols=["id", "partition"])
        m = m[m.id.isin(s.id[s.partition.isin(parts)])]
        out = OUT.with_name(f"lowpass_check_{'_'.join(parts)}.csv")
    groups = {s: m[m.source == s] for s in ("fma", "jamendo", "sonics", "fakemusiccaps")}
    groups["echoes16k"] = m[(m.source == "echoes") & (m.src_sr == 16000)]
    rows = []
    for name, g in groups.items():
        for r in g.sample(N, random_state=SEED).itertuples():
            x = load_window(r.canon_path, STORE_SR, "r0")
            for lp, mid in MIDS.items():
                y = soxr.resample(soxr.resample(x, STORE_SR, mid, quality="VHQ"), mid, STORE_SR, quality="VHQ")[:len(x)]
                f, p = spectrum(y)
                rows.append(dict(id=r.id, group=name, lowpass=lp, bw60_hz=bw60(f, p), e_6k9_8k_db=band_db(f, p, 6900, 8000)))
    d = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    print(d.groupby(["lowpass", "group"]).agg(bw60_median=("bw60_hz", "median"), bw60_p10=("bw60_hz", lambda s: s.quantile(.1)),
                                               e_6k9_8k_median=("e_6k9_8k_db", "median")).round(1).to_string())
    for lp in MIDS:
        s = d[d.lowpass == lp]
        for fake in ("sonics", "echoes16k", "fakemusiccaps"):
            t = s[s.group.isin(["fma", "jamendo", fake])]
            y = (t.group == fake).astype(int)
            print(f"{lp} {fake:13s} AUROC bw60 {roc_auc_score(y, -t.bw60_hz):.3f}  "
                  f"AUROC 6.9-8 kHz energy {roc_auc_score(y, -t.e_6k9_8k_db):.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
