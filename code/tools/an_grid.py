"""Training and scoring of the crossed grid (registration, sections 9.3, 9.4 and 9.6).

One head per system, regime and training pair (generated source, human corpus), plus one pooled head on all six sources.
Every calibration and test window is scored once.
Output: eval_meta.csv, eval_list.csv (the scored windows, for extract_spectttra.py), scores_<system>_<regime>.npz (rows: the
8 pairs, then "pooled"), models/<system>_<regime>_pooled.joblib.
Usage: python an_grid.py [S0 S1 S5 S6 S8 S9]
"""
import sys

import joblib
import numpy as np
import pandas as pd

from an_common import CANON, FAKES, OUT, PAIRS, REALS, REGIMES, SYSTEMS, head, inputs, open_test, sample


def main():
    systems = sys.argv[1:] or SYSTEMS
    open_test("an_grid.py " + " ".join(systems))
    d = sample()
    ev = d.partition.isin(["calibration", "test"]).to_numpy()
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    d[ev][["id", "group", "partition", "source", "y", "generator"]].to_csv(OUT / "eval_meta.csv", index=False)
    m = pd.read_csv(CANON / "manifest_local.csv", usecols=["id", "canon_path"], low_memory=False)
    d[ev][["id"]].merge(m, on="id").to_csv(OUT / "eval_list.csv", index=False)
    train = (d.partition == "train").to_numpy()
    for system in systems:
        for regime in (["r0"] if system == "S0" else REGIMES):
            out = OUT / f"scores_{system}_{regime}.npz"
            x = inputs(system, regime, d.id)
            names, rows = [], []
            sets = [(f"{f}|{r}", d.source.isin([f, r]).to_numpy()) for f, r in PAIRS]
            sets.append(("pooled", d.source.isin(FAKES + REALS).to_numpy()))
            for name, mask in sets:
                m = train & mask
                h = head(system).fit(x[m], d.y.to_numpy()[m])
                rows.append(h.decision_function(x[ev]).astype(np.float32))
                names.append(name)
                if name == "pooled":
                    joblib.dump(h, OUT / "models" / f"{system}_{regime}_pooled.joblib")
            np.savez(out, pairs=np.array(names), scores=np.stack(rows), ids=d.id.to_numpy()[ev])
            print(f"{system} {regime}: non-finite inputs {int((~np.isfinite(x)).sum())}", flush=True)


if __name__ == "__main__":
    main()
