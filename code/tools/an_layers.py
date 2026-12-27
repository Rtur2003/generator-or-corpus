"""Choice of the hidden layer for S5, S6 and S8 (registration, section 9.2).

Training partitions only, R1+lp7, 5-fold cross-validation grouped by lineage, mean AUROC over the eight training pairs.
Output: layer_choice.csv, layers.json.
Usage: python an_layers.py
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from an_common import FEAT, OUT, PAIRS, SSL, inputs, lr_head, sample


def layer_auc(x, y, g):
    aucs = []
    for tr, te in GroupKFold(n_splits=5).split(x, y, g):
        m = lr_head().fit(x[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.decision_function(x[te])))
    return float(np.mean(aucs))


def main():
    d = sample()
    tr = d[d.partition == "train"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, choice = [], {}
    for system in ("S5", "S6", "S8"):
        n_layers = np.load(FEAT / f"{SSL[system]}_r1_lp7.npy", mmap_mode="r").shape[1]
        for f, r in PAIRS:
            t = tr[tr.source.isin([f, r])]
            y, g = t.y.to_numpy(), t.group.to_numpy()
            xs = [inputs(system, "r1_lp7", t.id, layer=k) for k in range(n_layers)]
            aucs = Parallel(n_jobs=6)(delayed(layer_auc)(x, y, g) for x in xs)
            rows += [dict(system=system, model=SSL[system], pair=f"{f}|{r}", layer=k, auc=a) for k, a in enumerate(aucs)]
            print(system, f, r, " ".join(f"{a:.3f}" for a in aucs), flush=True)
        m = pd.DataFrame([x for x in rows if x["system"] == system]).groupby("layer").auc.mean()
        choice[system] = int(m[m == m.max()].index.max())
        print(system, "layer", choice[system], f"{m.max():.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "layer_choice.csv", index=False)
    (OUT / "layers.json").write_text(json.dumps(choice, indent=1))


if __name__ == "__main__":
    main()
