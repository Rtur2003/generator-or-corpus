"""Shared parts of the analysis: sample table, input matrix per system, classifier heads, check of the registration tag."""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from paths import CANON, DATA, FEATURES, RESULTS

REPO = Path(__file__).resolve().parent.parent
FEAT = FEATURES
OUT = RESULTS
OPEN_LOG = DATA / "logs" / "test_opening.log"
TAG = "paper2-prereg-v1"

FAKES = ["sonics", "fakemusiccaps", "echoes", "aime"]
REALS = ["fma", "jamendo"]
PAIRS = [(f, r) for f in FAKES for r in REALS]
SSL = {"S5": "wav2vec2-base", "S6": "xls-r-300m", "S8": "mert-95m", "S9": "clap-music"}
SYSTEMS = ["S0", "S1", "S5", "S6", "S8", "S9"]
REGIMES = ["r1_lp7", "r0"]
NUIS_DROP = {"id", "error"}
AURIS_DROP = {"id", "window_s", "vocal_error", "error"}
GBM_KW = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              class_weight="balanced", n_jobs=1, verbose=-1)
SEEDS = range(10)


def sample() -> pd.DataFrame:
    """Analysis sample with source, label (1 = AI), generator and lineage group, in the row order of splits.csv."""
    s = pd.read_csv(CANON / "splits.csv")
    s = s[s.in_sample].drop(columns="in_sample")
    m = pd.read_csv(CANON / "manifest.csv", usecols=["id", "source", "label", "generator"])
    d = s.merge(m, on="id", how="left", validate="one_to_one")
    assert d.source.notna().all()
    d["y"] = (d.label == "ai").astype(np.int8)
    # the human clips of AIME are an unseen corpus of their own
    d.loc[(d.source == "aime") & (d.y == 0), "source"] = "aime_real"
    return d.reset_index(drop=True)


def layers() -> dict:
    return json.loads((OUT / "layers.json").read_text())


def inputs(system: str, regime: str, ids: pd.Series, layer=None) -> np.ndarray:
    """Input matrix of one system, rows aligned to ids. SSL systems use the chosen layer unless one is given."""
    if system in ("S0", "S1"):
        f = FEAT / ("nuisance_r0.csv" if system == "S0" else f"auris47_{regime}.csv")
        t = pd.read_csv(f).drop_duplicates("id").set_index("id")
        t = t[[c for c in t.columns if c not in (NUIS_DROP if system == "S0" else AURIS_DROP)]]
        return t.reindex(ids).to_numpy(np.float32)
    name = SSL[system]
    e = np.load(FEAT / f"{name}_{regime}.npy", mmap_mode="r")
    idx = pd.read_csv(FEAT / f"{name}_{regime}_index.csv").id
    pos = pd.Series(np.arange(len(idx)), index=idx).reindex(ids).to_numpy()
    assert not np.isnan(pos.astype(float)).any(), f"ids missing in {name}_{regime}"
    if layer is None:
        layer = 0 if system == "S9" else layers()[system]
    return np.asarray(e[pos, layer, :], dtype=np.float32)


def lr_head():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"))


class GBMHead:
    """LightGBM with the fixed settings of the registration (section 9.4), averaged over ten seeds; returns the logit of the mean probability."""

    def fit(self, x, y):
        from lightgbm import LGBMClassifier
        self.imp = SimpleImputer(strategy="median").fit(x)
        xi = self.imp.transform(x)
        self.models = [LGBMClassifier(random_state=s, **GBM_KW).fit(xi, y) for s in SEEDS]
        return self

    def decision_function(self, x):
        xi = self.imp.transform(x)
        p = np.mean([m.predict_proba(xi)[:, 1] for m in self.models], axis=0)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p))


def head(system: str):
    return GBMHead() if system in ("S0", "S1") else lr_head()


def open_test(script: str) -> None:
    """Refuse to score test rows unless the pre-registration tag exists; log the opening."""
    r = subprocess.run(["git", "-C", str(REPO), "tag", "-l", TAG], capture_output=True, text=True)
    if r.stdout.strip() != TAG:
        sys.exit(f"tag {TAG} not found in {REPO}: test partitions stay sealed")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-list", "-n", "1", TAG], capture_output=True, text=True).stdout.strip()
    OPEN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with OPEN_LOG.open("a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')} {script} tag {TAG} {commit}\n")
