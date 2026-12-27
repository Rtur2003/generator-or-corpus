"""Logits of the published SpecTTTra detectors of SONICS (exploratory).

Three 5-s variants (alpha, beta, gamma). The score of a 10-s window is the mean logit of its two halves, each divided by its
standard deviation as in the SONICS loader. Default rows: the clean and processed test probes and the clean calibration human
clips of FMA and MTG-Jamendo.
Output: e12_spectttra_<regime>.npy (rows x 3 logits) and e12_spectttra_<regime>_index.csv.
Usage: python extract_spectttra.py --regime r1+lp7 [--list CSV --name NAME]
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from an_common import CANON, OUT as RES, REALS, sample
from an_e12_audio import CONDS
from canon_io import load_window
from paths import DATA, FEATURES, MODELS

SONICS = DATA / "code" / "sonics"
sys.path.append(str(SONICS))
from sonics.models.hf_model import HFAudioClassifier

FEAT = FEATURES
VARIANTS = ["alpha", "beta", "gamma"]
SR, HALF = 16000, 5 * 16000
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Windows(Dataset):
    def __init__(self, paths, regime):
        self.paths, self.regime = paths, regime

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = load_window(self.paths[i], SR, self.regime)[: 2 * HALF]
        x = np.pad(x, (0, 2 * HALF - len(x))).reshape(2, HALF)
        return torch.from_numpy(x / np.maximum(x.std(axis=1, keepdims=True), 1e-6)).float()


class PerClipDb(torch.nn.Module):
    """The published front end floors the mel spectrogram at top_db below the loudest bin of the whole batch, so a score would
    depend on the clips it is batched with. A channel axis makes torchaudio take the maximum of each half on its own."""

    def __init__(self, to_db):
        super().__init__()
        self.to_db = to_db

    def forward(self, x):
        return self.to_db(x.unsqueeze(1)).squeeze(1)


def load_models(variants=VARIANTS):
    models = [HFAudioClassifier.from_pretrained(str(MODELS / f"sonics-spectttra-{v}-5s")).to(DEV).eval() for v in variants]
    for m in models:
        found = [k for k in m.modules() if hasattr(k, "amplitude_to_db")]
        assert len(found) == 1
        found[0].amplitude_to_db = PerClipDb(found[0].amplitude_to_db)
    return models


def rows():
    p = pd.read_csv(RES / "e12_probes.csv")
    t = p[p.role.isin(["test_human", "test_fake"])]
    d = sample()
    cal = d[(d.partition == "calibration") & d.source.isin(REALS)][["id"]]
    m = pd.read_csv(CANON / "manifest_local.csv", usecols=["id", "canon_path"], low_memory=False)
    clean = pd.concat([t[["id", "canon_path"]], cal.merge(m, on="id", validate="one_to_one")]).drop_duplicates("id")
    proc = [pd.DataFrame({"id": [f"{c}:{i}" for i in t.id], "canon_path": [f"e12/{c}/{i}.flac" for i in t.id]})
            for c in CONDS]
    return pd.concat([clean] + proc, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--list", help="CSV with id and canon_path to score instead of the default rows")
    ap.add_argument("--name", help="output name instead of e12_spectttra_<regime>")
    a = ap.parse_args()
    tag = a.name or f"e12_spectttra_{a.regime.replace('+', '_')}"
    d = pd.read_csv(a.list, usecols=["id", "canon_path"]) if a.list else rows()
    models = load_models()
    dl = DataLoader(Windows(d.canon_path.tolist(), a.regime), batch_size=a.bs, num_workers=a.workers)
    logits = []
    with torch.inference_mode():
        for x in dl:
            x = x.to(DEV).reshape(-1, HALF)
            logits.append(torch.stack([m(x).float().reshape(-1, 2).mean(1) for m in models], 1).cpu().numpy())
    np.save(FEAT / f"{tag}.npy", np.concatenate(logits))
    d[["id"]].to_csv(FEAT / f"{tag}_index.csv", index=False)
    print(f"{tag}: {len(d)} windows", flush=True)


if __name__ == "__main__":
    main()
