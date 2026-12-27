"""Embeddings of the frozen encoders (S5, S6, S8, S9) for the 10-s window.

Mean over time of every hidden state; for CLAP, the audio embedding.
Output: <model>_<regime>.npy, float16 [windows, layers, dim], and <model>_<regime>_index.csv with the row order.
Usage: python extract_embed.py <model> --regime r1+lp7 [--list CSV --name NAME] [--bs 8] [--workers 3]
       model: wav2vec2-base, xls-r-300m, mert-95m, clap-music
"""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoFeatureExtractor, AutoModel, ClapFeatureExtractor, ClapModel, Wav2Vec2Model

from canon_io import load_window
from paths import CANON, FEATURES, MODELS

OUT = FEATURES
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SPEC = {  # name: (loader, folder, rate, kind, layers, dim)
    "wav2vec2-base": (Wav2Vec2Model, "wav2vec2-base", 16000, "wav", 13, 768),
    "xls-r-300m": (Wav2Vec2Model, "wav2vec2-xls-r-300m", 16000, "wav", 25, 1024),
    "mert-95m": (AutoModel, "MERT-v1-95M", 24000, "mert", 13, 768),
    "clap-music": (ClapModel, "larger_clap_music", 48000, "clap", 1, 512),
}


class Windows(Dataset):
    def __init__(self, paths, sr, regime):
        self.paths, self.sr, self.regime = paths, sr, regime

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_window(self.paths[i], self.sr, self.regime)


@torch.no_grad()
def embed(model, kind, xs, sr, fe):
    if kind == "wav":
        x = torch.from_numpy(np.stack(xs)).to(DEV)
        x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-7)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            hs = model(x, output_hidden_states=True).hidden_states
        return torch.stack([h.float().mean(dim=1) for h in hs], dim=1)
    if kind == "mert":
        inp = fe(list(xs), sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            hs = model(inp["input_values"].to(DEV), output_hidden_states=True).hidden_states
        return torch.stack([h.float().mean(dim=1) for h in hs], dim=1)
    inp = fe(list(xs), sampling_rate=sr, return_tensors="pt")
    feats = model.get_audio_features(input_features=inp["input_features"].to(DEV))
    feats = getattr(feats, "pooler_output", feats)
    return feats.float().unsqueeze(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=SPEC)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--list", help="CSV with id and canon_path to embed instead of the analysis sample")
    ap.add_argument("--name", help="output name instead of <model>_<regime>")
    a = ap.parse_args()
    loader_cls, folder, sr, kind, layers, dim = SPEC[a.model]
    tag = a.name or f"{a.model}_{a.regime.replace('+', '_')}"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.list:
        d = pd.read_csv(a.list, usecols=["id", "canon_path"])
    else:
        m = pd.read_csv(CANON / "manifest_local.csv", usecols=["id", "canon_path"], low_memory=False)
        sp = pd.read_csv(CANON / "splits.csv")
        d = m.merge(sp[sp.in_sample][["id"]], on="id").sort_values("id").reset_index(drop=True)
    model = loader_cls.from_pretrained(MODELS / folder, **({"trust_remote_code": True} if kind == "mert" else {}))
    model = model.to(DEV).eval()
    fe = None
    if kind == "mert":
        fe = AutoFeatureExtractor.from_pretrained(MODELS / folder, trust_remote_code=True)
    if kind == "clap":
        fe = ClapFeatureExtractor.from_pretrained(MODELS / folder)
    dl = DataLoader(Windows(d.canon_path.tolist(), sr, a.regime), batch_size=a.bs, num_workers=a.workers, collate_fn=list)
    arr = np.lib.format.open_memmap(OUT / f"{tag}.npy", mode="w+", dtype=np.float16, shape=(len(d), layers, dim))
    i = 0
    for xs in dl:
        arr[i:i + len(xs)] = embed(model, kind, xs, sr, fe).cpu().numpy().astype(np.float16)
        i += len(xs)
    arr.flush()
    d[["id"]].to_csv(OUT / f"{tag}_index.csv", index=False)
    print(f"{tag}: {i} windows", flush=True)


if __name__ == "__main__":
    main()
