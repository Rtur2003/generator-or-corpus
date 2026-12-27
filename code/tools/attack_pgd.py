"""White-box attack on the pooled detectors S5, S6 and S8 (exploratory).

For each generated test probe, projected gradient descent searches a perturbation of the R1+lp7 window that lowers the logit of
one detector. The perturbation is low-passed at 6.8 kHz, inside the band that R1+lp7 keeps, and its L2 norm is held at a fixed
signal-to-noise ratio. A control adds low-passed Gaussian noise at the same ratio. Every window is written as a float WAV, so
each system scores it through its own front end, which applies R1+lp7 again. S9 is not attacked, because its mel front end is
not differentiable here.
Output: adv_<set>.csv (id, canon_path), adv_log_<set>.csv (logit before and after the attack).
Usage: python attack_pgd.py [--snr 40 30] [--steps 40] [--systems S5 S6 S8] [--check]
       --check compares the logits of this differentiable path with those of the stored features
"""
import argparse

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import AutoModel, Wav2Vec2Model

from an_common import OUT, inputs, layers
from an_e12 import threshold
from canon_io import STORE_SR, load_window
from paths import DATA, MODELS

ADV = DATA / "adv"
DEV = "cuda"
SPEC = {"S5": (Wav2Vec2Model, "wav2vec2-base", 16000, "wav"),
        "S6": (Wav2Vec2Model, "wav2vec2-xls-r-300m", 16000, "wav"),
        "S8": (AutoModel, "MERT-v1-95M", 24000, "mert")}
LP_HZ = 6800
SEED = 20261216


class Stop(Exception):
    pass


class Detector(torch.nn.Module):
    """Pooled head on one hidden layer, as an_grid.py fits it: mean-pooled layer, standardization, logistic regression."""

    def __init__(self, system):
        super().__init__()
        loader, folder, self.sr, self.kind = SPEC[system]
        kw = {"trust_remote_code": True} if self.kind == "mert" else {}
        self.model = loader.from_pretrained(MODELS / folder, **kw).to(DEV).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        layer = layers()[system]
        self.model.encoder.layers[layer - 1].register_forward_hook(self._grab)
        h = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
        sc, lr = h.named_steps["standardscaler"], h.named_steps["logisticregression"]
        self.mu = torch.tensor(sc.mean_, dtype=torch.float32, device=DEV)
        self.sd = torch.tensor(sc.scale_, dtype=torch.float32, device=DEV)
        self.w = torch.tensor(lr.coef_[0], dtype=torch.float32, device=DEV)
        self.b = float(lr.intercept_[0])

    def _grab(self, module, args, output):
        self.hidden = output[0] if isinstance(output, tuple) else output
        raise Stop

    def embed(self, x):
        """x: [batch, samples] at the model rate."""
        if self.kind == "wav":
            x = (x - x.mean(dim=1, keepdim=True)) / (x.std(dim=1, keepdim=True) + 1e-7)
        else:
            x = (x - x.mean(dim=1, keepdim=True)) / torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-7)
        with torch.autocast(DEV, dtype=torch.float16):
            try:
                self.model(x)
            except Stop:
                pass
        return self.hidden.float().mean(dim=1)

    def logit(self, x44):
        x = AF.resample(x44, STORE_SR, self.sr)
        return ((self.embed(x) - self.mu) / self.sd) @ self.w + self.b


def lowpass(d):
    f = torch.fft.rfft(d, dim=1)
    f[:, int(LP_HZ * d.shape[1] / STORE_SR) + 1:] = 0
    return torch.fft.irfft(f, n=d.shape[1], dim=1)


def project(d, eps):
    n = d.norm(dim=1, keepdim=True)
    return d * torch.clamp(eps / (n + 1e-12), max=1.0)


def pgd(det, x, eps, steps):
    d = torch.zeros_like(x, requires_grad=True)
    alpha = 2.5 * eps / steps
    for _ in range(steps):
        loss = det.logit(torch.clamp(x + d, -1, 1)).sum()
        (g,) = torch.autograd.grad(loss, d)
        with torch.no_grad():
            g = lowpass(g)
            d -= alpha * g / (g.norm(dim=1, keepdim=True) + 1e-12)
            d.copy_(project(lowpass(d), eps))
    return d.detach()


def check(probes):
    """Compare the logits of this differentiable path with the stored features scored by the fitted heads."""
    for system in SPEC:
        det = Detector(system)
        h = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
        ref = h.decision_function(inputs(system, "r1_lp7", probes.id[:16]))
        x = torch.from_numpy(np.stack([load_window(p, STORE_SR, "r1+lp7") for p in probes.canon_path[:16]])).to(DEV)
        with torch.no_grad():
            got = det.logit(x).cpu().numpy()
        print(system, "max |logit diff|", float(np.abs(got - ref).max()), "corr", float(np.corrcoef(got, ref)[0, 1]),
              flush=True)
        del det
        torch.cuda.empty_cache()


def save_set(name, ids, windows):
    """Write the windows of one attack set and the list that the extractors read."""
    out = ADV / name
    out.mkdir(parents=True, exist_ok=True)
    paths = [str(out / f"{pid}.wav") for pid in ids]
    for path, x in zip(paths, windows):
        sf.write(path, x, STORE_SR, subtype="FLOAT")
    pd.DataFrame(dict(id=ids, canon_path=paths)).to_csv(OUT / f"adv_{name}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, nargs="+", default=[40.0, 30.0])
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--systems", nargs="+", default=list(SPEC))
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    p = pd.read_csv(OUT / "e12_probes.csv")
    probes = p[p.role == "test_fake"].reset_index(drop=True)
    if a.check:
        check(probes)
        return
    clean = np.stack([load_window(c, STORE_SR, "r1+lp7") for c in probes.canon_path])
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    for snr in a.snr:
        x = torch.from_numpy(clean)
        eps = x.norm(dim=1, keepdim=True) * 10 ** (-snr / 20)
        n = lowpass(torch.randn(x.shape, generator=gen))
        xa = torch.clamp(x + n * eps / n.norm(dim=1, keepdim=True), -1, 1).numpy()
        save_set(f"noise_snr{snr:g}", probes.id, xa)
    for system in a.systems:
        det, t = Detector(system), threshold(system, "r1_lp7")
        for snr in a.snr:
            name = f"{system}_snr{snr:g}"
            windows, before, after = [], [], []
            for s in range(0, len(probes), a.bs):
                x = torch.from_numpy(clean[s:s + a.bs]).to(DEV)
                eps = x.norm(dim=1, keepdim=True) * 10 ** (-snr / 20)
                xa = torch.clamp(x + pgd(det, x, eps, a.steps), -1, 1)
                with torch.no_grad():
                    before.append(det.logit(x).cpu().numpy())
                    after.append(det.logit(xa).cpu().numpy())
                windows.append(xa.cpu().numpy())
                del x, xa
                torch.cuda.empty_cache()  # the cached blocks would otherwise outgrow a 4-GB card
            save_set(name, probes.id, np.concatenate(windows))
            lg = pd.DataFrame(dict(set=name, system=system, snr=snr, id=probes.id, logit_before=np.concatenate(before),
                                   logit_after=np.concatenate(after), threshold=t))
            lg.to_csv(OUT / f"adv_log_{name}.csv", index=False)
            print(name, "white-box TPR before", round(float((lg.logit_before > t).mean()), 3),
                  "after", round(float((lg.logit_after > t).mean()), 3), flush=True)
        del det
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
