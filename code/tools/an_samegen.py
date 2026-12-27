"""Same generator in another dataset (exploratory).

For every training pair (F_i, R_j) and every other fake source F_k, three AUROCs against the test human clips of R_j:
  in    F_i clips whose generator also occurs in F_k
  same  F_k clips whose generator also occurs in F_i
  new   F_k clips whose generator family does not occur in F_i
Tier "exact" matches model and version. Tier "family" also accepts the same product line with an uncertain version. Under
"exact", clips that match only by family are in neither "same" nor "new".
Point values and intervals as in an_metrics.py, with the same replicates. Summary means are over comparisons.
Output: samegen_cells.csv, samegen_summary.csv.
Usage: python an_samegen.py
"""
import numpy as np
import pandas as pd

from an_common import FAKES, OUT, PAIRS, REALS, open_test
from an_metrics import B, point, wauc

RUNS = [("S0", "r0")] + [(s, r) for s in ["S1", "S5", "S6", "S8", "S9"] for r in ("r1_lp7", "r0")]
TIERS = ["exact", "family"]
KINDS = ["in", "same", "new"]
CAP = 500

# (source, generator label in eval_meta.csv): (family, exact name or None)
GEN = {
    ("sonics", "chirp-v2-xxl-alpha"): ("suno", None),
    ("sonics", "chirp-v3"): ("suno", "Suno v3"),
    ("sonics", "chirp-v3.5"): ("suno", "Suno v3.5"),
    ("sonics", "udio-120s"): ("udio", None),
    ("sonics", "udio-30s"): ("udio", None),
    ("aime", "AudioLDM 2 Large"): ("audioldm", None),
    ("aime", "AudioLDM 2 Music"): ("audioldm", None),
    ("aime", "MusicGen Large"): ("musicgen", None),
    ("aime", "MusicGen Medium"): ("musicgen", "MusicGen Medium"),
    ("aime", "MusicGen Small"): ("musicgen", None),
    ("aime", "Mustango"): ("mustango", "Mustango"),
    ("aime", "Riffusion"): (None, None),
    ("aime", "Stable Audio v1"): ("stableaudio", None),
    ("aime", "Stable Audio v2"): ("stableaudio", None),
    ("aime", "Suno v3"): ("suno", "Suno v3"),
    ("aime", "Suno v3.5"): ("suno", "Suno v3.5"),
    ("aime", "Udio"): ("udio", None),
    ("fakemusiccaps", "MusicGen_medium"): ("musicgen", "MusicGen Medium"),
    ("fakemusiccaps", "audioldm2"): ("audioldm", None),
    ("fakemusiccaps", "musicldm"): (None, None),
    ("fakemusiccaps", "mustango"): ("mustango", "Mustango"),
    ("fakemusiccaps", "stable_audio_open"): ("stableaudio", None),
    ("echoes", "acestep"): (None, None),
    ("echoes", "audioldm"): ("audioldm", None),
    ("echoes", "brev"): (None, None),
    ("echoes", "diffrhythm"): (None, None),
    ("echoes", "elevenlabs"): (None, None),
    ("echoes", "mubert"): (None, None),
    ("echoes", "musicgen"): ("musicgen", None),
    ("echoes", "producer"): (None, None),
    ("echoes", "songgen"): (None, None),
    ("echoes", "stableaudio"): ("stableaudio", None),
    ("echoes", "suno"): ("suno", None),
    ("echoes", "udio"): ("udio", None),
}


def counterpart(a, b, tier):
    (fa, ea), (fb, eb) = GEN[a], GEN[b]
    if ea is not None and ea == eb:
        return True
    return tier == "family" and fa is not None and fa == fb


def matched(labs_a, labs_b, tier):
    return {a for a in labs_a if any(counterpart(a, b, tier) for b in labs_b)}


def main():
    open_test("an_samegen.py")
    meta = pd.read_csv(OUT / "eval_meta.csv")
    test = meta[meta.partition == "test"].reset_index()
    key = list(zip(test.source, test.generator))
    fake = test.y.to_numpy() == 1
    unmapped = {k for k, f in zip(key, fake) if f and k[0] in FAKES} - set(GEN)
    assert not unmapped, f"fake labels without a mapping: {sorted(unmapped)}"
    W = np.load(OUT / "boot_weights.npy")
    assert W.shape[1] == len(test)
    fakes = {s: np.flatnonzero((test.source == s).to_numpy() & fake) for s in FAKES}
    reals = {s: np.flatnonzero((test.source == s).to_numpy() & ~fake) for s in REALS}

    def labels(pos):
        return {key[p] for p in pos}

    def pick(pos, labs):
        return np.array([p for p in pos if key[p] in labs], dtype=int)

    def split(fi, fk, tier):
        li, lk = labels(fakes[fi]), labels(fakes[fk])
        fam_k = matched(lk, li, "family")
        return {
            "in": pick(fakes[fi], matched(li, lk, tier)),
            "same": pick(fakes[fk], matched(lk, li, tier)),
            "new": np.array([p for p in fakes[fk] if key[p] not in fam_k], dtype=int),
        }

    rows, boots = [], {}
    for system, regime in RUNS:
        z = np.load(OUT / f"scores_{system}_{regime}.npz", allow_pickle=True)
        assert (z["ids"] == meta.id.to_numpy()).all()
        names = list(z["pairs"])
        for tier in TIERS:
            for fi, rj in PAIRS:
                st = z["scores"][names.index(f"{fi}|{rj}")][test["index"].to_numpy()]
                rp = reals[rj]
                for fk in FAKES:
                    if fk == fi:
                        continue
                    sp = split(fi, fk, tier)
                    row = dict(system=system, regime=regime, tier=tier, train=f"{fi}|{rj}", other_fake=fk,
                               real=rj, n_reals=len(rp))
                    for kind in KINDS:
                        pos = sp[kind]
                        row[f"n_{kind}"] = len(pos)
                        if len(pos) == 0 or len(rp) == 0:
                            row[f"{kind}_auroc"] = np.nan
                            row[f"{kind}_ci_lo"] = np.nan
                            row[f"{kind}_ci_hi"] = np.nan
                            continue
                        row[f"{kind}_draw_n"] = min(CAP, len(pos), len(rp))
                        m = point(st[pos], st[rp])[0]
                        bo = wauc(st[pos], st[rp], W[:, pos], W[:, rp])
                        row[f"{kind}_auroc"] = m
                        row[f"{kind}_ci_lo"] = np.quantile(bo, 0.025)
                        row[f"{kind}_ci_hi"] = np.quantile(bo, 0.975)
                        boots[(system, regime, tier, row["train"], fk, kind)] = bo
                    rows.append(row)
        print(f"{system} {regime} done", flush=True)

    cells = pd.DataFrame(rows)
    cells.to_csv(OUT / "samegen_cells.csv", index=False)

    summ = []
    for system, regime in RUNS:
        for tier in TIERS:
            c = cells[(cells.system == system) & (cells.regime == regime) & (cells.tier == tier)]
            for kind in KINDS:
                vals = c[f"{kind}_auroc"].dropna()
                if vals.empty:
                    continue
                bo = np.nanmean(np.stack([v for k, v in boots.items()
                                          if k[:3] == (system, regime, tier) and k[5] == kind]), axis=0)
                summ.append(dict(system=system, regime=regime, tier=tier, kind=kind, n_comparisons=len(vals),
                                 n_fakes_min=int(c[f"n_{kind}"][c[f"{kind}_auroc"].notna()].min()),
                                 n_fakes_max=int(c[f"n_{kind}"][c[f"{kind}_auroc"].notna()].max()),
                                 mean_auroc=vals.mean(), ci_lo=np.quantile(bo, 0.025), ci_hi=np.quantile(bo, 0.975),
                                 boot_replicates=B))
    for system, regime in RUNS:
        for tier in TIERS:
            c = cells[(cells.system == system) & (cells.regime == regime) & (cells.tier == tier)]
            for a, b in [("in", "same"), ("same", "new")]:
                both = c[c[f"{a}_auroc"].notna() & c[f"{b}_auroc"].notna()]
                if both.empty:
                    continue
                keys = [(r.train, r.other_fake) for r in both.itertuples()]
                diff = np.stack([boots[(system, regime, tier, t, f, a)] - boots[(system, regime, tier, t, f, b)]
                                 for t, f in keys])
                bo = np.nanmean(diff, axis=0)
                summ.append(dict(system=system, regime=regime, tier=tier, kind=f"{a}_minus_{b}", n_comparisons=len(keys),
                                 n_fakes_min=int(both[f"n_{a}"].min()), n_fakes_max=int(both[f"n_{a}"].max()),
                                 mean_auroc=(both[f"{a}_auroc"] - both[f"{b}_auroc"]).mean(),
                                 ci_lo=np.quantile(bo, 0.025), ci_hi=np.quantile(bo, 0.975), boot_replicates=B))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "samegen_summary.csv", index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
