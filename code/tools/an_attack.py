"""TPR of the generated test probes after the attacks of attack_pgd.py (exploratory).

For every attack set and every detector: TPR at the clean threshold of the pooled detector (5% FPR on the clean calibration
human clips), next to the TPR on the clean probes, and the paired difference to the noise control at the same signal-to-noise
ratio. Intervals: replicates of an_e12.boot_weights over the probes.
Output: attack.csv, attack_vs_noise.csv.
Usage: python an_attack.py
"""
import joblib
import numpy as np
import pandas as pd

from an_common import AURIS_DROP, FEAT, OUT, REALS, SSL, inputs, layers, open_test
from an_e12 import boot_weights, rate, threshold
from extract_spectttra import VARIANTS


def stt_threshold():
    meta = pd.read_csv(OUT / "eval_meta.csv")
    s = pd.DataFrame(np.load(FEAT / "eval_spectttra_r1_lp7.npy"), columns=VARIANTS,
                     index=pd.read_csv(FEAT / "eval_spectttra_r1_lp7_index.csv").id).loc[meta.id].reset_index(drop=True)
    cal = ((meta.partition == "calibration") & meta.source.isin(REALS)).to_numpy()
    return {v: np.quantile(s[v][cal], 0.95) for v in VARIANTS}, s.set_index(meta.id)


def main():
    open_test("an_attack.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    W = boot_weights(tf)
    sets = sorted(f.stem[4:] for f in OUT.glob("adv_*_snr*.csv") if not f.stem.startswith("adv_log_"))
    tt, stt_clean = stt_threshold()
    rows, hits = [], {}

    def add(set_, scorer, s, t):
        hit = hits[(set_, scorer)] = (s > t).astype(np.float32)
        b = rate(hit, W)
        rows.append(dict(set=set_, scorer=scorer, tpr=float(hit.mean()), lo=float(np.quantile(b, .025)),
                         hi=float(np.quantile(b, .975))))

    heads = {s: joblib.load(OUT / "models" / f"{s}_r1_lp7_pooled.joblib") for s in ["S1", "S5", "S6", "S8", "S9"]}
    ths = {s: threshold(s, "r1_lp7") for s in heads}
    for s in heads:
        add("clean", s, heads[s].decision_function(inputs(s, "r1_lp7", tf.id)), ths[s])
    for v in VARIANTS:
        add("clean", f"STT-{v}", stt_clean.loc[tf.id, v].to_numpy(), tt[v])
    for set_ in sets:
        ids = pd.read_csv(OUT / f"adv_{set_}.csv").id
        assert ids.tolist() == tf.id.tolist()
        for s in ["S5", "S6", "S8", "S9"]:
            e = np.load(FEAT / f"advemb_{SSL[s]}_{set_}.npy", mmap_mode="r")
            x = np.asarray(e[:, 0 if s == "S9" else layers()[s], :], dtype=np.float32)
            add(set_, s, heads[s].decision_function(x), ths[s])
        z = np.load(FEAT / f"advstt_{set_}.npy")
        for j, v in enumerate(VARIANTS):
            add(set_, f"STT-{v}", z[:, j], tt[v])
        a = pd.read_csv(FEAT / f"advauris_{set_}.csv").drop_duplicates("id").set_index("id")
        a = a[[c for c in a.columns if c not in AURIS_DROP]].reindex(tf.id).to_numpy(np.float32)
        add(set_, "S1", heads["S1"].decision_function(a), ths["S1"])
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "attack.csv", index=False)
    diff = []
    for (set_, scorer), hit in hits.items():
        target, _, snr = set_.partition("_snr")
        if target in ("clean", "noise"):
            continue
        d = hit - hits[(f"noise_snr{snr}", scorer)]
        b = rate(d, W)
        diff.append(dict(target=target, snr=int(snr), scorer=scorer, diff=float(d.mean()), lo=float(np.quantile(b, .025)),
                         hi=float(np.quantile(b, .975))))
    q = pd.DataFrame(diff)
    q.to_csv(OUT / "attack_vs_noise.csv", index=False)
    print(q[~q.scorer.isin(["S5", "S6", "S8"])].round(3).to_string())
    print(r.pivot_table(index="set", columns="scorer", values="tpr").round(3).to_string())


if __name__ == "__main__":
    main()
