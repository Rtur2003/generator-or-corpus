"""Where does the codec effect on the false-positive rate come from? (exploratory)

1. The pooled detectors (R1+lp7) are refitted with fewer generated training clips: without the MusicGen generators, which decode
   EnCodec tokens; also without SongGen, which decodes X-Codec tokens; and with one fake source at a time. Each detector gets its
   own threshold at 5% FPR on the clean calibration human clips and is scored on the human test probes.
2. TPR and logit shift of the generated test probes per generator family, clean against EnCodec at 1.5 kbit/s.
Intervals: replicates of an_e12.boot_weights.
Output: e12_mech.csv, e12_mech_gen.csv.
Usage: python an_e12_mech.py
"""
import joblib
import numpy as np
import pandas as pd

from an_common import FAKES, OUT, REALS, head, inputs, open_test, sample
from an_e12 import SSL_SYS, boot_weights, e12_inputs, rate, threshold

CONDS = ["clean", "encodec_24", "encodec_6", "encodec_1.5", "dac44_q2", "mp3_64"]


def is_musicgen(g):
    return g.str.contains("musicgen", case=False, na=False)


def family(g):
    g = g.str.lower()
    out = np.where(g.str.contains("musicgen"), "MusicGen (EnCodec tokens)",
          np.where(g.str.contains("audioldm|musicldm|stable|mustango|riffusion"), "Latent diffusion", "Other or undisclosed"))
    return pd.Series(out, index=g.index)


def scores(h, system, ids, cond):
    if cond == "clean":
        return h.decision_function(inputs(system, "r1_lp7", ids))
    return h.decision_function(e12_inputs(system, "r1_lp7", [f"{cond}:{i}" for i in ids]))


def main():
    open_test("an_e12_mech.py")
    p = pd.read_csv(OUT / "e12_probes.csv")
    th = p[p.role == "test_human"].reset_index(drop=True)
    tf = p[p.role == "test_fake"].reset_index(drop=True)
    Wh = boot_weights(th)
    d = sample()
    train = (d.partition == "train").to_numpy()
    cal = ((d.partition == "calibration") & d.source.isin(REALS)).to_numpy()
    reals = d.source.isin(REALS).to_numpy()
    variants = {"all sources": d.source.isin(FAKES).to_numpy(),
                "without MusicGen": (d.source.isin(FAKES) & ~is_musicgen(d.generator)).to_numpy(),
                "without MusicGen, SongGen": (d.source.isin(FAKES) & ~is_musicgen(d.generator)
                                              & ~d.generator.str.contains("songgen", case=False, na=False)).to_numpy()}
    variants.update({f"{f} only": (d.source == f).to_numpy() for f in FAKES})
    rows, gen_rows = [], []
    for system in SSL_SYS:
        x = inputs(system, "r1_lp7", d.id)
        y = d.y.to_numpy()
        for name, fake_mask in variants.items():
            m = train & (fake_mask | reals)
            if name == "all sources":
                h = joblib.load(OUT / "models" / f"{system}_r1_lp7_pooled.joblib")
                t = threshold(system, "r1_lp7")
            else:
                h = head(system).fit(x[m], y[m])
                t = np.quantile(h.decision_function(x[cal]), 0.95)
            n_fake = int((m & (y == 1)).sum())
            tpr_clean = float((scores(h, system, tf.id, "clean") > t).mean())
            for cond in CONDS:
                hit = (scores(h, system, th.id, cond) > t).astype(np.float32)
                fb = rate(hit, Wh)
                rows.append(dict(system=system, variant=name, n_train_fake=n_fake, condition=cond, fpr=hit.mean(),
                                 fpr_lo=np.quantile(fb, .025), fpr_hi=np.quantile(fb, .975), tpr_clean=tpr_clean))
            if name == "all sources":
                fam = family(tf.generator)
                s_clean, s_enc = scores(h, system, tf.id, "clean"), scores(h, system, tf.id, "encodec_1.5")
                for f in sorted(fam.unique()):
                    k = (fam == f).to_numpy()
                    gen_rows.append(dict(system=system, family=f, n=int(k.sum()), tpr_clean=float((s_clean[k] > t).mean()),
                                         tpr_enc15=float((s_enc[k] > t).mean()),
                                         logit_shift=float(np.mean(s_enc[k] - s_clean[k]))))
            print(system, name, "done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "e12_mech.csv", index=False)
    pd.DataFrame(gen_rows).to_csv(OUT / "e12_mech_gen.csv", index=False)
    r = pd.DataFrame(rows)
    print(r.pivot_table(index="variant", columns="condition", values="fpr").round(3).to_string())
    print(pd.DataFrame(gen_rows).groupby("family")[["tpr_clean", "tpr_enc15", "logit_shift"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
