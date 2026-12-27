"""LaTeX tables and result macros of the paper, generated from the result files.

Output: manuscript/tables/<name>.tex, manuscript/numbers.tex.
Usage: python an_tables.py census grid e12 e12auris ladder supp supp_conditions supp_mech_calib attack numbers
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths import AUDIT, RESULTS

RES = RESULTS
TAB = Path(__file__).resolve().parent.parent / "manuscript" / "tables"
NAMES = {"sonics": "SONICS", "fakemusiccaps": "FakeMusicCaps", "echoes": "Echoes", "aime": "AIME", "music8k": "MUSIC8K",
         "fma": "FMA", "jamendo": "MTG-Jamendo", "song_describer": "Song Describer", "musicnet": "MusicNet",
         "aime_real": "AIME (human)", "echoes_ref": "Echoes ref.", "aime_human": "AIME (human)"}
ORDER = ["sonics", "fakemusiccaps", "echoes", "aime", "music8k", "fma", "jamendo", "song_describer", "musicnet",
         "aime_human", "echoes_ref"]
# The registration numbers the systems S0, S1, S5, S6, S8, S9 and calls the headline regime R1+lp7; readers get
# consecutive labels (S0-S5, R1). The mapping is stated in Section III of the supplement.
READER = [(r"\bS5\b", "S@2"), (r"\bS6\b", "S@3"), (r"\bS8\b", "S@4"), (r"\bS9\b", "S@5"), (r"S@", "S"),
          (r"R1\+lp7", "R1"), (r"generator-shift", "fake-source-shift"), (r"Generator shift", "Fake-source shift"),
          (r"generator shift", "fake-source shift"), (r"clean calibration reals", "clean human calibration clips"),
          (r"calibration reals", "human calibration clips"), (r"training reals", "human training clips"),
          (r"fake test probes", "generated test probes"), (r"fake probes", "generated probes")]


def reader_names(tex):
    for a, b in READER:
        tex = re.sub(a, b, tex)
    return tex


def wtab(name, tex):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(reader_names(tex), encoding="utf-8", newline="\n")
    print(name)


def khz(a, b):
    a, b = a / 1000, b / 1000
    return f"{a:.1f}" if abs(a - b) < 0.05 else f"{a:.1f}--{b:.1f}"


def census():
    c = pd.read_csv(AUDIT / "e0_census.csv")
    c["key"] = np.where((c.source == "aime") & (c.label != "ai"), "aime_human", c.source)
    s = pd.read_csv(AUDIT / "splits_summary.csv", header=[0, 1], index_col=[0, 1])
    rows = []
    for key in ORDER:
        g = c[c.key == key]
        src, lab = ("aime", "human") if key == "aime_human" else ("aime", "ai") if key == "aime" else (key, None)
        srow = s.loc[[i for i in s.index if i[0] == src and (lab is None or i[1] == lab)]].sum()
        fmt = "/".join(sorted(set(g.format)))
        sr = sorted(set((pd.to_numeric(g.sr_hz.astype(str).str.split("/").explode(), errors="coerce").dropna() / 1000).round(2)))
        srs = f"{sr[0]:g}" if len(sr) == 1 else f"{sr[0]:g}--{sr[-1]:g}"
        rows.append(f"{NAMES[key]} & {'AI' if (g.label == 'ai').all() else 'human'} & {g.generator.nunique() if (g.label == 'ai').all() else '--'}"
                    f" & {int(g.files.sum()):,} & {fmt} & {srs} & {khz(g.bw60_median_hz.min(), g.bw60_median_hz.max())}"
                    f" & {int(srow[('sample', 'train')]):,}/{int(srow[('sample', 'calibration')]):,}/{int(srow[('sample', 'test')]):,} \\\\")
    body = "\n".join(rows)
    tex = rf"""\begin{{table*}}[!t]
\caption{{Sources, Formats and Analysis Sample}}\label{{tab:census}}
\centering
\begin{{tabular}}{{llrrllll}}
\toprule
Source & Class & Gen. & Files & Format & Rate (kHz) & BW (kHz) & Train/Cal./Test \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Files: files in the manifest (exclusions in the supplement, Section~II). Gen.: number of
generators. BW: median 60-dB bandwidth of the stored window, as a range over generators. Train/Cal./Test: windows of
the analysis sample. The same rule splits MUSIC8K, Song Describer, MusicNet, AIME (human) and the Echoes references,
but these sets never train or calibrate a detector.}}
\end{{table*}}
"""
    wtab("census.tex", tex)


SYS = {"S0": "S0 nuisance", "S1": "S1 AURIS-47", "S5": "S5 wav2vec 2.0", "S6": "S6 XLS-R", "S8": "S8 MERT", "S9": "S9 CLAP"}


def grid():
    c = pd.read_csv(RES / "cells.csv")
    m = c.groupby(["system", "regime", "shift"]).auroc.mean().unstack()[["in", "gen", "real", "joint"]]
    share = (m["in"] - m["gen"]) / (m["in"] - m["joint"])
    lines = []
    for (s, r), v in m.iterrows():
        reg = "R0" if r == "r0" else "R1+lp7"
        lines.append(f"{SYS[s]} & {reg} & " + " & ".join(f"{x:.3f}" for x in v) + f" & {share[(s, r)]:.2f} \\\\")
        if s == "S0":
            z = pd.read_csv(RES / "s0_r1_cells.csv").groupby("shift").auroc.mean()[["in", "gen", "real", "joint"]]
            zs = (z["in"] - z["gen"]) / (z["in"] - z["joint"])
            lines.append(f"{SYS[s]} & R1+lp7$^\\dagger$ & " + " & ".join(f"{x:.3f}" for x in z) + f" & {zs:.2f} \\\\")
    tex = rf"""\begin{{table}}[!t]
\caption{{Mean AUROC by Shift Type}}\label{{tab:grid}}
\centering
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{llrrrrr}}
\toprule
System & Regime & In & FS & RC & Joint & Share \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\columnwidth}}{{\footnotesize Entries are means over 8 in-domain (In), 24 fake-source-shift (FS), 8
real-corpus-shift (RC) and 24 joint-shift cells, each the mean of 20 balanced draws. Share: fake-source-shift loss
over joint-shift loss, (In $-$ FS)/(In $-$ Joint). Under R0, S0 uses the 23 descriptors of the delivered file.
$^\dagger$Exploratory, added after opening the test partitions, with the 16 signal descriptors of S0 measured on the
R1 window (Section~V).}}
\end{{table}}
"""
    wtab("grid.tex", tex)


FOUR = ["S5", "S6", "S8", "S9"]
THREE = ["S5", "S6", "S8"]  # the self-supervised encoders; S9 (CLAP) is trained with text
WORD = {"S1": "One", "S5": "Five", "S6": "Six", "S8": "Eight", "S9": "Nine"}
PITCH_TEMPO = ["pitch_up1", "pitch_up2", "pitch_dn2", "stretch_0.9", "stretch_1.1"]
COND = {"clean": "Clean", "master": "Mastering chain", "lufs_m14": "$-14$ LUFS", "reverb": "Reverb",
        "pitch_up1": "Pitch $+1$ semitone", "pitch_up2": "Pitch $+2$ semitones", "pitch_dn2": "Pitch $-2$ semitones",
        "stretch_0.9": r"Tempo $\times$0.9", "stretch_1.1": r"Tempo $\times$1.1", "lp8k": "Low-pass 8 kHz",
        "lp16k": "Low-pass 16 kHz", "lofi": "Lo-fi", "bw12k": "Band limit 12 kHz", "mp3_32": "MP3 32", "mp3_64": "MP3 64",
        "mp3_128": "MP3 128", "aac_128": "AAC 128", "opus_64": "Opus 64", "encodec_1.5": "EnCodec 1.5",
        "encodec_3": "EnCodec 3", "encodec_6": "EnCodec 6", "encodec_24": "EnCodec 24", "dac44": "DAC 44.1 kHz",
        "dac44_q2": "DAC, 2 codebooks"}


def hn_gain():
    """FPR with hard negatives per held-out condition and system, and the mean reduction over the four systems."""
    hn = pd.read_csv(RES / "e13_remedy.csv").pivot(index="condition", columns="system", values="fpr_hn")
    c = pd.read_csv(RES / "e12_conditions.csv")
    base = c[c.regime == "r1_lp7"].pivot(index="condition", columns="system", values="fpr")
    return hn, (base.loc[hn.index, FOUR] - hn[FOUR]).mean(axis=1)


def e12():
    c = pd.read_csv(RES / "e12_conditions.csv")
    _, gain = hn_gain()
    p = pd.read_csv(RES / "e12_probes.csv")
    r1 = c[c.regime == "r1_lp7"].pivot(index="condition", columns="system", values="fpr")
    r0 = c[c.regime == "r0"].groupby("condition").fpr.mean()
    tpr = c[c.regime == "r1_lp7"].groupby("condition").tpr_fake.mean()
    lines = []
    for k in COND:
        if k in ("master", "mp3_32"):
            lines.append(r"\midrule")
        lines.append(f"{COND[k]} & " + " & ".join(f"{r1.loc[k, s]:.3f}" for s in FOUR) + f" & {r0[k]:.3f} & {tpr[k]:.3f} & " +
                     (f"{gain[k]:.3f}" if k in gain.index else "--") + " \\\\")
    tex = rf"""\begin{{table}}[!t]
\caption{{False-Positive Rate of Human Music after Processing}}\label{{tab:e12}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrrrrrrr@{{}}}}
\toprule
Condition & S5 & S6 & S8 & S9 & R0 & TPR & Gain \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\columnwidth}}{{\footnotesize Columns S5 (wav2vec 2.0), S6 (XLS-R), S8 (MERT) and S9 (CLAP) give the FPR of
the {(p.role == 'test_human').sum():,} human test probes under R1. The threshold is set at 5\% FPR on the clean human
calibration clips of FMA and MTG-Jamendo. R0: mean FPR of the four systems under R0. TPR: their mean TPR on the
{(p.role == 'test_fake').sum():,} generated test probes under R1. Gain: how much hard negatives lower the
mean FPR of the four systems under R1. We held out tools one at a time and codecs by family (Section~\ref{{sec:rq10}}). Codec rates in kbit/s.}}
\end{{table}}
"""
    wtab("e12.tex", tex)


def e12auris():
    """Supplement: AURIS-47 in the processing audit (exploratory) and the FPR with hard negatives."""
    a = pd.read_csv(RES / "e12_auris47_explore.csv")
    s1 = a[a.system == "S1"].set_index("condition")
    ssl = a[a.system.isin(FOUR)].groupby("condition").fpr.mean()
    hn, gain = hn_gain()
    f = lambda v: f"{v:.3f}".replace("-", "$-$")
    lines = []
    for k in COND:
        if k in ("master", "mp3_32", "encodec_1.5"):
            lines.append(r"\midrule")
        r = s1.loc[k]
        right = " & ".join([f(hn.loc[k, s]) for s in FOUR] + [f(gain[k])]) if k in hn.index else "-- & -- & -- & -- & --"
        lines.append(f"{COND[k]} & {f(r.fpr)} [{f(r.fpr_lo)}, {f(r.fpr_hi)}] & {f(r.d_clean)} [{f(r.d_lo)}, {f(r.d_hi)}] & "
                     f"{f(ssl[k])} & {right} \\\\")
    tex = rf"""\begin{{table}}[!htbp]
\caption{{FPR of Human Probes per Condition: AURIS-47 (Exploratory) and Detectors Trained with Hard Negatives (R1)}}\label{{tab:e12auris}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{AURIS-47 audit}} & \multicolumn{{5}}{{c}}{{Trained with hard negatives}} \\
\cmidrule(lr){{2-4}}\cmidrule(l){{5-9}}
Condition & S1 FPR & $-$Clean & FE & S5 & S6 & S8 & S9 & Gain \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Left: FPR on {int(s1.n.iloc[0])} human test probes of FMA and MTG-Jamendo at the clean
threshold of AURIS-47 (5\% FPR on the clean human calibration clips). $-$Clean: difference from the clean FPR. FE: mean FPR of
S5 to S9 on the same probes. 95\% intervals from 2,000 replicates that resample probes within source. Right: FPR on the
808 human test probes. We added the processed human training probes of all conditions not held out as extra
negatives and set the threshold again at 5\% FPR on the clean human calibration clips. Tools are held out one at a time,
codecs by family, lossy (MP3, AAC, Opus) or neural (EnCodec, DAC). Gain: FPR without hard negatives (Table~\TabAudit{{}}
of the paper) minus this FPR, mean of the four systems.
Codec rates in kbit/s.}}
\end{{table}}
"""
    wtab("e12_auris.tex", tex)


def ladder():
    r = pd.read_csv(RES / "review_ladder.csv")
    r = r[r.system.isin(FOUR)].groupby(["trained_upto", "test_version"]).tpr.mean().unstack()
    cols = ["v2", "v3", "v3.5", "v5", "v5.5"]
    lines = []
    for up in ["v2", "v3", "v3.5"]:
        seen = cols[:cols.index(up) + 1]
        cells = [(f"\\textit{{{r.loc[up, v]:.3f}}}" if v in seen else f"{r.loc[up, v]:.3f}") for v in cols]
        lines.append(f"$\\le$ {up} & " + " & ".join(cells) + " \\\\")
    tex = rf"""\begin{{table}}[!htbp]
\caption{{TPR Along the Suno Version Ladder (Exploratory, R1)}}\label{{tab:ladder}}
\centering
\footnotesize
\begin{{tabular}}{{lrrrrr}}
\toprule
Trained on & v2 & v3 & v3.5 & v5 & v5.5 \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Mean TPR of S5 to S9 under R1, at 5\% FPR on the clean human calibration clips.
Each row refits the heads on the SONICS Suno versions up to its label and the FMA and MTG-Jamendo human training
clips. Columns v2 to v3.5: SONICS test partitions. Columns v5 and v5.5: MUSIC8K, never trained on. Italic: versions
seen in training.}}
\end{{table}}
"""
    wtab("ladder.tex", tex)


GEN_NAME = {"acestep": "ACE-Step", "audioldm": "AudioLDM", "brev": "Brev", "diffrhythm": "DiffRhythm",
            "elevenlabs": "ElevenLabs", "mubert": "Mubert", "musicgen": "MusicGen", "producer": "Producer",
            "songgen": "SongGen", "stableaudio": "Stable Audio", "suno": "Suno", "udio": "Udio",
            "audioldm2": "AudioLDM 2", "musicldm": "MusicLDM", "mustango": "Mustango", "stable_audio_open": "Stable Audio Open",
            "stable audio open": "Stable Audio Open", "MusicGen_medium": "MusicGen Medium", "acestep1.5": "ACE-Step 1.5",
            "heartmula": "HeartMuLa", "minimax_2.6": "MiniMax 2.6", "mureka_v9": "Mureka v9", "suno_v5": "Suno v5",
            "suno_v5.5": "Suno v5.5", "chirp-v2-xxl-alpha": "Suno v2 (chirp-v2-xxl-alpha)", "chirp-v3": "Suno v3 (chirp-v3)",
            "chirp-v3.5": "Suno v3.5 (chirp-v3.5)", "udio-120s": "Udio (120 s)", "udio-30s": "Udio (30 s)"}

def supp():
    """Supplement tables: per-generator TPR (R1+lp7) and the unseen-set rates with intervals."""
    g = pd.read_csv(RES / "review_gens.csv")
    cols = ["S1", "S5", "S6", "S8", "S9"]
    pv = g.pivot_table(index=["source", "generator"], columns="system", values="tpr")
    # two halves side by side, sources as italic rows: AIME and Echoes on the left, the others on the right
    halves = [[], []]
    for src, part in pv.groupby(level="source"):
        half = halves[0 if src in ("aime", "echoes") else 1]
        half.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{NAMES.get(src, src)}}}}}")
        half += [f"{GEN_NAME.get(gen, gen.replace('_', ' '))} & " + " & ".join(f"{v[c]:.3f}" for c in cols)
                 for (_, gen), v in part.iterrows()]
    n = max(map(len, halves))
    left, right = (h + [" & " * 5] * (n - len(h)) for h in halves)
    lines = [f"{x} & {y} \\\\" for x, y in zip(left, right)]
    tex = rf"""\begin{{table*}}[!htbp]
\caption{{TPR per Held-Out Generator at the Source Threshold (R1+lp7)}}\label{{tab:supp-gens}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{lrrrrrlrrrrr}}
\toprule
Generator & S1 & S5 & S6 & S8 & S9 & Generator & S1 & S5 & S6 & S8 & S9 \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Mean TPR over the training pairs whose generated source is not the source of
the generator. Threshold at 5\% FPR on the human calibration clips of the pair (Section~VI-B of the paper).}}
\end{{table*}}
"""
    wtab("supp_gens.tex", tex)
    u = pd.read_csv(RES / "review_unseen.csv")
    st = pd.read_csv(RES / "spectttra_eval.csv")
    st = st[st.regime == "r1_lp7"]
    em = pd.read_csv(RES / "eval_meta.csv")
    em = em[(em.source == "sonics") & (em.partition == "test")]
    sp = pd.read_csv(RES / "sonics_official_split.csv").set_index("id").sonics_split
    seen = round(100 * em.id.map(sp).isin(["train", "valid"]).mean())
    order = ["fma", "jamendo", "song_describer", "musicnet", "aime_real", "echoes_ref", "sonics", "fakemusiccaps",
             "echoes", "aime"] + sorted(x for x in u.set.unique() if x.startswith("music8k:"))
    lines, last = [], None
    for key in order:
        r = u[u.set == key].set_index("system")
        kind = "FPR" if r.kind.iloc[0] == "human" else "TPR"
        group = "Human sets: FPR" if kind == "FPR" else "Generated sets: TPR"
        if key.startswith("music8k:"):
            group = "MUSIC8K, by generator: TPR"
        if group != last:
            lines.append(("\\midrule\n" if last else "") + rf"\multicolumn{{8}}{{l}}{{\emph{{{group}}}}} \\")
            last = group
        name = NAMES.get(key, GEN_NAME.get(key.split(":", 1)[-1], key.split(":", 1)[-1]))
        stt = st[st.set == key].rate
        stt = f"{stt.min():.3f}--{stt.max():.3f}" if len(stt) else "--"
        lines.append(f"{name} & {int(r.n.iloc[0]):,} & " +
                     " & ".join(f"{r.rate[c]:.3f} [{r.lo[c]:.3f}, {r.hi[c]:.3f}]" for c in cols) + f" & {stt} \\\\")
        if key == "echoes_ref":
            x = pd.read_csv(RES / "extra_corpora.csv")
            for ck, cn in [("rwc", "RWC"), ("rwc C", r"\quad classical"), ("rwc J", r"\quad jazz"), ("irmas", "IRMAS"),
                           ("musdb", "MUSDB18-HQ")]:
                g = x[x.corpus == ck].set_index("system")
                s = g[g.index.str.startswith("SpecTTTra-")].fpr
                lines.append(f"{cn} & {int(g.n.iloc[0])} & " +
                             " & ".join(f"{g.fpr[c]:.3f} [{g.fpr_lo[c]:.3f}, {g.fpr_hi[c]:.3f}]" for c in cols) +
                             f" & {s.min():.3f}--{s.max():.3f} \\\\")
    extra_note = (r" RWC intervals resample pieces, as some pieces have one file per movement (61 classical files of 50"
                  r" pieces). RWC (with its classical and jazz subsets), IRMAS and MUSDB18-HQ were obtained after the"
                  r" freeze (exploratory).")
    tex = rf"""\begin{{table*}}[!htbp]
\caption{{Rates per Set of the Pooled Detectors at the Clean Threshold, with 95\% Intervals (R1+lp7)}}\label{{tab:supp-unseen}}
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrlllllc}}
\toprule
Set & $n$ & S1 & S5 & S6 & S8 & S9 & SpecTTTra \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize No set is scored on training clips of this study. Grid sources are scored on
their test partition, and sets never used in training are scored on their calibration and test partitions together
(e.g., 82 + 164 windows for Song Describer, 446 + 1,250 for MUSIC8K). We did not use their training partitions,
because only calibration and test windows are scored. $n$ counts the scored windows. All systems take their
threshold at 5\% FPR on the clean human calibration clips of FMA and MTG-Jamendo, including the three published 5-s
SpecTTTra models (range). SpecTTTra was fitted on the official SONICS training and validation splits, which hold
{seen}\% of the SONICS clips here. Intervals resample lineage groups within the set 2,000 times.{extra_note}}}
\end{{table*}}
"""
    wtab("supp_unseen.tex", tex)
    mb = pd.read_csv(RES / "mixed_model_boot.csv")
    lg = mb[mb.block == "logit"].set_index(["system", "term"])
    au = mb[mb.block == "auroc"].set_index(["system", "term"])
    neg = lambda t: t.replace("-", "$-$")
    lines = []
    for sys_ in ["S1", "S5", "S6", "S8", "S9"]:
        cf = [neg(f"{lg.estimate[(sys_, k)]:.2f} [{lg.param_lo[(sys_, k)]:.2f}, {lg.param_hi[(sys_, k)]:.2f}]") for k in ["gen", "real", "gen:real"]]
        ls = [neg(f"{au.estimate[(sys_, k)]:.3f} [{au.cluster_lo[(sys_, k)]:.3f}, {au.cluster_hi[(sys_, k)]:.3f}]") for k in ["loss_gen", "loss_real"]]
        lines.append(f"{SYS[sys_]} & " + " & ".join(cf + ls) + " \\\\")
    tex = rf"""\begin{{table*}}[!htbp]
\caption{{Mixed Model on Logit Cell AUROC and Mean Loss on the AUROC Scale (R1+lp7)}}\label{{tab:supp-mixed}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llllll@{{}}}}
\toprule
& \multicolumn{{3}}{{l}}{{Logit coefficient}} & \multicolumn{{2}}{{l}}{{AUROC loss from in-domain}} \\
System & Fake-source shift & Real-corpus shift & Interaction & Fake-source shift & Real-corpus shift \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize In the logit model (statsmodels MixedLM), every training pair has a random
intercept, and the test pairs nested in it share a variance component. Its 95\% intervals come from 2,000 data sets
simulated from the fitted model (parametric bootstrap). They match the Wald intervals to within 0.05 on the logit
scale. Resampling lineage groups keeps the eight training and eight test pairs fixed and gives narrower intervals.
Coefficients are not comparable between systems, because the logit stretches differences near an AUROC of 1. MERT has
the largest fake-source coefficient but the smallest AUROC loss. The loss is the in-domain mean minus the mean over
cells of the shift type (95\% intervals, 2,000 lineage-group replicates).}}
\end{{table*}}
"""
    wtab("supp_mixed.tex", tex)
    sg = pd.read_csv(RES / "samegen_summary.csv").set_index(["system", "regime", "tier", "kind"])
    ci = lambda k: f"{sg.mean_auroc[k]:.3f} [{sg.ci_lo[k]:.3f}, {sg.ci_hi[k]:.3f}]".replace("-", "$-$")
    lines = []
    for tier, tname in [("family", "Family"), ("exact", "Exact")]:
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{tname} match}}}} \\")
        for sys_, reg in [("S0", "r0")] + [(s, "r1_lp7") for s in ["S1", "S5", "S6", "S8", "S9"]]:
            k = (sys_, reg, tier)
            lines.append(f"{SYS[sys_]} ({'R0' if reg == 'r0' else 'R1+lp7'}) & " + " & ".join(ci(k + (kd,)) for kd in ["in", "same", "new", "same_minus_new"]) + " \\\\")
    tex = rf"""\begin{{table*}}[!htbp]
\caption{{Mean AUROC on Generated Clips of a Shared Generator in Another Source, with 95\% Intervals}}\label{{tab:supp-samegen}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lllll@{{}}}}
\toprule
System & In-domain & Same generator & New generator & Same $-$ new \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Detectors trained on fake source $F_i$ are scored on another source $F_k$, split
into clips whose generator also occurs in $F_i$ (same) and clips whose generator family does not (new). In-domain:
test clips of $F_i$ whose generator occurs in $F_k$. Human clips: test partition of the training human corpus. Family
match: same product line (Suno, Udio, MusicGen, AudioLDM, Stable Audio, Mustango). Exact match: same model and
version, leaving out clips that share only the family. Riffusion (AIME) and Producer (Echoes, the same company's later
FUZZ~2.0) count as different families. Same $-$ new uses comparisons with both values and can differ from the column difference,
even in sign (S0, exact). Values average 20 class-balanced draws. Intervals: 2,000 lineage-group replicates.}}
\end{{table*}}
"""
    wtab("supp_samegen.tex", tex)


IMPL = {"clean": "Stored 30-s window, unprocessed",
        "master": "Compressor ($-18$ dB, ratio 4), gain $+6$ dB, limiter ($-1$ dB threshold)",
        "lufs_m14": "Gain to $-14$ LUFS (BS.1770), then the same pedalboard limiter",
        "reverb": "Reverb, room size 0.35, wet 0.2, dry 0.8",
        "pitch_up1": "Rubber Band pitch shift, duration kept",
        "stretch_0.9": "Rubber Band time stretch, center cut back to 30 s",
        "stretch_1.1": "Rubber Band time stretch, end zero-padded to 30 s",
        "lp8k": "5th-order Butterworth low-pass, one causal pass",
        "lofi": "1st-order low-pass 3.5 kHz, 8-bit crush, resampling to 11.025 kHz and back",
        "bw12k": "Resampling to 24 kHz and back (soxr)",
        "mp3_32": "LAME, constant bit rate (kbit/s)", "aac_128": "FFmpeg AAC encoder, 128 kbit/s",
        "opus_64": "libopus at 48 kHz, 64 kbit/s",
        "encodec_1.5": "24-kHz EnCodec, 2, 4, 8 and 32 codebooks",
        "dac44": "44.1-kHz DAC, all 9 codebooks (about 7.8 kbit/s)", "dac44_q2": "44.1-kHz DAC, 2 codebooks (about 1.7 kbit/s)",
        "lp4k": "Control: 5th-order Butterworth low-pass, one causal pass"}


def supp_conditions():
    """Supplement: implementation and bandwidth of every processing condition, and the low-pass control."""
    bw = pd.read_csv(RES / "e12_bandwidth.csv")
    bw = bw[bw.stage == "before_eq"].set_index("condition")
    lines = []
    joint = {"pitch_up1": ("Pitch $+1$, $+2$, $-2$ semitones", ["pitch_up1", "pitch_up2", "pitch_dn2"]),
             "lp8k": ("Low-pass 8, 16 kHz", ["lp8k", "lp16k"]), "mp3_32": ("MP3 32, 64, 128", ["mp3_32", "mp3_64", "mp3_128"]),
             "encodec_1.5": ("EnCodec 1.5, 3, 6, 24", ["encodec_1.5", "encodec_3", "encodec_6", "encodec_24"]),
             "lp4k": ("Low-pass 4, 6 kHz", ["lp4k", "lp6k"])}  # same implementation, one row
    later = {m for _, ms in joint.values() for m in ms[1:]}
    for k in [k for k in [*COND, "lp4k", "lp6k"] if k not in later]:
        name, members = joint.get(k, (COND.get(k), [k]))
        lines.append(f"{name} & {IMPL[k]} & " + ", ".join(f"{bw.median_hz[m] / 1000:.1f}" for m in members) + " \\\\")
    tex = rf"""\begin{{table}}[!htbp]
\caption{{Processing Conditions of the Audit}}\label{{tab:supp-conditions}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}llr@{{}}}}
\toprule
Condition & Implementation & Bandwidth (kHz) \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Each condition processes the stored 30-s window of a probe (mono, 44.1~kHz). R0
and R1 follow, so the 7-kHz low-pass of R1 acts on processed audio. Probes: one clip per lineage group of each test
source (seed 0), at most 300 per human corpus and 100 per fake source. Human clips: 808 (FMA 300, MTG-Jamendo 300,
AIME references 121, Song Describer 50, MusicNet 28, Echoes references 9). Generated clips: 441 (SONICS,
FakeMusicCaps, AIME and MUSIC8K 100 each, Echoes 41). Tools: pedalboard 0.9.26 (effects, Rubber Band), FFmpeg (MP3,
AAC, Opus) and the released 24-kHz EnCodec and 44.1-kHz DAC, run on 10-s chunks with 1~s of context. Audio is
resampled to the codec rate and back. Results that would clip are scaled to a 0.999 peak, so the mastering and
loudness limiter does not hold $-1$~dBFS. Bandwidth: median 60-dB bandwidth of the human probes before equalization,
where both control low-passes (6.6 and 8.9~kHz) stay below EnCodec (11.5~kHz). After R1, it is 5.6~kHz for lo-fi,
6.5~kHz for the 4-kHz low-pass and near 6.7~kHz otherwise.}}
\end{{table}}
"""
    wtab("supp_conditions.tex", tex)

    m = pd.read_csv(RES / "e12_matched_lowpass.csv").set_index(["system", "regime", "condition"])
    c = pd.read_csv(RES / "e12_conditions.csv").set_index(["system", "regime", "condition"])
    cols = FOUR
    rows = []
    for reg, rname in [("r1_lp7", "R1"), ("r0", "R0")]:
        for k, name in [("clean", "Clean"), ("lp4k", "Low-pass 4 kHz"), ("lp6k", "Low-pass 6 kHz"),
                        ("encodec_1.5", "EnCodec 1.5")]:
            src = m if k in ("lp4k", "lp6k") else c
            cells = [f"{src.fpr[(s, reg, k)]:.3f} [{src.fpr_lo[(s, reg, k)]:.3f}, {src.fpr_hi[(s, reg, k)]:.3f}]" for s in cols]
            rows.append(f"{rname} & {name} & " + " & ".join(cells) + " \\\\")
    tex = rf"""\begin{{table}}[!htbp]
\caption{{FPR of Human Probes After a Low-Pass Control, with 95\% Intervals}}\label{{tab:supp-lowpass}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llllll@{{}}}}
\toprule
Regime & Condition & {" & ".join(SYS[s] for s in cols)} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize FPR of the pooled detectors on the 808 human test probes, threshold at 5\% FPR on
clean human calibration clips. Intervals come from 2,000 replicates that resample probes within source. The control
low-passes remove more bandwidth than EnCodec at 1.5~kbit/s (Table~\TabSuppConditions{{}}). Exploratory, added after
opening the test partitions.}}
\end{{table}}
"""
    wtab("supp_lowpass.tex", tex)


def attack():
    a = pd.read_csv(RES / "attack.csv")
    order = [("clean", "None (clean)")] + [(f"noise_snr{s}", f"Noise, {s}~dB") for s in (40, 30)] + \
            [(f"{x}_snr{s}", f"PGD on {x}, {s}~dB") for x in ("S5", "S6", "S8") for s in (40, 30)]
    cols = ["S1", "S5", "S6", "S8", "S9"]
    lines = []
    for key, name in order:
        g = a[a.set == key].set_index("scorer")
        cells = []
        for c in cols:
            v = f"{g.tpr[c]:.3f}"
            cells.append((rf"\textbf{{{v}}}" if key.startswith(c + "_") else v) + f" [{g.lo[c]:.3f}, {g.hi[c]:.3f}]")
        stt = g[g.index.str.startswith("STT-")].tpr
        cells.append(f"{stt.min():.3f}--{stt.max():.3f}")
        lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
    tex = rf"""\begin{{table*}}[!htbp]
\caption{{TPR on the Generated Test Probes After the Attacks, with 95\% Intervals (R1+lp7)}}\label{{tab:supp-attack}}
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lllllll}}
\toprule
Attack & S1 & S5 & S6 & S8 & S9 & SpecTTTra \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize TPR of the pooled detectors, threshold at 5\% FPR on clean human calibration
clips. With R1 applied again, each system scores the attacked audio through its own front end. Bold: attacked system
(white box). Other cells of the projected gradient descent (PGD) rows: transfer. Noise: low-passed Gaussian noise at
the same signal-to-noise ratio. Intervals: 2,000 lineage-group replicates. SpecTTTra: range over the three published
5-s models.}}
\end{{table*}}
"""
    wtab("supp_attack.tex", tex)


def num(v, digits=3):
    return f"{v:.{digits}f}".replace("-", "$-$")


def span(name, v, digits=3):
    return {f"{name}Min": num(v.min(), digits), f"{name}Max": num(v.max(), digits)}


def with_ci(name, stat, lo, hi, digits=3):
    return {name: num(stat, digits), f"{name}Lo": num(lo, digits), f"{name}Hi": num(hi, digits)}


def table(name, *index):
    t = pd.read_csv(RES / f"{name}.csv")
    return t.set_index(list(index)).sort_index() if index else t


def numbers_grid():
    """Crossed grid: registered tests, cell means, held-out generators, policies, null task, models on the logit scale."""
    t = table("tests_grid", "test")
    mac = {}
    for k, name in [("H1", "HOne"), ("H4b", "HFourB")]:
        mac |= with_ci(name, t.stat[k], t.ci_lo[k], t.ci_hi[k])
    for k, name in [("H1", "PHOne"), ("H3", "PHThree"), ("H4a", "PHFourA"), ("H4b", "PHFourB")]:
        mac[name] = f"{t.p[k]:.4f}"
    mac["HOneNoOverlap"] = num(table("tests_grid_no_overlap", "test").stat["H1"])
    mac |= with_ci("HOneLogit", *table("h1_logit", "scale").loc["logit", ["stat", "ci_lo", "ci_hi"]], digits=2)

    m = table("cells").groupby(["system", "regime", "shift"]).auroc.mean()
    for name, s, sh in [("SOneIn", "S1", "in"), ("SOneGen", "S1", "gen"), ("SOneReal", "S1", "real"), ("SEightIn", "S8", "in"),
                        ("SEightGen", "S8", "gen"), ("SEightReal", "S8", "real"), ("SNineIn", "S9", "in")]:
        mac[name] = num(m[s, "r1_lp7", sh])
    c = table("cells")
    mac["DrawSdMax"] = num(c.draw_sd.max())
    c = c[(c.system != "S0") & (c.regime == "r1_lp7")].groupby("shift")[["tpr_at_1fpr", "eer"]].mean()
    for sh, name in [("in", "In"), ("gen", "Gen"), ("real", "Real"), ("joint", "Joint")]:
        mac[f"TprOne{name}"], mac[f"Eer{name}"] = num(c.tpr_at_1fpr[sh]), num(c.eer[sh])
    cost = m[:, "r0", "in"] - m[:, "r1_lp7", "in"].reindex(FOUR)  # in-domain AUROC lost by the equalization
    mac |= {"EqCostNine": num(cost["S9"])} | span("EqCostRest", cost[THREE])
    share = table("review_shares", "system", "regime")
    mac |= span("Share", share.drop("S0", level="system").gen_share, 2)
    mac["ShareSZeroRZero"] = num(share.gen_share["S0", "r0"], 2)
    mac["LossGenOneRZero"], mac["LossGenOneROne"] = num(share.loss_gen["S1", "r0"]), num(share.loss_gen["S1", "r1_lp7"])

    g = table("h3_generators").query("regime == 'r1_lp7'")
    below = (g.tpr < 0.5).groupby(g.system).sum()
    mac["HThreeNRates"] = str(g.groupby("system").size().iloc[0])
    mac["HThreeNGens"] = str(len(g[["source", "generator"]].drop_duplicates()))
    mac["HThreeBelowMin"], mac["HThreeBelowMax"] = str(below.min()), str(below.max())
    worst = g[g.system != "S0"].groupby(["system", "train"]).tpr.min()
    assert len(worst) == 40 and (worst < 0.5).all()
    mac["HThreePairMax"] = num(worst.max())
    mac |= {f"HThreeMed{WORD[s]}": num(v) for s, v in g.groupby("system").tpr.median().items()}

    p = table("policies").groupby(["policy", "shift"])[["fpr", "tpr"]].mean()
    for name, policy, sh in [("PTwo{}In", "P2-5", "in"), ("PThree{}Joint", "P3-5", "joint"), ("PFourHundred{}Joint", "P4-100", "joint")]:
        mac[name.format("Fpr")], mac[name.format("Tpr")] = num(p.fpr[policy, sh]), num(p.tpr[policy, sh])
    mac["PTwoFprReal"], mac["PTwoTprJoint"] = num(p.fpr["P2-5", "real"]), num(p.tpr["P2-5", "joint"])

    n = table("null_task", "system")
    music = n.drop("S0")
    mac |= span("Null", music.auroc) | {"NullSZero": num(n.auroc["S0"]), "NullLoMin": num(music.ci_lo.min()),
                                        "NullHiMax": num(music.ci_hi.max())}
    d = table("null_scores").query("train != 'pooled'").set_index("system").auroc
    mac |= span("NullDet", d.drop("S0")) | {"NullDetSZeroMax": num(d["S0"].max())}

    c = table("mixed_model", "term").coef["gen"]
    mac["MixGenMin"], mac["MixGenMax"] = num(c.max(), 2), num(c.min(), 2)
    b = table("mixed_model_boot", "block", "term", "system")
    loss = b.loc["auroc"].drop("S0", level="system", errors="ignore").estimate
    mac |= span("MixGenLoss", loss["loss_gen"]) | span("MixRealLoss", loss["loss_real"])
    logit = b.loc["logit"]
    assert (logit.param_hi["gen"] < 0).all() and ((logit.param_lo["real"] < 0) & (logit.param_hi["real"] > 0)).all()

    layer = json.loads((RES / "layers.json").read_text(encoding="utf-8"))
    return mac | {"LayerTwo": str(layer["S5"]), "LayerThree": str(layer["S6"]), "LayerFour": str(layer["S8"])}


def numbers_nuisance():
    """Nuisance baseline S0: descriptor groups under R0, R1 variant, logistic head."""
    c = table("cells").query("system == 'S0' and regime == 'r0'").set_index("shift").auroc
    mac = {"SZeroInMin": num(c["in"].min()), "SZeroGbmReal": num(c["real"].mean())}
    for sh, name in [("gen", "Gen"), ("real", "Real"), ("joint", "Joint")]:
        mac[f"SZeroRZero{name}Mean"] = num(c[sh].mean())
    mac |= span("SZeroFormatIn", table("s0_groups_cells", "group", "shift").auroc["format", "in"])
    r1 = table("s0_r1_cells", "shift").auroc["in"]
    mac |= span("SZeroROneIn", r1) | {"SZeroROneInMean": num(r1.mean()), "SZeroROneNFeat": str(len(table("s0_r1_single")))}

    im = table("s0_r1_importance", "kind", "name").value
    assert im["single"].idxmax() == im["gain"].idxmax() == "dc_offset"
    mac |= {"SZeroTopGain": num(im["gain"].max(), 1), "SZeroTopSingle": num(im["single"].max()),
            "SZeroAblNoBand": num(im["ablation", "no_band"]), "SZeroAblResidue": num(im["ablation", "band_8_12_16k_only"])}

    d = table("s0_logistic_cells")
    real = d[d["shift"] == "real"].set_index("train").auroc
    echoes = ["echoes|fma", "echoes|jamendo"]
    assert (real.drop(echoes) > 0.86).all()
    mac |= span("SZeroLogIn", d[d["shift"] == "in"].auroc)
    mac |= {"SZeroLogReal": num(real.mean()), "SZeroLogEchoesFma": num(real[echoes[0]]), "SZeroLogEchoesJam": num(real[echoes[1]])}
    e = table("echoes_pairs").query("set == 'all'")
    return mac | span("EchoesPair", e.share_higher) | {"EchoesPairN": str(e.clips.iloc[0]), "EchoesPairRefs": str(e.references.iloc[0])}


def numbers_processing():
    """Processing audit: registered tests, FPR and TPR per condition, low-pass control, AURIS-47."""
    t = table("tests_e12", "test")
    mac = {}
    for k, name in [("H9a", "NineA"), ("H10a", "TenA")]:
        mac |= with_ci(f"H{name}", t.stat[k], t.ci_lo[k], t.ci_hi[k]) | {f"P{name}": f"{t.p[k]:.4f}"}
    pairs = t[t.index.str.startswith("H9b_")]
    mac |= {"PNineB": f"{t.p['H9b']:.4f}", "HNineBPairs": str(len(pairs)), "HNineBPairsBelow": str((pairs.p <= 0.05).sum())}
    for name, family in [("Lossy", "lossy"), ("Neural", "neural")]:
        mac |= with_ci(f"HTenB{name}", *t.loc[f"H10b_family_{family}", ["stat", "ci_lo", "ci_hi"]])

    role = table("e12_probes").role.value_counts()
    mac["ENineNHuman"], mac["ENineNFake"] = f"{role['test_human']:,}", f"{role['test_fake']:,}"
    c = table("e12_conditions", "regime", "system", "condition")
    fpr = c.fpr["r1_lp7"].unstack()[list(COND)]  # systems x conditions
    tpr = c.tpr_fake["r1_lp7"].unstack()
    fpr0 = c.fpr["r0"].unstack().mean()
    mean = fpr.mean()
    for k, name in [("encodec_24", "EncTwentyFour"), ("encodec_6", "EncSix"), ("encodec_3", "EncThree"), ("encodec_1.5", "EncOneHalf"),
                    ("dac44", "Dac"), ("dac44_q2", "DacTwo"), ("mp3_32", "MpThirtyTwo")]:
        mac[f"ENine{name}"] = num(mean[k])
    for k, name in [("clean", "Clean"), ("encodec_1.5", "EncOneHalf")]:
        mac |= {f"ENineTpr{name}": num(tpr[k].mean()), f"ENineTpr{name}Clap": num(tpr[k]["S9"]), f"ENine{name}Ssl": num(fpr[k][THREE].mean())}
    mac |= {"ENineCleanRZero": num(fpr0["clean"]), "ENineRZeroMpThirtyTwo": num(fpr0["mp3_32"]),
            "ENineRZeroEncOneHalf": num(fpr0["encodec_1.5"])}
    enc = fpr["encodec_1.5"]
    assert (enc[THREE].idxmin(), enc[THREE].idxmax()) == ("S5", "S8")
    mac |= span("ENineEncOneHalfSsl", enc[THREE]) | {"ENineEncOneHalfClap": num(enc["S9"]), "ENineEncOneHalfXlsr": num(enc["S6"])}
    mac |= span("ENineClean", fpr["clean"]) | span("ENinePitch", mean[PITCH_TEMPO])
    mac |= span("ENinePitchSsl", fpr.loc[THREE, PITCH_TEMPO].stack()) | {"ENinePitchClapMax": num(fpr.loc["S9", PITCH_TEMPO].max())}
    delivery = fpr[["mp3_64", "mp3_128", "aac_128", "opus_64"]].sub(fpr["clean"], axis=0)
    mac["ENineDeliveryMaxDiff"] = num(delivery.abs().max().max())

    low = table("e12_matched_lowpass").query("condition in ['lp4k', 'lp6k'] and regime == 'r1_lp7'")
    bw = table("e12_bandwidth", "stage", "condition").median_hz["before_eq"] / 1000
    mac |= span("EMatchFpr", low.fpr)
    mac |= {"EMatchBwLo": num(bw["lp4k"], 1), "EMatchBwHi": num(bw["lp6k"], 1), "EEncOneHalfBw": num(bw["encodec_1.5"], 1)}

    s1 = table("e12_auris47_explore", "system", "condition").loc["S1"]
    clean, enc = s1.loc["clean"], s1.loc["encodec_1.5"]
    assert round(s1.d_lo["encodec_24"], 3) == 0
    mac |= with_ci("EAurisClean", clean.fpr, clean.fpr_lo, clean.fpr_hi) | with_ci("EAurisEncOneHalfDiff", enc.d_clean, enc.d_lo, enc.d_hi)
    return mac | {"EAurisN": str(int(clean.n)), "EAurisEncOneHalf": num(enc.fpr)}


def numbers_remedies():
    """Hard negatives, codec mechanism, conformal thresholds."""
    fpr = table("e12_conditions", "regime", "system", "condition").fpr["r1_lp7"]
    r = table("e13_remedy")
    tools = r[~r.held_out.str.startswith("family")]
    gain, by_tool = tools.groupby("system").gain.mean(), tools.groupby("condition").gain.mean()
    assert gain[THREE].min() > 0 > gain["S9"]
    neural = r[(r.held_out == "family_neural") & (r.condition == "encodec_1.5")]
    mac = {"ETenToolBase": num(np.mean([fpr[s, k] for s, k in zip(tools.system, tools.condition)])), "ETenToolHN": num(tools.fpr_hn.mean()),
           "ETenRiseClap": num(-gain["S9"]), "ETenGainPitch": num(by_tool[PITCH_TEMPO[:3]].mean()),
           "ETenGainTempo": num(by_tool[PITCH_TEMPO[3:]].mean()), "ETenNeuralHNEncOneHalf": num(neural.fpr_hn.mean())}
    mac |= span("ETenGain", gain[THREE])
    f = table("e13_family", "family")
    assert (f.gain_lo[["band", "reverb"]] < 0).all() and (f.gain_lo.drop(["band", "reverb"]) > 0).all()
    mac |= with_ci("EFamAllGain", *f.loc["all tools", ["gain", "gain_lo", "gain_hi"]])
    mac |= {f"EFam{k.capitalize()}Gain": num(f.gain[k]) for k in ["pitch", "tempo", "band", "reverb"]}
    cost = table("e13_tpr_summary", "set", "measure").loc["tools"]
    mac |= with_ci("ECostToolHeld", *cost.loc["cost_held_out", ["stat", "ci_lo", "ci_hi"]])
    mac |= with_ci("ECostToolClean", *cost.loc["cost_clean", ["stat", "ci_lo", "ci_hi"]])
    q = table("e13_matched_summary", "systems", "measure").loc["all"]
    assert (q.ci_hi < 0).all()  # hard negatives lose on every measure, so the paper gives the losses as positive numbers
    for k, name in [("auc_gain", "Auc"), ("tpr_gain_matched", "Tpr"), ("tpr_gain_matched_clean", "TprClean")]:
        mac |= with_ci(f"EMatched{name}", -q.stat[k], -q.ci_hi[k], -q.ci_lo[k])

    m = table("e12_mech", "condition", "variant", "system").fpr["encodec_1.5"]
    mean = m.groupby("variant").mean()
    single = mean[[f"{s} only" for s in ["sonics", "fakemusiccaps", "echoes", "aime"]]]
    assert (single.idxmin(), single.idxmax()) == ("echoes only", "fakemusiccaps only")
    shift = table("e12_mech_gen", "system", "family").logit_shift
    assert all(shift[s].idxmin() == "MusicGen (EnCodec tokens)" for s in THREE)
    sonics = m["sonics only"]
    mac |= span("EMechSingle", single) | span("EMechSonicsEnc", sonics[THREE])
    mac |= {"EMechAllEnc": num(mean["all sources"]), "EMechNoTokEnc": num(mean["without MusicGen, SongGen"]),
            "EMechSonicsEncClap": num(sonics["S9"])}

    e = table("e14_conditions").query("alpha == 0.05").groupby(["method", "condition"])[["fpr", "no_threshold_human"]].mean()
    channel = e.loc[("mondrian_channel", "encodec_1.5")]
    return mac | {"EFourteenSplitFprClean": num(e.fpr["split", "clean"]), "EFourteenSplitFprEncOneHalf": num(e.fpr["split", "encodec_1.5"]),
                  "EFourteenChannelFprEncOneHalf": num(channel.fpr), "EFourteenNoThrHuman": num(100 * channel.no_threshold_human, 1),
                  "EFourteenBandFprEncOneHalf": num(e.fpr["mondrian_bandwidth", "encodec_1.5"])}


def numbers_holm():
    """Holm step over the seven primary tests of the registration (section 5)."""
    t, e = table("tests_grid", "test").p, table("tests_e12", "test").p
    p = pd.Series({"One": t["H1"], "Three": t["H3"], "FourA": t["H4a"], "FourB": t["H4b"], "NineA": e["H9a"], "NineB": e["H9b"],
                   "TenA": e["H10a"]}).sort_values(kind="stable")
    adjusted = (p * np.arange(len(p), 0, -1)).clip(upper=1).cummax()
    return {f"PHolm{k}": f"{v:.4f}" for k, v in adjusted.items()}


def numbers_generators():
    """Shared generators, Suno version ladder, sets never used in training, SpecTTTra."""
    mac = {}
    s = table("samegen_summary").query("regime == 'r1_lp7' and system != 'S0'").set_index(["tier", "kind"]).mean_auroc.sort_index()
    for tier, tn in [("family", "Fam"), ("exact", "Exact")]:
        mac |= span(f"SG{tn}SameNew", s[tier, "same_minus_new"]) | span(f"SG{tn}InSame", s[tier, "in_minus_same"])
    c = table("samegen_cells").dropna(subset=["same_auroc", "new_auroc"]).query("regime == 'r1_lp7' and system != 'S0'")
    c = c.groupby(["tier", "system"])[["in_auroc", "same_auroc", "new_auroc"]].mean()
    left = (c.in_auroc - c.same_auroc) / (c.in_auroc - c.new_auroc)  # share of the loss that stays when the generator is shared
    assert left["family"].between(0.5, 0.61).all() and (left["exact"] < 0.45).all()

    r = table("review_ladder").query("trained_upto == 'v3.5' and system in @FOUR").pivot(index="system", columns="test_version", values="tpr")
    assert (r["v5.5"] > r["v5"]).all()
    mean = r.mean()
    mac |= span("LadSeenTpr", mean[["v2", "v3", "v3.5"]]) | {"LadNewTprFive": num(mean["v5"]), "LadNewTprFiveHalf": num(mean["v5.5"])}
    mac |= {f"LadVFive{WORD[s]}": num(v) for s, v in r["v5"].items()}

    u = table("review_unseen").query("kind == 'human'")
    new, seen = u[u.set.isin(["song_describer", "musicnet", "aime_real"])], u[u.set.isin(["fma", "jamendo"])]
    above = new[new.lo > 0.05]
    assert len(new) == 15 and len(above) == 1 and (above.system.iloc[0], above.set.iloc[0]) == ("S5", "aime_real")
    assert above.rate.iloc[0] == new.rate.max()
    mac |= span("UnseenFpr", new.rate) | span("UnseenRefFpr", seen.rate)
    mac |= {"UnseenHiMax": num(new.hi.max()), "UnseenAimeFiveLo": num(above.lo.iloc[0]), "UnseenAimeFiveHi": num(above.hi.iloc[0]),
            "UnseenNMin": f"{new.n.min():,}", "UnseenNMax": f"{new.n.max():,}"}

    lst = table("extra_list")
    mac |= {f"Extra{k.capitalize()}N": f"{(lst.corpus == k).sum():,}" for k in ["rwc", "irmas", "musdb"]}
    mac["ExtraRwcPieces"] = str(lst[lst.corpus == "rwc"].group.str.replace(r"(\d)[A-Z]$", r"\1", regex=True).nunique())
    o = pd.read_csv(AUDIT / "extra_overlap.csv")
    mac |= {"ExtraOverlapCand": f"{(o.kind == 'store').sum():,}", "ExtraOverlapMinBer": num(o.ber.min())}
    x = table("extra_corpora")
    stt = x.system.str.startswith("SpecTTTra-")
    whole, classical = x.corpus.isin(["rwc", "irmas", "musdb"]), x.corpus == "rwc C"
    own = x[whole & ~stt]
    assert len(own) == 15 and not (own.fpr_lo > 0.05).any()
    assert x[classical & ~stt].eval("fpr_lo <= 0.05 <= fpr_hi").all() and (x[classical & stt].fpr_lo > 0.05).sum() == 2
    mac |= span("ExtraFpr", own.fpr) | span("ExtraStt", x[whole & stt].fpr) | span("ExtraSttRwcC", x[classical & stt].fpr)
    mac |= span("ExtraSttRwcJ", x[(x.corpus == "rwc J") & stt].fpr)
    mac["ExtraHiMax"] = num(own.fpr_hi.max())

    p = table("e12_spectttra", "regime", "condition", "variant").loc["r1_lp7"]
    rise = p.fpr.unstack().sub(p.fpr["clean"])
    assert (rise[["alpha", "beta"]].idxmax() == "lofi").all()
    mac |= {"STTLofiFprAlpha": num(p.fpr["lofi", "alpha"]), "STTLofiFprBeta": num(p.fpr["lofi", "beta"]),
            "STTGammaMaxRise": num(rise.gamma.max()), "STTDacFprMax": num(p.fpr["dac44_q2"].max())}
    for k, name in [("clean", "Clean"), ("encodec_1.5", "Enc")]:
        mac |= span(f"STT{name}Fpr", p.fpr[k]) | span(f"STT{name}Tpr", p.tpr_fake[k])
    a = table("spectttra_eval", "regime", "set").auroc
    for k, name in [("sonics:heldout", "Held"), ("sonics:seen", "Seen"), ("music8k", "MEight")]:
        mac |= span(f"STTEval{name}Auc", a["r1_lp7", k]) | {f"STTEval{name}AucRZeroMin": num(a["r0", k].min())}
    return mac | span("STTEvalOtherAuc", a["r1_lp7"][["aime", "echoes", "fakemusiccaps"]])


def numbers_attack():
    """White-box attack: TPR of the attacked system, transfer, noise control."""
    t = table("attack").pivot(index="set", columns="scorer", values="tpr")
    noise = t.loc["clean"] - t.loc[["noise_snr40", "noise_snr30"]]
    transfer = pd.Series({(x, snr, y): t.loc[f"{x}_snr{snr}", y] for snr in (40, 30) for x in THREE for y in THREE if x != y})
    to_mert = transfer.index.get_level_values(2) == "S8"
    v = table("attack_vs_noise")
    v = v[~v.scorer.isin(THREE)]
    worst = v.loc[v["diff"].idxmin()]
    assert (worst.scorer, worst.snr) == ("S1", 30)
    return {"AdvProbeN": f"{len(table('adv_log_S5_snr40')):,}", "AdvWbFortyMax": num(max(t.loc[f"{x}_snr40", x] for x in THREE)),
            "AdvNoiseFortyMaxDrop": num(noise.loc["noise_snr40"].max()), "AdvNoiseThirtyMaxDrop": num(noise.loc["noise_snr30"].max()),
            "AdvOtherOverNoiseMax": num(-worst["diff"])} | span("AdvCleanTpr", t.loc["clean", THREE]) | (
                span("AdvTwo", transfer[~to_mert]) | span("AdvMert", transfer[to_mert]))


def numbers_tables(tex):
    """Table numbers of the supplement, which continue those of the manuscript."""
    tex = re.sub(r"(?m)^\s*%.*$", "", tex)
    names = re.findall(r"\\label\{tab:|\\input\{tables/(\w+)\}", tex)
    n = tex.count(r"\begin{table")
    n += sum((TAB / f"{x}.tex").read_text(encoding="utf-8").count(r"\begin{table") for x in names if x)
    roman = "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split()
    supplement = "Mixed Samegen Gens Ladder Unseen Conditions Lowpass Auris Mech Calib Attack".split()
    return {"MainTableCount": str(n), "TabAudit": roman[names.index("e12")]} | {f"TabSupp{k}": roman[n + i] for i, k in enumerate(supplement)}


def numbers():
    """One LaTeX macro per result number of the text. The assertions guard statements of the text about these results."""
    mac = (numbers_grid() | numbers_nuisance() | numbers_processing() | numbers_remedies() | numbers_holm() | numbers_generators() |
           numbers_attack())
    main = TAB.parent / "main.tex"
    if main.exists():
        mac |= numbers_tables(main.read_text(encoding="utf-8"))
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB.parent / "numbers.tex").write_text("\n".join(["% Generated by an_tables.py; do not edit by hand.", *lines, ""]), encoding="utf-8", newline="\n")
    print(f"numbers.tex: {len(mac)} macros")


def supp_mech_calib():
    """Supplement: codec effect by training fakes, and conformal and Mondrian thresholds (both exploratory)."""
    cols = FOUR
    ci = lambda r: f"{r.fpr:.3f} [{r.fpr_lo:.3f}, {r.fpr_hi:.3f}]"
    m = pd.read_csv(RES / "e12_mech.csv").set_index(["variant", "condition", "system"])
    rows = []
    for v in ["all sources", "without MusicGen", "without MusicGen, SongGen", "sonics only", "fakemusiccaps only", "echoes only", "aime only"]:
        n = int(m.loc[(v, "clean", "S5")].n_train_fake)
        name = {"sonics only": "SONICS only", "fakemusiccaps only": "FakeMusicCaps only", "echoes only": "Echoes only",
                "aime only": "AIME only", "all sources": "All sources", "without MusicGen": "Without MusicGen",
                "without MusicGen, SongGen": "Without MusicGen, SongGen"}.get(v, v)
        for k, cn in [("clean", "Clean"), ("encodec_1.5", "EnCodec 1.5")]:
            cells = [ci(m.loc[(v, k, s)]) for s in cols]
            rows.append(f"{name if k == 'clean' else ''} & {f'{n:,}' if k == 'clean' else ''} & {cn} & " + " & ".join(cells) + " \\\\")
    g = pd.read_csv(RES / "e12_mech_gen.csv").set_index(["family", "system"])
    grows = []
    for fam, name in [("Latent diffusion", "Latent diffusion"), ("Other or undisclosed", "Other or undisclosed"),
                      ("MusicGen (EnCodec tokens)", "MusicGen")]:
        n = int(g.loc[(fam, "S5")].n)
        grows.append(f"{name} & {n} & logit shift & " + " & ".join(f"{g.loc[(fam, s)].logit_shift:.2f}".replace("-", "$-$") for s in cols) + " \\\\")
    tex = rf"""\begin{{table}}[!htbp]
\caption{{Codec Effect by Generated Training Source (Exploratory)}}\label{{tab:supp-mech}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lrlllll@{{}}}}
\toprule
Generated training clips & $n$ & Condition & {" & ".join(SYS[s] for s in cols)} \\
\midrule
{chr(10).join(rows)}
\midrule
Generated probes & $n$ & & & & & \\
{chr(10).join(grows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Upper part: FPR of the 808 human test probes under R1. We refitted the heads on
the named generated training clips ($n$ windows). The human training windows stay the same, and the threshold is set again
at 5\% FPR on the clean human calibration clips. Intervals come from 2,000 replicates that resample probes within source. Lower part: shift
of the mean logit after EnCodec at 1.5~kbit/s in each generator family ($n$ generated test probes, heads trained on all
sources, single values without intervals).}}
\end{{table}}
"""
    wtab("supp_mech.tex", tex)

    e = pd.read_csv(RES / "e14_conditions.csv")
    e = e[e.alpha == 0.05].set_index(["method", "condition", "system"])
    rows = []
    for md, mname in [("split", "Split conformal"), ("mondrian_channel", "Mondrian, channel"),
                      ("mondrian_bandwidth", "Mondrian, bandwidth")]:
        for k, what in [("clean", "FPR, clean"), ("encodec_1.5", "FPR, EnCodec 1.5")]:
            rows.append(f"{mname if k == 'clean' else ''} & {what} & " + " & ".join(ci(e.loc[(md, k, s)]) for s in cols) + " \\\\")
        rows.append(" & TPR, clean & " + " & ".join(
            f"{e.loc[(md, 'clean', s)].tpr:.3f} [{e.loc[(md, 'clean', s)].tpr_lo:.3f}, {e.loc[(md, 'clean', s)].tpr_hi:.3f}]"
            for s in cols) + " \\\\")
        rows.append(" & Worst group, clean & " + " & ".join(f"{e.loc[(md, 'clean', s)].worst_group_fpr:.3f}" for s in cols) + " \\\\")
    nh = e.loc[("mondrian_channel", "clean", "S5")].no_threshold_human
    nf = e.loc[("mondrian_channel", "clean", "S5")].no_threshold_fake
    tex = rf"""\begin{{table}}[!htbp]
\caption{{Conformal and Mondrian Thresholds (Exploratory)}}\label{{tab:supp-calib}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}llllll@{{}}}}
\toprule
Thresholds & Rate & {" & ".join(SYS[s] for s in cols)} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\par\smallskip
\parbox{{\textwidth}}{{\footnotesize Target FPR 0.05. Thresholds come from the clean human calibration clips of FMA
and MTG-Jamendo, one for all clips (split conformal) or per delivery-channel or bandwidth group from the source
manifest (Mondrian, Section~III). Rates: 808 human and 441 generated test probes, R1, intervals from 2,000 replicates
that resample probes within source. Worst group: highest FPR over groups. No calibration clip is lossless, so the
lossless channel group ({100 * nh:.1f}\% of the human and {100 * nf:.1f}\% of the generated probes) has no threshold
and is never flagged.}}
\end{{table}}
"""
    wtab("supp_calib.tex", tex)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["census", "grid", "e12", "e12auris", "ladder", "supp", "supp_conditions", "supp_mech_calib", "attack",
                                 "numbers"]:
        globals()[name]()
