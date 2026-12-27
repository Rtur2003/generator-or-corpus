"""Figures of the paper, drawn from the result files at their final width.

Usage: python an_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figstyle as fs
from paths import RESULTS

RES = RESULTS
OUT = Path(__file__).resolve().parents[1] / "manuscript" / "figures"


def fig_shift():
    """Cell AUROC by shift type and system under R1+lp7: one small dot per cell, a large marker for the mean."""
    c = pd.read_csv(RES / "cells.csv")
    c = c[c.regime == "r1_lp7"]
    shifts = [("in", "In-domain"), ("real", "Real-corpus\nshift"), ("gen", "Fake-source\nshift"), ("joint", "Joint\nshift")]
    fig, ax = plt.subplots(figsize=(fs.COL, 62 * fs.MM), layout="constrained")
    rng = np.random.default_rng(0)
    off = np.linspace(-0.32, 0.32, len(fs.SYSTEMS))
    for i, (sh, _) in enumerate(shifts):
        for j, s in enumerate(fs.SYSTEMS):
            v = c[(c.system == s) & (c["shift"] == sh)].auroc.to_numpy()
            x = i + off[j]
            ax.scatter(x + rng.uniform(-0.035, 0.035, len(v)), v, s=6, marker=fs.MARKER[s], facecolors="none",
                       edgecolors=fs.COLOR[s], linewidths=0.5, alpha=0.6, zorder=2)
            ax.scatter([x], [v.mean()], s=34, marker=fs.MARKER[s], color=fs.COLOR[s], edgecolors="white",
                       linewidths=0.6, zorder=3, label=fs.NAME[s] if i == 0 else None)
    ax.axhline(0.5, color=fs.INK, lw=0.75, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(range(len(shifts)), [n for _, n in shifts])
    ax.set_xlim(-0.5, len(shifts) - 0.5)
    ax.set_ylim(0.3, 1.01)
    ax.set_ylabel("AUROC")
    ax.grid(axis="y", alpha=fs.GRID_ALPHA, lw=0.75)
    ax.tick_params(axis="x", length=0)
    fig.legend(loc="outside upper center", ncols=5, handletextpad=0.1, columnspacing=0.7)
    fs.save(fig, OUT / "fig01_shift")
    plt.close(fig)


def fig_codec():
    """FPR of human test probes at the clean threshold under neural codecs, R1+lp7, with 95% intervals."""
    e = pd.read_csv(RES / "e12_conditions.csv")
    e = e[e.regime == "r1_lp7"].set_index(["system", "condition"])
    enc = [("clean", "Clean"), ("encodec_24", "24"), ("encodec_6", "6"), ("encodec_3", "3"), ("encodec_1.5", "1.5")]
    dac = [("dac44", "Full"), ("dac44_q2", "2 cb")]
    xe = np.arange(len(enc), dtype=float)
    xd = len(enc) + 0.6 + np.arange(len(dac))
    ssl = ["S5", "S6", "S8", "S9"]
    off = np.linspace(-0.12, 0.12, len(ssl))
    fig, ax = plt.subplots(figsize=(fs.COL, 62 * fs.MM), layout="constrained")
    for j, s in enumerate(ssl):
        for xs, conds, line in [(xe, enc, True), (xd, dac, False)]:
            r = e.loc[[(s, k) for k, _ in conds]]
            y, lo, hi = r.fpr.to_numpy(), r.fpr_lo.to_numpy(), r.fpr_hi.to_numpy()
            ax.errorbar(xs + off[j], y, yerr=[y - lo, hi - y], color=fs.COLOR[s], marker=fs.MARKER[s], ms=4.5,
                        mec="white", mew=0.5, lw=1.0 if line else 0, elinewidth=0.75, capsize=1.8, capthick=0.75,
                        label=fs.NAME[s] if line else None, zorder=3)
    ax.axhline(0.05, color=fs.INK, lw=0.75, ls=(0, (3, 3)), zorder=1)
    ax.set_xticks(np.r_[xe, xd], [n for _, n in enc] + [n for _, n in dac])
    ax.set_xlim(-0.5, xd[-1] + 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("False-positive rate")
    ax.grid(axis="y", alpha=fs.GRID_ALPHA, lw=0.75)
    sec = ax.secondary_xaxis("bottom")
    sec.set_xticks([(xe[1] + xe[-1]) / 2, xd.mean()], ["EnCodec (kbit/s)", "DAC"])
    sec.tick_params(length=0, pad=14)
    sec.spines["bottom"].set_visible(False)
    fig.legend(loc="outside upper center", ncols=4, handletextpad=0.2, columnspacing=0.9)
    fs.save(fig, OUT / "fig02_codec")
    plt.close(fig)


def fig_grid():
    """The crossed design as an 8 x 8 matrix: cell type by grey level, mean AUROC of the four SSL systems (x100)."""
    c = pd.read_csv(RES / "cells.csv")
    c = c[(c.regime == "r1_lp7") & c.system.isin(["S5", "S6", "S8", "S9"])]
    fakes = [("sonics", "SONICS"), ("fakemusiccaps", "FMC"), ("echoes", "Echoes"), ("aime", "AIME")]
    reals = [("fma", "FMA"), ("jamendo", "Jam.")]
    pairs = [f"{f}|{r}" for f, _ in fakes for r, _ in reals]
    m = c.groupby(["train", "test"]).auroc.mean().unstack().loc[pairs, pairs] * 100
    kind = c.drop_duplicates(["train", "test"]).set_index(["train", "test"])["shift"].unstack().loc[pairs, pairs]
    shade = {"in": "#3a3a3a", "real": "#6e6e6e", "gen": "#d0d0d0", "joint": "#f2f2f2"}
    label = {"in": "In-domain", "real": "Real-corpus shift", "gen": "Fake-source shift", "joint": "Joint shift"}
    fig, ax = plt.subplots(figsize=(fs.COL, 84 * fs.MM), layout="constrained")
    for i, tr in enumerate(pairs):
        for j, te in enumerate(pairs):
            k = kind.loc[tr, te]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=shade[k], edgecolor="white", lw=1.0))
            ax.text(j + 0.5, i + 0.5, f"{m.loc[tr, te]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if k in ("in", "real") else fs.INK)
    ax.set_xlim(0, 8)
    ax.set_ylim(8, 0)
    ax.set_aspect("equal")
    ticks = np.arange(8) + 0.5
    names = [n for _ in fakes for _, n in reals]
    ax.set_xticks(ticks, names, fontsize=8)
    ax.set_yticks(ticks, names, fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=1.5)
    for side in ax.spines.values():
        side.set_visible(False)
    for g, (_, n) in enumerate(fakes):
        ax.text(2 * g + 1, -0.95, n, ha="center", va="bottom", fontsize=8)
        ax.text(-1.55, 2 * g + 1, n, ha="center", va="center", fontsize=8, rotation=90)
    ax.text(4, -1.75, "Test pair (fake source, real corpus)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Training pair", labelpad=27)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=shade[k], edgecolor=fs.INK, lw=0.5) for k in shade]
    fig.legend(handles, [label[k] for k in shade], loc="outside lower center", ncols=2, handlelength=1.2,
               columnspacing=1.0)
    fs.save(fig, OUT / "fig00_grid")
    plt.close(fig)


if __name__ == "__main__":
    fs.use()
    OUT.mkdir(exist_ok=True)
    fig_grid()
    fig_shift()
    fig_codec()
    print("written", sorted(p.name for p in OUT.iterdir()))
