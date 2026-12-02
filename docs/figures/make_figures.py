"""Regenerate the README figures from the recorded results (no data needed).

Run: python docs/figures/make_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent
INK, MUTED, RULE = "#0e1116", "#5b6270", "#d9dce1"
STAGE = {2: "#ffb400", 3: "#e6261f", 4: "#00a05a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": RULE})

SUBS = [  # id, public MRR@25, stage, short label
    ("SUB-01", 0.145, 2, "Library\nsearch"),
    ("SUB-02", 0.242, 3, "+ COCONUT\n+ analogs"),
    ("SUB-03", 0.244, 3, "+ penalty\nrule"),
    ("SUB-04", 0.283, 3, "LightGBM\nranker"),
    ("SUB-05", 0.273, 4, "+ fingerprint\nFPNET-02"),
    ("SUB-06", 0.277, 4, "+ larger\nFPNET-03"),
    ("SUB-07", 0.260, 4, "Bagged,\nno FP"),
    ("SUB-08", 0.274, 4, "Bagged\n+ FP"),
]
FINALS = {"SUB-04", "SUB-08"}


def score_chart():
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
    xs = range(len(SUBS))
    for ref, label in [(0.540, "top of public leaderboard 0.540"), (0.487, "best public notebook 0.487")]:
        ax.axhline(ref, color=MUTED, lw=1.2, ls=(0, (5, 5)))
        ax.text(len(SUBS) - 0.6, ref + 0.008, label, ha="right", color=MUTED, fontsize=10)
    for i in range(1, len(SUBS)):
        ax.plot([i - 1, i], [SUBS[i - 1][1], SUBS[i][1]], color=STAGE[SUBS[i][2]], lw=7, solid_capstyle="round", zorder=2)
    for i, (sid, s, st, lab) in enumerate(SUBS):
        final = sid in FINALS
        if final:
            ax.scatter(i, s, s=520, facecolor="white", edgecolor=INK, lw=2.5, zorder=3)
        ax.scatter(i, s, s=200, facecolor=STAGE[st], edgecolor=INK, lw=3, zorder=4)
        ax.text(i, s + 0.022, f"{s:.3f}", ha="center", fontweight="bold", fontsize=11, color=INK)
        ax.text(i, 0.02, lab, ha="center", va="bottom", fontsize=9, color=MUTED)
    ax.set_xticks(list(xs), [s[0] for s in SUBS], fontsize=9)
    ax.set_ylim(0, 0.6)
    ax.set_xlim(-0.5, len(SUBS) - 0.5)
    ax.set_ylabel("Public MRR@25")
    ax.set_title("Public score by submission (rings mark the two final submissions)", loc="left", fontsize=13, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=0.6)
    handles = [plt.Line2D([], [], color=STAGE[k], lw=6, label=l) for k, l in
               [(2, "Baseline"), (3, "Class 2 and ranker"), (4, "Fingerprint model")]]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=10, bbox_to_anchor=(0, 0.76))
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"public_scores.{ext}")
    plt.close(fig)


def validation_chart():
    rows = [  # label, V2 MRR@25
        ("Mass order only", 0.192),
        ("Analog propagation", 0.504),
        ("LightGBM ranker (SUB-04)", 0.580),
        ("Ranker + fingerprint model", 0.600),
        ("Bagged ranker + fingerprint (SUB-08)", 0.602),
    ]
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, [r[1] for r in rows], color=["#b8bec8", "#e6261f", "#e6261f", "#00a05a", "#00a05a"], height=0.6)
    for y, (lab, v) in zip(ys, rows):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontweight="bold", color=INK)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("MRR@25 on V2 (250 np-examples molecules, all own spectra hidden)")
    ax.set_title("Validation, class-2 proxy", loc="left", fontsize=13, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"validation_v2.{ext}")
    plt.close(fig)


def pipeline_diagram():
    steps = [
        ("Test spectra", "1–9 MS/MS spectra\nper molecule"),
        ("Neutral mass", "adduct table,\n±10 ppm window"),
        ("Candidate pool", "train + COCONUT\n698,200 structures"),
        ("Analog search", "2.17M references,\n50 anchors"),
        ("Fingerprint MLP", "spectrum → 2,048\nMorgan bits"),
        ("LightGBM ranker", "lambdarank,\n19 / 22 features"),
        ("Submission", "top 25 SMILES\nper molecule"),
    ]
    fig, ax = plt.subplots(figsize=(13, 2.9), dpi=150)
    ax.set_xlim(0, len(steps) * 1.9)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    for i, (title, sub) in enumerate(steps):
        x = 0.15 + i * 1.9
        color = "#00a05a" if title == "Fingerprint MLP" else INK
        ax.add_patch(FancyBboxPatch((x, 0.55), 1.55, 1.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="white", edgecolor=color, lw=2))
        ax.text(x + 0.775, 1.72, title, ha="center", va="center", fontweight="bold", fontsize=10, color=color)
        ax.text(x + 0.775, 1.05, sub, ha="center", va="center", fontsize=9, color=MUTED)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 1.88, 1.3), xytext=(x + 1.58, 1.3),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.text(0.15, 0.2, "Offline Kaggle notebook, CPU, about 5 minutes. The fingerprint model is used in final submission 2 only.",
            fontsize=9, color=MUTED)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"pipeline.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    score_chart()
    validation_chart()
    pipeline_diagram()
    print("figures written to", OUT)
