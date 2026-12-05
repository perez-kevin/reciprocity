"""Graphical abstract: data sources -> the reciprocity test (Fig. 1a) -> what it shows (sketches of Figs 2-4).

Numbers are from the manuscript (results/*.json, benchmark_log.txt); the right-hand panels are sketches.
Run: python3 -I reciprocity/graphical_abstract.py   -> figures/graphical_abstract.(png|pdf)
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch, Circle

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "figures"
INK, MUTED, GRID, NULL = "#1f2933", "#5b6670", "#d9dde1", "#9aa3ab"
C = {"yeast": "#2a78d6", "K562": "#eb6834", "RPE1": "#1baf7a", "yeast protein": "#eda100", "worm": "#7353c4"}
TEAL = "#0f6e78"                                  # reciprocity (as in Fig. S4)
UP, DOWN = plt.cm.RdBu_r(0.85), plt.cm.RdBu_r(0.15)
plt.rcParams.update({"font.size": 8, "text.color": INK, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})

fig = plt.figure(figsize=(12, 5.2))
W = fig.add_axes([0, 0, 1, 1]); W.set_axis_off(); W.set_xlim(0, 120); W.set_ylim(0, 52)


def card(x, y, w, h, fc="white", ec=GRID, lw=0.8):
    W.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))


def head(x, y, t, size=10.5):
    W.text(x, y, t, size=size, weight="bold", va="top")


def chevron(x0, x1, y):
    W.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="simple,head_width=7,head_length=6,tail_width=2.6",
                                color="#c3c9ce", lw=0, mutation_scale=1.6))


W.text(60, 51.3, "A gene's response to other perturbations predicts what its own perturbation does",
       size=12.5, weight="bold", ha="center", va="top")

# ------------------------------------------------------------ 1. data sources
head(1.5, 47, "Perturbation atlases")
DATA = [("yeast", "Yeast deletions: transcripts", "1,464 strains × 6,112 genes (Kemmeren)"),
        ("yeast protein", "Yeast deletions: proteins", "4,550 strains × 1,850 proteins (Messner)"),
        ("K562", "Human CRISPRi Perturb-seq, K562", "1,792 knockdowns (Replogle)"),
        ("RPE1", "Human CRISPRi Perturb-seq, RPE1", "2,065 knockdowns (Replogle)"),
        ("worm", "C. elegans whole-animal RNAi", "629 knockdowns (Worm Perturb-Seq)")]
for k, (key, t, s) in enumerate(DATA):
    y = 37.8 - k * 7.0
    card(1.5, y, 27, 6.2)
    W.add_patch(Rectangle((1.5, y + 0.6), 1.0, 5.0, color=C[key], lw=0))
    W.text(4, y + 4.2, t, size=8.2, weight="bold", va="center", style="italic" if key == "worm" else "normal")
    W.text(4, y + 1.9, s, size=7.2, va="center", color=MUTED)
W.text(1.5, 7.4, "+ drug screens (LINCS L1000, sci-Plex) as a contrast", size=7.2, color=MUTED, va="center")
chevron(29.3, 34.3, 25)

# ------------------------------------------------------------ 2. the test (Fig. 1a)
head(36, 47, "Each gene appears twice")
x0, y0, s = 38.0, 18.0, 2.45
rng = np.random.default_rng(3); H = rng.normal(0, 1, (8, 8))
for i in range(8):
    for j in range(8):
        W.add_patch(Rectangle((x0 + j * s, y0 + i * s), s * 0.95, s * 0.95, lw=0,
                              color=plt.cm.RdBu_r(0.5 + 0.38 * np.tanh(H[i, j] / 1.5))))
gi = 5
W.add_patch(Rectangle((x0, y0 + gi * s), 8 * s, s, fill=False, ec=C["K562"], lw=2.2))
W.add_patch(Rectangle((x0 + gi * s, y0), s, 8 * s, fill=False, ec=C["yeast"], lw=2.2))
W.text(x0 + 4 * s, y0 + 8 * s + 1.0, "perturbations", ha="center", size=7.5, color=MUTED)
W.text(x0 - 1.0, y0 + 4 * s, "measured genes", rotation=90, ha="center", va="center", size=7.5, color=MUTED)
W.text(x0 + 8 * s + 0.8, y0 + gi * s + s / 2, "row of g:\nhow g responds\nto other\nperturbations",
       size=7.4, va="center", color=C["K562"], weight="bold")
W.text(x0 + gi * s + s / 2, y0 - 0.8, "column of g: what perturbing g does", size=7.4, ha="center", va="top",
       color=C["yeast"], weight="bold")
W.add_patch(FancyArrowPatch((x0 + 8 * s + 1.0, y0 + gi * s - 1.3), (x0 + gi * s + s + 0.4, y0 + 1.0),
                            connectionstyle="arc3,rad=-0.45", arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.3))
W.text(x0 + 8 * s + 2.6, y0 + 4.0, "predicts?", size=9, weight="bold")
CTRL = ["perturbed locus masked", "shared stress / growth axes removed",
        "against a random predictor", "against an independent replicate"]
card(36, 2.0, 28, 12.6, fc="#f4f6f7", ec="none")
W.text(37.2, 13.4, "Each gene held out (10-fold) and predicted\nfrom the 150 perturbations with similar rows:", size=7.2, va="top")
for k, t in enumerate(CTRL):
    W.text(37.6, 9.0 - k * 1.75, "✓ " + t, size=6.9, va="top", color=INK)
chevron(64.8, 68.8, 25)

# ------------------------------------------------------------ 3. what it shows (sketches)
head(70, 47, "What it shows")
PX, PY, PW, PH = [70, 95], [25.5, 2.5], 24, 19.5
for x in PX:
    for y in PY: card(x, y, PW, PH)


def sub(x, y, t):
    W.text(x + 1.2, y + PH - 1.1, t, size=8, weight="bold", va="top")


def inset(x, y, l=0.16, b=0.33, w=0.78, h=0.44):
    a = fig.add_axes([(x + l * PW) / 120, (y + b * PH) / 52, w * PW / 120, h * PH / 52])
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): a.spines[sp].set_color("#8a949c")
    a.tick_params(labelsize=6.3, length=2, colors=INK); return a


# (i) size: share of a replicate screen, K562
x, y = PX[0], PY[0]; sub(x, y, "Modest: 20–38% of a replicate")
a = inset(x, y, l=0.25, w=0.62)
lab = ["replicate\nscreen", "reciprocity", "random"]
for k, (axes, vals) in enumerate(((0, [100, 38, 0]), (10, [100, 20, 0]))):
    a.barh(np.arange(3) * 2.6 + k * 1.05, vals, height=0.95, color=[NULL, TEAL, "#e4e7ea"],
           alpha=1 if k == 0 else 0.55, lw=0)
    a.text(vals[1] + 3, 2.6 + k * 1.05, f"{vals[1]}%  ({axes} axes)", size=6.2, va="center", color=INK)
a.text(3, 5.2 + 0.5, "≈ 0", size=6.2, va="center")
a.set_yticks(np.arange(3) * 2.6 + 0.5, lab); a.invert_yaxis(); a.set_xlim(0, 110)
a.set_xticks([0, 50, 100]); a.set_xlabel("% of replicate (K562)", size=6.6, labelpad=1)
a.tick_params(axis="y", length=0)
W.text(x + 1.2, y + 1.3, "concentrated in coherent programmes", size=6.6, color=MUTED)

# (ii) two routes
x, y = PX[1], PY[0]; sub(x, y, "Two routes")
cx, cy = x + 5.5, y + 9.6                                 # shared programme: members respond alike, act alike
for dx, dy in ((-1.6, 1.4), (1.6, 1.4), (0, -1.4)):
    W.add_patch(Circle((cx + dx, cy + dy), 1.05, fc=C["RPE1"], ec="white", lw=0.8))
W.add_patch(Circle((cx, cy + 0.45), 3.4, fill=False, ec=C["RPE1"], lw=0.9, ls=(0, (2, 1.5))))
W.text(cx, y + 3.6, "shared programme:\nrespond alike,\nact alike when lost", size=6.4, ha="center", va="center")
sx, sy = x + 15.5, y + 10.2                               # self-loop: HSPA5 knockdown induces the UPR
W.add_patch(FancyBboxPatch((sx - 3.0, sy - 1.1), 6.0, 2.2, boxstyle="round,pad=0,rounding_size=0.8",
                           fc="white", ec=INK, lw=0.9))
W.text(sx, sy, "HSPA5", size=6.8, weight="bold", ha="center", va="center")
W.add_patch(FancyArrowPatch((sx + 2.6, sy + 1.2), (sx - 2.6, sy + 1.2), connectionstyle="arc3,rad=1.1",
                            arrowstyle="-|>", mutation_scale=8, color=UP, lw=1.3))
W.text(sx, sy + 5.4, "UPR ↑", size=6.8, ha="center", color=INK, weight="bold")
W.text(sx, y + 3.6, "self-loop:\nthe programme senses\nits own loss", size=6.4, ha="center", va="center")

# (iii) sign
x, y = PX[0], PY[1]; sub(x, y, "Sign depends on the programme")
rows = [("proteasome", UP, "↑", "induced when a subunit is lost,\nin all four readouts"),
        ("small ribosomal subunit", DOWN, "↓", "falls together,\nin both human lines")]
for k, (n, colr, arr, t) in enumerate(rows):
    yy = y + 12.4 - k * 6.0
    W.text(x + 2.6, yy, arr, size=17, color=colr, weight="bold", ha="center", va="center")
    W.text(x + 4.6, yy + 1.0, n, size=7.4, weight="bold", va="center")
    W.text(x + 4.6, yy - 1.4, t, size=6.5, va="center", color=MUTED)
W.text(x + 1.2, y + 1.3, "not conserved across species", size=6.6, color=MUTED)

# (iv) benchmark (K562, 10 axes removed, % of replicate)
x, y = PX[1], PY[1]; sub(x, y, "Annotation beats expression")
a = inset(x, y, l=0.30, w=0.58)
B = [("linear (expr.)", 0, NULL), ("kNN (row)", 21, TEAL), ("GO ridge", 67, INK), ("MLP, knowledge", 69, INK),
     ("MLP + row", 65, "#6b7680")]
a.barh(range(len(B)), [b[1] for b in B], color=[b[2] for b in B], height=0.72, lw=0)
for k, b in enumerate(B): a.text(b[1] + 2, k, f"{b[1]}%", size=6.0, va="center")
a.set_yticks(range(len(B)), [b[0] for b in B]); a.invert_yaxis(); a.set_xlim(0, 100); a.set_xticks([0, 50, 100])
a.set_xlabel("% of replicate (K562, 10 axes)", size=6.6, labelpad=1); a.tick_params(axis="y", length=0)
W.text(x + 1.2, y + 1.3, "report skill by programme and vs. a GO baseline", size=6.6, color=MUTED)

W.text(119, 0.9, "Not seen for genes whose loss the cell absorbs, or for drugs.", size=7, color=MUTED, ha="right")
for ext in ("png", "pdf"): fig.savefig(OUT / f"graphical_abstract.{ext}", dpi=300)
print("wrote figures/graphical_abstract")
