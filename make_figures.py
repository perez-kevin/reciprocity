"""Figures for the reciprocity paper, from results/*.json only (no recomputation).

Run: python3 -I make_figures.py   -> figures/fig1..fig4 (.png, .pdf)
"""
import csv, json, pathlib, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent
R = HERE / "results"
OUT = HERE / "figures"; OUT.mkdir(exist_ok=True)
SGD = HERE / "data/raw/sgd/SGD_features.tab"

INK, MUTED, GRID, NULL = "#1f2933", "#5b6670", "#d9dde1", "#9aa3ab"
# validated categorical order (dataviz-validated); one hue per dataset, fixed
C = {"yeast": "#2a78d6", "K562": "#eb6834", "RPE1": "#1baf7a", "yeast protein": "#eda100",
     "transcript → protein": "#e87ba4", "worm": "#7353c4"}
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 8.2, "axes.titleweight": "bold", "axes.labelsize": 7.3,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.6, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a949c",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.6,
    "axes.titlelocation": "left", "axes.labelcolor": INK, "text.color": INK, "axes.axisbelow": True,
    "pdf.fonttype": 42,
})
J = lambda f: json.load(open(R / f))
name = {}
for r in csv.reader(open(SGD), delimiter="\t"):
    if len(r) > 4 and r[3]: name[r[3]] = r[4] or r[3]

def shade_(c, f):
    c = np.array(matplotlib.colors.to_rgb(c)); return tuple(1 - f * (1 - c))

def panel(ax, letter):
    ax.text(-0.02, 1.06, letter, transform=ax.transAxes, size=10, weight="bold", ha="right", va="bottom")

def save(fig, stem):
    for ext in ("png", "pdf"): fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig); print("wrote", stem)

# ---------------------------------------------------------------- data
yeast, k562, rpe1 = J("yeast_deleteome.json"), J("human_replogle_K562ess.json"), J("human_replogle_RPE1.json")
prot = J("yeast_proteome.json")
SETS = {"yeast": yeast, "K562": k562, "RPE1": rpe1,
        "yeast protein": prot["proteome_rows"], "transcript → protein": prot["transcript_rows"], "worm": J("worm_wps.json")}
def col(rows, k): return np.array([o[k] for o in rows], float)
def ci(v):  # bootstrap 95% CI of the mean
    rng = np.random.default_rng(0); v = v[np.isfinite(v)]
    b = rng.choice(v, (2000, len(v))).mean(1); return np.percentile(b, [2.5, 97.5])

# ================================================================ Figure 1: concept and main result
fig = plt.figure(figsize=(7.2, 11.5))
gs = fig.add_gridspec(5, 2, width_ratios=[1, 1.35], height_ratios=[0.64, 0.85, 0.8, 1, 1], hspace=0.55, wspace=0.35)
gsE = gs[2, :].subgridspec(1, 4, wspace=1.7)

# a: the datasets
DATA = [("Yeast", "deletion (KO) strains", "microarray", "1,464 KO strains\n× 6,112 transcripts", "Kemmeren et al. [6]"),
        ("Yeast", "deletion (KO) strains", "mass spectrometry", "4,550 KO strains\n× 1,850 proteins", "Messner et al. [32]"),
        ("Human K562", "CRISPRi knockdowns", "single-cell RNA-seq\n(Perturb-seq)", "1,792 knockdowns\n× 7,079 genes", "Replogle et al. [7]"),
        ("Human RPE1", "CRISPRi knockdowns", "single-cell RNA-seq\n(Perturb-seq)", "2,065 knockdowns\n× 7,079 genes", "Replogle et al. [7]"),
        ("C. elegans", "whole-animal RNAi", "bulk 3′ RNA-seq\n(Worm Perturb-Seq)", "629 knockdowns\n× 6,567 genes", "Zhang et al. [26]")]
ax = fig.add_subplot(gs[0, :]); b_ = ax.get_position(); ax.set_position([0.04, b_.y0 - 0.03, 0.95, b_.height])   # full width, as panel d
panel(ax, "a"); ax.set_axis_off(); ax.set_xlim(0, 72); ax.set_ylim(0, 13)
for k, (org, pert, read, size, src) in enumerate(DATA):
    x = k * 14.5
    ax.add_patch(Rectangle((x, 0), 13.6, 13, fc="white", ec=GRID, lw=0.8))
    ax.text(x + 0.6, 12.4, org, size=7.6, weight="bold", va="top", style="italic" if org == "C. elegans" else "normal")
    ax.text(x + 0.6, 10.5, pert, size=6.4, va="top")
    ax.text(x + 0.6, 8.9, read, size=6.4, va="top", color=MUTED, linespacing=1.1)
    ax.text(x + 0.6, 5.7, size, size=6.4, va="top", weight="bold", linespacing=1.1)
    ax.text(x + 0.6, 2.2, src, size=5.8, va="top", color=MUTED, style="italic")
ax.set_title("Five perturbation atlases", loc="left", pad=8)

# b: schematic
ax = fig.add_subplot(gs[1, 0]); panel(ax, "b"); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
rng = np.random.default_rng(3); H = rng.normal(0, 1, (8, 8))
for i in range(8):
    for j in range(8):
        v = np.tanh(H[i, j] / 1.5)
        ax.add_patch(Rectangle((1 + j * 0.8, 1.6 + i * 0.8), 0.76, 0.76, color=plt.cm.RdBu_r(0.5 + 0.38 * v), lw=0))
gi = 5  # gene g: its row (i = 5) and its column (j = 5)
ax.add_patch(Rectangle((1, 1.6 + gi * 0.8), 6.4, 0.8, fill=False, ec=C["K562"], lw=1.8))
ax.add_patch(Rectangle((1 + gi * 0.8, 1.6), 0.8, 6.4, fill=False, ec=C["yeast"], lw=1.8))
ax.text(4.2, 8.35, "perturbations (columns)", ha="center", size=6.8, color=MUTED)
ax.text(0.55, 4.8, "measured genes (rows)", rotation=90, ha="center", va="center", size=6.8, color=MUTED)
ax.text(7.6, 1.6 + gi * 0.8 + 0.4, "row of g:\nhow g responds\nto other perturbations", size=6.2, va="center", color=C["K562"])
ax.text(1 + gi * 0.8 + 0.4, 1.05, "column of g: what perturbing g does", size=6.2, ha="center", va="top", color=C["yeast"])
ax.add_patch(FancyArrowPatch((7.45, 5.85), (5.85, 1.45), connectionstyle="arc3,rad=-0.5", arrowstyle="-|>",
                             mutation_scale=9, color=INK, lw=1.0))
ax.text(8.25, 3.1, "predicts?", size=7, weight="bold", ha="left")
ax.set_title("Each gene appears twice", loc="left", pad=8)

# c: the test, in words
ax = fig.add_subplot(gs[1, 1]); panel(ax, "c"); ax.set_axis_off()
steps = [("1", "Hold out a perturbation g (10-fold)."),
         ("2", "Find training perturbations h whose rows resemble g's row\n(correlation over training columns only)."),
         ("3", "Predict g's column as the similarity-weighted mean\nof the 150 most similar training columns."),
         ("4", "Mask g and genes within 10 kb (yeast) or 50 kb (human),\nor g's operon and genes within 1 kb (worm)."),
         ("5", "Remove the top K shared axes (stress, growth) from\nprediction and measurement; score the gene-specific part."),
         ("0", "Control: the same prediction from 150 random perturbations.")]
for k, (n, t) in enumerate(steps):
    y = 0.97 - k * 0.22
    ax.text(0.0, y, n, transform=ax.transAxes, size=7, weight="bold", color="white", ha="center", va="center",
            bbox=dict(boxstyle="circle,pad=0.25", fc=NULL if n == "0" else INK, ec="none"))
    ax.text(0.06, y, t, transform=ax.transAxes, size=6.8, va="center", linespacing=1.35)
ax.set_title("The test", loc="left", pad=8)

# g, h: worked examples (held out, predicted from the row)
for k, (f, lab, colr, title) in enumerate((("example_replogle_RPE1_HSPA5.json", "e", C["RPE1"], "HSPA5 knockdown (RPE1): a self-loop"),
                                           ("example_yeast_MRT4.json", "f", C["yeast"], "MRT4 deletion (yeast): via similar genes"))):
    ex = json.load(open(R / f)); ax = fig.add_subplot(gs[4, k]); panel(ax, "gh"[k])
    m, pr, mod = np.array(ex["measured"]), np.array(ex["predicted"]), np.array(ex["in_module"], bool)
    ax.scatter(pr[~mod], m[~mod], s=2, color=NULL, alpha=0.4, lw=0, label="other genes")
    ax.scatter(pr[mod], m[mod], s=9, color=colr, lw=0, label="its module (50 most similar rows)")
    top = np.argsort(-(pr / pr.std()) * (m / m.std()))[:4]        # genes that carry the correlation
    mid = (pr.min() + pr.max()) / 2
    for n_, i in enumerate(top):
        left = pr[i] > mid                     # label on the side facing the centre, so it stays inside the axes
        ax.annotate(ex["labels"][i], (pr[i], m[i]), size=5.6, xytext=(-4 if left else 4, 4 - 10 * n_ % 20),
                    textcoords="offset points", color=INK, ha="right" if left else "left")
    ax.axhline(0, color=INK, lw=0.5); ax.axvline(0, color=INK, lw=0.5)
    ax.set_xlabel("predicted from the gene's row"); ax.set_ylabel("measured (10 axes removed)")
    ax.text(0.03, 0.97, f"r = {ex['r_10axes']:.2f}; module carries {ex['module_share']:.0%} of it\nclosest rows: " + ", ".join(ex["neighbours"][:4]),
            transform=ax.transAxes, va="top", size=6.0, color=MUTED)
    ax.legend(loc="lower right", markerscale=1.5, handletextpad=0.2, fontsize=5.8)
    ax.set_title(title, loc="left", pad=8)

# d: the top shared axes, named from GO enrichment of their top-loading genes (results/shared_axes.json)
SA = J("shared_axes.json")
AXLAB = {"yeast": ["growth vs stress (ESR)", "respiration vs cell wall", "mating vs amino-acid starvation",
                   "Ty elements vs respiration", "NAD synthesis"],
         "replogle_K562ess": ["ribosomal proteins", "chaperones, nucleolus", "mitochondrial transcripts",
                              "splicing", "interferon, proteostasis"],
         "replogle_RPE1": ["proliferation vs p53 / stress", "proteotoxic stress vs ribosome", "ribosome vs mitochondria",
                           "heat shock vs integrated stress", "ER stress (UPR)"],
         "worm": ["immunity vs proteasome", "translation vs fatty acids", "cuticle vs UPR, mitophagy",
                  "immunity vs germline", "mitochondria vs ribosome"]}
for k, (lab, w) in enumerate((("yeast", "yeast"), ("K562", "replogle_K562ess"), ("RPE1", "replogle_RPE1"), ("worm", "worm"))):
    ax = fig.add_subplot(gsE[k])
    if k == 0:                                    # letter left of the tick labels, in line with a
        p_ = ax.get_position(); fig.text(0.021, p_.y1 + 0.06 * p_.height, "d", size=10, weight="bold", ha="right", va="bottom")
    v = np.array([a_["var"] for a_ in SA[w]["axes"]]) * 100
    ax.barh(np.arange(10), v, 0.72, color=[C[lab]] * 5 + [shade_(C[lab], 0.4)] * 5, lw=0)
    ax.set_yticks(range(10), [f"{i + 1}  {AXLAB[w][i]}" if i < 5 else str(i + 1) for i in range(10)], size=5.6)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of variance"); ax.set_xlim(0, 26)
    ax.text(0.97, 0.06, f"top 10: {SA[w]['var_top10']:.0%}", transform=ax.transAxes, ha="right", size=6.0, color=MUTED)
    ax.set_title(f"{lab}: shared axes", loc="left", pad=6, size=7.6)

# e: mean r by dataset and axes removed
ax = fig.add_subplot(gs[3, 0]); panel(ax, "e")
Ks = (0, 3, 10); xs = np.arange(3)
for d, (lab, rows) in enumerate(SETS.items()):
    m = [col(rows, f"pc{K}").mean() for K in Ks]
    lo_hi = np.array([ci(col(rows, f"pc{K}")) for K in Ks])
    off = (d - 2.5) * 0.09
    ax.errorbar(xs + off, m, yerr=[np.array(m) - lo_hi[:, 0], lo_hi[:, 1] - np.array(m)], fmt="o-", ms=4,
                color=C[lab], lw=1.2, capsize=0, elinewidth=1, label=lab, mec="white", mew=0.6)
rnd = np.concatenate([col(rows, "rand_pc10") for rows in SETS.values()])
ax.axhline(0, color=INK, lw=0.6)
ax.scatter([2.42], [rnd.mean()], marker="D", s=16, color=NULL, zorder=3)
ax.text(2.42, rnd.mean() - 0.012, "random\n(all sets)", size=5.8, color=MUTED, ha="center", va="top")
ax.set_xticks(xs, ["none", "3", "10"]); ax.set_xlabel("shared axes removed")
ax.set_ylabel("mean r per perturbation")
ax.set_xlim(-0.4, 2.7); ax.set_ylim(-0.03, 0.135)
ax.legend(loc="upper right", handlelength=1.0, borderaxespad=0.1, fontsize=5.4)
ax.set_title("Reciprocity, six readouts", loc="left", pad=8)

# f: per-perturbation distributions after 10 axes
ax = fig.add_subplot(gs[3, 1]); panel(ax, "f")
bins = np.linspace(-0.6, 0.8, 57)
for lab in ("yeast", "K562", "RPE1", "worm"):
    v = col(SETS[lab], "pc10"); ax.hist(v, bins, histtype="step", color=C[lab], lw=1.4, density=True, label=lab)
rv = np.concatenate([col(SETS[l], "rand_pc10") for l in ("yeast", "K562", "RPE1", "worm")])
ax.hist(rv, bins, color=NULL, alpha=0.35, density=True, label="random predictor", lw=0)
ax.axvline(0, color=INK, lw=0.6)
ax.set_xlabel("per-perturbation r after removing 10 shared axes"); ax.set_ylabel("density")
ax.legend(loc="upper left", handlelength=1.2, fontsize=5.4)
n_hi = {l: int((col(SETS[l], "pc10") > 0.2).sum()) for l in ("yeast", "K562", "RPE1", "worm")}
r_hi = {l: int((col(SETS[l], "rand_pc10") > 0.2).sum()) for l in ("yeast", "K562", "RPE1", "worm")}
ax.text(0.98, 0.52, "r > 0.2, real vs random\n" + "\n".join(f"{l}: {n_hi[l]} vs {r_hi[l]}" for l in n_hi),
        transform=ax.transAxes, ha="right", va="top", size=5.6, color=MUTED)
ax.set_title("A heavy right tail, absent for random predictions", loc="left", pad=8)
save(fig, "fig1_reciprocity")

# ================================================================ Figure 2: calibration and where it lives
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw=dict(wspace=0.45, hspace=0.6))
axs = axs.flat
ceil = {o["g"]: o for o in J("ceiling_k562.json")}
kg = [o for o in k562 if o["g"] in ceil]
ax = axs[0]; panel(ax, "a")
w = 0.26
for i, K in enumerate(Ks):
    c_ = np.array([ceil[o["g"]][f"ceil_p{K}"] for o in kg]); r_ = col(kg, f"pc{K}"); n_ = col(kg, f"rand_pc{K}")
    ax.bar(i - w, c_.mean(), w, color=INK, label="replicate screen" if i == 0 else None)
    ax.bar(i, r_.mean(), w, color=C["K562"], label="reciprocity" if i == 0 else None)
    ax.bar(i + w, n_.mean(), w, color=NULL, label="random" if i == 0 else None)
    share = (r_.mean() - n_.mean()) / (c_.mean() - n_.mean())
    ax.text(i, c_.mean() + 0.012, f"{share:.0%}", ha="center", size=6.4, weight="bold")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(3), ["none", "3", "10"]); ax.set_xlabel("shared axes removed"); ax.set_ylabel("mean r")
ax.legend(loc="upper right", handlelength=1.0); ax.set_ylim(-0.02, 0.36)
ax.set_title("K562: share of a replicate", loc="left", pad=8)

ax = axs[1]; panel(ax, "b")
cx = np.array([ceil[o["g"]]["ceil_p0"] for o in kg]); ry = col(kg, "pc0")
ax.scatter(cx, ry, s=3, color=C["K562"], alpha=0.35, lw=0)
ax.plot([-0.3, 1], [-0.3, 1], color=MUTED, lw=0.7, ls="--")
ax.set_xlim(-0.3, 1); ax.set_ylim(-0.3, 1)
ax.set_xlabel("replicate r (other screen)"); ax.set_ylabel("reciprocity r")
ax.text(0.97, 0.05, f"n = {len(kg)}\nSpearman {np.corrcoef(np.argsort(np.argsort(cx)), np.argsort(np.argsort(ry)))[0,1]:.2f}",
        transform=ax.transAxes, ha="right", size=6.2, color=MUTED)
ax.set_title("Per target (no axes removed)", loc="left", pad=8)

ax = axs[2]; panel(ax, "c")
for d, (lab, f) in enumerate((("yeast", "enrichment_yeast.json"), ("K562", "enrichment_replogle_K562ess.json"),
                              ("RPE1", "enrichment_replogle_RPE1.json"), ("worm", "enrichment_worm.json"))):
    e = J(f); ex = np.array([o["coh"] - o["null"] for o in e]); rc = np.array([o["recip"] for o in e])
    q = np.quantile(ex, [1 / 3, 2 / 3]); t = np.digitize(ex, q)
    m = [rc[t == i].mean() for i in range(3)]
    ax.plot(np.arange(3) + (d - 1.5) * 0.06, m, "o-", color=C[lab], ms=4, label=lab, mec="white", mew=0.6)
    print(f"  enrichment tertiles {lab}: " + ", ".join(f"{x:.3f}" for x in m))
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(3), ["low", "mid", "high"]); ax.set_xlabel("GO coherence of the gene's module\n(tertile, above its null)")
ax.set_ylabel("reciprocity r\n(10 axes removed)"); ax.legend(loc="upper left", handlelength=1.2)
ax.set_title("Strongest in coherent programmes", loc="left", pad=8)

ax = axs[3]; panel(ax, "d")                    # worm: ceiling from the knockdown's own other replicates
wm = SETS["worm"]; okw = [o for o in wm if np.isfinite(o["rep1_ceil0"])]
for i, K in enumerate(Ks):
    c_, r_, n_ = (col(okw, f"rep1_{x}{K}") for x in ("ceil", "recip", "rand"))
    ax.bar(i - w, c_.mean(), w, color=INK, label="other replicates" if i == 0 else None)
    ax.bar(i, r_.mean(), w, color=C["worm"], label="reciprocity" if i == 0 else None)
    ax.bar(i + w, n_.mean(), w, color=NULL, label="random" if i == 0 else None)
    ax.text(i, c_.mean() + 0.012, f"{(r_.mean() - n_.mean()) / (c_.mean() - n_.mean()):.0%}", ha="center", size=6.4, weight="bold")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(3), ["none", "3", "10"]); ax.set_xlabel("shared axes removed"); ax.set_ylabel("mean r, one replicate as target")
ax.legend(loc="upper right", handlelength=1.0); ax.set_ylim(-0.02, 0.5)
ax.set_title("Worm: share of its own replicates", loc="left", pad=8)
save(fig, "fig2_calibration_programmes")

# ================================================================ Figure 3: direction
DIR = {"yeast": {o["g"]: o["module_shift"] for o in J("direction_yeast.json")},
       "K562": {o["g"]: o["module_shift"] for o in J("direction_replogle_K562ess.json")},
       "RPE1": {o["g"]: o["module_shift"] for o in J("direction_replogle_RPE1.json")},
       "yeast protein": {name.get(o["g"], o["g"]): o["shift"] for o in J("direction_yeast_proteome.json")},
       "worm": {o["g"]: o["module_shift"] for o in J("direction_worm.json")}}
YAA = {"ALA1", "CDC60", "DED81", "GLN4", "GUS1", "GRS1", "HTS1", "ILS1", "KRS1", "MES1", "FRS1", "FRS2",
       "SES1", "THS1", "WRS1", "TYS1", "VAS1", "DPS1", "YHR020W"}
YPROT = re.compile(r"^(PRE\d+|PUP[123]|PRE|SCL1|PBA1|RPN\d+|RPT\d|SEM1|POC4|IRC25|ADD66|UMP1|BLM10|ECM29)$")
CLASSES = [  # (label, predicate on gene symbol)
    ("proteasome", lambda g: bool(re.match(r"^PSM[ABCD]\d+$", g) or YPROT.match(g))),
    ("ER translocation, glycosylation\nand chaperones (UPR)", lambda g: g in {"HSPA5", "HSP90B1", "HYOU1", "DDOST", "RPN1", "RPN2", "STT3A",
        "DAD1", "OSTC", "OST4", "SEC61A1", "SEC61B", "SEC61G", "SEC63", "SRPRA", "SRPRB", "SRP54", "SRP19", "SRP68", "SRP72",
        "SRP14", "SRP9", "SSR1", "SSR2", "SSR3", "SSR4", "SPCS2", "SPCS3", "DERL2", "SEL1L", "CALR", "SEC16A", "SLC35B1"}),
    ("aminoacyl-tRNA synthetases", lambda g: bool(re.match(r"^[A-Z]ARS$|^[a-z]ars-\d$", g) or g in {"EPRS", "QARS", "NARS"} or g in YAA)),
    ("respiratory chain\n(complexes I–IV)", lambda g: bool(re.match(r"^(NDUF[ABSCV]\d+|SDH[ABCD]|UQCR\w*|CYC1|COX\d+[A-C]?\d?"
        r"|nuo-\d|nduf-\d+|gas-1|mev-1|sdh[ab]-\d|isp-1|cyc-1|ucr-[\d.]+|ctc-\d)$", g))),
    ("fatty-acid synthesis,\nelongation, desaturation (worm)", lambda g: bool(re.match(r"^(elo-\d+|fat-\d|pod-2|fasn-1|mlcd-1)$", g))),
    ("amino-acid biosynthesis\n(yeast, Gcn4 targets)", lambda g: bool(re.match(r"^(ARG|LEU|LYS|ILV|HIS|TRP|ARO|MET|SER|THR|GCV)\d+$", g))),
    ("translation initiation (EIF2/3)", lambda g: bool(re.match(r"^EIF(3[A-M]|2S[123]|2B[1-5])$", g))),
    ("small ribosomal subunit", lambda g: bool(re.match(r"^RPS\d+[A-Z]?$|^RPSA$", g))),
    ("large ribosomal subunit", lambda g: bool(re.match(r"^RPL\d+[A-Z]?$|^RPLP\d$", g))),
    ("mitochondrial ribosome", lambda g: bool(re.match(r"^MRP[LS]\d+$", g))),
]
fig = plt.figure(figsize=(7.2, 9.6))
gs3 = fig.add_gridspec(3, 2, height_ratios=[1.9, 1, 1], hspace=0.62, wspace=0.95)
ax = fig.add_subplot(gs3[0, :]); panel(ax, "a")
ylab = []; rng = np.random.default_rng(1)
ORDER = ["yeast", "yeast protein", "K562", "RPE1", "worm"]
for ci_, (lab, pred) in enumerate(CLASSES):
    y0 = len(CLASSES) - 1 - ci_; ylab.append((y0, lab))
    ns = []
    for d, ds in enumerate(ORDER):
        v = np.array([s for g, s in DIR[ds].items() if pred(g)])
        ns.append(str(len(v)) if len(v) >= 3 else "–")
        if len(v) < 3: continue
        yy = y0 - (d - 2) * 0.16
        ax.scatter(v, yy + rng.uniform(-0.04, 0.04, len(v)), s=6, color=C[ds], alpha=0.55, lw=0)
        ax.plot([np.median(v)] * 2, [yy - 0.07, yy + 0.07], color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(7.05, y0, "n = " + " / ".join(ns), size=5.2, color=MUTED, va="center", ha="right")
ax.axvline(0, color=INK, lw=0.7)
ax.set_yticks([y for y, _ in ylab], [l for _, l in ylab]); ax.grid(axis="y", visible=False)
ax.set_xlim(-6.3, 7.1); ax.set_xlabel("module shift in the gene's own perturbation (SD units)\n"
                                       "module = the 50 genes whose response rows are most like the perturbed gene's")
ax.text(-6.1, len(CLASSES) - 0.35, "← module goes down: co-loss", size=6.8, color=MUTED)
ax.text(6.9, len(CLASSES) - 0.35, "module goes up: compensation →", size=6.8, color=MUTED, ha="right")
hs = [plt.Line2D([], [], marker="o", ls="", ms=4, color=C[d], label=d) for d in ORDER]
hs.append(plt.Line2D([], [], color=INK, lw=1.6, label="median"))
ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=6, handletextpad=0.3, columnspacing=1.0)
ax.set_ylim(-0.6, len(CLASSES) - 0.1)
ax.set_title("Programme classes (gene-name groups)", loc="left", pad=20)

# b-e: curated complexes (CORUM, Complex Portal), shift in members' own perturbations beyond strength-matched others
CXF = [("yeast", "complexes_yeast.json", "yeast transcripts, Complex Portal"),
       ("yeast protein", "complexes_yeast_proteome.json", "yeast proteins, Complex Portal"),
       ("K562", "complexes_replogle_K562ess.json", "K562, CORUM"),
       ("RPE1", "complexes_replogle_RPE1.json", "RPE1, CORUM")]
short = lambda c: re.sub(r"\s*\[(CORUM|CPX)[^\]]*\]", "", c).replace(", cytoplasmic", "").replace("complex", "cx")[:34]
for k, (ds, f, title) in enumerate(CXF):
    ax = fig.add_subplot(gs3[1 + k // 2, k % 2]); panel(ax, "bcde"[k])
    rows = json.load(open(R / f)); ind = [r for r in rows if r["independent"]]
    up = sorted([r for r in ind if r["specific"] > 0], key=lambda r: -r["specific"])
    dn = sorted([r for r in ind if r["specific"] < 0], key=lambda r: r["specific"])
    show = up[:5][::-1] + dn[:5][::-1]
    y = np.arange(len(show))
    ax.barh(y, [r["specific"] for r in show], color=[C[ds] if r["specific"] > 0 else NULL for r in show], height=0.62)
    ax.set_yticks(y, [f'{short(r["complex"])} ({r["n_pert"]})' for r in show], size=5.8)
    ax.axvline(0, color=INK, lw=0.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("shift beyond matched knockdowns (SD)", size=6.4)
    ax.set_title(f"{title}: {len(up)} up, {len(dn)} down", loc="left", pad=6, size=7.2)
fig.text(0.01, 0.548, "Curated complexes (independent, FDR < 5%): does the rest of the complex move when one member is perturbed?", size=8.0, weight="bold")
save(fig, "fig3_direction")

# ================================================================ Figure S3: controls
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.6, width_ratios=[0.9, 1.1, 1.1]))
ax = axs[0]; panel(ax, "a")
for i, (lab, f) in enumerate((("K562", "composition_replogle_K562ess.json"), ("RPE1", "composition_replogle_RPE1.json"))):
    a = np.array(list(J(f)["reciprocity"].values()))
    for k, (v, c_, l) in enumerate(((a[:, 0], C[lab], "raw"), (a[:, 1], C[lab], "cell cycle removed"), (a[:, 2], NULL, "random"))):
        ax.bar(i + (k - 1) * 0.27, v.mean(), 0.25, color=c_, alpha=0.5 if k == 0 else 1.0, lw=0)
        ax.text(i + (k - 1) * 0.27, max(v.mean(), 0) + 0.004, ["raw", "−cc", "rnd"][k], ha="center", size=5.8, color=MUTED)
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks([0, 1], ["K562", "RPE1"]); ax.set_ylabel("mean r")
ax.set_title("Cell-cycle control", loc="left", pad=8)

ax = axs[1]; panel(ax, "b")
cc = J("composition_replogle_RPE1.json")["direction"]; raw = DIR["RPE1"]
ks = [k for k in cc if k in raw]; x = np.array([raw[k] for k in ks]); y = np.array([cc[k] for k in ks])
prolif = np.array([bool(re.match(r"^(MCM\d|POL[ADE]\d?|GINS\d|RFC\d|HAUS\d|TUBG|TUBGCP\d|CDC45|PCNA|RRM[12]|SMC[1-6])", k)) for k in ks])
ax.scatter(x[~prolif], y[~prolif], s=3, color=C["RPE1"], alpha=0.35, lw=0, label="other targets")
ax.scatter(x[prolif], y[prolif], s=9, color=INK, lw=0, label="replication / centrosome")
ax.plot([-5, 7], [-5, 7], color=MUTED, lw=0.7, ls="--"); ax.axhline(0, color=INK, lw=0.5); ax.axvline(0, color=INK, lw=0.5)
ax.set_xlabel("module shift, raw"); ax.set_ylabel("module shift, cell cycle removed")
ax.legend(loc="upper left", handlelength=1, markerscale=1.5)
ax.text(0.97, 0.04, f"r = {np.corrcoef(x, y)[0, 1]:.2f}", transform=ax.transAxes, ha="right", size=6.4, color=MUTED)
ax.set_title("RPE1 direction, before vs after", loc="left", pad=8)

ax = axs[2]; panel(ax, "c")
labs = ["yeast protein", "transcript → protein"]
for i, lab in enumerate(labs):
    rows = SETS[lab]
    for k, K in enumerate(Ks):
        v = col(rows, f"pc{K}"); lo, hi = ci(v)
        ax.errorbar(k + (i - 0.5) * 0.16, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", ms=4,
                    color=C[lab], mec="white", mew=0.6, label=lab if k == 0 else None)
    rv = col(rows, "rand_pc10"); ax.scatter(2.35 + i * 0.1, rv.mean(), marker="D", s=12, color=NULL)
ax.text(2.4, -0.006, "random", size=5.8, color=MUTED, ha="center")
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(3), ["none", "3", "10"]); ax.set_xlabel("shared axes removed")
ax.set_ylabel("mean r"); ax.legend(loc="upper right", handlelength=1); ax.set_ylim(-0.01, 0.07); ax.set_xlim(-0.4, 2.6)
ax.set_title("Yeast proteomes", loc="left", pad=8)
save(fig, "figS3_controls")

# ================================================================ Figure 4: benchmark stratification
from matplotlib.colors import to_rgb
def shade(c, f): c = np.array(to_rgb(c)); return tuple(1 - f * (1 - c))
MOD = ["linear", "knn", "go", "depmap", "mlp_know", "mlp_all"]
MLAB = ["linear\n(expr.)", "kNN\n(row)", "GO\nridge", "DepMap/GI\nridge", "MLP\nknowl.", "MLP\n+row"]
fig, axs = plt.subplots(5, 2, figsize=(7.2, 11.8), gridspec_kw=dict(hspace=0.8, wspace=0.28))
for r_, (lab, w) in enumerate((("K562", "replogle_K562ess"), ("RPE1", "replogle_RPE1"), ("yeast", "yeast"),
                               ("yeast protein", "yeast_proteome"), ("worm", "worm"))):
    B = J(f"benchmark_{w}.json")
    for c_, K in enumerate((0, 10)):
        ax = axs[r_, c_]; panel(ax, "abcdefghij"[2 * r_ + c_])
        for i, m in enumerate(MOD):
            for t in range(3):
                v = np.array([o[f"{m}_r{K}"] for o in B if o["coh_tertile"] == t], float); v = v[np.isfinite(v)]
                if not len(v): continue                  # worm: no genome-wide co-essentiality or GI map
                lo, hi = ci(v)
                ax.bar(i + (t - 1) * 0.27, v.mean(), 0.25, color=shade(C[lab], (0.35, 0.65, 1.0)[t]), lw=0,
                       label=["low GO coherence", "mid", "high"][t] if i == 0 else None)
                ax.plot([i + (t - 1) * 0.27] * 2, [lo, hi], color=INK, lw=0.6)
        if lab == "worm":
            ax.text(3, 0.015, "none for\nthe worm", ha="center", va="bottom", size=5.6, color=MUTED)
        if lab == "K562":
            cl = {o["g"]: o for o in J("ceiling_k562.json")}
            rep = np.mean([cl[o["g"]][f"ceil_p{K}"] for o in B if o["g"] in cl])
            ax.axhline(rep, color=MUTED, lw=0.8, ls="--")
            ax.text(-0.45, rep * 1.03, "replicate screen", ha="left", va="bottom", size=5.8, color=MUTED)
        if (R / f"benchmark_{w}_shuffled.json").exists():
            S = J(f"benchmark_{w}_shuffled.json")
            for i, m in enumerate(MOD[2:], start=2):
                if not np.isfinite([o[f"{m}_r{K}"] for o in S]).any(): continue
                ax.scatter(i + 0.38, np.nanmean([o[f"{m}_r{K}"] for o in S]), marker="D", s=9, color=NULL, zorder=3,
                           label="features shuffled" if i == 2 else None)
        ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(6), MLAB, size=6.0)
        ax.set_ylabel("mean r, held-out perturbation"); ax.grid(axis="x", visible=False)
        ax.set_title(f"{lab}, {'all genes' if K == 0 else '10 shared axes removed'}", pad=8)
        if r_ == 4 and c_ == 0:
            h = [Rectangle((0, 0), 1, 1, color=shade(MUTED, f), lw=0) for f in (0.35, 0.65, 1.0)]
            h.append(plt.Line2D([], [], marker="D", ms=3.5, color=NULL, lw=0))
            fig.legend(h, ["low GO coherence", "mid", "high", "knowledge features shuffled across targets (K562, yeast, worm)"],
                       loc="lower center", bbox_to_anchor=(0.5, 0.035), handlelength=1, ncol=4)
yl = (min(a.get_ylim()[0] for a in axs.flat), max(a.get_ylim()[1] for a in axs.flat))
for a in axs.flat: a.set_ylim(*yl)          # one y scale for all eight panels
save(fig, "fig4_benchmark")

# ================================================================ Figure S1: QC, effect on own target and size of each perturbation's effect
QC = J("qc_own_effect.json")
fig = plt.figure(figsize=(7.2, 6.2))
go = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.5)
gq = go[0].subgridspec(1, 2, width_ratios=[1.45, 1], wspace=0.35)
ax = fig.add_subplot(gq[0, 0]); panel(ax, "a")
order = ["yeast", "K562", "RPE1", "worm"]
for i, lab in enumerate(order):
    v = np.clip(np.array(QC[lab]["z"], float), -30, 6)
    ax.scatter(np.random.default_rng(i).uniform(-0.3, 0.3, len(v)) + i, v, s=2.5, color=C[lab], alpha=0.35, lw=0)
    ax.plot([i - 0.34, i + 0.34], [np.median(v)] * 2, color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(i, 7.6, f"{np.mean(v < -2):.0%}\nbelow −2 SD", ha="center", size=6.0, weight="bold", va="center")
ax.axhline(-2, color=MUTED, lw=0.7, ls="--"); ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(range(4), [f"{l}\nn = {len(QC[l]['z'])}" for l in order])
ax.grid(axis="x", visible=False); ax.set_xlim(-0.6, 3.6)
ax.set_ylim(-31.5, 10); ax.set_ylabel("target in its own profile\n(SD of the profile; clipped at −30)")
ax.set_title("Effect on its own target (black bars: medians)", loc="left", pad=8)

ax = fig.add_subplot(gq[0, 1]); panel(ax, "b")
bins = np.linspace(0, 1.2, 49)
for lab in ("K562", "RPE1"):
    f = np.clip(np.array(QC[lab]["fold_expr"], float), 0, 1.2)
    ax.hist(f, bins, histtype="step", lw=1.4, color=C[lab], label=f"{lab}: median {np.median(f):.2f}")
ax.axvline(1, color=INK, lw=0.6); ax.set_xlabel("target expression remaining\n(fraction of control)")
ax.set_ylabel("knockdowns"); ax.legend(loc="upper right", handlelength=1.2)
ax.set_title("CRISPRi knockdown (Replogle et al.)", loc="left", pad=8)
ES = J("effect_size.json")
ax = fig.add_subplot(go[1]); panel(ax, "c")
order = ["yeast", "yeast protein", "K562", "RPE1", "worm"]
for i, lab in enumerate(order):
    o = ES[lab]; v = np.array(o["n"], float) + 1
    x0 = i - 0.12 if "ctrl" in o else i
    ax.scatter(np.random.default_rng(i).uniform(-0.2, 0.2, len(v)) + x0, v, s=2.5, color=C[lab], alpha=0.35, lw=0)
    ax.plot([x0 - 0.24, x0 + 0.24], [np.median(v)] * 2, color=INK, lw=1.6, solid_capstyle="butt")
    if "ctrl" in o:
        c = np.array(o["ctrl"], float) + 1
        ax.scatter(np.random.default_rng(10 + i).uniform(-0.07, 0.07, len(c)) + i + 0.3, c, s=2.5, color=NULL, alpha=0.6, lw=0)
        ax.plot([i + 0.2, i + 0.4], [np.median(c)] * 2, color=INK, lw=1.2, solid_capstyle="butt")
        extra = f"\n{np.mean(np.array(o['n']) > np.percentile(o['ctrl'], 95)):.0%} > control 95th pct"
    else:
        extra = ""
    ax.text(i, 2.2e4, f"median {np.median(o['n']):.0f} of {o['measured']:,}{extra}", ha="center", va="top", size=6.0)
ax.set_yscale("log"); ax.set_ylim(0.8, 3e4)
RULE = {"yeast": "p < 0.05, FC > 1.7", "yeast protein": "|z| > 3 vs other strains", "K562": "|z| > 3 vs controls",
        "RPE1": "|z| > 3 vs controls", "worm": "|z| > 3 vs empty vector"}
ax.set_xticks(range(5), [f"{l}\n{RULE[l]}" for l in order])
ax.grid(axis="x", visible=False); ax.set_xlim(-0.6, 4.6)
ax.set_ylabel("genes changed per perturbation (+1)")
ax.set_title("How much each perturbation changes (grey: control profiles scored the same way)", loc="left", pad=8)
save(fig, "figS1_qc")

# ================================================================ Figure S2: limits and extensions (explore/)
fig = plt.figure(figsize=(7.2, 6.0))
gx = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.75)
Q1 = J("explore_q1.json")
ax = fig.add_subplot(gx[0, 0]); panel(ax, "a")
for lab in ("yeast", "K562", "RPE1", "worm"):
    b = Q1[lab]["genes changed"]["bins"]; x = np.arange(1, 6)
    ax.plot(x, [r["recip10"] for r in b], "-o", color=C[lab], ms=3.5, lw=1.6, label=lab)
    ax.plot(x, [r["rand10"] for r in b], "--", color=C[lab], lw=0.9, alpha=0.7)
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(1, 6), ["1", "2", "3", "4", "5"])
ax.set_xlabel("fifth by genes changed\n(1 = fewest)"); ax.set_ylabel("reciprocity r (10 axes)")
ax.legend(loc="upper left", handlelength=1.2, fontsize=6); ax.set_title("Any effect size", loc="left", pad=8)

Q3 = J("explore_q3.json"); ax = fig.add_subplot(gx[0, 1]); panel(ax, "b")
edges = [0, 0.2, 0.3, 0.4, 0.5, 0.7]
for key, lab_, col in (("unperturbed", "never perturbed", NULL), ("positive_control", "essential, held out", C["K562"])):
    sm = np.array([o["sim"] for o in Q3[key]]); pc = np.array([o["pc10"] for o in Q3[key]])
    xs, ys, es = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sm >= lo) & (sm < hi)
        if m.sum() >= 15: xs.append((lo + hi) / 2); ys.append(pc[m].mean()); es.append(pc[m].std() / np.sqrt(m.sum()))
    ax.errorbar(xs, ys, es, fmt="-o", color=col, ms=3.5, lw=1.6, capsize=0, label=lab_)
ax.axhline(0, color=INK, lw=0.6); ax.set_xlabel("similarity to training rows\n(mean of nearest 150)")
ax.set_ylabel("r on genome-wide screen (10 axes)"); ax.legend(loc="upper left", fontsize=6, handlelength=1.2)
ax.set_title("K562: unperturbed genes", loc="left", pad=8)

Q4 = J("explore_q4.json"); ax = fig.add_subplot(gx[0, 2]); panel(ax, "c")
order = ["yeast", "yeast protein", "K562", "RPE1", "worm"]
for i, lab in enumerate(order):
    v = np.clip(np.array([r["specific"] for r in Q4[lab] if r["identity"] >= 60]), -8, 8)
    ax.scatter(np.random.default_rng(i).uniform(-0.25, 0.25, len(v)) + i, v, s=4, color=C[lab], alpha=0.5, lw=0)
    ax.plot([i - 0.32, i + 0.32], [np.median(v)] * 2, color=INK, lw=1.6, solid_capstyle="butt")
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(5), ["yeast", "yeast\nprotein", "K562", "RPE1", "worm"], size=6)
ax.grid(axis="x", visible=False); ax.set_ylabel("paralog shift beyond matched (SD)")
ax.set_title("Closest paralog (≥ 60% id.)", loc="left", pad=8)

Q5 = J("explore_q5.json")["pairs"]; ax = fig.add_subplot(gx[1, 0]); panel(ax, "d")
tx = np.clip([q["transcript"] for q in Q5], -4, 6); pr_ = np.clip([q["protein"] for q in Q5], -4, 6)
ax.scatter(tx, pr_, s=5, color=C["yeast protein"], alpha=0.55, lw=0)
ax.plot([-4, 6], [-4, 6], ls="--", color=MUTED, lw=0.7); ax.axhline(0, color=INK, lw=0.5); ax.axvline(0, color=INK, lw=0.5)
ax.scatter([np.mean(tx)], [np.mean(pr_)], s=40, marker="D", color=INK, zorder=3)
ax.text(-3.8, 5.6, f"mean: transcripts {np.mean([q['transcript'] for q in Q5]):+.2f}\nproteins {np.mean([q['protein'] for q in Q5]):+.2f}", ha="left", va="top", size=6)
ax.set_xlabel("rest of complex, transcripts (SD)"); ax.set_ylabel("rest of complex, proteins (SD)")
ax.set_title("Yeast: transcripts vs proteins", loc="left", pad=8)

Q6 = J("explore_q6_q7.json"); ax = fig.add_subplot(gx[1, 1]); panel(ax, "e")
labs = ["K562 vs yeast", "RPE1 vs yeast", "K562 vs worm", "RPE1 vs worm", "yeast vs worm", "K562 vs RPE1 (same genes)"]
vals = [Q6[l]["spearman"] for l in labs]; ns = [Q6[l]["n"] for l in labs]
ax.barh(range(len(labs)), vals, color=[NULL] * 5 + [C["RPE1"]], height=0.6)
ax.set_yticks(range(len(labs)), [f"{l.replace(' (same genes)', '').replace(' vs ', '–')}\n(n = {n})" for l, n in zip(labs, ns)], size=5.8)
ax.axvline(0, color=INK, lw=0.6); ax.grid(axis="y", visible=False); ax.invert_yaxis()
ax.set_xlabel("Spearman of module shifts"); ax.set_title("Direction conserved?", loc="left", pad=8)

ax = fig.add_subplot(gx[1, 2]); panel(ax, "f")
dk = {o["id"]: o["module_shift"] for o in J("direction_replogle_K562ess.json")}
dr = {o["id"]: o["module_shift"] for o in J("direction_replogle_RPE1.json")}
p53 = Q6["p53_RPE1"]; ks = [g for g in dk if g in dr and g in p53]
sc = ax.scatter([dk[g] for g in ks], [dr[g] for g in ks], c=np.clip([p53[g] for g in ks], -0.5, 2), cmap="viridis", s=4, lw=0, alpha=0.8)
ax.plot([-6, 6], [-6, 6], ls="--", color=MUTED, lw=0.7); ax.set_xlim(-6, 6); ax.set_ylim(-6, 7)
ax.set_xlabel("module shift, K562"); ax.set_ylabel("module shift, RPE1")
cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03); cb.set_label("p53 targets, RPE1", size=6); cb.ax.tick_params(labelsize=5.5)
ax.set_title("K562 vs RPE1", loc="left", pad=8)
save(fig, "figS2_followups")

# ================================================================ Figure S4: drugs (drugs/*.py)
LP, SP, PP, FB = J("drugs_lincs_pilot.json"), J("drugs_screens_pilot.json"), J("drugs_proteome_pilot.json"), J("drugs_feedback_panel.json")
DR = "#0f6e78"                                       # one hue for "reciprocity", grey for the random predictor
SCR = {"LINCS\nknockdowns": [r for c in LP for r in LP[c]["R"]],
       "LINCS\ndrugs": [r for c in LP for r in LP[c]["A"]],
       "sci-Plex\ndrugs": [r for k in SP if k.startswith("sciplex") and k.endswith("10000nM") for r in SP[k]["A"]],
       "Tahoe\ndrugs": [r for k in SP if k.startswith("tahoe") for r in SP[k]["A"]],
       "HCT116\nproteome\ndrugs": PP["screen"]["A"]}
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
TC = J("drugs_target_connectivity.json")
fig = plt.figure(figsize=(7.2, 8.4))
go = fig.add_gridspec(3, 1, hspace=0.62, height_ratios=[1, 0.9, 1.1])
gt = go[0].subgridspec(1, 2, width_ratios=[1.3, 1], wspace=0.42); gm = go[1].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.42)
gb = go[2].subgridspec(1, 2, width_ratios=[0.55, 1.5], wspace=0.05)
ax = fig.add_subplot(gt[0, 0]); panel(ax, "a")
for i, (lab, rr) in enumerate(SCR.items()):
    for d, K in ((-0.2, 0), (0.2, 10)):
        v, z = np.array([r[f"pc{K}"] for r in rr], float), np.array([r[f"rand{K}"] for r in rr], float)
        v, z = v[np.isfinite(v)], z[np.isfinite(z)]
        se = v.std() / np.sqrt(len(v))
        ax.bar(i + d, v.mean(), 0.36, color=DR if K else shade_(DR, 0.45), lw=0)
        ax.errorbar(i + d, v.mean(), se, color=INK, lw=0.8, capsize=1.5)
        ax.plot([i + d - 0.16, i + d + 0.16], [z.mean()] * 2, color=INK, lw=1.0, ls=(0, (2, 1)))
    ax.text(i, 0.104, f"n = {len(rr):,}", ha="center", size=5.6, color=MUTED)
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(len(SCR)), list(SCR)); ax.grid(axis="x", visible=False)
ax.set_ylim(-0.075, 0.112); ax.set_ylabel("reciprocity (mean r)")
ax.legend([Patch(color=shade_(DR, 0.45)), Patch(color=DR), Line2D([], [], color=INK, lw=1.0, ls=(0, (2, 1)))],
          ["0 axes removed", "10 axes removed", "random predictor"], loc="lower right", handlelength=1.4)
ax.set_title("A held-out drug predicted from its target's row", loc="left", pad=8)

ax = fig.add_subplot(gt[0, 1]); panel(ax, "b")
bins = np.linspace(0, 1, 21)
for lab_, key, c_ in (("LINCS (shRNA, same cells)", "LINCS", DR), ("sci-Plex K562 vs Replogle CRISPRi", "sci-Plex K562", NULL)):
    pc = np.array([o["pct"] for o in TC[key]])
    ax.hist(pc, bins, weights=np.full(len(pc), 100 / len(pc)), histtype="step", lw=1.4, color=c_,
            label=f"{lab_}: {np.mean(pc >= .95):.0%} in top 5%")
ax.axhline(5, color=INK, lw=0.8, ls=(0, (2, 1)), label="no relation (5% per bin)")
ax.set_xlim(0, 1); ax.set_ylim(0, 13); ax.set_xlabel("rank of the target's own knockdown among all\nknockdowns, by similarity to the drug (percentile)")
ax.set_ylabel("drug–target pairs (%)"); ax.legend(loc="upper left", fontsize=5.6, handlelength=1.2)
ax.set_title("Does a drug look like its target's knockdown?", loc="left", pad=8)

ax = fig.add_subplot(gm[0, 0]); panel(ax, "c")
PS = {"sci-Plex": [SP[k]["P"] for k in SP if k.startswith("sciplex") and k.endswith("10000nM")],
      "Tahoe": [SP[k]["P"] for k in SP if k.startswith("tahoe")], "HCT116\nproteome": [PP["screen"]["P"]]}
for i, (lab, ps) in enumerate(PS.items()):
    for d, K in zip((-0.25, 0, 0.25), (0, 3, 10)):
        v = np.mean([p[str(K)]["same"] - p[str(K)]["other"] for p in ps])
        ax.bar(i + d, v, 0.23, color=shade_(DR, {0: 0.35, 3: 0.65, 10: 1}[K]), lw=0, label=f"{K} axes removed" if i == 0 else None)
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(range(3), list(PS)); ax.grid(axis="x", visible=False)
ax.set_ylabel("profile correlation, same-target\npairs minus other pairs"); ax.set_ylim(-0.01, 0.2); ax.legend(loc="upper center", ncol=3, handlelength=0.8, columnspacing=0.8, fontsize=5.8)
ax.set_title("Drugs sharing a target", loc="left", pad=8)

ax = fig.add_subplot(gm[0, 1]); panel(ax, "d")
CS = {"LINCS": [r for c in LP for r in LP[c]["C"]],
      "sci-Plex": [r for k in SP if k.startswith("sciplex") and k.endswith("10000nM") for r in SP[k]["C"]],
      "Tahoe": [r for k in SP if k.startswith("tahoe") for r in SP[k]["C"]], "HCT116\nproteome": PP["screen"]["C"]}
NC = []
for i, (lab, rr) in enumerate(CS.items()):
    od = np.array([r["own_drug"] for r in rr if r["act"] >= 100])
    up, dn = np.mean(od > 2) * 100, np.mean(od < -2) * 100
    ax.bar(i - 0.18, up, 0.34, color=DR, lw=0, label="target up > 2 SD" if i == 0 else None)
    ax.bar(i + 0.18, dn, 0.34, color=NULL, lw=0, label="target down < −2 SD" if i == 0 else None)
    NC.append(lab); print("  S4c n", lab.replace(chr(10), " "), len(od))
ax.set_xticks(range(4), NC, size=5.6); ax.grid(axis="x", visible=False); ax.set_ylim(0, 12.5)
ax.set_ylabel("active drug–target pairs (%)"); ax.legend(loc="upper left", handlelength=1, fontsize=5.8)
ax.set_title("The target itself", loc="left", pad=8)

ax = fig.add_subplot(gb[0, 1]); panel(ax, "e")
cls = [c for c, _ in FB["classes"]]; scr = list(FB["values"])
M = np.array([[FB["values"][s][c]["median"] if FB["values"][s][c]["median"] is not None else np.nan for s in scr] for c in cls])
im = ax.imshow(np.clip(M, -6, 6), cmap="RdBu_r", vmin=-6, vmax=6, aspect="auto")
for a in range(len(cls)):
    for b in range(len(scr)):
        n = FB["values"][scr[b]][cls[a]]["n"]
        if n: ax.text(b, a, f"{M[a, b]:+.1f}\n({n})", ha="center", va="center", size=4.8,
                      color="white" if abs(M[a, b]) > 3.5 else INK, linespacing=0.9)
        else: ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, color="#eef0f2", lw=0))
lab = {c: f"{c} → {'/'.join(g) if len(g) < 3 else 'PSMB1/2/5'}" for c, g in FB["classes"]}
ax.set_yticks(range(len(cls)), [lab[c] for c in cls], size=5.6)
ax.set_xticks(range(len(scr)), ["LINCS", "sci-Plex", "Tahoe", "HCT116\nproteome"], size=6)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_label("target, SD of the profile (median)", size=5.8); cb.ax.tick_params(labelsize=5.5)
ax.set_title("Drug classes and their targets", loc="left", pad=8)
save(fig, "figS4_drugs")
