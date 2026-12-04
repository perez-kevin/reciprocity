"""Direction by curated complex: when a member of a complex is perturbed, does the rest of the complex go
up (compensation) or down (co-loss)?

Complexes come from curated databases, not from the expression data:
  human: CORUM (current release, human complexes);  yeast: EBI Complex Portal, taxon 559292.
For a perturbation g in complex C: shift = mean of g's column over C's other measured members (g's locus
masked), minus the mean over all other measured genes, in units of the column's SD. Per complex: the mean
shift over its perturbed members, and a permutation p from random gene sets of the same size scored in the
same perturbations. The complex's shift in its own members' perturbations is set against its shift in
non-member perturbations of matched strength (for each member, the 20 non-members whose profiles have the
closest SD): the complex's usual response to a knockdown that size. p from 2,000 draws of one matched
non-member per member perturbation.

    python3 -I complexes.py      -> results/complexes_{dataset}.json
"""
import csv, gzip, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
CX = HERE / "data/raw/complexes"
rng = np.random.default_rng(0)


def load(which):
    """-> X (genes x perts), gene symbols, pert symbols, near(pert index) -> masked gene rows"""
    if which == "yeast protein":
        F = str(HERE / "yeast_proteome.py")
        g0 = {"__file__": F}
        exec(open(F).read().split("# ---- Kemmeren")[0], g0)
        X, genes, perts, NEAR = g0["M"], g0["PROT"], g0["MU"], g0["NEAR"]
        return X, genes, perts, lambda j: NEAR[perts[j]]
    if which == "worm":                      # Worm Perturb-Seq (worm_prepare.py): mask = target, operon, 1 kb
        d = np.load(HERE / "data/processed/worm_wps.npz", allow_pickle=False)
        NW = np.split(d["near_flat"], np.cumsum(d["near_len"])[:-1])
        return (np.nan_to_num(d["Y"].astype(float)).T, list(d["gene_symbols"]), list(d["perts"]),
                lambda j: np.asarray(NW[j], int))
    if which == "yeast":
        d = np.load(ROOT / "data/processed/kemmeren2014.npz", allow_pickle=True)
        X, genes, perts = d["M"].astype(float), list(d["transcripts"]), list(d["mutants"])
        pos = {}
        for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
            if len(r) > 11 and r[3] and r[8] and r[9]:
                try: pos[r[3]] = (r[8], min(int(r[9]), int(r[10])), max(int(r[9]), int(r[10])))
                except ValueError: pass
        W = 10000
    else:
        d = np.load(ROOT / f"data/processed/{which}.npz", allow_pickle=True)
        X = np.nan_to_num(d["Y"].astype(float)).T
        genes, perts = list(d["genes"]), list(d["pert_ensg"])
        pos = {g: tuple(c[:3]) for g, c in json.load(open(HERE / "data/raw/ensembl_coords.json")).items()}
        W = 50000
    row = {g: i for i, g in enumerate(genes)}
    bychr = {}
    for g in genes:
        if g in pos: bychr.setdefault(pos[g][0], []).append((pos[g][1], pos[g][2], row[g]))
    ids = list(perts)                        # coordinates and rows are keyed by these ids (Ensembl in human)
    def near(j):
        g = ids[j]; s = {row[g]} if g in row else set()
        if g in pos:
            c, a, b = pos[g]; s |= {i for x, y, i in bychr.get(c, []) if y > a - W and x < b + W}
        return np.array(sorted(s), int)
    if which != "yeast":
        sym = dict(zip(d["pert_ensg"], d["perts"])); sym.update(zip(d["genes"], d["gene_symbols"]))
        genes = [sym.get(g, g) for g in genes]; perts = [sym.get(g, g) for g in perts]
    return X, genes, perts, near


def go_terms(species):
    """gene key -> set of specific GO terms (5-200 annotated genes; IEP and NOT excluded); also the set of
    official symbols (human) used to keep subunit synonyms from capturing other genes"""
    f = {"yeast": ROOT / "data/raw/go/gene_association.sgd.gaf.gz",
         "worm": HERE / "data/raw/worm/met/c_elegans.PRJNA13758.WS289.gene_association.wb"}.get(species, HERE / "data/raw/goa_human.gaf.gz")
    ann, keys, official = {}, {}, set()
    for line in (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)):
        if line.startswith("!"): continue
        c = line.rstrip("\n").split("\t")
        if len(c) < 11: continue
        official.add(c[2])
        keys.setdefault(c[1], {c[2]} | {x for x in c[10].split("|") if x})
        if c[6] == "IEP" or "NOT" in c[3]: continue
        ann.setdefault(c[1], set()).add(c[4])
    size = {}
    for ts in ann.values():
        for t in ts: size[t] = size.get(t, 0) + 1
    out = {}
    for gid, ts in ann.items():
        spec = {t for t in ts if 5 <= size[t] <= 200}
        for k in keys[gid]: out.setdefault(k, set()).update(spec)
    return out, official


def coherent(members, terms, min_frac=0.5):
    """fraction of annotated member pairs sharing a specific GO term >= min_frac (fixed before any result)"""
    m = [terms[g] for g in members if terms.get(g)]
    if len(m) < 3: return False
    pairs = [(a, b) for i, a in enumerate(m) for b in m[i + 1:]]
    return np.mean([bool(a & b) for a, b in pairs]) >= min_frac


def complexes(species):
    """-> {complex name: set of gene identifiers} (symbols for human, ORFs for yeast)"""
    out = {}
    if species == "human":
        terms, official = go_terms("human")
        for r in csv.DictReader(open(CX / "corum_human.txt", encoding="utf-8"), delimiter="\t"):
            if r["organism"] != "Human": continue
            subs = [x.strip() for x in r["subunits_gene_name"].split(";")]
            syns = r["subunits_gene_name_synonyms"].split(";")
            names = {x for x in subs if x}
            for own, syn in zip(subs, syns):          # an alias is used only if it is no other gene's symbol
                names |= {x.strip() for x in syn.split(",") if x.strip() and x.strip() not in official}
            if coherent([x for x in subs if x], terms):        # judged on distinct subunits, official names
                out[f'{r["complex_name"]} [CORUM {r["complex_id"]}]'] = names
    elif species == "worm":
        terms, _ = go_terms("worm")
        acc2sym = {}
        for r in csv.DictReader(open(HERE / "data/raw/worm/uniprot_worm.tsv"), delimiter="\t"):
            if r["Gene Names (primary)"]: acc2sym[r["Entry"]] = r["Gene Names (primary)"].split(";")[0].strip()
        for r in csv.reader(open(CX / "complexportal_6239.tsv"), delimiter="\t"):
            if r[0].startswith("#"): continue
            accs = re.findall(r"([A-Z0-9]{6,10})(?:-PRO_\d+)?\(\d+\)", r[18] or r[4])
            syms = {acc2sym[a] for a in accs if a in acc2sym}
            if syms and coherent(sorted(syms), terms): out[f"{r[1]} [{r[0]}]"] = syms
    else:
        terms, _ = go_terms("yeast")
        acc2orf = {}
        for r in csv.DictReader(open(HERE / "data/raw/messner2023/uniprot_yeast_oln.tsv"), delimiter="\t"):
            o = (r["Gene Names (ordered locus)"] or "").split(";")[0].strip().split(" ")[0]
            if o: acc2orf[r["Entry"]] = o
        for r in csv.reader(open(CX / "complexportal_559292.tsv"), delimiter="\t"):
            if r[0].startswith("#"): continue
            accs = re.findall(r"([A-Z0-9]{6,10})(?:-PRO_\d+)?\(\d+\)", r[18] or r[4])
            orfs = {acc2orf[a] for a in accs if a in acc2orf}
            if orfs and coherent(sorted(orfs), terms): out[f"{r[1]} [{r[0]}]"] = orfs
    return out


def run(which):
    X, genes, perts, near = load(which)
    species = "yeast" if which.startswith("yeast") else "worm" if which == "worm" else "human"
    CPX = complexes(species)
    yname = {}
    if species == "yeast":
        for r in csv.reader(open(ROOT / "data/raw/sgd/SGD_features.tab"), delimiter="\t"):
            if len(r) > 4 and r[3]: yname[r[3]] = r[4] or r[3]
    label = (lambda g: yname.get(g, g)) if species == "yeast" else (lambda g: g)
    row = {g: i for i, g in enumerate(genes)}
    pidx = {}
    for j, p in enumerate(perts): pidx.setdefault(p, j)
    # column z-scores, for the complex's shift in every perturbation (its usual response)
    Z = (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-9)
    strength = X.std(0)                     # overall size of each perturbation's effect
    # one entry per distinct member set (CORUM has many near-duplicates); keep the largest name
    seen, res = set(), []
    for cname, mem in sorted(CPX.items(), key=lambda kv: -len(kv[1])):
        meas = sorted({row[m] for m in mem if m in row})
        pert = sorted({pidx[m] for m in mem if m in pidx})
        if len(meas) < 4 or len(pert) < 3: continue
        key = (tuple(meas), tuple(pert))
        if key in seen: continue
        seen.add(key)
        shifts, used = [], []
        for j in pert:
            mask = np.zeros(len(genes), bool); mask[near(j)] = True
            m = np.array([i for i in meas if not mask[i]])
            if len(m) < 3: continue
            col = X[:, j]; other = ~mask; other[m] = False
            shifts.append((col[m].mean() - col[other].mean()) / (col[other].std() + 1e-9)); used.append(j)
        if len(shifts) < 3: continue
        s_own = float(np.mean(shifts))
        # the same complex in every other perturbation: its usual response to any knockdown
        allsh = Z[meas].mean(0) - Z.mean(0)
        nonmem = np.setdiff1d(np.arange(X.shape[1]), pert)
        # strength-matched: for each own-member perturbation, the 20 non-member perturbations of closest effect size
        cand = np.array([nonmem[np.argsort(np.abs(strength[nonmem] - strength[j]))[:20]] for j in used])
        s_other = float(allsh[cand].mean())
        null = allsh[cand[np.arange(len(used))[:, None], rng.integers(0, 20, (len(used), 2000))]].mean(0)
        spec = s_own - s_other
        p = float((np.sum(np.abs(null - s_other) >= abs(spec)) + 1) / (len(null) + 1))
        res.append(dict(complex=cname, n_pert=len(shifts), n_meas=len(meas), shift=s_own, shift_other=s_other,
                        specific=float(spec), p=p, members_perturbed=[label(perts[j]) for j in pert]))
    # Benjamini-Hochberg
    ps = np.array([r["p"] for r in res]); o = np.argsort(ps); q = np.empty(len(ps))
    q[o] = np.minimum.accumulate((ps[o] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
    for r, qq in zip(res, q): r["q"] = float(min(qq, 1))
    # independent complexes: greedy, strongest first, dropping any whose perturbed members overlap a kept
    # significant complex with Jaccard > 0.3 (CORUM lists many variants of the same assembly)
    kept = []
    for r in sorted(res, key=lambda r: (r["q"] >= 0.05, -abs(r["specific"]))):
        m = set(r["members_perturbed"])
        r["independent"] = r["q"] < 0.05 and all(len(m & k) / len(m | k) <= 0.3 for k in kept)
        if r["independent"]: kept.append(m)
    res.sort(key=lambda r: r["specific"])
    up = [r for r in res if r["q"] < 0.05 and r["specific"] > 0]; dn = [r for r in res if r["q"] < 0.05 and r["specific"] < 0]
    print(f"{which}: {len(res)} complexes with >=3 perturbed and >=4 measured members; mean shift in own-member "
          f"perturbations {np.mean([r['shift'] for r in res]):+.2f}, in other perturbations {np.mean([r['shift_other'] for r in res]):+.2f}; "
          f"specific (own - other), FDR<5%: {len(up)} up (compensation), {len(dn)} down (co-loss); independent: "
          f"{sum(r['independent'] for r in up)} up, {sum(r['independent'] for r in dn)} down")
    for r in dn[:12]: print(f"   DOWN spec {r['specific']:+.2f} (own {r['shift']:+.2f}, other {r['shift_other']:+.2f}) q={r['q']:.3f} n={r['n_pert']}  {r['complex'][:70]}")
    for r in up[::-1][:12]: print(f"   UP   spec {r['specific']:+.2f} (own {r['shift']:+.2f}, other {r['shift_other']:+.2f}) q={r['q']:.3f} n={r['n_pert']}  {r['complex'][:70]}")
    tag = {"yeast": "yeast", "yeast protein": "yeast_proteome"}.get(which, which)
    json.dump(res, open(HERE / f"results/complexes_{tag}.json", "w"), indent=0)


for w in (sys.argv[1:] or ["yeast", "yeast protein", "replogle_K562ess", "replogle_RPE1"]):
    run(w)
