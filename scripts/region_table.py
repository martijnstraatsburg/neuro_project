"""Tables of brain regions behind decoder weight maps (`regions` stage).

Univariate fMRI tables (e.g. SPM: peak x/y/z, cluster size, cluster and
voxel pFWE) rest on one test statistic per voxel. Decoder maps have no
such statistic, so p-value columns do not apply. Instead this module
describes Haufe activation patterns (decoding.haufe_patterns, saved by
`plot` as figures/<stem>/weights_<subject>_<label>.nii.gz) like this:

1. standardise each map: z = a / sd(a) over mask voxels. Only to put
   maps on one scale; it is *not* statistical z-score.
2. threshold at top PERCENTILE% of |z| (default 5, same as glass-brain
   figures), positive and negative voxels separately.
3. clusters: connected suprathreshold voxels of same sign (18-
   connectivity, as in SPM), clusters < MIN_CLUSTER voxels dropped.
4. each cluster gets peak MNI coordinate, size, signed peak z, and
   AAL3 regions it covers (each listed region holds at least
   MIN_SHARE of cluster's voxels, largest first).
5. replication: % of cluster voxels that are also suprathreshold with
   same sign in *other* participant's map. If two maps were unrelated
   this would be about PERCENTILE/2 % (2.5% by default), so it works as
   simple cross-subject check in place of p-values.

Bootstrap (`regions --n-boot N`): fixed top-5% threshold is arbitrary,
so decoding.bootstrap_patterns() resamples sessions N times, refits
decoder and recomputes Haufe patterns; bootstrap ratio BSR = pattern /
bootstrap SD says how stable each voxel is. BSR maps
(bsr_<subject>_<label>.nii.gz) are thresholded at |BSR| >= 3 instead
(steps 3-5 unchanged, no standardising), tables in
results/region_tables/<figure folder>_bsr/.

Region names follow AAL3 with short names (as in SPM papers), e.g.
"(L/R)SMA/RMCing" = left and right supplementary motor area and right
middle cingulate. Subdivisions (ACC, thalamus, cerebellum, ...) are
merged.

Outputs in results/region_tables/<figure folder>/:

    clusters.csv        every cluster of every map
    regions.csv         per map and AAL3 region: voxels in mask, mean z,
                        % voxels in top positive / negative tail
                        (threshold-free summary of same maps)
    table_<label>.tex   booktabs table, both participants (LaTeX)

Usage:
    python emotion_decoding.py regions --exclude-mask masks/visual_canlab2018.nii.gz
    python emotion_decoding.py regions --vs-neutral --exclude-mask ...
    python emotion_decoding.py regions --n-boot 1000 --n-jobs 12 --exclude-mask ...
"""

import re
import warnings

import numpy as np
import pandas as pd
from nibabel.affines import apply_affine
from nilearn.image import load_img, resample_to_img
from scipy import ndimage

from .config import RESULTS_DIR, SUBJECTS

PERCENTILE = 5
MIN_CLUSTER = 20  # voxels (2 mm grid: 160 mm^3)
MIN_SHARE = 0.10
TOP_CLUSTERS = 6  # rows per map and participant in LaTeX table

# AAL3 base name -> short name. Several subdivisions share one short
# name, so they are merged (e.g. ACC_sub/pre/sup -> ACC).
AAL3_SHORT = {
    "Precentral": "PreCG", "Postcentral": "PoCG",
    "Frontal_Sup_2": "SFG", "Frontal_Mid_2": "MFG",
    "Frontal_Inf_Oper": "IFG(oper)", "Frontal_Inf_Tri": "IFG(tri)",
    "Frontal_Inf_Orb_2": "IFG(orb)", "Rolandic_Oper": "RolOper",
    "Supp_Motor_Area": "SMA", "Olfactory": "OLF",
    "Frontal_Sup_Medial": "SFGmed", "Frontal_Med_Orb": "MedOFG",
    "Rectus": "Rectus", "OFCmed": "OFC", "OFCant": "OFC",
    "OFCpost": "OFC", "OFClat": "OFC", "Insula": "Insula",
    "Cingulate_Mid": "MCing", "Cingulate_Post": "PCing",
    "ACC_sub": "ACC", "ACC_pre": "ACC", "ACC_sup": "ACC",
    "Hippocampus": "Hipp", "ParaHippocampal": "PHG",
    "Amygdala": "Amyg", "Calcarine": "Calcarine", "Cuneus": "Cuneus",
    "Lingual": "Lingual", "Occipital_Sup": "SOG", "Occipital_Mid": "MOG",
    "Occipital_Inf": "IOG", "Fusiform": "FFG", "Parietal_Sup": "SPG",
    "Parietal_Inf": "IPG", "SupraMarginal": "SMG", "Angular": "AG",
    "Precuneus": "PCun", "Paracentral_Lobule": "PCL",
    "Caudate": "Caudate", "Putamen": "Putamen", "Pallidum": "Pallidum",
    "Heschl": "Heschl", "Temporal_Sup": "STG",
    "Temporal_Pole_Sup": "STP", "Temporal_Mid": "MTG",
    "Temporal_Pole_Mid": "MTP", "Temporal_Inf": "ITG",
    "N_Acc": "NAcc", "VTA": "VTA", "SN_pc": "SN", "SN_pr": "SN",
    "Red_N": "RedN", "LC": "LC", "Raphe_D": "Raphe", "Raphe_M": "Raphe",
}
FULL_NAME = {
    "PreCG": "precentral gyrus", "PoCG": "postcentral gyrus",
    "SFG": "superior frontal gyrus", "MFG": "middle frontal gyrus",
    "IFG(oper)": "inferior frontal gyrus, opercular part",
    "IFG(tri)": "inferior frontal gyrus, triangular part",
    "IFG(orb)": "inferior frontal gyrus, orbital part",
    "RolOper": "Rolandic operculum", "SMA": "supplementary motor area",
    "OLF": "olfactory cortex", "SFGmed": "medial superior frontal gyrus",
    "MedOFG": "medial orbitofrontal gyrus", "Rectus": "gyrus rectus",
    "OFC": "orbitofrontal cortex", "Insula": "insula",
    "MCing": "middle cingulate", "PCing": "posterior cingulate",
    "ACC": "anterior cingulate", "Hipp": "hippocampus",
    "PHG": "parahippocampal gyrus", "Amyg": "amygdala",
    "Calcarine": "calcarine cortex", "Cuneus": "cuneus",
    "Lingual": "lingual gyrus", "SOG": "superior occipital gyrus",
    "MOG": "middle occipital gyrus", "IOG": "inferior occipital gyrus",
    "FFG": "fusiform gyrus", "SPG": "superior parietal gyrus",
    "IPG": "inferior parietal gyrus", "SMG": "supramarginal gyrus",
    "AG": "angular gyrus", "PCun": "precuneus",
    "PCL": "paracentral lobule", "Caudate": "caudate",
    "Putamen": "putamen", "Pallidum": "pallidum",
    "Heschl": "Heschl's gyrus", "STG": "superior temporal gyrus",
    "STP": "superior temporal pole", "MTG": "middle temporal gyrus",
    "MTP": "middle temporal pole", "ITG": "inferior temporal gyrus",
    "NAcc": "nucleus accumbens", "VTA": "ventral tegmental area",
    "SN": "substantia nigra", "RedN": "red nucleus",
    "LC": "locus coeruleus", "Raphe": "raphe nuclei",
    "Thal": "thalamus", "Cerebellum": "cerebellum", "Vermis": "vermis",
}


def _short(label):
    """AAL3 label -> (short name, side), e.g. 'Precentral_L' ->
    ('PreCG', 'L')."""
    side = label[-1] if label[-2:] in ("_L", "_R") else ""
    base = label[:-2] if side else label
    if base.startswith("Thal_"):
        return "Thal", side
    if base.startswith("Cerebellum_"):
        return "Cerebellum", side
    if base.startswith("Vermis_"):
        return "Vermis", ""
    return AAL3_SHORT.get(base, base), side


def load_aal3(like_img):
    """AAL3 on grid of like_img: (label image array, {index: (short,
    side)})."""
    from nilearn.datasets import fetch_atlas_aal

    aal = fetch_atlas_aal(version="3v2", verbose=0)
    with warnings.catch_warnings():  # nilearn resampling FutureWarnings
        warnings.simplefilter("ignore", FutureWarning)
        img = resample_to_img(aal.maps, like_img, interpolation="nearest")
    names = {int(i): _short(lab) for i, lab in zip(aal.indices, aal.labels)
             if lab != "Background"}
    return np.asarray(img.dataobj).astype(int), names


def region_string(atlas_vals, names, min_share=MIN_SHARE):
    """Ari-style name of voxel set, e.g. '(L/R)SMA/RMCing'. Regions
    (per side) holding >= min_share of voxels, largest first. Returns
    (string, list of short names used)."""
    share = {}
    for idx, n in zip(*np.unique(atlas_vals, return_counts=True)):
        if idx in names:
            share[names[idx]] = share.get(names[idx], 0) + n / len(atlas_vals)
    ranked = sorted(share.items(), key=lambda s: -s[1])
    # big clusters can spread over many regions, none >= min_share:
    # then name three largest
    kept = [s for s in ranked if s[1] >= min_share] or ranked[:3]
    if not kept:
        return "unlabelled", []
    parts, used = [], []
    for (short, side), _ in kept:
        if short in used:
            continue  # other hemisphere already written
        sides = {sd for (sh, sd), _ in kept if sh == short}
        prefix = ("(L/R)" if sides == {"L", "R"}
                  else "".join(sides))
        parts.append(prefix + short)
        used.append(short)
    return "/".join(parts), used


def tails(z, percentile=PERCENTILE, threshold=None):
    """Boolean (positive, negative) masks: |z| >= threshold, or (if
    threshold is None) top percentile% of |z| inside mask (z != 0)."""
    cut = (threshold if threshold is not None
           else np.percentile(np.abs(z[z != 0]), 100 - percentile))
    return z >= cut, z <= -cut


def clusters(z, own_tails, other_tails, atlas, names,
             min_cluster=MIN_CLUSTER, affine=None):
    """Clusters of one map (3-D array). own_tails / other_tails: (pos,
    neg) masks of this and other participant (for replication)."""
    rows = []
    struct = ndimage.generate_binary_structure(3, 2)  # 18-connectivity
    for sign, tail, other in zip((1, -1), own_tails, other_tails):
        lab, n = ndimage.label(tail, structure=struct)
        sizes = np.bincount(lab.ravel())
        for k in range(1, n + 1):
            if sizes[k] < min_cluster:
                continue
            vox = lab == k
            ijk = np.argwhere(vox)
            peak = ijk[np.argmax(sign * z[vox])]
            region, used = region_string(atlas[vox], names)
            x, y, zc = (int(round(c)) for c in apply_affine(affine, peak))
            rows.append({
                "region": region, "regions_used": used,
                "peak_region": "".join(names.get(
                    atlas[tuple(peak)], ("unlabelled", ""))[::-1]),
                "x": x, "y": y, "z": zc,
                "size": int(sizes[k]), "sign": "+" if sign > 0 else "-",
                "peak": float(z[tuple(peak)]),
                "replication": float(100 * other[vox].mean()),
            })
    return sorted(rows, key=lambda r: -r["size"])


def region_summary(z, own_tails, atlas, names):
    """Threshold-free view: per AAL3 region and side, mean value and %
    of voxels in positive / negative tail."""
    pos, neg = own_tails
    inside = z != 0
    keys = {}
    for idx, key in names.items():
        keys.setdefault(key, []).append(idx)
    rows = []
    for (short, side), idxs in keys.items():
        vox = inside & np.isin(atlas, idxs)
        if vox.sum() == 0:
            continue
        rows.append({"region": side + short, "n_voxels": int(vox.sum()),
                     "mean": float(z[vox].mean()),
                     "pct_pos": float(100 * pos[vox].mean()),
                     "pct_neg": float(100 * neg[vox].mean())})
    return rows


def find_maps(fig_dir, prefix="weights"):
    """{label: {subject: path}} of <prefix>_<subject>_<label>.nii.gz."""
    maps = {}
    pat = re.compile(rf"{prefix}_({'|'.join(SUBJECTS)})_(.+)\.nii\.gz$")
    for f in sorted(fig_dir.glob(f"{prefix}_*.nii.gz")):
        m = pat.match(f.name)
        if m:
            maps.setdefault(m.group(2), {})[m.group(1)] = f
    return {lab: s for lab, s in maps.items() if len(s) == len(SUBJECTS)}


def _tex_escape(s):
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def _method_text(percentile, threshold, n_boot):
    """(threshold sentence, replication tail text, peak unit) for LaTeX
    caption and header."""
    if threshold is None:
        return (
            r"Maps were standardised ($z_\mathrm{map} = a/\mathrm{sd}(a)$; "
            r"descriptive, not a test statistic) and thresholded at the "
            rf"top {percentile:g}\% of $|z_\mathrm{{map}}|$",
            rf"in same-sign top {percentile:g}\%",
            r"($z_\mathrm{map}$)")
    boots = f"{n_boot} " if n_boot else ""
    return (
        r"Stability of each voxel was estimated with "
        rf"{boots}bootstrap resamples of sessions (decoder refit on each); "
        r"maps show bootstrap ratios (BSR = pattern / bootstrap SD; "
        r"McIntosh \& Lobaugh, 2004), thresholded at "
        rf"$|\mathrm{{BSR}}| \geq {threshold:g}$ (uncorrected)",
        rf"at same-sign $|\mathrm{{BSR}}| \geq {threshold:g}$",
        r"(BSR)")


def latex_table(label, per_subject, min_cluster, top, method, chance):
    """booktabs table (table*, two-column papers) for one map label.
    method: from _method_text(); chance: expected replication (%)."""
    how, rep_tail, unit = method
    used = []
    lines = [
        r"\begin{table*}[t]", r"\centering\small",
        r"\begin{tabular}{p{6.2cm}rrrrrr}", r"\toprule",
        r"Anatomical region & \multicolumn{3}{c}{Peak (MNI)} & Size & "
        r"Peak & Replication \\",
        r"\cmidrule(lr){2-4}",
        rf" & $x$ & $y$ & $z$ & (voxels) & {unit} & (\%) \\",
        r"\midrule",
    ]
    for i, (subject, rows) in enumerate(per_subject.items()):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{subject}}}}} \\")
        if not rows:
            lines.append(r"\multicolumn{7}{l}{no clusters} \\")
        for r in rows[:top]:
            used += [u for u in r["regions_used"] if u not in used]
            lines.append(
                rf"{_tex_escape(r['region'])} & {r['x']} & {r['y']} & "
                rf"{r['z']} & {r['size']} & {r['peak']:.2f} & "
                rf"{r['replication']:.0f} \\")
    abbrev = "; ".join(f"{u} = {FULL_NAME.get(u, u)}" for u in sorted(used)
                       if FULL_NAME.get(u, u).lower() != u.lower())
    nice = label.replace("_", " ")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{\label{{tab:regions-{label.replace('_', '-')}}}"
        rf"Largest clusters of decoder activation patterns (Haufe et al., "
        rf"2014) for \textit{{{nice}}}. {how}; clusters "
        rf"$\geq${min_cluster} voxels (2\,mm), 18-connectivity. Positive "
        rf"= more active for {nice.split(' vs ')[0]}. Regions: AAL3 areas "
        rf"covering $\geq${100 * MIN_SHARE:.0f}\% of cluster voxels, "
        rf"largest first. Replication: \% of cluster voxels also "
        rf"{rep_tail} in other participant's map (chance "
        rf"$\approx${chance:.1f}\%). L = left, R = right; "
        rf"{_tex_escape(abbrev)}.}}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def make_region_tables(fig_dir, percentile=PERCENTILE,
                       min_cluster=MIN_CLUSTER, top=TOP_CLUSTERS,
                       bsr_threshold=None, n_boot=None):
    """Write cluster/region tables for every map in fig_dir.

    bsr_threshold None: Haufe maps (weights_*), standardised and
    thresholded at top percentile%. Otherwise bootstrap-ratio maps
    (bsr_*, written by `regions --n-boot N`) thresholded at |BSR| >=
    bsr_threshold; tables then go to results/region_tables/<fig_dir>_bsr/.
    """
    bsr = bsr_threshold is not None
    prefix = "bsr" if bsr else "weights"
    maps = find_maps(fig_dir, prefix)
    if not maps:
        raise SystemExit(
            f"No {prefix}_<subject>_<label>.nii.gz pairs in {fig_dir} -- "
            + ("run `regions --n-boot N` first." if bsr
               else "run `plot` stage first."))
    out_dir = (RESULTS_DIR / "region_tables"
               / (fig_dir.name + ("_bsr" if bsr else "")))
    out_dir.mkdir(parents=True, exist_ok=True)
    first = load_img(next(iter(next(iter(maps.values())).values())))
    atlas, names = load_aal3(first)
    method = _method_text(percentile, bsr_threshold, n_boot)
    all_clusters, all_regions = [], []
    for label, paths in maps.items():
        zs = {}
        for s, path in paths.items():
            a = np.asarray(load_img(path).dataobj, dtype=float)
            zs[s] = a if bsr else a / a[a != 0].std()
        tail = {s: tails(zs[s], percentile, bsr_threshold) for s in SUBJECTS}
        per_subject, chance = {}, []
        for s in SUBJECTS:
            other = [o for o in SUBJECTS if o != s][0]
            inside = zs[s] != 0
            # chance replication: share of mask in other's same-sign tail
            chance += [100 * t[inside].mean() for t in tail[other]]
            rows = clusters(zs[s], tail[s], tail[other], atlas, names,
                            min_cluster, first.affine)
            per_subject[s] = rows
            all_clusters += [{"map": label, "subject": s, **r} for r in rows]
            all_regions += [{"map": label, "subject": s, **r}
                            for r in region_summary(zs[s], tail[s], atlas,
                                                    names)]
        (out_dir / f"table_{label}.tex").write_text(
            latex_table(label, per_subject, min_cluster, top, method,
                        float(np.mean(chance))))
        _print(label, per_subject, top, "BSR" if bsr else "z")

    df = pd.DataFrame(all_clusters,
                      columns=["map", "subject", "region", "regions_used",
                               "peak_region", "x", "y", "z", "size", "sign",
                               "peak", "replication"])
    df.drop(columns="regions_used").to_csv(out_dir / "clusters.csv",
                                           index=False)
    pd.DataFrame(all_regions).to_csv(out_dir / "regions.csv", index=False)
    print(f"\nRegion tables saved in {out_dir}")
    return df


def _print(label, per_subject, top, unit):
    print(f"\n=== {label} ===")
    for s, rows in per_subject.items():
        print(f"  {s}: {len(rows)} clusters")
        for r in rows[:top]:
            print(f"    {r['region'][:48]:48s} ({r['x']:4d},{r['y']:4d},"
                  f"{r['z']:4d})  {r['size']:5d} vox  {unit}={r['peak']:+.2f}"
                  f"  rep={r['replication']:3.0f}%")
