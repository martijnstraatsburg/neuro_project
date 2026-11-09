"""Figures for emotion_decoding.py.

Nothing here computes results: every function takes dicts that
analysis stages saved (see stages.py) and turns them into PNG files.
figures are made by:

    python emotion_decoding.py plot               -> make_all_figures()
    python emotion_decoding.py plot --vs-neutral  -> make_vs_neutral_figures()
    python emotion_decoding.py behaviour ...      -> make_behaviour_figures()

and are written to figures/<results stem>/ (see stages.results_stem).

Figures of `plot` (main analysis, emotions decoded against each other):

    01_mask                  analysis mask (blue) and removed regions (orange)
    02_selection             each emotion vs neutral, table used to pick
                             emotions (only if `select` was run)
    03_accuracy              overall accuracy, within vs cross, with p-values
    04_null_distributions    permutation nulls vs real accuracy
    05_recall_per_emotion    which emotions are recognised / transfer
    06_confusion_matrices    which emotions get mixed up
    07_pairwise              accuracy for every pair of emotions
    08_rsa                   RDMs and pattern correlations (Aim 3)
    09_weight_maps           decoder activation patterns (Haufe) per emotion

Figures of `plot --vs-neutral`: mask, selection, accuracy per emotion vs
neutral, within-minus-cross gap with 95% CI, permutation nulls and weight
maps. Figures of `behaviour`: participants' answers vs decoder
(confusions, recall, full answer distribution).

Colour code used in every figure:
    blue   = within-subject   (decoder trained and tested on same
                               person)
    orange = cross-subject    (decoder trained on one person, tested on
                               other)
    grey   = behaviour        (participants' own answers)
"""

import matplotlib

matplotlib.use("Agg")  # write files, no windows
import matplotlib.pyplot as plt  # noqa: E402 (must come after use())
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from nilearn import plotting  # noqa: E402

# Palette: within (blue), cross (orange), text and grid greys
WITHIN, WITHIN_LIGHT, CROSS = "#2a78d6", "#86b6ef", "#eb6834"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# sequential (light -> dark blue) for accuracies and shares of trials
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf",
                 "#184f95", "#0d366b"])
# diverging (blue - grey - red) for signed weight maps
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#3987e5", "#f0efec", "#e34948",
                     "#8f1d1d"])

# One style for all figures: light grid on y only, no top/right spines
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white",
})

# Shared title style: bold, left-aligned
SUPTITLE = {"x": 0.01, "ha": "left", "fontweight": "bold", "fontsize": 10}


def _p_label(p, name="p"):
    """'p = .012', 'p < .001' (smallest p with 1000 permutations) or ''.
    name: 'q' for FDR-corrected p-value."""
    if p is None:
        return ""
    if p <= 0.0011:
        return f"{name} < .001"
    return f"{name} = {p:.3f}".replace("0.", ".")


def _sem(values):
    """Standard error of mean (e.g. of per-session accuracies)."""
    v = np.asarray(list(values))
    return v.std(ddof=1) / np.sqrt(len(v))


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)  # free memory, many figures are made in one run
    print(f"  {path.name}")


def _other(subjects, s):
    """Subject that is not s."""
    return [x for x in subjects if x != s][0]


def _emotion_ticks(ax, x, emotions):
    """Emotion names as x tick labels, rotated when there are many."""
    many = len(emotions) > 4
    ax.set_xticks(x, emotions, rotation=30 if many else 0,
                  ha="right" if many else "center")


# --------------------------------------------------------------------------
# 1. Analysis mask
# --------------------------------------------------------------------------

def plot_mask(mask, excluded, out):
    """Axial slices of analysis mask, with removed regions on top."""
    title = "Analysis mask (blue)"
    if excluded:
        title += " - removed regions (orange)"
    # single-colour colormaps: mask is binary
    display = plotting.plot_roi(
        mask, cmap=LinearSegmentedColormap.from_list("m", [WITHIN, WITHIN]),
        alpha=0.55, display_mode="z", cut_coords=8, draw_cross=False,
        title=title)
    for img in excluded:
        display.add_overlay(
            img, cmap=LinearSegmentedColormap.from_list("e", [CROSS, CROSS]),
            alpha=0.8)
    display.savefig(out)
    display.close()
    print(f"  {out.name}")


# --------------------------------------------------------------------------
# 2. Overall accuracy, permutation nulls, per-emotion recall
# --------------------------------------------------------------------------

def plot_accuracy(within, cross, subjects, chance, out):
    """One pair of bars (within, cross) per test subject, with SEM over
    sessions, accuracy and permutation p-value on top."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    width = 0.36
    for i, test in enumerate(subjects):
        train = _other(subjects, test)
        # both bars are tested on same subject
        bars = [(within[test], WITHIN, -width / 2),
                (cross[f"{train}->{test}"], CROSS, width / 2)]
        for r, color, dx in bars:
            sem = _sem(r["per_session_acc"].values())
            ax.bar(i + dx, r["accuracy"], width * 0.94, color=color,
                   yerr=sem, ecolor=INK_2, capsize=3, error_kw={"lw": 0.8})
            label = f"{r['accuracy']:.2f}\n{_p_label(r.get('p_value'))}"
            ax.text(i + dx, r["accuracy"] + sem + 0.02, label.strip(),
                    ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.axhline(chance, color=MUTED, lw=1, ls="--")
    ax.text(-0.5, chance + 0.01, "chance", va="bottom", ha="left",
            color=MUTED, fontsize=8)
    ax.set_xticks(range(len(subjects)),
                  [f"tested on {s}" for s in subjects])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("decoding accuracy (error bar = SEM over sessions)")
    ax.set_title("How well can decoder tell emotions apart?",
                 loc="left")
    handles = [
        Patch(color=WITHIN, label="within-subject (trained on same person)"),
        Patch(color=CROSS,
              label="cross-subject (trained on other person)"),
    ]
    # legend below plot
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.12),
              ncol=1)
    _save(fig, out)


def plot_null(within, cross, subjects, chance, out):
    """Histogram of permutation null per decoder, with real
    accuracy as line. Skipped if no permutations were run."""
    panels = [(f"within {s}", within[s], WITHIN) for s in subjects]
    # only "a->b" entries of cross (not "pairwise")
    panels += [(k, v, CROSS) for k, v in cross.items() if "->" in k]
    panels = [p for p in panels if "null" in p[1]]
    if not panels:
        print("  (no permutation nulls saved - run `all` with --n-perm to "
              "get null_distributions.png)")
        return
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(3.1 * len(panels), 2.8), sharey=True)
    for ax, (name, r, color) in zip(np.atleast_1d(axes), panels):
        ax.hist(r["null"], bins=30, color=GRID, edgecolor="white",
                linewidth=0.5)
        ax.axvline(r["accuracy"], color=color, lw=2)
        ax.axvline(chance, color=MUTED, lw=1, ls="--")
        ax.set_title(name, loc="left")
        ax.text(r["accuracy"], ax.get_ylim()[1] * 0.95,
                f" real {r['accuracy']:.2f}\n {_p_label(r['p_value'])}",
                color=INK, va="top", fontsize=8)
        ax.set_xlabel("accuracy")
    np.atleast_1d(axes)[0].set_ylabel("# shuffled-label runs")
    fig.suptitle("Permutation tests: real accuracy (line) vs. accuracy "
                 "with shuffled labels (grey)", **SUPTITLE)
    fig.tight_layout()
    _save(fig, out)


def plot_recall(within, cross, subjects, emotions, chance, out):
    """Recall per emotion, within vs cross, one panel per test subject."""
    fig, axes = plt.subplots(
        1, len(subjects),
        figsize=(max(6, 1.0 * len(emotions) * len(subjects)), 3.4),
        sharey=True)
    x = np.arange(len(emotions))
    width = 0.38
    for ax, test in zip(axes, subjects):
        train = _other(subjects, test)
        w = within[test]["recall"]
        c = cross[f"{train}->{test}"]["recall"]
        ax.bar(x - width / 2, [w[e] for e in emotions], width * 0.94,
               color=WITHIN)
        ax.bar(x + width / 2, [c[e] for e in emotions], width * 0.94,
               color=CROSS)
        ax.axhline(chance, color=MUTED, lw=1, ls="--")
        _emotion_ticks(ax, x, emotions)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"tested on {test}", loc="left")
    axes[0].set_ylabel("recall (share of trials\ncorrectly recognised)")
    handles = [Patch(color=WITHIN, label="within-subject"),
               Patch(color=CROSS, label="cross-subject"),
               Line2D([], [], color=MUTED, ls="--", label="chance")]
    axes[-1].legend(handles=handles, loc="upper right", fontsize=8)
    fig.suptitle("Which emotions are recognised, and which transfer to "
                 "other person?", **SUPTITLE)
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------
# 3. Confusion matrices and pairwise decoding
# --------------------------------------------------------------------------

def _matrix(ax, M, labels, vmin, vmax, fmt="{:.2f}", mask_diag=False,
            col_labels=None):
    """Heatmap of M with its values written in cells.

    labels are row labels; col_labels column labels (default: same).
    mask_diag leaves diagonal empty. Returns image, for colorbar.
    """
    M = np.array(M, dtype=float)
    col_labels = labels if col_labels is None else col_labels
    if mask_diag:
        shown = np.ma.masked_where(np.eye(*M.shape, dtype=bool), M)
    else:
        shown = M
    im = ax.imshow(shown, cmap=SEQ, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45,
                  ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # cell values only if they still fit
    if len(col_labels) <= 10:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if mask_diag and i == j:
                    continue
                # white text on dark cells
                dark = (M[i, j] - vmin) / (vmax - vmin) > 0.55
                ax.text(j, i, fmt.format(M[i, j]), ha="center",
                        va="center", fontsize=7,
                        color="white" if dark else INK)
    return im


def plot_confusions(within, cross, subjects, emotions, out):
    """Row-normalised confusion matrices: one row of panels per test
    subject, within (left) and cross (right)."""
    size = 1.5 + 0.45 * len(emotions)
    fig, axes = plt.subplots(len(subjects), 2,
                             figsize=(2 * size + 1, len(subjects) * size))
    for row, test in enumerate(subjects):
        train = _other(subjects, test)
        panels = [(f"within {test}", within[test]),
                  (f"{train} -> {test}", cross[f"{train}->{test}"])]
        for col, (name, r) in enumerate(panels):
            cm = np.array(r["confusion"], dtype=float)
            cm = cm / cm.sum(1, keepdims=True)  # counts -> share of trials
            ax = axes[row, col]
            im = _matrix(ax, cm, emotions, 0, 1)
            ax.set_title(name, loc="left",
                         color=WITHIN if col == 0 else CROSS)
            ax.set_ylabel("true emotion" if col == 0 else "")
            last_row = row == len(subjects) - 1
            ax.set_xlabel("predicted emotion" if last_row else "")
    fig.colorbar(im, ax=axes, shrink=0.6, label="share of trials")
    fig.suptitle("Confusion matrices: which emotions get mixed up? "
                 "(rows sum to 1)", **SUPTITLE)
    _save(fig, out)


def plot_pairwise(within, cross, subjects, emotions, out):
    """Accuracy of every pair of emotions (symmetric matrix), for within
    each subject and both cross-subject directions."""
    pw_w, pw_c = within.get("pairwise", {}), cross.get("pairwise", {})
    if not pw_w:
        return

    # each pair is saved once, as e1-e2 or e2-e1, so look up both orders
    def lookup(pw, key, e1, e2):
        return pw.get(f"{key}:{e1}-{e2}", pw.get(f"{key}:{e2}-{e1}"))

    conds = [(f"within {s}", WITHIN, pw_w, s) for s in subjects]
    for a in subjects:
        b = _other(subjects, a)
        conds.append((f"{a} -> {b}", CROSS, pw_c, f"{a}->{b}"))
    size = 1.2 + 0.42 * len(emotions)
    fig, axes = plt.subplots(1, len(conds),
                             figsize=(size * len(conds), size + 0.6))
    for ax, (name, color, pw, key) in zip(axes, conds):
        M = np.array([[lookup(pw, key, e1, e2) if e1 != e2 else np.nan
                       for e2 in emotions] for e1 in emotions], dtype=float)
        im = _matrix(ax, M, emotions, 0.5, 1.0, mask_diag=True)
        ax.set_title(name, loc="left", color=color)
    fig.colorbar(im, ax=axes, shrink=0.7,
                 label="pairwise accuracy (chance = .50)")
    fig.suptitle("Pairwise decoding: how easily can each pair of emotions "
                 "be told apart?", **SUPTITLE)
    _save(fig, out)


# --------------------------------------------------------------------------
# 4. Representational similarity
# --------------------------------------------------------------------------

def _rsa_bars(ax, stats, subjects):
    """Bars per emotion: reliability of each subject and cross-subject r,
    with 95% CIs, and noise ceiling on cross-subject bar."""
    emotions = list(stats["cross_subject_r"])
    x = np.arange(len(emotions))
    width = 0.27
    a, b = subjects
    series = [
        (f"{a} reliability (odd vs even sessions, Spearman-Brown)", WITHIN,
         stats["reliability"][a], stats["reliability_ci95"][a]),
        (f"{b} reliability (odd vs even sessions, Spearman-Brown)",
         WITHIN_LIGHT, stats["reliability"][b], stats["reliability_ci95"][b]),
        (f"{a} vs {b}", CROSS, stats["cross_subject_r"],
         stats["cross_subject_ci95"]),
    ]
    for k, (label, color, vals, cis) in enumerate(series):
        v = np.array([vals[e] for e in emotions])
        ci = np.array([cis[e] for e in emotions])
        # CI is not symmetric; clip: rounding can put value just outside it
        err = np.clip([v - ci[:, 0], ci[:, 1] - v], 0, None)
        ax.bar(x + (k - 1) * width, v, width * 0.94, color=color, label=label,
               yerr=err, ecolor=INK_2, capsize=2, error_kw={"lw": 0.7})
    # None (a reliability is not positive) has no ceiling to draw
    ceiling = [stats["noise_ceiling"][e] for e in emotions]
    ceiling = np.array([np.nan if c is None else c for c in ceiling])
    ax.plot(x + width, ceiling, ls="", marker="_", markersize=11,
            markeredgewidth=1.8, color=INK,
            label=f"noise ceiling of {a} vs {b}")
    ax.axhline(0, color=INK_2, lw=0.8)
    _emotion_ticks(ax, x, emotions)


def plot_rsa(rsa, subjects, emotions, out):
    """Both subjects' RDMs (left) and pattern correlations per emotion:
    reliability within each subject vs between subjects, of patterns
    themselves and of emotion minus neutral (right)."""
    fig = plt.figure(figsize=(15.5, 3.8))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1.5, 1.5], wspace=0.45)
    rdms = [np.array(rsa["rdm"][s]) for s in subjects]
    vmax = max(r.max() for r in rdms)  # same colour scale for both RDMs
    for i, (s, rdm) in enumerate(zip(subjects, rdms)):
        ax = fig.add_subplot(gs[i])
        im = _matrix(ax, rdm, emotions, 0, vmax, mask_diag=True)
        ax.set_title(f"RDM {s}", loc="left")
    fig.colorbar(im, ax=fig.axes[:2], shrink=0.7,
                 label="dissimilarity (1 - r)")

    ax = fig.add_subplot(gs[2])
    _rsa_bars(ax, rsa, subjects)
    ax.set_ylabel("pattern correlation r (error bar = 95% CI)")
    ax.set_title("Same emotion, how similar is brain pattern?",
                 loc="left")
    # legend below plot, lower when tick labels are rotated
    ax.legend(fontsize=7, loc="upper left",
              bbox_to_anchor=(0, -0.22 if len(emotions) > 4 else -0.1),
              ncol=1)
    ax_minus = fig.add_subplot(gs[3], sharey=ax)
    _rsa_bars(ax_minus, rsa["minus_neutral"], subjects)
    ax_minus.set_title("Same, for emotion minus neutral", loc="left")
    fig.suptitle("Representational similarity  (RDM similarity between "
                 f"subjects: Spearman rho = {rsa['rdm_spearman']}, "
                 f"{_p_label(rsa['rdm_p'])}, exact test over "
                 f"{rsa['rdm_n_orderings']} orderings)", **SUPTITLE)
    _save(fig, out)


# --------------------------------------------------------------------------
# 5. Emotion selection table
# --------------------------------------------------------------------------

def plot_selection(select, subjects, out):
    """`select` table as heatmap (each emotion vs neutral), with
    cross-subject pattern correlation as bars on right."""
    emotions = [r["emotion"] for r in select]
    a, b = subjects
    cols = [f"within_{a}", f"within_{b}", f"{a}->{b}", f"{b}->{a}"]
    M = np.array([[r[c] for c in cols] for r in select], dtype=float)
    r_vals = np.array([r["pattern_r"] for r in select], dtype=float)

    fig, (ax, ax_r) = plt.subplots(
        1, 2, figsize=(7.5, 0.4 * len(emotions) + 1.6),
        gridspec_kw={"width_ratios": [4, 1.4], "wspace": 0.08})
    im = ax.imshow(M, cmap=SEQ, vmin=0.5, vmax=1, aspect="auto")
    # column names over two lines, e.g. "within\nSub001"
    ax.set_xticks(range(len(cols)),
                  [c.replace("_", "\n").replace("->", " ->\n")
                   for c in cols])
    ax.set_yticks(range(len(emotions)), emotions)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if M[i, j] > 0.78 else INK)
    ax.set_title("Each emotion vs neutral: accuracy (chance = .50)",
                 loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

    ax_r.barh(range(len(emotions)), r_vals, color=CROSS, height=0.6)
    ax_r.axvline(0, color=INK_2, lw=0.8)
    ax_r.set_ylim(len(emotions) - 0.5, -0.5)  # same row order as heatmap
    ax_r.set_yticks([])
    ax_r.grid(axis="x")
    ax_r.grid(axis="y", visible=False)
    ax_r.set_title("pattern r\nbetween subjects", loc="left")
    _save(fig, out)


# --------------------------------------------------------------------------
# 6. Decoder weight maps (Haufe activation patterns)
# --------------------------------------------------------------------------

def plot_weights(patterns, subjects, out):
    """Glass-brain views of Haufe activation patterns: one row per
    emotion (or emotion vs neutral), one column per subject.

    patterns: subject -> (labels, list of NIfTI images), from
    decoding.haufe_patterns(). Only top 5% of |values| are shown; r is
    correlation of two subjects' whole-brain maps.
    """
    labels = patterns[subjects[0]][0]
    fig, axes = plt.subplots(
        len(labels), len(subjects),
        figsize=(4.6 * len(subjects), 1.9 * len(labels)),
        gridspec_kw={"wspace": 0.05, "hspace": 0.15})
    axes = np.atleast_2d(axes)
    for row, label in enumerate(labels):
        datas = [np.asarray(patterns[s][1][row].dataobj) for s in subjects]
        flat = [d[d != 0] for d in datas]  # voxels inside mask
        r = np.corrcoef(flat[0], flat[1])[0, 1]
        for col, s in enumerate(subjects):
            img = patterns[s][1][row]
            vals = np.abs(flat[col])
            title = f"{label} - {s}"
            if col == len(subjects) - 1:  # r only once per row
                title += f"   (r = {r:.2f})"
            # threshold at 95th percentile -> top 5% of voxels shown;
            # vmax at 99.9th so few extreme voxels don't wash out colour
            plotting.plot_glass_brain(
                img, axes=axes[row, col], display_mode="lzr",
                plot_abs=False, cmap=DIV, colorbar=True,
                threshold=np.percentile(vals, 95),
                vmax=np.percentile(vals, 99.9), title=title)
    fig.suptitle(
        "Where in brain does each emotion show up?  Decoder activation "
        "patterns (Haufe), top 5% voxels\n"
        "red = more active for this emotion than others, blue = less;  "
        "r = similarity of two subjects' whole-brain maps",
        x=0.12, ha="left", fontweight="bold", fontsize=10, y=0.98)
    _save(fig, out)


# --------------------------------------------------------------------------
# 7. Each emotion vs neutral (--vs-neutral)
# --------------------------------------------------------------------------

def _conditions(subjects):
    """(test subject, within key, cross key) for each tested subject."""
    return [(t, t, f"{_other(subjects, t)}->{t}") for t in subjects]


def plot_vs_neutral_accuracy(vsn, subjects, out):
    """Accuracy of each emotion vs neutral, within vs cross, one panel per
    test subject; * marks q < .05 (FDR-corrected)."""
    emotions = list(vsn)
    x = np.arange(len(emotions))
    width = 0.38
    has_p = any("p_value" in vsn[e]["within"][subjects[0]]
                for e in emotions)
    fig, axes = plt.subplots(
        1, len(subjects),
        figsize=(max(6.5, 0.85 * len(emotions) * len(subjects)), 3.6),
        sharey=True)
    for ax, (test, wk, ck) in zip(axes, _conditions(subjects)):
        bars = [(-width / 2, WITHIN, [vsn[e]["within"][wk]
                                      for e in emotions]),
                (width / 2, CROSS, [vsn[e]["cross"][ck] for e in emotions])]
        for dx, color, rs in bars:
            accs = [r["accuracy"] for r in rs]
            sems = [_sem(r["per_session_acc"].values()) for r in rs]
            ax.bar(x + dx, accs, width * 0.94, color=color, yerr=sems,
                   ecolor=INK_2, capsize=2, error_kw={"lw": 0.7})
            # star above every significant bar
            for xi, r, a, s in zip(x + dx, rs, accs, sems):
                if r.get("q_value", 1) < 0.05:
                    ax.text(xi, a + s + 0.01, "*", ha="center",
                            va="bottom", fontsize=11, color=INK)
        ax.axhline(0.5, color=MUTED, lw=1, ls="--")
        ax.set_xticks(x, emotions, rotation=30, ha="right")
        ax.set_ylim(0, 1.12)
        ax.set_title(f"tested on {test}", loc="left")
    axes[0].set_ylabel("accuracy emotion vs neutral\n"
                       "(error bar = SEM over sessions)")
    handles = [Patch(color=WITHIN, label="within-subject"),
               Patch(color=CROSS, label="cross-subject"),
               Line2D([], [], color=MUTED, ls="--", label="chance (.50)")]
    if has_p:
        handles.append(Line2D([], [], ls="", marker="$*$", color=INK,
                              markersize=8,
                              label="q < .05 (permutation test,\n"
                                    "FDR-corrected)"))
    axes[-1].legend(handles=handles, loc="upper left",
                    bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle("Can each emotion be told apart from neutral - in "
                 "same person and in other person?", **SUPTITLE)
    fig.tight_layout()
    _save(fig, out)


def plot_vs_neutral_gap(vsn, subjects, out):
    """Within minus cross accuracy per emotion, with paired bootstrap 95%
    CI over test sessions."""
    emotions = list(vsn)
    y = np.arange(len(emotions))
    fig, axes = plt.subplots(1, len(subjects),
                             figsize=(8, 0.38 * len(emotions) + 1.4),
                             sharey=True)
    for ax, (test, wk, ck) in zip(axes, _conditions(subjects)):
        gaps = [vsn[e]["cross"][ck]["within_minus_cross"] for e in emotions]
        for yi, g in zip(y, gaps):
            lo, hi = g["ci95"]
            # dark when CI excludes 0, i.e. reliable difference
            excludes_zero = lo > 0 or hi < 0
            ax.plot([lo, hi], [yi, yi],
                    color=INK_2 if excludes_zero else GRID, lw=2,
                    solid_capstyle="round")
            ax.plot(g["diff"], yi, "o",
                    color=INK if excludes_zero else MUTED, markersize=6)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_yticks(y, emotions)
        ax.set_ylim(len(emotions) - 0.5, -0.5)  # first emotion on top
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"tested on {test}:  within {test} - "
                     f"{ck.replace('->', ' -> ')}", loc="left", fontsize=9)
        ax.set_xlabel("accuracy lost when decoder comes from "
                      "other person")
    fig.suptitle("How much worse is cross-subject decoding?  (dot = "
                 "difference, line = 95% CI; dark = CI excludes 0)",
                 **SUPTITLE)
    fig.tight_layout()
    _save(fig, out)


def plot_vs_neutral_null(vsn, subjects, out):
    """Grid of permutation nulls: one row per emotion, one column per
    decoder (within and cross for each test subject)."""
    emotions = list(vsn)
    conds = []
    for test, wk, ck in _conditions(subjects):
        conds += [(f"within {wk}", "within", wk, WITHIN),
                  (ck.replace("->", " -> "), "cross", ck, CROSS)]
    if "null" not in vsn[emotions[0]]["within"][subjects[0]]:
        print("  (no permutation nulls saved - run `all --vs-neutral` with "
              "--n-perm to get null figure)")
        return
    fig, axes = plt.subplots(
        len(emotions), len(conds),
        figsize=(2.6 * len(conds), 1.35 * len(emotions)),
        sharex=True, squeeze=False)
    for i, e in enumerate(emotions):
        for j, (title, kind, key, color) in enumerate(conds):
            ax, r = axes[i, j], vsn[e][kind][key]
            ax.hist(r["null"], bins=25, color=GRID, edgecolor="white",
                    linewidth=0.4)
            ax.axvline(r["accuracy"], color=color, lw=2)
            ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
            ax.set_yticks([])
            ax.grid(False)
            ax.text(0.98, 0.92, f"{_p_label(r['p_value'])}\n"
                    f"{_p_label(r['q_value'], 'q')}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7,
                    bbox={"fc": "white", "ec": "none", "pad": 1,
                          "alpha": 0.8})  # stays readable over real-accuracy line
            if i == 0:  # column titles on top row only
                ax.set_title(title, loc="left", fontsize=9, color=color)
            if j == 0:  # emotion names on left column only
                ax.set_ylabel(e, rotation=0, ha="right", va="center",
                              color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("accuracy")
    fig.suptitle("Permutation tests per emotion: real accuracy (line) vs. "
                 "shuffled labels (grey)", **SUPTITLE)
    fig.tight_layout()
    _save(fig, out)


def make_vs_neutral_figures(res, select, subjects, mask, excluded,
                            patterns, out_dir):
    """All figures of `plot --vs-neutral`."""
    vsn = res["vs_neutral"]
    plot_mask(mask, excluded, out_dir / "01_mask.png")
    if select:
        plot_selection(select, subjects, out_dir / "02_selection.png")
    plot_vs_neutral_accuracy(vsn, subjects,
                             out_dir / "03_accuracy_vs_neutral.png")
    plot_vs_neutral_gap(vsn, subjects, out_dir / "04_within_minus_cross.png")
    plot_vs_neutral_null(vsn, subjects,
                         out_dir / "05_null_distributions.png")
    plot_weights(patterns, subjects,
                 out_dir / "06_weight_maps_vs_neutral.png")


def make_all_figures(res, select, emotions, subjects, mask, excluded,
                     patterns, out_dir):
    """All figures of `plot` (main analysis)."""
    within, cross, rsa = res["within"], res["cross"], res["rsa"]
    chance = 1 / len(emotions)
    plot_mask(mask, excluded, out_dir / "01_mask.png")
    if select:
        plot_selection(select, subjects, out_dir / "02_selection.png")
    plot_accuracy(within, cross, subjects, chance,
                  out_dir / "03_accuracy.png")
    plot_null(within, cross, subjects, chance,
              out_dir / "04_null_distributions.png")
    plot_recall(within, cross, subjects, emotions, chance,
                out_dir / "05_recall_per_emotion.png")
    plot_confusions(within, cross, subjects, emotions,
                    out_dir / "06_confusion_matrices.png")
    plot_pairwise(within, cross, subjects, emotions,
                  out_dir / "07_pairwise.png")
    plot_rsa(rsa, subjects, emotions, out_dir / "08_rsa.png")
    plot_weights(patterns, subjects, out_dir / "09_weight_maps.png")


# --------------------------------------------------------------------------
# Behaviour: participants' own answers vs. decoder
# --------------------------------------------------------------------------

BEHAV, BEHAV_LIGHT = "#52514e", "#b5b4ae"  # greys for answers


def _rownorm(M):
    """Counts -> share of each row (empty rows stay 0)."""
    M = np.array(M, dtype=float)
    return M / np.maximum(M.sum(1, keepdims=True), 1)


def plot_behaviour_confusions(res, train, test, out):
    """Participants' confusion matrices (top) next to decoder's
    (bottom), all row-normalised."""
    emotions = res["emotions"]
    beh, dec = res["behaviour"], res["decoder"]
    size = 1.6 + 0.5 * len(emotions)
    fig, axes = plt.subplots(2, 3, figsize=(3 * size + 1.5, 2 * size))
    # (row, col, title, matrix, is behaviour, colour)
    panels = [
        (0, 0, f"{train} answered", beh[train]["within_set"], True, BEHAV),
        (0, 1, f"{test} answered", beh[test]["within_set"], True, BEHAV),
        (1, 0, f"decoder within {train}",
         dec[f"within {train}"]["confusion"], False, WITHIN),
        (1, 1, f"decoder within {test}",
         dec[f"within {test}"]["confusion"], False, WITHIN),
        (1, 2, f"decoder {train} -> {test}",
         dec[f"{train}->{test}"]["confusion"], False, CROSS),
    ]
    for row, col, title, M, is_beh, color in panels:
        ax = axes[row, col]
        # behaviour has an extra 'other' column (answers outside set)
        col_labels = emotions + ["other"] if is_beh else None
        im = _matrix(ax, _rownorm(M), emotions, 0, 1, col_labels=col_labels)
        ax.set_title(title, loc="left", color=color)
        ax.set_ylabel("true emotion" if col == 0 else "")
        ax.tick_params(labelleft=col == 0)  # same rows in every panel
        ax.set_xlabel("chosen by participant" if is_beh
                      else "predicted by decoder")
    # empty top-right panel holds explanation
    axes[0, 2].axis("off")
    axes[0, 2].text(0, 0.5,
                    "top: participants' own answers in \n"
                    "scanner ('other' = any emotion outside\n"
                    "this set, or no response)\n\n"
                    "bottom: decoder predictions from \nbeta maps",
                    va="center", fontsize=8, color=INK_2)
    fig.colorbar(im, ax=axes, shrink=0.6, label="share of trials")
    fig.suptitle("Does decoder mix up same emotions as "
                 "participant? (rows sum to 1)", **SUPTITLE)
    _save(fig, out)


def plot_behaviour_recall(res, train, test, out):
    """Recall per emotion: both participants' answers and decoder
    (within and cross, tested on test subject)."""
    emotions = res["emotions"]
    beh, dec = res["behaviour"], res["decoder"]

    def recalls(per_emotion):
        return [per_emotion[e]["recall"] for e in emotions]

    series = [
        (f"{train} answered", recalls(beh[train]["per_emotion"]),
         BEHAV_LIGHT),
        (f"{test} answered", recalls(beh[test]["per_emotion"]), BEHAV),
        (f"decoder within {test}",
         recalls(dec[f"within {test}"]["per_emotion"]), WITHIN),
        (f"decoder {train} -> {test}",
         recalls(dec[f"{train}->{test}"]["per_emotion"]), CROSS),
    ]
    fig, ax = plt.subplots(figsize=(max(5.5, 1.4 * len(emotions)), 3.4))
    x = np.arange(len(emotions))
    width = 0.8 / len(series)
    for k, (label, vals, color) in enumerate(series):
        # bars of one emotion side by side, centred on x
        ax.bar(x - 0.4 + width * (k + 0.5), vals, width * 0.92,
               color=color, label=label)
    chance = 1 / len(emotions)
    ax.axhline(chance, color=MUTED, lw=1, ls="--")
    ax.text(len(emotions) - 0.5, chance + 0.01, "decoder chance",
            ha="right", va="bottom", color=MUTED, fontsize=8)
    ax.set_xticks(x, emotions)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("recall (TP / trials of that emotion)")
    ax.set_title("Recognised by participant vs. by decoder "
                 f"(tested on {test})", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    _save(fig, out)


def plot_behaviour_answers(res, subjects, out):
    """Full answer distribution: which of all 9 emotions was chosen for
    each true emotion."""
    emotions = res["emotions"]
    answers = res["behaviour"][subjects[0]]["confusion_answers"]
    fig, axes = plt.subplots(
        1, len(subjects),
        figsize=(len(subjects) * 5.2, 1.6 + 0.5 * len(emotions)))
    for i, (ax, s) in enumerate(zip(np.atleast_1d(axes), subjects)):
        r = res["behaviour"][s]
        im = _matrix(ax, _rownorm(r["confusion"]), emotions, 0, 1,
                     col_labels=answers)
        ax.set_title(f"{s}: {r['accuracy']:.2f} correct", loc="left",
                     color=BEHAV)
        ax.tick_params(labelleft=i == 0)  # row labels on left only
        ax.set_xlabel("chosen by participant")
    np.atleast_1d(axes)[0].set_ylabel("true emotion")
    fig.colorbar(im, ax=axes, shrink=0.8, label="share of trials")
    fig.suptitle("What did participants answer? (all response "
                 "options, rows sum to 1)", **SUPTITLE)
    _save(fig, out)


def make_behaviour_figures(res, subjects, train, test, out_dir):
    """All figures of `behaviour` stage."""
    plot_behaviour_confusions(
        res, train, test, out_dir / "01_confusion_behaviour_vs_decoder.png")
    plot_behaviour_recall(
        res, train, test, out_dir / "02_recall_behaviour_vs_decoder.png")
    plot_behaviour_answers(res, subjects, out_dir / "03_all_answers.png")
