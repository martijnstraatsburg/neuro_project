"""Figures for emotion_decoding.py. Run via `python emotion_decoding.py plot`.

Colour code used in every figure:
    blue   = within-subject   (decoder trained and tested on the same person)
    orange = cross-subject    (decoder trained on one person, tested on the other)
"""

import matplotlib

matplotlib.use("Agg")  # write files, no windows
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from nilearn import plotting

WITHIN, WITHIN_LIGHT, CROSS = "#2a78d6", "#86b6ef", "#eb6834"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#104281", "#3987e5", "#f0efec", "#e34948", "#8f1d1d"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _p_label(p):
    if p is None:
        return ""
    return "p < .001" if p <= 0.0011 else f"p = {p:.3f}".replace("0.", ".")


def _sem(values):
    v = np.asarray(list(values))
    return v.std(ddof=1) / np.sqrt(len(v))


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path.name}")


# --------------------------------------------------------------------------
# 1. Analysis mask
# --------------------------------------------------------------------------

def plot_mask(mask, excluded, out):
    display = plotting.plot_roi(mask, cmap=LinearSegmentedColormap.from_list("m", [WITHIN, WITHIN]),
                                alpha=0.55, display_mode="z", cut_coords=8, draw_cross=False,
                                title="Analysis mask (blue)" + (" - removed regions (orange)" if excluded else ""))
    for img in excluded:
        display.add_overlay(img, cmap=LinearSegmentedColormap.from_list("e", [CROSS, CROSS]), alpha=0.8)
    display.savefig(out)
    display.close()
    print(f"  {out.name}")


# --------------------------------------------------------------------------
# 2. Overall accuracy, permutation nulls, per-emotion recall
# --------------------------------------------------------------------------

def plot_accuracy(within, cross, subjects, chance, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    width = 0.36
    for i, test in enumerate(subjects):
        train = [s for s in subjects if s != test][0]
        bars = [(within[test], WITHIN, -width / 2), (cross[f"{train}->{test}"], CROSS, width / 2)]
        for r, color, dx in bars:
            ax.bar(i + dx, r["accuracy"], width * 0.94, color=color,
                   yerr=_sem(r["per_session_acc"].values()), ecolor=INK_2, capsize=3, error_kw={"lw": 0.8})
            ax.text(i + dx, r["accuracy"] + _sem(r["per_session_acc"].values()) + 0.02,
                    f"{r['accuracy']:.2f}\n{_p_label(r.get('p_value'))}".strip(),
                    ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.axhline(chance, color=MUTED, lw=1, ls="--")
    ax.text(-0.5, chance + 0.01, "chance", va="bottom", ha="left", color=MUTED, fontsize=8)
    ax.set_xticks(range(len(subjects)), [f"tested on {s}" for s in subjects])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("decoding accuracy (error bar = SEM over sessions)")
    ax.set_title("How well can the decoder tell the emotions apart?", loc="left")
    ax.legend(handles=[Patch(color=WITHIN, label="within-subject (trained on same person)"),
                       Patch(color=CROSS, label="cross-subject (trained on the other person)")],
              loc="upper left", bbox_to_anchor=(0, -0.12), ncol=1)
    _save(fig, out)


def plot_null(within, cross, subjects, chance, out):
    panels = [(f"within {s}", within[s], WITHIN) for s in subjects]
    panels += [(k, v, CROSS) for k, v in cross.items() if "->" in k]
    panels = [p for p in panels if "null" in p[1]]
    if not panels:
        print("  (no permutation nulls saved - run `all` with --n-perm to get null_distributions.png)")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 2.8), sharey=True)
    for ax, (name, r, color) in zip(np.atleast_1d(axes), panels):
        ax.hist(r["null"], bins=30, color=GRID, edgecolor="white", linewidth=0.5)
        ax.axvline(r["accuracy"], color=color, lw=2)
        ax.axvline(chance, color=MUTED, lw=1, ls="--")
        ax.set_title(name, loc="left")
        ax.text(r["accuracy"], ax.get_ylim()[1] * 0.95, f" real {r['accuracy']:.2f}\n {_p_label(r['p_value'])}",
                color=INK, va="top", fontsize=8)
        ax.set_xlabel("accuracy")
    np.atleast_1d(axes)[0].set_ylabel("# shuffled-label runs")
    fig.suptitle("Permutation tests: real accuracy (line) vs. accuracy with shuffled labels (grey)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


def plot_recall(within, cross, subjects, emotions, chance, out):
    fig, axes = plt.subplots(1, len(subjects), figsize=(max(6, 1.0 * len(emotions) * len(subjects)), 3.4),
                             sharey=True)
    x = np.arange(len(emotions))
    width = 0.38
    for ax, test in zip(axes, subjects):
        train = [s for s in subjects if s != test][0]
        w, c = within[test]["recall"], cross[f"{train}->{test}"]["recall"]
        ax.bar(x - width / 2, [w[e] for e in emotions], width * 0.94, color=WITHIN)
        ax.bar(x + width / 2, [c[e] for e in emotions], width * 0.94, color=CROSS)
        ax.axhline(chance, color=MUTED, lw=1, ls="--")
        ax.set_xticks(x, emotions, rotation=30 if len(emotions) > 4 else 0, ha="right" if len(emotions) > 4 else "center")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"tested on {test}", loc="left")
    axes[0].set_ylabel("recall (share of trials\ncorrectly recognised)")
    axes[-1].legend(handles=[Patch(color=WITHIN, label="within-subject"), Patch(color=CROSS, label="cross-subject"),
                             Line2D([], [], color=MUTED, ls="--", label="chance")],
                    loc="upper right", fontsize=8)
    fig.suptitle("Which emotions are recognised, and which transfer to the other person?",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


# --------------------------------------------------------------------------
# 3. Confusion matrices and pairwise decoding
# --------------------------------------------------------------------------

def _matrix(ax, M, labels, vmin, vmax, fmt="{:.2f}", mask_diag=False, col_labels=None):
    M = np.array(M, dtype=float)
    col_labels = labels if col_labels is None else col_labels
    shown = np.ma.masked_where(np.eye(*M.shape, dtype=bool), M) if mask_diag else M
    im = ax.imshow(shown, cmap=SEQ, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if len(col_labels) <= 10:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if mask_diag and i == j:
                    continue
                dark = (M[i, j] - vmin) / (vmax - vmin) > 0.55
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if dark else INK)
    return im


def plot_confusions(within, cross, subjects, emotions, out):
    size = 1.5 + 0.45 * len(emotions)
    fig, axes = plt.subplots(len(subjects), 2, figsize=(2 * size + 1, len(subjects) * size))
    for row, test in enumerate(subjects):
        train = [s for s in subjects if s != test][0]
        for col, (name, r) in enumerate([(f"within {test}", within[test]),
                                         (f"{train} -> {test}", cross[f"{train}->{test}"])]):
            cm = np.array(r["confusion"], dtype=float)
            cm = cm / cm.sum(1, keepdims=True)
            im = _matrix(axes[row, col], cm, emotions, 0, 1)
            axes[row, col].set_title(name, loc="left", color=WITHIN if col == 0 else CROSS)
            axes[row, col].set_ylabel("true emotion" if col == 0 else "")
            axes[row, col].set_xlabel("predicted emotion" if row == len(subjects) - 1 else "")
    fig.colorbar(im, ax=axes, shrink=0.6, label="share of trials")
    fig.suptitle("Confusion matrices: which emotions get mixed up? (rows sum to 1)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    _save(fig, out)


def plot_pairwise(within, cross, subjects, emotions, out):
    pw_w, pw_c = within.get("pairwise", {}), cross.get("pairwise", {})
    if not pw_w:
        return
    conds = [(f"within {s}", WITHIN, lambda e1, e2, s=s: pw_w.get(f"{s}:{e1}-{e2}", pw_w.get(f"{s}:{e2}-{e1}")))
             for s in subjects]
    for a in subjects:
        b = [s for s in subjects if s != a][0]
        conds.append((f"{a} -> {b}", CROSS,
                      lambda e1, e2, k=f"{a}->{b}": pw_c.get(f"{k}:{e1}-{e2}", pw_c.get(f"{k}:{e2}-{e1}"))))
    size = 1.2 + 0.42 * len(emotions)
    fig, axes = plt.subplots(1, len(conds), figsize=(size * len(conds), size + 0.6))
    for ax, (name, color, get) in zip(axes, conds):
        M = np.array([[get(e1, e2) if e1 != e2 else np.nan for e2 in emotions] for e1 in emotions], dtype=float)
        im = _matrix(ax, M, emotions, 0.5, 1.0, mask_diag=True)
        ax.set_title(name, loc="left", color=color)
    fig.colorbar(im, ax=axes, shrink=0.7, label="pairwise accuracy (chance = .50)")
    fig.suptitle("Pairwise decoding: how easily can each pair of emotions be told apart?",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    _save(fig, out)


# --------------------------------------------------------------------------
# 4. Representational similarity
# --------------------------------------------------------------------------

def plot_rsa(rsa, subjects, emotions, out):
    fig = plt.figure(figsize=(12, 3.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.45)
    rdms = [np.array(rsa["rdm"][s]) for s in subjects]
    vmax = max(r.max() for r in rdms)
    for i, (s, rdm) in enumerate(zip(subjects, rdms)):
        ax = fig.add_subplot(gs[i])
        im = _matrix(ax, rdm, emotions, 0, vmax, mask_diag=True)
        ax.set_title(f"RDM {s}", loc="left")
    fig.colorbar(im, ax=fig.axes[:2], shrink=0.7, label="dissimilarity (1 - r)")

    ax = fig.add_subplot(gs[2])
    x = np.arange(len(emotions))
    width = 0.27
    series = [(f"{subjects[0]} odd vs even sessions", WITHIN, rsa["split_half_r"][subjects[0]]),
              (f"{subjects[1]} odd vs even sessions", WITHIN_LIGHT, rsa["split_half_r"][subjects[1]]),
              (f"{subjects[0]} vs {subjects[1]}", CROSS, rsa["cross_subject_r"])]
    for k, (label, color, vals) in enumerate(series):
        ax.bar(x + (k - 1) * width, [vals[e] for e in emotions], width * 0.94, color=color, label=label)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks(x, emotions, rotation=30 if len(emotions) > 4 else 0, ha="right" if len(emotions) > 4 else "center")
    ax.set_ylabel("pattern correlation r")
    ax.set_title("Same emotion, how similar is the brain pattern?", loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.22 if len(emotions) > 4 else -0.1), ncol=1)
    fig.suptitle(f"Representational similarity  (RDM similarity between subjects: Spearman rho = {rsa['rdm_spearman']})",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    _save(fig, out)


# --------------------------------------------------------------------------
# 5. Emotion selection table
# --------------------------------------------------------------------------

def plot_selection(select, subjects, out):
    emotions = [r["emotion"] for r in select]
    cols = [f"within_{subjects[0]}", f"within_{subjects[1]}",
            f"{subjects[0]}->{subjects[1]}", f"{subjects[1]}->{subjects[0]}"]
    M = np.array([[r[c] for c in cols] for r in select], dtype=float)
    r_vals = np.array([r["pattern_r"] for r in select], dtype=float)

    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(7.5, 0.4 * len(emotions) + 1.6),
                                   gridspec_kw={"width_ratios": [4, 1.4], "wspace": 0.08})
    im = ax.imshow(M, cmap=SEQ, vmin=0.5, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n").replace("->", " ->\n") for c in cols])
    ax.set_yticks(range(len(emotions)), emotions)
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 0.78 else INK)
    ax.set_title("Each emotion vs neutral: accuracy (chance = .50)", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

    ax_r.barh(range(len(emotions)), r_vals, color=CROSS, height=0.6)
    ax_r.axvline(0, color=INK_2, lw=0.8)
    ax_r.set_ylim(len(emotions) - 0.5, -0.5)
    ax_r.set_yticks([])
    ax_r.grid(axis="x")
    ax_r.grid(axis="y", visible=False)
    ax_r.set_title("pattern r\nbetween subjects", loc="left")
    _save(fig, out)


# --------------------------------------------------------------------------
# 6. Decoder weight maps (Haufe activation patterns)
# --------------------------------------------------------------------------

def plot_weights(patterns, subjects, out):
    labels = patterns[subjects[0]][0]
    fig, axes = plt.subplots(len(labels), len(subjects), figsize=(4.6 * len(subjects), 1.9 * len(labels)),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.15})
    axes = np.atleast_2d(axes)
    for row, label in enumerate(labels):
        datas = [np.asarray(patterns[s][1][row].dataobj) for s in subjects]
        flat = [d[d != 0] for d in datas]
        r = np.corrcoef(flat[0], flat[1])[0, 1]
        for col, s in enumerate(subjects):
            img = patterns[s][1][row]
            vals = np.abs(flat[col])
            plotting.plot_glass_brain(
                img, axes=axes[row, col], display_mode="lzr", plot_abs=False, cmap=DIV, colorbar=True,
                threshold=np.percentile(vals, 95), vmax=np.percentile(vals, 99.9),
                title=f"{label} - {s}" + (f"   (r = {r:.2f})" if col == len(subjects) - 1 else ""))
    fig.suptitle("Where in the brain does each emotion show up?  Decoder activation patterns (Haufe), top 5% voxels\n"
                 "red = more active for this emotion than the others, blue = less;  "
                 "r = similarity of the two subjects' whole-brain maps",
                 x=0.12, ha="left", fontweight="bold", fontsize=10, y=0.98)
    _save(fig, out)


# --------------------------------------------------------------------------
# 7. Each emotion vs neutral (--vs-neutral)
# --------------------------------------------------------------------------

def _conditions(subjects):
    """(test subject, within key, cross key) for each tested subject."""
    return [(t, t, f"{[s for s in subjects if s != t][0]}->{t}") for t in subjects]


def plot_vs_neutral_accuracy(vsn, subjects, out):
    emotions = list(vsn)
    x = np.arange(len(emotions))
    width = 0.38
    has_p = any("p_value" in vsn[e]["within"][subjects[0]] for e in emotions)
    fig, axes = plt.subplots(1, len(subjects), figsize=(max(6.5, 0.85 * len(emotions) * len(subjects)), 3.6),
                             sharey=True)
    for ax, (test, wk, ck) in zip(axes, _conditions(subjects)):
        for dx, color, get in [(-width / 2, WITHIN, lambda e: vsn[e]["within"][wk]),
                               (width / 2, CROSS, lambda e: vsn[e]["cross"][ck])]:
            rs = [get(e) for e in emotions]
            accs = [r["accuracy"] for r in rs]
            sems = [_sem(r["per_session_acc"].values()) for r in rs]
            ax.bar(x + dx, accs, width * 0.94, color=color, yerr=sems, ecolor=INK_2, capsize=2,
                   error_kw={"lw": 0.7})
            for xi, r, a, s in zip(x + dx, rs, accs, sems):
                if r.get("p_value", 1) < 0.05:
                    ax.text(xi, a + s + 0.01, "*", ha="center", va="bottom", fontsize=11, color=INK)
        ax.axhline(0.5, color=MUTED, lw=1, ls="--")
        ax.set_xticks(x, emotions, rotation=30, ha="right")
        ax.set_ylim(0, 1.12)
        ax.set_title(f"tested on {test}", loc="left")
    axes[0].set_ylabel("accuracy emotion vs neutral\n(error bar = SEM over sessions)")
    handles = [Patch(color=WITHIN, label="within-subject"), Patch(color=CROSS, label="cross-subject"),
               Line2D([], [], color=MUTED, ls="--", label="chance (.50)")]
    if has_p:
        handles.append(Line2D([], [], ls="", marker="$*$", color=INK, markersize=8,
                              label="p < .05 (permutation test)"))
    axes[-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.suptitle("Can each emotion be told apart from neutral - in the same person and in the other person?",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


def plot_vs_neutral_gap(vsn, subjects, out):
    """Within minus cross accuracy per emotion, with bootstrap 95% CI over test sessions."""
    emotions = list(vsn)
    y = np.arange(len(emotions))
    fig, axes = plt.subplots(1, len(subjects), figsize=(8, 0.38 * len(emotions) + 1.4), sharey=True)
    for ax, (test, wk, ck) in zip(axes, _conditions(subjects)):
        gaps = [vsn[e]["cross"][ck]["within_minus_cross"] for e in emotions]
        for yi, g in zip(y, gaps):
            lo, hi = g["ci95"]
            excludes_zero = lo > 0 or hi < 0
            ax.plot([lo, hi], [yi, yi], color=INK_2 if excludes_zero else GRID, lw=2, solid_capstyle="round")
            ax.plot(g["diff"], yi, "o", color=INK if excludes_zero else MUTED, markersize=6)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_yticks(y, emotions)
        ax.set_ylim(len(emotions) - 0.5, -0.5)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"tested on {test}:  within {test} - {ck.replace('->', ' -> ')}", loc="left", fontsize=9)
        ax.set_xlabel("accuracy lost when the decoder comes from the other person")
    fig.suptitle("How much worse is cross-subject decoding?  (dot = difference, line = 95% CI;"
                 " dark = CI excludes 0)", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


def plot_vs_neutral_null(vsn, subjects, out):
    emotions = list(vsn)
    conds = []
    for test, wk, ck in _conditions(subjects):
        conds += [(f"within {wk}", "within", wk, WITHIN), (ck.replace("->", " -> "), "cross", ck, CROSS)]
    if "null" not in vsn[emotions[0]]["within"][subjects[0]]:
        print("  (no permutation nulls saved - run `all --vs-neutral` with --n-perm to get the null figure)")
        return
    fig, axes = plt.subplots(len(emotions), len(conds), figsize=(2.6 * len(conds), 1.35 * len(emotions)),
                             sharex=True, squeeze=False)
    for i, e in enumerate(emotions):
        for j, (title, kind, key, color) in enumerate(conds):
            ax, r = axes[i, j], vsn[e][kind][key]
            ax.hist(r["null"], bins=25, color=GRID, edgecolor="white", linewidth=0.4)
            ax.axvline(r["accuracy"], color=color, lw=2)
            ax.axvline(0.5, color=MUTED, lw=0.8, ls="--")
            ax.set_yticks([])
            ax.grid(False)
            ax.text(0.98, 0.92, _p_label(r["p_value"]), transform=ax.transAxes, ha="right", va="top", fontsize=7)
            if i == 0:
                ax.set_title(title, loc="left", fontsize=9, color=color)
            if j == 0:
                ax.set_ylabel(e, rotation=0, ha="right", va="center", color=INK)
    for ax in axes[-1]:
        ax.set_xlabel("accuracy")
    fig.suptitle("Permutation tests per emotion: real accuracy (line) vs. shuffled labels (grey)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    _save(fig, out)


def make_vs_neutral_figures(res, select, subjects, mask, excluded, patterns, out_dir):
    vsn = res["vs_neutral"]
    plot_mask(mask, excluded, out_dir / "01_mask.png")
    if select:
        plot_selection(select, subjects, out_dir / "02_selection.png")
    plot_vs_neutral_accuracy(vsn, subjects, out_dir / "03_accuracy_vs_neutral.png")
    plot_vs_neutral_gap(vsn, subjects, out_dir / "04_within_minus_cross.png")
    plot_vs_neutral_null(vsn, subjects, out_dir / "05_null_distributions.png")
    plot_weights(patterns, subjects, out_dir / "06_weight_maps_vs_neutral.png")


def make_all_figures(res, select, emotions, subjects, mask, excluded, patterns, out_dir):
    within, cross, rsa = res["within"], res["cross"], res["rsa"]
    chance = 1 / len(emotions)
    plot_mask(mask, excluded, out_dir / "01_mask.png")
    if select:
        plot_selection(select, subjects, out_dir / "02_selection.png")
    plot_accuracy(within, cross, subjects, chance, out_dir / "03_accuracy.png")
    plot_null(within, cross, subjects, chance, out_dir / "04_null_distributions.png")
    plot_recall(within, cross, subjects, emotions, chance, out_dir / "05_recall_per_emotion.png")
    plot_confusions(within, cross, subjects, emotions, out_dir / "06_confusion_matrices.png")
    plot_pairwise(within, cross, subjects, emotions, out_dir / "07_pairwise.png")
    plot_rsa(rsa, subjects, emotions, out_dir / "08_rsa.png")
    plot_weights(patterns, subjects, out_dir / "09_weight_maps.png")


# --------------------------------------------------------------------------
# Behaviour: participants' own answers vs. the decoder
# --------------------------------------------------------------------------

BEHAV, BEHAV_LIGHT = "#52514e", "#b5b4ae"


def _rownorm(M):
    M = np.array(M, dtype=float)
    return M / np.maximum(M.sum(1, keepdims=True), 1)


def plot_behaviour_confusions(res, train, test, out):
    emotions = res["emotions"]
    beh, dec = res["behaviour"], res["decoder"]
    size = 1.6 + 0.5 * len(emotions)
    fig, axes = plt.subplots(2, 3, figsize=(3 * size + 1.5, 2 * size))
    panels = [
        (0, 0, f"{train} answered", beh[train]["within_set"], True, BEHAV),
        (0, 1, f"{test} answered", beh[test]["within_set"], True, BEHAV),
        (1, 0, f"decoder within {train}", dec[f"within {train}"]["confusion"], False, WITHIN),
        (1, 1, f"decoder within {test}", dec[f"within {test}"]["confusion"], False, WITHIN),
        (1, 2, f"decoder {train} -> {test}", dec[f"{train}->{test}"]["confusion"], False, CROSS),
    ]
    for row, col, title, M, is_beh, color in panels:
        ax = axes[row, col]
        im = _matrix(ax, _rownorm(M), emotions, 0, 1, col_labels=emotions + ["other"] if is_beh else None)
        ax.set_title(title, loc="left", color=color)
        ax.set_ylabel("true emotion" if col == 0 else "")
        ax.tick_params(labelleft=col == 0)  # same rows in every panel
        ax.set_xlabel("chosen by participant" if is_beh else "predicted by decoder")
    axes[0, 2].axis("off")
    axes[0, 2].text(0, 0.5, "top: participants' own answers in the\nscanner ('other' = any emotion outside\n"
                    "this set, or no response)\n\nbottom: decoder predictions from the\nbeta maps",
                    va="center", fontsize=8, color=INK_2)
    fig.colorbar(im, ax=axes, shrink=0.6, label="share of trials")
    fig.suptitle("Does the decoder mix up the same emotions as the participant? (rows sum to 1)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    _save(fig, out)


def plot_behaviour_recall(res, train, test, out):
    emotions = res["emotions"]
    beh, dec = res["behaviour"], res["decoder"]
    series = [
        (f"{train} answered", [beh[train]["per_emotion"][e]["recall"] for e in emotions], BEHAV_LIGHT),
        (f"{test} answered", [beh[test]["per_emotion"][e]["recall"] for e in emotions], BEHAV),
        (f"decoder within {test}", [dec[f"within {test}"]["per_emotion"][e]["recall"] for e in emotions], WITHIN),
        (f"decoder {train} -> {test}", [dec[f"{train}->{test}"]["per_emotion"][e]["recall"] for e in emotions], CROSS),
    ]
    fig, ax = plt.subplots(figsize=(max(5.5, 1.4 * len(emotions)), 3.4))
    x = np.arange(len(emotions))
    width = 0.8 / len(series)
    for k, (label, vals, color) in enumerate(series):
        ax.bar(x - 0.4 + width * (k + 0.5), vals, width * 0.92, color=color, label=label)
    ax.axhline(1 / len(emotions), color=MUTED, lw=1, ls="--")
    ax.text(len(emotions) - 0.5, 1 / len(emotions) + 0.01, "decoder chance", ha="right", va="bottom",
            color=MUTED, fontsize=8)
    ax.set_xticks(x, emotions)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("recall (TP / trials of that emotion)")
    ax.set_title(f"Recognised by the participant vs. by the decoder (tested on {test})", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    _save(fig, out)


def plot_behaviour_answers(res, subjects, out):
    """Full answer distribution: which of all 9 emotions was chosen for each true emotion."""
    emotions, answers = res["emotions"], res["behaviour"][subjects[0]]["confusion_answers"]
    fig, axes = plt.subplots(1, len(subjects), figsize=(len(subjects) * 5.2, 1.6 + 0.5 * len(emotions)))
    for i, (ax, s) in enumerate(zip(np.atleast_1d(axes), subjects)):
        im = _matrix(ax, _rownorm(res["behaviour"][s]["confusion"]), emotions, 0, 1, col_labels=answers)
        ax.set_title(f"{s}: {res['behaviour'][s]['accuracy']:.2f} correct", loc="left", color=BEHAV)
        ax.tick_params(labelleft=i == 0)
        ax.set_xlabel("chosen by participant")
    np.atleast_1d(axes)[0].set_ylabel("true emotion")
    fig.colorbar(im, ax=axes, shrink=0.8, label="share of trials")
    fig.suptitle("What did the participants answer? (all response options, rows sum to 1)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    _save(fig, out)


def make_behaviour_figures(res, subjects, train, test, out_dir):
    plot_behaviour_confusions(res, train, test, out_dir / "01_confusion_behaviour_vs_decoder.png")
    plot_behaviour_recall(res, train, test, out_dir / "02_recall_behaviour_vs_decoder.png")
    plot_behaviour_answers(res, subjects, out_dir / "03_all_answers.png")
