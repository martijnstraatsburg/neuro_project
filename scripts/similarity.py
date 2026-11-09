"""Aim 3: representational similarity (pattern correlations and RDMs).

Decoding asks whether emotions *can be told apart*; this module asks
whether emotion patterns themselves are similar across subjects:

    cross_subject_r   per emotion: Pearson r between two subjects'
                      mean pattern (over sessions) of that emotion.
    split_half_r      per subject and emotion: r between mean pattern
                      of odd and of even sessions.
    reliability       split_half_r stepped up with Spearman-Brown,
                      2r / (1 + r): each half has only half of sessions,
                      whereas cross_subject_r uses all of them.
    noise_ceiling     sqrt(reliability A * reliability B): highest
                      cross_subject_r these data could show. None if either
                      reliability is not positive.
    *_ci95            95% CI over sessions (see jackknife_ci).
    minus_neutral     same statistics after subtracting neutral map of same
                      session: similarity of what is specific to emotion,
                      rather than what it shares with neutral condition.
    rdm               per subject: representational dissimilarity matrix,
                      1 - correlation between mean emotion patterns.
    rdm_spearman      Spearman rho between upper triangles of two
                      subjects' RDMs: do emotions relate to each other
                      in same way in both brains, even if voxel
                      patterns themselves differ?
    rdm_p             exact one-sided permutation p of rdm_spearman (see
                      rdm_permutation_p).

stat_p() is small helper used here and in stages.py to turn SciPy test
result into plain floats.
"""

import itertools

import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr
from scipy.stats import t as t_dist

from .config import SUBJECTS


def stat_p(result):
    """(statistic, p) of scipy.stats test result as plain floats."""
    r, p = np.asarray(result, dtype=float)[:2]
    return float(r), float(p)


def mean_patterns(X, meta, subject, emotions, sessions=None):
    """(n_emotions, n_voxels) mean pattern per emotion of one subject,
    averaged over all sessions or only over given ones."""
    m = (meta.subject == subject)
    if sessions is not None:
        m &= meta.session.isin(sessions)
    return np.stack([X[(m & (meta.emotion == e)).to_numpy()].mean(0)
                     for e in emotions])


def session_maps(X, meta, subject, emotion):
    """(session names, (n_sessions, n_voxels) maps) of one emotion of one
    subject, sorted by session."""
    rows = meta[(meta.subject == subject)
                & (meta.emotion == emotion)].sort_values("session")
    return rows.session.tolist(), X[rows.index.to_numpy()].astype(np.float64)


def corr_rows(A, b):
    """Pearson r of every row of A with vector b."""
    A = A - A.mean(1, keepdims=True)
    b = b - b.mean()
    return A @ b / (np.linalg.norm(A, axis=1) * np.linalg.norm(b))


def jackknife_ci(r, maps_a, maps_b):
    """95% CI of r = corr(mean of maps_a, mean of maps_b), with sessions as
    unit of sampling.

    Delete-one-session jackknife on Fisher z, variances of two independent
    groups of sessions added, t critical value. Not bootstrap: resampling
    sessions with replacement leaves fewer distinct sessions in each mean,
    so resampled r is biased low (Sub001 anger split-half: observed .46,
    bootstrap mean .29) and percentile CI barely reaches observed value.
    """
    mean_a, mean_b = maps_a.mean(0), maps_b.mean(0)
    var = 0.0
    for maps, other in [(maps_a, mean_b), (maps_b, mean_a)]:
        n = len(maps)
        left_out = (maps.sum(0) - maps) / (n - 1)
        z = np.arctanh(corr_rows(left_out, other))
        var += (n - 1) / n * ((z - z.mean()) ** 2).sum()
    half = t_dist.ppf(0.975, len(maps_a) + len(maps_b) - 2) * np.sqrt(var)
    return np.tanh(np.arctanh(r) + np.array([-half, half]))


def spearman_brown(r):
    """Reliability of full data from correlation between its two halves."""
    return 2 * r / (1 + r)


def pattern_statistics(maps):
    """Cross-subject r, split-half r, reliability and noise ceiling, with
    CIs. maps: subject -> emotion -> (n_sessions, n_voxels) array."""
    a, b = SUBJECTS
    out = {"cross_subject_r": {}, "cross_subject_ci95": {},
           "split_half_r": {s: {} for s in SUBJECTS},
           "reliability": {s: {} for s in SUBJECTS},
           "reliability_ci95": {s: {} for s in SUBJECTS},
           "noise_ceiling": {}}
    for e in maps[a]:
        r = stat_p(pearsonr(maps[a][e].mean(0), maps[b][e].mean(0)))[0]
        out["cross_subject_r"][e] = round(r, 3)
        out["cross_subject_ci95"][e] = (
            jackknife_ci(r, maps[a][e], maps[b][e]).round(3).tolist())

        # odd vs even sessions within each subject
        rel = {}
        for s in SUBJECTS:
            odd, even = maps[s][e][0::2], maps[s][e][1::2]
            r = stat_p(pearsonr(odd.mean(0), even.mean(0)))[0]
            rel[s] = spearman_brown(r)
            out["split_half_r"][s][e] = round(r, 3)
            out["reliability"][s][e] = round(rel[s], 3)
            out["reliability_ci95"][s][e] = spearman_brown(
                jackknife_ci(r, odd, even)).round(3).tolist()
        out["noise_ceiling"][e] = (
            round(float(np.sqrt(rel[a] * rel[b])), 3)
            if rel[a] > 0 and rel[b] > 0 else None)
    return out


def rdm_permutation_p(rdm_a, rdm_b):
    """Exact permutation p of Spearman rho between two RDMs (Mantel test).

    Pairs of emotions are not independent, so p of spearmanr does not
    apply. Instead rows and columns of one RDM are relabelled with every
    ordering of emotions; p = share of orderings with rho >= observed
    (one-sided, observed ordering included). Returns (p, n_orderings): with
    n emotions p cannot go below 1 / n!, so 3 emotions (6 orderings) can
    never reach significance.
    """
    n = len(rdm_a)
    i, j = np.triu_indices(n, 1)
    ranks_a = rankdata(rdm_a[i, j])
    # Spearman = Pearson on ranks; relabelling only reorders ranks of b, so
    # ranks are computed once
    ranks_b = np.zeros((n, n))
    ranks_b[i, j] = ranks_b[j, i] = rankdata(rdm_b[i, j])
    orders = np.array(list(itertools.permutations(range(n))))
    rhos = corr_rows(ranks_b[orders[:, i], orders[:, j]], ranks_a)
    observed = corr_rows(ranks_b[i, j][None], ranks_a)[0]
    # small tolerance: ties must count as >= despite rounding errors
    return float(np.mean(rhos >= observed - 1e-9)), len(orders)


def rsa(X, meta, emotions):
    """Pattern correlations and RDMs of given emotions (see module
    docstring for what each output means)."""
    sessions, maps = {}, {}
    for s in SUBJECTS:
        maps[s] = {}
        for e in emotions:
            sessions[s, e], maps[s][e] = session_maps(X, meta, s, e)
    out = pattern_statistics(maps)

    # Same statistics on emotion minus neutral of same session
    minus = {}
    for s in SUBJECTS:
        ses_neutral, neutral = session_maps(X, meta, s, "neutral")
        minus[s] = {}
        for e in emotions:
            if e == "neutral":
                continue
            if sessions[s, e] != ses_neutral:
                raise ValueError(f"{s}: sessions of {e} and neutral differ")
            minus[s][e] = maps[s][e] - neutral
    out["minus_neutral"] = pattern_statistics(minus)

    # RDMs (1 - correlation between emotion patterns) and their similarity
    P = {s: mean_patterns(X, meta, s, emotions) for s in SUBJECTS}
    a, b = SUBJECTS
    rdms = {s: 1 - np.corrcoef(P[s]) for s in SUBJECTS}
    iu = np.triu_indices(len(emotions), 1)  # upper triangle, no diagonal
    out["rdm"] = {s: rdms[s].round(3).tolist() for s in SUBJECTS}
    rho = stat_p(spearmanr(rdms[a][iu], rdms[b][iu]))[0]
    out["rdm_spearman"] = round(rho, 3)
    out["rdm_p"], out["rdm_n_orderings"] = rdm_permutation_p(rdms[a], rdms[b])
    return out
