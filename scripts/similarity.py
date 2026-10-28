"""Aim 3: representational similarity (pattern correlations and RDMs).

Decoding asks whether emotions *can be told apart*; this module asks
whether emotion patterns themselves are similar across subjects:

    cross_subject_r   per emotion: Pearson r between two subjects'
                      mean pattern (over sessions) of that emotion.
    split_half_r      per subject and emotion: r between mean pattern
                      of odd and of even sessions. This is
                      noise ceiling: cross-subject r can hardly be higher
                      than how well subject's pattern replicates within
                      that subject.
    rdm               per subject: representational dissimilarity matrix,
                      1 - correlation between mean emotion patterns.
    rdm_spearman      Spearman rho between upper triangles of two
                      subjects' RDMs: do emotions relate to each other
                      in same way in both brains, even if voxel
                      patterns themselves differ?

stat_p() is small helper used here and in stages.py to turn SciPy test
result into plain floats.
"""

import numpy as np
from scipy.stats import pearsonr, spearmanr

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


def rsa(X, meta, emotions):
    """Pattern correlations and RDMs of given emotions (see module
    docstring for what each output means)."""
    out = {"cross_subject_r": {}, "split_half_r": {s: {} for s in SUBJECTS}}
    P = {s: mean_patterns(X, meta, s, emotions) for s in SUBJECTS}
    a, b = SUBJECTS
    for i, e in enumerate(emotions):
        r = stat_p(pearsonr(P[a][i], P[b][i]))[0]
        out["cross_subject_r"][e] = round(r, 3)

    # Upper bound: odd vs even sessions within each subject
    for s in SUBJECTS:
        ses = sorted(meta[meta.subject == s].session.unique())
        odd = mean_patterns(X, meta, s, emotions, ses[0::2])
        even = mean_patterns(X, meta, s, emotions, ses[1::2])
        for i, e in enumerate(emotions):
            r = stat_p(pearsonr(odd[i], even[i]))[0]
            out["split_half_r"][s][e] = round(r, 3)

    # RDMs (1 - correlation between emotion patterns) and their similarity
    rdms = {s: 1 - np.corrcoef(P[s]) for s in SUBJECTS}
    iu = np.triu_indices(len(emotions), 1)  # upper triangle, no diagonal
    out["rdm"] = {s: rdms[s].round(3).tolist() for s in SUBJECTS}
    rho = stat_p(spearmanr(rdms[a][iu], rdms[b][iu]))[0]
    out["rdm_spearman"] = round(rho, 3)
    return out
