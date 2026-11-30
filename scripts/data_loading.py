"""Loading SPM beta maps: index, analysis mask and masked features.

Research team already ran first-level GLM in SPM12, so input of
this project is one beta map per subject x session x task x emotion x
modality. This module turns those NIfTI files into feature matrix
decoders work on:

    index_betas()     table of all beta maps (one row per file) with its
                      subject, session, task, emotion, modality and path.
    analysis_mask()   voxels that have valid beta in *every* map of both
                      subjects, optionally restricted to an ROI and/or with
                      regions (e.g. V1/V2) removed.
    load_features()   (X, meta): masked maps of one task x modality as
                      an (n_maps, n_voxels) array, z-scored per session,
                      plus matching rows of index.

Reading ~380 NIfTI files is by far slowest step, so masks and feature
matrices are cached in config.CACHE_DIR. Cache file names contain
*data tag* (see data_tag()) such as 'wholebrain' or
'wholebrain_no-visual_canlab2018', so different masks never share cache.
Delete cache folder whenever beta maps or masks change.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from nilearn.image import load_img, math_img, new_img_like, resample_to_img
from nilearn.maskers import NiftiMasker
from nilearn.masking import intersect_masks

from .config import ALL_EMOTIONS, CACHE_DIR, DATA_DIR, GLM_VERSION, SUBJECTS


def index_betas():
    """Table of all beta maps of both subjects, all tasks.

    Maps live in data/sub-001_<modality>_<task>/<GLM_VERSION>/<emotion>/
    (see config.py). File names look like
    sub-001_ses-01_run-3_recog_anger_audiovisual.nii, i.e. six
    '_'-separated parts: subject, session, run, task, emotion and
    modality. Files that do not follow this pattern, or whose emotion is
    not in ALL_EMOTIONS (e.g. neutralA/neutralB), are skipped.

    Per task, only sessions that *both* subjects have are kept (Sub003
    has no ses-04 but extra ses-20..24), so both subjects contribute
    same 18 sessions, as in original recog data set.

    Returns DataFrame with columns subject ('Sub001'), session
    ('Ses01'), task, emotion, modality and path.
    """
    rows = []
    for sub in SUBJECTS:
        sub_id = f"sub-{sub[3:]}"  # Sub001 -> sub-001
        pattern = (f"{sub_id}_*_*/{GLM_VERSION}/*/"
                   f"{sub_id}_ses-*_run-*_*_*_*.nii")
        for path in sorted(DATA_DIR.glob(pattern)):
            parts = path.stem.split("_")
            if len(parts) != 6 or parts[4] not in ALL_EMOTIONS:
                continue
            rows.append({
                "subject": sub,
                "session": "Ses" + parts[1].split("-")[1],  # ses-01 -> Ses01
                "task": parts[3],
                "emotion": parts[4],
                "modality": parts[5],
                "path": str(path),
            })
    index = pd.DataFrame(rows)
    if index.empty:
        raise SystemExit(f"No beta maps found under {DATA_DIR}/sub-*_*_*/"
                         f"{GLM_VERSION}/")
    # keep sessions shared by all subjects, per task x modality
    n_subjects = (index.groupby(["task", "modality", "session"])
                  .subject.transform("nunique"))
    return index[n_subjects == len(SUBJECTS)].reset_index(drop=True)


def shared_mask(index):
    """Voxels with valid beta (finite, non-zero) in every map of both
    subjects.

    New data has no SPM mask.nii; SPM writes NaN outside its analysis
    mask, so this is intersection of per-session SPM masks.
    """
    mask = None
    for p in index.path:
        d = np.asarray(load_img(p).dataobj)
        valid = np.isfinite(d) & (d != 0)
        mask = valid if mask is None else mask & valid
    assert mask is not None, "no beta maps found"
    return new_img_like(index.path.iloc[0], mask.astype("int8"))


def mask_name(path):
    """Short name of mask file: masks/visual.nii.gz -> 'visual'."""
    return Path(path).name.split(".")[0]


def data_tag(roi_mask=None, exclude_masks=()):
    """Name for cache/results/figure files, e.g. 'wholebrain' or
    'wholebrain_no-visual'."""
    parts = [mask_name(roi_mask) if roi_mask else "wholebrain"]
    parts += [f"no-{mask_name(m)}" for m in exclude_masks]
    return "_".join(parts)


def analysis_mask(roi_mask=None, exclude_masks=()):
    """Shared mask of both subjects, optionally limited to an ROI and with
    excluded regions (e.g. V1/V2) removed. Cached as NIfTI.

    roi_mask:       path of mask; only voxels inside it are kept.
    exclude_masks:  paths of masks whose voxels are removed.

    Both kinds of mask are resampled to beta-map grid first (nearest
    neighbour, so they stay binary).
    """
    path = CACHE_DIR / f"mask_{data_tag(roi_mask, exclude_masks)}.nii.gz"
    if path.exists():
        return load_img(path)
    mask = shared_mask(index_betas())
    if roi_mask:
        roi = resample_to_img(load_img(roi_mask), mask,
                              interpolation="nearest")
        # threshold=1: keep voxels that are in both mask and ROI
        mask = intersect_masks([mask, roi], threshold=1, connected=False)
    for m in exclude_masks:
        excl = resample_to_img(load_img(m), mask, interpolation="nearest")
        # keep voxels inside mask (m > 0) and outside excluded
        # region (e <= 0)
        mask = math_img("np.logical_and(m > 0, e <= 0).astype('int8')",
                        m=mask, e=excl)
    CACHE_DIR.mkdir(exist_ok=True)
    mask.to_filename(path)
    return mask


def load_features(task, modality, roi_mask=None, exclude_masks=()):
    """Masked, session-wise z-scored beta patterns for all 9 emotions.

    Returns (X, meta) with X of shape (n_maps, n_voxels) and meta rows
    of index_betas() for this task x modality, in same order as X.
    Raw (not z-scored) matrix is cached because reading ~380 NIfTI
    files is slowest step.
    """
    tag = data_tag(roi_mask, exclude_masks)
    cache = CACHE_DIR / f"X_{task}_{modality}_{tag}.npz"
    index = index_betas()
    keep = (index.task == task) & (index.modality == modality)
    meta = index[keep].reset_index(drop=True)

    if cache.exists():
        X = np.load(cache)["X"]
    else:
        mask = analysis_mask(roi_mask, exclude_masks)
        masker = NiftiMasker(mask_img=mask).fit()
        # NaNs left inside mask (should be none) are set to 0
        X = np.nan_to_num(masker.transform(list(meta.path)))
        CACHE_DIR.mkdir(exist_ok=True)
        np.savez_compressed(cache, X=X)
        print(f"Cached {X.shape} to {cache}")

    return zscore_sessions(X, meta), meta


def zscore_sessions(X, meta):
    """z-score each voxel within each session (across 9 emotion maps of
    that session) to remove session/subject offsets -- proposal, Decoding.

    After this, voxel only carries how much more or less it responds to
    one emotion than to other emotions of same session, which is
    what decoder should use. 1e-8 avoids dividing by zero for
    voxels that are constant within session.
    """
    X = X.copy()
    groups = meta.groupby(["subject", "session"]).groups
    for _, idx in groups.items():
        block = X[idx]
        X[idx] = (block - block.mean(0)) / (block.std(0) + 1e-8)
    return X
