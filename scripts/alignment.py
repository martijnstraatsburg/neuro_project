"""Functional alignment (fmralign; Haxby et al. 2020, Bazeille et al. 2021).

Cross-subject decoding assumes that voxel v means same thing in both
brains after normalisation to MNI. Haxby et al. (2020) argue that it does
not: shared information sits in idiosyncratic fine-scale topographies.
Functional alignment learns mapping R from training subject's voxels
to test subject's voxels from responses to *same conditions*, so
that X_train @ R lives in test subject's voxel space. Decoder is
then trained on aligned training data and tested on test subject as
usual (Bazeille et al. 2021, Fig. 2: source -> target, piecewise over
parcels).

Alignment must be learnt on data that is independent of decoding
data (no leakage). Sessions do not correspond between subjects, but
conditions do, so alignment samples are condition-mean maps of
*other* tasks (default: passive + emo, x 3 modalities x 9 emotions = 54
maps per subject). That mirrors IBC set-up in Bazeille et al. (53
contrast maps for alignment, different task for decoding). Test
task/modality (e.g. recog audiovisual) is never used to fit alignment.

How it is used:

    1. main() calls setup_alignment(args) once. It loads (or builds and
       caches) alignment maps and k-means parcellation and stores
       them in module-level ALIGN dict. Without --align, ALIGN stays
       {"method": "none"} and nothing changes.
    2. decoding.cross_subject() calls aligned_features(X, meta, source,
       target), which fits piecewise mapping source -> target on
       first call and caches aligned feature matrix in _ALIGNED.

Methods (--align): procrustes (orthogonal rotation per parcel), ot
(optimal transport) and ridge (ridge regression); --align-pieces sets
number of parcels.
"""

import numpy as np
from nilearn.maskers import NiftiMasker

from .config import ALL_EMOTIONS, CACHE_DIR, SUBJECTS
from .data_loading import (analysis_mask, data_tag, index_betas,
                          load_features, zscore_sessions)
from .similarity import mean_patterns

# Filled in by setup_alignment() from --align* in main(). Keys after set-up:
#   method:  "procrustes" / "ot" / "ridge"
#   data:    subject -> (n_conditions, n_voxels) alignment maps (z-scored)
#   labels:  (n_voxels,) parcel label per voxel
ALIGN: dict = {"method": "none"}
# (source, target) -> X with source rows mapped to target space
_ALIGNED = {}


def alignment_data(tasks, modalities, roi_mask=None, exclude_masks=()):
    """Per subject: (n_conditions, n_voxels) condition-mean patterns, one
    per task x modality x emotion (mean over sessions), in same order
    for both."""
    tag = (f"{'-'.join(tasks)}_{'-'.join(modalities)}_"
           f"{data_tag(roi_mask, exclude_masks)}")
    cache = CACHE_DIR / f"align_{tag}.npz"
    if cache.exists():
        d = np.load(cache)
        return {s: d[s] for s in SUBJECTS}
    out = {s: [] for s in SUBJECTS}
    for task in tasks:
        for mod in modalities:
            X, meta = load_features(task, mod, roi_mask, exclude_masks)
            for s in SUBJECTS:
                out[s].append(mean_patterns(X, meta, s, ALL_EMOTIONS))
            del X  # free memory before loading next task x modality
    out = {s: np.concatenate(v).astype(np.float32) for s, v in out.items()}
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(cache, **out)
    return out


def alignment_parcels(A, n_pieces, roi_mask=None, exclude_masks=(),
                      tag=""):
    """Voxel -> parcel labels for piecewise alignment: k-means on both
    subjects' alignment maps (fmralign's default way of getting local
    regions)."""
    cache = CACHE_DIR / f"parcels_kmeans{n_pieces}_{tag}.npy"
    if cache.exists():
        return np.load(cache)
    from fmralign.embeddings.parcellation import get_labels

    mask = analysis_mask(roi_mask, exclude_masks)
    masker = NiftiMasker(mask_img=mask).fit()
    # back to images, since fmralign clusters NIfTI images
    imgs = masker.inverse_transform(np.concatenate([A[s] for s in SUBJECTS]))
    labels = get_labels(imgs, masker, n_pieces=n_pieces, clustering="kmeans")
    labels = np.asarray(labels).ravel()
    np.save(cache, labels)
    sizes = np.unique(labels, return_counts=True)[1]
    print(f"Parcellation: {len(sizes)} parcels, median "
          f"{int(np.median(sizes))} voxels (min {sizes.min()}, max "
          f"{sizes.max()}); cached to {cache}")
    return labels


def setup_alignment(args):
    """Load alignment maps and parcels; mappings themselves are
    fitted lazily (see aligned_features)."""
    if args.align == "none":
        return
    # check that every requested task x modality actually has beta maps
    index = index_betas()
    available = set(zip(index.task, index.modality))
    missing = [f"{t} {m}" for t in args.align_tasks
               for m in args.align_modalities if (t, m) not in available]
    if missing:
        raise SystemExit(f"No beta maps for alignment data: {missing} "
                         f"(available: {sorted(available)})")
    tag = (f"{'-'.join(args.align_tasks)}_"
           f"{'-'.join(args.align_modalities)}_"
           f"{data_tag(args.roi_mask, args.exclude_mask)}")
    A = alignment_data(args.align_tasks, args.align_modalities,
                       args.roi_mask, args.exclude_mask)
    labels = alignment_parcels(A, args.align_pieces, args.roi_mask,
                               args.exclude_mask, tag)
    # z-score each voxel across alignment conditions, as in
    # hyperalignment
    A = {s: (a - a.mean(0)) / (a.std(0) + 1e-8) for s, a in A.items()}
    ALIGN.update(method=args.align, data=A, labels=labels)
    print(f"Functional alignment: {args.align}, "
          f"{A[SUBJECTS[0]].shape[0]} alignment maps per subject "
          f"({' + '.join(args.align_tasks)} x "
          f"{' + '.join(args.align_modalities)}), "
          f"{len(np.unique(labels))} parcels")


def aligned_features(X, meta, source, target):
    """X with source subject's maps mapped into target subject's
    voxel space (rows of target subject are unchanged). Cached per
    direction."""
    if (source, target) not in _ALIGNED:
        import warnings

        from fmralign import PairwiseAlignment

        A = ALIGN["data"]
        print(f"Fitting {ALIGN['method']} alignment {source} -> "
              f"{target} ...")
        with warnings.catch_warnings():  # fmralign warns about parcel sizes
            warnings.simplefilter("ignore")
            aligner = PairwiseAlignment(method=ALIGN["method"],
                                        labels=ALIGN["labels"])
            aligner.fit(A[source], A[target])
            # only source subject's rows are transformed
            rows = (meta.subject == source).to_numpy()
            Xa = X.copy()
            Xa[rows] = aligner.transform(X[rows])
        # back to same scale as unaligned data
        _ALIGNED[(source, target)] = zscore_sessions(Xa, meta)
    return _ALIGNED[(source, target)]
