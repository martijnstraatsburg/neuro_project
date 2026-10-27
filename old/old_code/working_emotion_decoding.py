#!/usr/bin/env python3
"""Within- and cross-subject decoding of perceived emotions from SPM beta maps.

Adapted from the Nilearn Haxby example (haxby-decoding.py). The Haxby example
starts from raw BOLD and fits a first-level GLM itself to get one z-map per
condition and run. Since the research team already ran that GLM in SPM12, I
start from its output: one beta map per session x task x emotion x modality.

    Haxby example                      This project
    -------------                      ------------
    run (chunk)                     -> session  (CV groups)
    z-map per condition per run     -> beta map per emotion per session
    FirstLevelModel                 -> (already done in SPM, skipped)
    Decoder(screening_percentile=5) -> SelectPercentile(5) + LinearSVC
    LeaveOneGroupOut over runs      -> leave-one-session-out (Aim 1)
                                       train sub A -> test sub B (Aim 2)
                                       pattern correlations / RDMs (Aim 3)

Usage:
    python emotion_decoding.py select                      # pick emotions
    python emotion_decoding.py within --emotions anger pride happiness
    python emotion_decoding.py cross  --emotions anger pride happiness
    python emotion_decoding.py rsa
    python emotion_decoding.py all --emotions anger pride happiness --n-perm 1000
    python emotion_decoding.py all ... --device cuda       # decoder on the GPU
    python emotion_decoding.py plot                        # figures of the `all` results
    python emotion_decoding.py all --vs-neutral --emotions anger pride ... --n-perm 1000
    python emotion_decoding.py plot --vs-neutral           # each emotion vs neutral

    python emotion_decoding.py behaviour --emotions pride relief interest happiness
                                                           # participant answers vs decoder (Sub001 -> Sub003)

    python emotion_decoding.py make-mask --region visual   # masks/visual.nii.gz (V1+V2)
    python emotion_decoding.py make-mask --region visual --atlas canlab2018
                                                           # masks/visual_canlab2018.nii.gz
    python emotion_decoding.py all ... --exclude-mask masks/visual.nii.gz

Example:
    1. Selection of 3 emotions to decode:
        python emotion_decoding.py select
    2. Main analysis (within- and cross-subject decoding, plus RSA) on chosen emotions:
        python emotion_decoding.py all --emotions anger pride happiness --n-perm 1000
        python emotion_decoding.py plot
    3. Main analysis w/o visual cortex and on chosen emotions:
        $m  = "masks/visual_canlab2018.nii.gz"
        python emotion_decoding.py all --emotions anger pride happiness --exclude-mask $m --n-perm 1000
        python emotion_decoding.py plot --exclude-mask $m
    4a. Additional analysis of each emotion vs neutral (chance = 0.50):
        python emotion_decoding.py all --vs-neutral --emotions anger anxiety disgust happiness interest pride relief sadness --n-perm 1000
        python emotion_decoding.py plot --vs-neutral
    4b. Same as 4a but w/o visual cortex:
        $m  = "masks/visual_canlab2018.nii.gz"
        python emotion_decoding.py all --vs-neutral --emotions anger anxiety disgust happiness interest pride relief sadness --exclude-mask $m --n-perm 1000
        python emotion_decoding.py plot --vs-neutral --exclude-mask $m
    5. Why does cross-subject decoding fail? Compare the participants' own answers
       (1N_behavioral) with the decoder, for any set of emotions:
        python emotion_decoding.py behaviour --emotions pride relief interest happiness
        python emotion_decoding.py behaviour --emotions pride relief interest happiness --train-sub Sub003 --test-sub Sub001
    6. Functional alignment (fmralign) before cross-subject decoding. Any stage
       that decodes across subjects accepts --align; without it nothing changes.
       Results/figures get an '_align-<method><pieces>' suffix, e.g.
       results/all_recog_audiovisual_wholebrain_align-procrustes300.json
        python emotion_decoding.py all --emotions anger pride happiness --align procrustes
        python emotion_decoding.py plot --emotions anger pride happiness --align procrustes
        python emotion_decoding.py all --emotions anger pride happiness --align ot --align-pieces 300
        python emotion_decoding.py behaviour --emotions pride relief interest happiness --align procrustes
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nilearn.image import load_img, math_img, new_img_like, resample_to_img
from nilearn.maskers import NiftiMasker
from nilearn.masking import intersect_masks
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from tqdm import trange

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache" / "glm_v2"  # new betas; keeps the old-GLM caches from being reused
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MASK_DIR = ROOT / "masks"
SUBJECTS = ["Sub001", "Sub003"]
ALL_EMOTIONS = [
    "anger", "anxiety", "disgust", "happiness", "interest",
    "neutral", "pride", "relief", "sadness",
]
# default data for functional alignment: the tasks that are not decoded
ALIGN_TASKS = ["passive", "emo"]
ALIGN_MODALITIES = ["audio", "video", "audiovisual"]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def index_betas():
    """One row per emotion beta map: subject, session, task, emotion, modality, path.

    New GLM (more nuisance covariates, from Niklas): betas are already named by
    condition, data/sub-001_audiovisual/<emotion>/sub-001_ses-01_run-3_recog_anger_audiovisual.nii.
    Subject/session are renamed sub-001 -> Sub001, ses-01 -> Ses01 so they match
    SUBJECTS and the behavioural data.
    """
    rows = []
    for sub in SUBJECTS:
        sub_id = f"sub-{sub[3:]}"  # Sub001 -> sub-001
        for path in sorted(DATA_DIR.glob(f"{sub_id}_*/*/{sub_id}_ses-*_run-*_*_*_*.nii")):
            parts = path.stem.split("_")  # sub-001 ses-01 run-3 recog anger audiovisual
            if len(parts) != 6 or parts[4] not in ALL_EMOTIONS:
                continue
            rows.append({
                "subject": sub, "session": "Ses" + parts[1].split("-")[1], "task": parts[3],
                "emotion": parts[4], "modality": parts[5], "path": str(path),
            })
    return pd.DataFrame(rows)


def shared_mask(index):
    """Voxels with a valid beta (finite, non-zero) in every map of both subjects.

    The new data has no SPM mask.nii; SPM writes NaN outside its analysis mask,
    so this is the intersection of the per-session SPM masks.
    """
    mask = None
    for p in index.path:
        d = np.asarray(load_img(p).dataobj)
        valid = np.isfinite(d) & (d != 0)
        mask = valid if mask is None else mask & valid
    return new_img_like(index.path.iloc[0], mask.astype("int8"))


def mask_name(path):
    return Path(path).name.split(".")[0]  # masks/visual.nii.gz -> visual


def data_tag(roi_mask=None, exclude_masks=()):
    """Name for cache/results/figure files, e.g. 'wholebrain' or 'wholebrain_no-visual'."""
    parts = [mask_name(roi_mask) if roi_mask else "wholebrain"]
    parts += [f"no-{mask_name(m)}" for m in exclude_masks]
    return "_".join(parts)


def analysis_mask(roi_mask=None, exclude_masks=()):
    """Shared mask of both subjects, optionally limited to an ROI and with
    excluded regions (e.g. V1/V2) removed. Cached as NIfTI."""
    path = CACHE_DIR / f"mask_{data_tag(roi_mask, exclude_masks)}.nii.gz"
    if path.exists():
        return load_img(path)
    mask = shared_mask(index_betas())
    if roi_mask:
        roi = resample_to_img(load_img(roi_mask), mask, interpolation="nearest")
        mask = intersect_masks([mask, roi], threshold=1, connected=False)
    for m in exclude_masks:
        excl = resample_to_img(load_img(m), mask, interpolation="nearest")
        mask = math_img("np.logical_and(m > 0, e <= 0).astype('int8')", m=mask, e=excl)
    CACHE_DIR.mkdir(exist_ok=True)
    mask.to_filename(path)
    return mask


# Juelich histological atlas labels for low-level sensory cortex that can be
# removed from the analysis (meeting 24/09: remove V1/V2, maybe also A1).
SENSORY_REGIONS = {
    "visual": ["V1 BA17", "V2 BA18"],
    "auditory": ["Primary auditory cortex"],
}


# CANlab 2018 combined atlas (2 mm), as used by the research group for removing
# visual cortex. Its cortex is Glasser HCP-MMP1; the label numbers below were
# read from the atlas object (CANlab_combined_atlas_object_2018_2mm.mat) and
# checked against the region centroids (V1/V2 in calcarine cortex).
CANLAB_2018_URL = ("https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/master/"
                   "Atlases_and_parcellations/2018_Wager_combined_atlas/CANlab_2018_combined_atlas_2mm.nii.gz")
CANLAB_2018_REGIONS = {
    "visual": {"Ctx_V1_L": 1, "Ctx_V1_R": 2, "Ctx_V2_L": 7, "Ctx_V2_R": 8},
}


def make_canlab_mask(region):
    """Write masks/<region>_canlab2018.nii.gz from the CANlab 2018 atlas, on the beta-map grid."""
    import urllib.request

    if region not in CANLAB_2018_REGIONS:
        raise SystemExit(f"--atlas canlab2018 only supports: {list(CANLAB_2018_REGIONS)}")
    atlas_file = MASK_DIR / "atlases" / "CANlab_2018_combined_atlas_2mm.nii.gz"
    if not atlas_file.exists():
        atlas_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CANLAB_2018_URL}")
        urllib.request.urlretrieve(CANLAB_2018_URL, atlas_file)
    labels = CANLAB_2018_REGIONS[region]
    print("CANlab 2018 labels used:", labels)
    atlas = load_img(atlas_file)
    img = new_img_like(atlas, np.isin(np.asarray(atlas.dataobj), list(labels.values())).astype("int8"))
    img = resample_to_img(img, index_betas().path.iloc[0], interpolation="nearest")
    out = MASK_DIR / f"{region}_canlab2018.nii.gz"
    img.to_filename(out)
    print(f"Saved {out} ({int(np.asarray(img.dataobj).sum())} voxels)")


def make_region_mask(region):
    """Write masks/<region>.nii.gz from the Juelich atlas, on the beta-map grid."""
    from nilearn.datasets import fetch_atlas_juelich

    atlas = fetch_atlas_juelich("maxprob-thr25-2mm")
    ids = [i for i, label in enumerate(atlas.labels)
           if any(key in label for key in SENSORY_REGIONS[region])]
    if not ids:
        raise SystemExit(f"No Juelich labels matched {SENSORY_REGIONS[region]}")
    print("Juelich labels used:", [atlas.labels[i] for i in ids])
    maps = load_img(atlas.maps)
    img = new_img_like(maps, np.isin(np.asarray(maps.dataobj), ids).astype("int8"))
    img = resample_to_img(img, index_betas().path.iloc[0], interpolation="nearest")
    MASK_DIR.mkdir(exist_ok=True)
    out = MASK_DIR / f"{region}.nii.gz"
    img.to_filename(out)
    print(f"Saved {out} ({int(np.asarray(img.dataobj).sum())} voxels)")


def load_features(task, modality, roi_mask=None, exclude_masks=()):
    """Masked, session-wise z-scored beta patterns for all 9 emotions.

    Returns (X, meta) with X of shape (n_maps, n_voxels). Results are cached
    because reading ~380 NIfTI files is the slowest step.
    """
    cache = CACHE_DIR / f"X_{task}_{modality}_{data_tag(roi_mask, exclude_masks)}.npz"
    index = index_betas()
    meta = index[(index.task == task) & (index.modality == modality)].reset_index(drop=True)

    if cache.exists():
        X = np.load(cache)["X"]
    else:
        masker = NiftiMasker(mask_img=analysis_mask(roi_mask, exclude_masks)).fit()
        X = np.nan_to_num(masker.transform(list(meta.path)))
        CACHE_DIR.mkdir(exist_ok=True)
        np.savez_compressed(cache, X=X)
        print(f"Cached {X.shape} to {cache}")

    return zscore_sessions(X, meta), meta


def zscore_sessions(X, meta):
    """z-score each voxel within each session (across the 9 emotion maps of
    that session) to remove session/subject offsets -- proposal, Decoding."""
    X = X.copy()
    for _, idx in meta.groupby(["subject", "session"]).groups.items():
        block = X[idx]
        X[idx] = (block - block.mean(0)) / (block.std(0) + 1e-8)
    return X


# --------------------------------------------------------------------------
# Functional alignment (fmralign; Haxby et al. 2020, Bazeille et al. 2021)
# --------------------------------------------------------------------------
#
# Cross-subject decoding assumes that voxel v means the same thing in both
# brains after normalisation to MNI. Haxby et al. (2020) argue that it does
# not: shared information sits in idiosyncratic fine-scale topographies.
# Functional alignment learns a mapping R from the training subject's voxels
# to the test subject's voxels from responses to the *same conditions*, so
# that X_train @ R lives in the test subject's voxel space. The decoder is then
# trained on the aligned training data and tested on the test subject as usual
# (Bazeille et al. 2021, Fig. 2: source -> target, piecewise over parcels).
#
# The alignment must be learnt on data that is independent of the decoding
# data (no leakage). Sessions do not correspond between subjects, but
# conditions do, so the alignment samples are the condition-mean maps of the
# *other* tasks (default: passive + emo, x 3 modalities x 9 emotions = 54
# maps per subject). That mirrors the IBC set-up in Bazeille et al. (53
# contrast maps for alignment, a different task for decoding). The test
# task/modality (e.g. recog audiovisual) is never used to fit the alignment.

ALIGN = {"method": "none"}  # filled in by setup_alignment() from --align* in main()
_ALIGNED = {}               # (source, target) -> X with source rows mapped to target space


def alignment_data(tasks, modalities, roi_mask=None, exclude_masks=()):
    """Per subject: (n_conditions, n_voxels) condition-mean patterns, one per
    task x modality x emotion (mean over sessions), in the same order for both."""
    tag = f"{'-'.join(tasks)}_{'-'.join(modalities)}_{data_tag(roi_mask, exclude_masks)}"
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
            del X
    out = {s: np.concatenate(v).astype(np.float32) for s, v in out.items()}
    CACHE_DIR.mkdir(exist_ok=True)
    np.savez(cache, **out)
    return out


def alignment_parcels(A, n_pieces, roi_mask=None, exclude_masks=(), tag=""):
    """Voxel -> parcel labels for piecewise alignment: k-means on both subjects'
    alignment maps (fmralign's default way of getting local regions)."""
    cache = CACHE_DIR / f"parcels_kmeans{n_pieces}_{tag}.npy"
    if cache.exists():
        return np.load(cache)
    from fmralign.embeddings.parcellation import get_labels

    masker = NiftiMasker(mask_img=analysis_mask(roi_mask, exclude_masks)).fit()
    imgs = masker.inverse_transform(np.concatenate([A[s] for s in SUBJECTS]))
    labels = np.asarray(get_labels(imgs, masker, n_pieces=n_pieces, clustering="kmeans")).ravel()
    np.save(cache, labels)
    sizes = np.unique(labels, return_counts=True)[1]
    print(f"Parcellation: {len(sizes)} parcels, median {int(np.median(sizes))} voxels "
          f"(min {sizes.min()}, max {sizes.max()}); cached to {cache}")
    return labels


def setup_alignment(args):
    """Load the alignment maps and parcels; the mappings themselves are fitted lazily."""
    if args.align == "none":
        return
    index = index_betas()
    available = set(zip(index.task, index.modality))
    missing = [f"{t} {m}" for t in args.align_tasks for m in args.align_modalities if (t, m) not in available]
    if missing:
        raise SystemExit(f"No beta maps for alignment data: {missing} (available: {sorted(available)})")
    tag =f"{'-'.join(args.align_tasks)}_{'-'.join(args.align_modalities)}_{data_tag(args.roi_mask, args.exclude_mask)}"
    A = alignment_data(args.align_tasks, args.align_modalities, args.roi_mask, args.exclude_mask)
    labels = alignment_parcels(A, args.align_pieces, args.roi_mask, args.exclude_mask, tag)
    # z-score each voxel across the alignment conditions, as in hyperalignment
    A = {s: (a - a.mean(0)) / (a.std(0) + 1e-8) for s, a in A.items()}
    ALIGN.update(method=args.align, data=A, labels=labels)
    print(f"Functional alignment: {args.align}, {A[SUBJECTS[0]].shape[0]} alignment maps per subject "
          f"({' + '.join(args.align_tasks)} x {' + '.join(args.align_modalities)}), "
          f"{len(np.unique(labels))} parcels")


def aligned_features(X, meta, source, target):
    """X with the source subject's maps mapped into the target subject's voxel
    space (rows of the target subject are unchanged). Cached per direction."""
    if (source, target) not in _ALIGNED:
        import warnings
        from fmralign import PairwiseAlignment

        A = ALIGN["data"]
        print(f"Fitting {ALIGN['method']} alignment {source} -> {target} ...")
        with warnings.catch_warnings():  # fmralign warns about parcel sizes
            warnings.simplefilter("ignore")
            aligner = PairwiseAlignment(method=ALIGN["method"], labels=ALIGN["labels"])
            aligner.fit(A[source], A[target])
            rows = (meta.subject == source).to_numpy()
            Xa = X.copy()
            Xa[rows] = aligner.transform(X[rows])
        # back to the same scale as the unaligned data
        _ALIGNED[(source, target)] = zscore_sessions(Xa, meta)
    return _ALIGNED[(source, target)]


# --------------------------------------------------------------------------
# Behavioural data (what the participant answered in the scanner)
# --------------------------------------------------------------------------

BEHAV_DIR = ROOT / "1N_behavioral"
# box.name holds the Swedish label of the box the participant clicked
SWEDISH_TO_ENGLISH = {
    "ilska": "anger", "angslan": "anxiety", "avsmak": "disgust", "gladje": "happiness",
    "intresse": "interest", "neutral": "neutral", "stolthet": "pride", "lattnad": "relief",
    "sorg": "sadness", "No Response": "no response",
}
BEHAV_STIM = {"audio": "Audio", "video": "Video", "audiovisual": "Bimodal"}


def load_behaviour(task="recog", modality="audiovisual"):
    """One row per trial: subject, session, true emotion, chosen emotion, correct.

    Each trial appears twice in the CSVs (second row empty), so rows without an
    accuracy are dropped. Sessions are renamed ses-05 -> Ses05 to match the betas.
    """
    rows = []
    for f in sorted(BEHAV_DIR.glob("sub_*/sub-*_ses-*.csv")):
        sub_id, ses_id = f.stem.split("_")  # sub-003, ses-05
        d = pd.read_csv(f)
        d = d[(d.StimType == BEHAV_STIM[modality]) & (d.task_order == f"{task}.xlsx") & d.accuracy.notna()]
        rows.append(pd.DataFrame({
            "subject": "Sub" + sub_id.split("-")[1], "session": "Ses" + ses_id.split("-")[1],
            "emotion": d.emotion_category.to_numpy(), "chosen": d["box.name"].map(SWEDISH_TO_ENGLISH).to_numpy(),
            "correct": (d.accuracy == "Correct").to_numpy(),
        }))
    beh = pd.concat(rows, ignore_index=True)
    unknown = beh.chosen.isna().sum()
    if unknown:
        print(f"Warning: {unknown} trials with an unknown box.name were dropped")
    return beh.dropna(subset=["chosen"])


def behaviour_summary(beh, subject, emotions):
    """How subject recognised the given emotions.

    - confusion: rows = true emotion (only the chosen ones), columns = all 9
      answers + 'no response', as counts.
    - within_set: the same restricted to the chosen emotions, with every other
      answer pooled into 'other' (so it can sit next to the decoder's matrix).
    - per_emotion: one-vs-rest counts among trials of the chosen emotions.
      TP = trials of e answered e, FN = trials of e answered something else,
      FP = trials of another chosen emotion answered e,
      TN = trials of another chosen emotion not answered e.
    """
    b = beh[(beh.subject == subject) & beh.emotion.isin(emotions)]
    answers = ALL_EMOTIONS + ["no response"]
    full = pd.crosstab(b.emotion, b.chosen).reindex(index=emotions, columns=answers, fill_value=0)
    pooled = full[emotions].assign(other=full.drop(columns=emotions).sum(axis=1))

    per_emotion = {}
    for e in emotions:
        is_e, said_e = b.emotion == e, b.chosen == e
        tp, fn = int((is_e & said_e).sum()), int((is_e & ~said_e).sum())
        fp, tn = int((~is_e & said_e).sum()), int((~is_e & ~said_e).sum())
        # most frequent wrong answer for this emotion
        wrong = full.loc[e].drop(e)
        per_emotion[e] = {
            "n_trials": tp + fn, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "recall": round(tp / max(tp + fn, 1), 3),          # how often e is recognised
            "precision": round(tp / max(tp + fp, 1), 3),       # how often an 'e' answer is right
            "specificity": round(tn / max(tn + fp, 1), 3),
            "most_confused_with": wrong.idxmax() if wrong.max() > 0 else None,
            "n_most_confused": int(wrong.max()),
        }
    return {
        "accuracy": round(float((b.emotion == b.chosen).mean()), 3),
        "accuracy_all_emotions": round(float(beh[beh.subject == subject].correct.mean()), 3),
        "per_emotion": per_emotion,
        "confusion": full.to_numpy().tolist(),
        "confusion_answers": answers,
        "within_set": pooled.to_numpy().tolist(),
        "per_session_acc": b.assign(hit=b.emotion == b.chosen).groupby("session").hit.mean().round(3).to_dict(),
    }


# --------------------------------------------------------------------------
# Decoding helpers
# --------------------------------------------------------------------------

DEVICE = "cpu"  # set from --device in main()


class TorchDecoder:
    """GPU version of make_decoder(): ANOVA F screening + one-vs-rest linear SVM.

    Solves the same problem as SelectPercentile(f_classif) + LinearSVC
    (L2 penalty, squared hinge loss, regularised intercept) with L-BFGS in
    PyTorch. Results can differ very slightly from liblinear (solver
    tolerance, ties in the F-score ranking).
    """

    def __init__(self, screening_percentile=5, C=1.0, device="cuda", max_iter=500):
        self.percentile, self.C, self.device, self.max_iter = screening_percentile, C, device, max_iter

    def _with_bias(self, X):
        import torch
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)[:, self.support_]
        return torch.cat([X, torch.ones(len(X), 1, device=self.device)], 1)

    def fit(self, X, y):
        import torch
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        yi = torch.as_tensor(y_idx, device=self.device)
        n, d = X.shape
        k = len(self.classes_)

        # ANOVA F-score per voxel (same as sklearn's f_classif), keep top 5%
        onehot = torch.nn.functional.one_hot(yi, k).float()
        counts = onehot.sum(0)
        means = (onehot.T @ X) / counts[:, None]
        ss_between = (counts[:, None] * (means - X.mean(0)) ** 2).sum(0)
        ss_within = ((X - means[yi]) ** 2).sum(0)
        F = torch.nan_to_num((ss_between / (k - 1)) / (ss_within / (n - k)), nan=0.0, posinf=0.0)
        self.support_ = torch.topk(F, max(1, round(d * self.percentile / 100))).indices

        # Linear SVM: 0.5 * ||w||^2 + C * sum(max(0, 1 - t * Xw)^2), one column per class
        Xs = self._with_bias(X)
        targets = (onehot * 2 - 1) if k > 2 else (yi.float() * 2 - 1)[:, None]
        W = torch.zeros(Xs.shape[1], targets.shape[1], device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS([W], max_iter=self.max_iter, tolerance_grad=1e-6,
                                tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            hinge = torch.clamp(1 - targets * (Xs @ W), min=0)
            loss = 0.5 * (W ** 2).sum() + self.C * (hinge ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.W_ = W.detach()
        return self

    def decision_function(self, X):
        scores = (self._with_bias(X) @ self.W_).cpu().numpy()
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        idx = (scores > 0).astype(int) if scores.ndim == 1 else scores.argmax(1)
        return self.classes_[idx]


def make_decoder(screening_percentile=5):
    # Same model as nilearn's Decoder(estimator="svc", screening_percentile=5),
    # but as a plain sklearn pipeline so we can train on one subject and test
    # on another. Feature selection sits inside the pipeline -> fitted on
    # training folds only (no leakage).
    if DEVICE == "cuda":
        return TorchDecoder(screening_percentile)
    return make_pipeline(
        SelectPercentile(f_classif, percentile=screening_percentile),
        LinearSVC(C=1.0, max_iter=10000),
    )


def subset(X, meta, subject, emotions):
    keep = (meta.subject == subject) & meta.emotion.isin(emotions)
    return X[keep.to_numpy()], meta[keep].reset_index(drop=True)


def shuffle_within_sessions(y, sessions, rng):
    y = y.copy()
    for s in np.unique(sessions):
        idx = np.flatnonzero(sessions == s)
        y[idx] = rng.permutation(y[idx])
    return y


def summarise(y_true, y_pred, emotions):
    cm = confusion_matrix(y_true, y_pred, labels=emotions)
    recall = cm.diagonal() / cm.sum(1)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "recall": dict(zip(emotions, recall.round(3).tolist())),
        "confusion": cm.tolist(),
    }


def within_subject(X, meta, subject, emotions, n_train=None, n_perm=0, seed=0):
    """Aim 1: leave-one-session-out decoding within one subject.

    n_train: number of training sessions per fold (random subset), so that
    within- and cross-subject decoders see the same amount of data.
    """
    rng = np.random.default_rng(seed)
    Xs, ms = subset(X, meta, subject, emotions)
    y, sessions = ms.emotion.to_numpy(), ms.session.to_numpy()
    uniq = np.unique(sessions)

    def run(y_train_all):
        y_pred = np.empty_like(y)
        for test_ses in uniq:
            train_ses = uniq[uniq != test_ses]
            if n_train and n_train < len(train_ses):
                train_ses = rng.choice(train_ses, n_train, replace=False)
            tr, te = np.isin(sessions, train_ses), sessions == test_ses
            y_pred[te] = make_decoder().fit(Xs[tr], y_train_all[tr]).predict(Xs[te])
        return y_pred

    y_pred = run(y)
    res = summarise(y, y_pred, emotions)
    res["per_session_acc"] = {s: float(np.mean(y[sessions == s] == y_pred[sessions == s])) for s in uniq}
    if n_perm:
        null = [np.mean(run(shuffle_within_sessions(y, sessions, rng)) == y)
                for _ in trange(n_perm, desc=f"perm within {subject}")]
        res["null"] = [float(v) for v in null]
        res["p_value"] = (1 + np.sum(np.array(null) >= res["accuracy"])) / (1 + n_perm)
    return res


def cross_subject(X, meta, train_sub, test_sub, emotions, n_train=None, n_perm=0, seed=0):
    """Aim 2: train on (n_train sessions of) one subject, test on all sessions of the other.

    With --align, the training subject's maps are first functionally aligned to
    the test subject (see aligned_features); the test data is left untouched.
    """
    rng = np.random.default_rng(seed)
    if ALIGN["method"] != "none":
        X = aligned_features(X, meta, train_sub, test_sub)
    Xtr, mtr = subset(X, meta, train_sub, emotions)
    Xte, mte = subset(X, meta, test_sub, emotions)
    if n_train and n_train < mtr.session.nunique():
        keep_ses = rng.choice(mtr.session.unique(), n_train, replace=False)
        keep = mtr.session.isin(keep_ses).to_numpy()
        Xtr, mtr = Xtr[keep], mtr[keep].reset_index(drop=True)
    ytr, yte = mtr.emotion.to_numpy(), mte.emotion.to_numpy()

    y_pred = make_decoder().fit(Xtr, ytr).predict(Xte)
    res = summarise(yte, y_pred, emotions)
    res["per_session_acc"] = {
        s: float(np.mean(yte[mte.session == s] == y_pred[mte.session == s]))
        for s in mte.session.unique()
    }
    if n_perm:  # shuffle labels in training data only
        null = []
        for _ in trange(n_perm, desc=f"perm {train_sub}->{test_sub}"):
            y_null = shuffle_within_sessions(ytr, mtr.session.to_numpy(), rng)
            null.append(np.mean(make_decoder().fit(Xtr, y_null).predict(Xte) == yte))
        res["null"] = [float(v) for v in null]
        res["p_value"] = (1 + np.sum(np.array(null) >= res["accuracy"])) / (1 + n_perm)
    return res


def haufe_patterns(X, meta, subject, emotions):
    """Activation patterns of a decoder trained on all sessions of one subject.

    Raw SVM weights are hard to interpret (a voxel can get a large weight just
    to cancel noise). The Haufe et al. (2014) transform turns them into
    activation patterns, a_k = cov(X, s_k) / var(s_k) with s_k the score of the
    "emotion k vs rest" classifier, which show where activity actually carries
    each emotion. Each one-vs-rest classifier is transformed on its own: the
    joint version (inverting cov(s)) is unstable because the class scores are
    nearly collinear. The covariance is taken over all voxels, so the maps
    are whole-brain even though the decoder only uses the top 5% of voxels.

    Returns (labels, A) with A of shape (n_patterns, n_voxels).
    """
    Xs, ms = subset(X, meta, subject, emotions)
    dec = make_decoder().fit(Xs, ms.emotion.to_numpy())
    scores = dec.decision_function(Xs)
    classes = list(dec.classes_)
    if scores.ndim == 1:  # binary: one score, positive = classes[1]
        if classes[1] == "neutral":  # orient so red = more active for the emotion
            scores, classes = -scores, classes[::-1]
        scores, labels = scores[:, None], [f"{classes[1]} vs {classes[0]}"]
    else:
        labels = classes
    Xc, sc = Xs - Xs.mean(0), scores - scores.mean(0)
    cov_xs = Xc.T @ sc / (len(Xs) - 1)
    return labels, (cov_xs / sc.var(0, ddof=1)).T


def bootstrap_diff(acc_a, acc_b, n_boot=10000, seed=0):
    """Within minus cross accuracy, resampling test sessions; returns mean diff and 95% CI."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(acc_a), np.asarray(acc_b)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return float(a.mean() - b.mean()), np.percentile(diffs, [2.5, 97.5]).round(3).tolist()


# --------------------------------------------------------------------------
# Aim 3: representational similarity
# --------------------------------------------------------------------------

def mean_patterns(X, meta, subject, emotions, sessions=None):
    m = (meta.subject == subject)
    if sessions is not None:
        m &= meta.session.isin(sessions)
    return np.stack([X[(m & (meta.emotion == e)).to_numpy()].mean(0) for e in emotions])


def rsa(X, meta, emotions):
    out = {"cross_subject_r": {}, "split_half_r": {s: {} for s in SUBJECTS}}
    P = {s: mean_patterns(X, meta, s, emotions) for s in SUBJECTS}
    for i, e in enumerate(emotions):
        out["cross_subject_r"][e] = round(pearsonr(P[SUBJECTS[0]][i], P[SUBJECTS[1]][i])[0], 3)

    # Upper bound: odd vs even sessions within each subject
    for s in SUBJECTS:
        ses = sorted(meta[meta.subject == s].session.unique())
        odd, even = mean_patterns(X, meta, s, emotions, ses[0::2]), mean_patterns(X, meta, s, emotions, ses[1::2])
        for i, e in enumerate(emotions):
            out["split_half_r"][s][e] = round(pearsonr(odd[i], even[i])[0], 3)

    # RDMs (1 - correlation between emotion patterns) and their similarity
    rdms = {s: 1 - np.corrcoef(P[s]) for s in SUBJECTS}
    iu = np.triu_indices(len(emotions), 1)
    out["rdm"] = {s: rdms[s].round(3).tolist() for s in SUBJECTS}
    out["rdm_spearman"] = round(spearmanr(rdms[SUBJECTS[0]][iu], rdms[SUBJECTS[1]][iu])[0], 3)
    return out


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------

def stage_select(X, meta, args):
    """Emotion selection: each emotion vs neutral, within and across subjects,
    plus cross-subject pattern correlation -> table to pick the 3 emotions."""
    rows = []
    sim = rsa(X, meta, [e for e in ALL_EMOTIONS if e != "neutral"])
    for emo in ALL_EMOTIONS:
        if emo == "neutral":
            continue
        pair = [emo, "neutral"]
        row = {"emotion": emo}
        for s in SUBJECTS:
            row[f"within_{s}"] = within_subject(X, meta, s, pair, n_train=args.n_train)["accuracy"]
        a, b = SUBJECTS
        row[f"{a}->{b}"] = cross_subject(X, meta, a, b, pair, n_train=args.n_train)["accuracy"]
        row[f"{b}->{a}"] = cross_subject(X, meta, b, a, pair, n_train=args.n_train)["accuracy"]
        row["pattern_r"] = sim["cross_subject_r"][emo]
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows).round(3)
    print("\nEmotion vs neutral (chance = 0.50)\n", df.to_string(index=False))
    return df


def stage_within(X, meta, args):
    res = {}
    for s in SUBJECTS:
        res[s] = within_subject(X, meta, s, args.emotions, n_train=args.n_train, n_perm=args.n_perm)
        print(f"[within] {s}: acc={res[s]['accuracy']:.3f}  recall={res[s]['recall']}"
              + (f"  p={res[s]['p_value']:.4f}" if "p_value" in res[s] else ""))
    res["pairwise"] = {}
    for e1, e2 in itertools.combinations(args.emotions, 2):
        for s in SUBJECTS:
            acc = within_subject(X, meta, s, [e1, e2], n_train=args.n_train)["accuracy"]
            res["pairwise"][f"{s}:{e1}-{e2}"] = acc
            print(f"[within pair] {s} {e1} vs {e2}: {acc:.3f}")
    return res


def stage_cross(X, meta, args):
    res = {}
    for a, b in [SUBJECTS, SUBJECTS[::-1]]:
        key = f"{a}->{b}"
        res[key] = cross_subject(X, meta, a, b, args.emotions, n_train=args.n_train, n_perm=args.n_perm)
        print(f"[cross] {key}: acc={res[key]['accuracy']:.3f}  recall={res[key]['recall']}"
              + (f"  p={res[key]['p_value']:.4f}" if "p_value" in res[key] else ""))
        # within(b) vs cross(a->b), both evaluated on subject b's sessions
        within_b = within_subject(X, meta, b, args.emotions, n_train=args.n_train)
        diff, ci = bootstrap_diff(list(within_b["per_session_acc"].values()),
                                  list(res[key]["per_session_acc"].values()))
        res[key]["within_minus_cross"] = {"diff": diff, "ci95": ci}
        print(f"        within({b}) - cross({key}) = {diff:.3f}, 95% CI {ci}")
    res["pairwise"] = {}
    for e1, e2 in itertools.combinations(args.emotions, 2):
        for a, b in [SUBJECTS, SUBJECTS[::-1]]:
            acc = cross_subject(X, meta, a, b, [e1, e2], n_train=args.n_train)["accuracy"]
            res["pairwise"][f"{a}->{b}:{e1}-{e2}"] = acc
            print(f"[cross pair] {a}->{b} {e1} vs {e2}: {acc:.3f}")
    return res


def stage_rsa(X, meta, args):
    res = rsa(X, meta, args.emotions)
    print("[rsa] cross-subject r:", res["cross_subject_r"])
    for s in SUBJECTS:
        print(f"[rsa] split-half r {s}:", res["split_half_r"][s])
    print("[rsa] RDM similarity (Spearman):", res["rdm_spearman"])
    return res


def stage_vs_neutral(X, meta, args):
    """Each emotion vs neutral (chance = .50), within and across subjects,
    with permutation tests and the within-minus-cross comparison."""
    res = {}
    for emo in [e for e in args.emotions if e != "neutral"]:
        pair = [emo, "neutral"]
        r = {"within": {}, "cross": {}}
        for s in SUBJECTS:
            r["within"][s] = within_subject(X, meta, s, pair, n_train=args.n_train, n_perm=args.n_perm)
        for a, b in [SUBJECTS, SUBJECTS[::-1]]:
            c = cross_subject(X, meta, a, b, pair, n_train=args.n_train, n_perm=args.n_perm)
            diff, ci = bootstrap_diff(list(r["within"][b]["per_session_acc"].values()),
                                      list(c["per_session_acc"].values()))
            c["within_minus_cross"] = {"diff": diff, "ci95": ci}
            r["cross"][f"{a}->{b}"] = c
        res[emo] = r
        p = lambda d: f" p={d['p_value']:.3f}" if "p_value" in d else ""
        print(f"[{emo} vs neutral] "
              + "  ".join(f"within {s}={r['within'][s]['accuracy']:.2f}{p(r['within'][s])}" for s in SUBJECTS)
              + "  " + "  ".join(f"{k}={v['accuracy']:.2f}{p(v)}" for k, v in r["cross"].items()))
    return res


def decoder_per_emotion(cm, emotions):
    """TP/FN/FP/TN per emotion from a decoder confusion matrix (rows = true)."""
    cm = np.asarray(cm)
    out = {}
    for i, e in enumerate(emotions):
        tp, fn, fp = cm[i, i], cm[i].sum() - cm[i, i], cm[:, i].sum() - cm[i, i]
        tn = cm.sum() - tp - fn - fp
        out[e] = {"TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
                  "recall": round(tp / max(tp + fn, 1), 3), "precision": round(tp / max(tp + fp, 1), 3)}
    return out


def stage_behaviour(X, meta, args):
    """Does the participant's own recognition explain why decoding transfers badly?

    For the chosen emotions, compares what each subject answered in the scanner
    (behavioural confusion, TP/FN/FP/TN) with what the decoder predicts:
    within each subject, and trained on --train-sub, tested on --test-sub.
    If the test subject often mixes up e.g. pride and happiness, their brain
    patterns for those may be less distinct and the decoder will mix them up too.
    """
    emotions = args.emotions
    train_sub, test_sub = args.train_sub, args.test_sub
    beh = load_behaviour(args.task, args.modality)
    res = {"emotions": emotions, "behaviour": {}, "decoder": {}}

    for s in SUBJECTS:
        r = behaviour_summary(beh, s, emotions)
        res["behaviour"][s] = r
        print(f"\n[behaviour] {s}: accuracy on {emotions} = {r['accuracy']:.3f} "
              f"(all 9 emotions: {r['accuracy_all_emotions']:.3f})")
        print(pd.DataFrame.from_dict(r["per_emotion"], orient="index").to_string())
        print("  answers (rows = true, cols = chosen):")
        print(pd.DataFrame(r["confusion"], index=emotions, columns=r["confusion_answers"])
              .loc[:, lambda d: d.sum() > 0].to_string())

    dec = {f"within {s}": within_subject(X, meta, s, emotions, n_train=args.n_train) for s in SUBJECTS}
    dec[f"{train_sub}->{test_sub}"] = cross_subject(X, meta, train_sub, test_sub, emotions, n_train=args.n_train)
    for name, r in dec.items():
        r["per_emotion"] = decoder_per_emotion(r["confusion"], emotions)
        print(f"\n[decoder] {name}: acc={r['accuracy']:.3f}")
        print(pd.DataFrame.from_dict(r["per_emotion"], orient="index").to_string())
        print(pd.DataFrame(r["confusion"], index=emotions, columns=emotions).to_string())
    res["decoder"] = dec

    # Do the decoder's mistakes look like the participant's mistakes?
    # Off-diagonal confusion rates (row-normalised), behaviour vs decoder.
    off = ~np.eye(len(emotions), dtype=bool)
    def rates(M):
        M = np.asarray(M, dtype=float)[:, :len(emotions)]
        return (M / np.maximum(M.sum(1, keepdims=True), 1))[off]
    cross_key = f"{train_sub}->{test_sub}"
    comparisons = {
        f"behaviour {test_sub} vs decoder {cross_key}": (res["behaviour"][test_sub]["within_set"], dec[cross_key]["confusion"]),
        f"behaviour {test_sub} vs decoder within {test_sub}": (res["behaviour"][test_sub]["within_set"], dec[f"within {test_sub}"]["confusion"]),
        f"behaviour {train_sub} vs decoder within {train_sub}": (res["behaviour"][train_sub]["within_set"], dec[f"within {train_sub}"]["confusion"]),
    }
    res["error_similarity"] = {}
    if len(emotions) > 2:
        for name, (b, d) in comparisons.items():
            rho = spearmanr(rates(b), rates(d))[0]
            res["error_similarity"][name] = None if np.isnan(rho) else round(float(rho), 3)
            print(f"[errors] {name}: Spearman rho = {res['error_similarity'][name]}")

    # Sessions where the test subject recognised the emotions worse -> worse decoding?
    b_ses, d_ses = res["behaviour"][test_sub]["per_session_acc"], dec[cross_key]["per_session_acc"]
    shared = sorted(set(b_ses) & set(d_ses))
    if len(shared) > 2:
        rho, p = spearmanr([b_ses[s] for s in shared], [d_ses[s] for s in shared])
        res["session_behaviour_vs_decoding"] = {"n_sessions": len(shared), "spearman_rho": round(float(rho), 3),
                                                "p": round(float(p), 4)}
        print(f"[sessions] {test_sub}: behavioural vs {cross_key} decoding accuracy per session: "
              f"rho = {rho:.3f}, p = {p:.4f} (n = {len(shared)})")

    import visualise
    out_dir = FIGURES_DIR / f"behaviour-{'-'.join(emotions)}_{results_stem(args)}"
    out_dir.mkdir(parents=True, exist_ok=True)
    visualise.make_behaviour_figures(res, SUBJECTS, train_sub, test_sub, out_dir)
    return res


def results_stem(args):
    stem = f"{args.task}_{args.modality}_{data_tag(args.roi_mask, args.exclude_mask)}"
    if args.align != "none":  # separate files, so unaligned results are never overwritten
        stem += f"_align-{args.align}{args.align_pieces}"
        if args.align_tasks != ALIGN_TASKS or args.align_modalities != ALIGN_MODALITIES:
            stem += f"-{'-'.join(args.align_tasks)}-{'-'.join(args.align_modalities)}"
    return stem


def stage_plot(X, meta, args):
    """Figures from saved results (run `all` first) + decoder weight maps."""
    import visualise

    stem = results_stem(args)
    prefix = "vsneutral" if args.vs_neutral else "all"
    res_file = RESULTS_DIR / f"{prefix}_{stem}.json"
    if not res_file.exists():
        raise SystemExit(f"{res_file} not found -- run the `all` stage with the same options first.")
    res = json.loads(res_file.read_text())
    emotions = res["args"]["emotions"]  # plot what was actually decoded
    sel_file = RESULTS_DIR / f"select_{stem}.json"
    select = json.loads(sel_file.read_text())["select"] if sel_file.exists() else None

    out_dir = FIGURES_DIR / (f"vsneutral_{stem}" if args.vs_neutral else stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = analysis_mask(args.roi_mask, args.exclude_mask)
    masker = NiftiMasker(mask_img=mask).fit()
    # vs-neutral: one "emotion vs neutral" map per emotion; otherwise one map per emotion
    decodings = [[e, "neutral"] for e in res["vs_neutral"]] if args.vs_neutral else [emotions]
    patterns = {}
    for s in SUBJECTS:
        labels, imgs = [], []
        for emos in decodings:
            lab, A = haufe_patterns(X, meta, s, emos)
            labels += lab
            imgs += [masker.inverse_transform(a) for a in A]
        patterns[s] = (labels, imgs)
        for label, img in zip(labels, imgs):  # NIfTIs for MRIcroGL
            img.to_filename(out_dir / f"weights_{s}_{label.replace(' ', '_')}.nii.gz")

    excluded = [load_img(m) for m in args.exclude_mask]
    if args.vs_neutral:
        visualise.make_vs_neutral_figures(res, select, SUBJECTS, mask, excluded, patterns, out_dir)
    else:
        visualise.make_all_figures(res, select, emotions, SUBJECTS, mask, excluded, patterns, out_dir)
    print(f"Figures saved in {out_dir}")
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["select", "within", "cross", "rsa", "all", "plot", "make-mask", "behaviour"])
    p.add_argument("--emotions", nargs="+", default=["anger", "pride", "happiness"])
    p.add_argument("--task", default="recog", choices=["passive", "emo", "recog"])
    p.add_argument("--modality", default="audiovisual", choices=["audio", "video", "audiovisual"])
    p.add_argument("--n-train", type=int, default=17,
                   help="training sessions per decoder (17 = LOSO size with 18 sessions; keeps within/cross fair)")
    p.add_argument("--n-perm", type=int, default=0, help="permutations (0 = skip; 1000 for final)")
    p.add_argument("--roi-mask", default=None, help="optional ROI mask (NIfTI, same space) e.g. visual/auditory")
    p.add_argument("--exclude-mask", nargs="+", default=[],
                   help="mask(s) whose voxels are removed, e.g. masks/visual.nii.gz (see make-mask)")
    p.add_argument("--region", default="visual", choices=list(SENSORY_REGIONS),
                   help="make-mask only: which sensory region to build")
    p.add_argument("--atlas", default="juelich", choices=["juelich", "canlab2018"],
                   help="make-mask only: atlas to take the region from")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cuda = run the decoder on the GPU with PyTorch")
    p.add_argument("--vs-neutral", action="store_true",
                   help="all/plot: decode each emotion vs neutral instead of the emotions against each other")
    p.add_argument("--train-sub", default="Sub001", choices=SUBJECTS, help="behaviour only: decoder trained on")
    p.add_argument("--test-sub", default="Sub003", choices=SUBJECTS, help="behaviour only: decoder tested on")
    p.add_argument("--align", default="none", choices=["none", "procrustes", "ot", "ridge"],
                   help="functional alignment before cross-subject decoding (fmralign); none = as before")
    p.add_argument("--align-pieces", type=int, default=300,
                   help="number of parcels for piecewise alignment (Bazeille et al. 2021: ~300)")
    p.add_argument("--align-tasks", nargs="+", default=ALIGN_TASKS, choices=["passive", "emo", "recog"],
                   help="tasks whose condition maps are used to learn the alignment")
    p.add_argument("--align-modalities", nargs="+", default=ALIGN_MODALITIES,
                   choices=["audio", "video", "audiovisual"])
    args = p.parse_args()
    if args.align != "none" and args.task in args.align_tasks and args.modality in args.align_modalities:
        p.error(f"--align-tasks/--align-modalities include the decoded data ({args.task} {args.modality}): "
                "the alignment would be learnt on the test data")

    if args.stage == "make-mask":
        if args.atlas == "canlab2018":
            make_canlab_mask(args.region)
        else:
            make_region_mask(args.region)
        return

    global DEVICE
    DEVICE = args.device
    if DEVICE == "cuda":
        import torch
        if not torch.cuda.is_available():
            p.error("--device cuda requested but PyTorch cannot find a CUDA GPU")
        print(f"Decoding on GPU: {torch.cuda.get_device_name(0)}")

    X, meta = load_features(args.task, args.modality, args.roi_mask, args.exclude_mask)
    print(f"{len(meta)} maps, {X.shape[1]} voxels | "
          + ", ".join(f"{s}: {meta[meta.subject == s].session.nunique()} sessions" for s in SUBJECTS))

    if args.stage == "plot":
        stage_plot(X, meta, args)
        return
    setup_alignment(args)

    stages = {"select": stage_select, "within": stage_within, "cross": stage_cross, "rsa": stage_rsa,
              "vs_neutral": stage_vs_neutral, "behaviour": stage_behaviour}
    if args.stage == "all" and args.vs_neutral:
        todo, prefix = ["vs_neutral"], "vsneutral"
    elif args.stage == "all":
        todo, prefix = ["within", "cross", "rsa"], "all"
    elif args.stage == "behaviour":  # emotions in the name so other sets don't overwrite it
        todo, prefix = ["behaviour"], f"behaviour-{'-'.join(args.emotions)}"
    else:
        todo, prefix = [args.stage], args.stage
    results = {name: stages[name](X, meta, args) for name in todo}

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{prefix}_{results_stem(args)}.json"
    if "select" in results:
        results["select"] = results["select"].to_dict(orient="records")
    out.write_text(json.dumps({"args": vars(args), **results}, indent=2, default=float))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
