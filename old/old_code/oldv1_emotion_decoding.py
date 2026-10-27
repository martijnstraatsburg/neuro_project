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
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MASK_DIR = ROOT / "masks"
SUBJECTS = ["Sub001", "Sub003"]
ALL_EMOTIONS = [
    "anger", "anxiety", "disgust", "happiness", "interest",
    "neutral", "pride", "relief", "sadness",
]


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def index_betas():
    """One row per emotion beta map: subject, session, task, emotion, modality, path.

    regressor_labels.csv has one label per line, line i <-> beta_{i:04d}.nii.
    Nuisance regressors (R1-R6 motion, resp_movement, constant) are skipped.
    """
    rows = []
    for sub in SUBJECTS:
        for ses_dir in sorted((DATA_DIR / sub).glob("Ses*")):
            glm_dir = ses_dir / "BAS2"
            labels_file = glm_dir / "regressor_labels.csv"
            if not labels_file.exists():
                continue
            labels = labels_file.read_text().split()
            for i, label in enumerate(labels, start=1):
                parts = label.split("_")  # run-3_recog_anger_audiovisual
                if len(parts) != 4 or parts[2] not in ALL_EMOTIONS:
                    continue
                path = glm_dir / f"beta_{i:04d}.nii"
                if not path.exists():  # e.g. Sub003/Ses04 has no betas
                    continue
                rows.append({
                    "subject": sub, "session": ses_dir.name, "task": parts[1],
                    "emotion": parts[2], "modality": parts[3], "path": str(path),
                })
    return pd.DataFrame(rows)


def shared_mask(index):
    """Voxels inside the SPM analysis mask of every session of both subjects."""
    mask_files = sorted({str(Path(p).parent / "mask.nii") for p in index.path})
    return intersect_masks(mask_files, threshold=1, connected=False)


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

    # z-score each voxel within each session (across the 9 emotion maps of
    # that session) to remove session/subject offsets -- proposal, Decoding.
    X = X.copy()
    for _, idx in meta.groupby(["subject", "session"]).groups.items():
        block = X[idx]
        X[idx] = (block - block.mean(0)) / (block.std(0) + 1e-8)
    return X, meta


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
    """Aim 2: train on (n_train sessions of) one subject, test on all sessions of the other."""
    rng = np.random.default_rng(seed)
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


def results_stem(args):
    return f"{args.task}_{args.modality}_{data_tag(args.roi_mask, args.exclude_mask)}"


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
    p.add_argument("stage", choices=["select", "within", "cross", "rsa", "all", "plot", "make-mask"])
    p.add_argument("--emotions", nargs="+", default=["anger", "pride", "happiness"])
    p.add_argument("--task", default="recog", choices=["passive", "emo", "recog"])
    p.add_argument("--modality", default="audiovisual", choices=["audio", "video", "audiovisual"])
    p.add_argument("--n-train", type=int, default=18,
                   help="training sessions per decoder (18 = Sub001 LOSO size; keeps within/cross fair)")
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
    args = p.parse_args()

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

    stages = {"select": stage_select, "within": stage_within, "cross": stage_cross, "rsa": stage_rsa,
              "vs_neutral": stage_vs_neutral}
    if args.stage == "all" and args.vs_neutral:
        todo, prefix = ["vs_neutral"], "vsneutral"
    elif args.stage == "all":
        todo, prefix = ["within", "cross", "rsa"], "all"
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
