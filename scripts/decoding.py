"""Decoders and within- / cross-subject decoding analyses (Aims 1, 2).

Decoder is one from Nilearn Haxby example, Decoder(estimator=
"svc", screening_percentile=5): keep 5% of voxels with highest
ANOVA F-score (--screening-percentile), then one-vs-rest linear SVM.
It is built as plain
sklearn pipeline (make_decoder) so it can be trained on one subject and
tested on other, and feature selection is fitted on training
data only. With --device cuda same model runs on GPU in PyTorch
(TorchDecoder).

Analyses:

    within_subject()    Aim 1: leave-one-session-out decoding within one
                        subject (optionally with random subset of
                        training sessions per fold).
    cross_subject()     Aim 2: train on one subject, test on all sessions
                        of other (optionally after functional
                        alignment, see alignment.py).
    haufe_patterns()    interpretable activation patterns of decoder
                        (Haufe et al. 2014), used for weight maps.
    bootstrap_diff()    within minus cross accuracy with paired bootstrap
                        95% CI over test sessions.

Significance is tested with permutations (n_perm > 0): emotion labels
are shuffled *within each session* (so every session keeps one map per
emotion), decoder is retrained, and p = (1 + #null >= observed) /
(1 + n_perm).

Every result is dict with at least accuracy, per-emotion recall,
confusion matrix (rows = true, columns = predicted, in order of
`emotions`) and accuracy per test session.
"""

import numpy as np
import copy

from joblib import Parallel, delayed, effective_n_jobs
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from tqdm import tqdm

from .alignment import ALIGN, aligned_features

DEVICE = "cpu"  # set from --device in main()
SCREENING_PERCENTILE = 5  # set from --screening-percentile in main()
N_JOBS = 1  # CPU processes for permutations, set from --n-jobs in main()


class TorchDecoder:
    """GPU version of make_decoder(): ANOVA F screening + one-vs-rest
    linear SVM.

    Solves same problem as SelectPercentile(f_classif) + LinearSVC
    (L2 penalty, squared hinge loss, regularised intercept) with L-BFGS in
    PyTorch. Results can differ very slightly from liblinear (solver
    tolerance, ties in F-score ranking).
    """

    def __init__(self, screening_percentile=5, C=1.0, device="cuda",
                 max_iter=500):
        self.percentile = screening_percentile
        self.C = C
        self.device = device
        self.max_iter = max_iter

    def _with_bias(self, X):
        """Selected voxels of X plus column of ones (intercept)."""
        import torch
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        X = X[:, self.support_]
        ones = torch.ones(len(X), 1, device=self.device)
        return torch.cat([X, ones], 1)

    def fit(self, X, y):
        import torch
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        yi = torch.as_tensor(y_idx, device=self.device)
        n, d = X.shape
        k = len(self.classes_)

        # ANOVA F-score per voxel (same as sklearn's f_classif), keep top
        # percentile
        onehot = torch.nn.functional.one_hot(yi, k).float()
        counts = onehot.sum(0)
        means = (onehot.T @ X) / counts[:, None]
        ss_between = (counts[:, None] * (means - X.mean(0)) ** 2).sum(0)
        ss_within = ((X - means[yi]) ** 2).sum(0)
        F = (ss_between / (k - 1)) / (ss_within / (n - k))
        F = torch.nan_to_num(F, nan=0.0, posinf=0.0)
        n_keep = max(1, round(d * self.percentile / 100))
        self.support_ = torch.topk(F, n_keep).indices

        # Linear SVM: 0.5 * ||w||^2 + C * sum(max(0, 1 - t * Xw)^2),
        # one column per class
        Xs = self._with_bias(X)
        # targets in {-1, +1}: one column per class (one-vs-rest), or
        # single column for two classes (positive = classes_[1])
        if k > 2:
            targets = onehot * 2 - 1
        else:
            targets = (yi.float() * 2 - 1)[:, None]
        W = torch.zeros(Xs.shape[1], targets.shape[1], device=self.device,
                        requires_grad=True)
        opt = torch.optim.LBFGS([W], max_iter=self.max_iter,
                                tolerance_grad=1e-6, tolerance_change=1e-10,
                                history_size=20,
                                line_search_fn="strong_wolfe")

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
        """Scores like sklearn: (n,) for two classes, else (n, k)."""
        scores = (self._with_bias(X) @ self.W_).cpu().numpy()
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        scores = self.decision_function(X)
        if scores.ndim == 1:
            idx = (scores > 0).astype(int)
        else:
            idx = scores.argmax(1)
        return self.classes_[idx]


def make_decoder():
    """Fresh, unfitted decoder (on GPU if --device cuda)."""
    # Same model as nilearn's Decoder(estimator="svc",
    # screening_percentile=5), but as plain sklearn pipeline so we can
    # train on one subject and test on another. Feature selection sits
    # inside pipeline -> fitted on training folds only (no leakage).
    if DEVICE == "cuda":
        return TorchDecoder(SCREENING_PERCENTILE)
    return make_pipeline(
        SelectPercentile(f_classif, percentile=SCREENING_PERCENTILE),
        # liblinear's dual solver is randomised: fixed seed -> repeatable
        LinearSVC(C=1.0, max_iter=10000, random_state=0),
    )


def _loso_predict(template, Xs, y_train_all, sessions, folds):
    """Predictions for every map, each from fold that left its session
    out. folds: (test session, training sessions) pairs; template:
    unfitted decoder, copied for every fold."""
    y_pred = np.empty_like(y_train_all)
    for test_ses, train_ses in folds:
        tr, te = np.isin(sessions, train_ses), sessions == test_ses
        dec = copy.deepcopy(template).fit(Xs[tr], y_train_all[tr])
        y_pred[te] = dec.predict(Xs[te])
    return y_pred


def _within_null(template, Xs, y, sessions, job):
    """Accuracy of one within-subject permutation, job = (shuffled
    labels, folds)."""
    y_null, folds = job
    return float(np.mean(_loso_predict(template, Xs, y_null, sessions,
                                       folds) == y))


def _cross_null(template, Xtr, Xte, yte, y_null):
    """Accuracy of one cross-subject permutation (shuffled training
    labels y_null)."""
    dec = copy.deepcopy(template).fit(Xtr, y_null)
    return float(np.mean(dec.predict(Xte) == yte))


def _run_chunk(func, shared, jobs):
    return [func(*shared, job) for job in jobs]


def null_distribution(func, shared, jobs, desc):
    """func(*shared, job) for every permutation job, over N_JOBS CPU
    processes (GPU decoder: one process).

    All random draws are made beforehand by caller in same order as a
    serial loop, and output keeps order of jobs, so null distribution
    is identical for any N_JOBS. Jobs are sent in chunks so shared data
    is copied to workers only a few times.
    """
    n_jobs = 1 if DEVICE == "cuda" else effective_n_jobs(N_JOBS)
    if n_jobs == 1:
        return [func(*shared, job) for job in tqdm(jobs, desc=desc)]
    n_chunks = min(len(jobs), 4 * n_jobs)
    chunks = np.array_split(np.arange(len(jobs)), n_chunks)
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_run_chunk)(func, shared, [jobs[i] for i in c])
        for c in chunks)
    null = []
    with tqdm(total=len(jobs), desc=f"{desc} ({n_jobs} jobs)") as bar:
        for part in results:
            null.extend(part)
            bar.update(len(part))
    return null


def subset(X, meta, subject, emotions):
    """Rows of X and meta of one subject and given emotions."""
    keep = (meta.subject == subject) & meta.emotion.isin(emotions)
    return X[keep.to_numpy()], meta[keep].reset_index(drop=True)


def shuffle_within_sessions(y, sessions, rng):
    """Permute labels y separately within each session."""
    y = y.copy()
    for s in np.unique(sessions):
        idx = np.flatnonzero(sessions == s)
        y[idx] = rng.permutation(y[idx])
    return y


def summarise(y_true, y_pred, emotions):
    """Accuracy, recall per emotion and confusion matrix (rows = true)."""
    cm = confusion_matrix(y_true, y_pred, labels=emotions)
    recall = cm.diagonal() / cm.sum(1)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "recall": dict(zip(emotions, recall.round(3).tolist())),
        "confusion": cm.tolist(),
    }


def within_subject(X, meta, subject, emotions, n_train=None, n_perm=0,
                   seed=0):
    """Aim 1: leave-one-session-out decoding within one subject.

    n_train: number of training sessions per fold (random subset), so that
    within- and cross-subject decoders see same amount of data.
    """
    rng = np.random.default_rng(seed)
    Xs, ms = subset(X, meta, subject, emotions)
    y, sessions = ms.emotion.to_numpy(), ms.session.to_numpy()
    uniq = np.unique(sessions)

    def plan_folds():
        """(test session, training sessions) per fold, random subset of
        n_train training sessions drawn from rng."""
        folds = []
        for test_ses in uniq:
            train_ses = uniq[uniq != test_ses]
            if n_train and n_train < len(train_ses):
                train_ses = rng.choice(train_ses, n_train, replace=False)
            folds.append((test_ses, train_ses))
        return folds

    template = make_decoder()
    y_pred = _loso_predict(template, Xs, y, sessions, plan_folds())
    res = summarise(y, y_pred, emotions)
    res["per_session_acc"] = {
        s: float(np.mean(y[sessions == s] == y_pred[sessions == s]))
        for s in uniq
    }
    if n_perm:
        # draws per permutation: shuffle first, then fold subsets (same
        # rng order as a serial loop, so results do not depend on N_JOBS)
        jobs = []
        for _ in range(n_perm):
            y_null = shuffle_within_sessions(y, sessions, rng)
            jobs.append((y_null, plan_folds()))
        null = null_distribution(_within_null, (template, Xs, y, sessions),
                                 jobs, f"perm within {subject}")
        res["null"] = [float(v) for v in null]
        n_above = np.sum(np.array(null) >= res["accuracy"])
        res["p_value"] = (1 + n_above) / (1 + n_perm)
    return res


def cross_subject(X, meta, train_sub, test_sub, emotions, n_train=None,
                  n_perm=0, seed=0):
    """Aim 2: train on (n_train sessions of) one subject, test on all
    sessions of other.

    With --align, training subject's maps are first functionally
    aligned to test subject (see aligned_features); test data is
    left untouched.
    """
    rng = np.random.default_rng(seed)
    if ALIGN["method"] != "none":
        X = aligned_features(X, meta, train_sub, test_sub)
    Xtr, mtr = subset(X, meta, train_sub, emotions)
    Xte, mte = subset(X, meta, test_sub, emotions)
    # same number of training sessions as within-subject fold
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
        ses_tr = mtr.session.to_numpy()
        jobs = [shuffle_within_sessions(ytr, ses_tr, rng)
                for _ in range(n_perm)]
        null = null_distribution(_cross_null,
                                 (make_decoder(), Xtr, Xte, yte), jobs,
                                 f"perm {train_sub}->{test_sub}")
        res["null"] = [float(v) for v in null]
        n_above = np.sum(np.array(null) >= res["accuracy"])
        res["p_value"] = (1 + n_above) / (1 + n_perm)
    return res


def haufe_patterns(X, meta, subject, emotions):
    """Activation patterns of decoder trained on all sessions of one
    subject.

    Raw SVM weights are hard to interpret (voxel can get large weight
    just to cancel noise). Haufe et al. (2014) transform turns them
    into activation patterns, a_k = cov(X, s_k) / var(s_k) with s_k
    score of "emotion k vs rest" classifier, which show where activity
    actually carries each emotion. Each one-vs-rest classifier is
    transformed on its own: joint version (inverting cov(s)) is
    unstable because class scores are nearly collinear. Covariance
    is taken over all voxels, so maps are whole-brain even though
    decoder only uses top SCREENING_PERCENTILE% of voxels.

    Returns (labels, A) with A of shape (n_patterns, n_voxels).
    """
    Xs, ms = subset(X, meta, subject, emotions)
    return _haufe_fit(make_decoder(), Xs, ms.emotion.to_numpy())


def _haufe_fit(template, Xs, y):
    """Fit copy of template on (Xs, y) and return (labels, A) Haufe
    patterns, see haufe_patterns()."""
    dec = copy.deepcopy(template).fit(Xs, y)
    scores = dec.decision_function(Xs)
    classes = list(dec.classes_)
    if scores.ndim == 1:  # binary: one score, positive = classes[1]
        # orient so red = more active for emotion
        if classes[1] == "neutral":
            scores, classes = -scores, classes[::-1]
        scores, labels = scores[:, None], [f"{classes[1]} vs {classes[0]}"]
    else:
        labels = classes
    # centre both, then covariance of every voxel with every score
    Xc, sc = Xs - Xs.mean(0), scores - scores.mean(0)
    cov_xs = Xc.T @ sc / (len(Xs) - 1)
    return labels, (cov_xs / sc.var(0, ddof=1)).T


def _boot_chunk(template, Xs, y, jobs):
    """Sum and sum of squares of Haufe patterns over bootstrap samples
    (jobs = row indices per sample); summed here so workers never send
    back one whole-brain map per sample."""
    total = total_sq = 0.0
    for rows in jobs:
        _, A = _haufe_fit(template, Xs[rows], y[rows])
        total, total_sq = total + A, total_sq + A ** 2
    return total, total_sq


def bootstrap_patterns(X, meta, subject, emotions, n_boot, seed=0):
    """Bootstrap ratio (BSR) of Haufe patterns of one subject.

    Sessions are resampled with replacement (all maps of drawn session
    together, so within-session dependence is kept); decoder is refit
    and Haufe patterns recomputed on every sample. BSR = pattern of
    full data / bootstrap SD (McIntosh & Lobaugh, 2004), so it shows how
    *stable* each voxel's contribution is across sessions; |BSR| > 3 is
    roughly a two-sided p < .003 for that voxel (no correction).

    Draws are made beforehand in fixed order, so BSR does not depend on
    N_JOBS (apart from floating-point summation order). Returns
    (labels, BSR) with BSR of shape (n_patterns, n_voxels).
    """
    Xs, ms = subset(X, meta, subject, emotions)
    y, sessions = ms.emotion.to_numpy(), ms.session.to_numpy()
    template = make_decoder()
    labels, A = _haufe_fit(template, Xs, y)
    rng = np.random.default_rng(seed)
    uniq = np.unique(sessions)
    rows = {s: np.flatnonzero(sessions == s) for s in uniq}
    jobs = [np.concatenate([rows[s] for s in
                            rng.choice(uniq, len(uniq), replace=True)])
            for _ in range(n_boot)]

    n_jobs = 1 if DEVICE == "cuda" else effective_n_jobs(N_JOBS)
    chunks = np.array_split(np.arange(n_boot), min(n_boot, 4 * n_jobs))
    parts = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_boot_chunk)(template, Xs, y, [jobs[i] for i in c])
        for c in chunks)
    total = total_sq = 0.0
    desc = f"bootstrap {subject} {'/'.join(emotions)} ({n_jobs} jobs)"
    with tqdm(total=n_boot, desc=desc) as bar:
        for c, (t, t_sq) in zip(chunks, parts):
            total, total_sq = total + t, total_sq + t_sq
            bar.update(len(c))
    var = (total_sq - total ** 2 / n_boot) / (n_boot - 1)
    sd = np.sqrt(np.clip(var, 0, None))
    bsr = np.divide(A, sd, out=np.zeros_like(A), where=sd > 0)
    return labels, bsr


def bootstrap_diff(acc_a, acc_b, n_boot=10000, seed=0):
    """Within minus cross accuracy of same test sessions, with paired
    bootstrap 95% CI; returns mean diff and CI.

    acc_a, acc_b: session -> accuracy. Same session is tested by both
    decoders and sessions differ in difficulty, so per-session differences
    are resampled; resampling two lists independently would ignore that.
    """
    if set(acc_a) != set(acc_b):
        raise ValueError("Paired bootstrap needs same test sessions, got "
                         f"{sorted(acc_a)} and {sorted(acc_b)}")
    d = np.array([acc_a[s] - acc_b[s] for s in sorted(acc_a)])
    rng = np.random.default_rng(seed)
    diffs = d[rng.integers(len(d), size=(n_boot, len(d)))].mean(1)
    ci = np.percentile(diffs, [2.5, 97.5]).round(3).tolist()
    return float(d.mean()), ci


def decoder_per_emotion(cm, emotions):
    """TP/FN/FP/TN per emotion from decoder confusion matrix (rows =
    true)."""
    cm = np.asarray(cm)
    out = {}
    for i, e in enumerate(emotions):
        tp = cm[i, i]
        fn = cm[i].sum() - tp     # true e, predicted something else
        fp = cm[:, i].sum() - tp  # predicted e, true something else
        tn = cm.sum() - tp - fn - fp
        out[e] = {"TP": int(tp), "FN": int(fn), "FP": int(fp),
                  "TN": int(tn),
                  "recall": round(tp / max(tp + fn, 1), 3),
                  "precision": round(tp / max(tp + fp, 1), 3)}
    return out
