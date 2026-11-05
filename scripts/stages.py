"""Analysis stages run from command line (select, within, ...).

Every stage has signature stage_<name>(X, meta, args): X and meta come
from data_loading.load_features() and args are parsed command-line
options of emotion_decoding.py. Stage prints its results and returns
them; main() then writes them to results/<prefix>_<results_stem>.json.

    stage_select       each emotion vs neutral, within and across subjects,
                       plus cross-subject pattern correlation -> table
                       to pick emotions for main analysis.
    stage_within       Aim 1: within-subject decoding of --emotions, plus
                       every pair of them.
    stage_cross        Aim 2: cross-subject decoding in both directions,
                       within-minus-cross difference, and every pair.
    stage_rsa          Aim 3: pattern correlations and RDMs.
    stage_vs_neutral   `all --vs-neutral`: each emotion vs neutral with
                       permutation tests.
    stage_behaviour    participants' answers vs decoder (why does
                       cross-subject decoding fail?). Also makes figures.
    stage_plot         figures and NIfTI weight maps from saved results
                       (run `all` with same options first).

results_stem() builds part of file names that identifies data
(task, modality, masks, screening, alignment), so different settings never
overwrite each other's results or figures.
"""

import itertools
import json

import numpy as np
import pandas as pd
from nilearn.image import load_img
from nilearn.maskers import NiftiMasker
from scipy.stats import spearmanr

from .behaviour import behaviour_summary, load_behaviour
from .config import (ALIGN_MODALITIES, ALIGN_TASKS, ALL_EMOTIONS,
                    FIGURES_DIR, RESULTS_DIR, SUBJECTS)
from .data_loading import analysis_mask, data_tag
from .decoding import (bootstrap_diff, cross_subject, decoder_per_emotion,
                      haufe_patterns, within_subject)
from .similarity import rsa, stat_p


def p_text(res):
    """'  p=0.0123' if result has permutation p-value, else ''."""
    return f"  p={res['p_value']:.4f}" if "p_value" in res else ""


def stage_select(X, meta, args):
    """Emotion selection: each emotion vs neutral, within and across
    subjects, plus cross-subject pattern correlation -> table to pick
    3 emotions."""
    rows = []
    sim = rsa(X, meta, [e for e in ALL_EMOTIONS if e != "neutral"])
    a, b = SUBJECTS
    for emo in ALL_EMOTIONS:
        if emo == "neutral":
            continue
        pair = [emo, "neutral"]
        row = {"emotion": emo}
        for s in SUBJECTS:
            row[f"within_{s}"] = within_subject(
                X, meta, s, pair, n_train=args.n_train)["accuracy"]
        row[f"{a}->{b}"] = cross_subject(
            X, meta, a, b, pair, n_train=args.n_train)["accuracy"]
        row[f"{b}->{a}"] = cross_subject(
            X, meta, b, a, pair, n_train=args.n_train)["accuracy"]
        row["pattern_r"] = sim["cross_subject_r"][emo]
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows).round(3)
    print("\nEmotion vs neutral (chance = 0.50)\n", df.to_string(index=False))
    return df


def stage_within(X, meta, args):
    """Aim 1: within-subject decoding of all --emotions together, then of
    every pair of them (without permutations)."""
    res = {}
    for s in SUBJECTS:
        res[s] = within_subject(X, meta, s, args.emotions,
                                n_train=args.n_train, n_perm=args.n_perm)
        print(f"[within] {s}: acc={res[s]['accuracy']:.3f}  "
              f"recall={res[s]['recall']}" + p_text(res[s]))
    res["pairwise"] = {}
    for e1, e2 in itertools.combinations(args.emotions, 2):
        for s in SUBJECTS:
            acc = within_subject(X, meta, s, [e1, e2],
                                 n_train=args.n_train)["accuracy"]
            res["pairwise"][f"{s}:{e1}-{e2}"] = acc
            print(f"[within pair] {s} {e1} vs {e2}: {acc:.3f}")
    return res


def stage_cross(X, meta, args):
    """Aim 2: cross-subject decoding in both directions, compared with
    within-subject decoding on same test subject, then every pair of
    emotions."""
    res = {}
    for a, b in [SUBJECTS, SUBJECTS[::-1]]:
        key = f"{a}->{b}"
        res[key] = cross_subject(X, meta, a, b, args.emotions,
                                 n_train=args.n_train, n_perm=args.n_perm)
        print(f"[cross] {key}: acc={res[key]['accuracy']:.3f}  "
              f"recall={res[key]['recall']}" + p_text(res[key]))
        # within(b) vs cross(a->b), both evaluated on subject b's sessions
        within_b = within_subject(X, meta, b, args.emotions,
                                  n_train=args.n_train)
        diff, ci = bootstrap_diff(
            list(within_b["per_session_acc"].values()),
            list(res[key]["per_session_acc"].values()))
        res[key]["within_minus_cross"] = {"diff": diff, "ci95": ci}
        print(f"        within({b}) - cross({key}) = {diff:.3f}, "
              f"95% CI {ci}")
    res["pairwise"] = {}
    for e1, e2 in itertools.combinations(args.emotions, 2):
        for a, b in [SUBJECTS, SUBJECTS[::-1]]:
            acc = cross_subject(X, meta, a, b, [e1, e2],
                                n_train=args.n_train)["accuracy"]
            res["pairwise"][f"{a}->{b}:{e1}-{e2}"] = acc
            print(f"[cross pair] {a}->{b} {e1} vs {e2}: {acc:.3f}")
    return res


def stage_rsa(X, meta, args):
    """Aim 3: representational similarity of --emotions (see
    similarity.py)."""
    res = rsa(X, meta, args.emotions)
    print("[rsa] cross-subject r:", res["cross_subject_r"])
    for s in SUBJECTS:
        print(f"[rsa] split-half r {s}:", res["split_half_r"][s])
    print("[rsa] RDM similarity (Spearman):", res["rdm_spearman"])
    return res


def stage_vs_neutral(X, meta, args):
    """Each emotion vs neutral (chance = .50), within and across subjects,
    with permutation tests and within-minus-cross comparison."""
    res = {}
    for emo in [e for e in args.emotions if e != "neutral"]:
        pair = [emo, "neutral"]
        r = {"within": {}, "cross": {}}
        for s in SUBJECTS:
            r["within"][s] = within_subject(X, meta, s, pair,
                                            n_train=args.n_train,
                                            n_perm=args.n_perm)
        for a, b in [SUBJECTS, SUBJECTS[::-1]]:
            c = cross_subject(X, meta, a, b, pair, n_train=args.n_train,
                              n_perm=args.n_perm)
            # within(b) vs cross(a->b), both tested on subject b
            diff, ci = bootstrap_diff(
                list(r["within"][b]["per_session_acc"].values()),
                list(c["per_session_acc"].values()))
            c["within_minus_cross"] = {"diff": diff, "ci95": ci}
            r["cross"][f"{a}->{b}"] = c
        res[emo] = r

        # one summary line per emotion
        def p(d):
            return f" p={d['p_value']:.3f}" if "p_value" in d else ""
        within = "  ".join(
            f"within {s}={r['within'][s]['accuracy']:.2f}{p(r['within'][s])}"
            for s in SUBJECTS)
        cross = "  ".join(f"{k}={v['accuracy']:.2f}{p(v)}"
                          for k, v in r["cross"].items())
        print(f"[{emo} vs neutral] {within}  {cross}")
    return res


def stage_behaviour(X, meta, args):
    """Does participant's own recognition explain why decoding
    transfers badly?

    For chosen emotions, compares what each subject answered in
    scanner (behavioural confusion, TP/FN/FP/TN) with what decoder
    predicts: within each subject, and trained on --train-sub, tested on
    --test-sub. If test subject often mixes up e.g. pride and
    happiness, their brain patterns for those may be less distinct and
    decoder will mix them up too.
    """
    emotions = args.emotions
    train_sub, test_sub = args.train_sub, args.test_sub
    beh = load_behaviour(args.task, args.modality)
    res = {"emotions": emotions, "behaviour": {}, "decoder": {}}

    # 1. What did each participant answer?
    for s in SUBJECTS:
        r = behaviour_summary(beh, s, emotions)
        res["behaviour"][s] = r
        print(f"\n[behaviour] {s}: accuracy on {emotions} = "
              f"{r['accuracy']:.3f} "
              f"(all 9 emotions: {r['accuracy_all_emotions']:.3f})")
        print(pd.DataFrame.from_dict(r["per_emotion"], orient="index")
              .to_string())
        print("  answers (rows = true, cols = chosen):")
        answers = pd.DataFrame(r["confusion"], index=emotions,
                               columns=r["confusion_answers"])
        # only show answers that were given at least once
        print(answers.loc[:, lambda d: d.sum() > 0].to_string())

    # 2. What does decoder predict (within each subject and across)?
    cross_key = f"{train_sub}->{test_sub}"
    dec = {f"within {s}": within_subject(X, meta, s, emotions,
                                         n_train=args.n_train)
           for s in SUBJECTS}
    dec[cross_key] = cross_subject(X, meta, train_sub, test_sub, emotions,
                                   n_train=args.n_train)
    for name, r in dec.items():
        r["per_emotion"] = decoder_per_emotion(r["confusion"], emotions)
        print(f"\n[decoder] {name}: acc={r['accuracy']:.3f}")
        print(pd.DataFrame.from_dict(r["per_emotion"], orient="index")
              .to_string())
        print(pd.DataFrame(r["confusion"], index=emotions,
                           columns=emotions).to_string())
    res["decoder"] = dec

    # 3. Do decoder's mistakes look like participant's mistakes?
    # Off-diagonal confusion rates (row-normalised), behaviour vs decoder.
    off = ~np.eye(len(emotions), dtype=bool)

    def rates(M):
        # drop behavioural 'other' column, then normalise each row
        M = np.asarray(M, dtype=float)[:, :len(emotions)]
        return (M / np.maximum(M.sum(1, keepdims=True), 1))[off]

    beh_train = res["behaviour"][train_sub]["within_set"]
    beh_test = res["behaviour"][test_sub]["within_set"]
    comparisons = {
        f"behaviour {test_sub} vs decoder {cross_key}":
            (beh_test, dec[cross_key]["confusion"]),
        f"behaviour {test_sub} vs decoder within {test_sub}":
            (beh_test, dec[f"within {test_sub}"]["confusion"]),
        f"behaviour {train_sub} vs decoder within {train_sub}":
            (beh_train, dec[f"within {train_sub}"]["confusion"]),
    }
    res["error_similarity"] = {}
    # with 2 emotions there are only 2 off-diagonal cells: no correlation
    if len(emotions) > 2:
        for name, (b, d) in comparisons.items():
            rho = stat_p(spearmanr(rates(b), rates(d)))[0]
            res["error_similarity"][name] = (None if np.isnan(rho)
                                             else round(float(rho), 3))
            print(f"[errors] {name}: Spearman rho = "
                  f"{res['error_similarity'][name]}")

    # 4. Sessions where test subject recognised emotions worse ->
    # worse decoding?
    b_ses = res["behaviour"][test_sub]["per_session_acc"]
    d_ses = dec[cross_key]["per_session_acc"]
    shared = sorted(set(b_ses) & set(d_ses))
    if len(shared) > 2:
        rho, p = stat_p(spearmanr([b_ses[s] for s in shared],
                                  [d_ses[s] for s in shared]))
        res["session_behaviour_vs_decoding"] = {
            "n_sessions": len(shared),
            "spearman_rho": round(float(rho), 3),
            "p": round(float(p), 4),
        }
        print(f"[sessions] {test_sub}: behavioural vs {cross_key} decoding "
              f"accuracy per session: rho = {rho:.3f}, p = {p:.4f} "
              f"(n = {len(shared)})")

    from . import visualise  # imported here: matplotlib is slow to load
    out_dir = (FIGURES_DIR
               / f"behaviour-{'-'.join(emotions)}_{results_stem(args)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    visualise.make_behaviour_figures(res, SUBJECTS, train_sub, test_sub,
                                     out_dir)
    return res


def results_stem(args):
    """Data part of result/figure names, e.g. 'recog_audiovisual_
    wholebrain' or 'recog_audiovisual_wholebrain_align-procrustes300'."""
    stem = (f"{args.task}_{args.modality}_"
            f"{data_tag(args.roi_mask, args.exclude_mask)}")
    # default stays out of name, so existing 5% results keep their files
    if args.screening_percentile != 5:
        stem += f"_screen-{args.screening_percentile:g}"
    # separate files, so unaligned results are never overwritten
    if args.align != "none":
        # ridge-global has no parcels, so no piece count in name
        pieces = "" if args.align == "ridge-global" else args.align_pieces
        stem += f"_align-{args.align}{pieces}"
        # non-default alignment data is spelled out in name aswell
        if (args.align_tasks != ALIGN_TASKS
                or args.align_modalities != ALIGN_MODALITIES):
            stem += (f"-{'-'.join(args.align_tasks)}"
                     f"-{'-'.join(args.align_modalities)}")
    return stem


def stage_plot(X, meta, args):
    """Figures from saved results (run `all` first) + decoder weight
    maps."""
    from . import visualise

    stem = results_stem(args)
    prefix = "vsneutral" if args.vs_neutral else "all"
    res_file = RESULTS_DIR / f"{prefix}_{stem}.json"
    if not res_file.exists():
        raise SystemExit(f"{res_file} not found -- run `all` stage "
                         "with same options first.")
    res = json.loads(res_file.read_text())
    emotions = res["args"]["emotions"]  # plot what was actually decoded
    # select table is optional (only if `select` was run)
    sel_file = RESULTS_DIR / f"select_{stem}.json"
    select = (json.loads(sel_file.read_text())["select"]
              if sel_file.exists() else None)

    out_dir = FIGURES_DIR / (f"vsneutral_{stem}" if args.vs_neutral
                             else stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = analysis_mask(args.roi_mask, args.exclude_mask)
    masker = NiftiMasker(mask_img=mask).fit()
    # vs-neutral: one "emotion vs neutral" map per emotion; otherwise one
    # map per emotion
    if args.vs_neutral:
        decodings = [[e, "neutral"] for e in res["vs_neutral"]]
    else:
        decodings = [emotions]
    patterns = {}
    for s in SUBJECTS:
        labels, imgs = [], []
        for emos in decodings:
            lab, A = haufe_patterns(X, meta, s, emos)
            labels += lab
            imgs += [masker.inverse_transform(a) for a in A]
        patterns[s] = (labels, imgs)
        for label, img in zip(labels, imgs):  # NIfTIs for MRIcroGL
            name = f"weights_{s}_{label.replace(' ', '_')}.nii.gz"
            img.to_filename(out_dir / name)

    excluded = [load_img(m) for m in args.exclude_mask]
    if args.vs_neutral:
        visualise.make_vs_neutral_figures(res, select, SUBJECTS, mask,
                                          excluded, patterns, out_dir)
    else:
        visualise.make_all_figures(res, select, emotions, SUBJECTS, mask,
                                   excluded, patterns, out_dir)
    print(f"Figures saved in {out_dir}")
    return None
