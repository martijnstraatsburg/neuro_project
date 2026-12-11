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
                       (run `all` with same options first). Statistics that
                       need no decoder (paired CIs, FDR, RSA) are recomputed
                       first and saved back to results file.
    stage_regions      tables of brain regions behind weight maps, and
                       (--n-boot) bootstrap-ratio maps of their stability.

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
from scipy.stats import false_discovery_control, spearmanr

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


def add_within_minus_cross(within, cross):
    """Within minus cross accuracy with 95% CI, saved in cross result; both
    results must be tested on same subject. Returns (diff, CI)."""
    diff, ci = bootstrap_diff(within["per_session_acc"],
                              cross["per_session_acc"])
    cross["within_minus_cross"] = {"diff": diff, "ci95": ci}
    return diff, ci


def add_vs_neutral_statistics(vsn):
    """Paired within-minus-cross CIs and FDR-corrected p-values of
    `all --vs-neutral`, then prints them.

    Each emotion gives 4 tests (2 within, 2 cross), all corrected together
    with Benjamini-Hochberg; q_value is saved next to p_value. Uses saved
    accuracies and p-values only, so no decoder is trained.
    """
    a, b = SUBJECTS
    for r in vsn.values():
        for train, test in [(a, b), (b, a)]:
            add_within_minus_cross(r["within"][test],
                                   r["cross"][f"{train}->{test}"])
    tests = [(f"{emo} within {k}", v) for emo, r in vsn.items()
             for k, v in r["within"].items()]
    tests += [(f"{emo} {k}", v) for emo, r in vsn.items()
              for k, v in r["cross"].items()]
    tests = [(name, v) for name, v in tests if "p_value" in v]
    if not tests:
        return
    q_values = false_discovery_control([v["p_value"] for _, v in tests],
                                       method="bh")
    print(f"\nEmotion vs neutral, FDR over {len(tests)} tests:")
    for (name, v), q in zip(tests, q_values):
        v["q_value"] = float(q)
        gap = ""
        if "within_minus_cross" in v:
            gap = (f"  within-cross={v['within_minus_cross']['diff']:+.3f} "
                   f"CI {v['within_minus_cross']['ci95']}")
        print(f"  {name:28s} acc={v['accuracy']:.3f}  "
              f"p={v['p_value']:.4f}  q={q:.4f}{gap}")


def print_rsa(res):
    """Print RSA statistics (see similarity.py)."""
    print("[rsa] cross-subject r:", res["cross_subject_r"])
    print("[rsa]   95% CI:", res["cross_subject_ci95"])
    print("[rsa]   noise ceiling:", res["noise_ceiling"])
    for s in SUBJECTS:
        print(f"[rsa] split-half r {s}:", res["split_half_r"][s])
        print(f"[rsa]   reliability (Spearman-Brown) {s}:",
              res["reliability"][s])
        print("[rsa]   95% CI:", res["reliability_ci95"][s])
    minus = res["minus_neutral"]
    print("[rsa] emotion minus neutral, cross-subject r:",
          minus["cross_subject_r"])
    print("[rsa]   95% CI:", minus["cross_subject_ci95"])
    print("[rsa]   noise ceiling:", minus["noise_ceiling"])
    for s in SUBJECTS:
        print(f"[rsa]   reliability {s}:", minus["reliability"][s])
    print(f"[rsa] RDM similarity (Spearman): {res['rdm_spearman']}, "
          f"p = {res['rdm_p']:.4f} "
          f"(exact, {res['rdm_n_orderings']} orderings)")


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
        diff, ci = add_within_minus_cross(within_b, res[key])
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
    print_rsa(res)
    return res


def stage_vs_neutral(X, meta, args):
    """Each emotion vs neutral (chance = .50), within and across subjects,
    with permutation tests, FDR correction and within-minus-cross
    comparison."""
    res = {}
    for emo in [e for e in args.emotions if e != "neutral"]:
        pair = [emo, "neutral"]
        r = {"within": {}, "cross": {}}
        for s in SUBJECTS:
            r["within"][s] = within_subject(X, meta, s, pair,
                                            n_train=args.n_train,
                                            n_perm=args.n_perm)
        for a, b in [SUBJECTS, SUBJECTS[::-1]]:
            r["cross"][f"{a}->{b}"] = cross_subject(
                X, meta, a, b, pair, n_train=args.n_train,
                n_perm=args.n_perm)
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
    add_vs_neutral_statistics(res)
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


def refresh_statistics(res, X, meta, res_file):
    """Recompute everything in saved results that needs no decoder, so
    figures, printed numbers and JSON use current statistics without
    rerunning permutations. Accuracies and p-values are not changed."""
    if "vs_neutral" in res:
        add_vs_neutral_statistics(res["vs_neutral"])
    else:
        a, b = SUBJECTS
        print()
        for train, test in [(a, b), (b, a)]:
            diff, ci = add_within_minus_cross(
                res["within"][test], res["cross"][f"{train}->{test}"])
            print(f"within({test}) - cross({train}->{test}) = {diff:.3f}, "
                  f"95% CI {ci}")
        res["rsa"] = rsa(X, meta, res["args"]["emotions"])
        print_rsa(res["rsa"])
    # via temporary file: results can take hours to recreate, so never leave
    # half-written file behind
    tmp = res_file.with_name(res_file.name + ".tmp")
    tmp.write_text(json.dumps(res, indent=2, default=float))
    tmp.replace(res_file)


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
    refresh_statistics(res, X, meta, res_file)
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


def figure_dir(args):
    """figures/<stem> (or vsneutral_<stem>) where `plot` saves maps."""
    stem = results_stem(args)
    return FIGURES_DIR / (f"vsneutral_{stem}" if args.vs_neutral else stem)


def stage_regions(X, meta, args):
    """Region tables of weight maps (see region_table.py).

    Always: tables of Haufe maps saved by `plot` (top
    --table-percentile %). With --n-boot N (needs X, meta): bootstrap
    sessions N times per subject and map, save bootstrap-ratio maps
    bsr_<subject>_<label>.nii.gz next to Haufe maps. If BSR maps exist
    (now or from earlier run), also tables at |BSR| >= --bsr-threshold,
    so threshold can be changed later without bootstrapping again.
    """
    from .decoding import bootstrap_patterns
    from .region_table import make_region_tables

    fig_dir = figure_dir(args)
    info_file = fig_dir / "bsr_info.json"
    if args.n_boot:
        # same decodings as `plot`: emotions actually decoded in results
        prefix = "vsneutral" if args.vs_neutral else "all"
        res_file = RESULTS_DIR / f"{prefix}_{results_stem(args)}.json"
        if res_file.exists():
            res = json.loads(res_file.read_text())
            emotions = res["args"]["emotions"]
            vsn = list(res.get("vs_neutral", emotions))
        else:
            emotions = vsn = args.emotions
        decodings = ([[e, "neutral"] for e in vsn if e != "neutral"]
                     if args.vs_neutral else [emotions])
        masker = NiftiMasker(
            mask_img=analysis_mask(args.roi_mask, args.exclude_mask)).fit()
        fig_dir.mkdir(parents=True, exist_ok=True)
        for s in SUBJECTS:
            for emos in decodings:
                labels, B = bootstrap_patterns(X, meta, s, emos, args.n_boot)
                for label, b in zip(labels, B):
                    name = f"bsr_{s}_{label.replace(' ', '_')}.nii.gz"
                    masker.inverse_transform(b).to_filename(fig_dir / name)
        info_file.write_text(json.dumps(
            {"n_boot": args.n_boot, "seed": 0,
             "screening_percentile": args.screening_percentile}, indent=2))
        print(f"Bootstrap-ratio maps saved in {fig_dir}")

    make_region_tables(fig_dir, args.table_percentile, args.min_cluster)
    if info_file.exists():
        n_boot = json.loads(info_file.read_text())["n_boot"]
        make_region_tables(fig_dir, args.table_percentile, args.min_cluster,
                           bsr_threshold=args.bsr_threshold, n_boot=n_boot)
