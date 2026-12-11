#!/usr/bin/env python3
"""Within- and cross-subject decoding of perceived emotions from SPM betas.

Adapted from Nilearn Haxby example (haxby-decoding.py). Haxby
example starts from raw BOLD and fits first-level GLM itself to get one
z-map per condition and run. Since research team already ran that GLM
in SPM12, I start from its output: one beta map per session x task x
emotion x modality.

    Haxby example                      This project
    -------------                      ------------
    run (chunk)                     -> session  (CV groups)
    z-map per condition per run     -> beta map per emotion per session
    FirstLevelModel                 -> (already done in SPM, skipped)
    Decoder(screening_percentile=5) -> SelectPercentile(5) + LinearSVC
    LeaveOneGroupOut over runs      -> leave-one-session-out (Aim 1)
                                       train sub A -> test sub B (Aim 2)
                                       pattern correlations / RDMs (Aim 3)

Usage (backtick (`) at end of line continues it):
    python emotion_decoding.py select                     # pick emotions
    python emotion_decoding.py within --emotions anger pride happiness
    python emotion_decoding.py cross  --emotions anger pride happiness
    python emotion_decoding.py rsa
    python emotion_decoding.py all --emotions anger pride happiness `
        --n-perm 1000
    python emotion_decoding.py all ... --device cuda      # decoder on GPU
    python emotion_decoding.py all ... --screening-percentile 25
    python emotion_decoding.py plot             # figures of `all` results
    python emotion_decoding.py all --vs-neutral --emotions anger pride ... `
        --n-perm 1000
    python emotion_decoding.py plot --vs-neutral  # each emotion vs neutral

    # participant answers vs decoder (Sub001 -> Sub003)
    python emotion_decoding.py behaviour `
        --emotions pride relief interest happiness

    # masks/visual.nii.gz (V1+V2)
    python emotion_decoding.py make-mask --region visual
    # masks/visual_canlab2018.nii.gz
    python emotion_decoding.py make-mask --region visual --atlas canlab2018
    python emotion_decoding.py all ... --exclude-mask masks/visual.nii.gz

Example:
    1. Selection of 3 emotions to decode:
        python emotion_decoding.py select
    2. Main analysis (within- and cross-subject decoding, plus RSA) on
       chosen emotions:
        python emotion_decoding.py all --emotions anger pride happiness `
            --n-perm 1000
        python emotion_decoding.py plot
    3. Main analysis w/o visual cortex and on chosen emotions:
        $m  = "masks/visual_canlab2018.nii.gz"
        python emotion_decoding.py all --emotions anger pride happiness `
            --exclude-mask $m --n-perm 1000
        python emotion_decoding.py plot --exclude-mask $m
    4a. Additional analysis of each emotion vs neutral (chance = 0.50):
        python emotion_decoding.py all --vs-neutral --emotions anger `
            anxiety disgust happiness interest pride relief sadness `
            --n-perm 1000
        python emotion_decoding.py plot --vs-neutral
    4b. Same as 4a but w/o visual cortex:
        $m  = "masks/visual_canlab2018.nii.gz"
        python emotion_decoding.py all --vs-neutral --emotions anger `
            anxiety disgust happiness interest pride relief sadness `
            --exclude-mask $m --n-perm 1000
        python emotion_decoding.py plot --vs-neutral --exclude-mask $m
    5. Why does cross-subject decoding fail? Compare participants' own
       answers (1N_behavioral) with decoder, for any set of emotions:
        python emotion_decoding.py behaviour `
            --emotions pride relief interest happiness
        python emotion_decoding.py behaviour `
            --emotions pride relief interest happiness `
            --train-sub Sub003 --test-sub Sub001
    6. Functional alignment (fmralign) before cross-subject decoding. Any
       stage that decodes across subjects accepts --align; without it
       nothing changes. Results/figures get an '_align-<method><pieces>'
       suffix, e.g.
       results/all_recog_audiovisual_wholebrain_align-procrustes300.json
        python emotion_decoding.py all --emotions anger pride happiness `
            --align procrustes
        python emotion_decoding.py plot --emotions anger pride happiness `
            --align procrustes
        python emotion_decoding.py all --emotions anger pride happiness `
            --align ot --align-pieces 300
        python emotion_decoding.py behaviour `
            --emotions pride relief interest happiness --align procrustes

Code layout (this file only parses arguments and runs stages; modules
live in scripts/, run this file from project root):
    config.py        paths, subjects, emotions
    data_loading.py  beta-map index, analysis mask, masked + z-scored
                     features
    atlas_masks.py   make-mask: V1/V2 masks from Juelich / CANlab atlas
    alignment.py     functional alignment (--align)
    behaviour.py     participants' answers in scanner (1N_behavioral)
    decoding.py      decoders, within- and cross-subject decoding
    similarity.py    RSA (pattern correlations, RDMs)
    stages.py        select / within / cross / rsa / ... stages
    visualise.py     figures
"""

import argparse
import json

from scripts import decoding
from scripts.alignment import setup_alignment
from scripts.atlas_masks import SENSORY_REGIONS, make_canlab_mask, make_region_mask
from scripts.config import ALIGN_MODALITIES, ALIGN_TASKS, RESULTS_DIR, SUBJECTS
from scripts.data_loading import load_features
from scripts.stages import (results_stem, stage_behaviour, stage_cross, stage_plot,
                    stage_regions, stage_rsa, stage_select, stage_vs_neutral,
                    stage_within)


def default_n_jobs():
    """Physical CPU cores (hyperthreads add little for these fits)."""
    from joblib import cpu_count
    return max(1, cpu_count(only_physical_cores=True))


def parse_args():
    """Command-line options (see module docstring, or run with -h)."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["select", "within", "cross", "rsa",
                                     "all", "plot", "make-mask",
                                     "behaviour", "regions"])
    # what to decode
    p.add_argument("--emotions", nargs="+",
                   default=["anger", "pride", "happiness"])
    p.add_argument("--task", default="recog",
                   choices=["passive", "emo", "recog"])
    p.add_argument("--modality", default="audiovisual",
                   choices=["audio", "video", "audiovisual"])
    # how to decode
    p.add_argument("--n-train", type=int, default=17,
                   help="training sessions per decoder (17 = LOSO size "
                        "with 18 sessions; keeps within/cross fair)")
    p.add_argument("--n-perm", type=int, default=0,
                   help="permutations (0 = skip; 1000 for final)")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cuda = run decoder on GPU with PyTorch")
    p.add_argument("--n-jobs", type=int, default=default_n_jobs(),
                   help="CPU processes for permutations and alignment "
                        "parcels (default: physical cores; -1 = all "
                        "logical cores; results do not depend on it)")
    p.add_argument("--screening-percentile", type=float, default=5,
                   help="percentage of voxels decoder keeps, by highest "
                        "ANOVA F-score (100 = all); results/figures get "
                        "'_screen-<value>' suffix unless 5")
    p.add_argument("--vs-neutral", action="store_true",
                   help="all/plot: decode each emotion vs neutral instead "
                        "of emotions against each other")
    # which voxels
    p.add_argument("--roi-mask", default=None,
                   help="optional ROI mask (NIfTI, same space) e.g. "
                        "visual/auditory")
    p.add_argument("--exclude-mask", nargs="+", default=[],
                   help="mask(s) whose voxels are removed, e.g. "
                        "masks/visual.nii.gz (see make-mask)")
    # make-mask
    p.add_argument("--region", default="visual",
                   choices=list(SENSORY_REGIONS),
                   help="make-mask only: which sensory region to build")
    p.add_argument("--atlas", default="juelich",
                   choices=["juelich", "canlab2018"],
                   help="make-mask only: atlas to take region from")
    # regions
    p.add_argument("--table-percentile", type=float, default=5,
                   help="regions only: threshold weight maps at top "
                        "percent of |value| (5 = same as figures)")
    p.add_argument("--min-cluster", type=int, default=20,
                   help="regions only: smallest cluster kept (voxels)")
    p.add_argument("--n-boot", type=int, default=0,
                   help="regions only: bootstrap resamples of sessions "
                        "for bootstrap-ratio maps (0 = skip; 1000 for "
                        "final); runs over --n-jobs processes")
    p.add_argument("--bsr-threshold", type=float, default=3,
                   help="regions only: threshold for bootstrap-ratio "
                        "tables, |BSR| >= value (3 ~ p < .003 per voxel)")
    # behaviour
    p.add_argument("--train-sub", default="Sub001", choices=SUBJECTS,
                   help="behaviour only: decoder trained on")
    p.add_argument("--test-sub", default="Sub003", choices=SUBJECTS,
                   help="behaviour only: decoder tested on")
    # functional alignment
    p.add_argument("--align", default="none",
                   choices=["none", "procrustes", "ot", "ridge",
                            "ridge-global"],
                   help="functional alignment before cross-subject "
                        "decoding (fmralign); none = as before; "
                        "ridge-global = whole-mask ridge of Ferrante "
                        "et al. 2024 (ignores --align-pieces)")
    p.add_argument("--align-pieces", type=int, default=300,
                   help="number of parcels for piecewise alignment "
                        "(Bazeille et al. 2021: ~300)")
    p.add_argument("--align-tasks", nargs="+", default=ALIGN_TASKS,
                   choices=["passive", "emo", "recog"],
                   help="tasks whose condition maps are used to learn "
                        "alignment")
    p.add_argument("--align-modalities", nargs="+",
                   default=ALIGN_MODALITIES,
                   choices=["audio", "video", "audiovisual"])
    args = p.parse_args()

    if not 0 < args.screening_percentile <= 100:
        p.error("--screening-percentile must be above 0 and at most 100")
    # alignment must never be learnt on data that is decoded
    if (args.align != "none" and args.task in args.align_tasks
            and args.modality in args.align_modalities):
        p.error("--align-tasks/--align-modalities include decoded data "
                f"({args.task} {args.modality}): alignment would be "
                "learnt on test data")
    if args.n_boot == 1:
        p.error("--n-boot must be 0 or at least 2")
    if args.device == "cuda" and args.stage != "make-mask" and not (
            args.stage == "regions" and not args.n_boot):
        import torch
        if not torch.cuda.is_available():
            p.error("--device cuda requested but PyTorch cannot find "
                    "CUDA GPU")
    return args


def main():
    args = parse_args()

    # make-mask needs no features so it stops here
    if args.stage == "make-mask":
        if args.atlas == "canlab2018":
            make_canlab_mask(args.region)
        else:
            make_region_mask(args.region)
        return
    # regions without bootstrap only reads maps saved by `plot`
    if args.stage == "regions" and not args.n_boot:
        stage_regions(None, None, args)
        return

    decoding.DEVICE = args.device
    decoding.SCREENING_PERCENTILE = args.screening_percentile
    decoding.N_JOBS = args.n_jobs
    if args.device == "cuda":
        import torch
        print(f"Decoding on GPU: {torch.cuda.get_device_name(0)}")

    X, meta = load_features(args.task, args.modality, args.roi_mask,
                            args.exclude_mask)
    n_sessions = ", ".join(
        f"{s}: {meta[meta.subject == s].session.nunique()} sessions"
        for s in SUBJECTS)
    print(f"{len(meta)} maps, {X.shape[1]} voxels | {n_sessions}")

    # plot/regions only read saved results so they need no alignment
    if args.stage == "plot":
        stage_plot(X, meta, args)
        return
    if args.stage == "regions":
        stage_regions(X, meta, args)
        return
    setup_alignment(args)

    stages = {"select": stage_select, "within": stage_within,
              "cross": stage_cross, "rsa": stage_rsa,
              "vs_neutral": stage_vs_neutral, "behaviour": stage_behaviour}
    # which stages to run and prefix of results file
    if args.stage == "all" and args.vs_neutral:
        todo, prefix = ["vs_neutral"], "vsneutral"
    elif args.stage == "all":
        todo, prefix = ["within", "cross", "rsa"], "all"
    elif args.stage == "behaviour":
        # emotions in name so doesn't get overwritten
        todo = ["behaviour"]
        prefix = f"behaviour-{'-'.join(args.emotions)}"
    else:
        todo, prefix = [args.stage], args.stage
    results: dict = {name: stages[name](X, meta, args) for name in todo}

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{prefix}_{results_stem(args)}.json"
    if "select" in results:  # DataFrame -> list of dicts for JSON
        results["select"] = results["select"].to_dict(orient="records")
    # default=float: numpy numbers are not JSON-serialisable by themself
    out.write_text(json.dumps({"args": vars(args), **results}, indent=2,
                              default=float))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
