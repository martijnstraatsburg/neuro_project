"""Paths and constants shared by all modules of emotion-decoding project.

Everything that describes *where* data lives or *what* data set
contains is defined here once, so other modules never hard-code path
or subject/emotion name.

Folder layout (relative to this file):

    data/            SPM12 first-level beta maps, one folder per subject x
                     modality x task, one subfolder per GLM version
                     (BAS1/BAS2) and one per emotion, e.g.
                     sub-001_audiovisual_recog/BAS2/anger/
                         sub-001_ses-01_run-3_recog_anger_audiovisual.nii
                     tasks: recog, emo, passive. Only GLM_VERSION is read.
    cache/glm_v2/    cached masks, feature matrices, alignment maps and
                     parcellations (safe to delete; rebuilt on demand)
    results/         JSON output of every analysis stage
    figures/         PNG figures and NIfTI weight maps (see visualise.py)
    masks/           region masks made with `make-mask` (and atlases)
    1N_behavioral/   participants' answers in scanner (CSV)

Constants:

    SUBJECTS           two participants; order matters, since
                       SUBJECTS[0] -> SUBJECTS[1] is default
                       cross-subject direction.
    ALL_EMOTIONS       nine conditions of experiment (eight
                       emotions + neutral), as named in beta file names.
    GLM_VERSION        which SPM model subfolder is read. BAS2 is only
                       one present for every subject x task (Sub003
                       recog/emo have no BAS1), and its recog maps are
                       identical to original data/sub-00X_audiovisual/.
    ALIGN_TASKS,       default data for functional alignment (--align):
    ALIGN_MODALITIES   tasks/modalities that are *not* decoded, so
                       alignment is learnt on independent data. Only
                       audiovisual maps exist in data/ for now.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project root (this file is in scripts/)
DATA_DIR = ROOT / "data"
# glm_v2: new betas get their own cache folder, so caches built from
# old GLM are never reused by accident
CACHE_DIR = ROOT / "cache" / "glm_v2"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
MASK_DIR = ROOT / "masks"

SUBJECTS = ["Sub001", "Sub003"]
ALL_EMOTIONS = [
    "anger", "anxiety", "disgust", "happiness", "interest",
    "neutral", "pride", "relief", "sadness",
]

GLM_VERSION = "BAS2"

# Default data for functional alignment: tasks which aren't decoded
ALIGN_TASKS = ["passive", "emo"]
ALIGN_MODALITIES = ["audiovisual"]
