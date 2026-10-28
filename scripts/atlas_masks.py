"""Building sensory-cortex masks (e.g. V1/V2) from an atlas.

Used by `make-mask` stage. Masks are meant for --exclude-mask (or
--roi-mask): removing low-level visual cortex checks that emotion
decoding is not driven only by visual differences between stimuli.

Two atlases are supported:

    juelich      Juelich histological atlas shipped with nilearn
                 (maxprob, 25% threshold, 2 mm). Old approach, no longer
                 used for main analyses. Writes masks/<region>.nii.gz.
    canlab2018   CANlab 2018 combined atlas (2 mm), as used by
                 research group to remove visual cortex. Its cortex is
                 Glasser HCP-MMP1 parcellation. Downloaded once into
                 masks/atlases/. Writes masks/<region>_canlab2018.nii.gz.

Both masks are resampled to beta-map grid (nearest neighbour), so they
can be used directly with beta maps.

Usage:
    python emotion_decoding.py make-mask --region visual
    python emotion_decoding.py make-mask --region visual --atlas canlab2018
"""

import numpy as np
from nilearn.image import load_img, new_img_like, resample_to_img

from .config import MASK_DIR
from .data_loading import index_betas

# Old Juelich atlas, not using anymore. Label is used when it contains
# one of these strings.
SENSORY_REGIONS = {
    "visual": ["V1 BA17", "V2 BA18"],
    "auditory": ["Primary auditory cortex"],
}

# CANlab 2018 combined atlas (2 mm), as used by research project for
# removing visual cortex. Cortex is Glasser HCP-MMP1; label numbers below
# were read from atlas object (CANlab_combined_atlas_object_2018_2mm.mat)
# and checked against region centroids (V1/V2 in calcarine cortex).
CANLAB_2018_URL = (
    "https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/"
    "master/Atlases_and_parcellations/2018_Wager_combined_atlas/"
    "CANlab_2018_combined_atlas_2mm.nii.gz"
)
CANLAB_2018_REGIONS = {
    "visual": {"Ctx_V1_L": 1, "Ctx_V1_R": 2, "Ctx_V2_L": 7, "Ctx_V2_R": 8},
}


def make_canlab_mask(region):
    """Write masks/<region>_canlab2018.nii.gz from CANlab 2018 atlas,
    on beta-map grid."""
    import urllib.request

    if region not in CANLAB_2018_REGIONS:
        raise SystemExit("--atlas canlab2018 only supports: "
                         f"{list(CANLAB_2018_REGIONS)}")
    atlas_file = (MASK_DIR / "atlases"
                  / "CANlab_2018_combined_atlas_2mm.nii.gz")
    if not atlas_file.exists():  # download only once
        atlas_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {CANLAB_2018_URL}")
        urllib.request.urlretrieve(CANLAB_2018_URL, atlas_file)
    labels = CANLAB_2018_REGIONS[region]
    print("CANlab 2018 labels used:", labels)
    atlas = load_img(atlas_file)
    # binary mask: 1 where atlas label is one of region's labels
    inside = np.isin(np.asarray(atlas.dataobj), list(labels.values()))
    img = new_img_like(atlas, inside.astype("int8"))
    img = resample_to_img(img, index_betas().path.iloc[0],
                          interpolation="nearest")
    out = MASK_DIR / f"{region}_canlab2018.nii.gz"
    img.to_filename(out)
    print(f"Saved {out} ({int(np.asarray(img.dataobj).sum())} voxels)")


def make_region_mask(region):
    """Write masks/<region>.nii.gz from Juelich atlas, on beta-map
    grid."""
    from nilearn.datasets import fetch_atlas_juelich

    atlas = fetch_atlas_juelich("maxprob-thr25-2mm")
    ids = [i for i, label in enumerate(atlas.labels)
           if any(key in label for key in SENSORY_REGIONS[region])]
    if not ids:
        raise SystemExit(
            f"No Juelich labels matched {SENSORY_REGIONS[region]}")
    print("Juelich labels used:", [atlas.labels[i] for i in ids])
    maps = load_img(atlas.maps)
    # in maxprob atlas each voxel holds index of its label
    inside = np.isin(np.asarray(maps.dataobj), ids)
    img = new_img_like(maps, inside.astype("int8"))
    img = resample_to_img(img, index_betas().path.iloc[0],
                          interpolation="nearest")
    MASK_DIR.mkdir(exist_ok=True)
    out = MASK_DIR / f"{region}.nii.gz"
    img.to_filename(out)
    print(f"Saved {out} ({int(np.asarray(img.dataobj).sum())} voxels)")
