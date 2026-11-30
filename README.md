# neuro_project
Research Project for Neuro Group

## CLI reference (`emotion_decoding.py`)

Run `python emotion_decoding.py -h` for the full help text with usage examples.

### Positional argument (required)

| Argument | Options |
|---|---|
| `stage` | `select`, `within`, `cross`, `rsa`, `all`, `plot`, `make-mask`, `behaviour` |

### What to decode

| Flag | Default | Options |
|---|---|---|
| `--emotions` | `anger pride happiness` | One or more of `anger`, `anxiety`, `disgust`, `happiness`, `interest`, `neutral`, `pride`, `relief`, `sadness` |
| `--task` | `recog` | `passive`, `emo`, `recog` |
| `--modality` | `audiovisual` | `audio`, `video`, `audiovisual` |

### How to decode

| Flag | Default | Options |
|---|---|---|
| `--n-train` | `17` | int: training sessions per decoder |
| `--n-perm` | `0` | int: permutations (0 skips them, 1000 for final runs) |
| `--device` | `cpu` | `cpu`, `cuda` (exits with an error if PyTorch can't find a CUDA GPU) |
| `--n-jobs` | physical CPU cores | int (`-1` = all logical cores) |
| `--screening-percentile` | `5` | float, above 0 and at most 100 (100 = all voxels); any value other than 5 adds `_screen-<value>` to output names |
| `--vs-neutral` | off | switch with no value (for `all`/`plot`): decode each emotion vs neutral |

### Which voxels

| Flag | Default | Options |
|---|---|---|
| `--roi-mask` | none | path to a NIfTI mask |
| `--exclude-mask` | none | one or more NIfTI paths, e.g. `masks/visual_canlab2018.nii.gz` |

### `make-mask` only

| Flag | Default | Options |
|---|---|---|
| `--region` | `visual` | `visual`, `auditory` (`canlab2018` only defines `visual`) |
| `--atlas` | `juelich` | `juelich`, `canlab2018` |

### `behaviour` only

| Flag | Default | Options |
|---|---|---|
| `--train-sub` | `Sub001` | `Sub001`, `Sub003` |
| `--test-sub` | `Sub003` | `Sub001`, `Sub003` |

### Functional alignment

| Flag | Default | Options |
|---|---|---|
| `--align` | `none` | `none`, `procrustes`, `ot`, `ridge`, `ridge-global` (`ridge-global` ignores `--align-pieces`) |
| `--align-pieces` | `300` | int: number of parcels |
| `--align-tasks` | `passive emo` | one or more of `passive`, `emo`, `recog` |
| `--align-modalities` | `audiovisual` | one or more of `audio`, `video`, `audiovisual` |

When `--align` is not `none`, the script exits with an error if `--task` is in `--align-tasks` and `--modality` is in `--align-modalities`. This stops the alignment from being learnt on the data being decoded.

# (IGNORE FOR NOW, NEED TO CLEAN UP) Example to run in Powershell/Terminal

```
$py = "C:\Users\marti\anaconda3\envs\gpu_new\python.exe"
$m  = "masks/visual_canlab2018.nii.gz"
$e8 = "anger","anxiety","disgust","happiness","interest","pride","relief","sadness"

& $py emotion_decoding.py select --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py plot --exclude-mask $m

$py = "C:\Users\marti\anaconda3\envs\gpu_new\python.exe"
$m  = "masks/visual_canlab2018.nii.gz"
$e8 = "anger","anxiety","disgust","happiness","interest","pride","relief","sadness"

# Screening percentiles ran with 1, 5, 10, 25, 50, 100
# Accuracy unfortunately decreases when screening percentile is upped

& $py emotion_decoding.py all --emotions anger happiness pride --n-perm 1000 --exclude-mask $m --screening-percentile 25
& $py emotion_decoding.py plot --exclude-mask $m --screening-percentile 25

& $py emotion_decoding.py all --vs-neutral --emotions $e8 --n-perm 1000 --exclude-mask $m --screening-percentile 25
& $py emotion_decoding.py plot --vs-neutral --exclude-mask $m --screening-percentile 25

& $py emotion_decoding.py rsa --emotions $e8 --exclude-mask $m


$py = "C:\Users\marti\anaconda3\envs\gpu_new\python.exe"
$m  = "masks/visual_canlab2018.nii.gz"
$e8 = "anger","anxiety","disgust","happiness","interest","pride","relief","sadness"

# Screening percentiles ran with 1, 5, 10, 25, 50, 75, 100
& $py emotion_decoding.py all --emotions anger happiness pride --n-jobs 12 --n-perm 1000 --exclude-mask $m --screening-percentile 5

& $py emotion_decoding.py all --emotions anger happiness pride --align procrustes --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --align ot --align-pieces 300 --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --align ridge --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --align ridge-global --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py plot --emotions anger happiness pride --align procrustes --exclude-mask $m

```

https://nilearn.github.io/dev/plotting/index.html

To plot images better, also to get tables with specific regions (see articles)
canlab2018 atlas for regions (see github)

https://canlab.github.io/_pages/canlab_help_3b_atlases_and_ROI_analysis/canlab_help_3b_atlases_and_ROI_analysis.html

https://neurostars.org/t/find-number-of-voxels-in-rois-python/5470/7

https://pycortex.github.io/auto_examples/utils/plot_roi_voxel_mask.html

Tribe article great reference for final report to explain why we need to know the differences
