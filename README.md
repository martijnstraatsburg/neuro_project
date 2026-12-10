# neuro_project
Research Project for Neuro Group

## CLI reference (`emotion_decoding.py`)

Run `python emotion_decoding.py -h` for the full help text with usage examples.

### Positional argument (required)

| Argument | Options |
|---|---|
| `stage` | `select`, `within`, `cross`, `rsa`, `all`, `plot`, `make-mask`, `behaviour`, `regions` |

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

### `regions` only

Tables of AAL3 regions behind Haufe weight maps (run `plot` first, same flags). Writes `results/region_tables/<figure folder>/` with `clusters.csv`, `regions.csv` and one LaTeX table per map. See `scripts/region_table.py` for method.

| Flag | Default | Options |
|---|---|---|
| `--table-percentile` | `5` | float: threshold maps at top percent of \|value\| (5 = same as weight-map figures) |
| `--min-cluster` | `20` | int: smallest cluster kept (voxels) |
| `--n-boot` | `0` | int: bootstrap resamples of sessions for bootstrap-ratio (BSR) maps (0 skips them, 1000 for final runs); uses `--n-jobs` |
| `--bsr-threshold` | `3` | float: BSR tables keep voxels with \|BSR\| >= value (3 ~ p < .003 per voxel, uncorrected) |

With `--n-boot N`, `bsr_<subject>_<label>.nii.gz` maps are saved next to the weight maps and tables go to `results/region_tables/<figure folder>_bsr/`. Once BSR maps exist, running `regions` without `--n-boot` remakes both tables (for example with a different `--bsr-threshold`) without bootstrapping again.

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
