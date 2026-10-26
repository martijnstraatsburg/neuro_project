# neuro_project
Research Project for Neuro Group

# Example to run in Powershell/Terminal

```
$py = "C:\Users\marti\anaconda3\envs\gpu_new\python.exe"
$m  = "masks/visual_canlab2018.nii.gz"

& $py emotion_decoding.py select --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --n-perm 2 --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py plot --exclude-mask $m
```
