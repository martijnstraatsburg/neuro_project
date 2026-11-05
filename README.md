# neuro_project
Research Project for Neuro Group

# Example to run in Powershell/Terminal

```
$py = "C:\Users\marti\anaconda3\envs\gpu_new\python.exe"
$m  = "masks/visual_canlab2018.nii.gz"

& $py emotion_decoding.py select --exclude-mask $m

& $py emotion_decoding.py all --emotions anger happiness pride --n-perm 1000 --exclude-mask $m

& $py emotion_decoding.py plot --exclude-mask $m

$py = "C:\Users\marti\anaconda3\envs\gpu_new\python.exe"
$m  = "masks/visual_canlab2018.nii.gz"
$e8 = "anger","anxiety","disgust","happiness","interest","pride","relief","sadness"

# Screening percentiles ran with 1, 5, 10, 25, 50, 100
# Accuracy unfortunately decreases when screening percentile is upped

& $py emotion_decoding.py all --emotions anger happiness pride --n-perm 1000 --exclude-mask $m --screening-percentile 5
& $py emotion_decoding.py plot --exclude-mask $m --screening-percentile 5

& $py emotion_decoding.py all --vs-neutral --emotions $e8 --n-perm 1000 --exclude-mask $m
& $py emotion_decoding.py plot --vs-neutral --exclude-mask $m

& $py emotion_decoding.py rsa --emotions $e8 --exclude-mask $m

```
