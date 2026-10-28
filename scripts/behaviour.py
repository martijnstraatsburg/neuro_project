"""Behavioural data: what participant answered in scanner.

During recognition task participant chose, after each stimulus,
which of nine emotions they had perceived. These answers (in
1N_behavioral/sub_<id>/sub-<id>_ses-<nn>.csv, one PsychoPy CSV per
session) are compared with decoder in `behaviour` stage: if
participant often mixes up e.g. pride and happiness, their brain patterns
for those emotions may be less distinct, and decoder may mix them up
too.

    load_behaviour()      one row per trial: subject, session, true
                          emotion, chosen emotion, correct.
    behaviour_summary()   accuracy, confusion matrix and per-emotion
                          TP/FN/FP/TN of one subject for set of emotions.

Relevant CSV columns: StimType (Audio / Video / Bimodal), task_order
(task's .xlsx file), emotion_category (true emotion), box.name
(Swedish label of box that was clicked) and accuracy (Correct /
Incorrect).
"""

import pandas as pd

from .config import ALL_EMOTIONS, ROOT

BEHAV_DIR = ROOT / "1N_behavioral"
# box.name holds Swedish label of box participant clicked
SWEDISH_TO_ENGLISH = {
    "ilska": "anger", "angslan": "anxiety", "avsmak": "disgust",
    "gladje": "happiness", "intresse": "interest", "neutral": "neutral",
    "stolthet": "pride", "lattnad": "relief", "sorg": "sadness",
    "No Response": "no response",
}
# modality name in beta files -> StimType in CSVs
BEHAV_STIM = {"audio": "Audio", "video": "Video", "audiovisual": "Bimodal"}


def load_behaviour(task="recog", modality="audiovisual"):
    """One row per trial: subject, session, true emotion, chosen emotion,
    correct.

    Each trial appears twice in CSVs (second row empty), so rows
    without an accuracy are dropped. Sessions are renamed ses-05 -> Ses05
    to match betas.
    """
    rows = []
    for f in sorted(BEHAV_DIR.glob("sub_*/sub-*_ses-*.csv")):
        sub_id, ses_id = f.stem.split("_")  # sub-003, ses-05
        d = pd.read_csv(f)
        d = d[(d.StimType == BEHAV_STIM[modality])
              & (d.task_order == f"{task}.xlsx")
              & d.accuracy.notna()]
        rows.append(pd.DataFrame({
            "subject": "Sub" + sub_id.split("-")[1],
            "session": "Ses" + ses_id.split("-")[1],
            "emotion": d.emotion_category.to_numpy(),
            "chosen": d["box.name"].map(SWEDISH_TO_ENGLISH).to_numpy(),
            "correct": (d.accuracy == "Correct").to_numpy(),
        }))
    beh = pd.concat(rows, ignore_index=True)
    # box names missing from SWEDISH_TO_ENGLISH map to NaN
    unknown = beh.chosen.isna().sum()
    if unknown:
        print(f"Warning: {unknown} trials with an unknown box.name were "
              "dropped")
    return beh.dropna(subset=["chosen"])


def behaviour_summary(beh, subject, emotions):
    """How subject recognised given emotions.

    - confusion: rows = true emotion (only chosen ones), columns = all
      9 answers + 'no response', as counts.
    - within_set: same restricted to chosen emotions, with every
      other answer pooled into 'other' (so it can sit next to
      decoder's matrix).
    - per_emotion: one-vs-rest counts among trials of chosen emotions.
      TP = trials of e answered e, FN = trials of e answered something
      else, FP = trials of another chosen emotion answered e,
      TN = trials of another chosen emotion not answered e.
    """
    b = beh[(beh.subject == subject) & beh.emotion.isin(emotions)]
    answers = ALL_EMOTIONS + ["no response"]
    full = (pd.crosstab(b.emotion, b.chosen)
            .reindex(index=emotions, columns=answers, fill_value=0))
    pooled = full[emotions].assign(
        other=full.drop(columns=emotions).sum(axis=1))

    per_emotion = {}
    for e in emotions:
        is_e, said_e = b.emotion == e, b.chosen == e
        tp, fn = int((is_e & said_e).sum()), int((is_e & ~said_e).sum())
        fp, tn = int((~is_e & said_e).sum()), int((~is_e & ~said_e).sum())
        # most frequent wrong answer for this emotion
        wrong = full.loc[e].drop(e)
        per_emotion[e] = {
            "n_trials": tp + fn, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            # how often e is recognised
            "recall": round(tp / max(tp + fn, 1), 3),
            # how often an 'e' answer is right
            "precision": round(tp / max(tp + fp, 1), 3),
            "specificity": round(tn / max(tn + fp, 1), 3),
            "most_confused_with": (wrong.idxmax() if wrong.max() > 0
                                   else None),
            "n_most_confused": int(wrong.max()),
        }
    all_trials = beh[beh.subject == subject]
    per_session = (b.assign(hit=b.emotion == b.chosen)
                   .groupby("session").hit.mean().round(3).to_dict())
    return {
        # accuracy among chosen emotions only
        "accuracy": round(float((b.emotion == b.chosen).mean()), 3),
        "accuracy_all_emotions": round(float(all_trials.correct.mean()),
                                       3),
        "per_emotion": per_emotion,
        "confusion": full.to_numpy().tolist(),
        "confusion_answers": answers,
        "within_set": pooled.to_numpy().tolist(),
        "per_session_acc": per_session,
    }
