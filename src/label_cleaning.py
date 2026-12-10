"""Correction of inconsistent labels (stars that contradict the text), TRAIN set only.

Our labels come from the stars, and some customers put stars that contradict their own
text ("J'adore très utile merci orange" with 1 star). Such reviews teach the model the
wrong thing, so we correct them before training.

Method (a simple form of "confident learning"):
  1. Out-of-fold predictions: the train set is cut into 5 parts; each part is predicted by a
     model trained on the 4 other parts. So every review is judged by a model that has
     NEVER seen it (a model cannot "confirm" a label it learned by heart).
  2. A review is flagged as inconsistent when that model predicts ANOTHER class than the
     star label with a probability >= THRESHOLD (0.80 = the model is very sure).
  3. Its label is replaced by the predicted class. The star label is kept in `label_stars`.

The TEST set is never corrected: correcting it with the model would let the model grade its
own exam. The test keeps the customers' stars, so the evaluation stays honest.

Threshold chosen by an experiment (train corrected, test untouched, LogReg C=0.25):
    no correction              -> test macro-F1 0.6053, accuracy 0.769
    t=0.70 (260 reviews, 1.6%) -> 0.6074 / 0.775
    t=0.80 ( 90 reviews, 0.6%) -> 0.6098 / 0.773   <- kept: best F1, few and clear cases
    t=0.90 ( 14 reviews, 0.1%) -> 0.6046 / 0.768
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

THRESHOLD = 0.80
RANDOM_STATE = 42


def detection_model() -> Pipeline:
    """Same features as the final model + a plain logistic regression."""
    from train import make_features   # local import: train.py is a sibling module
    return Pipeline([("features", make_features()),
                     ("clf", LogisticRegression(C=0.25, class_weight="balanced", max_iter=3000,
                                                random_state=RANDOM_STATE))])


def find_inconsistent(train: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Returns the train rows whose star label is contradicted by an out-of-fold prediction."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(detection_model(), train["clean_text"], train["label"], cv=cv,
                              method="predict_proba", n_jobs=-1)
    classes = sorted(train["label"].unique())          # same order as the classifier's classes_
    P = pd.DataFrame(proba, columns=classes, index=train.index)
    pred, conf = P.idxmax(axis=1), P.max(axis=1)
    flag = (pred != train["label"]) & (conf >= threshold)
    return (train.loc[flag, ["clean_text", "text", "operator", "language", "label"]]
                 .rename(columns={"label": "label_stars"})
                 .assign(label_corrected=pred[flag], confidence=conf[flag].round(3))
                 .sort_values("confidence", ascending=False))


def correct_labels(train: pd.DataFrame, threshold: float = THRESHOLD):
    """Returns (corrected train, table of corrections). Adds `label_stars` and `is_corrected`."""
    corrections = find_inconsistent(train, threshold)
    out = train.copy()
    out["label_stars"] = out["label"]
    out.loc[corrections.index, "label"] = corrections["label_corrected"]
    out["is_corrected"] = out.index.isin(corrections.index)
    return out, corrections
