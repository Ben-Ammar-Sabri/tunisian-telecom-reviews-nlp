"""Experiment behind the label-correction threshold (binary problem).

For each threshold: correct the TRAIN labels, train the same LogReg (C=0.25), score the untouched TEST.
Prints a markdown table used in the notebook.

Usage: python src/threshold_experiment.py
"""
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from label_cleaning import detection_model, find_inconsistent
from preprocess import split  # noqa: F401  (same split as the pipeline: we read the saved files)
from train import DATA


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    train = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
    train["label"] = train["label_stars"]          # start again from the customers' stars
    rows = []
    for t in [None, 0.7, 0.8, 0.9]:
        y = train["label"].copy()
        n = 0
        if t is not None:
            c = find_inconsistent(train, t)
            y.loc[c.index] = c["label_corrected"]
            n = len(c)
        m = detection_model().fit(train["clean_text"], y)
        p = m.predict(test["clean_text"])
        rows.append({"seuil": "aucune" if t is None else t, "corriges": n,
                     "f1_macro": round(f1_score(test["label"], p, average="macro"), 4),
                     "accuracy": round(accuracy_score(test["label"], p), 4)})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
