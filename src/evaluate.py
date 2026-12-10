"""Evaluation of the binary models (Négatif / Positif) on the untouched test set.

Writes reports/test_metrics.json and reports/figures/11_matrice_confusion.png.
Also measures the "Mitigé" zone: reviews where the best probability is below a threshold.
The threshold (0.70) is fixed in advance, the table below only shows its effect (it is not tuned on the test).

Usage:  python src/evaluate.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score
from sklearn.dummy import DummyClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from predict import MITIGE_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    train = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
    neutral = pd.read_csv(DATA / "neutral_reviews.csv", keep_default_na=False)
    X, y = test["clean_text"], test["label"]
    out = {"n_test": len(test), "models": {}}

    for name in ["logistic_regression", "naive_bayes", "random_forest"]:
        pipe = joblib.load(MODELS / f"{name}.joblib")
        pred = pipe.predict(X)
        out["models"][name] = {"f1_macro": round(f1_score(y, pred, average="macro"), 4),
                               "accuracy": round(accuracy_score(y, pred), 4)}
        print(name, out["models"][name])

    for strategy in ["stratified", "most_frequent"]:
        d = DummyClassifier(strategy=strategy, random_state=42).fit(train["clean_text"], train["label"])
        out[f"baseline_{strategy}"] = round(f1_score(y, d.predict(X), average="macro"), 4)

    model = joblib.load(MODELS / "sentiment_model.joblib")
    classes = list(model.classes_)
    proba = model.predict_proba(X)
    pred = np.array(classes)[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    out["selected"] = {
        "f1_macro": round(f1_score(y, pred, average="macro"), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "f1_per_class": {c: round(f, 4) for c, f in zip(classes, f1_score(y, pred, average=None, labels=classes))},
    }
    cm = confusion_matrix(y, pred, labels=classes)
    out["confusion_matrix"] = {"labels": classes, "matrix": cm.tolist()}

    # effect of the "Mitigé" threshold on the test set, and on the 3-star reviews set aside
    nproba = model.predict_proba(neutral["clean_text"]).max(axis=1)
    rows = []
    for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
        keep = conf >= t
        rows.append({"threshold": t, "mitige_test": round(1 - keep.mean(), 3),
                     "accuracy_when_sure": round(accuracy_score(y[keep], pred[keep]), 4),
                     "mitige_among_3_stars": round(float((nproba < t).mean()), 3)})
    out["mitige_threshold_table"] = rows
    print(pd.DataFrame(rows).to_string(index=False))
    out["mitige_threshold_used"] = MITIGE_THRESHOLD

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Matrice de confusion (test)")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "11_matrice_confusion.png", dpi=150)

    (REPORTS / "test_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("selected:", out["selected"])


if __name__ == "__main__":
    main()
