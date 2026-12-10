"""Prediction helpers shared by the Streamlit app and the notebook.

    from predict import load_model, predict, explain
    model = load_model()
    predict(model, ["application nulle", "mezyena barcha"])
    explain(model, "application nulle")
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import preprocess as pp

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"

# The model is binary (Négatif / Positif). When it is not sure (best probability below this
# threshold) the review is shown as "Mitigé" instead of being forced into a class.
# This replaces the old trained "Neutre" class (4% of the data, F1 0.18).
MITIGE_THRESHOLD = 0.70


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def predict(model, texts, threshold: float = MITIGE_THRESHOLD) -> pd.DataFrame:
    """Predict the sentiment of raw texts. Returns one row per text with the verdict
    (Positif / Négatif, or Mitigé if the model is not sure), the probability of the best
    class, the probability of each class and the detected language."""
    texts = pd.Series(list(texts), dtype="object").fillna("").astype(str)
    clean = texts.apply(pp.clean_text)
    proba = model.predict_proba(clean)
    classes = list(model.classes_)
    out = pd.DataFrame(proba, columns=[f"p_{c}" for c in classes])
    verdict = np.array(classes)[proba.argmax(axis=1)].astype(object)
    verdict[proba.max(axis=1) < threshold] = "Mitigé"
    out.insert(0, "sentiment", verdict)
    out.insert(1, "confiance", proba.max(axis=1))
    out.insert(2, "langue", texts.apply(pp.detect_language).values)
    empty = (clean.str.len() == 0).values
    out.loc[empty, "sentiment"] = "Vide"
    out.loc[empty, ["confiance"] + [f"p_{c}" for c in classes]] = np.nan
    return out


def class_weights(clf):
    """Weights and bias of each class, shape (n_classes, n_features) and (n_classes,).

    With 2 classes scikit-learn stores ONE row (the weights of the positive class). We rebuild one
    row per class, [-w/2, +w/2]: the difference of the two scores is exactly w.x + b, so the
    probabilities (softmax) are unchanged."""
    if clf.coef_.shape[0] == 1:
        w, b = clf.coef_[0], clf.intercept_[0]
        return np.vstack([-w / 2, w / 2]), np.array([-b / 2, b / 2])
    return clf.coef_, clf.intercept_


def class_scores(clf, x) -> np.ndarray:
    """Score of each class for the rows of x (softmax of these scores = predict_proba)."""
    W, b = class_weights(clf)
    return np.asarray(x @ W.T) + b


def _feature_names(model) -> tuple[np.ndarray, int]:
    union = model.named_steps["features"]
    words = union.transformer_list[0][1].get_feature_names_out()
    chars = union.transformer_list[1][1].get_feature_names_out()
    return np.concatenate([words, chars]), len(words)


def explain(model, text: str, top_n: int = 6) -> pd.DataFrame:
    """Terms of `text` that pushed the prediction towards the predicted class.

    contribution = tf-idf value x (class weight - mean weight over the 3 classes).
    Whole words / word pairs are listed first (readable); character pieces are used
    only when the text has too few known words (e.g. unseen spellings)."""
    clean = pp.clean_text(text)
    if not clean:
        return pd.DataFrame(columns=["terme", "type", "contribution"])
    clf = model.named_steps["clf"]
    x = model.named_steps["features"].transform([clean]).tocsr()
    k = int(np.argmax(clf.predict_proba(x)[0]))
    W, _ = class_weights(clf)
    weights = W[k] - W.mean(axis=0)
    names, n_words = _feature_names(model)
    idx = x.indices
    contrib = x.data * weights[idx]
    df = pd.DataFrame({"terme": names[idx], "index": idx, "contribution": contrib})
    df["type"] = np.where(df["index"] < n_words, "mot", "morceau")
    df = df[df["contribution"] > 0].sort_values("contribution", ascending=False)
    words = df[df["type"] == "mot"].head(top_n)
    if len(words) < 3:
        pieces = df[df["type"] == "morceau"].copy()
        pieces["terme"] = pieces["terme"].str.strip()
        pieces = pieces[pieces["terme"].str.len() >= 3].drop_duplicates("terme")
        words = pd.concat([words, pieces.head(top_n - len(words))])
    return words[["terme", "type", "contribution"]].reset_index(drop=True)
