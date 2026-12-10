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


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def predict(model, texts) -> pd.DataFrame:
    """Predict the sentiment of raw texts. Returns one row per text with the predicted
    label, its probability, the probability of each class and the detected language."""
    texts = pd.Series(list(texts), dtype="object").fillna("").astype(str)
    clean = texts.apply(pp.clean_text)
    proba = model.predict_proba(clean)
    classes = list(model.classes_)
    out = pd.DataFrame(proba, columns=[f"p_{c}" for c in classes])
    out.insert(0, "sentiment", np.array(classes)[proba.argmax(axis=1)])
    out.insert(1, "confiance", proba.max(axis=1))
    out.insert(2, "langue", texts.apply(pp.detect_language).values)
    empty = (clean.str.len() == 0).values
    out.loc[empty, "sentiment"] = "Vide"
    out.loc[empty, ["confiance"] + [f"p_{c}" for c in classes]] = np.nan
    return out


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
    weights = clf.coef_[k] - clf.coef_.mean(axis=0)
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
