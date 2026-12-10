"""Modeling: TF-IDF (words + character n-grams) + the 3 classifiers of the assignment.

Each classifier is tuned with a 5-fold stratified cross-validated grid search on the
TRAIN set only, optimising macro-F1 (the 3 classes count equally, Neutre is rare).
The test set is not touched here: it is reserved for the Evaluation step.

Usage:
    python src/train.py

Outputs:
    models/<name>.joblib            best pipeline of each classifier (vectorizer + model)
    models/sentiment_model.joblib   the selected model (best CV macro-F1), used by the app
    models/metadata.json            selected model name, params, scores
    reports/model_comparison.csv    CV results of the 3 classifiers
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42


def make_features() -> FeatureUnion:
    """Words capture meaning ("pas bien"), character n-grams capture spelling variants
    ("mezyana" / "mezyena", "nul" / "nulle") and work for every language at once."""
    words = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"\S+",        # text is already cleaned: split on spaces, keeps emojis and "sa7a"
        ngram_range=(1, 2),          # single words + pairs ("pas bien", "mise jour")
        min_df=2,
        sublinear_tf=True,
    )
    chars = TfidfVectorizer(
        analyzer="char_wb",          # character n-grams inside word boundaries
        ngram_range=(2, 5),
        min_df=3,
        sublinear_tf=True,
        max_features=150_000,
    )
    return FeatureUnion([("words", words), ("chars", chars)])


def make_searches() -> dict:
    """The 3 classifiers named in the assignment, each with a small hyper-parameter grid."""
    return {
        "logistic_regression": (
            LogisticRegression(class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE),
            {"clf__C": [0.1, 0.25, 0.5, 1, 3]},
        ),
        # ComplementNB = Naive Bayes variant designed for imbalanced text classes
        "naive_bayes": (
            ComplementNB(),
            {"clf__alpha": [0.03, 0.1, 0.3, 1.0]},
        ),
        "random_forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=RANDOM_STATE),
            # small grid: with ~80k training texts a full grid takes over an hour
            {"clf__min_samples_leaf": [3], "clf__max_features": ["log2"]},
        ),
    }


def load_split():
    train = pd.read_csv(DATA / "train.csv", keep_default_na=False)
    test = pd.read_csv(DATA / "test.csv", keep_default_na=False)
    return train, test


def train_all(train: pd.DataFrame, n_folds: int = 5, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Grid-search every classifier on the train set. Returns (comparison table, best pipelines)."""
    X, y = train["clean_text"], train["label"]
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    rows, best = [], {}
    for name, (clf, grid) in make_searches().items():
        pipe = Pipeline([("features", make_features()), ("clf", clf)])
        search = GridSearchCV(pipe, grid, scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                              refit="f1_macro", cv=cv, n_jobs=1 if name == "random_forest" else -1)
        t0 = time.time()
        search.fit(X, y)
        elapsed = time.time() - t0
        i = search.best_index_
        res = search.cv_results_
        rows.append({
            "model": name,
            "cv_f1_macro": res["mean_test_f1_macro"][i],
            "cv_f1_macro_std": res["std_test_f1_macro"][i],
            "cv_accuracy": res["mean_test_accuracy"][i],
            "best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()},
            "search_time_s": round(elapsed, 1),
        })
        best[name] = search.best_estimator_
        if verbose:
            r = rows[-1]
            print(f"{name:<20} CV F1-macro = {r['cv_f1_macro']:.3f} ± {r['cv_f1_macro_std']:.3f} | "
                  f"accuracy = {r['cv_accuracy']:.3f} | {r['best_params']} | {elapsed:.0f}s", flush=True)
    table = pd.DataFrame(rows).sort_values("cv_f1_macro", ascending=False).reset_index(drop=True)
    return table, best


def save(table: pd.DataFrame, best: dict) -> str:
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    for name, pipe in best.items():
        joblib.dump(pipe, MODELS / f"{name}.joblib", compress=9)   # the Random Forest is 258 MB uncompressed (GitHub limit: 100 MB)
    winner = table.iloc[0]
    joblib.dump(best[winner["model"]], MODELS / "sentiment_model.joblib", compress=9)
    meta = {
        "selected_model": winner["model"],
        "selection_criterion": "highest 5-fold CV macro-F1 on the train set",
        "cv_f1_macro": round(float(winner["cv_f1_macro"]), 4),
        "best_params": winner["best_params"],
        "labels": list(best[winner["model"]].classes_),
    }
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    table.to_csv(REPORTS / "model_comparison.csv", index=False)
    return winner["model"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    train, _ = load_split()
    print(f"Train set: {len(train)} texts\n")
    table, best = train_all(train)
    winner = save(table, best)
    print("\n", table.drop(columns="best_params").round(3).to_string(index=False))
    print(f"\nSelected model: {winner} -> models/sentiment_model.joblib")


if __name__ == "__main__":
    main()
