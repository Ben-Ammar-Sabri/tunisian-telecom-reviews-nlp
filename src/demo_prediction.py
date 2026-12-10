"""Démonstration pas à pas : comment le modèle prédit le sentiment d'un avis.

Affiche chaque calcul fait par le modèle retenu (TF-IDF + régression logistique) :
nettoyage, découpage en mots et morceaux, vecteur de 62 001 colonnes, score de chaque
classe (somme valeur x poids), puis probabilités (softmax) et verdict.

Usage (depuis le dossier ML_projet/) :
    python src/demo_prediction.py "Application nulle, ma tekhdemch 😡"
    python src/demo_prediction.py            # exemple par défaut
"""
import math
import sys

import numpy as np

import preprocess as pp
from predict import class_scores, class_weights, load_model

sys.stdout.reconfigure(encoding="utf-8")
DEFAULT = "Application nulle, ma tekhdemch ki nheb nchargi 😡"
VERDICT = {"Positif": "Client satisfait", "Négatif": "Client mécontent"}


def title(n, t):
    print(f"\n{'─' * 70}\nÉTAPE {n} · {t}\n{'─' * 70}")


def show(term):
    """Character pieces include the spaces around a word: show them as '_'."""
    return term.replace(" ", "_")


def main(text: str):
    model = load_model()
    features, clf = model.named_steps["features"], model.named_steps["clf"]
    words_v, chars_v = features.transformer_list[0][1], features.transformer_list[1][1]
    n_words = len(words_v.vocabulary_)
    names = np.concatenate([words_v.get_feature_names_out(), chars_v.get_feature_names_out()])
    classes = list(clf.classes_)

    title(1, "L'avis du client")
    print(f"  « {text} »")

    title(2, "Nettoyage (le même qu'à l'entraînement)")
    clean = pp.clean_text(text)
    print(f"  « {clean} »")
    if not clean:
        print("  Avis vide après nettoyage : pas de prédiction.")
        return

    title(3, "Découpage en mots : le modèle les connaît-il ?")
    print("  (IDF = rareté du mot dans les avis d'entraînement : plus il est grand, plus le mot compte)")
    for w in clean.split():
        idx = words_v.vocabulary_.get(w)
        info = f"connu, IDF = {words_v.idf_[idx]:.2f}" if idx is not None else "JAMAIS VU → représenté par ses morceaux de lettres"
        print(f"   {w:<18} {info}")

    title(4, "Transformation en nombres (TF-IDF)")
    x = features.transform([clean]).tocsr()
    idx, val = x.indices, x.data
    print(f"  L'avis devient une ligne de {x.shape[1]:,} colonnes.".replace(",", " "))
    print(f"  Seules {len(idx)} colonnes ne valent pas 0 : {(idx < n_words).sum()} mots / paires de mots "
          f"et {(idx >= n_words).sum()} morceaux de 2 à 5 lettres.")
    top = np.argsort(-val)[:6]
    print("  Exemples de colonnes non nulles :", ", ".join(f"{show(names[idx[i]])!r} = {val[i]:.2f}" for i in top))

    title(5, "Score de chaque classe = biais + Σ (valeur TF-IDF × poids appris)")
    scores = class_scores(clf, x)[0]
    W, B = class_weights(clf)
    for k, c in enumerate(classes):
        contrib = val * W[k, idx]
        order = np.argsort(-np.abs(contrib))[:4]
        print(f"\n  {c}")
        for i in order:
            kind = "mot" if idx[i] < n_words else "morceau"
            print(f"     {show(names[idx[i]])!r:<20} ({kind:<7}) {val[i]:.2f} × {W[k, idx[i]]:+.2f} = {contrib[i]:+.2f}")
        rest = contrib.sum() - contrib[order].sum()
        print(f"     … les {len(idx) - len(order)} autres colonnes      = {rest:+.2f}")
        print(f"     biais                         = {B[k]:+.2f}")
        print(f"     SCORE {c:<8}                = {scores[k]:+.2f}")

    title(6, "Des scores aux probabilités (softmax)")
    print("  probabilité = e^score / somme des e^score")
    exps = [math.exp(s) for s in scores]
    total = sum(exps)
    for c, s, e in zip(classes, scores, exps):
        print(f"   {c:<8} e^({s:+.2f}) = {e:7.3f}  →  {e:.3f} / {total:.3f} = {e / total:6.1%}")
    proba = model.predict_proba([clean])[0]
    assert np.allclose(proba, np.array(exps) / total), "softmax mismatch"

    title(7, "Verdict")
    best = classes[int(np.argmax(proba))]
    print(f"  {VERDICT[best]} ({best}), confiance {proba.max():.0%}")
    print("  → c'est exactement ce qu'affiche l'application SentiTel.\n")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or DEFAULT)
