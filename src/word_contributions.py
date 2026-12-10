"""Split a class score of the model into one contribution per word of the review.

The score of a class is  bias + sum(tf-idf value x weight)  over ~200 columns (words, word pairs,
character pieces). Each column comes from the words of the review:
  - a word column belongs to its word;
  - a word-pair column is shared half / half between its two words;
  - a character piece (built inside one word) is shared between the words that contain it.
So the contributions of the words add up exactly to  score - bias.  Used by the slide
"Exemple : comment le modèle décide" (reports/build_pptx.py).
"""
from collections import Counter

import numpy as np

import preprocess as pp
from predict import class_scores, class_weights


def word_contributions(model, text: str, cls: str):
    """Returns (clean text, [(word, contribution)], bias, score, probabilities dict, n non-zero columns)."""
    features, clf = model.named_steps["features"], model.named_steps["clf"]
    words_v, chars_v = features.transformer_list[0][1], features.transformer_list[1][1]
    n_words = len(words_v.vocabulary_)
    k = list(clf.classes_).index(cls)
    clean = pp.clean_text(text)
    x = features.transform([clean]).tocsr()
    W, B = class_weights(clf)
    contrib = dict(zip(x.indices, x.data * W[k, x.indices]))
    toks = clean.split()
    share = np.zeros(len(toks))
    # word and word-pair columns
    inv_words = {v: t for t, v in words_v.vocabulary_.items()}
    for j, c in contrib.items():
        if j >= n_words:
            continue
        term = inv_words[j].split()
        owners = [i for i in range(len(toks) - len(term) + 1) if toks[i:i + len(term)] == term]
        for i in owners:
            for o in range(len(term)):
                share[i + o] += c / len(owners) / len(term)
    # character-piece columns
    an = chars_v.build_analyzer()
    grams = [Counter(an(t)) for t in toks]
    for j, c in contrib.items():
        if j < n_words:
            continue
        g = _char_names(chars_v)[j - n_words]
        counts = np.array([gr.get(g, 0) for gr in grams], dtype=float)
        if counts.sum():
            share += c * counts / counts.sum()
    proba = dict(zip(clf.classes_, model.predict_proba([clean])[0]))
    score = class_scores(clf, x)[0][k]
    assert abs(share.sum() + B[k] - score) < 1e-6, "contributions do not add up"
    return clean, list(zip(toks, share)), B[k], score, proba, x.nnz


_CACHE = {}


def _char_names(chars_v):
    key = id(chars_v)
    if key not in _CACHE:
        _CACHE[key] = chars_v.get_feature_names_out()
    return _CACHE[key]
