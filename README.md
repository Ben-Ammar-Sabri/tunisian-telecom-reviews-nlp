# Analyse de sentiment des avis clients — Opérateurs télécom tunisiens

Mini-projet Machine Learning (Sujet 1 : Customer Review Analysis), méthodologie **CRISP-DM**.

Les avis des applications client d'**Ooredoo**, **Orange** et **Tunisie Telecom** sont collectés par
scraping (Google Play + App Store). Un modèle les classe en **Positif / Neutre / Négatif**, puis est déployé
dans une application web Streamlit.

## Résultats

| | |
|---|---|
| Avis collectés | 31 928 (Google Play 31 577 + App Store 351) |
| Langues | français, arabe, darija (lettres arabes ou latines), anglais, emojis : un seul modèle |
| Modèle retenu | TF-IDF (mots + morceaux de 2-5 caractères) + régression logistique |
| Préparation | dédoublonnage (19 795 textes uniques) + 90 étiquettes incohérentes corrigées dans le train |
| Bonnes réponses (test) | **78 %** des 3 959 avis de test |
| F1 macro (test) | **0,61** (meilleur hasard : 0,34) |
| F1 par classe (test) | Négatif 0,84, Positif 0,81, Neutre 0,18 |

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 ou plus. Les données collectées et les modèles entraînés sont fournis dans `data/` et `models/` :
il n'est **pas nécessaire** de relancer le scraping ni l'entraînement.

## Utilisation

**Lancer l'application web**
```bash
streamlit run app/app.py
```
Puis ouvrir http://localhost:8501. Lancer la commande depuis le dossier `ML_projet/` pour que le thème (`.streamlit/config.toml`) soit appliqué.

**Notebook principal** (les 6 étapes CRISP-DM, s'exécute en moins d'une minute)
```bash
jupyter notebook notebooks/projet_sentiment.ipynb
```
Dans la partie 4, `RETRAIN = True` relance la recherche d'hyperparamètres (environ 17 minutes).

**Refaire toute la chaîne depuis le début** (optionnel)
```bash
python src/scrape_playstore.py      # ~10 min, avis Google Play
python src/scrape_appstore.py       # avis App Store (flux RSS + BeautifulSoup)
python src/merge_sources.py         # -> data/raw/reviews.csv
python src/preprocess.py            # -> data/processed/{reviews_clean,train,test,label_corrections}.csv (~2 min)
python src/train.py                 # -> models/*.joblib, reports/model_comparison.csv (~20 min)
```

**Voir comment le modèle prédit** (chaque calcul, du texte au verdict) :
```bash
python src/demo_prediction.py "Application nulle, ma tekhdemch 😡"
```

**Documents** : `reports/guide_projet.pdf` explique tout le projet (étapes, scripts, entraînement, résultats) ;
`reports/presentation.pptx` / `.pdf` est la présentation. Pour les regénérer :
`python reports/build_guide.py` et `python reports/build_pptx.py`.
Le scraping récupère les avis les plus récents : relancé plus tard, il donnera des chiffres un peu différents.

## Structure

```
ML_projet/
├── app/app.py                  application web Streamlit « SentiTel » (2 onglets : un avis, un fichier)
├── data/
│   ├── raw/                    avis bruts scrapés (+ reviews.csv fusionné)
│   ├── processed/              avis nettoyés, train.csv, test.csv, label_corrections.csv
│   └── demo/                   avis_sans_etoiles.csv (démo de l'application)
├── models/                     modèles entraînés (sentiment_model.joblib = modèle retenu)
├── notebooks/
│   ├── projet_sentiment.ipynb  notebook principal (livrable)
│   └── build_notebook.py       génère le notebook à partir de son code source
├── reports/
│   ├── figures/                graphiques et captures de l'application
│   ├── model_comparison.csv    résultats de la validation croisée
│   ├── test_metrics.json       scores sur le jeu de test
│   ├── presentation.pptx/.pdf  la présentation (générée par build_pptx.py)
│   └── guide_projet.pdf        guide explicatif du projet (généré par build_guide.py)
├── src/
│   ├── scrape_playstore.py     scraping Google Play (google-play-scraper, fr/ar/en)
│   ├── scrape_appstore.py      scraping App Store (flux RSS XML lu avec BeautifulSoup)
│   ├── merge_sources.py        fusion des deux sources
│   ├── preprocess.py           étiquettes, détection de langue, nettoyage, dédoublonnage, découpage
│   ├── label_cleaning.py       correction des étiquettes incohérentes (train uniquement)
│   ├── train.py                TF-IDF + 3 classifieurs, recherche d'hyperparamètres
│   ├── predict.py              prédiction + explication (utilisé par l'application)
│   └── demo_prediction.py      démonstration pas à pas d'une prédiction (tous les calculs)
└── requirements.txt
```

## Choix méthodologiques

- **Étiquettes** : déduites des étoiles (4-5 ★ Positif, 3 ★ Neutre, 1-2 ★ Négatif).
- **Dédoublonnage** : 38 % des avis sont des textes répétés (« bien », « good », « 👍 »). On garde un exemplaire par
  texte (étiquette majoritaire), pour qu'un même texte ne soit pas à la fois dans le train et dans le test.
- **Étiquettes incohérentes** : certaines étoiles contredisent le texte (« J'adore très utile merci orange » avec 1 ★).
  Dans le **train uniquement**, un avis est corrigé quand un modèle qui ne l'a jamais vu (prédictions hors-pli,
  5 plis) prédit une autre classe avec une probabilité ≥ 80 % : 90 étiquettes corrigées (0,6 %), liste dans
  `data/processed/label_corrections.csv`. Le **test n'est pas corrigé**, pour que l'évaluation reste honnête.
- **Multilingue** : pas de traduction ; normalisation de l'arabe et des lettres répétées, puis TF-IDF sur des
  morceaux de caractères, robuste aux variantes d’orthographe de la darija.
- **Déséquilibre** : la classe Neutre ne fait que 5 % des textes. On utilise des poids de classe et le F1 macro.
- **Modèles** : les 3 de l'énoncé (régression logistique, Naive Bayes, Random Forest), réglés par validation
  croisée stratifiée à 5 plis sur le train ; le test n'est utilisé que pour l'évaluation finale.
- **Données personnelles** : les noms des auteurs des avis ne sont pas collectés.

## Limites

- La classe **Neutre** est mal reconnue (F1 0,18) : rare, ambiguë, et ses étiquettes sont bruitées
  (des textes clairement positifs notés 3 ★).
- Les étoiles ne reflètent pas toujours le texte. Elles sont corrigées dans le train, mais pas dans le test :
  une partie des « erreurs » mesurées sur le test sont en réalité des erreurs d'étiquette.
- Google Maps a été écarté comme source : il masque les avis aux navigateurs automatisés.
