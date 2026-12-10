<div align="center">

# 📱 SentiTel

### Que pensent vraiment les clients d'Ooredoo, Orange et Tunisie Telecom ?

Analyse de sentiment de **32 537 avis** d'applications télécom tunisiennes, en **français, arabe, darija et anglais**.<br>
Scraping → nettoyage → modèle → application web, suivant la méthodologie **CRISP-DM**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app%20web-FF4B4B?logo=streamlit&logoColor=white)
![Données](https://img.shields.io/badge/donn%C3%A9es-scrap%C3%A9es%20%C2%B7%2032%20537%20avis-1B64BE)
![F1 macro](https://img.shields.io/badge/F1%20macro%20(test)-0.86-2EA44F)

</div>

<p align="center">
  <img src="reports/figures/app_1_avis.png" width="46%" alt="SentiTel : un client mécontent détecté">
  &nbsp;
  <img src="reports/figures/app_1b_mitige.png" width="46%" alt="SentiTel : un avis mitigé">
</p>

---

## 🎯 Le problème

Les trois opérateurs reçoivent des milliers de commentaires par semaine (Google Play, App Store, Facebook, e-mails). **Personne ne peut tous les lire.**
SentiTel lit à leur place et répond à trois questions :

1. Ce client est-il **satisfait** ou **mécontent** ?
2. Quel opérateur est le mieux perçu, et comment ça évolue ?
3. **Quels clients mécontents rappeler en priorité ?**

Le modèle apprend sur des avis **avec étoiles** (4-5 ★ = positif, 1-2 ★ = négatif), puis sait classer des textes **sans étoiles** : commentaires Facebook, e-mails, enquêtes.

## ✨ Ce que fait le projet

| | |
|---|---|
| 🕸️ **Scraping** | Google Play (`google-play-scraper`, 10 langues, 9 applications des 3 opérateurs) et App Store (flux RSS lu avec BeautifulSoup) |
| 🧹 **Nettoyage poussé** | Unicode, arabe normalisé, lettres répétées (« troppp »), emojis gardés, darija (« sa7a »), filtre anti-bruit, dédoublonnage, étiquettes incohérentes corrigées |
| 🌍 **Un seul modèle multilingue** | TF-IDF mots + morceaux de 2-5 caractères : robuste aux variantes d'orthographe de la darija, sans traduction |
| 🤖 **3 classifieurs comparés** | Régression logistique, Naive Bayes, Random Forest, réglés par validation croisée à 5 plis |
| 🟡 **Zone « mitigé »** | Quand le modèle hésite (confiance < 70 %), il le dit au lieu de forcer une réponse |
| 🖥️ **Application web** | Analyse d'un avis, ou d'un fichier CSV entier : satisfaction par opérateur, liste des clients à rappeler |

## 📊 Résultats

Évalués sur **3 862 avis jamais vus** pendant l'entraînement :

| Modèle | F1 macro | Accuracy |
|---|---|---|
| Hasard (meilleur des 3 tirages) | 0,50 | 0,50 |
| Naive Bayes | 0,837 | 0,840 |
| Random Forest | 0,845 | 0,848 |
| **Régression logistique (retenue)** | **0,864** | **0,865** |

- **Négatif : F1 0,88** · **Positif : F1 0,85**. C'est le cas d'usage principal : repérer les mécontents.
- **Zone « mitigé »** : au seuil de 70 %, 16 % des avis sont jugés mitigés et, quand le modèle tranche, il a raison dans **91,5 %** des cas.

<p align="center">
  <img src="reports/figures/10_test_vs_hasard.png" width="48%" alt="Modèles contre hasard">
  &nbsp;
  <img src="reports/figures/11_matrice_confusion.png" width="36%" alt="Matrice de confusion">
</p>

### ⚠️ Lire ces chiffres honnêtement

- Une première version classait en **3 classes** (positif / neutre / négatif) : F1 macro **0,61**. La classe Neutre (3 ★, 4 % des avis) est ambiguë et bruitée : son F1 était de 0,18. On l'a **écartée** pour passer en binaire.
  Le score monte parce que **le problème est plus simple**, pas parce que le modèle est meilleur : les deux chiffres ne se comparent pas.
- Les avis à 3 ★ tombent 1,7 fois plus souvent dans la zone « mitigé » que les autres (28 % contre 16 %), mais pas systématiquement : la zone « mitigé » est un signal d'hésitation, pas un détecteur d'avis neutres.
- La correction des étiquettes incohérentes (« J'adore, très utile » noté 1 ★) corrige 209 étiquettes du train, mais son effet sur le score est **négligeable** (+0,001). Le test n'est jamais corrigé, pour que l'évaluation reste honnête.
- Les étoiles ne reflètent pas toujours le texte : une partie des « erreurs » mesurées sont en réalité des **erreurs d'étiquette**.
- Le scraping a presque épuisé Google Play pour ces applications : ajouter des langues et des applications secondaires n'a apporté que ~2 % d'avis.

## 🔍 Ce que montrent les données

<p align="center">
  <img src="reports/figures/02_distribution_etoiles.png" width="32%" alt="Distribution des étoiles">
  <img src="reports/figures/03_sentiment_operateurs.png" width="32%" alt="Sentiment par opérateur">
  <img src="reports/figures/05_langues.png" width="32%" alt="Langues des avis">
</p>

- Distribution en **« J »** : presque tout est à 1 ★ ou 5 ★.
- Part d'avis négatifs : **Tunisie Telecom 46 %**, Orange 42 %, Ooredoo 38 %.
- **Plus d'un tiers des avis sont des textes répétés** (« bien » écrit plus d'un millier de fois). Sans dédoublonnage, le même texte serait dans le train **et** dans le test, et le score serait gonflé.
- Les avis sont **très courts** (médiane : 2 mots) et mélangent français (43 %), arabe (24 %), anglais, emojis et darija (arabe en lettres latines : « behi barcha »).

## 🚀 Essayer en 2 minutes

```bash
git clone https://github.com/Ben-Ammar-Sabri/tunisian-telecom-reviews-nlp.git
cd tunisian-telecom-reviews-nlp
pip install -r requirements.txt
streamlit run app/app.py
```

Puis ouvrir http://localhost:8501. Les données et les modèles entraînés sont dans le dépôt : **pas besoin de relancer le scraping ni l'entraînement**.

**Voir comment le modèle décide**, calcul par calcul, du texte au verdict :

```bash
python src/demo_prediction.py "Application nulle, ma tekhdemch 😡"
```

<details>
<summary><b>Refaire toute la chaîne depuis le début</b></summary>

```bash
python src/scrape_playstore.py --append   # ~25 min, avis Google Play (--append garde les anciens avis)
python src/scrape_appstore.py             # avis App Store (attention : réécrit le fichier)
python src/merge_sources.py               # -> data/raw/reviews.csv
python src/preprocess.py                  # nettoyage, dédoublonnage, découpage 80/20 -> data/processed/
python src/train.py                       # 3 classifieurs, validation croisée (~15 min)
python src/evaluate.py                    # scores sur le jeu de test, zone mitigé
jupyter notebook notebooks/projet_sentiment.ipynb   # les 6 étapes CRISP-DM
```
Relancé plus tard, le scraping ramène d'autres avis : les chiffres bougeront un peu.
</details>

## 🧭 Méthode (CRISP-DM)

```mermaid
flowchart LR
    A[Scraping<br/>Google Play + App Store] --> B[Nettoyage<br/>langues, emojis, darija]
    B --> C[Dédoublonnage<br/>19 306 textes uniques]
    C --> D[Split 80/20<br/>stratifié]
    D --> E[TF-IDF<br/>mots + caractères]
    E --> F[3 classifieurs<br/>validation croisée]
    F --> G[Évaluation<br/>sur le test]
    G --> H[App Streamlit<br/>+ zone mitigé]
```

| Étape | Ce qu'on a fait | Où |
|---|---|---|
| 1. Business | Classer un avis en positif / négatif ; critère : F1 macro | notebook §1 |
| 2. Data | 32 537 avis collectés, exploration (langues, opérateurs, dates, doublons) | `src/scrape_*.py`, notebook §2 |
| 3. Préparation | Nettoyage, filtre qualité, dédoublonnage, split, correction des étiquettes (train seul) | `src/preprocess.py`, `src/label_cleaning.py` |
| 4. Modélisation | TF-IDF + 3 classifieurs, recherche d'hyperparamètres | `src/train.py` |
| 5. Évaluation | Test jamais vu, comparaison au hasard, analyse des erreurs et de la zone mitigé | `src/evaluate.py`, notebook §5 |
| 6. Déploiement | Application web SentiTel | `app/app.py`, `src/predict.py` |

<p align="center">
  <img src="reports/figures/app_2_fichier.png" width="55%" alt="Analyse d'un fichier d'avis">
</p>

## 🗂️ Structure

```
├── app/app.py                  application web Streamlit (un avis, ou un fichier CSV)
├── data/
│   ├── raw/                    avis scrapés (reviews.csv = fusion des sources)
│   ├── processed/              train.csv, test.csv, label_corrections.csv, neutral_reviews.csv
│   └── demo/                   avis_sans_etoiles.csv (démo de l'application)
├── models/                     modèles entraînés (sentiment_model.joblib = modèle retenu)
├── notebooks/                  projet_sentiment.ipynb (+ build_notebook.py qui le génère)
├── reports/                    figures/, model_comparison.csv, test_metrics.json
├── src/
│   ├── scrape_playstore.py     scraping Google Play (10 langues, 9 applications)
│   ├── scrape_appstore.py      scraping App Store (flux RSS + BeautifulSoup)
│   ├── merge_sources.py        fusion des sources
│   ├── preprocess.py           nettoyage, langue, dédoublonnage, découpage
│   ├── label_cleaning.py       correction des étiquettes incohérentes (train seul)
│   ├── train.py                TF-IDF + classifieurs + recherche d'hyperparamètres
│   ├── evaluate.py             évaluation sur le test, zone mitigé
│   ├── predict.py              prédiction (utilisée par l'application)
│   └── demo_prediction.py      démonstration pas à pas d'une prédiction
└── requirements.txt
```

## ⚖️ Données et éthique

- Les avis sont des textes **publics** de Google Play et de l'App Store, collectés dans un but pédagogique.
- Les **noms et photos des auteurs ne sont pas collectés**. Les e-mails et @pseudos présents dans les textes sont supprimés au nettoyage.
- Google Maps a été écarté comme source : il masque les avis aux navigateurs automatisés, et contourner cette protection n'est pas acceptable.

## 🔭 Pistes d'amélioration

- Ré-étiqueter à la main un échantillon d'avis ambigus pour mesurer la vraie performance sur le « mitigé ».
- Ajouter d'autres sources (commentaires Facebook, avis de forums) avec leur accord d'utilisation.
- Tester un modèle de langue multilingue (BERT, avec un GPU), à comparer au TF-IDF.
