<div align="center">

<img src="app/logo.png" width="96" alt="Logo VoxTel">

# VoxTel

### La voix des clients télécom : satisfaits ou mécontents ? Ooredoo, Orange, Tunisie Telecom

Analyse de sentiment d'avis clients en **français, arabe, darija et anglais**.<br>
Scraping → nettoyage → modèle → site web en thème nuit, suivant la méthodologie **CRISP-DM**.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LogReg-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-site%20web-FF4B4B?logo=streamlit&logoColor=white)
![Données](https://img.shields.io/badge/avis%20tunisiens-32%20537-8B5CF6)
![F1 macro](https://img.shields.io/badge/F1%20macro%20(test%20tunisien)-0.88-2EA44F)

</div>

<p align="center">
  <img src="reports/figures/app_1_avis.png" width="48%" alt="VoxTel : un client mécontent détecté, avec les mots qui ont décidé">
  &nbsp;
  <img src="reports/figures/app_1b_mitige.png" width="48%" alt="VoxTel : un avis mitigé, le modèle hésite">
</p>

---

## 🎯 Le problème

Les trois opérateurs reçoivent des milliers de commentaires par semaine (Google Play, App Store, Facebook, e-mails). **Personne ne peut tous les lire.**
VoxTel lit à leur place et répond à trois questions :

1. Ce client est-il **satisfait** ou **mécontent** ?
2. Quel opérateur est le mieux perçu, et comment ça évolue dans le temps ?
3. **Quels clients mécontents rappeler en priorité ?**

Le modèle apprend sur des avis **avec étoiles** (4-5 ★ = positif, 1-2 ★ = négatif), puis sait classer des textes **sans étoiles** : commentaires Facebook, e-mails, enquêtes.

## ✨ Le site VoxTel

Un site web (Streamlit) en **thème nuit bleu, noir et violet**, avec animations, trois onglets :

| Onglet | Ce qu'on y trouve |
|---|---|
| **Analyser un avis** | Verdict animé (client mécontent / satisfait / **mitigé**), curseur « où se situe cet avis ? », probabilité de chaque sentiment, **les mots qui ont fait pencher la balance** (en rose ou en bleu), et l'**action conseillée** (« à rappeler en priorité »…) |
| **Analyser un fichier d'avis** | Import d'un CSV sans étoiles : compteurs animés, répartition par opérateur, **courbe d'évolution des clients mécontents** dans le temps, **de quoi se plaignent les clients** (mots les plus fréquents), liste des clients à rappeler en priorité, export CSV |
| **Performance du modèle** | Courbes claires et honnêtes : **fiabilité selon la confiance**, **courbe ROC**, matrice de confusion, fiabilité par langue |

<p align="center">
  <img src="reports/figures/app_2_fichier.png" width="48%" alt="Onglet Analyser un fichier d'avis : compteurs, courbe d'évolution, mots les plus fréquents">
  &nbsp;
  <img src="reports/figures/app_3_performance.png" width="48%" alt="Onglet Performance : courbe de fiabilité, courbe ROC, matrice de confusion">
</p>

## 🧱 Ce que fait le projet

| | |
|---|---|
| 🕸️ **Scraping** | Google Play (`google-play-scraper`, 10 langues, 9 applications des opérateurs tunisiens) et App Store (flux RSS lu avec BeautifulSoup) : **32 537 avis tunisiens** |
| 🌍 **Plus de données d'entraînement** | Avis des applications des mêmes opérateurs (ou d'opérateurs voisins) au Maroc, en Algérie, en Côte d'Ivoire, au Sénégal, au Mali, en Guinée, en Jordanie : **+64 282 textes**, utilisés pour **l'entraînement uniquement** |
| 🧹 **Nettoyage poussé** | Unicode, arabe normalisé, lettres répétées (« troppp »), emojis gardés, darija (« sa7a »), filtre anti-bruit, e-mails supprimés, dédoublonnage |
| 🤖 **Un modèle multilingue** | TF-IDF mots + morceaux de 2-5 caractères (robuste aux variantes d'orthographe de la darija, sans traduction) ; 3 classifieurs comparés par validation croisée |
| 🟡 **Zone « mitigé »** | Quand la confiance est sous 70 %, le modèle le dit au lieu de forcer une réponse |

## 📊 Résultats

Évalués sur **3 862 avis tunisiens jamais vus** pendant l'entraînement :

| Modèle | F1 macro | Accuracy |
|---|---|---|
| Hasard (meilleur des tirages) | 0,50 | 0,50 |
| Random Forest | 0,763 | 0,763 |
| Naive Bayes | 0,861 | 0,864 |
| **Régression logistique (retenue)** | **0,876** | **0,877** |

- **Négatif : F1 0,89** · **Positif : F1 0,86** · **AUC 0,943**. C'est le cas d'usage principal : repérer les mécontents.
- **Zone « mitigé »** : au seuil de 70 %, 20 % des avis sont jugés mitigés ; quand le modèle tranche, il a raison dans **93,6 %** des cas.
- La **matrice de confusion** est équilibrée : 1 897 négatifs et 1 490 positifs bien classés, 259 et 216 erreurs.

### ⚠️ Lire ces chiffres honnêtement

- **Plus de données = gain modeste.** Entraîné sur les avis tunisiens seuls, le même modèle fait F1 0,864 ; avec les autres marchés, 0,876 (+1,2 point). Ce choix a été fait en regardant le test, sur trois variantes seulement. Les avis d'autres pays ne sont **pas** tunisiens : c'est pourquoi le **test reste 100 % tunisien**, et qu'on a vérifié qu'aucun texte du test n'est dans l'entraînement.
- **Le Random Forest est faible ici** (0,763) : sa grille a été réduite à un seul réglage pour que l'entraînement reste raisonnable avec ~80 000 textes.
- Une première version classait en **3 classes** (positif / neutre / négatif) : F1 macro **0,61**. La classe Neutre (3 ★, 4 % des avis) est ambiguë et bruitée : son F1 était de 0,18. On l'a **écartée** pour passer en binaire. Le score monte parce que **le problème est plus simple**, pas parce que le modèle est meilleur : les deux chiffres ne se comparent pas.
- Les avis à 3 ★ tombent 1,8 fois plus souvent dans la zone « mitigé » que les autres (36 % contre 20 %), mais pas systématiquement : c'est un signal d'hésitation, pas un détecteur d'avis neutres.
- **La correction des étoiles incohérentes** (« J'adore, très utile » noté 1 ★) a été testée puis **abandonnée** : elle fait baisser le score (0,876 avec, 0,879 sans). Le code est conservé (`--correct-labels`) mais désactivé.
- Les étoiles ne reflètent pas toujours le texte : une partie des « erreurs » mesurées sont en réalité des **erreurs d'étiquette**.
- Le scraping tunisien a presque épuisé Google Play : un deuxième passage n'a apporté que ~2 % d'avis.

## 🔍 Ce que montrent les données tunisiennes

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
git clone https://github.com/Ben-Ammar-Sabri/voxtel.git
cd voxtel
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
python src/scrape_playstore.py --append   # avis Google Play tunisiens (--append garde les anciens avis)
python src/scrape_appstore.py             # avis App Store (attention : réécrit le fichier)
python src/scrape_other_markets.py        # avis des autres marchés, pour l'entraînement (~40 min)
python src/merge_sources.py               # -> data/raw/reviews.csv
python src/preprocess.py                  # nettoyage, dédoublonnage, découpage -> data/processed/
python src/train.py                       # 3 classifieurs, validation croisée (~15 min)
python src/evaluate.py                    # scores sur le test, zone mitigé
python src/threshold_experiment.py        # expérience : correction des étiquettes (non retenue)
jupyter notebook notebooks/projet_sentiment.ipynb   # les 6 étapes CRISP-DM
```
Relancé plus tard, le scraping ramène d'autres avis : les chiffres bougeront un peu.
</details>

## 🧭 Méthode (CRISP-DM)

```mermaid
flowchart LR
    A[Scraping<br/>Tunisie + autres marchés] --> B[Nettoyage<br/>langues, emojis, darija]
    B --> C[Dédoublonnage<br/>19 306 textes tunisiens]
    C --> D[Split 80/20<br/>test 100 % tunisien]
    D --> E[TF-IDF<br/>mots + caractères]
    E --> F[3 classifieurs<br/>validation croisée]
    F --> G[Évaluation<br/>sur le test]
    G --> H[Site VoxTel<br/>+ zone mitigé]
```

| Étape | Ce qu'on a fait | Où |
|---|---|---|
| 1. Business | Classer un avis en positif / négatif ; critère : F1 macro | notebook §1 |
| 2. Data | 32 537 avis tunisiens + autres marchés, exploration (langues, opérateurs, dates, doublons) | `src/scrape_*.py`, notebook §2 |
| 3. Préparation | Nettoyage, filtre qualité, dédoublonnage, split, ajout des autres marchés au train seul | `src/preprocess.py` |
| 4. Modélisation | TF-IDF + 3 classifieurs, recherche d'hyperparamètres | `src/train.py` |
| 5. Évaluation | Test tunisien jamais vu, comparaison au hasard, effet des données ajoutées, zone mitigé | `src/evaluate.py`, notebook §5 |
| 6. Déploiement | Site web VoxTel | `app/app.py`, `src/predict.py` |

## 🗂️ Structure

```
├── app/app.py                  site web Streamlit VoxTel (thème nuit, 3 onglets), app/logo.png
├── .streamlit/config.toml      thème sombre bleu / noir / violet
├── data/
│   ├── raw/                    avis scrapés (reviews.csv = Tunisie ; other_markets_reviews.csv = autres marchés)
│   ├── processed/              train.csv, test.csv, neutral_reviews.csv, train_tunisia_only.csv
│   └── demo/                   avis_sans_etoiles.csv (démo du site, avec dates)
├── models/                     modèles entraînés (sentiment_model.joblib = modèle retenu)
├── notebooks/                  projet_sentiment.ipynb (+ build_notebook.py qui le génère)
├── reports/                    figures/, model_comparison.csv, test_metrics.json
├── src/
│   ├── scrape_playstore.py     scraping Google Play tunisien (10 langues, 9 applications)
│   ├── scrape_appstore.py      scraping App Store (flux RSS + BeautifulSoup)
│   ├── scrape_other_markets.py scraping des autres marchés (entraînement seulement)
│   ├── merge_sources.py        fusion des sources
│   ├── preprocess.py           nettoyage, langue, dédoublonnage, découpage, ajout des autres marchés
│   ├── label_cleaning.py       correction des étiquettes incohérentes (testée, désactivée)
│   ├── train.py                TF-IDF + classifieurs + recherche d'hyperparamètres
│   ├── evaluate.py             évaluation sur le test, zone mitigé
│   ├── threshold_experiment.py expérience sur la correction des étiquettes
│   ├── predict.py              prédiction (utilisée par le site)
│   ├── word_contributions.py   contribution de chaque mot à la décision (affichée par le site)
│   └── demo_prediction.py      démonstration pas à pas d'une prédiction
└── requirements.txt
```

## ⚖️ Données et éthique

- Les avis sont des textes **publics** de Google Play et de l'App Store, collectés dans un but pédagogique.
- Les **noms et photos des auteurs ne sont pas collectés**. Les e-mails et @pseudos présents dans les textes sont supprimés au nettoyage.
- Les avis d'autres pays servent uniquement à l'entraînement ; ils sont séparés des données tunisiennes (`other_markets_reviews.csv`).
- Google Maps a été écarté comme source : il masque les avis aux navigateurs automatisés, et contourner cette protection n'est pas acceptable.

## 🔭 Pistes d'amélioration

- Ré-étiqueter à la main un échantillon d'avis ambigus pour mesurer la vraie performance sur le « mitigé ».
- Ajouter d'autres sources (commentaires Facebook, avis de forums) avec leur accord d'utilisation.
- Tester un modèle de langue multilingue (BERT, avec un GPU), à comparer au TF-IDF.
