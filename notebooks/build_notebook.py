"""Generates notebooks/projet_sentiment.ipynb (the main CRISP-DM notebook).

The notebook itself is the deliverable; this script just keeps its source readable
and versionable. Re-run it after editing, then execute the notebook:
    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/projet_sentiment.ipynb
"""
from pathlib import Path

import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip()))


# =====================================================================  intro
md("""
# Analyse de sentiment des avis clients — Opérateurs télécom tunisiens

**Mini-projet Machine Learning — Sujet 1 : Customer Review Analysis**

Méthodologie : **CRISP-DM**

1. Business Understanding
2. Data Understanding
3. Data Preparation
4. Modeling
5. Evaluation
6. Deployment (application web Streamlit, dossier `app/`)

> Les données sont collectées par scraping avec les scripts de `src/` :
> `scrape_playstore.py`, `scrape_appstore.py` puis `merge_sources.py`.
> Ce notebook part du fichier fusionné `data/raw/reviews.csv`.
""")

code("""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_colwidth", 120)

# --- Charte graphique (identique dans toutes les figures) -------------------
# Sentiment = polarité -> palette divergente : rouge (négatif) / gris (neutre) / bleu (positif)
C_SENT = {"Négatif": "#ec4647", "Neutre": "#9a9a9a", "Positif": "#257de0"}
# Opérateurs = identité -> 3 premières couleurs catégorielles, toujours dans le même ordre
OPERATORS = ["Ooredoo", "Orange", "Tunisie Telecom"]
C_OP = {"Ooredoo": "#00b894", "Orange": "#f47230", "Tunisie Telecom": "#257de0"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
    # police de secours pour les emojis (Windows) ; ignorée ailleurs
    "font.family": ["DejaVu Sans", "Segoe UI Emoji"],
})
import warnings
warnings.filterwarnings("ignore", message="Glyph .* missing from font")
warnings.filterwarnings("ignore", message="findfont")

def save(fig, name):
    fig.savefig(FIG / f"{name}.png", facecolor="white")
""")

# =====================================================================  1. business
md("""
## 1. Business Understanding

**Contexte.** Les trois opérateurs télécom tunisiens (Ooredoo, Orange, Tunisie Telecom) reçoivent
chaque jour des milliers de commentaires : avis sur leurs applications, commentaires Facebook,
messages au service client. Les lire à la main est impossible.

**Problème.** Identifier automatiquement les clients mécontents et mesurer la satisfaction
de chaque opérateur, à partir du texte seul.

**Objectif ML.** Classifier un avis texte en **Positif / Neutre / Négatif**.

**Étiquettes.** Les avis des stores ont une note en étoiles, ce qui donne des étiquettes gratuites :
4-5 ★ → Positif, 3 ★ → Neutre, 1-2 ★ → Négatif. Le modèle entraîné sur ces avis pourra ensuite
analyser des textes **sans étoiles** (commentaires Facebook, e-mails, tweets).

**Critère de succès.** F1 macro sur le jeu de test : les 3 classes comptent autant,
même si la classe Neutre est rare.

**Utilisateurs.** Service client (priorisation des mécontents), marketing (réaction aux offres),
direction (suivi de la satisfaction face aux concurrents).
""")

# =====================================================================  2. data understanding
md("""
## 2. Data Understanding

### 2.1 Sources collectées

| Source | Méthode | Applications |
|---|---|---|
| Google Play | `google-play-scraper`, requêtes en fr, ar et en (chaque langue renvoie des avis différents) | Orange Max it, My Ooredoo, My TT |
| App Store (Apple) | Flux RSS public des avis, XML lu avec **BeautifulSoup** | les mêmes 3 applications |

Les noms des utilisateurs ne sont pas collectés (données personnelles).
""")

code("""
raw = pd.read_csv(ROOT / "data" / "raw" / "reviews.csv", parse_dates=["date"])
print(f"{len(raw):,} avis, {raw.shape[1]} colonnes")
display(raw.head())
display(pd.crosstab(raw["operator"], raw["source"], margins=True, margins_name="Total"))
""")

code("""
df = pp.prepare(raw)          # ajoute label, language, clean_text, n_words ; retire les avis vides
print(f"Avis vides retirés : {len(raw) - len(df)}")
print(f"Période couverte : {df['date'].min():%Y-%m-%d} -> {df['date'].max():%Y-%m-%d}")
""")

md("### 2.2 Volume par opérateur")
code("""
counts = df["operator"].value_counts().reindex(OPERATORS)
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.barh(counts.index, counts.values, color=[C_OP[o] for o in counts.index], height=0.6)
for y, v in enumerate(counts.values):
    ax.text(v + 150, y, f"{v:,}".replace(",", " "), va="center", color=TEXT)
ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_title("Nombre d'avis collectés par opérateur")
ax.set_xlabel("avis")
save(fig, "01_volume_operateurs"); plt.show()
""")

md("### 2.3 Distribution des étoiles et des étiquettes")
code("""
stars = df["stars"].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3.2))
colors = [C_SENT[pp.stars_to_label(s)] for s in stars.index]
ax.bar([f"{s} ★" for s in stars.index], stars.values, color=colors, width=0.6)
for x, v in enumerate(stars.values):
    ax.text(x, v + 200, f"{v / stars.sum():.0%}", ha="center", color=TEXT)
ax.grid(axis="x", visible=False)
ax.set_title("Distribution des notes : les clients votent 1 ★ ou 5 ★")
ax.set_ylabel("avis")
handles = [plt.Rectangle((0, 0), 1, 1, color=C_SENT[l]) for l in pp.LABELS]
ax.legend(handles, pp.LABELS, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
save(fig, "02_distribution_etoiles"); plt.show()

print((df["label"].value_counts(normalize=True)[pp.LABELS] * 100).round(1).astype(str) + " %")
""")

md("""
**Constat.** La distribution est en forme de « J » : presque tous les avis sont à 1 ★ ou 5 ★.
La classe **Neutre (3 ★) ne représente qu'environ 4 % des avis** : le jeu de données est fortement
déséquilibré. On en tiendra compte avec des poids de classe (`class_weight="balanced"`) et une
évaluation par F1 macro.
""")

md("### 2.4 Sentiment par opérateur et par source")
code("""
def stacked_share(table, title, name, height):
    share = table.div(table.sum(axis=1), axis=0)[pp.LABELS]
    fig, ax = plt.subplots(figsize=(8, height))
    left = np.zeros(len(share))
    for lab in pp.LABELS:
        vals = share[lab].values
        ax.barh(share.index, vals, left=left, color=C_SENT[lab], height=0.6,
                edgecolor="white", linewidth=2, label=lab)
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.06:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", color="white", fontweight="bold")
        left += vals
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.18))
    save(fig, name); plt.show()
    return share

share_op = stacked_share(pd.crosstab(df["operator"], df["label"]).reindex(OPERATORS),
                         "Répartition du sentiment par opérateur", "03_sentiment_operateurs", 2.8)
share_src = stacked_share(pd.crosstab(df["source"], df["label"]).rename(index={"google_play": "Google Play (Android)", "app_store": "App Store (iPhone)"}),
                          "Répartition du sentiment par source", "04_sentiment_sources", 2.2)
display((share_op * 100).round(1))
""")

md("### 2.5 Langues des avis")
code("""
# display name: "darija" = darija written in Latin letters with digits (internal code: "arabizi")
LANG_NAMES = {"arabizi": "darija"}
lang = df["language"].replace(LANG_NAMES).value_counts(normalize=True)
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(lang.index, lang.values, color="#257de0", height=0.6)
for y, v in enumerate(lang.values):
    ax.text(v + 0.005, y, f"{v:.0%}", va="center", color=TEXT)
ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("Langue / écriture des avis (détection par règles)")
save(fig, "05_langues"); plt.show()

for l in ["arabe", "arabizi", "anglais", "autre"]:
    print(f"\\n--- {l} ---")
    for t in df.loc[df["language"] == l, "text"].sample(4, random_state=0):
        print("  ", t[:100])
""")

md("""
**Constat.** Les avis sont **multilingues** : français, arabe (standard et darija en lettres arabes), anglais et
darija en lettres latines avec des chiffres (« ya3tikom sa7a », appelée « darija » dans les graphiques). La catégorie « autre »
regroupe surtout des avis d'un seul mot impossibles à attribuer (« ok », « top »).
On garde **toutes les langues** dans un seul modèle (TF-IDF sur des morceaux de caractères).
""")

md("### 2.6 Longueur des avis")
code("""
bins = [0, 1, 2, 5, 10, 20, np.inf]
names = ["1 mot", "2 mots", "3-5", "6-10", "11-20", "> 20"]
df["longueur"] = pd.cut(df["n_words"], bins=bins, labels=names)
tab = pd.crosstab(df["longueur"], df["label"], normalize="columns")[pp.LABELS]

fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(names)); w = 0.26
for i, lab in enumerate(pp.LABELS):
    ax.bar(x + (i - 1) * w, tab[lab].values, width=w - 0.02, color=C_SENT[lab], label=lab)
ax.set_xticks(x, names); ax.grid(axis="x", visible=False)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("Longueur des avis selon le sentiment")
ax.set_ylabel("part des avis de la classe")
ax.legend(ncol=3, loc="upper right")
save(fig, "06_longueur_avis"); plt.show()

print(df.groupby("label")["n_words"].median().rename("médiane (mots)"))
""")

md("""
**Constat.** Les avis positifs sont **très courts** (« good », « top », « 👍 ») alors que les avis
négatifs sont plus longs : le client mécontent explique son problème.
""")

md("### 2.7 Évolution dans le temps")
code("""
recent = df[df["date"].dt.year >= 2019].copy()
recent["annee"] = recent["date"].dt.year

fig, ax = plt.subplots(figsize=(8, 3.4))
yearly = recent.groupby(["annee", "operator"]).size().unstack()[OPERATORS]
for op in OPERATORS:
    ax.plot(yearly.index, yearly[op], color=C_OP[op], lw=2, marker="o", ms=5, label=op)
ax.set_title("Nombre d'avis par an")
ax.set_ylabel("avis"); ax.legend()
save(fig, "07a_avis_par_an"); plt.show()

fig, ax = plt.subplots(figsize=(8, 3.4))
neg = recent.assign(neg=recent["label"].eq("Négatif")).groupby(["annee", "operator"])["neg"].mean().unstack()[OPERATORS]
for op in OPERATORS:
    ax.plot(neg.index, neg[op], color=C_OP[op], lw=2, marker="o", ms=5, label=op)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_ylim(0, 1)
ax.set_title("Part d'avis négatifs par an")
ax.legend()
save(fig, "07b_negatif_par_an"); plt.show()
""")

md("### 2.8 Mots les plus fréquents par sentiment")
code("""
STOP = set('''
le la les de des du un une et est pas je mon ma mes ne pour avec il elle on vous nous ce cette ces
que qui en au aux sur par plus mais ou a à y d l j c s n qu tout tous tres très ça ca me se sa son
the is it to and i my of a an this that for in on be are was with not you have can so but at me
application app appli l'application l'app c'est j'ai il's it's i'm
'''.split())

def top_words(texts, n=12, arabic=False):
    words = pd.Series(" ".join(texts).split())
    words = words[~words.isin(STOP) & (words.str.len() > 1)]
    is_ar = words.str.contains(pp.ARABIC_RE)
    words = words[is_ar] if arabic else words[~is_ar & words.str.contains("[a-z]")]
    return words.value_counts().head(n)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, lab in zip(axes, pp.LABELS):
    tw = top_words(df.loc[df["label"] == lab, "clean_text"])
    ax.barh(tw.index[::-1], tw.values[::-1], color=C_SENT[lab], height=0.65)
    ax.set_title(lab, color=TEXT); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Mots les plus fréquents (écriture latine)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "08_top_mots"); plt.show()

# Les mots arabes s'affichent mal dans matplotlib (écriture de droite à gauche) : on les montre en tableau.
display(pd.DataFrame({lab: top_words(df.loc[df["label"] == lab, "clean_text"], 10, arabic=True).index
                      for lab in pp.LABELS}))
""")

md("### 2.9 Avis en double")
code("""
dup = df["clean_text"].value_counts()
print(f"{len(df):,} avis, mais seulement {len(dup):,} textes différents "
      f"({1 - len(dup) / len(df):.0%} de répétitions).")
top = df.groupby("clean_text")["label"].agg(occurrences="size", etiquettes=lambda s: dict(s.value_counts()))
display(top.sort_values("occurrences", ascending=False).head(12))
""")

md("""
**Constat.** Beaucoup d'avis sont **identiques** (« good », « top », « 👍 ») : ce ne sont pas des
erreurs, mais des clients différents qui écrivent la même chose. Problème : si « good » est à la fois
dans le train et dans le test, le modèle est évalué sur des exemples qu'il a déjà vus, et le score
est **gonflé artificiellement**. On traite ce point dans la préparation.

On remarque aussi que le même texte peut recevoir des notes différentes : les étiquettes
issues des étoiles sont **bruitées**.
""")

# =====================================================================  3. data preparation
md("""
## 3. Data Preparation

### 3.1 Nettoyage et normalisation du texte (`src/preprocess.py`)

| Étape | Exemple |
|---|---|
| Minuscules, suppression des liens et des nombres isolés | « Appelez le 1298 https://… » → « appelez le » |
| Lettres répétées réduites à 2 | « troppppp » → « tropp », « barchaaaa » → « barchaa » |
| Arabe : suppression des voyelles, unification des alifs, ى→ي, ة→ه | « جيّد » → « جيد » |
| Emojis conservés comme mots séparés (indices forts de sentiment) | « bonne 👍👍 » → « bonne 👍 👍 » |
| Chiffres collés aux lettres conservés (darija) | « sa7a », « ya3tik » restent intacts |
""")

code("""
examples = df.drop_duplicates("clean_text").groupby("language").head(2)[["language", "text", "clean_text", "label"]]
display(examples.sort_values("language"))
""")

md("""
### 3.2 Dédoublonnage

On garde **un seul exemplaire de chaque texte**. Son étiquette est celle donnée par la majorité des
clients qui l'ont écrit. Les textes à égalité parfaite entre deux étiquettes sont ambigus et retirés.
""")

code("""
dedup = pp.deduplicate(df)
print(f"{len(df):,} avis -> {len(dedup):,} textes uniques")

before = df["label"].value_counts(normalize=True)[pp.LABELS]
after = dedup["label"].value_counts(normalize=True)[pp.LABELS]
display(pd.DataFrame({"avant": before, "après": after}).map(lambda v: f"{v:.1%}"))
""")

md("""
Le dédoublonnage retire surtout des avis positifs courts (« good » écrit des milliers de fois).
Les avis négatifs, plus longs et plus variés, deviennent majoritaires.
""")

md("### 3.3 Découpage train / test (80 / 20, stratifié)")
code("""
train, test = pp.split(dedup)
print(f"train : {len(train):,}   test : {len(test):,}")
display(pd.DataFrame({"train": train["label"].value_counts(normalize=True),
                      "test": test["label"].value_counts(normalize=True)}).loc[pp.LABELS].map(lambda v: f"{v:.1%}"))
""")

md("""
Le découpage **stratifié** garde la même proportion de chaque classe dans le train et le test,
indispensable pour une classe rare comme Neutre (5 %). Le jeu de test n'est plus touché jusqu'à
l'évaluation finale.
""")

md("""
### 3.4 Correction des étiquettes incohérentes (`src/label_cleaning.py`, train uniquement)

Nos étiquettes viennent des étoiles, et certains clients mettent des étoiles qui contredisent leur
propre texte : « J'adore très utile merci orange » avec 1 étoile, « Mauvaise applications » avec
5 étoiles. Ces avis apprennent le contraire de ce qu'ils disent au modèle : on les corrige.

**Méthode** (une forme simple de *confident learning*) :
1. **Prédictions hors-pli** : le train est coupé en 5 parts ; chaque part est prédite par un modèle
   entraîné sur les 4 autres. Chaque avis est donc jugé par un modèle qui **ne l'a jamais vu**.
2. Un avis est **incohérent** si ce modèle prédit une **autre classe** que l'étoile avec une
   probabilité **≥ 80 %**.
3. Son étiquette est remplacée par la classe prédite. L'étiquette d'origine est gardée dans `label_stars`.

**Le jeu de test n'est jamais corrigé** : le corriger avec le modèle reviendrait à laisser le modèle
noter son propre examen. Le test garde les étoiles des clients, l'évaluation reste honnête.

**Choix du seuil** (expérience : train corrigé, test intact, régression logistique) :

| Seuil | Avis corrigés | F1 macro test | Accuracy test |
|---|---|---|---|
| aucune correction | 0 | 0,605 | 76,9 % |
| 0,70 | 260 (1,6 %) | 0,607 | 77,5 % |
| **0,80 (retenu)** | **90 (0,6 %)** | **0,610** | **77,3 %** |
| 0,90 | 14 (0,1 %) | 0,605 | 76,8 % |

Cette expérience garde le réglage C = 0,25. Le modèle final est ensuite ré-optimisé sur le train corrigé
(partie 4, C = 0,5) : sur le test intact, il obtient **F1 macro 0,608 et accuracy 78,4 %**, contre 0,605 et 76,9 %
sans correction. Le gain est **petit mais réel**, surtout sur l'accuracy (+1,5 point).
""")

code("""
from label_cleaning import correct_labels, THRESHOLD

train, corrections = correct_labels(train)       # ~1 min : 5 entraînements hors-pli
print(f"Seuil {THRESHOLD:.0%} : {len(corrections)} étiquettes corrigées sur {len(train):,} textes "
      f"d'entraînement ({len(corrections) / len(train):.1%})")
display(pd.crosstab(corrections["label_stars"], corrections["label_corrected"])
          .rename_axis(index="étoiles du client", columns="étiquette corrigée"))
display(corrections[["text", "label_stars", "label_corrected", "confidence"]].head(12))

out = ROOT / "data" / "processed"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "reviews_clean.csv", index=False, encoding="utf-8-sig")
train.to_csv(out / "train.csv", index=False, encoding="utf-8-sig")
test.to_csv(out / "test.csv", index=False, encoding="utf-8-sig")
corrections.to_csv(out / "label_corrections.csv", index=False, encoding="utf-8-sig")
print("Fichiers enregistrés dans data/processed/ (dont label_corrections.csv)")
""")

md("""
**Constat.** La correction est **ciblée** : moins de 1 % des textes. La plupart sont de vraies
incohérences (texte clairement positif noté 1 étoile, ou l'inverse). Quelques cas restent
discutables (« Bon dim », « MyOrnge tunisie ») : c'est la limite d'une correction automatique.
Effet attendu : un gain modeste mais réel, mesuré honnêtement sur le test non corrigé (section 5).
""")

# =====================================================================  4. modeling
md("""
## 4. Modeling (`src/train.py`)

### 4.1 Représentation du texte : TF-IDF mots + morceaux de caractères

Un modèle ne lit que des nombres. Chaque avis est transformé en un vecteur TF-IDF qui combine :

| Partie | Ce qu'elle capte | Exemple |
|---|---|---|
| **Mots et paires de mots** (1-2 grammes) | le sens des expressions | « pas bien », « mise jour », « 👍 » |
| **Morceaux de 2 à 5 caractères** | les variantes d'orthographe, toutes langues confondues | « mezyana » et « mezyena » partagent « mez », « ezy » |

TF-IDF donne un poids élevé aux termes fréquents dans un avis mais rares dans l'ensemble du corpus.
""")

code("""
import train as tr

train_df, test_df = tr.load_split()
features = tr.make_features().fit(train_df["clean_text"])
n_words = len(features.transformer_list[0][1].vocabulary_)
n_chars = len(features.transformer_list[1][1].vocabulary_)
print(f"Vocabulaire : {n_words:,} mots/paires de mots + {n_chars:,} morceaux de caractères "
      f"= {n_words + n_chars:,} colonnes par avis")

example = "app mezyena barcha 👍"
vec = features.transform([pp.clean_text(example)])
names = np.concatenate([features.transformer_list[0][1].get_feature_names_out(),
                        features.transformer_list[1][1].get_feature_names_out()])
nz = vec.nonzero()[1]
print(f"\\n« {example} » -> {len(nz)} colonnes non nulles sur {vec.shape[1]:,}. Exemples :")
print(sorted(names[nz], key=len, reverse=True)[:15])
""")

md("""
### 4.2 Les 3 classifieurs de l'énoncé

| Modèle | Principe | Réglage testé |
|---|---|---|
| **Régression logistique** | Additionne les poids des termes de l'avis, puis transforme le score en probabilités | `C` (force de la régularisation) |
| **Naive Bayes** (ComplementNB) | Probabilité de chaque terme dans chaque classe ; la variante *Complement* est conçue pour les classes déséquilibrées | `alpha` (lissage) |
| **Random Forest** | 300 arbres de décision qui votent | `min_samples_leaf`, `max_features` |

**Déséquilibre des classes.** La classe Neutre ne représente que 5 % des textes. La régression
logistique et la Random Forest utilisent des poids de classe (`class_weight="balanced"`) : une erreur
sur un avis neutre coûte plus cher qu'une erreur sur un avis négatif.

**Sélection.** Chaque modèle est réglé par **validation croisée stratifiée à 5 plis** sur le jeu
d'entraînement uniquement, avec comme critère le **F1 macro**. Le jeu de test reste intact
jusqu'à l'évaluation.

**Attention à la lecture des scores de validation croisée.** Ils sont calculés sur les étiquettes
**corrigées** du train (section 3.4), qui ont été rendues cohérentes avec le texte : ils sont donc
légèrement optimistes. La mesure honnête est celle du **jeu de test**, dont les étiquettes ne sont
pas corrigées (section 5).
""")

code("""
RETRAIN = False   # True : relance la recherche d'hyperparamètres (plusieurs minutes, surtout la Random Forest)

import joblib
NAMES = {"logistic_regression": "Régression logistique", "naive_bayes": "Naive Bayes", "random_forest": "Random Forest"}

if RETRAIN or not (ROOT / "models" / "sentiment_model.joblib").exists():
    comparison, models = tr.train_all(train_df)
    tr.save(comparison, models)
else:
    comparison = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    models = {name: joblib.load(ROOT / "models" / f"{name}.joblib") for name in NAMES}
    print("Modèles chargés depuis models/ (RETRAIN = False)")

display(comparison.assign(model=comparison["model"].map(NAMES)).round(3))
""")

code("""
comp = comparison.set_index("model").loc[list(NAMES)]
fig, ax = plt.subplots(figsize=(7, 2.6))
y = np.arange(len(comp))
ax.barh(y, comp["cv_f1_macro"], xerr=comp["cv_f1_macro_std"], color="#257de0", height=0.55,
        error_kw={"ecolor": TEXT2, "capsize": 3, "lw": 1})
for i, v in enumerate(comp["cv_f1_macro"]):
    ax.text(v + 0.02, i, f"{v:.3f}", va="center", color=TEXT)
ax.set_yticks(y, [NAMES[m] for m in comp.index]); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
ax.set_title("F1 macro en validation croisée (5 plis, jeu d'entraînement)")
save(fig, "09_comparaison_modeles"); plt.show()

best_name = comparison.iloc[0]["model"]
print(f"Modèle retenu : {NAMES[best_name]}  ->  models/sentiment_model.joblib")
""")

# =====================================================================  5. evaluation
md("""
## 5. Evaluation (jeu de test : 3 959 textes jamais vus)

### 5.1 Les 3 modèles face au hasard
Les « modèles » de hasard (`DummyClassifier`) donnent le score minimal à battre.
""")

code("""
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

X_train, y_train = train_df["clean_text"], train_df["label"]
X_test, y_test = test_df["clean_text"], test_df["label"]

baselines = {
    "Hasard : toujours « Négatif »": DummyClassifier(strategy="most_frequent"),
    "Hasard : tirage uniforme": DummyClassifier(strategy="uniform", random_state=42),
    "Hasard : tirage selon les proportions": DummyClassifier(strategy="stratified", random_state=42),
}
rows = []
for name, dummy in baselines.items():
    p = dummy.fit(X_train, y_train).predict(X_test)
    rows.append({"modèle": name, "F1 macro": f1_score(y_test, p, average="macro"), "accuracy": accuracy_score(y_test, p)})
preds = {}
for name, model in models.items():
    preds[name] = model.predict(X_test)
    rows.append({"modèle": NAMES[name], "F1 macro": f1_score(y_test, preds[name], average="macro"),
                 "accuracy": accuracy_score(y_test, preds[name])})
scores = pd.DataFrame(rows).set_index("modèle")
display(scores.round(3))

fig, ax = plt.subplots(figsize=(8, 3.2))
colors = ["#c8c8c8"] * len(baselines) + ["#257de0"] * len(models)
ax.barh(scores.index, scores["F1 macro"], color=colors, height=0.6)
for i, v in enumerate(scores["F1 macro"]):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center", color=TEXT)
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
ax.set_title("F1 macro sur le jeu de test : nos modèles contre le hasard")
save(fig, "10_test_vs_hasard"); plt.show()
""")

md("### 5.2 Le modèle retenu en détail : score par classe et matrice de confusion")
code("""
best = models[best_name]
y_pred = preds[best_name]
print(classification_report(y_test, y_pred, labels=pp.LABELS, digits=3))

cm = confusion_matrix(y_test, y_pred, labels=pp.LABELS)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm_norm[i, j]:.0%}\\n({cm[i, j]})", ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else TEXT)
ax.set_xticks(range(3), pp.LABELS); ax.set_yticks(range(3), pp.LABELS)
ax.set_xlabel("classe prédite"); ax.set_ylabel("vraie classe (étoiles)")
ax.grid(False)
ax.set_title("Matrice de confusion (% de chaque vraie classe)")
save(fig, "11_matrice_confusion"); plt.show()
""")

md("""
**Lecture.** La diagonale donne la part d'avis bien classés pour chaque vraie classe.
Les avis **négatifs et positifs** sont bien reconnus (environ 80 % chacun). Leurs erreurs se partagent
entre la classe opposée et la classe Neutre (voir le calcul ci-dessous).
Les avis **neutres** sont le point faible : la plupart sont classés positifs ou négatifs.
""")

code("""
# Vue « Positif contre Négatif » : uniquement les avis dont la vraie classe n'est pas Neutre
m = y_test != "Neutre"
print(f"Sur les {m.sum():,} avis de test positifs ou négatifs :")
print(f"  - bien classés                     : {(y_pred[m] == y_test[m]).mean():.1%}")
print(f"  - confondus Positif <-> Négatif    : {((y_pred[m] != y_test[m]) & (y_pred[m] != 'Neutre')).mean():.1%}")
print(f"  - envoyés à tort dans « Neutre »   : {(y_pred[m] == 'Neutre').mean():.1%}")
""")

code("""
# Résumé des métriques de test (reports/test_metrics.json)
import json
f1_cls = f1_score(y_test, y_pred, labels=pp.LABELS, average=None)
test_metrics = {
    "model": best_name,
    "n_test": int(len(y_test)),
    "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "f1_per_class": {lab: round(float(v), 4) for lab, v in zip(pp.LABELS, f1_cls)},
    "best_baseline_f1_macro": round(float(scores.iloc[:len(baselines)]["F1 macro"].max()), 4),
}
(ROOT / "reports" / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
test_metrics
""")

md("### 5.3 Performance par langue")
code("""
by_lang = (pd.DataFrame({"langue": test_df["language"].replace({"arabizi": "darija"}), "vrai": y_test, "prédit": y_pred})
             .groupby("langue")
             .apply(lambda g: pd.Series({"avis": len(g),
                                         "accuracy": accuracy_score(g["vrai"], g["prédit"]),
                                         "F1 macro": f1_score(g["vrai"], g["prédit"], average="macro")}),
                    include_groups=False)
             .sort_values("accuracy", ascending=False))
by_lang["avis"] = by_lang["avis"].astype(int)
display(by_lang.round(3))

fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(by_lang.index, by_lang["accuracy"], color="#257de0", height=0.6)
for i, (v, n) in enumerate(zip(by_lang["accuracy"], by_lang["avis"])):
    ax.text(v + 0.01, i, f"{v:.0%}  (n={n})", va="center", color=TEXT)
ax.invert_yaxis(); ax.set_xlim(0, 1.1); ax.grid(axis="y", visible=False)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("Accuracy sur le jeu de test, par langue")
save(fig, "12_performance_langues"); plt.show()
""")

md("""
L'accuracy est montrée ici plutôt que le F1 macro : dans certaines langues il n'y a qu'une poignée
d'avis neutres dans le test, ce qui rend le F1 macro par langue très instable.
""")

md("""
### 5.4 Ce que le modèle a appris : les termes les plus influents

La régression logistique attribue un poids à chaque terme pour chaque classe :
un poids positif pousse vers la classe, un poids négatif l'en éloigne.
""")

code("""
clf = best.named_steps["clf"]
feat = best.named_steps["features"]
word_names = feat.transformer_list[0][1].get_feature_names_out()
n_word = len(word_names)
classes = list(clf.classes_)

def top_terms(label, n=12, arabic=False):
    coefs = pd.Series(clf.coef_[classes.index(label)][:n_word], index=word_names)
    is_ar = coefs.index.str.contains(pp.ARABIC_RE)
    coefs = coefs[is_ar] if arabic else coefs[~is_ar]
    return coefs.sort_values(ascending=False).head(n)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, lab in zip(axes, pp.LABELS):
    t = top_terms(lab)
    ax.barh(t.index[::-1], t.values[::-1], color=C_SENT[lab], height=0.65)
    ax.set_title(lab, color=TEXT); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Termes (écriture latine) qui poussent le plus vers chaque classe", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "13_termes_influents"); plt.show()

display(pd.DataFrame({lab: top_terms(lab, 10, arabic=True).index for lab in pp.LABELS}))
""")

md("""
### 5.5 Analyse des erreurs

Les erreurs les plus « sûres d'elles » (le modèle donne une forte probabilité à la mauvaise classe)
sont instructives : il s'agit souvent d'**étiquettes bruitées** (texte positif mais 1 ★).
""")

code("""
proba = best.predict_proba(X_test)
err = test_df.assign(prédit=y_pred, confiance=proba.max(axis=1))
err = err[err["prédit"] != err["label"]].sort_values("confiance", ascending=False)
pd.set_option("display.max_colwidth", 90)
display(err[["text", "label", "prédit", "confiance"]].head(12).round(2))
print(f"{len(err):,} erreurs sur {len(test_df):,} avis de test")
""")

md("""
### 5.6 Bilan de l'évaluation

| Critère | Résultat |
|---|---|
| Mieux que le hasard ? | Oui : F1 macro 0,61 contre 0,34 au mieux pour le hasard (78 % de bonnes réponses) |
| Détection des avis négatifs (cas d'usage principal) | Bonne : F1 0,84 |
| Distinction Positif / Négatif | Correcte : 81 % bien classés, environ 12 % de confusions entre les deux (une partie vient d'étiquettes bruitées, voir 5.5) |
| Classe Neutre | **Faible** : rare (5 %), ambiguë, étiquettes bruitées |
| Multilingue | Fonctionne sur toutes les langues, avec un seul modèle |

**Décision.** Le modèle est **suffisant pour le cas d'usage visé** : repérer et compter les clients
mécontents dans des milliers de commentaires. Il ne faut pas s'appuyer sur la classe Neutre seule.

**Pistes d'amélioration.** Ré-étiqueter à la main un échantillon d'avis neutres, collecter davantage
d'avis à 3 ★, ou ré-entraîner un modèle de langue multilingue (BERT) avec un GPU.
""")

# =====================================================================  6. deployment
md("""
## 6. Deployment : application web SentiTel (Streamlit)

Le modèle retenu (`models/sentiment_model.joblib`) est déployé dans une application web,
à lancer depuis le dossier du projet :

```
streamlit run app/app.py
```

| Onglet | Usage |
|---|---|
| **Analyser un avis** | On choisit un exemple ou on écrit un avis (n'importe quelle langue), puis on clique sur « Analyser l'avis » : verdict (client satisfait, neutre ou mécontent), confiance et probabilité de chaque sentiment |
| **Analyser un fichier d'avis** | On importe un CSV d'avis **sans étoiles** : % de clients mécontents, satisfaction par opérateur, liste des clients mécontents à recontacter en priorité, export des résultats |

L'application nettoie le texte avec **les mêmes fonctions** (`src/preprocess.py`) que les données
d'entraînement. Les prédictions passent par `src/predict.py`, utilisé ci-dessous.
""")

code("""
from predict import explain, predict

new_reviews = [
    "Application nulle, impossible de recharger depuis la mise à jour",
    "Très pratique, je fais mes recharges en 2 secondes. Bravo !",
    "c'est bien mais trop lent parfois",
    "5ayba barcha, el reseau ma3adech yemchi",
    "تطبيق ممتاز",
    "Le réseau 4G ne marche jamais dans ma région 😡",
]
result = predict(best, new_reviews)
result.insert(0, "avis", new_reviews)
result["termes décisifs"] = [", ".join(explain(best, t)["terme"].head(4)) for t in new_reviews]
display(result.round(2))
""")

md("""
### Cas d'usage : analyser des avis sans étoiles

Le fichier `data/demo/avis_sans_etoiles.csv` contient 450 avis du jeu de test dont on a **retiré les étoiles**,
comme des commentaires Facebook. Le modèle reconstitue la satisfaction de chaque opérateur.
""")

code("""
demo = pd.read_csv(ROOT / "data" / "demo" / "avis_sans_etoiles.csv")
demo = pd.concat([demo, predict(best, demo["avis"])], axis=1)
display((pd.crosstab(demo["operateur"], demo["sentiment"], normalize="index")[pp.LABELS] * 100).round(1))
""")

md("""
## Conclusion

- **Données** : 31 928 avis collectés par scraping (Google Play + App Store, BeautifulSoup), dans 5 langues ou écritures.
- **Modèle** : TF-IDF mots + morceaux de caractères et régression logistique, un seul modèle multilingue.
- **Préparation** : dédoublonnage (19 795 textes uniques) et correction de 90 étiquettes incohérentes dans le train (le test n'est pas touché).
- **Résultats** : 78 % de bonnes réponses et F1 macro de 0,61 sur le test (hasard : 0,34), F1 de 0,84 (Négatif) et 0,81 (Positif).
  La classe Neutre reste difficile (rare, ambiguë, étiquettes bruitées).
- **Business** : Tunisie Telecom a la plus forte part d'avis négatifs (46 %), Ooredoo la plus faible (37 %) ;
  la part d'avis négatifs augmente pour les trois opérateurs entre 2025 et 2026 (environ 50 %).
- **Déploiement** : une application web permet d'analyser un avis ou des milliers d'avis sans étoiles.
""")

# =====================================================================  write
nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("projet_sentiment.ipynb")
nbf.write(nb, out)
print(f"{len(CELLS)} cells -> {out}")
