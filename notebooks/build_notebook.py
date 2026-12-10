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

**Objectif ML.** Classifier un avis texte en **Positif / Négatif** (problème binaire). Un avis que le modèle
ne tranche pas nettement est affiché comme **mitigé** (zone d'incertitude, voir 5.7).

**Étiquettes.** Les avis des stores ont une note en étoiles, ce qui donne des étiquettes gratuites :
4-5 ★ → Positif, 1-2 ★ → Négatif. Les avis à 3 ★ (4 %) sont écartés de l'entraînement : trop ambigus
(voir 3.2). Le modèle entraîné sur ces avis pourra ensuite
analyser des textes **sans étoiles** (commentaires Facebook, e-mails, tweets).

**Critère de succès.** F1 macro sur le jeu de test : les 2 classes comptent autant,
même si les avis négatifs sont plus nombreux.

**Utilisateurs.** Service client (priorisation des mécontents), marketing (réaction aux offres),
direction (suivi de la satisfaction face aux concurrents).
""")

# =====================================================================  2. data understanding
md("""
## 2. Data Understanding

### 2.1 Sources collectées

| Source | Méthode | Applications |
|---|---|---|
| Google Play | `google-play-scraper`, requêtes en 10 langues (fr, ar, en, de, it, es, tr, pt, ru, nl : chaque langue renvoie des avis différents) | Orange Max it, My Ooredoo, My TT + 6 applications secondaires des mêmes opérateurs (Ooredoo Express, walletii, Walk & Win, TawerByTT, TT Sport, Mes conventions Orange) |
| App Store (Apple) | Flux RSS public des avis, XML lu avec **BeautifulSoup** | les 3 applications principales |

Les noms des utilisateurs ne sont pas collectés (données personnelles).

**Données d'autres marchés (entraînement seulement).** Les applications tunisiennes sont presque épuisées (32 537 avis). Pour avoir plus de données d'entraînement, on collecte aussi (`src/scrape_other_markets.py`) les avis des applications des mêmes opérateurs ou d'opérateurs voisins au Maroc, en Algérie, en Côte d'Ivoire, au Sénégal, au Mali, en Guinée et en Jordanie : 119 298 avis bruts, en français et en arabe. **Le jeu de test reste 100 % tunisien** (voir 3.5).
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
handles = [plt.Rectangle((0, 0), 1, 1, color=C_SENT[l]) for l in pp.LABELS_ALL]
ax.legend(handles, pp.LABELS_ALL, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.12))
save(fig, "02_distribution_etoiles"); plt.show()

print((df["label"].value_counts(normalize=True)[pp.LABELS_ALL] * 100).round(1).astype(str) + " %")
""")

md("""
**Constat.** La distribution est en forme de « J » : presque tous les avis sont à 1 ★ ou 5 ★.
La classe **Neutre (3 ★) ne représente qu'environ 4 % des avis** : trop rare et trop ambiguë pour être apprise
(voir 3.2, où on la met de côté). Les deux autres classes restent déséquilibrées : on en tiendra compte avec des poids
de classe (`class_weight="balanced"`) et une évaluation par F1 macro.
""")

md("### 2.4 Sentiment par opérateur et par source")
code("""
def stacked_share(table, title, name, height):
    share = table.div(table.sum(axis=1), axis=0)[pp.LABELS_ALL]
    fig, ax = plt.subplots(figsize=(8, height))
    left = np.zeros(len(share))
    for lab in pp.LABELS_ALL:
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
tab = pd.crosstab(df["longueur"], df["label"], normalize="columns")[pp.LABELS_ALL]

fig, ax = plt.subplots(figsize=(8, 3.4))
x = np.arange(len(names)); w = 0.26
for i, lab in enumerate(pp.LABELS_ALL):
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
for ax, lab in zip(axes, pp.LABELS_ALL):
    tw = top_words(df.loc[df["label"] == lab, "clean_text"])
    ax.barh(tw.index[::-1], tw.values[::-1], color=C_SENT[lab], height=0.65)
    ax.set_title(lab, color=TEXT); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Mots les plus fréquents (écriture latine)", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "08_top_mots"); plt.show()

# Les mots arabes s'affichent mal dans matplotlib (écriture de droite à gauche) : on les montre en tableau.
display(pd.DataFrame({lab: top_words(df.loc[df["label"] == lab, "clean_text"], 10, arabic=True).index
                      for lab in pp.LABELS_ALL}))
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
| Normalisation Unicode (polices fantaisie, chiffres arabes), minuscules | « 𝓖𝓸𝓸𝓭 » → « good », « ١٢٣ » → « 123 » |
| Suppression des liens, e-mails, @pseudos et nombres isolés | « Appelez le 1298 https://… » → « appelez le » |
| Filtre qualité : avis sans lettre ni emoji, d'une seule lettre, ou tapés au hasard sur le clavier | « 6ص6629ص96صص6صص » supprimé |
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
### 3.2 Choix du problème binaire : on écarte les avis à 3 ★

La classe Neutre (3 ★) pose trois problèmes : elle est **rare** (4 % des avis), **ambiguë** (« pas mal mais ça bug » :
même un humain hésite entre positif et négatif) et ses étiquettes sont **bruitées**. Dans une première version à 3 classes,
son F1 était de **0,18** (contre 0,84 et 0,81 pour les deux autres) et tirait le F1 macro à 0,61 (sur les données tunisiennes seules).

On passe donc à un problème **binaire** : les avis à 3 ★ sont retirés de l'entraînement et du test, et gardés à part
(`data/processed/neutral_reviews.csv`) pour vérifier plus tard que le modèle hésite bien sur eux (section 5.7).

**Attention** : le score binaire est plus élevé parce que le problème est **plus simple**, pas parce que le modèle est
meilleur. Les deux scores ne se comparent pas directement.

### 3.3 Dédoublonnage

On garde **un seul exemplaire de chaque texte**. Son étiquette est celle donnée par la majorité des
clients qui l'ont écrit. Les textes à égalité parfaite entre deux étiquettes sont ambigus et retirés.
""")

code("""
neutral = df[df["label"] == "Neutre"]
binary = df[df["label"] != "Neutre"]
print(f"{len(neutral):,} avis à 3 ★ mis à part ; {len(binary):,} avis positifs ou négatifs conservés")

dedup = pp.deduplicate(binary)
print(f"{len(binary):,} avis -> {len(dedup):,} textes uniques")

before = binary["label"].value_counts(normalize=True)[pp.LABELS]
after = dedup["label"].value_counts(normalize=True)[pp.LABELS]
display(pd.DataFrame({"avant": before, "après": after}).map(lambda v: f"{v:.1%}"))
""")

md("""
Le dédoublonnage retire surtout des avis positifs courts (« good » écrit des milliers de fois).
Les avis négatifs, plus longs et plus variés, deviennent majoritaires.
""")

md("### 3.4 Découpage train / test (80 / 20, stratifié), sur les données tunisiennes")
code("""
train, test = pp.split(dedup)
train["market"], test["market"] = "Tunisie", "Tunisie"
print(f"train tunisien : {len(train):,}   test : {len(test):,}")
display(pd.DataFrame({"train": train["label"].value_counts(normalize=True),
                      "test": test["label"].value_counts(normalize=True)}).loc[pp.LABELS].map(lambda v: f"{v:.1%}"))
""")

md("""
Le découpage **stratifié** garde la même proportion de chaque classe dans le train et le test,
utile quand les classes ne sont pas équilibrées. Le jeu de test n'est plus touché jusqu'à
l'évaluation finale.
""")

md("""
### 3.5 Plus de données d'entraînement : les autres marchés

Les avis d'autres pays passent par **les mêmes étapes** (nettoyage, retrait des 3 ★, dédoublonnage), puis sont **ajoutés au train uniquement**.
Garde-fous :
- le **test reste 100 % tunisien** : le score mesure bien ce qu'on veut, la performance sur le marché tunisien ;
- les textes qui existent aussi dans les données tunisiennes (train **ou** test) sont retirés des données étrangères : aucun texte du test n'est vu à l'entraînement.
""")

code("""
extra = pp.load_other_markets(exclude=set(dedup["clean_text"]))
train = pd.concat([train, extra], ignore_index=True)
assert not set(train["clean_text"]) & set(test["clean_text"]), "fuite : un texte du test est dans le train"
print(f"train : {len(train):,} textes dont {len(extra):,} d'autres marchés   |   test (100 % tunisien) : {len(test):,}")
display(train["market"].value_counts().rename("textes d'entraînement").to_frame())
""")

md("""
### 3.6 Correction des étiquettes incohérentes : testée, puis **non retenue** (`src/label_cleaning.py`)

Nos étiquettes viennent des étoiles, et certains clients mettent des étoiles qui contredisent leur
propre texte : « J'adore très utile merci orange » avec 1 étoile, « Mauvaise applications » avec
5 étoiles. Idée : corriger ces étiquettes dans le train pour ne pas apprendre le contraire du texte.

**Méthode testée** (une forme simple de *confident learning*) :
1. **Prédictions hors-pli** : le train est coupé en 5 parts ; chaque part est prédite par un modèle
   entraîné sur les 4 autres. Chaque avis est donc jugé par un modèle qui **ne l'a jamais vu**.
2. Un avis est **incohérent** si ce modèle prédit une **autre classe** que l'étoile avec une probabilité **≥ 80 %**.
3. Son étiquette est remplacée par la classe prédite (l'étiquette d'origine est gardée dans `label_stars`).

Le jeu de test n'est jamais corrigé : le corriger avec le modèle reviendrait à laisser le modèle noter son propre examen.

**Résultat : la correction n'aide pas, on ne l'applique donc pas.** Mesuré sur le test tunisien intact
(`src/threshold_experiment.py`, régression logistique C = 0,25, puis réglage final C = 3) :

| Seuil | Avis corrigés | F1 macro test (C = 0,25) |
|---|---|---|
| **aucune correction (retenu)** | 0 | **0,864** |
| 0,70 | 3 589 (4,6 %) | 0,857 |
| 0,80 | 1 717 (2,2 %) | 0,863 |
| 0,90 | 637 (0,8 %) | 0,865 |

Avec C = 3 : **0,879 sans correction contre 0,876 avec** (seuil 0,80). Le gain est nul ou négatif :
le modèle corrige des avis dont l'étiquette d'origine était en fait juste, et avec beaucoup de données le bruit des étoiles se moyenne tout seul.
(Dans la première version à 3 classes, avec peu de données, la correction donnait un petit gain : +0,003.)
Le code reste dans le projet (`python src/preprocess.py --correct-labels`), mais il est **désactivé par défaut**.
""")

code("""
corrections = pd.read_csv(ROOT / "data" / "processed" / "label_corrections.csv")   # produit par l'expérience (seuil 0,80), NON appliqué
print(f"Exemple : l'expérience (seuil 0,80) aurait corrigé {len(corrections):,} étiquettes sur {len(train):,} textes d'entraînement "
      f"({len(corrections) / len(train):.1%}). Elles ne sont PAS appliquées.")
display(pd.crosstab(corrections["label_stars"], corrections["label_corrected"])
          .rename_axis(index="étoiles du client", columns="correction proposée"))
display(corrections[["text", "label_stars", "label_corrected", "confidence"]].head(10))

train["label_stars"], train["is_corrected"] = train["label"], False       # train = étiquettes des étoiles, sans correction

out = ROOT / "data" / "processed"
out.mkdir(parents=True, exist_ok=True)
neutral_u = neutral.drop_duplicates("clean_text")
neutral_u = neutral_u[~neutral_u["clean_text"].isin(dedup["clean_text"])]      # pas de texte aussi noté 1-2 ou 4-5 ailleurs
neutral_u[["text", "clean_text", "operator", "source", "language", "n_words", "stars"]].to_csv(
    out / "neutral_reviews.csv", index=False, encoding="utf-8-sig")
df.to_csv(out / "reviews_clean.csv", index=False, encoding="utf-8-sig")
train.to_csv(out / "train.csv", index=False, encoding="utf-8-sig")
test.to_csv(out / "test.csv", index=False, encoding="utf-8-sig")
print("Fichiers enregistrés dans data/processed/")
""")

md("""
**Constat.** La correction est **ciblée** : moins de 1 % des textes. La plupart sont de vraies
incohérences (texte clairement positif noté 1 étoile, ou l'inverse). Quelques cas restent
discutables (« Bon dim », « MyOrnge tunisie ») : c'est la limite d'une correction automatique.
L'effet est mesuré honnêtement sur le test non corrigé (tableau ci-dessus) : il est faible.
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

**Déséquilibre des classes.** Les avis négatifs représentent 56 % des textes tunisiens, les positifs 44 % (50 / 50 avec les autres marchés). La régression
logistique et la Random Forest utilisent des poids de classe (`class_weight="balanced"`) pour que les deux classes comptent autant.

**Sélection.** Chaque modèle est réglé par **validation croisée stratifiée à 5 plis** sur le jeu
d'entraînement uniquement, avec comme critère le **F1 macro**. Le jeu de test reste intact
jusqu'à l'évaluation.

**Lecture des scores de validation croisée.** Ils sont calculés sur le train, qui mélange avis tunisiens et avis d'autres
marchés : ils ne sont pas directement comparables au score du jeu de test (100 % tunisien), qui reste la mesure de référence (section 5).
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
## 5. Evaluation (jeu de test : 3 862 textes jamais vus)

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
fig, ax = plt.subplots(figsize=(4.6, 3.8))
ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm_norm[i, j]:.0%}\\n({cm[i, j]})", ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else TEXT)
ax.set_xticks(range(2), pp.LABELS); ax.set_yticks(range(2), pp.LABELS)
ax.set_xlabel("classe prédite"); ax.set_ylabel("vraie classe (étoiles)")
ax.grid(False)
ax.set_title("Matrice de confusion (% de chaque vraie classe)")
save(fig, "11_matrice_confusion"); plt.show()
""")

md("""
**Lecture.** La diagonale donne la part d'avis bien classés pour chaque vraie classe : environ 87 % des
négatifs et 86 % des positifs. Les erreurs restent à peu près symétriques. Une partie vient d'étiquettes
bruitées (étoiles qui contredisent le texte, voir 5.6), car le test n'est pas corrigé.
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

md("""
### 5.3 Effet des données d'autres marchés

Même modèle (régression logistique, C = 3), même test tunisien : seule change la taille du train.
**Précision sur la méthode** : ce choix a été fait en regardant le test, sur trois variantes seulement ; le risque de biais est faible mais il existe.
""")

code("""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
tn_only = pd.read_csv(ROOT / "data" / "processed" / "train_tunisia_only.csv", keep_default_na=False)
rows = []
for name, d in [("Tunisie seule", tn_only), ("Tunisie + autres marchés", train_df)]:
    m = Pipeline([("features", tr.make_features()), ("clf", LogisticRegression(C=3, class_weight="balanced", max_iter=3000, random_state=42))])
    p_ = m.fit(d["clean_text"], d["label"]).predict(X_test)
    rows.append({"entraînement": name, "textes": len(d), "F1 macro (test tunisien)": f1_score(y_test, p_, average="macro"),
                 "accuracy": accuracy_score(y_test, p_)})
display(pd.DataFrame(rows).set_index("entraînement").round(3))
""")

md("""
Les autres marchés apportent un gain **réel mais modeste** (environ +1 à +1,5 point de F1). Les avis viennent d'opérateurs et de dialectes proches, mais ce ne sont pas des avis tunisiens :
c'est pourquoi le test reste 100 % tunisien.
""")

md("### 5.4 Performance par langue")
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
### 5.5 Ce que le modèle a appris : les termes les plus influents

La régression logistique attribue un poids à chaque terme pour chaque classe :
un poids positif pousse vers la classe, un poids négatif l'en éloigne.
""")

code("""
from predict import class_weights
clf = best.named_steps["clf"]
feat = best.named_steps["features"]
word_names = feat.transformer_list[0][1].get_feature_names_out()
n_word = len(word_names)
classes = list(clf.classes_)

def top_terms(label, n=12, arabic=False):
    coefs = pd.Series(class_weights(clf)[0][classes.index(label)][:n_word], index=word_names)
    is_ar = coefs.index.str.contains(pp.ARABIC_RE)
    coefs = coefs[is_ar] if arabic else coefs[~is_ar]
    return coefs.sort_values(ascending=False).head(n)

fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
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
### 5.6 Analyse des erreurs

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
### 5.7 La zone « mitigé » : que fait le modèle d'un avis ambigu ?

Un modèle binaire est obligé de choisir. Pour ne pas forcer un avis ambigu dans une classe, l'application affiche
**« Avis mitigé »** quand la probabilité de la meilleure classe est **inférieure à 70 %** (`MITIGE_THRESHOLD` dans `src/predict.py`).
Le seuil est fixé à l'avance ; le tableau montre seulement son effet (il n'est pas réglé sur le test).
Deux questions : (1) quand le modèle est sûr de lui, se trompe-t-il moins ? (2) les avis à 3 ★ mis de côté tombent-ils plus souvent dans la zone mitigé ?
""")

code("""
neutral_df = pd.read_csv(ROOT / "data" / "processed" / "neutral_reviews.csv", keep_default_na=False)
conf_test = proba.max(axis=1)
conf_neutral = best.predict_proba(neutral_df["clean_text"]).max(axis=1)
rows = []
for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
    sure = conf_test >= t
    rows.append({"seuil": t,
                 "avis du test jugés mitigés": f"{1 - sure.mean():.0%}",
                 "accuracy quand le modèle est sûr": f"{accuracy_score(y_test[sure], y_pred[sure]):.1%}",
                 "avis à 3 ★ jugés mitigés": f"{(conf_neutral < t).mean():.0%}"})
display(pd.DataFrame(rows).set_index("seuil"))
""")

md("""
**Lecture.** Plus le seuil monte, plus le modèle se trompe peu sur les avis qu'il tranche, mais plus il en laisse en « mitigé ».
Les avis à 3 ★ tombent **environ 1,8 fois plus souvent** dans la zone mitigé que les avis du test (36 % contre 20 % au seuil de 70 %),
mais **pas systématiquement** : beaucoup d'avis à 3 ★ sont en réalité clairement positifs ou négatifs dans leur texte.
La zone mitigé est donc un **signal d'hésitation**, pas un détecteur parfait d'avis neutres.
""")

md("""
### 5.8 Bilan de l'évaluation

| Critère | Résultat |
|---|---|
| Mieux que le hasard ? | Oui : F1 macro 0,88 contre 0,50 au mieux pour le hasard (87,7 % de bonnes réponses) |
| Détection des avis négatifs (cas d'usage principal) | Bonne : F1 0,89 |
| Détection des avis positifs | Bonne : F1 0,86 |
| Avis ambigus | Zone « mitigé » (confiance < 70 %) : 20 % des avis du test, et le modèle est juste dans 93,6 % des cas où il tranche |
| Comparaison avec la version à 3 classes | **Non comparable** : F1 macro 0,61 avec Neutre, mais le problème était plus dur. Même modèle, tâche plus simple |
| Multilingue | Fonctionne sur toutes les langues, avec un seul modèle |

**Décision.** Le modèle est **suffisant pour le cas d'usage visé** : repérer et compter les clients
mécontents dans des milliers de commentaires. Il ne sait pas reconnaître un avis réellement neutre : il le signale seulement comme « mitigé » quand il hésite.

**Pistes d'amélioration.** Ré-étiqueter à la main un échantillon d'avis ambigus, collecter d'autres sources
(commentaires Facebook), ou ré-entraîner un modèle de langue multilingue (BERT) avec un GPU.
""")

# =====================================================================  6. deployment
md("""
## 6. Deployment : application web VoxTel (Streamlit)

Le modèle retenu (`models/sentiment_model.joblib`) est déployé dans une application web,
à lancer depuis le dossier du projet :

```
streamlit run app/app.py
```

| Onglet | Usage |
|---|---|
| **Analyser un avis** | On choisit un exemple ou on écrit un avis (n'importe quelle langue), puis on clique sur « Analyser l'avis » : verdict (client satisfait, mécontent, ou avis mitigé quand le modèle hésite), confiance et probabilité de chaque sentiment |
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
display((pd.crosstab(demo["operateur"], demo["sentiment"], normalize="index")
         .reindex(columns=["Négatif", "Mitigé", "Positif"], fill_value=0) * 100).round(1))
""")

md("""
## Conclusion

- **Données** : 32 537 avis tunisiens collectés par scraping (Google Play + App Store, BeautifulSoup), dans 5 langues ou écritures, plus 64 282 textes d'avis d'autres marchés pour l'entraînement uniquement.
- **Modèle** : TF-IDF mots + morceaux de caractères et régression logistique, un seul modèle multilingue.
- **Préparation** : avis à 3 ★ écartés (problème binaire), filtre qualité, dédoublonnage (19 306 textes tunisiens uniques, test de 3 862 textes 100 % tunisien). La correction des étiquettes incohérentes a été testée mais n'est pas retenue (elle fait baisser le score).
- **Résultats** : 87,7 % de bonnes réponses et F1 macro de 0,88 sur le test tunisien (hasard : 0,50), F1 de 0,89 (Négatif) et 0,86 (Positif).
  Les avis ambigus sont signalés « mitigés » plutôt que forcés dans une classe (le score n'est pas comparable à celui de la version à 3 classes).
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
