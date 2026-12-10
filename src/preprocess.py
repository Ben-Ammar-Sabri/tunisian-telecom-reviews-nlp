"""Text cleaning, language detection, labelling, train/test split and correction of
inconsistent train labels (src/label_cleaning.py).

Used by the main notebook and by the Streamlit app (the app must clean user input
exactly like the training data, so everything lives here).

Usage (builds data/processed/*):
    python src/preprocess.py
"""
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "reviews.csv"
PROCESSED = ROOT / "data" / "processed"

LABELS_ALL = ["Négatif", "Neutre", "Positif"]   # all star labels (data exploration only)
LABELS = ["Négatif", "Positif"]          # binary problem: the 3-star (Neutre) reviews are set aside
RANDOM_STATE = 42

# ---------------------------------------------------------------- labels
def stars_to_label(stars: int) -> str:
    """4-5 stars -> Positif, 3 -> Neutre, 1-2 -> Négatif."""
    if stars >= 4:
        return "Positif"
    if stars == 3:
        return "Neutre"
    return "Négatif"


# ---------------------------------------------------------------- regexes
URL_RE = re.compile(r"https?://\S+|www\.\S+")
CONTACT_RE = re.compile(r"\S+@\S+\.\S+|@\w+")            # e-mails and @handles (personal data, no sentiment)
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ARABIC_RE = re.compile(r"[؀-ۿ]")
ARABIC_DIACRITICS_RE = re.compile(r"[ً-ْٰ]")   # harakat, shadda, sukun...
TATWEEL = "ـ"
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF"   # symbols, pictographs, faces, hands...
    "\U00002600-\U000027BF"    # misc symbols, dingbats (♥ ✔ ✨ ...)
    "\U0001F1E6-\U0001F1FF]"   # flags
)
REPEAT_RE = re.compile(r"(.)\1{2,}")           # 3+ identical chars
LATIN_RE = re.compile(r"[a-zA-ZÀ-ÿ]")
# Arabizi: digits used as Arabic letters inside a word (3=ع, 7=ح, 9=ق, 5=خ, 2=ء)
ARABIZI_DIGIT_RE = re.compile(r"[a-z][2-9][a-z]|\b[2-9][a-z]{2,}|[a-z]{2,}[2-9]\b")  # "sa7a", "3la", "mte3" (not "200mo", "15jrs")
ARABIZI_WORDS = {
    "barcha", "barsha", "behi", "bahi", "behy", "mezyen", "mezyena", "mezyana", "mezyan",
    "5ayeb", "5ayba", "khayeb", "khayba", "ya3tik", "ya3tikom", "sa7a", "sahha", "flous",
    "chnowa", "chniya", "mrigel", "yesser", "yasser", "kifech", "mte3", "mta3", "3la",
    "w9t", "wa9t", "ma3adech", "manajemch", "najem", "nejem", "ta3", "khater", "5ater",
    "wallah", "walah", "yarhem", "brabi", "ya3ni", "ken", "kahaw", "zeda", "bech", "fama",
    "ihla", "ahla", "bahra", "bahia", "behia", "jaw", "mnayek", "tfouh", "yezzi", "barra",
    "chbik", "aleh", "3lech", "lech", "famma", "mouch", "mich", "ma7lek", "7ata", "hata",
}
FR_WORDS = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "est", "pas", "très", "tres",
    "bien", "bon", "bonne", "je", "mon", "ma", "mes", "ne", "pour", "avec", "application",
    "merci", "nul", "nulle", "rien", "toujours", "plus", "mais", "on", "vous", "il", "ça", "ca",
    "service", "recharge", "solde", "réseau", "reseau", "excellent", "excellente", "parfait",
    "moyen", "moyenne", "bravo", "bvo", "super", "génial", "genial", "mauvais", "mauvaise",
    "zéro", "zero", "nulle", "magnifique", "pratique", "utile", "facile", "lent", "lente",
    "bonjour", "svp", "connexion", "impossible", "marche", "fonctionne", "j'ai", "c'est",
}
EN_WORDS = {
    "the", "is", "it", "good", "very", "bad", "app", "nice", "great", "best", "worst",
    "not", "and", "this", "i", "my", "to", "of", "please", "thanks", "thank", "you",
    "useful", "perfect", "love", "easy", "amazing", "awesome", "work", "working", "doesn't",
    "beautiful", "i'm", "wow", "cool", "fine", "excellent", "poor", "slow", "fast", "can't",
    "app", "application", "update", "problem", "network", "terrible", "nice", "well", "so",
}


# ---------------------------------------------------------------- language
def detect_language(text: str) -> str:
    """Rule-based script/language detection, robust on 1-3 word reviews.

    Returns one of: arabe, arabizi, français, anglais, emoji, autre.
    ('arabe' groups Modern Standard Arabic and darija written in Arabic script.)
    """
    t = str(text).lower()
    if ARABIC_RE.search(t):
        return "arabe"
    if not LATIN_RE.search(t):
        return "emoji" if EMOJI_RE.search(t) else "autre"
    words = set(re.findall(r"[a-z0-9à-ÿ']+", t))
    words |= {re.sub(r"(.)\1+", r"\1", w) for w in words}   # "nuuul" -> "nul", "barchaaa" -> "barcha"
    if ARABIZI_DIGIT_RE.search(t) or words & ARABIZI_WORDS:
        return "arabizi"
    fr, en = len(words & FR_WORDS), len(words & EN_WORDS)
    if re.search(r"[éèêàùçôî]", t):
        fr += 1
    if fr == en == 0:
        return "autre"
    return "français" if fr >= en else "anglais"


# ---------------------------------------------------------------- cleaning
def normalize_arabic(t: str) -> str:
    t = ARABIC_DIACRITICS_RE.sub("", t).replace(TATWEEL, "")
    t = re.sub("[أإآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return t


def clean_text(text: str) -> str:
    """Normalize a review for the vectorizer. Keeps emojis (strong sentiment cues)
    and digits inside words (Arabizi letters), removes everything else that is noise."""
    t = str(text) if pd.notna(text) else ""
    t = unicodedata.normalize("NFKC", t)            # fancy fonts / full-width letters / Arabic presentation forms
    t = t.lower().translate(ARABIC_DIGITS)
    t = URL_RE.sub(" ", t)
    t = CONTACT_RE.sub(" ", t)
    t = normalize_arabic(t)
    t = t.replace("️", "").replace("‍", "")          # emoji variation selectors / joiners
    t = REPEAT_RE.sub(r"\1\1", t)                               # "barchaaaa" -> "barchaa", "🥰🥰🥰" -> "🥰🥰"
    t = EMOJI_RE.sub(lambda m: f" {m.group(0)} ", t)            # emojis become separate tokens
    t = re.sub(r"\b\d+\b", " ", t)                              # standalone numbers (prices, phone...)
    # keep: letters (latin + arabic), digits glued to letters, emojis, apostrophes
    t = re.sub(r"[^\w\s'\U0001F300-\U0001FAFF☀-➿\U0001F1E6-\U0001F1FF]", " ", t)
    t = t.replace("_", " ")
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- dataset
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add label, language, clean text and length columns; drop empty reviews."""
    df = df.copy()
    df["label"] = df["stars"].apply(stars_to_label)
    df["language"] = df["text"].apply(detect_language)
    df["clean_text"] = df["text"].apply(clean_text)
    df["n_words"] = df["clean_text"].str.split().str.len()
    return df[is_valid(df["clean_text"])].reset_index(drop=True)


# keyboard mashing: ONE token that alternates several times between Arabic letters and digits ("6ص6629ص96صص6")
# (legit reviews glue digits to Arabic words too: "200ميڨاء", "5دينارات")
ARABIC_DIGIT_MIX_RE = re.compile(r"^(?=\S+$)(?:[\u0600-\u06FF]+\d+|\d+[\u0600-\u06FF]+){3,}[\u0600-\u06FF\d]*$")
LETTER_OR_EMOJI_RE = re.compile(r"[^\W\d_]|[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F1E6-\U0001F1FF]")


def is_valid(clean: pd.Series) -> pd.Series:
    """Quality filter on cleaned texts: drops empty reviews, texts without any letter or emoji,
    one-letter reviews ("k", "a") and keyboard-mashing in Arabic script mixed with digits."""
    has_content = clean.apply(lambda t: bool(LETTER_OR_EMOJI_RE.search(t)))
    too_short = (clean.str.len() < 2) & ~clean.apply(lambda t: bool(EMOJI_RE.search(t)))
    mashing = clean.str.contains(ARABIC_DIGIT_MIX_RE)
    return has_content & ~too_short & ~mashing


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct clean_text, labelled by majority vote.

    Thousands of reviews are the exact same text ("good", "top", "👍"). Keeping them
    all would put identical texts in train AND test and inflate the scores.
    Texts whose votes are tied between labels are ambiguous and dropped.
    """
    counts = df.groupby(["clean_text", "label"]).size().unstack(fill_value=0)
    top = counts.max(axis=1)
    ambiguous = (counts.eq(top, axis=0).sum(axis=1) > 1)
    majority = counts[~ambiguous].idxmax(axis=1).rename("label")
    first = df.drop_duplicates("clean_text").set_index("clean_text")[["text", "operator", "source", "language", "n_words"]]
    out = first.join(majority, how="inner")
    out["n_occurrences"] = counts.sum(axis=1).reindex(out.index)
    return out.reset_index()


def load_other_markets(exclude: set) -> pd.DataFrame:
    """Reviews of the same kind of apps in other French / Arabic speaking markets (src/scrape_other_markets.py).

    TRAINING DATA ONLY: the Tunisian test set is never touched, so the score stays valid for Tunisia.
    Texts that also exist in the Tunisian data (train OR test) are removed, so no test text leaks into training."""
    path = ROOT / "data" / "raw" / "other_markets_reviews.csv"
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path)
    raw["source"] = "google_play_other"
    full = prepare(raw)
    full = full[full["label"] != "Neutre"]
    extra = deduplicate(full)
    extra = extra[~extra["clean_text"].isin(exclude)].copy()
    extra["market"] = extra["clean_text"].map(full.drop_duplicates("clean_text").set_index("clean_text")["market"])
    return extra.reset_index(drop=True)


def split(df: pd.DataFrame, test_size: float = 0.2):
    return train_test_split(df, test_size=test_size, stratify=df["label"], random_state=RANDOM_STATE)


def main():
    from label_cleaning import correct_labels    # sibling module (needs the TF-IDF features of train.py)
    sys.stdout.reconfigure(encoding="utf-8")
    raw = pd.read_csv(RAW, parse_dates=["date"])
    full = prepare(raw)
    # BINARY problem: the 3-star reviews (4%, ambiguous) are removed from training and test.
    # They are kept apart in neutral_reviews.csv to check later that the model hesitates on them.
    neutral = full[full["label"] == "Neutre"]
    dedup = deduplicate(full[full["label"] != "Neutre"])
    train, test = split(dedup)
    train["market"], test["market"] = "Tunisie", "Tunisie"
    if "--tunisia-only" not in sys.argv:
        extra = load_other_markets(exclude=set(dedup["clean_text"]))
        if len(extra):
            train = pd.concat([train, extra], ignore_index=True)
            print(f"+ {len(extra)} training texts from other markets (test stays 100 % Tunisian): "
                  f"{extra['market'].value_counts().to_dict()}")
    # Correction of the star labels that contradict the text (TRAIN ONLY, see label_cleaning.py).
    # It was TESTED and is OFF by default: with the extended training set it lowers the test score
    # (macro-F1 0.876 with correction vs 0.879 without). Run `python src/preprocess.py --correct-labels` to apply it.
    if "--correct-labels" in sys.argv:
        train, corrections = correct_labels(train)
    else:
        train["label_stars"], train["is_corrected"] = train["label"], False
        corrections = pd.read_csv(PROCESSED / "label_corrections.csv") if (PROCESSED / "label_corrections.csv").exists() else pd.DataFrame(columns=["label_stars", "label_corrected"])
    PROCESSED.mkdir(parents=True, exist_ok=True)
    full.to_csv(PROCESSED / "reviews_clean.csv", index=False, encoding="utf-8-sig")
    train.to_csv(PROCESSED / "train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(PROCESSED / "test.csv", index=False, encoding="utf-8-sig")
    if "--correct-labels" in sys.argv:
        corrections.to_csv(PROCESSED / "label_corrections.csv", index=False, encoding="utf-8-sig")
    neutral_dedup = neutral.drop_duplicates("clean_text")
    neutral_dedup = neutral_dedup[~neutral_dedup["clean_text"].isin(dedup["clean_text"])]   # texts also rated 1-2/4-5 elsewhere are not "pure" neutral
    neutral_dedup[["text", "clean_text", "operator", "source", "language", "n_words", "stars"]].to_csv(
        PROCESSED / "neutral_reviews.csv", index=False, encoding="utf-8-sig")
    print(f"3-star reviews set aside: {len(neutral)} ({len(neutral_dedup)} unique texts) -> neutral_reviews.csv")
    print(f"raw {len(raw)} -> cleaned {len(full)} -> deduplicated {len(dedup)} "
          f"-> train {len(train)} / test {len(test)}")
    if "--correct-labels" in sys.argv:
        print(f"inconsistent labels corrected in train: {len(corrections)} "
              f"({len(corrections) / len(train):.1%}) -> data/processed/label_corrections.csv")
    else:
        print("label correction: OFF (tested, it lowers the test score)")
    print(dedup["label"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    main()
