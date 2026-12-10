"""Scrape Google Play reviews of the 3 Tunisian telecom operators' customer apps.

Google Play returns a different set of reviews depending on the `lang` parameter
(fr / ar / en give disjoint sets), so every app is scraped once per language and
the results are de-duplicated on reviewId.

Usage:
    python src/scrape_playstore.py                 # all reviews
    python src/scrape_playstore.py --max 2000      # cap per app and language (quick test)

Output: data/raw/playstore_reviews.csv
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from google_play_scraper import Sort, reviews

APPS = {
    "Orange": "com.orange.myorange.otn",                     # Orange Max it - Tunisie
    "Ooredoo": "tn.com.tunisiana.android.maTunisiana",       # My Ooredoo Tunisie
    "Tunisie Telecom": "com.tunisietelecom.selfcare",        # My TT
}
# Secondary apps of the same operators (smaller volume, same kind of customer review)
EXTRA_APPS = {
    "Ooredoo": ["com.pordealerapp", "com.walletii.tn.app"],                                   # Ooredoo Express, walletii
    "Tunisie Telecom": ["tn.walkandwin", "tn.educanet.balloumi", "tn.tunisietelecom.ttsport"],  # Walk & Win, TawerByTT, TT Sport
    "Orange": ["tn.odc.convention"],                                                           # Mes conventions Orange Tunisie
}
# Google Play returns a different set of reviews per language: fr/ar/en hold most of them,
# the other languages add a few hundred reviews written by tourists / expatriates.
LANGS = ["fr", "ar", "en", "de", "it", "es", "tr", "pt", "ru", "nl"]
COUNTRY = "tn"
BATCH = 200          # max reviews per request accepted by Google Play
PAUSE = 1.0          # seconds between requests, to stay polite

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "playstore_reviews.csv"


def scrape_app(operator: str, app_id: str, lang: str, max_reviews: int | None, country: str = COUNTRY) -> list[dict]:
    rows, token = [], None
    while True:
        try:
            batch, token = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST,
                                   count=BATCH, continuation_token=token)
        except Exception as e:  # network hiccup: retry once, then stop this app/lang
            print(f"    error ({e}), retrying in 5s...")
            time.sleep(5)
            try:
                batch, token = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST,
                                       count=BATCH, continuation_token=token)
            except Exception as e2:
                print(f"    giving up on {operator}/{lang}: {e2}")
                break
        if not batch:
            break
        for r in batch:
            rows.append({
                # user names and avatars are deliberately NOT kept (personal data)
                "review_id": r["reviewId"],
                "operator": operator,
                "app_id": app_id,
                "lang_query": lang,
                "text": r["content"],
                "stars": r["score"],
                "date": r["at"],
                "thumbs_up": r["thumbsUpCount"],
                "app_version": r.get("reviewCreatedVersion"),
                "has_reply": r.get("replyContent") is not None,
            })
        print(f"    {operator}/{lang}: {len(rows)} reviews", flush=True)
        if max_reviews and len(rows) >= max_reviews:
            rows = rows[:max_reviews]
            break
        if token is None or token.token is None:
            break
        time.sleep(PAUSE)
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=None, help="max reviews per app and language")
    parser.add_argument("--append", action="store_true",
                        help="keep the reviews already in the output file and only add the new ones")
    args = parser.parse_args()

    targets = [(op, app) for op, app in APPS.items()]
    targets += [(op, app) for op, apps in EXTRA_APPS.items() for app in apps]
    all_rows = []
    for operator, app_id in targets:
        for lang in LANGS:
            print(f"Scraping {operator} {app_id} [{lang}]...")
            all_rows += scrape_app(operator, app_id, lang, args.max)

    df = pd.DataFrame(all_rows)
    if args.append and OUT.exists():
        df = pd.concat([pd.read_csv(OUT), df], ignore_index=True)
    before = len(df)
    df = df.drop_duplicates(subset="review_id")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")

    print(f"\nTotal: {before} rows, {len(df)} unique reviews -> {OUT}")
    print(df.groupby(["operator", "lang_query"]).size().unstack(fill_value=0))
    print("\nStars distribution:\n", df["stars"].value_counts().sort_index())


if __name__ == "__main__":
    main()
