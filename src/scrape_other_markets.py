"""Scrape Google Play reviews of the customer apps of the SAME operators (or similar telecoms) in other
French / Arabic speaking markets, to get far more TRAINING data than the Tunisian market alone offers.

Why: the Tunisian apps are almost exhausted (32k reviews). Orange Max it, My Ooredoo, etc. exist in other
countries with the same kind of reviews (same French / Arabic / darija-like language, same topics: recharge,
network, app bugs). These reviews are used for TRAINING ONLY; the test set stays 100 % Tunisian
(see src/preprocess.py), so the evaluation remains honest for the Tunisian market.

Usage:
    python src/scrape_other_markets.py             # ~30-40 min
    python src/scrape_other_markets.py --max 3000  # quick test

Output: data/raw/other_markets_reviews.csv (same columns as playstore_reviews.csv + `market`)
Author names are NOT kept (personal data).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from scrape_playstore import scrape_app

# (operator label, app id, Google Play country, market name)
APPS = [
    ("Orange", "com.orange.myorange.oci", "ci", "Côte d'Ivoire"),
    ("Orange", "com.orange.myorange.osn", "sn", "Sénégal"),
    ("Orange", "com.orange.myorange.ojo", "jo", "Jordanie"),
    ("Orange", "com.orange.meditel.mediteletmoi", "ma", "Maroc"),
    ("Orange", "com.orange.myorange.ogn", "gn", "Guinée"),
    ("Orange", "com.oml.dsi.orangemobile", "ml", "Mali"),
    ("Ooredoo", "com.algeria.selfcare.app.android", "dz", "Algérie"),
    ("Mobilis", "dz.mobilis.mcare", "dz", "Algérie"),
    ("inwi", "ma.inwi.win", "ma", "Maroc"),
    ("Maroc Telecom", "com.MT.selfCare", "ma", "Maroc"),
]
LANGS = ["fr", "ar", "en"]
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "other_markets_reviews.csv"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=12000, help="max reviews per app and language")
    args = parser.parse_args()
    rows = []
    for operator, app_id, country, market in APPS:
        for lang in LANGS:
            print(f"Scraping {operator} {app_id} [{market}/{lang}]...", flush=True)
            for r in scrape_app(operator, app_id, lang, args.max, country=country):
                r["market"] = market
                rows.append(r)
            # save as we go: a network failure must not lose everything
            pd.DataFrame(rows).drop_duplicates("review_id").to_csv(OUT, index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows).drop_duplicates("review_id")
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\nTotal: {len(df)} unique reviews -> {OUT}")
    print(df.groupby(["market", "operator"]).size())


if __name__ == "__main__":
    main()
