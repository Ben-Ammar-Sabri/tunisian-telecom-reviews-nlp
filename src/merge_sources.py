"""Merge the Google Play and App Store scrapes into one raw dataset.

Usage:
    python src/merge_sources.py

Output: data/raw/reviews.csv  (adds a `source` column: google_play / app_store)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SOURCES = {
    "google_play": RAW / "playstore_reviews.csv",
    "app_store": RAW / "appstore_reviews.csv",
}
OUT = RAW / "reviews.csv"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    frames = []
    for source, path in SOURCES.items():
        if not path.exists():
            print(f"missing {path.name}, skipped (run the matching scraper first)")
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        df["source"] = source
        frames.append(df)
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset="review_id")
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(df)} reviews -> {OUT}")
    print(df.groupby(["source", "operator"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
