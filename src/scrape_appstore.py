"""Scrape Apple App Store reviews (Tunisian storefront) of the 3 telecom operators' apps.

Uses Apple's public customer-reviews RSS feed (XML), parsed with BeautifulSoup.
The feed exposes at most 10 pages x 50 reviews per app and storefront.

Usage:
    python src/scrape_appstore.py

Output: data/raw/appstore_reviews.csv (same columns as playstore_reviews.csv)
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

APPS = {
    "Orange": 1146892088,            # Orange Max it - Tunisie
    "Ooredoo": 660201301,            # My Ooredoo Tunisie
    "Tunisie Telecom": 1351050951,   # My TT
}
COUNTRY = "tn"
MAX_PAGES = 10
PAUSE = 1.0
FEED = "https://itunes.apple.com/{country}/rss/customerreviews/page={page}/id={app_id}/sortby=mostrecent/xml"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "appstore_reviews.csv"


def parse_page(xml: bytes, operator: str, app_id: int) -> list[dict]:
    soup = BeautifulSoup(xml, "xml")
    rows = []
    for e in soup.find_all("entry"):
        rating = e.find("im:rating")
        if rating is None:          # the first <entry> describes the app itself, not a review
            continue
        title = e.find("title").get_text(strip=True) if e.find("title") else ""
        body = e.find("content", attrs={"type": "text"})
        body = body.get_text(strip=True) if body else ""
        version = e.find("im:version")
        votes = e.find("im:voteCount")
        rows.append({
            # author names are deliberately NOT kept (personal data)
            "review_id": f"ios_{e.find('id').get_text(strip=True)}",
            "operator": operator,
            "app_id": str(app_id),
            "lang_query": COUNTRY,
            # App Store reviews have a title + body: both carry sentiment
            "text": f"{title}. {body}" if title and body else (body or title),
            "stars": int(rating.get_text()),
            "date": e.find("updated").get_text(strip=True),
            "thumbs_up": int(votes.get_text()) if votes else 0,
            "app_version": version.get_text(strip=True) if version else None,
            "has_reply": None,      # not exposed by the feed
        })
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    all_rows = []
    for operator, app_id in APPS.items():
        n = 0
        for page in range(1, MAX_PAGES + 1):
            r = requests.get(FEED.format(country=COUNTRY, page=page, app_id=app_id), timeout=30)
            if r.status_code != 200:
                break
            rows = parse_page(r.content, operator, app_id)
            if not rows:
                break
            all_rows += rows
            n += len(rows)
            time.sleep(PAUSE)
        print(f"{operator}: {n} reviews")

    df = pd.DataFrame(all_rows).drop_duplicates(subset="review_id")
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\nTotal: {len(df)} reviews -> {OUT}")
    print("Stars distribution:\n", df["stars"].value_counts().sort_index())


if __name__ == "__main__":
    main()
