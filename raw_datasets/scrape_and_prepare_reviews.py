"""
scrape_and_prepare_binary_sentiment.py

Steps:
1) Scrape reviews for multiple apps and save all_app_reviews.csv
2) Keep only ratings 1,2 (Negative) and 4,5 (Positive)
   → Save labeled_reviews.csv (columns: review, sentiment)
3) Remove duplicates (based on review & sentiment)
   → Save deduped_reviews.csv
4) Balance dataset by downsampling to the smallest class
   → Save balanced_reviews.csv
"""

import time
import random
from google_play_scraper import reviews, Sort
import pandas as pd
from tqdm import tqdm

# ---------------- CONFIG ----------------
APP_IDS = [
    "com.facebook.katana",
    "com.instagram.android",
    "com.zhiliaoapp.musically",
    "org.telegram.messenger",
    "com.google.android.youtube",
    "com.amazon.mShop.android.shopping",
    "com.google.android.apps.walletnfcrel",
    "com.ubercab",
    "us.zoom.videomeetings",
    "com.duolingo",
    "com.truecaller",
    "com.dts.freefireth",
    "com.tencent.ig",
    "com.android.chrome",
    "com.global.foodpanda.android",
    "com.udemy.android",
    "com.piriform.ccleaner",
    "com.lenovo.anyshare.gps",
    "com.airbnb.android",
    "com.snapchat.android"
]

NUM_REVIEWS_PER_APP = 1000
LANG = "en"
COUNTRY = "us"
BATCH_SIZE = 100
SLEEP_BETWEEN_APPS = (1.0, 3.0)
RANDOM_STATE = 42

# Output filenames
ALL_REVIEWS_CSV = "all_app_reviews.csv"
LABELED_CSV = "labeled_reviews.csv"
DEDUPED_CSV = "deduped_reviews.csv"
BALANCED_CSV = "balanced_reviews.csv"
# ---------------------------------------

def scrape_reviews_for_app(app_id, num_reviews=1000, lang='en', country='us', batch_size=100):
    """Scrape reviews for a given app and return as DataFrame."""
    all_reviews = []
    count = 0
    continuation_token = None

    while count < num_reviews:
        n = min(batch_size, num_reviews - count)
        try:
            result, continuation_token = reviews(
                app_id,
                lang=lang,
                country=country,
                sort=Sort.MOST_RELEVANT,
                count=n,
                continuation_token=continuation_token
            )
        except Exception as e:
            print(f"[WARN] Error scraping {app_id}: {e}")
            break

        if not result:
            break

        all_reviews.extend(result)
        count += len(result)

        if continuation_token is None:
            break

    if not all_reviews:
        return pd.DataFrame(columns=["app_id", "userName", "score", "at", "review"])

    df = pd.DataFrame(all_reviews)
    df = df.rename(columns={"content": "review"})
    df["app_id"] = app_id
    return df[["app_id", "userName", "score", "at", "review"]]

def step1_scrape_all(app_ids, num_reviews_each):
    """Step 1: Scrape all apps."""
    print("STEP 1 — Scraping all app reviews...")
    all_dfs = []
    for app in tqdm(app_ids):
        df_app = scrape_reviews_for_app(app, num_reviews=num_reviews_each, lang=LANG, country=COUNTRY, batch_size=BATCH_SIZE)
        df_app["review"] = df_app["review"].astype(str).str.strip()
        all_dfs.append(df_app)
        time.sleep(random.uniform(*SLEEP_BETWEEN_APPS))

    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_csv(ALL_REVIEWS_CSV, index=False)
    print(f"[DONE] Saved all reviews → {ALL_REVIEWS_CSV} ({len(final_df)} rows)")
    return final_df

def step2_label_binary(all_reviews_df):
    """Step 2: Keep only positive (4,5) and negative (1,2) reviews."""
    print("STEP 2 — Labeling reviews (Positive / Negative)...")
    df = all_reviews_df.copy()
    df = df[df["score"].isin([1, 2, 4, 5])]  # Keep only these ratings
    df["sentiment"] = df["score"].apply(lambda x: "negative" if x in [1, 2] else "positive")
    df = df[["review", "sentiment"]].dropna()
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"].str.len() > 0]
    df.to_csv(LABELED_CSV, index=False)
    print(f"[DONE] Saved labeled binary dataset → {LABELED_CSV} ({len(df)} rows)")
    return df

def step3_deduplicate(labeled_df):
    """Step 3: Remove duplicates."""
    print("STEP 3 — Removing duplicates...")
    before = len(labeled_df)
    df = labeled_df.drop_duplicates(subset=["review", "sentiment"], keep="first").reset_index(drop=True)
    after = len(df)
    df.to_csv(DEDUPED_CSV, index=False)
    print(f"[DONE] Removed {before - after} duplicates → {DEDUPED_CSV} ({after} rows)")
    return df

def step4_balance(deduped_df):
    """Step 4: Balance dataset by downsampling."""
    print("STEP 4 — Balancing dataset (downsampling to smallest class)...")
    counts = deduped_df["sentiment"].value_counts()
    print("Before balancing:", counts.to_dict())
    min_count = counts.min()

    dfs = []
    for label, group in deduped_df.groupby("sentiment"):
        dfs.append(group.sample(n=min_count, random_state=RANDOM_STATE))

    balanced_df = pd.concat(dfs, ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
    balanced_df.to_csv(BALANCED_CSV, index=False)
    print("After balancing:", balanced_df["sentiment"].value_counts().to_dict())
    print(f"[DONE] Saved balanced dataset → {BALANCED_CSV} ({len(balanced_df)} rows)")
    return balanced_df

def main():
    all_reviews = step1_scrape_all(APP_IDS, NUM_REVIEWS_PER_APP)
    labeled = step2_label_binary(all_reviews)
    deduped = step3_deduplicate(labeled)
    balanced = step4_balance(deduped)
    print("✅ All steps completed successfully!")

if __name__ == "__main__":
    main()
