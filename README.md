# 488 Capstone — Wearable Health Tech Review Analysis

Comparative study of AI vs. human annotation for customer reviews of wearable health technology brands (Oura, Garmin, Whoop, RingConn, Hume Health). Reviews are scraped from Trustpilot, labeled across three dimensions, and evaluated against a human-consensus holdout set.

---

## Project Structure

```
datasets/
  master.csv                          # Full scraped dataset (15,916 reviews)
  master_holdout.csv                  # Human-consensus holdout set (731 reviews, ≥2/3 agreement)
  master_holdout_blank_labels.csv     # Holdout with labels stripped (for AI input)
  sonnet_all_reviews_blank.csv        # Full dataset with blank label columns (AI input)
  sonnet_all_reviews_labeled.csv      # Full dataset labeled by Claude Haiku 4.5 (15,878 rows)
  sonnet_final_llm_dataset_blank.csv  # Subset used for final LLM evaluation
  ai_labeled/                         # Label outputs from each model evaluated
  human_labeled/                      # Per-reviewer raw label exports
  evaluation/                         # Precision/recall/F1 metrics per model

scripts/
  scrape_trustpilot.py        # Collects reviews from Trustpilot (HTML, browser, or API)
  build_master_holdout.py     # Builds consensus holdout from human reviewer CSVs
  label_all_reviews.py        # Labels reviews via Anthropic API (resumable, checkpointed)
  evaluate_ai_labels.py       # Evaluates AI labels against human-consensus holdout
  build_final_csv.py          # Merges progress JSON into final labeled CSV
```

---

## Label Schema

Each review is labeled across three dimensions:

| Column | Allowed Values |
|---|---|
| **Emotion** | Joy, Love, Surprise, Gratitude, Relief, Hope, Anger, Frustration, Disappointment, Sadness |
| **Sentiment** | Positive, Neutral, Negative |
| **Topic** | Product, Customer Service |

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
```

---

## Scraping Reviews

Default brand URLs are in `trustpilot_urls.txt`. Browser mode handles Trustpilot's bot detection:

```powershell
python scripts\scrape_trustpilot.py --source browser \
  --urls https://www.trustpilot.com/review/ouraring.com \
  --max-pages 300 --delay 3 \
  --output datasets\oura_trustpilot_reviews.csv --verbose
```

Use `--source api` with `$env:TRUSTPILOT_API_KEY` set if you have a Trustpilot API key.

---

## AI Labeling

Labels all reviews via the Anthropic API with checkpoint/resume support:

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python -u scripts\label_all_reviews.py
```

Features: prompt caching, batch processing (200 reviews/call), atomic JSON checkpoints, automatic resume on restart. Output: `datasets/sonnet_all_reviews_labeled.csv`.

After the run completes, rebuild the final CSV (drops any unfixable blank rows):

```powershell
python scripts\build_final_csv.py
```

---

## Building the Holdout Set

Aggregates human reviewer CSVs from `datasets/human_labeled/` into a consensus holdout requiring ≥2/3 agreement per label:

```powershell
python scripts\build_master_holdout.py
```

---

## Evaluating AI Labels

Compares any AI-labeled CSV against the human-consensus holdout by `Review_ID`:

```powershell
python scripts\evaluate_ai_labels.py \
  --ai-file datasets\ai_labeled\<model_output>.csv \
  --holdout datasets\master_holdout.csv
```

Outputs per-class precision, recall, and F1 for Emotion, Sentiment, and Topic.
