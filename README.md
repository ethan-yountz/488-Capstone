# 488 Capstone Review Scraper

This repo contains a reusable data collection script for the wearable health tech capstone. It collects public Trustpilot review text for multiple company pages and writes a CSV with blank human-labeling columns:

```csv
Review,Emotion,Sentiment,Topic
```

The script does not bypass anti-bot, CAPTCHA, rate-limit, login, or access controls. If Trustpilot blocks a public HTML request, use a Trustpilot API key or reduce the collection scope.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium
```

## Collect Reviews

Default wearable health tech URLs are stored in `trustpilot_urls.txt`.

```powershell
python scripts\scrape_trustpilot.py --urls-file trustpilot_urls.txt --max-pages 5 --output data\capstone_reviews.csv
```

To collect from explicit Trustpilot pages:

```powershell
python scripts\scrape_trustpilot.py --urls https://www.trustpilot.com/review/ouraring.com https://www.trustpilot.com/review/whoop.com --max-pages 3
```

To collect through the website without API access, use browser mode. It opens a visible browser, waits if Trustpilot asks for human verification, then paginates through the review pages:

```powershell
python scripts\scrape_trustpilot.py --source browser --urls https://www.trustpilot.com/review/ouraring.com --max-pages 300 --delay 3 --output datasets\oura_trustpilot_reviews.csv --verbose
```

Use `--max-pages 300` for Oura because the page currently shows about 4K reviews, which is roughly 200 pages at 20 reviews per page. Increase it if the review count grows. Trustpilot may require login after the first several pages; browser mode will pause so you can sign in manually, then it will retry the review page.

If you have a Trustpilot API key, the script can use the official public reviews endpoint instead of scraping HTML:

```powershell
$env:TRUSTPILOT_API_KEY = "your-api-key"
python scripts\scrape_trustpilot.py --source api --urls-file trustpilot_urls.txt --output data\capstone_reviews.csv
```

Add `--include-metadata` if you want source, brand/domain, stars, and date columns for auditing. Omit it when you need the exact four-column hand-labeling CSV.

If HTML mode stops with `Blocked or challenged`, use `--source browser`, use `--source api` with a Trustpilot API key, or parse locally saved HTML. You can pass repeated `--html-file path\to\page.html` arguments, or save pages into one folder and run:

```powershell
python scripts\scrape_trustpilot.py --html-dir datasets\saved_oura_pages --output datasets\oura_trustpilot_reviews.csv
```

For a full Oura export without API access, save every review page you are authorized to access as `.html` or `.htm` files in `datasets\saved_oura_pages`, then run the command above. The script sorts the saved files, removes duplicate review text, and writes blank human-label columns.

## Human Labeling Columns

Leave these columns blank until manually coded:

- `Emotion`: Joy, Love, Surprise, Gratitude, Relief, Hope, Anger, Frustration, Disappointment, Sadness
- `Sentiment`: Negative, Neutral, Positive
- `Topic`: Product, Customer Service

For the current plan, use one primary emotion per review unless the project instructions change.
