"""Label all reviews in sonnet_all_reviews_blank.csv using Claude Sonnet via the Anthropic API.

Usage:
    python scripts/label_all_reviews.py

Requirements:
    pip install anthropic
    Set ANTHROPIC_API_KEY in your environment or a .env file.

The script:
  - Reads datasets/sonnet_all_reviews_blank.csv
  - Labels Emotion, Sentiment, Topic for every row via Claude Sonnet
  - Writes datasets/sonnet_all_reviews_labeled.csv
  - Resumes automatically from the last completed row (checkpoint-safe)
  - Retries transient API errors with exponential back-off
"""

from __future__ import annotations

import csv
import os
import sys
import time
import json
import re
import argparse
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_CSV    = Path("datasets/sonnet_all_reviews_blank.csv")
OUTPUT_CSV   = Path("datasets/sonnet_all_reviews_labeled.csv")
PROGRESS_JSON = Path("datasets/sonnet_all_reviews_labeled.progress.json")

MODEL          = "claude-sonnet-4-6"   # Claude Sonnet 4.6
BATCH_SIZE     = 200                   # reviews per API call
REVIEW_CHAR_LIMIT = 800               # truncate reviews beyond this (90.9% fit fully)
MAX_RETRIES    = 5
RETRY_BASE_SEC = 2.0
REQUEST_DELAY  = 0.25                  # seconds between calls (rate-limit headroom)

VALID_EMOTIONS   = {"Joy", "Love", "Surprise", "Gratitude", "Relief",
                    "Hope", "Anger", "Frustration", "Disappointment", "Sadness"}
VALID_SENTIMENTS = {"Positive", "Neutral", "Negative"}
VALID_TOPICS     = {"Product", "Customer Service"}

LABEL_COLUMNS = ("Emotion", "Sentiment", "Topic")

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a precise annotation assistant for customer review analysis.

Label each review using EXACTLY these allowed values:

EMOTION (pick ONE):
Joy, Love, Surprise, Gratitude, Relief, Hope, Anger, Frustration, Disappointment, Sadness

SENTIMENT (pick ONE):
Positive, Neutral, Negative

TOPIC (pick ONE):
Product, Customer Service

Definitions:
- Emotion: choose the single strongest emotional signal (Joy=happiness/delight,
  Love=strong affection/deep attachment, Surprise=unexpectedness/shock,
  Gratitude=thankfulness/appreciation, Relief=concern reduced,
  Hope=optimism about future, Anger=outrage/fury,
  Frustration=irritation/annoyance/exasperation,
  Disappointment=unmet expectations/letdown, Sadness=sorrow/discouragement).
- Sentiment: Positive=overall favorable, Negative=overall unfavorable,
  Neutral=mixed or balanced without clear direction.
- Topic: Product=device quality/app/battery/sensors/comfort/accuracy/features/
  subscription/usability/setup/performance/durability/design/value;
  Customer Service=support interactions/refunds/returns/warranty handling/
  shipping help/account help/responsiveness/communication with company reps.

Rules:
- If both product and service appear, choose whichever is the MAIN focus.
- Output ONLY valid JSON — no prose, no markdown, no code fences.
- Use the exact spelling from the allowed lists above.
"""

BATCH_USER_TEMPLATE = """\
Classify each review. Return a JSON array of arrays: [id, Emotion, Sentiment, Topic].
One inner array per review, same order as input. Preserve id values exactly.

{reviews_text}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_anthropic():
    try:
        import anthropic
        return anthropic
    except ImportError:
        sys.exit(
            "ERROR: 'anthropic' package not found.\n"
            "Install it with:  pip install anthropic\n"
            "Then set ANTHROPIC_API_KEY in your environment."
        )


def get_client(anthropic_mod):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        # Try loading from a .env file in the project root
        env_path = Path(".env")
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.startswith("ANTHROPIC_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not api_key:
        sys.exit(
            "ERROR: ANTHROPIC_API_KEY is not set.\n"
            "Export it in your shell:  set ANTHROPIC_API_KEY=sk-ant-...\n"
            "or create a .env file with:  ANTHROPIC_API_KEY=sk-ant-..."
        )
    return anthropic_mod.Anthropic(api_key=api_key)


def normalize_label(value: str, valid_set: set[str]) -> str:
    """Case-insensitive match; return canonical form or empty string."""
    v = value.strip()
    if v in valid_set:
        return v
    lower = v.lower()
    for canonical in valid_set:
        if canonical.lower() == lower:
            return canonical
    # Partial match for "Customer Service" vs "Customer"
    for canonical in valid_set:
        if lower in canonical.lower() or canonical.lower() in lower:
            return canonical
    return ""


def parse_batch_response(raw: str, ids: list[str]) -> dict[str, dict]:
    """Parse compact array-of-arrays response [[id, Emotion, Sentiment, Topic], ...].
    Falls back to object format if needed."""
    text = re.sub(r"```[a-z]*", "", raw).strip()
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON array found in response:\n{raw[:500]}")
    items = json.loads(match.group())
    result = {}
    for item in items:
        if isinstance(item, list) and len(item) >= 4:
            # Compact format: [id, Emotion, Sentiment, Topic]
            rid       = str(item[0]).strip()
            emotion   = normalize_label(str(item[1]), VALID_EMOTIONS)
            sentiment = normalize_label(str(item[2]), VALID_SENTIMENTS)
            topic     = normalize_label(str(item[3]), VALID_TOPICS)
        elif isinstance(item, dict):
            # Fallback: object format
            rid       = str(item.get("id", "")).strip()
            emotion   = normalize_label(str(item.get("Emotion",   "")), VALID_EMOTIONS)
            sentiment = normalize_label(str(item.get("Sentiment", "")), VALID_SENTIMENTS)
            topic     = normalize_label(str(item.get("Topic",     "")), VALID_TOPICS)
        else:
            continue
        result[rid] = {"Emotion": emotion, "Sentiment": sentiment, "Topic": topic}
    for rid in ids:
        if rid not in result:
            result[rid] = {"Emotion": "", "Sentiment": "", "Topic": ""}
    return result


def call_api_with_retry(client, reviews_batch: list[dict]) -> dict[str, dict]:
    """Call the Anthropic API for a batch; retry on transient errors.

    The system prompt is marked with cache_control so Anthropic caches it
    server-side after the first call — subsequent calls pay ~10% of normal
    input token cost for the system prompt instead of full price every time.
    """
    ids = [r["Review_ID"] for r in reviews_batch]
    # Plain-text input: one line per review, truncated to REVIEW_CHAR_LIMIT.
    # Avoids JSON key overhead (~6 tokens/review) and cuts long reviews.
    lines = []
    for r in reviews_batch:
        text = r["Review"]
        if len(text) > REVIEW_CHAR_LIMIT:
            text = text[:REVIEW_CHAR_LIMIT] + "…"
        lines.append(f"{r['Review_ID']}: {text}")
    user_content = BATCH_USER_TEMPLATE.format(reviews_text="\n\n".join(lines))

    # System prompt with prompt caching enabled
    system_with_cache = [
        {
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }
    ]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=system_with_cache,
                messages=[{"role": "user", "content": user_content}],
                extra_headers={"anthropic-beta": "prompt-caching-2024-07-31"},
            )
            raw = response.content[0].text
            # Log cache hit stats when available
            usage = getattr(response, "usage", None)
            if usage and getattr(usage, "cache_read_input_tokens", 0):
                cache_read = usage.cache_read_input_tokens
                cache_write = getattr(usage, "cache_creation_input_tokens", 0)
                if cache_write:
                    print(f"    [cache] Written: {cache_write} tokens")
                elif cache_read:
                    print(f"    [cache] Hit: {cache_read} tokens saved")
            return parse_batch_response(raw, ids)
        except Exception as exc:
            wait = RETRY_BASE_SEC * (2 ** (attempt - 1))
            print(f"  [attempt {attempt}/{MAX_RETRIES}] Error: {exc}. Retrying in {wait:.1f}s…")
            time.sleep(wait)

    print(f"  WARNING: All retries exhausted for batch {ids[0]}–{ids[-1]}. Leaving blank.")
    return {rid: {"Emotion": "", "Sentiment": "", "Topic": ""} for rid in ids}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Label all reviews via Claude Sonnet.")
    parser.add_argument("--input",  default=str(INPUT_CSV),  help="Input CSV path")
    parser.add_argument("--output", default=str(OUTPUT_CSV), help="Output CSV path")
    parser.add_argument("--batch",  type=int, default=BATCH_SIZE, help="Reviews per API call")
    parser.add_argument("--model",  default=MODEL, help="Claude model slug")
    args = parser.parse_args()

    input_path  = Path(args.input)
    output_path = Path(args.output)
    batch_size  = args.batch
    model_slug  = args.model

    if not input_path.exists():
        sys.exit(f"ERROR: Input file not found: {input_path}")

    anthropic_mod = load_anthropic()
    client = get_client(anthropic_mod)

    # ------------------------------------------------------------------
    # Read input
    # ------------------------------------------------------------------
    print(f"Reading {input_path} …")
    with input_path.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    total = len(rows)
    print(f"  {total} reviews loaded.")

    # Ensure label columns exist in fieldnames
    for col in LABEL_COLUMNS:
        if col not in fieldnames:
            fieldnames.append(col)

    # ------------------------------------------------------------------
    # Resume support: read the JSON progress file (avoids CSV encoding
    # issues that caused re-reads to find 0 labeled rows).
    # The progress file stores {Review_ID: {Emotion, Sentiment, Topic}}.
    # ------------------------------------------------------------------
    already_labeled: set[str] = set()
    existing_labels: dict[str, dict] = {}
    progress_path = Path(str(output_path).replace(".csv", ".progress.json"))
    if progress_path.exists():
        with progress_path.open(encoding="utf-8") as f:
            existing_labels = json.load(f)
        # Only count rows that have all 3 non-empty labels as done
        already_labeled = {
            rid for rid, v in existing_labels.items()
            if all(v.get(c, "").strip() for c in LABEL_COLUMNS)
        }
        blank_in_progress = len(existing_labels) - len(already_labeled)
        print(f"  Resuming — {len(already_labeled)} rows already labeled"
              + (f" ({blank_in_progress} blank entries will be retried)." if blank_in_progress else "."))
    else:
        print(f"  No progress file found — starting fresh.")

    # ------------------------------------------------------------------
    # Identify rows that still need labeling
    # ------------------------------------------------------------------
    to_label = [r for r in rows if r["Review_ID"] not in already_labeled]
    print(f"  {len(to_label)} rows to label with model={model_slug}, batch={batch_size}.")

    # ------------------------------------------------------------------
    # Label in batches
    # ------------------------------------------------------------------
    # Seed labeled_map with previously completed labels merged into input rows
    labeled_map: dict[str, dict] = {}
    for r in rows:
        rid = r["Review_ID"]
        if rid in existing_labels:
            merged = dict(r)
            merged.update(existing_labels[rid])
            labeled_map[rid] = merged
    start_time = time.time()
    done = 0

    for batch_start in range(0, len(to_label), batch_size):
        batch = to_label[batch_start : batch_start + batch_size]
        ids_str = f"{batch[0]['Review_ID']}–{batch[-1]['Review_ID']}"
        print(f"  Batch {batch_start // batch_size + 1} | rows {batch_start+1}-{batch_start+len(batch)}/{len(to_label)} | {ids_str}")

        results = call_api_with_retry(client, batch)

        for row in batch:
            rid = row["Review_ID"]
            labels = results.get(rid, {"Emotion": "", "Sentiment": "", "Topic": ""})
            merged = dict(row)
            merged.update(labels)
            labeled_map[rid] = merged

        done += len(batch)

        # ------------------------------------------------------------------
        # Atomic checkpoint: JSON progress file first, then CSV.
        # Writing JSON first means resume always works even if CSV write
        # is interrupted — encoding issues in review text can't corrupt it.
        # ------------------------------------------------------------------
        # 1. Save progress JSON (just IDs + labels, no review text)
        progress_labels = {
            rid: {c: labeled_map[rid].get(c, "") for c in LABEL_COLUMNS}
            for rid in labeled_map
        }
        tmp_json = progress_path.with_suffix(".tmp.json")
        with tmp_json.open("w", encoding="utf-8") as f:
            json.dump(progress_labels, f, ensure_ascii=False)
        tmp_json.replace(progress_path)

        # 2. Save full labeled CSV (retry if Windows file-lock blocks rename)
        tmp_path = output_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                rid = r["Review_ID"]
                writer.writerow(labeled_map.get(rid, r))
        for _attempt in range(10):
            try:
                tmp_path.replace(output_path)
                break
            except PermissionError:
                print(f"    [CSV locked] Close {output_path.name} in Excel/editor, retrying in 3s…")
                time.sleep(3)
        else:
            print(f"    WARNING: Could not write CSV (file locked). Progress JSON is safe.")

        elapsed = time.time() - start_time
        rate = done / elapsed if elapsed > 0 else 0
        remaining = (len(to_label) - done) / rate if rate > 0 else 0
        print(f"    Saved checkpoint. Rate: {rate:.1f} rows/s | ETA: {remaining/60:.1f} min")

        time.sleep(REQUEST_DELAY)

    # ------------------------------------------------------------------
    # Final write (atomic, preserves original row order)
    # ------------------------------------------------------------------
    tmp_path = output_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            rid = r["Review_ID"]
            writer.writerow(labeled_map.get(rid, r))
    for _attempt in range(10):
        try:
            tmp_path.replace(output_path)
            break
        except PermissionError:
            print(f"  [CSV locked] Close {output_path.name} in Excel/editor, retrying in 3s…")
            time.sleep(3)

    elapsed_total = time.time() - start_time
    print(f"\nDone! {total} rows written to {output_path}")
    print(f"Progress file: {progress_path}")
    print(f"Total time: {elapsed_total/60:.1f} min | ~{total/(elapsed_total or 1):.1f} rows/s")


if __name__ == "__main__":
    main()
