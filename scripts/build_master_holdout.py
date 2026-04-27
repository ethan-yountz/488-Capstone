"""Build a consensus-labeled holdout CSV from human reviewer exports.

The script expects exactly three labels per review across the CSVs in
``human_labeled/``. A review is dropped when any reviewer leaves a label blank
or marks it with ``X``/``NA``. For the remaining reviews, each label column must
reach at least 2-of-3 agreement or the review is excluded from the final
holdout set.

Topic labels are normalized so that ``Customer`` and ``Customer Service`` are
treated as the same class.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


LABEL_COLUMNS = ("Emotion", "Sentiment", "Topic")
REQUIRED_COLUMNS = ("Review_ID", "Review", *LABEL_COLUMNS)
INVALID_TOKENS = {"", "X", "NA", "N/A"}
INVALID_TOKENS_CASEFOLD = {token.casefold() for token in INVALID_TOKENS}

EMOTION_ALIASES = {
    "anger": "Anger",
    "disappointment": "Disappointment",
    "frustration": "Frustration",
    "gratitude": "Gratitude",
    "hope": "Hope",
    "joy": "Joy",
    "love": "Love",
    "neutral": "Neutral",
    "relief": "Relief",
    "sadness": "Sadness",
    "satisfaction": "Satisfaction",
    "surprise": "Surprise",
}

SENTIMENT_ALIASES = {
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
}

TOPIC_ALIASES = {
    "customer": "Customer Service",
    "customer service": "Customer Service",
    "product": "Product",
}

COLUMN_ALIASES = {
    "Emotion": EMOTION_ALIASES,
    "Sentiment": SENTIMENT_ALIASES,
    "Topic": TOPIC_ALIASES,
}


@dataclass(frozen=True)
class LabeledReview:
    review_id: str
    review: str
    reviewer: str
    labels: dict[str, str]


def collapse_whitespace(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def normalize_label(column: str, value: object) -> str:
    text = collapse_whitespace(value)
    if not text:
        return ""
    key = text.casefold()
    return COLUMN_ALIASES.get(column, {}).get(key, text)


def is_invalid_label(value: str) -> bool:
    return value.casefold() in INVALID_TOKENS_CASEFOLD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine human-labeled CSVs into a consensus holdout CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("human_labeled"),
        help="Directory containing the per-reviewer CSV exports.",
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("datasets/labeling_assignments/selected_1000_master.csv"),
        help=(
            "Optional source CSV used to preserve metadata columns such as Brand "
            "and Source_File in the output."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/master_holdout.csv"),
        help="Destination CSV for the consensus holdout set.",
    )
    parser.add_argument(
        "--expected-reviewers",
        type=int,
        default=3,
        help="Expected number of human labels per review.",
    )
    parser.add_argument(
        "--min-agreement",
        type=int,
        default=2,
        help="Minimum number of matching labels required per column.",
    )
    return parser.parse_args()


def ensure_columns(path: Path, fieldnames: list[str] | None) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in (fieldnames or [])]
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")


def load_reference_rows(
    path: Path,
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]], list[str]]:
    if not path.exists():
        return [], {}, []

    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Review_ID" not in reader.fieldnames:
            raise ValueError(f"{path} must include a Review_ID column")

        rows = []
        by_id = {}
        for row in reader:
            review_id = collapse_whitespace(row.get("Review_ID"))
            if not review_id:
                raise ValueError(f"{path} contains a row without Review_ID")
            if review_id in by_id:
                raise ValueError(f"{path} contains duplicate Review_ID values: {review_id}")
            rows.append(row)
            by_id[review_id] = row

    return rows, by_id, list(reader.fieldnames or [])


def load_labeled_reviews(input_dir: Path) -> tuple[dict[str, list[LabeledReview]], int]:
    files = sorted(input_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    grouped: dict[str, list[LabeledReview]] = defaultdict(list)
    for path in files:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            ensure_columns(path, reader.fieldnames)

            seen_ids: set[str] = set()
            for row in reader:
                review_id = collapse_whitespace(row.get("Review_ID"))
                if not review_id:
                    raise ValueError(f"{path} contains a row without Review_ID")
                if review_id in seen_ids:
                    raise ValueError(f"{path} contains duplicate Review_ID values: {review_id}")
                seen_ids.add(review_id)

                labels = {
                    column: normalize_label(column, row.get(column))
                    for column in LABEL_COLUMNS
                }
                grouped[review_id].append(
                    LabeledReview(
                        review_id=review_id,
                        review=collapse_whitespace(row.get("Review")),
                        reviewer=path.name,
                        labels=labels,
                    )
                )

    return grouped, len(files)


def resolve_output_columns(reference_fieldnames: list[str]) -> list[str]:
    candidate_columns = reference_fieldnames or ["Review_ID", "Review"]
    resolved: list[str] = []
    for column in [*candidate_columns, *LABEL_COLUMNS]:
        if column not in resolved:
            resolved.append(column)
    return resolved


def build_holdout_rows(
    grouped_reviews: dict[str, list[LabeledReview]],
    reference_rows: dict[str, dict[str, str]],
    reference_order: list[str],
    expected_reviewers: int,
    min_agreement: int,
) -> tuple[list[dict[str, str]], Counter[str], Counter[str]]:
    kept_rows: list[dict[str, str]] = []
    drop_counts: Counter[str] = Counter()
    disagreement_columns: Counter[str] = Counter()

    ordered_ids = list(reference_order)
    extra_ids = sorted(review_id for review_id in grouped_reviews if review_id not in reference_rows)
    ordered_ids.extend(extra_ids)

    for review_id in ordered_ids:
        labeled_rows = grouped_reviews.get(review_id)
        if not labeled_rows:
            continue
        if len(labeled_rows) != expected_reviewers:
            raise ValueError(
                f"{review_id} has {len(labeled_rows)} labels; expected {expected_reviewers}"
            )

        review_texts = {row.review for row in labeled_rows}
        if len(review_texts) != 1:
            raise ValueError(f"{review_id} has inconsistent review text across reviewer CSVs")

        if any(
            is_invalid_label(row.labels[column])
            for row in labeled_rows
            for column in LABEL_COLUMNS
        ):
            drop_counts["invalid_label"] += 1
            continue

        consensus_labels: dict[str, str] = {}
        failed_columns: list[str] = []
        for column in LABEL_COLUMNS:
            label_counts = Counter(row.labels[column] for row in labeled_rows)
            label, count = label_counts.most_common(1)[0]
            if count < min_agreement:
                failed_columns.append(column)
                disagreement_columns[column] += 1
                continue
            consensus_labels[column] = label

        if failed_columns:
            drop_counts["no_consensus"] += 1
            continue

        base_row = dict(reference_rows.get(review_id, {}))
        if not base_row:
            base_row = {"Review_ID": review_id, "Review": labeled_rows[0].review}
        for column, value in consensus_labels.items():
            base_row[column] = value
        kept_rows.append(base_row)

    return kept_rows, drop_counts, disagreement_columns


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()

    reference_list, reference_rows, reference_fieldnames = load_reference_rows(args.reference_csv)
    grouped_reviews, reviewer_count = load_labeled_reviews(args.input_dir)

    if args.min_agreement > args.expected_reviewers:
        raise ValueError("--min-agreement cannot be greater than --expected-reviewers")

    kept_rows, drop_counts, disagreement_columns = build_holdout_rows(
        grouped_reviews=grouped_reviews,
        reference_rows=reference_rows,
        reference_order=[row["Review_ID"] for row in reference_list],
        expected_reviewers=args.expected_reviewers,
        min_agreement=args.min_agreement,
    )

    fieldnames = resolve_output_columns(reference_fieldnames)
    write_rows(args.output, fieldnames, kept_rows)

    total_reviews = len(grouped_reviews)
    print(f"Reviewer files processed: {reviewer_count}")
    print(f"Review IDs processed: {total_reviews}")
    print(f"Rows written: {len(kept_rows)} -> {args.output}")
    print(f"Dropped for blank/NA/X labels: {drop_counts['invalid_label']}")
    print(f"Dropped for missing {args.min_agreement}-of-{args.expected_reviewers} agreement: {drop_counts['no_consensus']}")
    if disagreement_columns:
        detail = ", ".join(
            f"{column}={count}" for column, count in sorted(disagreement_columns.items())
        )
        print(f"Disagreement columns: {detail}")
    print("Topic normalization applied: Customer -> Customer Service")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
