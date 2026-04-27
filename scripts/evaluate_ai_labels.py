"""Evaluate AI-labeled CSVs against the human consensus holdout labels.

The evaluator aligns rows by Review_ID. If an AI file omits a Review_ID, omits a
label column, or leaves a label blank/NA/X, the prediction is scored as
``__MISSING_OUTPUT__``. That makes the row count as an incorrect false negative
for the human class without dropping it from the evaluation.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


LABEL_COLUMNS = ("Emotion", "Sentiment", "Topic")
MISSING_OUTPUT = "__MISSING_OUTPUT__"
INVALID_TOKENS = {"", "X", "NA", "N/A", "NONE", "NULL", "NAN"}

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
    "customer-service": "Customer Service",
    "customer_service": "Customer Service",
    "product": "Product",
}

COLUMN_ALIASES = {
    "Emotion": EMOTION_ALIASES,
    "Sentiment": SENTIMENT_ALIASES,
    "Topic": TOPIC_ALIASES,
}

VALID_LABELS = {
    column: set(aliases.values())
    for column, aliases in COLUMN_ALIASES.items()
}


def collapse_whitespace(value: object) -> str:
    return " ".join(str(value or "").strip().split())


def normalize_label(column: str, value: object, *, missing_as_category: bool) -> str:
    text = collapse_whitespace(value)
    if text.upper() in INVALID_TOKENS:
        return MISSING_OUTPUT if missing_as_category else ""
    return COLUMN_ALIASES.get(column, {}).get(text.casefold(), text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate every AI-labeled CSV against human consensus labels."
    )
    parser.add_argument(
        "--human",
        type=Path,
        default=Path("datasets/master_holdout.csv"),
        help="Human consensus CSV containing Review_ID and label columns.",
    )
    parser.add_argument(
        "--ai-dir",
        type=Path,
        default=Path("datasets/ai_labeled"),
        help="Directory containing AI-labeled CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/evaluation"),
        help="Directory where metric CSV outputs will be written.",
    )
    parser.add_argument(
        "--auc-from-hard-labels",
        action="store_true",
        help=(
            "Compute one-vs-rest AUC from hard predicted labels when no probability "
            "or score columns are present. Disabled by default because label-only "
            "AUC is usually less informative than probability-based AUC."
        ),
    )
    return parser.parse_args()


def require_columns(path: Path, fieldnames: Iterable[str] | None, columns: Iterable[str]) -> None:
    present = set(fieldnames or [])
    missing = [column for column in columns if column not in present]
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")


def load_human_rows(path: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        require_columns(path, reader.fieldnames, ("Review_ID", *LABEL_COLUMNS))

        rows: list[dict[str, str]] = []
        by_id: dict[str, dict[str, str]] = {}
        for row in reader:
            review_id = collapse_whitespace(row.get("Review_ID"))
            if not review_id:
                raise ValueError(f"{path} contains a row without Review_ID")
            if review_id in by_id:
                raise ValueError(f"{path} contains duplicate Review_ID: {review_id}")

            normalized = dict(row)
            normalized["Review_ID"] = review_id
            for column in LABEL_COLUMNS:
                label = normalize_label(column, row.get(column), missing_as_category=False)
                if not label:
                    raise ValueError(f"{path} has a blank human {column} label for {review_id}")
                normalized[column] = label

            rows.append(normalized)
            by_id[review_id] = normalized

    return rows, by_id


def load_ai_rows(path: Path) -> tuple[dict[str, dict[str, str]], list[str], int]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        require_columns(path, reader.fieldnames, ("Review_ID",))

        by_id: dict[str, dict[str, str]] = {}
        duplicate_rows = 0
        for row in reader:
            review_id = collapse_whitespace(row.get("Review_ID"))
            if not review_id:
                continue
            if review_id in by_id:
                duplicate_rows += 1
                continue
            row["Review_ID"] = review_id
            by_id[review_id] = row

    return by_id, list(reader.fieldnames or []), duplicate_rows


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def format_metric(value: float | None) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.6f}"


def class_metrics(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
) -> tuple[list[dict[str, float | int | str]], float]:
    rows: list[dict[str, float | int | str]] = []
    f1_values: list[float] = []

    for class_name in classes:
        tp = sum(1 for true, pred in zip(y_true, y_pred) if true == class_name and pred == class_name)
        fp = sum(1 for true, pred in zip(y_true, y_pred) if true != class_name and pred == class_name)
        fn = sum(1 for true, pred in zip(y_true, y_pred) if true == class_name and pred != class_name)
        support = sum(1 for true in y_true if true == class_name)

        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        f1_values.append(f1)

        rows.append(
            {
                "class": class_name,
                "support": support,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    return rows, macro_f1


def matthews_corrcoef(y_true: list[str], y_pred: list[str]) -> float:
    classes = sorted(set(y_true) | set(y_pred))
    index = {class_name: offset for offset, class_name in enumerate(classes)}
    matrix = [[0 for _ in classes] for _ in classes]

    for true, pred in zip(y_true, y_pred):
        matrix[index[true]][index[pred]] += 1

    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(classes)))
    true_totals = [sum(row) for row in matrix]
    pred_totals = [sum(matrix[row][column] for row in range(len(classes))) for column in range(len(classes))]

    numerator = correct * total - sum(t * p for t, p in zip(true_totals, pred_totals))
    denominator_left = total * total - sum(p * p for p in pred_totals)
    denominator_right = total * total - sum(t * t for t in true_totals)
    denominator = math.sqrt(denominator_left * denominator_right)
    return safe_divide(numerator, denominator)


def krippendorff_alpha_nominal(y_true: list[str], y_pred: list[str]) -> float:
    """Nominal Krippendorff's alpha for two coders with no missing coder values."""
    if not y_true:
        return 0.0

    total_pairable_values = 2 * len(y_true)
    assignment_counts = Counter(y_true)
    assignment_counts.update(y_pred)

    observed_disagreement = safe_divide(
        sum(1 for true, pred in zip(y_true, y_pred) if true != pred),
        len(y_true),
    )

    if total_pairable_values <= 1:
        return 1.0 if observed_disagreement == 0 else 0.0

    expected_agreement = sum(
        count * (count - 1) for count in assignment_counts.values()
    ) / (total_pairable_values * (total_pairable_values - 1))
    expected_disagreement = 1 - expected_agreement

    if expected_disagreement == 0:
        return 1.0 if observed_disagreement == 0 else 0.0
    return 1 - observed_disagreement / expected_disagreement


def rank_average(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    offset = 0
    while offset < len(indexed):
        end = offset + 1
        while end < len(indexed) and indexed[end][1] == indexed[offset][1]:
            end += 1
        average_rank = (offset + 1 + end) / 2
        for original_index, _ in indexed[offset:end]:
            ranks[original_index] = average_rank
        offset = end
    return ranks


def binary_auc(y_binary: list[int], scores: list[float]) -> float | None:
    positives = sum(y_binary)
    negatives = len(y_binary) - positives
    if positives == 0 or negatives == 0:
        return None

    ranks = rank_average(scores)
    positive_rank_sum = sum(rank for rank, label in zip(ranks, y_binary) if label == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def normalize_column_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def score_column_candidates(label_column: str, class_name: str) -> set[str]:
    bases = [
        f"{label_column}_{class_name}",
        f"{label_column}_{class_name}_prob",
        f"{label_column}_{class_name}_probability",
        f"{label_column}_{class_name}_score",
        f"{label_column}_{class_name}_confidence",
        f"{label_column}:{class_name}",
        f"{label_column}.{class_name}",
        f"{class_name}_{label_column}_prob",
        f"{class_name}_{label_column}_score",
    ]
    return {normalize_column_key(base) for base in bases}


def detect_score_columns(
    fieldnames: list[str],
    label_column: str,
    classes: list[str],
) -> dict[str, str]:
    normalized_fields = {
        normalize_column_key(fieldname): fieldname
        for fieldname in fieldnames
        if fieldname != label_column
    }

    score_columns: dict[str, str] = {}
    for class_name in classes:
        candidates = score_column_candidates(label_column, class_name)
        for candidate in candidates:
            if candidate in normalized_fields:
                score_columns[class_name] = normalized_fields[candidate]
                break

    return score_columns if len(score_columns) == len(classes) else {}


def parse_score(value: object) -> float:
    text = collapse_whitespace(value)
    if not text:
        return 0.0
    if text.endswith("%"):
        text = text[:-1]
        scale = 100.0
    else:
        scale = 1.0
    try:
        return float(text) / scale
    except ValueError:
        return 0.0


def auc_by_class(
    human_rows: list[dict[str, str]],
    ai_by_id: dict[str, dict[str, str]],
    fieldnames: list[str],
    label_column: str,
    classes: list[str],
    y_true: list[str],
    y_pred: list[str],
    auc_from_hard_labels: bool,
) -> tuple[dict[str, float | None], float | None, str]:
    score_columns = detect_score_columns(fieldnames, label_column, classes)
    auc_source = ""
    scores_by_class: dict[str, list[float]] = {}

    if score_columns:
        auc_source = "score_columns"
        for class_name in classes:
            score_column = score_columns[class_name]
            scores: list[float] = []
            for human_row in human_rows:
                ai_row = ai_by_id.get(human_row["Review_ID"])
                scores.append(parse_score(ai_row.get(score_column) if ai_row else ""))
            scores_by_class[class_name] = scores
    elif auc_from_hard_labels:
        auc_source = "hard_predictions"
        for class_name in classes:
            scores_by_class[class_name] = [1.0 if pred == class_name else 0.0 for pred in y_pred]
    else:
        return {}, None, ""

    aucs: dict[str, float | None] = {}
    for class_name in classes:
        y_binary = [1 if true == class_name else 0 for true in y_true]
        aucs[class_name] = binary_auc(y_binary, scores_by_class[class_name])

    valid_aucs = [value for value in aucs.values() if value is not None]
    macro_auc = sum(valid_aucs) / len(valid_aucs) if valid_aucs else None
    return aucs, macro_auc, auc_source


def evaluate_file(
    path: Path,
    human_rows: list[dict[str, str]],
    human_by_id: dict[str, dict[str, str]],
    auc_from_hard_labels: bool,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    ai_by_id, fieldnames, duplicate_rows = load_ai_rows(path)
    human_ids = {row["Review_ID"] for row in human_rows}
    extra_rows = sum(1 for review_id in ai_by_id if review_id not in human_ids)

    summary_rows: list[dict[str, str]] = []
    per_class_rows: list[dict[str, str]] = []
    metrics_for_average: dict[str, list[float]] = defaultdict(list)

    for label_column in LABEL_COLUMNS:
        human_classes = sorted({row[label_column] for row in human_rows})
        y_true = [row[label_column] for row in human_rows]
        y_pred: list[str] = []
        missing_rows = 0
        missing_predictions = 0
        unknown_predictions = 0

        for human_row in human_rows:
            review_id = human_row["Review_ID"]
            ai_row = ai_by_id.get(review_id)
            if ai_row is None:
                missing_rows += 1
                missing_predictions += 1
                prediction = MISSING_OUTPUT
            elif label_column not in ai_row:
                missing_predictions += 1
                prediction = MISSING_OUTPUT
            else:
                prediction = normalize_label(
                    label_column,
                    ai_row.get(label_column),
                    missing_as_category=True,
                )
                if prediction == MISSING_OUTPUT:
                    missing_predictions += 1

            if prediction not in VALID_LABELS[label_column] and prediction != MISSING_OUTPUT:
                unknown_predictions += 1
            y_pred.append(prediction)

        metric_classes = sorted(
            (set(y_true) | {prediction for prediction in y_pred if prediction != MISSING_OUTPUT})
        )
        correct = sum(1 for true, pred in zip(y_true, y_pred) if true == pred)
        per_class, macro_f1 = class_metrics(y_true, y_pred, metric_classes)
        mcc = matthews_corrcoef(y_true, y_pred)
        alpha = krippendorff_alpha_nominal(y_true, y_pred)
        aucs, macro_auc, auc_source = auc_by_class(
            human_rows=human_rows,
            ai_by_id=ai_by_id,
            fieldnames=fieldnames,
            label_column=label_column,
            classes=human_classes,
            y_true=y_true,
            y_pred=y_pred,
            auc_from_hard_labels=auc_from_hard_labels,
        )

        accuracy = safe_divide(correct, len(y_true))
        for metric_name, value in (
            ("accuracy", accuracy),
            ("macro_f1", macro_f1),
            ("mcc", mcc),
            ("krippendorff_alpha", alpha),
        ):
            metrics_for_average[metric_name].append(value)
        if macro_auc is not None:
            metrics_for_average["auc_macro_ovr"].append(macro_auc)

        summary_rows.append(
            {
                "file": path.name,
                "label_column": label_column,
                "rows_expected": str(len(human_rows)),
                "rows_found": str(sum(1 for review_id in ai_by_id if review_id in human_by_id)),
                "missing_rows": str(missing_rows),
                "extra_rows": str(extra_rows),
                "duplicate_prediction_rows": str(duplicate_rows),
                "blank_or_missing_predictions": str(missing_predictions),
                "unknown_predictions": str(unknown_predictions),
                "correct": str(correct),
                "accuracy": format_metric(accuracy),
                "macro_f1": format_metric(macro_f1),
                "mcc": format_metric(mcc),
                "krippendorff_alpha": format_metric(alpha),
                "auc_macro_ovr": format_metric(macro_auc),
                "auc_source": auc_source,
            }
        )

        for row in per_class:
            per_class_rows.append(
                {
                    "file": path.name,
                    "label_column": label_column,
                    "class": str(row["class"]),
                    "support": str(row["support"]),
                    "tp": str(row["tp"]),
                    "fp": str(row["fp"]),
                    "fn": str(row["fn"]),
                    "precision": format_metric(float(row["precision"])),
                    "recall": format_metric(float(row["recall"])),
                    "f1": format_metric(float(row["f1"])),
                    "auc_ovr": format_metric(aucs.get(str(row["class"]))),
                    "auc_source": auc_source,
                }
            )

    average_row = {
        "file": path.name,
        "label_column": "__average__",
        "rows_expected": str(len(human_rows)),
        "rows_found": str(sum(1 for review_id in ai_by_id if review_id in human_by_id)),
        "missing_rows": "",
        "extra_rows": str(extra_rows),
        "duplicate_prediction_rows": str(duplicate_rows),
        "blank_or_missing_predictions": "",
        "unknown_predictions": "",
        "correct": "",
        "accuracy": format_metric(sum(metrics_for_average["accuracy"]) / len(metrics_for_average["accuracy"])),
        "macro_f1": format_metric(sum(metrics_for_average["macro_f1"]) / len(metrics_for_average["macro_f1"])),
        "mcc": format_metric(sum(metrics_for_average["mcc"]) / len(metrics_for_average["mcc"])),
        "krippendorff_alpha": format_metric(
            sum(metrics_for_average["krippendorff_alpha"]) / len(metrics_for_average["krippendorff_alpha"])
        ),
        "auc_macro_ovr": format_metric(
            sum(metrics_for_average["auc_macro_ovr"]) / len(metrics_for_average["auc_macro_ovr"])
            if metrics_for_average["auc_macro_ovr"]
            else None
        ),
        "auc_source": "mixed" if metrics_for_average["auc_macro_ovr"] else "",
    }
    summary_rows.append(average_row)
    return summary_rows, per_class_rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    human_rows, human_by_id = load_human_rows(args.human)

    if not args.ai_dir.exists():
        raise FileNotFoundError(f"AI label directory not found: {args.ai_dir}")

    ai_files = sorted(args.ai_dir.glob("*.csv"))
    if not ai_files:
        raise FileNotFoundError(f"No CSV files found in {args.ai_dir}")

    all_summary_rows: list[dict[str, str]] = []
    all_per_class_rows: list[dict[str, str]] = []

    for path in ai_files:
        summary_rows, per_class_rows = evaluate_file(
            path=path,
            human_rows=human_rows,
            human_by_id=human_by_id,
            auc_from_hard_labels=args.auc_from_hard_labels,
        )
        all_summary_rows.extend(summary_rows)
        all_per_class_rows.extend(per_class_rows)

    summary_path = args.output_dir / "ai_label_metrics_summary.csv"
    per_class_path = args.output_dir / "ai_label_metrics_per_class.csv"

    write_csv(
        summary_path,
        [
            "file",
            "label_column",
            "rows_expected",
            "rows_found",
            "missing_rows",
            "extra_rows",
            "duplicate_prediction_rows",
            "blank_or_missing_predictions",
            "unknown_predictions",
            "correct",
            "accuracy",
            "macro_f1",
            "mcc",
            "krippendorff_alpha",
            "auc_macro_ovr",
            "auc_source",
        ],
        all_summary_rows,
    )
    write_csv(
        per_class_path,
        [
            "file",
            "label_column",
            "class",
            "support",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "auc_ovr",
            "auc_source",
        ],
        all_per_class_rows,
    )

    print(f"Human rows: {len(human_rows)}")
    print(f"AI files evaluated: {len(ai_files)}")
    print(f"Summary metrics: {summary_path}")
    print(f"Per-class metrics: {per_class_path}")
    if not args.auc_from_hard_labels:
        print("AUC is blank unless an AI CSV includes per-class probability/score columns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
