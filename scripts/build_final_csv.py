import csv, json
from pathlib import Path

labels = json.load(open("datasets/sonnet_all_reviews_labeled.progress.json", encoding="utf-8"))
print(f"Labels in JSON : {len(labels)}")

input_path  = Path("datasets/sonnet_all_reviews_blank.csv")
output_path = Path("datasets/sonnet_all_reviews_labeled.csv")

with input_path.open(encoding="utf-8-sig") as fin:
    reader = csv.DictReader(fin)
    fieldnames = list(reader.fieldnames or [])
    rows = list(reader)

for col in ("Emotion", "Sentiment", "Topic"):
    if col not in fieldnames:
        fieldnames.append(col)

tmp = output_path.with_suffix(".tmp")
with tmp.open("w", encoding="utf-8", newline="") as fout:
    writer = csv.DictWriter(fout, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        rid = r["Review_ID"]
        if rid in labels:
            r.update(labels[rid])
        # Skip rows that still have no labels
        if not all(r.get(c, "").strip() for c in ("Emotion", "Sentiment", "Topic")):
            continue
        writer.writerow(r)
tmp.replace(output_path)

rows_out = list(csv.DictReader(open(output_path, encoding="utf-8")))
blank = [r for r in rows_out if not all(r.get(c, "").strip() for c in ("Emotion", "Sentiment", "Topic"))]
print(f"Total rows     : {len(rows_out)}")
print(f"Labeled        : {len(rows_out) - len(blank)}")
print(f"Blank          : {len(blank)}")
if blank:
    print("Blank IDs      :", [r["Review_ID"] for r in blank[:10]])
else:
    print("All rows fully labeled!")
print()
print("Sample:")
for r in rows_out[:3]:
    print(f"  {r['Review_ID']:8s}  {r['Emotion']:15s}  {r['Sentiment']:8s}  {r['Topic']}")
