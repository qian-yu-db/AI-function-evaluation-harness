#!/usr/bin/env python3
"""Transpose data/GroundTruth.csv into a single-JSON-column ground truth file.

The original GroundTruth.csv is column-oriented: one column per document, one row
per extracted field. Notebooks 03/04 transpose it into 6 separate `gt_<field>`
columns. This script produces the alternative shape asked for by the harness —
one row per document with a single `expected_json` column whose value mirrors the
`ai_extract` response object (the 6 fields from EXTRACT_SCHEMA in
notebooks/01_parse_and_extract.py), with `null` for fields absent from the deed.

The GroundTruth.csv headers are hand-typed and don't match the files on disk
(`ARPULA:2023 00023192` vs `ARPULA-2023_00023192.TIF`), so each header is resolved
against data/DED_docs via the normalized join key. `image_name` in the output is
the real file stem — byte-identical to the `image_name` that
01_parse_and_extract.py derives from the volume path.

Outputs (both written; pick whichever the consumer prefers):
  data/GroundTruthJson.csv   — image_name, source_file, join_key, expected_json (JSON as a string)
  data/GroundTruthJson.json  — JSON array, expected as a nested object (not a string)

Run:  uv run scripts/build_ground_truth_json.py
"""

import csv
import json
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "data" / "GroundTruth.csv"
DOCS_DIR = REPO / "data" / "DED_docs"
OUT_CSV = REPO / "data" / "GroundTruthJson.csv"
OUT_JSON = REPO / "data" / "GroundTruthJson.json"

# Same globs as the binaryFile reader in 01_parse_and_extract.py:90.
DOC_EXTENSIONS = {".pdf", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}

# Field order mirrors EXTRACT_SCHEMA in notebooks/01_parse_and_extract.py so the
# expected object lines up key-for-key with ai_extract's response.
EXTRACT_FIELDS = [
    "DocumentTitle",
    "BookNumberType",
    "BookNumberParsed",
    "PageNumber",
    "DocumentNumber",
    "RecordingDate",
]


def normalize_image_name(s):
    """Canonical join key: lowercase, collapse runs of [\\s:_-] into one underscore.

    Same rule as 03_eval_with_ground_truth.py:79 and the Spark-side
    regexp_replace, so this key joins straight onto deeds_extracted_flat.
    """
    if s is None:
        return None
    return re.sub(r"[\s:_\-]+", "_", str(s).strip()).lower()


def stringify(v):
    """Preserve leading zeros from the csv; blanks/NaN become None.

    None is meaningful here — it means "this entity is not on the document",
    which the evaluation treats as a true negative rather than a miss.
    """
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    return s


def discover_docs():
    """Map join_key -> real file, so GT headers can be matched to files on disk."""
    by_key = {}
    for p in sorted(DOCS_DIR.iterdir()):
        if p.suffix.lower() not in DOC_EXTENSIONS:
            continue
        key = normalize_image_name(p.stem)
        if key in by_key:
            raise SystemExit(f"Two source files normalize to the same key {key!r}: {by_key[key].name}, {p.name}")
        by_key[key] = p
    if not by_key:
        raise SystemExit(f"No documents found in {DOCS_DIR}")
    return by_key


def main():
    docs_by_key = discover_docs()

    with SRC.open(newline="", encoding="utf-8-sig") as fh:
        rows = [r for r in csv.reader(fh) if any(c.strip() for c in r)]

    # Row 0: label in col 0, one hand-typed image name per remaining column.
    gt_headers = [c.strip() for c in rows[0][1:] if c.strip()]

    # Resolve each GT header to the actual file. The normalized key absorbs the
    # ':' / space / '-' / '_' inconsistencies in the hand-typed headers.
    records = {}
    for header in gt_headers:
        key = normalize_image_name(header)
        doc = docs_by_key.get(key)
        if doc is None:
            raise SystemExit(
                f"GT column {header!r} (key {key!r}) matches no file in {DOCS_DIR}. "
                f"Available keys: {sorted(docs_by_key)}"
            )
        records[header] = {
            "image_name": doc.stem,  # real file stem — matches 01_parse_and_extract.py
            "source_file": doc.name,
            "join_key": key,
            "expected": {f: None for f in EXTRACT_FIELDS},
        }
        if doc.stem != header:
            print(f"  resolved GT column {header!r} -> {doc.name}")

    unmatched = set(docs_by_key) - {r["join_key"] for r in records.values()}
    if unmatched:
        print(f"WARNING: files with no GT column: {sorted(docs_by_key[k].name for k in unmatched)}")

    for row in rows[1:]:
        field = row[0].strip()
        if field not in EXTRACT_FIELDS:
            continue
        for i, header in enumerate(gt_headers, start=1):
            records[header]["expected"][field] = stringify(row[i] if i < len(row) else None)

    out = list(records.values())
    print(f"GT documents: {len(out)} -> {[r['image_name'] for r in out]}")

    # CSV: expected_json is a JSON *string*, so a single column survives the round
    # trip through csv / Spark / pandas without needing a schema.
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["image_name", "source_file", "join_key", "expected_json"])
        for r in out:
            w.writerow(
                [
                    r["image_name"],
                    r["source_file"],
                    r["join_key"],
                    json.dumps(r["expected"], ensure_ascii=False),
                ]
            )

    # JSON: expected is a real nested object — easier for MLflow eval datasets.
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"wrote {OUT_CSV.relative_to(REPO)}")
    print(f"wrote {OUT_JSON.relative_to(REPO)}")


if __name__ == "__main__":
    main()
