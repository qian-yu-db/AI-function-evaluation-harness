# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Optimize ai_extract prompts (labeled / with-GT)
# MAGIC
# MAGIC Labeled prompt-optimization loop for the two `ai_extract` knobs:
# MAGIC
# MAGIC - `EXTRACT_SCHEMA` — per-field `description` strings inside the JSON schema
# MAGIC - `EXTRACT_INSTRUCTIONS` — the top-level instructions string
# MAGIC
# MAGIC Both are registered in **MLflow Prompt Registry** under
# MAGIC `fins_genai.unstructured_documents`. GEPA (`mlflow.genai.optimize_prompts`)
# MAGIC mutates them jointly against the ground-truth corpus from notebook 03.
# MAGIC
# MAGIC **Decisions baked in** (see plan):
# MAGIC - Schema in UC: `fins_genai.unstructured_documents` (same as data tables)
# MAGIC - Refactor scope: only this notebook touches the registry. Notebook 01 and
# MAGIC   `production/src/shared/extract_schema.py` keep their hardcoded constants
# MAGIC   until a follow-up commit adopts `load_prompt(...@production)`.
# MAGIC - Holdout strategy: 4 train / 2 holdout, seeded.
# MAGIC
# MAGIC **Caveat at N=6:** holdout F1 over 2 docs × 6 fields = 12 cells is noisy.
# MAGIC The gate is directional, not statistical. Grow GT before trusting promotion.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Setup

# COMMAND ----------

# MAGIC %pip install --quiet --upgrade "mlflow[databricks]>=3.1.0" rapidfuzz
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

import json
import random
import re

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Feedback
from mlflow.genai.optimize import GepaPromptOptimizer
from mlflow.genai.scorers import Correctness, scorer
from pyspark.sql import functions as F
from pyspark.sql.functions import col
from rapidfuzz import fuzz

# --- Unity Catalog coordinates ---
CATALOG = "fins_genai"
SCHEMA = "unstructured_documents"

# --- Prompt names ---
SCHEMA_PROMPT = f"{CATALOG}.{SCHEMA}.deeds_extract_schema"
INSTRUCTIONS_PROMPT = f"{CATALOG}.{SCHEMA}.deeds_extract_instructions"

# --- MLflow ---
USERNAME = spark.sql("SELECT current_user()").collect()[0][0]
EXPERIMENT = f"/Users/{USERNAME}/mlflow_experiments/deeds_prompt_optimization"

# --- Models ---
REFLECTION_MODEL = "databricks:/databricks-claude-sonnet-4"
JUDGE_MODEL = "databricks:/databricks-gpt-5"

# --- Optimization config ---
RANDOM_SEED = 42
TRAIN_SIZE = 4               # 4 train / 2 holdout out of ~6 GT docs
LEVENSHTEIN_THRESHOLD = 0.85  # match notebook 03

# --- Canonical 6-field list. Mirrors production/src/shared/config.py:11 ---
EXTRACT_FIELDS = [
    "DocumentTitle",
    "BookNumberType",
    "BookNumberParsed",
    "PageNumber",
    "DocumentNumber",
    "RecordingDate",
]
DIGIT_FIELDS = ["BookNumberParsed", "PageNumber", "DocumentNumber"]

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
mlflow.set_experiment_tags({
    "mlflow.promptRegistryLocation": f"{CATALOG}.{SCHEMA}",
})

print(f"Experiment: {EXPERIMENT}")
print(f"Prompts:    {SCHEMA_PROMPT}, {INSTRUCTIONS_PROMPT}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. One-time UC grant (run once; idempotent)
# MAGIC
# MAGIC The runner needs `CREATE FUNCTION / EXECUTE / MANAGE` on the schema to register prompts.
# MAGIC Replace the principal with your own SP / user as needed.

# COMMAND ----------

# MAGIC %sql
# MAGIC USE CATALOG fins_genai;
# MAGIC USE SCHEMA unstructured_documents;
# MAGIC GRANT CREATE FUNCTION, EXECUTE, MANAGE
# MAGIC ON SCHEMA fins_genai.unstructured_documents
# MAGIC TO `q.yu@databricks.com`;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Baseline prompt strings
# MAGIC
# MAGIC Verbatim copy of `production/src/shared/extract_schema.py`. **Keep in sync** with that
# MAGIC module until notebook 01 + production are refactored to load from the registry.

# COMMAND ----------

EXTRACT_SCHEMA_TEXT = """
{
  "DocumentTitle": {
    "type": "string",
    "description": "The title or document type printed on the deed, usually in large or bold text near the top of the first page (e.g., 'WARRANTY DEED', 'CORRECTION QUITCLAIM DEED', 'GENERAL WARRANTY DEED', 'BENEFICIARY (TRANSFER ON DEATH) DEED'). Capture the verbatim heading. Do not include unrelated boilerplate like 'STATE OF ...' or 'KNOW ALL MEN BY THESE PRESENTS'."
  },
  "BookNumberType": {
    "type": "string",
    "description": "The short code or prefix label that precedes/qualifies the book number where the deed is recorded — typically a single letter or 1-3 character abbreviation (e.g., 'R', 'B', 'BK', 'OR', 'DR'). Look for patterns like 'Book R', 'BK 8710', 'Vol. B', or recording-stamp text. Return null if no book-number type is shown."
  },
  "BookNumberParsed": {
    "type": "string",
    "description": "The book/volume number itself where this deed is recorded, as an integer string (digits only, no leading zeros unless explicitly printed). Found near the recording stamp or in phrases like 'recorded in Book 8710'. Return null if the document is filed by document number only and has no book reference."
  },
  "PageNumber": {
    "type": "string",
    "description": "The page or page range where the deed is recorded within the book (e.g., '995', '0839', '2085-2087', 'Page 1 of 2'). Preserve the original formatting including any leading zeros and hyphenated ranges as printed. Return null if no page reference is shown."
  },
  "DocumentNumber": {
    "type": "string",
    "description": "The unique document/instrument number assigned by the county recorder, as printed on the document or recording stamp (e.g., '2023011643', '25008569', '01161191'). Preserve leading zeros exactly as shown. This is distinct from any internal book/page reference."
  },
  "RecordingDate": {
    "type": "string",
    "description": "The date the document was officially recorded by the county recorder, formatted as 8 digits in YYYYMMDD (e.g., '20230316' for March 16, 2023). Look for the recording stamp / 'Recorded on' text — do NOT use the document's signing date or notarization date if those differ from the recording date."
  }
}
"""

EXTRACT_INSTRUCTIONS_TEXT = (
    "These are scanned U.S. real-estate deed (DED) documents recorded with a county recorder. "
    "Use only what is printed on the document — do not infer or guess. "
    "Return null for any field that is not present. "
    "RecordingDate must be exactly 8 digits in YYYYMMDD format."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Register baseline prompts (idempotent on `@production`)
# MAGIC
# MAGIC `@latest` mutates every GEPA iteration during optimization (the registry pattern from
# MAGIC the prompt-registry skill). `@production` only moves on explicit promotion (cell 15).

# COMMAND ----------

client = MlflowClient()


def register_prompt(template: str, name: str, commit_message: str):
    """Wraps register + alias set in one call. Mirrors the helper in
    /Users/q.yu/workspace/developments/mlflow_prompt_management/complaint_response_prompt_optimization.py:155-171."""
    prompt = mlflow.genai.register_prompt(
        name=name, template=template, commit_message=commit_message,
    )
    mlflow.genai.set_prompt_alias(name=name, alias="latest", version=prompt.version)
    print(f"Registered {prompt.name} v{prompt.version}")
    return prompt


def ensure_baseline(name: str, template: str, commit_message: str):
    """Register a baseline only if @production doesn't yet exist."""
    try:
        existing = mlflow.genai.load_prompt(f"prompts:/{name}@production")
        print(f"{name}@production already exists at v{existing.version} — skipping baseline register")
        return existing
    except Exception:  # noqa: BLE001 — load_prompt raises a variety of errors when alias is missing
        pass
    prompt = register_prompt(template, name, commit_message)
    mlflow.genai.set_prompt_alias(name=name, alias="production", version=prompt.version)
    print(f"Set {name}@production -> v{prompt.version}")
    return prompt


baseline_schema_prompt = ensure_baseline(
    SCHEMA_PROMPT,
    EXTRACT_SCHEMA_TEXT,
    "baseline — verbatim from production/src/shared/extract_schema.py EXTRACT_SCHEMA",
)
baseline_instr_prompt = ensure_baseline(
    INSTRUCTIONS_PROMPT,
    EXTRACT_INSTRUCTIONS_TEXT,
    "baseline — verbatim from production/src/shared/extract_schema.py EXTRACT_INSTRUCTIONS",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Load + split ground truth
# MAGIC
# MAGIC Joins `deeds_ground_truth` (from notebook 03 §2) to `deeds_parsed` (from notebook 01)
# MAGIC on the normalized image-name key. The parsed VARIANT stays in `deeds_parsed`; predict_fn
# MAGIC will look it up by `image_name` at call time.
# MAGIC
# MAGIC ⚠️ **N=6 caveat:** holdout F1 across 2 docs × 6 fields is noisy. Treat the gate as
# MAGIC directional only — expand GT before trusting promotion.

# COMMAND ----------

# Use PySpark API for the join — avoids SQL string-literal escape ambiguity around \s
_gt = spark.table("deeds_ground_truth").select(
    "image_name_raw",
    "join_key",
    *[col(f).alias(f"gt_{f}") for f in EXTRACT_FIELDS],
)
_parsed = (
    spark.table("deeds_parsed")
    .withColumn(
        "computed_join_key",
        F.regexp_replace(F.lower(col("image_name")), r"[\s:_\-]+", "_"),
    )
    .select("image_name", "computed_join_key")
)

gt_corpus_pdf = (
    _gt.join(_parsed, _gt["join_key"] == _parsed["computed_join_key"], "inner")
    .select(
        "image_name_raw",
        "join_key",
        col("image_name").alias("parsed_image_name"),
        *[col(f"gt_{f}") for f in EXTRACT_FIELDS],
    )
    .toPandas()
)

print(f"Joined GT rows: {len(gt_corpus_pdf)}")
display(spark.createDataFrame(gt_corpus_pdf))

# Deterministic split
all_images = sorted(gt_corpus_pdf["parsed_image_name"].tolist())
rng = random.Random(RANDOM_SEED)
rng.shuffle(all_images)
train_images = set(all_images[:TRAIN_SIZE])
holdout_images = set(all_images[TRAIN_SIZE:])

train_pdf = gt_corpus_pdf[gt_corpus_pdf["parsed_image_name"].isin(train_images)].reset_index(drop=True)
holdout_pdf = gt_corpus_pdf[gt_corpus_pdf["parsed_image_name"].isin(holdout_images)].reset_index(drop=True)

print(f"\nTrain:   {len(train_pdf)} docs -> {sorted(train_images)}")
print(f"Holdout: {len(holdout_pdf)} docs -> {sorted(holdout_images)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Build MLflow eval datasets
# MAGIC
# MAGIC Each record:
# MAGIC - `inputs` — `{"image_name": ...}`. predict_fn signature takes `image_name`.
# MAGIC - `expectations` — `{"expected_facts": [...], "gt_<field>": ...}`. The per-field gt values
# MAGIC   live alongside `expected_facts` so the custom per-field scorer can compare directly.

# COMMAND ----------

def _build_expected_facts(row):
    """Verbatim from 03_eval_with_ground_truth.py:416-424."""
    facts = []
    for f in EXTRACT_FIELDS:
        gt_val = row.get(f"gt_{f}")
        if pd.isna(gt_val) or gt_val is None:
            facts.append(f"{f} is not present in the document")
        else:
            facts.append(f"{f} is {gt_val}")
    return facts


def to_eval_data(pdf):
    rows = []
    for _, row in pdf.iterrows():
        gt = {
            f"gt_{f}": (None if pd.isna(row[f"gt_{f}"]) else row[f"gt_{f}"])
            for f in EXTRACT_FIELDS
        }
        rows.append({
            "inputs": {"image_name": row["parsed_image_name"]},
            "expectations": {
                "expected_facts": _build_expected_facts(row),
                **gt,
            },
        })
    return rows


train_data = to_eval_data(train_pdf)
holdout_data = to_eval_data(holdout_pdf)

print(f"train_data:   {len(train_data)} records")
print(f"holdout_data: {len(holdout_data)} records")
print(f"\nSample expectations:")
print(json.dumps(train_data[0]["expectations"], indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Plain-Python comparators (port of notebook 03 §10)
# MAGIC
# MAGIC The fitness signal needs to run inside MLflow scorers, which receive one
# MAGIC (inputs, outputs, expectations) tuple at a time — not a DataFrame. So the
# MAGIC PySpark normalizers from `03_eval_with_ground_truth.py:192-208` are mirrored
# MAGIC here as plain Python functions. **Keep in lockstep** with that notebook.

# COMMAND ----------

def norm_title(s):
    """lowercase + strip non-alnum + collapse whitespace — mirrors PySpark norm_title."""
    if s is None:
        return None
    s = re.sub(r"[^a-zA-Z0-9 ]+", " ", str(s))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def norm_type(s):
    if s is None:
        return None
    return str(s).strip().upper()


def norm_digits(s):
    """digits-only, leading zeros stripped, all-zeros -> '0'."""
    if s is None:
        return None
    digits_only = re.sub(r"[^0-9]", "", str(s))
    if not digits_only:
        return None
    stripped = digits_only.lstrip("0")
    return stripped if stripped else "0"


def norm_date(s):
    if s is None:
        return None
    digits_only = re.sub(r"[^0-9]", "", str(s))
    return digits_only if digits_only else None


def lev_sim(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return fuzz.ratio(a, b) / 100.0  # rapidfuzz ratio is in [0, 100]


def classify(gt, pred, field):
    """TP / TN / FP / FN / FP_FN — mirrors 03_eval_with_ground_truth.py:259-265."""
    # Treat empty string as null (matches `... IS NULL OR length = 0` guards)
    if gt is not None and isinstance(gt, str) and gt.strip() == "":
        gt = None
    if pred is not None and isinstance(pred, str) and pred.strip() == "":
        pred = None

    if gt is None and pred is None:
        return "TN"
    if gt is None and pred is not None:
        return "FP"
    if gt is not None and pred is None:
        return "FN"

    # Both non-null
    if field == "DocumentTitle":
        sim = lev_sim(norm_title(gt), norm_title(pred))
        return "TP" if sim >= LEVENSHTEIN_THRESHOLD else "FP_FN"
    if field == "BookNumberType":
        return "TP" if norm_type(gt) == norm_type(pred) else "FP_FN"
    if field == "RecordingDate":
        pred_n = norm_date(pred)
        gt_n = norm_date(gt)
        if pred_n is None or len(pred_n) != 8:
            return "FP_FN"
        return "TP" if gt_n == pred_n else "FP_FN"
    if field in DIGIT_FIELDS:
        return "TP" if norm_digits(gt) == norm_digits(pred) else "FP_FN"
    # Fallback: strict equality
    return "TP" if str(gt) == str(pred) else "FP_FN"


# Quick sanity check on the ported comparators
assert classify(None, None, "PageNumber") == "TN"
assert classify("WARRANTY DEED", "warranty   deed", "DocumentTitle") == "TP"
assert classify("THIS DEED", "OTHER DOC", "DocumentTitle") == "FP_FN"
assert classify("01161191", "1161191", "DocumentNumber") == "TP"
assert classify("20230316", "2023-03-16", "RecordingDate") == "TP"
assert classify(None, "BK", "BookNumberType") == "FP"
assert classify("BK", None, "BookNumberType") == "FN"
print("Comparator asserts pass.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. predict_fn — call ai_extract with the @latest schema + instructions
# MAGIC
# MAGIC Loads both prompts by `@latest`. `@latest` mutates per GEPA iteration during
# MAGIC optimization, so this function automatically sees the candidate prompts.
# MAGIC
# MAGIC The VARIANT field extraction (`extracted:response:<field>:value`) is done in SQL —
# MAGIC same accessor pattern as `production/src/pipelines/02_stream_extract.py:103-114` —
# MAGIC so predict_fn returns a clean `{field: value}` dict without a Python-side JSON parse.

# COMMAND ----------

def predict_fn(image_name: str) -> dict:
    """Run ai_extract on the parsed VARIANT for image_name using the @latest prompts."""
    schema_text = mlflow.genai.load_prompt(f"prompts:/{SCHEMA_PROMPT}@latest").format()
    instr_text = mlflow.genai.load_prompt(f"prompts:/{INSTRUCTIONS_PROMPT}@latest").format()

    schema_esc = schema_text.replace("'", "''")
    instr_esc = instr_text.replace("'", "''")
    image_esc = image_name.replace("'", "''")

    select_exprs = ", ".join(
        f"try_cast(extracted:response:{f}:value AS STRING) AS {f}"
        for f in EXTRACT_FIELDS
    )

    sql = f"""
        WITH ext AS (
            SELECT ai_extract(
                parsed,
                '{schema_esc}',
                map(
                    'version',                '2.1',
                    'enableConfidenceScores', 'true',
                    'enableCitations',        'true',
                    'instructions',           '{instr_esc}'
                )
            ) AS extracted
            FROM deeds_parsed
            WHERE image_name = '{image_esc}'
        )
        SELECT {select_exprs} FROM ext
    """
    rows = spark.sql(sql).collect()
    if not rows:
        # Defensive: shouldn't happen because GT was inner-joined to deeds_parsed
        return {f: None for f in EXTRACT_FIELDS}
    row = rows[0]
    return {f: row[f] for f in EXTRACT_FIELDS}


# Smoke-test predict_fn against one known doc
_sample = train_pdf["parsed_image_name"].iloc[0]
print(f"predict_fn smoke: image_name={_sample}")
print(json.dumps(predict_fn(_sample), indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Scorers
# MAGIC
# MAGIC - `per_field_correct` — primary fitness. Returns 6 Feedback entries per row
# MAGIC   (one per field) carrying `value = (classification ∈ {TP, TN})`. MLflow aggregates
# MAGIC   them as `per_field_correct/<field>/mean`, and the macro-mean across fields IS the
# MAGIC   fitness GEPA reflects on.
# MAGIC - `correctness` — secondary signal via the built-in `Correctness` judge against
# MAGIC   `expected_facts`. Diagnostic during evaluation; not passed to the optimizer (single-
# MAGIC   objective optimization keeps the GEPA reflection signal clean).

# COMMAND ----------

@scorer
def per_field_correct(inputs, outputs, expectations):
    """Per-field classification → Feedback list."""
    feedbacks = []
    pred_dict = outputs if isinstance(outputs, dict) else {}
    for f in EXTRACT_FIELDS:
        gt = expectations.get(f"gt_{f}")
        pred = pred_dict.get(f)
        cls = classify(gt, pred, f)
        feedbacks.append(Feedback(
            name=f"{f}_correct",
            value=(cls in ("TP", "TN")),
            rationale=f"classification={cls}; gt={gt!r}, pred={pred!r}",
        ))
    return feedbacks


correctness = Correctness(model=JUDGE_MODEL)

eval_scorers = [per_field_correct, correctness]
optimization_scorers = [per_field_correct]  # single-objective for GEPA

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Baseline evaluation (holdout)

# COMMAND ----------

with mlflow.start_run(run_name="baseline") as baseline_run:
    mlflow.set_tag("prompt_schema_version", str(baseline_schema_prompt.version))
    mlflow.set_tag("prompt_instructions_version", str(baseline_instr_prompt.version))
    baseline_results = mlflow.genai.evaluate(
        data=holdout_data,
        predict_fn=predict_fn,
        scorers=eval_scorers,
    )

print("\n=== Baseline metrics (holdout) ===")
for k, v in sorted(baseline_results.metrics.items()):
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11. Optimize — GEPA over schema + instructions jointly
# MAGIC
# MAGIC `prompt_uris` carries both registered prompts. GEPA mutates both per candidate; new
# MAGIC versions get registered on each iteration, with `@latest` swapping to point at the
# MAGIC winner of each step. predict_fn picks up the new prompts automatically via `@latest`.
# MAGIC
# MAGIC Side-effect: the registry accumulates many new versions per run. Prune with
# MAGIC `MlflowClient.delete_prompt_version(name, str(version))` after promotion.

# COMMAND ----------

with mlflow.start_run(run_name="optimize") as opt_run:
    result = mlflow.genai.optimize_prompts(
        predict_fn=predict_fn,
        train_data=train_data,
        prompt_uris=[
            f"prompts:/{SCHEMA_PROMPT}@latest",
            f"prompts:/{INSTRUCTIONS_PROMPT}@latest",
        ],
        optimizer=GepaPromptOptimizer(reflection_model=REFLECTION_MODEL),
        scorers=optimization_scorers,
    )

# Map URIs to optimized prompts by name so promotion (cell 15) doesn't depend on list order
optimized_by_name = {p.name: p for p in result.optimized_prompts}
print("\n=== Optimized prompts ===")
for name, p in optimized_by_name.items():
    print(f"  {name} -> v{p.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 12. Optimized evaluation (holdout)
# MAGIC
# MAGIC predict_fn now reads `@latest`, which points at the optimized versions.

# COMMAND ----------

with mlflow.start_run(run_name="optimized") as optimized_run:
    mlflow.set_tag("prompt_schema_version", str(optimized_by_name[SCHEMA_PROMPT].version))
    mlflow.set_tag("prompt_instructions_version", str(optimized_by_name[INSTRUCTIONS_PROMPT].version))
    optimized_results = mlflow.genai.evaluate(
        data=holdout_data,
        predict_fn=predict_fn,
        scorers=eval_scorers,
    )

print("\n=== Optimized metrics (holdout) ===")
for k, v in sorted(optimized_results.metrics.items()):
    print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13. Baseline vs Optimized — comparison table

# COMMAND ----------

def _build_comparison(b_metrics, o_metrics):
    rows = []
    all_keys = set(b_metrics.keys()) | set(o_metrics.keys())
    for m in sorted(all_keys):
        if "/mean" not in m:
            continue
        b = b_metrics.get(m)
        o = o_metrics.get(m)
        b_f = float(b) if isinstance(b, (int, float)) else None
        o_f = float(o) if isinstance(o, (int, float)) else None
        delta = (o_f - b_f) if (b_f is not None and o_f is not None) else None
        rows.append({
            "metric": m.replace("/mean", ""),
            "baseline": f"{b_f:.3f}" if b_f is not None else "—",
            "optimized": f"{o_f:.3f}" if o_f is not None else "—",
            "delta": f"{delta:+.3f}" if delta is not None else "—",
            "delta_raw": delta,
        })
    return rows


comparison_rows = _build_comparison(baseline_results.metrics, optimized_results.metrics)
comparison_pdf = pd.DataFrame(comparison_rows).drop(columns=["delta_raw"])

print("\n=== Baseline vs Optimized (holdout, /mean metrics) ===")
print(comparison_pdf.to_string(index=False))
display(spark.createDataFrame(comparison_pdf))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 14. Promotion gate
# MAGIC
# MAGIC **Required for promotion:**
# MAGIC 1. Holdout macro-F1 ↑ (across the six `<field>_correct/mean` scorers).
# MAGIC 2. No per-field accuracy drops ≥ 5 points.
# MAGIC 3. (Optional) The `correctness/value/mean` score didn't regress materially.
# MAGIC
# MAGIC Promotion is **not automatic**. If the gate passes, run cell 15 manually.

# COMMAND ----------

# Macro accuracy across the six per-field correct scorers
def _per_field_macro(metrics):
    vals = []
    for f in EXTRACT_FIELDS:
        key = f"per_field_correct/{f}_correct/mean"
        if key in metrics and isinstance(metrics[key], (int, float)):
            vals.append(float(metrics[key]))
    return sum(vals) / len(vals) if vals else None


baseline_macro = _per_field_macro(baseline_results.metrics)
optimized_macro = _per_field_macro(optimized_results.metrics)

print("=" * 60)
print("Promotion gate — manual review")
print("=" * 60)
print(f"Holdout macro-correct  baseline={baseline_macro}  optimized={optimized_macro}")
if baseline_macro is not None and optimized_macro is not None:
    print(f"Macro delta: {optimized_macro - baseline_macro:+.3f}")

print("\nPer-field deltas:")
regressions = []
for f in EXTRACT_FIELDS:
    key = f"per_field_correct/{f}_correct/mean"
    b = baseline_results.metrics.get(key)
    o = optimized_results.metrics.get(key)
    if isinstance(b, (int, float)) and isinstance(o, (int, float)):
        d = float(o) - float(b)
        marker = " <-- REGRESSION (>=5pt drop)" if d <= -0.05 else ""
        if d <= -0.05:
            regressions.append(f)
        print(f"  {f:18s}  {b:.3f} -> {o:.3f}  ({d:+.3f}){marker}")
    else:
        print(f"  {f:18s}  metric missing")

print("\nOptimized prompt versions:")
for name, p in optimized_by_name.items():
    print(f"  {name} v{p.version}")

print("\nGate decision:")
gate_pass = (
    baseline_macro is not None
    and optimized_macro is not None
    and optimized_macro > baseline_macro
    and not regressions
)
print(f"  macro ↑? {optimized_macro is not None and baseline_macro is not None and optimized_macro > baseline_macro}")
print(f"  no ≥5pt regressions? {not regressions}")
print(f"  -> PASS, run cell 15 to promote" if gate_pass else "  -> HOLD, do NOT run cell 15")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 15. Promotion (only run if cell 14 says PASS)
# MAGIC
# MAGIC Captures the current `@production` versions as `@production_previous` before moving
# MAGIC `@production` to the optimized versions. Rollback recipe: swap the two aliases.

# COMMAND ----------

# Guard: refuse to promote if cell 14 didn't pass
if not gate_pass:
    raise RuntimeError(
        "Promotion gate did not pass. Inspect the cell-14 output, fix the regression "
        "(grow GT, tune scorers, re-run optimization), and try again."
    )

# Capture current @production versions for rollback
old_schema_v = mlflow.genai.load_prompt(f"prompts:/{SCHEMA_PROMPT}@production").version
old_instr_v = mlflow.genai.load_prompt(f"prompts:/{INSTRUCTIONS_PROMPT}@production").version

mlflow.genai.set_prompt_alias(SCHEMA_PROMPT, "production_previous", version=old_schema_v)
mlflow.genai.set_prompt_alias(INSTRUCTIONS_PROMPT, "production_previous", version=old_instr_v)

# Promote
new_schema = optimized_by_name[SCHEMA_PROMPT]
new_instr = optimized_by_name[INSTRUCTIONS_PROMPT]
mlflow.genai.set_prompt_alias(SCHEMA_PROMPT, "production", version=new_schema.version)
mlflow.genai.set_prompt_alias(INSTRUCTIONS_PROMPT, "production", version=new_instr.version)

print(f"Promoted:")
print(f"  {SCHEMA_PROMPT}        v{old_schema_v} -> v{new_schema.version}")
print(f"  {INSTRUCTIONS_PROMPT}  v{old_instr_v} -> v{new_instr.version}")
print(f"\nRollback recipe (run if regressions appear in production):")
print(f"  mlflow.genai.set_prompt_alias({SCHEMA_PROMPT!r},       'production', version={old_schema_v})")
print(f"  mlflow.genai.set_prompt_alias({INSTRUCTIONS_PROMPT!r}, 'production', version={old_instr_v})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 16. Cleanup utilities
# MAGIC
# MAGIC Each GEPA iteration creates a new prompt version. After several runs the registry
# MAGIC accumulates many versions. Prune unused ones with the helper below.

# COMMAND ----------

def list_prompt_versions(name: str):
    versions = client.search_prompt_versions(name).prompt_versions
    rows = []
    for pv in versions:
        rows.append({
            "name": pv.name,
            "version": pv.version,
            "aliases": pv.aliases,
            "creation_timestamp": pv.creation_timestamp,
            "commit_message": (pv.description or "")[:80],
        })
    return pd.DataFrame(rows).sort_values("version", ascending=False)


print(f"{SCHEMA_PROMPT}:")
print(list_prompt_versions(SCHEMA_PROMPT).to_string(index=False))
print(f"\n{INSTRUCTIONS_PROMPT}:")
print(list_prompt_versions(INSTRUCTIONS_PROMPT).to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Pruning recipe (manual)
# MAGIC
# MAGIC After a successful promotion, delete every version that's not aliased to either
# MAGIC `@production` or `@production_previous`:
# MAGIC
# MAGIC ```python
# MAGIC keep = {old_schema_v, new_schema.version}
# MAGIC for pv in client.search_prompt_versions(SCHEMA_PROMPT).prompt_versions:
# MAGIC     if int(pv.version) not in keep:
# MAGIC         client.delete_prompt_version(SCHEMA_PROMPT, str(pv.version))
# MAGIC         print(f"Deleted {SCHEMA_PROMPT} v{pv.version}")
# MAGIC ```
# MAGIC
# MAGIC Run the same loop for `INSTRUCTIONS_PROMPT`. Do **not** delete versions still aliased.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Notes for follow-up adoption
# MAGIC
# MAGIC When you're ready to wire the production parse/extract pipeline to read from the
# MAGIC registry, the change pattern is:
# MAGIC
# MAGIC ```python
# MAGIC # in production/src/shared/extract_schema.py
# MAGIC import mlflow
# MAGIC EXTRACT_SCHEMA       = mlflow.genai.load_prompt(
# MAGIC     "prompts:/fins_genai.unstructured_documents.deeds_extract_schema@production"
# MAGIC ).format()
# MAGIC EXTRACT_INSTRUCTIONS = mlflow.genai.load_prompt(
# MAGIC     "prompts:/fins_genai.unstructured_documents.deeds_extract_instructions@production"
# MAGIC ).format()
# MAGIC ```
# MAGIC
# MAGIC The same swap in `notebooks/01_parse_and_extract.py` makes dev align with prod.
# MAGIC Until that happens, both files keep their hardcoded baselines and this notebook
# MAGIC is the **only** consumer of the registry-stored versions.
