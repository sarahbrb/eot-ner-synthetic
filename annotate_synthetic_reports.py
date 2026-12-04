"""Annotate synthetic radiotherapy end-of-treatment reports with the trained
NER + assertion + relation models.

The model and filtering code is NOT copied here: it is executed directly from
the code cells of ``5.inference_toxicity_event_extraction_portable.ipynb`` so
the behaviour is identical to the original inference notebook. Only the input
(JSONL ``cr_text`` fields instead of PDF/DOCX files picked with Tkinter) and
the outputs differ.

Only the families listed in FAMILIES are annotated. Two versions are
produced for every report, plus a training-format graph file built from
the filtered version (synthetic_annotations_graph.jsonl):

- ``filtered``: the exact notebook-5 pipeline (focus-section extraction,
  OMS normalisation, valid_tox / invalid_tox / first-25-token filters).
- ``raw``: the models alone on the whole report (no focus extraction, no
  filters). The cosmetic post-processing (merging fragmented locations and
  temporal expressions, de-duplicating reciprocal tox-tox links) is kept.

Unlike notebook 5, reports without any toxicity are kept
(``toxicity_events: []``).

Usage (from the project folder, in the ner-env environment):

    python annotate_synthetic_reports.py                 # everything
    python annotate_synthetic_reports.py --limit 20      # quick test
    python annotate_synthetic_reports.py --tables-only   # rebuild Excel/CSV

The run can be interrupted and restarted: reports already written to the
JSONL outputs are skipped.
"""

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = PROJECT_ROOT / "5.inference_toxicity_event_extraction_portable.ipynb"
INPUT_DIR = PROJECT_ROOT / "synthetic_reports"
OUTPUT_DIR = PROJECT_ROOT / "inference_analysis_results" / "synthetic_reports"

RAW_JSONL = OUTPUT_DIR / "synthetic_toxicity_events_raw.jsonl"
FILTERED_JSONL = OUTPUT_DIR / "synthetic_toxicity_events_filtered.jsonl"
GRAPH_JSONL = OUTPUT_DIR / "synthetic_annotations_graph.jsonl"
GRAPH_WARNINGS = OUTPUT_DIR / "synthetic_annotations_graph_warnings.txt"

# Only these generation families are annotated.
FAMILIES = ("01_comparaison_modeles", "04_fewshot", "05_sparcling_integre_v3")
REMOVED_TSV = OUTPUT_DIR / "synthetic_removed_toxicities.tsv"
EXCEL_PATH = OUTPUT_DIR / "synthetic_toxicity_table.xlsx"
RAW_CSV = OUTPUT_DIR / "synthetic_toxicity_table_raw.csv"
FILTERED_CSV = OUTPUT_DIR / "synthetic_toxicity_table_filtered.csv"

TEXT_FIELD = "cr_text"

# Part of notebook cell 7 holding the filter / post-processing definitions:
# everything between these two markers (the Tkinter selection before and the
# PDF/DOCX loop after are skipped).
CELL7_START = "def normalize_toxicity(text):"
CELL7_END = 'print(f"Found {len(document_paths)} reports.")'


# ----------------------------------------------------------------------------
# Load the notebook-5 code
# ----------------------------------------------------------------------------

def load_notebook_namespace() -> dict:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    model_cell = next(c for c in code_cells if "class ToxicityEventExtractor" in c)
    lists_cell = next(c for c in code_cells if "valid_tox = [" in c)
    loop_cell = next(c for c in code_cells if CELL7_START in c)

    start = loop_cell.index(CELL7_START)
    end = loop_cell.index(CELL7_END)
    filters_code = loop_cell[start:end]

    namespace = {"__name__": "notebook5"}
    exec(compile(model_cell, "notebook5_models", "exec"), namespace)
    exec(compile(lists_cell, "notebook5_tox_lists", "exec"), namespace)
    exec(
        compile(
            "import json, logging, re, unicodedata\n"
            "FIRST_TOXICITY_TOKEN_LIMIT = 25\n" + filters_code,
            "notebook5_filters",
            "exec",
        ),
        namespace,
    )
    return namespace


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def iter_reports():
    """Yield (report_id, metadata, text) for every synthetic report."""
    for path in sorted(INPUT_DIR.rglob("*.jsonl")):
        relative = path.relative_to(INPUT_DIR)
        family = relative.parts[0]
        if family not in FAMILIES:
            continue
        config = "/".join(relative.parts[1:-1])
        dataset_file = path.stem

        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                idx = row.get("idx", line_number)
                report_id = f"{relative.parent.as_posix()}/{dataset_file}/{idx}"
                metadata = {
                    "family": family,
                    "config": config,
                    "dataset": row.get("dataset", dataset_file),
                    "idx": idx,
                    "generator_model": row.get("model"),
                    "temperature": row.get("temperature"),
                }
                yield report_id, metadata, row.get(TEXT_FIELD) or ""


def already_done(path: Path) -> set:
    done = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        done.add(json.loads(line)["id"])
                    except (json.JSONDecodeError, KeyError):
                        pass  # truncated last line after an interruption
    return done


def truncate_partial_last_line(path: Path) -> None:
    """Drop an incomplete last line left by an interrupted run."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


# ----------------------------------------------------------------------------
# Training-format graph document (same schema as Daro's
# combined-annotated-data.graph_no_duplicate.jsonl, read by notebooks 1, 3, 4)
# ----------------------------------------------------------------------------

EVENT_ENTITY_FIELDS = ("grades", "locations", "descriptors",
                       "temporal_expressions", "related_toxicities")


def build_graph_doc(report_id, metadata, text, model_entities, model_relations,
                    final_events, warnings):
    """Build one training document from the filtered pipeline output.

    - toxicities = those kept by the notebook-5 filters, with their assertion
      as ``property``;
    - every entity attached to a kept toxicity (after location / temporal
      merging) is kept;
    - entities retained by the NER but linked to nothing are kept too (they
      would otherwise become ``O`` in the BIOES training data);
    - entities whose only links point to toxicities removed by the filters
      are dropped, as are the removed toxicities themselves.
    """
    entities = {}

    def add(entity, **extra):
        if entity["id"] in entities:
            entities[entity["id"]].update({k: v for k, v in extra.items() if v is not None})
            return
        entities[entity["id"]] = {
            "entity_id": entity["id"],
            "label": entity["label"],
            "text": text[entity["begin"]:entity["end"]],
            "begin": entity["begin"],
            "end": entity["end"],
            "ner_confidence": entity.get("ner_confidence"),
            **{k: v for k, v in extra.items() if v is not None},
        }

    for event in final_events:
        add(event["toxicity"],
            property=event["assertion"]["label"],
            assertion_confidence=event["assertion"]["confidence"])
    for event in final_events:
        for field in EVENT_ENTITY_FIELDS:
            for entity in event.get(field, []):
                add(entity)

    relations = {}
    for event in final_events:
        for rel in event.get("relations", []):
            key = (rel["source_id"], rel["target_id"], rel["relation_type"])
            if rel["source_id"] in entities and rel["target_id"] in entities:
                relations[key] = max(relations.get(key, 0.0), rel.get("confidence", 0.0))

    # Unlinked NER entities (no accepted relation at all).
    linked_ids = set()
    for rel in model_relations:
        linked_ids.update((rel["source_id"], rel["target_id"]))

    def overlaps(entity):
        return any(entity["begin"] < e["end"] and e["begin"] < entity["end"]
                   for e in entities.values())

    for entity in model_entities:
        if entity["id"] in entities or entity["label"] == "toxicité":
            continue
        if entity["id"] in linked_ids or overlaps(entity):
            continue
        add(entity, linked=False)

    ordered = sorted(entities.values(), key=lambda e: (e["begin"], e["end"]))
    for entity in ordered:
        if not entity["text"].strip():
            warnings.append(f"[{report_id}] empty entity text: {entity['entity_id']}")

    return {
        "doc_id": report_id,
        "source_doc_folder": f"{metadata['family']}/{metadata['config']}/{metadata['dataset']}",
        "text": text,
        "entities": ordered,
        "relations": [
            {
                "relation_id": f"R{index}",
                "source_id": source_id,
                "target_id": target_id,
                "relation_type": relation_type,
                "confidence": confidence,
            }
            for index, ((source_id, target_id, relation_type), confidence)
            in enumerate(sorted(relations.items()), start=1)
        ],
        "meta": {
            **metadata,
            "annotation": "silver: notebook-5 models + filters (filtered version)",
        },
    }


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------

def run_inference(ns: dict, limit=None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = (RAW_JSONL, FILTERED_JSONL, GRAPH_JSONL)
    for path in outputs:
        truncate_partial_last_line(path)

    done = already_done(RAW_JSONL) & already_done(FILTERED_JSONL) & already_done(GRAPH_JSONL)
    reports = list(iter_reports())
    if limit:
        reports = reports[:limit]
    todo = [r for r in reports if r[0] not in done]
    print(f"Reports: {len(reports)} total, {len(reports) - len(todo)} already done, "
          f"{len(todo)} to process.")
    if not todo:
        return

    # Rewrite outputs keeping only fully-done reports (in all three files).
    for path in outputs:
        if path.exists():
            kept = [l for l in path.read_text(encoding="utf-8").splitlines()
                    if l.strip() and json.loads(l)["id"] in done]
            path.write_text("".join(l + "\n" for l in kept), encoding="utf-8")

    import logging
    logging.disable(logging.CRITICAL)
    from tqdm.auto import tqdm

    print("Loading models...")
    extractor = ns["ToxicityEventExtractor"](
        ner_model_dir=ns["NER_MODEL_DIR"],
        assertion_model_dir=ns["ASSERTION_MODEL_DIR"],
        relation_model_dir=ns["RELATION_MODEL_DIR"],
        verbose=False,
    )
    print(f"Models loaded on: {extractor.device}")

    write_header = not REMOVED_TSV.exists()
    failed = 0
    start = time.time()
    graph_warnings = []

    with RAW_JSONL.open("a", encoding="utf-8") as raw_out, \
         FILTERED_JSONL.open("a", encoding="utf-8") as filtered_out, \
         GRAPH_JSONL.open("a", encoding="utf-8") as graph_out, \
         REMOVED_TSV.open("a", encoding="utf-8") as removed_out:
        if write_header:
            removed_out.write("id\texcluded_toxicities\n")

        for report_id, metadata, report in tqdm(todo, desc="Annotating", unit="report"):
            try:
                if not report.strip():
                    raise ValueError("empty cr_text")

                # ---- filtered: exact notebook-5 pipeline -------------------
                focused_text = ns["extract_focus"](report)
                focus_ok = bool(focused_text and focused_text.strip())
                inference_text = focused_text if focus_ok else ns["normalize_text"](report)
                inference_text = ns["normalize_inference_line_breaks"](inference_text)
                inference_text = ns["normalize_oms_inference_text"](inference_text)

                result = extractor.extract(inference_text)
                kept, removed = ns["filter_events_by_focus_and_valid_tox"](
                    toxicity_events=result["toxicity_events"],
                    inference_text=inference_text,
                    focus_extraction_succeeded=focus_ok,
                )
                kept = ns["merge_fragmented_locations_and_temporal_expressions"](
                    toxicity_events=kept, inference_text=inference_text)
                kept = ns["deduplicate_reciprocal_tox_tox_relations"](toxicity_events=kept)

                removed_texts = ns["unique_removed_toxicities"](removed)
                if removed_texts:
                    removed_out.write(f"{report_id}\t{', '.join(removed_texts)}\n")

                filtered_record = {
                    "id": report_id,
                    **metadata,
                    "focus_extraction_succeeded": focus_ok,
                    "inference_source": "focused_section" if focus_ok else "full_report_fallback",
                    "inference_text": inference_text,
                    "toxicity_events": kept,
                }

                # ---- raw: models only, whole report ------------------------
                raw_text = ns["normalize_text"](report)
                raw_text = ns["normalize_inference_line_breaks"](raw_text)
                raw_text = ns["normalize_oms_inference_text"](raw_text)

                raw_result = extractor.extract(raw_text)
                raw_events = ns["merge_fragmented_locations_and_temporal_expressions"](
                    toxicity_events=raw_result["toxicity_events"], inference_text=raw_text)
                raw_events = ns["deduplicate_reciprocal_tox_tox_relations"](
                    toxicity_events=raw_events)

                raw_record = {
                    "id": report_id,
                    **metadata,
                    "focus_extraction_succeeded": focus_ok,
                    "inference_source": "full_report_raw",
                    "inference_text": raw_text,
                    "toxicity_events": raw_events,
                }

                graph_doc = build_graph_doc(
                    report_id, metadata, inference_text,
                    model_entities=result["entities"],
                    model_relations=result["relations"],
                    final_events=kept,
                    warnings=graph_warnings,
                )
                graph_doc["id"] = report_id  # used for resuming

                filtered_out.write(json.dumps(filtered_record, ensure_ascii=False) + "\n")
                raw_out.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
                graph_out.write(json.dumps(graph_doc, ensure_ascii=False) + "\n")

            except Exception as error:  # keep going, report at the end
                failed += 1
                tqdm.write(f"Failed: {report_id} - {error}")

    with GRAPH_WARNINGS.open("a", encoding="utf-8") as handle:
        handle.writelines(w + "\n" for w in graph_warnings)
    print(f"Done in {time.time() - start:.0f} s. Failed reports: {failed}. "
          f"Graph warnings: {len(graph_warnings)}")


# ----------------------------------------------------------------------------
# Tables (one row per toxicity)
# ----------------------------------------------------------------------------

def _join(entities) -> str:
    return " | ".join(e.get("text", "") for e in entities or [])


def _sentence(text: str, begin: int, end: int) -> str:
    """Approximate sentence around a span, for reading the table."""
    left = max(text.rfind(c, 0, begin) for c in ".!?;\n") + 1
    rights = [i for i in (text.find(c, end) for c in ".!?;\n") if i != -1]
    right = min(rights) + 1 if rights else len(text)
    return text[left:right].strip()


def build_rows(path: Path, version: str):
    rows, reports = [], []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            events = record["toxicity_events"]
            reports.append({
                "version": version,
                "family": record["family"],
                "config": record["config"],
                "dataset": record["dataset"],
                "id": record["id"],
                "n_toxicities": len(events),
                "n_affirmed": sum(e["assertion"]["label"] == "Affirmed" for e in events),
                "focus_extraction_succeeded": record["focus_extraction_succeeded"],
            })
            for event in events:
                tox = event["toxicity"]
                rows.append({
                    "id": record["id"],
                    "family": record["family"],
                    "config": record["config"],
                    "dataset": record["dataset"],
                    "idx": record["idx"],
                    "inference_source": record["inference_source"],
                    "event_id": event["event_id"],
                    "toxicity": tox["text"],
                    "assertion": event["assertion"]["label"],
                    "assertion_confidence": round(event["assertion"]["confidence"], 4),
                    "ner_confidence": round(tox["ner_confidence"], 4),
                    "grade": _join(event["grades"]),
                    "location": _join(event["locations"]),
                    "descriptor": _join(event["descriptors"]),
                    "temporal_expression": _join(event["temporal_expressions"]),
                    "related_toxicities": _join(event["related_toxicities"]),
                    "begin": tox["begin"],
                    "end": tox["end"],
                    "sentence": _sentence(record["inference_text"], tox["begin"], tox["end"]),
                })
    return rows, reports


def build_tables() -> None:
    import pandas as pd

    raw_rows, raw_reports = build_rows(RAW_JSONL, "raw")
    filt_rows, filt_reports = build_rows(FILTERED_JSONL, "filtered")
    raw_df, filt_df = pd.DataFrame(raw_rows), pd.DataFrame(filt_rows)

    reports_df = pd.DataFrame(raw_reports + filt_reports)
    summary_df = (
        reports_df.groupby(["version", "family", "config", "dataset"])
        .agg(
            n_reports=("id", "count"),
            reports_with_toxicity=("n_toxicities", lambda s: int((s > 0).sum())),
            n_toxicities=("n_toxicities", "sum"),
            n_affirmed=("n_affirmed", "sum"),
            focus_extraction_rate=("focus_extraction_succeeded", "mean"),
        )
        .reset_index()
    )
    summary_df["n_negated"] = summary_df["n_toxicities"] - summary_df["n_affirmed"]
    summary_df["mean_toxicities_per_report"] = (
        summary_df["n_toxicities"] / summary_df["n_reports"]).round(2)
    summary_df["focus_extraction_rate"] = summary_df["focus_extraction_rate"].round(3)

    raw_df.to_csv(RAW_CSV, index=False, encoding="utf-8-sig")
    filt_df.to_csv(FILTERED_CSV, index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(EXCEL_PATH, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        filt_df.to_excel(writer, sheet_name="filtered", index=False)
        raw_df.to_excel(writer, sheet_name="raw", index=False)

    print(f"Rows: raw={len(raw_df)}, filtered={len(filt_df)}")
    print(f"Wrote {EXCEL_PATH}\n      {RAW_CSV}\n      {FILTERED_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, help="only the first N reports (test)")
    parser.add_argument("--tables-only", action="store_true",
                        help="skip inference, rebuild Excel/CSV from the JSONL")
    args = parser.parse_args()

    if not args.tables_only:
        ns = load_notebook_namespace()
        run_inference(ns, limit=args.limit)
    build_tables()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
