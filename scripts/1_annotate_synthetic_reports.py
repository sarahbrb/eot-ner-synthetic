"""ÉTAPE 1 - Annoter automatiquement les comptes rendus synthétiques.

Entrée  : synthetic_reports/<famille>/<configuration>/{metabric,seer}.jsonl
          (champ ``cr_text``), familles listées dans FAMILIES.
Modèles : les modèles de Daro entraînés sur données réelles
          (models/entity_ner/, models/assertion_tox/,
          models/relation_5fold_model_comparison/), non fournis dans ce dépôt.
Sorties : inference_analysis_results/synthetic_reports/
          - synthetic_annotations_graph.jsonl       -> données d'entraînement (étape 4)
          - synthetic_toxicity_events_filtered.jsonl / _raw.jsonl
          - synthetic_toxicity_table.xlsx (+ CSV)  -> une ligne par toxicité
          - synthetic_removed_toxicities.tsv        -> toxicités retirées par les filtres

Le code des modèles et des filtres n'est PAS recopié : il est exécuté depuis
le notebook 5 (voir _notebook5.py), donc le comportement est identique.
Seules l'entrée (JSONL au lieu de PDF/DOCX) et la forme des sorties changent.

Deux versions par compte rendu :
- ``filtered`` : le pipeline exact du notebook 5 (section ciblée,
  normalisation OMS, listes valid_tox / invalid_tox, règle des 25 premiers
  tokens). C'est elle qui alimente le fichier graphe d'entraînement.
- ``raw`` : les modèles seuls sur le compte rendu entier, sans filtres (les
  post-traitements cosmétiques - fusion des localisations / expressions
  temporelles fragmentées, dédoublonnage tox-tox - sont conservés).
Contrairement au notebook 5, les comptes rendus sans toxicité sont gardés
(``toxicity_events: []``).

Usage (depuis la racine du dépôt, environnement ner-env) :
    python scripts/1_annotate_synthetic_reports.py                 # tout
    python scripts/1_annotate_synthetic_reports.py --limit 20      # test rapide
    python scripts/1_annotate_synthetic_reports.py --tables-only   # tableaux seulement

Reprise possible après interruption : les comptes rendus déjà écrits sont
ignorés. Les fichiers .jsonl.gz du dépôt sont décompressés automatiquement.
"""

import argparse
import gzip
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _notebook5 import load_notebook_namespace  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "synthetic_reports"
OUTPUT_DIR = PROJECT_ROOT / "inference_analysis_results" / "synthetic_reports"

RAW_JSONL = OUTPUT_DIR / "synthetic_toxicity_events_raw.jsonl"
FILTERED_JSONL = OUTPUT_DIR / "synthetic_toxicity_events_filtered.jsonl"
GRAPH_JSONL = OUTPUT_DIR / "synthetic_annotations_graph.jsonl"
GRAPH_WARNINGS = OUTPUT_DIR / "synthetic_annotations_graph_warnings.txt"

# Seules ces familles de génération sont annotées.
FAMILIES = ("01_comparaison_modeles", "04_fewshot", "05_sparcling_integre_v3")
REMOVED_TSV = OUTPUT_DIR / "synthetic_removed_toxicities.tsv"
EXCEL_PATH = OUTPUT_DIR / "synthetic_toxicity_table.xlsx"
RAW_CSV = OUTPUT_DIR / "synthetic_toxicity_table_raw.csv"
FILTERED_CSV = OUTPUT_DIR / "synthetic_toxicity_table_filtered.csv"

TEXT_FIELD = "cr_text"


def unpack_gzipped_outputs() -> None:
    """Décompresse les sorties livrées en .jsonl.gz si la version .jsonl manque."""
    for path in (RAW_JSONL, FILTERED_JSONL, GRAPH_JSONL):
        gz_path = path.with_name(path.name + ".gz")
        if not path.exists() and gz_path.exists():
            print(f"Décompression de {gz_path.name}")
            with gzip.open(gz_path, "rb") as src, open(path, "wb") as dst:
                shutil.copyfileobj(src, dst)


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

    unpack_gzipped_outputs()
    if not args.tables_only:
        ns = load_notebook_namespace()
        run_inference(ns, limit=args.limit)
    build_tables()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
