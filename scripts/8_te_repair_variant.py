"""STEP 8 (variant, not the main pipeline) - Silver annotation with a TE-only
BIOES repair, then Daro's 5-fold protocol (step 7).

Daro's notebook-5 decoder (bioes_to_entities) turns every ill-formed span that
starts without B- (e.g. ``fin/I-TE de/I-TE traitement/E-TE``, produced on the
section title "Bilan de fin de traitement") into separate one-token entities.
Here, for temporal expressions ONLY, such an orphan run of TE tags is
rewritten into a well-formed span before decoding (``B-TE I-TE E-TE``, or
``S-TE`` for a single token). All other labels, the models, thresholds,
filters and merging steps are unchanged.

This variant was tested on sparcling_cas_tol_v3 and brought no gain
(see the README); the published results use the unmodified silver.

Outputs (the main results are untouched):
  inference_analysis_results/synthetic_reports_te_repair/    (silver, not versioned)
  models/synthetic_cv5_te_repair/<configuration>/<task>/     (results.json versioned)

Usage (from the repository root, ner-env environment):
    python scripts/8_te_repair_variant.py --selftest
    python scripts/8_te_repair_variant.py --config sparcling_cas_tol_v3
"""

import argparse
import importlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

LABEL = "TE"
REPAIRS = Counter()


def repair_te_tags(tags):
    """Rewrite orphan TE runs (starting with I-TE / E-TE) into valid BIOES."""
    tags = list(tags)
    i = 0
    while i < len(tags):
        prev = tags[i - 1] if i else "O"
        if tags[i] in (f"I-{LABEL}", f"E-{LABEL}") and prev not in (f"B-{LABEL}", f"I-{LABEL}"):
            j = i  # run: I-TE* optionally closed by one E-TE
            while j + 1 < len(tags) and tags[j] == f"I-{LABEL}" and tags[j + 1] in (f"I-{LABEL}", f"E-{LABEL}"):
                j += 1
            n = j - i + 1
            tags[i:j + 1] = [f"S-{LABEL}"] if n == 1 else (
                [f"B-{LABEL}"] + [f"I-{LABEL}"] * (n - 2) + [f"E-{LABEL}"])
            REPAIRS["runs"] += 1
            REPAIRS["tokens_merged" if n > 1 else "single"] += n if n > 1 else 1
            i = j + 1
            continue
        i += 1
    return tags


def patched_namespace(A):
    ns = A.load_notebook_namespace()
    original = ns["bioes_to_entities"]
    ns["bioes_to_entities"] = lambda tags: original(repair_te_tags(tags))
    return ns


def selftest():
    cases = {
        "fin/I de/I traitement/E": (["O", "I-TE", "I-TE", "E-TE"], ["O", "B-TE", "I-TE", "E-TE"]),
        "de/I traitement/E":       (["O", "O", "I-TE", "E-TE"], ["O", "O", "B-TE", "E-TE"]),
        "orphan I then O":         (["I-TE", "I-TE", "O"], ["B-TE", "E-TE", "O"]),
        "single orphan E":         (["O", "E-TE", "O"], ["O", "S-TE", "O"]),
        "valid span untouched":    (["B-TE", "I-TE", "E-TE"], ["B-TE", "I-TE", "E-TE"]),
        "two spans":               (["B-TE", "E-TE", "I-TE", "E-TE"], ["B-TE", "E-TE", "B-TE", "E-TE"]),
        "other labels untouched":  (["I-LOC", "E-LOC", "I-DESC"], ["I-LOC", "E-LOC", "I-DESC"]),
    }
    ok = True
    for name, (tags, expected) in cases.items():
        got = repair_te_tags(tags)
        ok &= got == expected
        print(f"{'OK ' if got == expected else 'BAD'} {name}: {tags} -> {got}")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--config", choices=list(T.CONFIGS))
    parser.add_argument("--tasks", default="ner,assertion,relation")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not args.config:
        parser.error("--config is required (or --selftest)")
    family, _ = T.CONFIGS[args.config]

    # ---- 1. silver annotation (step 1 code) into a separate folder ----------
    A = importlib.import_module("1_annotate_synthetic_reports")
    out = A.PROJECT_ROOT / "inference_analysis_results" / "synthetic_reports_te_repair"
    out.mkdir(parents=True, exist_ok=True)
    A.OUTPUT_DIR = out
    A.RAW_JSONL = out / "synthetic_toxicity_events_raw.jsonl"
    A.FILTERED_JSONL = out / "synthetic_toxicity_events_filtered.jsonl"
    A.GRAPH_JSONL = out / "synthetic_annotations_graph.jsonl"
    A.GRAPH_WARNINGS = out / "synthetic_annotations_graph_warnings.txt"
    A.REMOVED_TSV = out / "synthetic_removed_toxicities.tsv"
    A.EXCEL_PATH = out / "synthetic_toxicity_table.xlsx"
    A.RAW_CSV = out / "synthetic_toxicity_table_raw.csv"
    A.FILTERED_CSV = out / "synthetic_toxicity_table_filtered.csv"
    A.FAMILIES = (family,)
    A.run_inference(patched_namespace(A))
    A.build_tables()
    print(f"TE repairs: {dict(REPAIRS)}", flush=True)

    # ---- 2. Daro's 5-fold protocol (step 7) on the repaired silver -----------
    C = importlib.import_module("7_train_daro_protocol")
    T.GRAPH_JSONL = A.GRAPH_JSONL
    C.OUT_ROOT = T.PROJECT_ROOT / "models" / "synthetic_cv5_te_repair"
    T.init_tokenizers()
    C.run(args.config, [t for t in args.tasks.split(",") if t])
    T.log("DONE")


if __name__ == "__main__":
    main()
