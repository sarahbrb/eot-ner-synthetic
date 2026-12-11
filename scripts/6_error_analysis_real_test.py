"""STEP 6 - Error analysis on the REAL test set (run at the clinic only).

For Daro's reference models and the synthetic configurations, predict every
item of the real test set and keep each prediction (not only the metrics):

- NER: entity-level matching with the same logic as strict_relaxed_metrics
  (exact / partial_same_label / wrong_label_overlap / missed / spurious);
- assertion: every toxicity, gold vs predicted, with the negation cue found
  in the sentence;
- relation: every candidate pair, gold vs predicted.

Then:
- lexical coverage: is each missed gold entity present (same label) in the
  silver annotations the configuration was trained on?
- negation cues: how often each cue occurs among the Negated training examples
  of each configuration.

Outputs:
- models/synthetic/error_analysis/ : per-item predictions (CSV) and the full
  workbook error_analysis_real_test.xlsx (13 sheets). They contain REAL text:
  the folder is git-ignored and must never be committed;
- models/synthetic/error_analysis_summary.xlsx : counts only (no text from the
  real reports), versioned.

With --cv5, the same analysis is run on the models trained with Daro's
protocol (step 7, models/synthetic_cv5/<configuration>/), and the outputs go to
models/synthetic_cv5/error_analysis/ (real text, git-ignored) and
models/synthetic_cv5/error_analysis_summary.xlsx (counts only, versioned).

Predictions are cached in error_analysis/_predictions_cache.pkl: delete it to
predict again (about 10 min on GPU for the 10 model sets).

Usage (from the repository root, ner-env environment):
    python scripts/6_error_analysis_real_test.py          # step-4 models
    python scripts/6_error_analysis_real_test.py --cv5    # step-7 models
"""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoModelForTokenClassification, AutoTokenizer)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

OUT_DIR = T.OUT_ROOT / "error_analysis"
SUMMARY_XLSX = T.OUT_ROOT / "error_analysis_summary.xlsx"
SLUGS = ["reference_real"] + list(T.CONFIGS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NEGATION_CUES = [  # checked in this order, the first match is reported
    ("absence de", r"\babsence\s+d"), ("pas de", r"\bpas\s+d"), ("sans", r"\bsans\b"),
    ("aucun(e)", r"\baucun"), ("ni", r"\bni\b"), ("ne ... pas/plus", r"\bn(e\s|')\S*.{0,40}?\b(pas|plus|jamais)\b"),
    ("non", r"\bnon\b"), ("disparition / résolution", r"\b(dispar|résol|resol|régress|regress)"),
    ("négatif / -", r"(n[ée]gati|\s-\s|\(-\))"),
]


def norm(text):
    text = unicodedata.normalize("NFKD", text.lower().replace("œ", "oe"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"^[\W_]+|[\W_]+$", "", text)).strip()


def negation_cue(sentence):
    s = sentence.lower()
    for name, pattern in NEGATION_CUES:
        if re.search(pattern, s):
            return name
    return "(none found)"


MODEL_ROOT = T.OUT_ROOT


def model_dir(slug, task):
    return T.REFERENCE_MODELS[task] if slug == "reference_real" else MODEL_ROOT / slug / task / "model"


def use_cv5_models():
    """Switch inputs and outputs to the step-7 models (models/synthetic_cv5/)."""
    global MODEL_ROOT, OUT_DIR, SUMMARY_XLSX, SLUGS
    MODEL_ROOT = T.PROJECT_ROOT / "models" / "synthetic_cv5"
    OUT_DIR = MODEL_ROOT / "error_analysis"
    SUMMARY_XLSX = MODEL_ROOT / "error_analysis_summary.xlsx"
    SLUGS = ["reference_real"] + [s for s in T.CONFIGS if (MODEL_ROOT / s / "ner" / "model").exists()]


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------

def predict_ner(slug, records):
    path = model_dir(slug, "ner")
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(path).to(DEVICE).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    rows = []
    overlap = lambda a, b: max(a["start"], b["start"]) < min(a["end"], b["end"])
    span_text = lambda toks, e: " ".join(toks[e["start"]:e["end"]])
    for rec in records:
        enc = tok([rec["tokens"]], is_split_into_words=True, truncation=True, return_tensors="pt")
        wids = enc.word_ids(batch_index=0)
        with torch.no_grad():
            ids = model(**{k: v.to(DEVICE) for k, v in enc.items()}).logits[0].argmax(-1).tolist()
        pred_tags, gold_tags, prev = [], [], None
        for pos, wid in enumerate(wids):
            if wid is not None and wid != prev:
                pred_tags.append(id2label[ids[pos]])
                gold_tags.append(rec["ner_tags"][wid])
            prev = wid
        toks = rec["tokens"][:len(gold_tags)]
        golds, preds = T.bioes_to_spans(gold_tags), T.bioes_to_spans(pred_tags)
        mg, mp, pairs = set(), set(), []
        for pi, p in enumerate(preds):
            for gi, g in enumerate(golds):
                if gi in mg or pi in mp:
                    continue
                if (p["start"], p["end"], p["label"]) == (g["start"], g["end"], g["label"]):
                    mg.add(gi); mp.add(pi); pairs.append(("exact", gi, pi))
        for same_label, kind in ((True, "partial_same_label"), (False, "wrong_label_overlap")):
            for pi, p in enumerate(preds):
                if pi in mp:
                    continue
                best, best_len = None, 0
                for gi, g in enumerate(golds):
                    if gi in mg or (same_label and p["label"] != g["label"]) or not overlap(p, g):
                        continue
                    length = min(p["end"], g["end"]) - max(p["start"], g["start"])
                    if length > best_len:
                        best, best_len = gi, length
                if best is not None:
                    mg.add(best); mp.add(pi); pairs.append((kind, best, pi))
        pairs += [("missed", gi, None) for gi in range(len(golds)) if gi not in mg]
        pairs += [("spurious", None, pi) for pi in range(len(preds)) if pi not in mp]
        for kind, gi, pi in pairs:
            g = golds[gi] if gi is not None else None
            p = preds[pi] if pi is not None else None
            boundary = ""
            if kind == "partial_same_label":
                parts = []
                if p["start"] > g["start"]: parts.append("starts_late")
                if p["start"] < g["start"]: parts.append("starts_early")
                if p["end"] < g["end"]: parts.append("ends_early")
                if p["end"] > g["end"]: parts.append("ends_late")
                boundary = "+".join(parts)
            rows.append({
                "config": slug, "doc_id": rec["doc_id"], "sentence_id": rec["id"], "kind": kind,
                "gold_label": g["label"] if g else "O", "pred_label": p["label"] if p else "O",
                "gold_text": span_text(toks, g) if g else "", "pred_text": span_text(toks, p) if p else "",
                "boundary": boundary, "sentence": rec["text"]})
    del model
    return rows


def predict_seq(slug, task, rows_in, label_names):
    path = model_dir(slug, task)
    tok = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
    preds, probs = [], []
    for start in range(0, len(rows_in), 32):
        batch = [r["text"] for r in rows_in[start:start + 32]]
        enc = tok(batch, truncation=True, padding=True, max_length=T.SEQ_MAX_LENGTH, return_tensors="pt")
        with torch.no_grad():
            p = torch.softmax(model(**{k: v.to(DEVICE) for k, v in enc.items()}).logits, -1)
        preds += p.argmax(-1).tolist()
        probs += p.max(-1).values.tolist()
    del model
    out = []
    for r, y, pr in zip(rows_in, preds, probs):
        row = {"config": slug, "doc_id": r["doc_id"], "gold": label_names[r["label"]],
               "pred": label_names[y], "confidence": round(pr, 4), "correct": r["label"] == y}
        if task == "assertion":
            row.update({"tox_text": r["tox_text"], "negation_cue": negation_cue(r["sentence_text"]),
                        "sentence": r["sentence_text"]})
        else:
            row.update({"e1_label": r["e1_label"], "e1_text": r["e1_text"], "e2_label": r["e2_label"],
                        "e2_text": r["e2_text"], "sentence": r["sentence_text"]})
        out.append(row)
    return out


# ----------------------------------------------------------------------------
# Training-data coverage
# ----------------------------------------------------------------------------

def training_vocab():
    """Per configuration: normalised entity texts by short label, and negation-cue
    counts among Negated toxicities (sentence of the toxicity)."""
    T.init_tokenizers()
    vocab = defaultdict(lambda: defaultdict(Counter))
    cues = defaultdict(Counter)
    for doc in T.read_jsonl(T.GRAPH_JSONL):
        meta = doc["meta"]
        slug = next((s for s, (f, c) in T.CONFIGS.items() if f == meta["family"] and c == meta["config"]), None)
        if slug is None:
            continue
        for ent in doc["entities"]:
            vocab[slug][T.SHORT_LABEL[ent["label"]]][norm(ent["text"])] += 1
    for slug in T.CONFIGS:
        family, config = T.CONFIGS[slug]
        docs = [d for d in T.read_jsonl(T.GRAPH_JSONL)
                if d["meta"]["family"] == family and d["meta"]["config"] == config]
        for ex in T.build_assertion_examples(docs):
            if ex["label"] == T.ASSERTION_LABELS.index("Negated"):
                sentence = re.sub(r"</?tox>", "", ex["text"])
                cues[slug][negation_cue(sentence)] += 1
    return vocab, cues


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv5", action="store_true", help="analyse the step-7 models (models/synthetic_cv5/)")
    if parser.parse_args().cv5:
        use_cv5_models()
    print(f"configurations: {', '.join(SLUGS)}", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ner_records = T.read_jsonl(T.REAL_NER_TEST)
    assertion_rows = T.read_jsonl(T.REAL_ASSERTION_TEST)
    relation_rows = T.read_jsonl(T.REAL_RELATION_TEST)

    cache = OUT_DIR / "_predictions_cache.pkl"
    if cache.exists():
        ner, asr, rel = pd.read_pickle(cache)
        print("predictions loaded from cache", flush=True)
    else:
        ner, asr, rel = [], [], []
        for slug in SLUGS:
            print(f"predicting: {slug}", flush=True)
            ner += predict_ner(slug, ner_records)
            asr += predict_seq(slug, "assertion", assertion_rows, T.ASSERTION_LABELS)
            rel += predict_seq(slug, "relation", relation_rows, T.REL_LABELS)
            torch.cuda.empty_cache()
        ner, asr, rel = pd.DataFrame(ner), pd.DataFrame(asr), pd.DataFrame(rel)
        pd.to_pickle((ner, asr, rel), cache)

    print("training-data coverage...", flush=True)
    vocab, cues = training_vocab()

    # -- NER -----------------------------------------------------------------
    gold_rows = ner[ner.kind != "spurious"]
    ner_types = (gold_rows.groupby(["config", "gold_label", "kind"]).size().unstack(fill_value=0)
                 .reindex(columns=["exact", "partial_same_label", "wrong_label_overlap", "missed"], fill_value=0))
    ner_types["gold_total"] = ner_types.sum(axis=1)
    for col in ["exact", "partial_same_label", "wrong_label_overlap", "missed"]:
        ner_types[f"{col}_%"] = (100 * ner_types[col] / ner_types["gold_total"]).round(1)
    spurious = ner[ner.kind == "spurious"].groupby(["config", "pred_label"]).size().rename("spurious")
    confusion = (ner[ner.kind == "wrong_label_overlap"].groupby(["config", "gold_label", "pred_label"])
                 .size().rename("count").reset_index())
    boundaries = (ner[ner.kind == "partial_same_label"].groupby(["config", "gold_label", "boundary"])
                  .size().rename("count").reset_index())

    missed = ner[ner.kind == "missed"].copy()
    missed["gold_norm"] = missed.gold_text.map(norm)
    missed["in_training_same_label"] = [
        vocab[c][l][t] > 0 if c != "reference_real" else None
        for c, l, t in zip(missed.config, missed.gold_label, missed.gold_norm)]
    missed["training_count_same_label"] = [
        vocab[c][l][t] if c != "reference_real" else None
        for c, l, t in zip(missed.config, missed.gold_label, missed.gold_norm)]
    synth_missed = missed[missed.config != "reference_real"].copy()
    synth_missed["in_training_same_label"] = synth_missed["in_training_same_label"].astype(bool)
    synth_missed["training_count_same_label"] = synth_missed["training_count_same_label"].astype(int)
    coverage = (synth_missed.groupby(["config", "gold_label"])
                .agg(missed=("kind", "size"), seen_in_training=("in_training_same_label", "sum"))
                .reset_index())
    coverage["unseen_%"] = (100 * (1 - coverage.seen_in_training / coverage.missed)).round(1)
    top_missed = (synth_missed.groupby(["gold_label", "gold_norm"])
                  .agg(n_configs_missing=("config", "nunique"), total_misses=("kind", "size"),
                       configs_where_unseen=("in_training_same_label", lambda s: int((~s.astype(bool)).sum())))
                  .reset_index().sort_values(["gold_label", "n_configs_missing", "total_misses"],
                                             ascending=[True, False, False]))

    # -- Assertion -----------------------------------------------------------
    neg = asr[asr.gold == "Negated"]
    asr_cues = (neg.groupby(["config", "negation_cue"]).agg(n=("correct", "size"), recognised=("correct", "sum"))
                .reset_index())
    asr_cues["recall"] = (asr_cues.recognised / asr_cues.n).round(3)
    train_cues = pd.DataFrame([{"config": s, "negation_cue": c, "train_negated_examples": n}
                               for s in cues for c, n in cues[s].items()])
    asr_false_neg = asr[(asr.gold == "Affirmed") & (asr.pred == "Negated")]

    # -- Relations -----------------------------------------------------------
    rel_conf = rel.groupby(["config", "gold", "pred"]).size().rename("count").reset_index()
    rel_errors = rel[~rel.correct]

    # -- Write ---------------------------------------------------------------
    ner.to_csv(OUT_DIR / "predictions_ner.csv", index=False, encoding="utf-8-sig")
    asr.to_csv(OUT_DIR / "predictions_assertion.csv", index=False, encoding="utf-8-sig")
    rel.to_csv(OUT_DIR / "predictions_relation.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(OUT_DIR / "error_analysis_real_test.xlsx", engine="openpyxl") as w:
        ner_types.reset_index().to_excel(w, sheet_name="ner_error_types", index=False)
        spurious.reset_index().to_excel(w, sheet_name="ner_spurious", index=False)
        confusion.to_excel(w, sheet_name="ner_label_confusion", index=False)
        boundaries.to_excel(w, sheet_name="ner_boundary_errors", index=False)
        coverage.to_excel(w, sheet_name="ner_missed_coverage", index=False)
        top_missed.to_excel(w, sheet_name="ner_top_missed", index=False)
        missed.drop(columns=["gold_norm"]).to_excel(w, sheet_name="ner_missed_all", index=False)
        asr_cues.to_excel(w, sheet_name="assertion_negation_cues", index=False)
        train_cues.to_excel(w, sheet_name="assertion_train_cues", index=False)
        asr_false_neg.to_excel(w, sheet_name="assertion_false_negated", index=False)
        neg[~neg.correct].to_excel(w, sheet_name="assertion_missed_negations", index=False)
        rel_conf.to_excel(w, sheet_name="relation_confusion", index=False)
        rel_errors.to_excel(w, sheet_name="relation_errors", index=False)
    print(f"Wrote {OUT_DIR}")

    # Counts only, no text from the real reports: safe to version.
    with pd.ExcelWriter(SUMMARY_XLSX, engine="openpyxl") as w:
        ner_types.reset_index().to_excel(w, sheet_name="ner_error_types", index=False)
        spurious.reset_index().to_excel(w, sheet_name="ner_spurious", index=False)
        confusion.to_excel(w, sheet_name="ner_label_confusion", index=False)
        boundaries.to_excel(w, sheet_name="ner_boundary_errors", index=False)
        coverage.to_excel(w, sheet_name="ner_missed_coverage", index=False)
        asr_cues.to_excel(w, sheet_name="assertion_negation_cues", index=False)
        train_cues.to_excel(w, sheet_name="assertion_train_cues", index=False)
        rel_conf.to_excel(w, sheet_name="relation_confusion", index=False)
    print(f"Wrote {SUMMARY_XLSX}")


if __name__ == "__main__":
    main()
