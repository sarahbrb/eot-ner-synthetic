"""ÉTAPE 2 - Reconstruire le jeu de test NER réel de Daro.

Pourquoi : le fichier bioes_splits/test.bioes.jsonl de Daro n'est pas
disponible. Les fichiers de test d'assertion et de relations ont été construits
sur les mêmes 150 documents (les notebooks 3 et 4 lisent leurs identifiants de
test dans test.bioes.jsonl), on peut donc reconstruire le test NER à partir
d'eux :

- toxicités        <- models/assertion_tox/assertion_test.jsonl (toutes)
- autres entités   <- models/relation_5fold_model_comparison/relation_test_holdout.jsonl
                      (toute entité qui partage une phrase avec une toxicité)

Les phrases sans toxicité sont absentes du fichier d'assertion ; celles qui
contiennent une paire grade-localisation sont récupérées depuis le fichier de
relations. Écart connu : 1 phrase / 1 expression temporelle sur les 898
entités du test de Daro.

Tokenisation et étiquetage BIOES : tokenizer du notebook 1 (copié dans le
notebook 5). Le script évalue ensuite le DrBERT fine-tuné de Daro sur le test
reconstruit (alignement + seqeval du notebook 2) pour contrôler la
reconstruction : F1 0,918 contre 0,9235 dans ses résultats.

Entrées : données RÉELLES de Daro (non fournies dans ce dépôt).
Sorties : models/entity_ner/test_reconstructed/
          - test.bioes.reconstructed.jsonl            -> utilisé aux étapes 3 et 4
          - drbert_metrics_on_reconstructed_test.json -> contrôle

Usage (depuis la racine du dépôt, environnement ner-env) :
    python scripts/2_reconstruct_real_ner_test.py
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSERTION_TEST = PROJECT_ROOT / "models/assertion_tox/assertion_test.jsonl"
RELATION_TEST = PROJECT_ROOT / "models/relation_5fold_model_comparison/relation_test_holdout.jsonl"
NER_MODEL_DIR = PROJECT_ROOT / "models/entity_ner/ner_ft_final_DrBERT"
OUT_DIR = PROJECT_ROOT / "models/entity_ner/test_reconstructed"
OUT_BIOES = OUT_DIR / "test.bioes.reconstructed.jsonl"
OUT_METRICS = OUT_DIR / "drbert_metrics_on_reconstructed_test.json"

LABEL_TO_SHORT = {
    "toxicité": "TOX", "grade": "GRADE", "localisation": "LOC",
    "expression_temporelle": "TE", "descriptor": "DESC",
}
ENTITY_LABELS = ["TOX", "DESC", "LOC", "GRADE", "TE"]
BIOES_TAGS = ["O"] + [f"{p}-{l}" for l in ["TOX", "GRADE", "LOC", "TE", "DESC"] for p in "BIES"]
DARO_TEST_METRICS = {  # models/entity_ner/ner_ft_final_DrBERT/test_eval/test_metrics.xlsx
    "f1": 0.923503, "precision": 0.919426, "recall": 0.927617,
    "TOX_f1": 0.956316, "GRADE_f1": 0.977956, "LOC_f1": 0.810811,
    "TE_f1": 0.850394, "DESC_f1": 0.733945, "macro_entity_f1": 0.865884,
    "TOX_support": 422, "GRADE_support": 248, "LOC_support": 109,
    "TE_support": 61, "DESC_support": 58,
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_tokenizer_fn():
    """tokenize_with_offsets du notebook 5 (identique au notebook 1)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _notebook5 import load_notebook_namespace
    return load_notebook_namespace()["tokenize_with_offsets"]


# ----------------------------------------------------------------------------
# 1. Reconstruction
# ----------------------------------------------------------------------------

def reconstruct(tokenize_with_offsets):
    assertion = read_jsonl(ASSERTION_TEST)
    relation = read_jsonl(RELATION_TEST)

    sentences = {}  # (doc, sentence_begin) -> sentence_text
    entities = {}   # (doc, begin, end) -> (label, text)
    for row in assertion:
        doc = str(row["doc_id"])
        sentences[(doc, row["sentence_begin"])] = row["sentence_text"]
        entities[(doc, row["tox_begin"], row["tox_end"])] = ("toxicité", row["tox_text"])
    for row in relation:
        doc = str(row["doc_id"])
        for side in ("e1", "e2"):
            entities[(doc, row[f"{side}_begin"], row[f"{side}_end"])] = (
                row[f"{side}_label"], row[f"{side}_text"])

    # Sentences known only from the relation file (e.g. a grade-location pair
    # in a sentence without toxicity): recover their start offset from e1/e2.
    for row in relation:
        doc, sent = str(row["doc_id"]), row["sentence_text"]
        if any(d == doc and b <= row["e1_begin"] and row["e1_end"] <= b + len(s)
               for (d, b), s in sentences.items()):
            continue
        for start in range(len(sent)):
            b = row["e1_begin"] - start
            if (sent[start:start + len(row["e1_text"])] == row["e1_text"]
                    and sent[row["e2_begin"] - b:row["e2_end"] - b] == row["e2_text"]):
                sentences[(doc, b)] = sent
                break

    by_sentence = defaultdict(list)
    orphans = []
    for (doc, begin, end), (label, text) in entities.items():
        key = next(((d, b) for (d, b), s in sentences.items()
                    if d == doc and b <= begin and end <= b + len(s)), None)
        if key is None:
            orphans.append((doc, begin, end, label, text))
        else:
            by_sentence[key].append({"begin": begin, "end": end, "label": label, "text": text})

    records, issues = [], Counter()
    for (doc, sent_begin), sent_text in sorted(sentences.items(), key=lambda x: (int(x[0][0]), x[0][1])):
        tokens = tokenize_with_offsets(sent_text, base_offset=sent_begin)
        tags = ["O"] * len(tokens)
        source_entities = []
        for ent in sorted(by_sentence[(doc, sent_begin)], key=lambda e: e["begin"]):
            local = sent_text[ent["begin"] - sent_begin:ent["end"] - sent_begin]
            if local != ent["text"]:
                issues["text_mismatch"] += 1
            covered = [i for i, t in enumerate(tokens)
                       if t["begin"] >= ent["begin"] and t["end"] <= ent["end"]]
            partial = [i for i, t in enumerate(tokens)
                       if t["begin"] < ent["end"] and ent["begin"] < t["end"] and i not in covered]
            if not covered or partial:
                issues["alignment_failure"] += 1
                continue
            short = LABEL_TO_SHORT[ent["label"]]
            s, e = covered[0], covered[-1]
            if any(tags[i] != "O" for i in range(s, e + 1)):
                issues["overlap"] += 1
                continue
            if s == e:
                tags[s] = f"S-{short}"
            else:
                tags[s] = f"B-{short}"
                for i in range(s + 1, e):
                    tags[i] = f"I-{short}"
                tags[e] = f"E-{short}"
            source_entities.append({**ent, "short_label": short, "start_token": s, "end_token": e})

        records.append({
            "id": f"{doc}_{sent_begin}",
            "doc_id": doc,
            "text": sent_text,
            "sentence_begin": sent_begin,
            "sentence_end": sent_begin + len(sent_text),
            "tokens": [t["text"] for t in tokens],
            "ner_tags": tags,
            "source_entities": source_entities,
        })

    return records, issues, orphans


# ----------------------------------------------------------------------------
# 2. Evaluation of Daro's DrBERT (notebook-2 alignment + compute_metrics)
# ----------------------------------------------------------------------------

def evaluate_model(records):
    import torch
    from seqeval.metrics import accuracy_score, classification_report
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(NER_MODEL_DIR, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(NER_MODEL_DIR)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}

    all_pred, all_gold = [], []
    for record in records:
        encoded = tokenizer([record["tokens"]], is_split_into_words=True,
                            truncation=True, return_tensors="pt")
        word_ids = encoded.word_ids(batch_index=0)
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in encoded.items()}).logits[0]
        pred_ids = logits.argmax(-1).tolist()

        # Same rule as make_tokenize_and_align_labels: first sub-token of each word.
        pred, gold, previous = [], [], None
        for position, word_idx in enumerate(word_ids):
            if word_idx is not None and word_idx != previous:
                pred.append(id2label[pred_ids[position]])
                gold.append(id2label[label2id[record["ner_tags"][word_idx]]])
            previous = word_idx
        all_pred.append(pred)
        all_gold.append(gold)

    # Same as evaluate.load("seqeval").compute(..., zero_division=0)
    report = classification_report(all_gold, all_pred, output_dict=True, zero_division=0)
    metrics = {
        "precision": report["micro avg"]["precision"],
        "recall": report["micro avg"]["recall"],
        "f1": report["micro avg"]["f1-score"],
        "accuracy": accuracy_score(all_gold, all_pred),
    }
    per_label = []
    for label in ENTITY_LABELS:
        entry = report.get(label, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        metrics[f"{label}_precision"] = entry["precision"]
        metrics[f"{label}_recall"] = entry["recall"]
        metrics[f"{label}_f1"] = entry["f1-score"]
        metrics[f"{label}_support"] = int(entry["support"])
        per_label.append(entry["f1-score"])
    metrics["macro_entity_f1"] = float(np.mean(per_label))
    metrics["DESC_LOC_mean_f1"] = float(np.mean([metrics["DESC_f1"], metrics["LOC_f1"]]))
    return metrics


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    records, issues, orphans = reconstruct(load_tokenizer_fn())
    with open(OUT_BIOES, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    counts = Counter(e["short_label"] for r in records for e in r["source_entities"])
    print(f"Sentences: {len(records)} | docs: {len({r['doc_id'] for r in records})}")
    print(f"Entities: {dict(counts)}  (total {sum(counts.values())})")
    print(f"Issues: {dict(issues) or 'none'} | entities outside known sentences: {len(orphans)}")
    for orphan in orphans:
        print("   orphan:", orphan)
    print(f"Wrote {OUT_BIOES}")

    metrics = evaluate_model(records)
    with open(OUT_METRICS, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(f"\n{'metric':18s} {'reconstructed':>13s} {'Daro (orig.)':>13s} {'diff':>8s}")
    for key, original in DARO_TEST_METRICS.items():
        value = metrics[key]
        print(f"{key:18s} {value:13.4f} {original:13.4f} {value - original:+8.4f}")
    print(f"Wrote {OUT_METRICS}")


if __name__ == "__main__":
    main()
