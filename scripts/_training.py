"""Module partagé (ne se lance pas directement) : entraînement et évaluation.

Contient toute la logique utilisée par les étapes 3, 4 et 5 :
- CONFIGS : les 9 configurations synthétiques ;
- construction des exemples NER / assertion / relations à partir du fichier
  graphe des annotations silver ;
- entraînement (Hugging Face Trainer) et choix du nombre d'epochs ;
- évaluation sur le test réel de Daro (``evaluate_on_real``) ;
- ``run_config`` (étape 4), ``run_reference`` (étape 3), ``summary`` (étape 5).

Tout ce qui compte pour la comparabilité vient des notebooks de Daro :
- modèles de base : DrBERT-7GB (NER), AliBERT-7GB (assertion),
  CamemBERT-bio (relations) -- les modèles *de base*, pas les fine-tunés ;
- construction des exemples : notebook 1 (BIOES, phrases avec entités
  seulement), notebook 3 (balises <tox>), notebook 4 (balises <e1_x>/<e2_x>,
  paires NONE, NONE ramené à 2 fois le nombre de paires positives) ;
- hyperparamètres : lr 2e-5, batch 8, weight decay 0,01, perte pondérée par
  classe (assertion, relations), early stopping de patience 3, même métrique
  de sélection (macro_entity_f1 / macro_f1 / positive_macro_f1), mêmes
  nombres maximaux d'epochs ;
- protocole : epochs choisies sur des données de validation avec early
  stopping, puis modèle final entraîné sur toutes les données pendant ce
  nombre d'epochs. Daro utilisait 5 folds et l'epoch médiane ; ici un seul
  split 90/10 groupé par patiente synthétique ;
- métriques de test : seqeval + appariement strict / relaxed de Daro
  (notebook 2), compute_assertion_metrics (notebook 3),
  compute_relation_metrics (notebook 4).
"""

import gc
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRAPH_JSONL = PROJECT_ROOT / "inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl"
OUT_ROOT = PROJECT_ROOT / "models/synthetic"
WORK_ROOT = PROJECT_ROOT / "models/synthetic/_selection_runs"

REAL_NER_TEST = PROJECT_ROOT / "models/entity_ner/test_reconstructed/test.bioes.reconstructed.jsonl"
REAL_ASSERTION_TEST = PROJECT_ROOT / "models/assertion_tox/assertion_test.jsonl"
REAL_RELATION_TEST = PROJECT_ROOT / "models/relation_5fold_model_comparison/relation_test_holdout.jsonl"
REFERENCE_MODELS = {
    "ner": PROJECT_ROOT / "models/entity_ner/ner_ft_final_DrBERT",
    "assertion": PROJECT_ROOT / "models/assertion_tox/final_alibert_7gb_assertion_model",
    "relation": PROJECT_ROOT / "models/relation_5fold_model_comparison/final_model/camembert_bio",
}

CONFIGS = {
    "medgemma_5shot_0.3": ("01_comparaison_modeles", "medgemma27b/5shot_0.3"),
    "medgemma_5shot_0.5": ("01_comparaison_modeles", "medgemma27b/5shot_0.5"),
    "fewshot_5parmi12": ("04_fewshot", "5parmi12"),
    "fewshot_5parmi12_noms": ("04_fewshot", "5parmi12_noms"),
    "fewshot_5parmi12_noms_forme": ("04_fewshot", "5parmi12_noms_forme"),
    "fewshot_6parmi12": ("04_fewshot", "6parmi12"),
    "fewshot_7parmi12": ("04_fewshot", "7parmi12"),
    "sparcling_v3_t0.3": ("05_sparcling_integre_v3", "integre_v3_t0.3"),
    "sparcling_v3_t0.5": ("05_sparcling_integre_v3", "integre_v3_t0.5"),
}

BASE_MODELS = {
    "ner": "Dr-BERT/DrBERT-7GB",
    "assertion": "quinten-datalab/AliBERT-7GB",
    "relation": "almanach/camembert-bio-base",
}
TASKS = ("ner", "assertion", "relation")

SEED = 42
DEV_FRACTION = 0.10
LEARNING_RATE = 2e-5
TRAIN_BATCH = 8
WEIGHT_DECAY = 0.01
PATIENCE = 3
MAX_EPOCHS = {"ner": 30, "assertion": 20, "relation": 20}        # Daro's CV settings
EVAL_BATCH = {"ner": 8, "assertion": 16, "relation": 16}
SELECTION_METRIC = {"ner": "macro_entity_f1", "assertion": "macro_f1",
                    "relation": "positive_macro_f1"}
SEQ_MAX_LENGTH = 256
NEGATIVE_TO_POSITIVE_RATIO = 2.0

# ---- labels (identical to Daro) -------------------------------------------
BIOES_TAGS = ["O"] + [f"{p}-{l}" for l in ["TOX", "GRADE", "LOC", "TE", "DESC"] for p in "BIES"]
ENTITY_LABELS = ["TOX", "DESC", "LOC", "GRADE", "TE"]
SHORT_LABEL = {"toxicité": "TOX", "grade": "GRADE", "localisation": "LOC",
               "expression_temporelle": "TE", "descriptor": "DESC"}
ASSERTION_LABELS = ["Negated", "Affirmed"]
REL_LABELS = ["NONE", "rel_tox_graimp", "rel_tox_loc", "rel_tox_desc",
              "rel_tox_temp", "rel_tox_tox", "rel_grade_loc"]
VALID_RELATIONS = {
    ("toxicité", "grade"): "rel_tox_graimp",
    ("toxicité", "localisation"): "rel_tox_loc",
    ("toxicité", "descriptor"): "rel_tox_desc",
    ("toxicité", "expression_temporelle"): "rel_tox_temp",
    ("toxicité", "toxicité"): "rel_tox_tox",
    ("grade", "localisation"): "rel_grade_loc",
}
ASSERTION_SPECIAL_TOKENS = {"additional_special_tokens": ["<tox>", "</tox>"]}
RELATION_SPECIAL_TOKENS = {"additional_special_tokens": [
    f"<{s}{t}>" for t in ("tox", "grade", "loc", "desc", "te") for s in ("e1_", "/e1_")
] + [f"<{s}{t}>" for t in ("tox", "grade", "loc", "desc", "te") for s in ("e2_", "/e2_")]}
ENTITY_SHORT_TYPE = {"toxicité": "tox", "grade": "grade", "localisation": "loc",
                     "descriptor": "desc", "expression_temporelle": "te"}


def log(message=""):
    print(message, flush=True)


def read_jsonl(path):
    """Read a JSONL file, or its gzipped copy (path + '.gz') if only that exists."""
    path = Path(path)
    gz_path = path.with_name(path.name + ".gz")
    if not path.exists() and gz_path.exists():
        import gzip
        handle = gzip.open(gz_path, "rt", encoding="utf-8")
    else:
        handle = open(path, encoding="utf-8")
    with handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=float)


# ============================================================================
# Sentence splitting / tokenisation (notebooks 1, 3, 4 -- shared code)
# ============================================================================

def notebook_tokenizer():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _notebook5 import load_notebook_namespace
    ns = load_notebook_namespace()
    return ns["split_sentences_with_offsets"], ns["tokenize_with_offsets"]


def init_tokenizers():
    """Charge le découpage en phrases / la tokenisation du notebook 5 (nécessaire
    avant de construire des exemples, donc avant run_config)."""
    global SPLIT_SENTENCES, TOKENIZE_WITH_OFFSETS
    SPLIT_SENTENCES, TOKENIZE_WITH_OFFSETS = notebook_tokenizer()


SPLIT_SENTENCES, TOKENIZE_WITH_OFFSETS = None, None


# ============================================================================
# Example construction
# ============================================================================

def build_ner_records(docs):
    """Notebook 1: one record per sentence that contains at least one entity."""
    records, issues = [], Counter()
    for doc in docs:
        text = doc["text"]
        for sent_idx, (sent_begin, sent_end, sent_text) in enumerate(SPLIT_SENTENCES(text), start=1):
            ents = [e for e in doc["entities"] if e["begin"] >= sent_begin and e["end"] <= sent_end]
            if not ents:
                continue
            toks = TOKENIZE_WITH_OFFSETS(sent_text, base_offset=sent_begin)
            tags, ok = ["O"] * len(toks), True
            for ent in sorted(ents, key=lambda e: e["begin"]):
                covered = [i for i, t in enumerate(toks) if t["begin"] >= ent["begin"] and t["end"] <= ent["end"]]
                if (not covered or toks[covered[0]]["begin"] != ent["begin"]
                        or toks[covered[-1]]["end"] != ent["end"]):
                    issues["alignment_failure"] += 1
                    ok = False
                    break
                s, e = covered[0], covered[-1]
                if any(tags[i] != "O" for i in range(s, e + 1)):
                    issues["token_overlap"] += 1
                    ok = False
                    break
                lab = SHORT_LABEL[ent["label"]]
                if s == e:
                    tags[s] = f"S-{lab}"
                else:
                    tags[s], tags[e] = f"B-{lab}", f"E-{lab}"
                    for i in range(s + 1, e):
                        tags[i] = f"I-{lab}"
            if not ok:
                continue  # notebook 1 drops sentences with alignment issues
            records.append({"id": f"{doc['doc_id']}_s{sent_idx}", "doc_id": doc["doc_id"],
                            "text": sent_text, "tokens": [t["text"] for t in toks], "ner_tags": tags})
    return records, issues


def build_assertion_examples(docs):
    """Notebook 3: build_assertion_examples_from_doc."""
    label2id = {l: i for i, l in enumerate(ASSERTION_LABELS)}
    examples = []
    for doc in docs:
        text, sentences = doc["text"], SPLIT_SENTENCES(doc["text"])
        for ent in doc["entities"]:
            if ent["label"] != "toxicité" or ent.get("property") not in label2id:
                continue
            sent = next(((b, e, s) for b, e, s in sentences if ent["begin"] >= b and ent["end"] <= e), None)
            if sent is None:
                continue
            b, _, s = sent
            lb, le = ent["begin"] - b, ent["end"] - b
            examples.append({"id": f"{doc['doc_id']}_tox_{ent['entity_id']}", "doc_id": doc["doc_id"],
                             "text": f"{s[:lb]}<tox>{s[lb:le]}</tox>{s[le:]}",
                             "label": label2id[ent["property"]]})
    return examples


def mark_pair_in_sentence(sentence_text, sent_begin, ent1, ent2):
    """Notebook 4, verbatim logic."""
    spans = [
        (ent1["begin"] - sent_begin, ent1["end"] - sent_begin,
         f"<e1_{ENTITY_SHORT_TYPE[ent1['label']]}>", f"</e1_{ENTITY_SHORT_TYPE[ent1['label']]}>"),
        (ent2["begin"] - sent_begin, ent2["end"] - sent_begin,
         f"<e2_{ENTITY_SHORT_TYPE[ent2['label']]}>", f"</e2_{ENTITY_SHORT_TYPE[ent2['label']]}>"),
    ]
    spans.sort(key=lambda x: x[0], reverse=True)
    marked = sentence_text
    for b, e, left, right in spans:
        marked = marked[:e] + right + marked[e:]
        marked = marked[:b] + left + marked[b:]
    return marked


def build_relation_examples(docs):
    """Notebook 4: build_relation_examples_from_doc (all valid same-sentence pairs)."""
    label2id = {l: i for i, l in enumerate(REL_LABELS)}
    examples = []
    for doc in docs:
        lookup = {(r["source_id"], r["target_id"]): r["relation_type"]
                  for r in doc["relations"] if r["relation_type"] in label2id}
        for sent_idx, (b, f, s) in enumerate(SPLIT_SENTENCES(doc["text"]), start=1):
            ents = [e for e in doc["entities"] if e["begin"] >= b and e["end"] <= f]
            for e1 in ents:
                for e2 in ents:
                    if e1["entity_id"] == e2["entity_id"] or (e1["label"], e2["label"]) not in VALID_RELATIONS:
                        continue
                    label_text = lookup.get((e1["entity_id"], e2["entity_id"]), "NONE")
                    examples.append({"id": f"{doc['doc_id']}_s{sent_idx}_{e1['entity_id']}_{e2['entity_id']}",
                                     "doc_id": doc["doc_id"], "text": mark_pair_in_sentence(s, b, e1, e2),
                                     "label_text": label_text, "label": label2id[label_text]})
    return examples


def downsample_none(rows, ratio=2.0, seed=42):
    """Notebook 4, verbatim."""
    rng = random.Random(seed)
    positives = [x for x in rows if x["label_text"] != "NONE"]
    negatives = [x for x in rows if x["label_text"] == "NONE"]
    max_neg = int(len(positives) * ratio)
    if len(negatives) > max_neg:
        negatives = rng.sample(negatives, max_neg)
    balanced = positives + negatives
    rng.shuffle(balanced)
    return balanced


def compute_class_weights(rows, num_classes):
    """Notebooks 3/4: n / (k * count), 0 for an absent class."""
    import torch
    counts = Counter(x["label"] for x in rows)
    return torch.tensor([0.0 if counts[i] == 0 else len(rows) / (num_classes * counts[i])
                         for i in range(num_classes)], dtype=torch.float)


# ============================================================================
# Metrics (Daro's code)
# ============================================================================

def seqeval_metrics(gold_tags, pred_tags):
    """Notebook 2 compute_metrics (evaluate's seqeval = seqeval default mode)."""
    from seqeval.metrics import accuracy_score, classification_report
    report = classification_report(gold_tags, pred_tags, output_dict=True, zero_division=0)
    m = {"precision": report["micro avg"]["precision"], "recall": report["micro avg"]["recall"],
         "f1": report["micro avg"]["f1-score"], "accuracy": accuracy_score(gold_tags, pred_tags)}
    f1s = []
    for lab in ENTITY_LABELS:
        r = report.get(lab, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        m[f"{lab}_precision"], m[f"{lab}_recall"] = r["precision"], r["recall"]
        m[f"{lab}_f1"], m[f"{lab}_support"] = r["f1-score"], int(r["support"])
        f1s.append(r["f1-score"])
    m["macro_entity_f1"] = float(np.mean(f1s))
    m["DESC_LOC_mean_f1"] = float(np.mean([m["DESC_f1"], m["LOC_f1"]]))
    return m


def bioes_to_spans(tags):
    """Notebook 2 (error analysis) bioes_to_entities."""
    entities, i = [], 0
    while i < len(tags):
        tag = tags[i]
        prefix, label = ("O", None) if tag == "O" else (tag.split("-", 1) if "-" in tag else (tag, None))
        if prefix == "O" or label is None:
            i += 1
            continue
        if prefix == "S":
            entities.append({"start": i, "end": i + 1, "label": label})
            i += 1
            continue
        if prefix == "B":
            start = i
            i += 1
            while i < len(tags):
                nt = tags[i]
                np_, nl = ("O", None) if nt == "O" else (nt.split("-", 1) if "-" in nt else (nt, None))
                if nl != label:
                    break
                if np_ == "I":
                    i += 1
                    continue
                if np_ == "E":
                    i += 1
                    break
                break
            entities.append({"start": start, "end": i, "label": label})
            continue
        if prefix in {"I", "E"}:
            entities.append({"start": i, "end": i + 1, "label": label})
        i += 1
    return entities


def strict_relaxed_metrics(gold_tags_list, pred_tags_list):
    """Notebook 2 build_entity_error_table + summarize_strict_and_partial +
    per-entity strict/partial table (cells 67-68)."""
    rows, total_gold, total_pred = [], 0, 0
    overlap = lambda a, b: max(a["start"], b["start"]) < min(a["end"], b["end"])
    for gold_tags, pred_tags in zip(gold_tags_list, pred_tags_list):
        golds, preds = bioes_to_spans(gold_tags), bioes_to_spans(pred_tags)
        total_gold += len(golds)
        total_pred += len(preds)
        mg, mp = set(), set()
        for pi, p in enumerate(preds):
            for gi, g in enumerate(golds):
                if gi in mg or pi in mp:
                    continue
                if (p["start"], p["end"], p["label"]) == (g["start"], g["end"], g["label"]):
                    mg.add(gi); mp.add(pi)
                    rows.append(("exact", g["label"], p["label"]))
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
                    mg.add(best); mp.add(pi)
                    rows.append((kind, golds[best]["label"], p["label"]))
        rows += [("missed", g["label"], "O") for gi, g in enumerate(golds) if gi not in mg]
        rows += [("spurious", "O", p["label"]) for pi, p in enumerate(preds) if pi not in mp]

    f1 = lambda p, r: 0.0 if p + r == 0 else 2 * p * r / (p + r)
    exact = sum(r[0] == "exact" for r in rows)
    partial = sum(r[0] == "partial_same_label" for r in rows)
    out = {}
    for name, correct in (("strict", exact), ("relaxed", exact + partial)):
        p = correct / total_pred if total_pred else 0.0
        r = correct / total_gold if total_gold else 0.0
        out[f"{name}_micro_precision"], out[f"{name}_micro_recall"], out[f"{name}_micro_f1"] = p, r, f1(p, r)
    for lab in ENTITY_LABELS:
        gold_total = sum(g == lab and k != "spurious" for k, g, _ in rows)
        pred_total = sum(p == lab and k != "missed" for k, _, p in rows)
        ex = sum(k == "exact" and g == lab for k, g, _ in rows)
        pa = sum(k == "partial_same_label" and g == lab for k, g, _ in rows)
        for name, correct in (("strict", ex), ("relaxed", ex + pa)):
            p = correct / pred_total if pred_total else 0.0
            r = correct / gold_total if gold_total else 0.0
            out[f"{name}_{lab}_f1"] = f1(p, r)
    for name in ("strict", "relaxed"):
        out[f"{name}_macro_f1"] = float(np.mean([out[f"{name}_{l}_f1"] for l in ENTITY_LABELS]))
    out["gold_entities"], out["pred_entities"] = total_gold, total_pred
    return out


def assertion_metrics(labels, preds):
    """Notebook 3 compute_assertion_metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary", pos_label=1, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    pp, pr, pf, ps = precision_recall_fscore_support(labels, preds, labels=[0, 1], average=None, zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f,
            "macro_precision": mp, "macro_recall": mr, "macro_f1": mf,
            "negated_precision": pp[0], "negated_recall": pr[0], "negated_f1": pf[0], "negated_support": int(ps[0]),
            "affirmed_precision": pp[1], "affirmed_recall": pr[1], "affirmed_f1": pf[1], "affirmed_support": int(ps[1])}


def relation_metrics(labels, preds):
    """Notebook 4 compute_relation_metrics."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    order = list(range(len(REL_LABELS)))
    m = {"accuracy": accuracy_score(labels, preds)}
    for avg in ("macro", "micro"):
        p, r, f, _ = precision_recall_fscore_support(labels, preds, labels=order, average=avg, zero_division=0)
        m[f"{avg}_precision"], m[f"{avg}_recall"], m[f"{avg}_f1"] = p, r, f
    p, r, f, _ = precision_recall_fscore_support(labels, preds, labels=order[1:], average="macro", zero_division=0)
    m["positive_macro_precision"], m["positive_macro_recall"], m["positive_macro_f1"] = p, r, f
    pp, pr, pf, ps = precision_recall_fscore_support(labels, preds, labels=order, average=None, zero_division=0)
    for i, lab in enumerate(REL_LABELS):
        m[f"{lab}_precision"], m[f"{lab}_recall"], m[f"{lab}_f1"], m[f"{lab}_support"] = pp[i], pr[i], pf[i], int(ps[i])
    return m


# ============================================================================
# Hugging Face plumbing
# ============================================================================

def load_tokenizer(model_name, special_tokens=None):
    """Daro's loader, incl. the DrBERT fast-tokenizer fallback."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if not getattr(tokenizer, "is_fast", False):
            tokenizer = None
    except Exception as error:
        log(f"[warning] AutoTokenizer failed for {model_name}: {type(error).__name__}")
    if tokenizer is None:
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(model_name, allow_patterns=["tokenizer.json"]))
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(local / "tokenizer.json"), bos_token="<s>", eos_token="</s>",
            unk_token="<unk>", sep_token="</s>", cls_token="<s>", pad_token="<pad>", mask_token="<mask>")
        tokenizer.model_max_length = 512
    if special_tokens:
        tokenizer.add_special_tokens(special_tokens)
    return tokenizer


def make_weighted_trainer_class():
    from torch.nn import CrossEntropyLoss
    from transformers import Trainer

    class WeightedTrainer(Trainer):
        """Notebooks 3/4 WeightedTrainer."""
        def __init__(self, class_weights=None, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            if labels is None:
                labels = inputs.get("label")
            outputs = model(**{k: v for k, v in inputs.items() if k not in {"labels", "label"}})
            logits = outputs.logits
            loss_fct = CrossEntropyLoss(weight=self.class_weights.to(logits.device)
                                        if self.class_weights is not None else None)
            loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    return WeightedTrainer


def tokenize_ner(records, tokenizer):
    """Notebook 2 make_tokenize_and_align_labels (first sub-token labelled)."""
    from datasets import Dataset
    label2id = {t: i for i, t in enumerate(BIOES_TAGS)}
    ds = Dataset.from_dict({"tokens": [r["tokens"] for r in records],
                            "ner_tags": [[label2id[t] for t in r["ner_tags"]] for r in records]})

    def align(batch):
        enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, padding=False)
        all_labels = []
        for i, word_labels in enumerate(batch["ner_tags"]):
            prev, labels = None, []
            for wid in enc.word_ids(batch_index=i):
                labels.append(-100 if wid is None or wid == prev else word_labels[wid])
                prev = wid
            all_labels.append(labels)
        enc["labels"] = all_labels
        return enc

    return ds.map(align, batched=True, remove_columns=ds.column_names)


def tokenize_seq(rows, tokenizer):
    from datasets import Dataset
    ds = Dataset.from_dict({"text": [r["text"] for r in rows], "label": [r["label"] for r in rows]})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, padding=False, max_length=SEQ_MAX_LENGTH),
                  batched=True, remove_columns=["text"])


def ner_compute_metrics_fn():
    id2label = dict(enumerate(BIOES_TAGS))

    def compute(p):
        logits, labels = p
        preds = np.argmax(logits, axis=2)
        gold = [[id2label[l] for pr, l in zip(prow, lrow) if l != -100] for prow, lrow in zip(preds, labels)]
        pred = [[id2label[pr] for pr, l in zip(prow, lrow) if l != -100] for prow, lrow in zip(preds, labels)]
        return seqeval_metrics(gold, pred)

    return compute


def seq_compute_metrics_fn(task):
    def compute(p):
        logits, labels = p
        preds = np.argmax(logits, axis=1)
        return assertion_metrics(labels, preds) if task == "assertion" else relation_metrics(labels, preds)
    return compute


def train_model(task, train_rows, val_rows, output_dir, num_epochs, seed):
    """One training run. With val_rows: early stopping (selection run).
    Without: fixed number of epochs (final run). Returns (trainer, best_epoch)."""
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoModelForTokenClassification,
                              DataCollatorForTokenClassification, DataCollatorWithPadding,
                              EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)
    set_seed(seed)
    model_name = BASE_MODELS[task]
    selection = val_rows is not None

    if task == "ner":
        tokenizer = load_tokenizer(model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name, num_labels=len(BIOES_TAGS),
            id2label=dict(enumerate(BIOES_TAGS)), label2id={t: i for i, t in enumerate(BIOES_TAGS)})
        train_ds = tokenize_ner(train_rows, tokenizer)
        val_ds = tokenize_ner(val_rows, tokenizer) if selection else None
        collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
        trainer_cls, extra, compute = Trainer, {}, ner_compute_metrics_fn()
    else:
        labels = ASSERTION_LABELS if task == "assertion" else REL_LABELS
        special = ASSERTION_SPECIAL_TOKENS if task == "assertion" else RELATION_SPECIAL_TOKENS
        if task == "relation":
            train_rows = downsample_none(train_rows, NEGATIVE_TO_POSITIVE_RATIO, seed)
        tokenizer = load_tokenizer(model_name, special)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=len(labels), id2label=dict(enumerate(labels)),
            label2id={l: i for i, l in enumerate(labels)}, ignore_mismatched_sizes=True)
        model.resize_token_embeddings(len(tokenizer))
        train_ds = tokenize_seq(train_rows, tokenizer)
        val_ds = tokenize_seq(val_rows, tokenizer) if selection else None
        collator = DataCollatorWithPadding(tokenizer=tokenizer)
        trainer_cls = make_weighted_trainer_class()
        extra = {"class_weights": compute_class_weights(train_rows, len(labels))}
        compute = seq_compute_metrics_fn(task)

    args = TrainingArguments(
        output_dir=str(output_dir), learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH, per_device_eval_batch_size=EVAL_BATCH[task],
        num_train_epochs=num_epochs, weight_decay=WEIGHT_DECAY,
        eval_strategy="epoch" if selection else "no",
        save_strategy="epoch" if selection else "no",
        load_best_model_at_end=selection,
        metric_for_best_model=SELECTION_METRIC[task] if selection else None,
        greater_is_better=True if selection else None,
        save_total_limit=2 if selection else None,
        logging_steps=25, report_to="none", seed=seed, data_seed=seed,
        disable_tqdm=True, push_to_hub=False)
    trainer = trainer_cls(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        processing_class=tokenizer, data_collator=collator,
        compute_metrics=compute if selection else None,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=PATIENCE)] if selection else None,
        **extra)
    trainer.train()

    best_epoch = None
    if selection:
        evals = [h for h in trainer.state.log_history if f"eval_{SELECTION_METRIC[task]}" in h]
        best = max(evals, key=lambda h: h[f"eval_{SELECTION_METRIC[task]}"])
        best_epoch = int(round(best["epoch"]))
        trainer.selection_history = [
            {"epoch": int(round(h["epoch"])), SELECTION_METRIC[task]: h[f"eval_{SELECTION_METRIC[task]}"]}
            for h in evals]
    return trainer, tokenizer, best_epoch


# ============================================================================
# Evaluation on the real test sets
# ============================================================================

REAL_TEST_FILES = {"ner": REAL_NER_TEST, "assertion": REAL_ASSERTION_TEST, "relation": REAL_RELATION_TEST}


def evaluate_on_real(task, model_dir):
    """Metrics on the real hold-out test set, or None if that (private) file is absent."""
    if not REAL_TEST_FILES[task].exists():
        log(f"[{task}] real test file not found ({REAL_TEST_FILES[task].relative_to(PROJECT_ROOT)}): "
            "evaluation skipped (the real data is not distributed with this repository)")
        return None
    import torch
    from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)

    if task == "ner":
        model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()
        id2label = {int(k): v for k, v in model.config.id2label.items()}
        records = read_jsonl(REAL_NER_TEST)
        gold_all, pred_all = [], []
        for rec in records:
            enc = tokenizer([rec["tokens"]], is_split_into_words=True, truncation=True, return_tensors="pt")
            wids = enc.word_ids(batch_index=0)
            with torch.no_grad():
                ids = model(**{k: v.to(device) for k, v in enc.items()}).logits[0].argmax(-1).tolist()
            gold, pred, prev = [], [], None
            for pos, wid in enumerate(wids):
                if wid is not None and wid != prev:
                    pred.append(id2label[ids[pos]])
                    gold.append(rec["ner_tags"][wid])
                prev = wid
            gold_all.append(gold)
            pred_all.append(pred)
        return {**seqeval_metrics(gold_all, pred_all), **strict_relaxed_metrics(gold_all, pred_all)}

    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    rows = read_jsonl(REAL_ASSERTION_TEST if task == "assertion" else REAL_RELATION_TEST)
    preds = []
    for start in range(0, len(rows), 32):
        batch = [r["text"] for r in rows[start:start + 32]]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=SEQ_MAX_LENGTH, return_tensors="pt")
        with torch.no_grad():
            preds += model(**{k: v.to(device) for k, v in enc.items()}).logits.argmax(-1).tolist()
    labels = [r["label"] for r in rows]
    return assertion_metrics(labels, preds) if task == "assertion" else relation_metrics(labels, preds)


# ============================================================================
# Driver
# ============================================================================

def split_docs(docs, seed=SEED):
    """Grouped 90/10 split by synthetic patient (dataset + idx)."""
    groups = sorted({(d["meta"]["dataset"], d["meta"]["idx"]) for d in docs})
    random.Random(seed).shuffle(groups)
    dev_groups = set(groups[:max(1, int(round(len(groups) * DEV_FRACTION)))])
    train = [d for d in docs if (d["meta"]["dataset"], d["meta"]["idx"]) not in dev_groups]
    dev = [d for d in docs if (d["meta"]["dataset"], d["meta"]["idx"]) in dev_groups]
    return train, dev


BUILDERS = {"ner": lambda docs: build_ner_records(docs)[0],
            "assertion": build_assertion_examples, "relation": build_relation_examples}


def run_config(slug, tasks):
    family, config = CONFIGS[slug]
    docs = [d for d in read_jsonl(GRAPH_JSONL)
            if d["meta"]["family"] == family and d["meta"]["config"] == config]
    train_docs, dev_docs = split_docs(docs)
    log(f"\n{'=' * 80}\nCONFIG {slug}: {len(docs)} docs (selection split {len(train_docs)}/{len(dev_docs)})")
    _, ner_issues = build_ner_records(docs)
    if ner_issues:
        log(f"NER build issues: {dict(ner_issues)}")

    for task in tasks:
        out_dir = OUT_ROOT / slug / task
        result_path = out_dir / "results.json"
        if result_path.exists():
            log(f"[{slug}/{task}] already done, skipping")
            continue
        all_rows = BUILDERS[task](docs)
        train_rows, dev_rows = BUILDERS[task](train_docs), BUILDERS[task](dev_docs)
        log(f"\n[{slug}/{task}] examples: all={len(all_rows)} selection train={len(train_rows)} dev={len(dev_rows)}")

        # 1) epoch selection with early stopping
        t0 = time.time()
        work_dir = WORK_ROOT / slug / task
        trainer, _, best_epoch = train_model(task, train_rows, dev_rows, work_dir, MAX_EPOCHS[task], SEED)
        history = trainer.selection_history
        del trainer
        gc.collect()
        shutil.rmtree(work_dir, ignore_errors=True)
        t_sel = time.time() - t0
        log(f"[{slug}/{task}] best epoch {best_epoch} ({SELECTION_METRIC[task]}) - selection {t_sel/60:.1f} min")

        # 2) final model on all the configuration's data
        t0 = time.time()
        trainer, tokenizer, _ = train_model(task, all_rows, None, out_dir / "_tmp", best_epoch, SEED)
        model_dir = out_dir / "model"
        trainer.save_model(str(model_dir))
        tokenizer.save_pretrained(str(model_dir))
        del trainer
        gc.collect()
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        t_fin = time.time() - t0
        log(f"[{slug}/{task}] final model trained ({best_epoch} epochs) - {t_fin/60:.1f} min")

        # 3) evaluation on the real test set
        metrics = evaluate_on_real(task, model_dir)
        write_json(result_path, {
            "config": slug, "family": family, "generation_config": config, "task": task,
            "base_model": BASE_MODELS[task], "n_docs": len(docs), "n_examples": len(all_rows),
            "best_epoch": best_epoch, "selection_history": history,
            "minutes_selection": t_sel / 60, "minutes_final": t_fin / 60, "test_metrics": metrics})
        key = {"ner": "f1", "assertion": "macro_f1", "relation": "positive_macro_f1"}[task]
        if metrics:
            log(f"[{slug}/{task}] REAL TEST {key} = {metrics[key]:.4f}")
        import torch
        torch.cuda.empty_cache()


def run_reference():
    for task in TASKS:
        path = OUT_ROOT / "reference_real" / task / "results.json"
        metrics = evaluate_on_real(task, REFERENCE_MODELS[task])
        write_json(path, {"config": "reference_real", "task": task,
                          "model_dir": str(REFERENCE_MODELS[task]), "test_metrics": metrics})
        log(f"[reference/{task}] done")


def summary():
    """Results table in the format of Daro's 'Model A' table, one column pair per config."""
    import pandas as pd
    rows_spec = [
        ("Toxicity", "ner", "strict_TOX_f1", "relaxed_TOX_f1"),
        ("Grade", "ner", "strict_GRADE_f1", "relaxed_GRADE_f1"),
        ("Anatomical location", "ner", "strict_LOC_f1", "relaxed_LOC_f1"),
        ("Descriptor", "ner", "strict_DESC_f1", "relaxed_DESC_f1"),
        ("Temporal expression", "ner", "strict_TE_f1", "relaxed_TE_f1"),
        ("Entities, micro", "ner", "strict_micro_f1", "relaxed_micro_f1"),
        ("Entities, macro", "ner", "strict_macro_f1", "relaxed_macro_f1"),
        ("Entities, micro (seqeval)", "ner", "f1", None),
        ("Entities, macro (seqeval)", "ner", "macro_entity_f1", None),
        ("Assertion, macro", "assertion", "macro_f1", None),
        ("Relations (positive), macro", "relation", "positive_macro_f1", None),
    ]
    columns = {}
    for slug in ["reference_real"] + list(CONFIGS):
        res = {}
        for task in TASKS:
            p = OUT_ROOT / slug / task / "results.json"
            if p.exists() and json.loads(p.read_text(encoding="utf-8"))["test_metrics"]:
                res[task] = json.loads(p.read_text(encoding="utf-8"))["test_metrics"]
        if not res:
            continue
        columns[(slug, "strict")] = [res.get(t, {}).get(s) for _, t, s, _ in rows_spec]
        columns[(slug, "relaxed")] = [res.get(t, {}).get(r) if r else None for _, t, _, r in rows_spec]
    table = pd.DataFrame(columns, index=[r[0] for r in rows_spec]).round(3)

    # Detailed sheets: one row per (configuration, class).
    details = {"entities_detail": [], "assertion_detail": [], "relations_detail": []}
    for slug in ["reference_real"] + list(CONFIGS):
        for task in TASKS:
            p = OUT_ROOT / slug / task / "results.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text(encoding="utf-8"))["test_metrics"]
            if not m:
                continue
            if task == "ner":
                for lab in ENTITY_LABELS:
                    details["entities_detail"].append({
                        "config": slug, "entity": lab, "support": m[f"{lab}_support"],
                        "seqeval_precision": m[f"{lab}_precision"], "seqeval_recall": m[f"{lab}_recall"],
                        "seqeval_f1": m[f"{lab}_f1"], "strict_f1": m[f"strict_{lab}_f1"],
                        "relaxed_f1": m[f"relaxed_{lab}_f1"]})
            elif task == "assertion":
                for cls in ("negated", "affirmed"):
                    details["assertion_detail"].append({
                        "config": slug, "class": cls, "support": m[f"{cls}_support"],
                        "precision": m[f"{cls}_precision"], "recall": m[f"{cls}_recall"],
                        "f1": m[f"{cls}_f1"], "macro_f1": m["macro_f1"]})
            else:
                for lab in REL_LABELS:
                    details["relations_detail"].append({
                        "config": slug, "relation": lab, "support": m[f"{lab}_support"],
                        "precision": m[f"{lab}_precision"], "recall": m[f"{lab}_recall"],
                        "f1": m[f"{lab}_f1"]})
                present = REL_LABELS[1:5]  # graimp, loc, desc, temp
                details["relations_detail"].append({
                    "config": slug, "relation": "MACRO positive (6 types)",
                    "f1": m["positive_macro_f1"]})
                details["relations_detail"].append({
                    "config": slug, "relation": "MACRO 4 types (graimp, loc, desc, temp)",
                    "f1": float(np.mean([m[f"{l}_f1"] for l in present]))})

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_ROOT / "results_real_test.xlsx", engine="openpyxl") as writer:
        table.to_excel(writer, sheet_name="summary")
        for name, rows in details.items():
            if rows:
                pd.DataFrame(rows).round(3).to_excel(writer, sheet_name=name, index=False)
    (OUT_ROOT / "results_real_test.csv").unlink(missing_ok=True)  # xlsx only
    with __import__("pandas").option_context("display.width", 250, "display.max_columns", 50):
        log(table.to_string())
    log(f"Wrote {OUT_ROOT / 'results_real_test.xlsx'}")
