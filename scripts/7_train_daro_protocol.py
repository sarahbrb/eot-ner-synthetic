"""STEP 7 - Train one configuration with Daro's exact epoch-selection protocol.

Step 4 chooses the number of epochs on a single 90/10 split. This script uses
Daro's protocol instead (notebooks 2, 3 and 4), for each task:
  1. 5-fold cross-validation on the configuration's silver data, early
     stopping (patience 3) in each fold, seed = 42 + fold id;
       - NER: MultilabelStratifiedKFold over documents, stratified on the
         presence of each entity type (notebook 2);
       - assertion / relation: StratifiedGroupKFold over examples, grouped by
         document, stratified on the label (notebooks 3 and 4);
  2. number of final epochs = round(median of the 5 best epochs), at least 1;
  3. final model trained on 100% of the data with seed 42, then evaluated on
     the real test set (same evaluation code as step 4).

The silver annotations are the unmodified step-1 output, i.e. notebook 5 as is.

Inputs  : inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl(.gz)
Outputs : models/synthetic_cv5/<configuration>/<task>/model/        (weights, not versioned)
          models/synthetic_cv5/<configuration>/<task>/results.json  (folds, final epochs, metrics)

A task that is already done (results.json present) is skipped.
Runtime (RTX 4000 Ada): about 3 h per configuration (relations: about 2 h).

Usage (from the repository root, ner-env environment):
    python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v3
    python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v3 --tasks ner
"""

import argparse
import gc
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

N_SPLITS = 5
OUT_ROOT = T.PROJECT_ROOT / "models" / "synthetic_cv5"


def ner_folds(records):
    from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
    by_doc = {}
    for rec in records:
        by_doc.setdefault(rec["doc_id"], []).append(rec)
    doc_ids = sorted(by_doc)
    labels = [[int(any(t.endswith("-" + lab) for r in by_doc[d] for t in r["ner_tags"]))
               for lab in T.ENTITY_LABELS] for d in doc_ids]
    cv = MultilabelStratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=T.SEED)
    for tr, va in cv.split(np.array(doc_ids), np.array(labels)):
        yield ([r for i in tr for r in by_doc[doc_ids[i]]],
               [r for i in va for r in by_doc[doc_ids[i]]])


def seq_folds(rows):
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.array([r["label"] for r in rows])
    groups = np.array([r["doc_id"] for r in rows])
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=T.SEED)
    for tr, va in cv.split(np.zeros(len(rows)), y, groups):
        yield [rows[i] for i in tr], [rows[i] for i in va]


def run(slug, tasks):
    family, config = T.CONFIGS[slug]
    docs = [d for d in T.read_jsonl(T.GRAPH_JSONL)
            if d["meta"]["family"] == family and d["meta"]["config"] == config]
    T.log(f"\n{'=' * 80}\nCONFIG {slug}: {len(docs)} docs, {N_SPLITS}-fold protocol")
    for task in tasks:
        out_dir = OUT_ROOT / slug / task
        if (out_dir / "results.json").exists():
            T.log(f"[{slug}/{task}] already done, skipping")
            continue
        rows = T.BUILDERS[task](docs)
        folds = list(ner_folds(rows) if task == "ner" else seq_folds(rows))
        fold_info, t0 = [], time.time()
        for fold_id, (tr, va) in enumerate(folds, start=1):
            work = OUT_ROOT / "_cv_runs" / slug / task / f"fold{fold_id}"
            trainer, _, best_epoch = T.train_model(task, tr, va, work, T.MAX_EPOCHS[task], T.SEED + fold_id)
            hist = trainer.selection_history
            best_score = max(h[T.SELECTION_METRIC[task]] for h in hist)
            fold_info.append({"fold": fold_id, "n_train": len(tr), "n_val": len(va),
                              "best_epoch": best_epoch, "best_val_score": best_score, "history": hist})
            T.log(f"[{slug}/{task}] fold {fold_id}: best epoch {best_epoch}, "
                  f"val {T.SELECTION_METRIC[task]} {best_score:.4f} ({len(tr)}/{len(va)} examples)")
            del trainer
            gc.collect()
            shutil.rmtree(work, ignore_errors=True)
        t_cv = time.time() - t0
        final_epochs = max(1, int(round(statistics.median(f["best_epoch"] for f in fold_info))))
        T.log(f"[{slug}/{task}] best epochs {[f['best_epoch'] for f in fold_info]} -> "
              f"final {final_epochs} epochs (CV {t_cv / 60:.1f} min)")

        t0 = time.time()
        trainer, tokenizer, _ = T.train_model(task, rows, None, out_dir / "_tmp", final_epochs, T.SEED)
        model_dir = out_dir / "model"
        trainer.save_model(str(model_dir))
        tokenizer.save_pretrained(str(model_dir))
        del trainer
        gc.collect()
        shutil.rmtree(out_dir / "_tmp", ignore_errors=True)
        t_fin = time.time() - t0

        metrics = T.evaluate_on_real(task, model_dir)
        T.write_json(out_dir / "results.json", {
            "config": slug, "task": task, "protocol": f"{N_SPLITS}-fold CV, median best epoch (Daro)",
            "base_model": T.BASE_MODELS[task], "n_docs": len(docs), "n_examples": len(rows),
            "final_epochs": final_epochs, "folds": fold_info,
            "minutes_cv": t_cv / 60, "minutes_final": t_fin / 60, "test_metrics": metrics})
        key = {"ner": "strict_micro_f1", "assertion": "macro_f1", "relation": "positive_macro_f1"}[task]
        if metrics:
            T.log(f"[{slug}/{task}] REAL TEST {key} = {metrics[key]:.4f}")
        import torch
        torch.cuda.empty_cache()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, choices=list(T.CONFIGS))
    parser.add_argument("--tasks", default="ner,assertion,relation")
    args = parser.parse_args()
    T.init_tokenizers()
    run(args.config, [t for t in args.tasks.split(",") if t])
    T.log("DONE")


if __name__ == "__main__":
    main()
