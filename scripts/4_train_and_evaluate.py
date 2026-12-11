"""STEP 4 - Train the 3 models on one synthetic configuration, then evaluate
them on the real test set.

For each configuration and each task (NER, assertion, relation):
  1. 90/10 split grouped by synthetic patient, training with early stopping
     to choose the number of epochs;
  2. final model trained on 100% of the configuration for that number of
     epochs, starting from the base model (DrBERT / AliBERT / CamemBERT-bio);
  3. evaluation on Daro's real test set. If that test set is absent (as in
     this repository, without the real data), evaluation is skipped with a
     message.

Inputs  : inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl(.gz)
          (included); base models downloaded from the Hugging Face Hub.
Outputs : models/synthetic/<configuration>/<task>/model/        (weights, not versioned)
          models/synthetic/<configuration>/<task>/results.json  (metrics, selected epoch)
          then rebuilds models/synthetic/results_real_test.xlsx

A task that is already done (results.json present) is skipped, so the script
can be restarted after an interruption.

Configurations: medgemma_5shot_0.3, medgemma_5shot_0.5, fewshot_5parmi12,
fewshot_5parmi12_noms, fewshot_5parmi12_noms_forme, fewshot_6parmi12,
fewshot_7parmi12, sparcling_v3_t0.3, sparcling_v3_t0.5, sparcling_cas_tol,
sparcling_cas_tol_v3 (sparcling_cas_tol_v4, _te, _v3_te and _v4_te are also
accepted, but were only trained with step 7)

Usage (from the repository root, ner-env environment):
    python scripts/4_train_and_evaluate.py --config fewshot_6parmi12
    python scripts/4_train_and_evaluate.py --config all
    python scripts/4_train_and_evaluate.py --config all --tasks ner,assertion
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Train and evaluate the models on one or all synthetic configurations.")
    parser.add_argument("--config", required=True,
                        help="configuration or 'all': " + ", ".join(_training.CONFIGS))
    parser.add_argument("--tasks", default="ner,assertion,relation",
                        help="comma-separated tasks to run (default: all three)")
    args = parser.parse_args()

    slugs = list(_training.CONFIGS) if args.config == "all" else [args.config]
    unknown = [s for s in slugs if s not in _training.CONFIGS]
    if unknown:
        parser.error(f"unknown configuration: {unknown[0]}")
    tasks = [t for t in args.tasks.split(",") if t]

    _training.init_tokenizers()
    for slug in slugs:
        _training.run_config(slug, tasks)
    _training.summary()


if __name__ == "__main__":
    main()
