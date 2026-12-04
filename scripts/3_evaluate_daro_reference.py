"""STEP 3 - Re-evaluate Daro's models (trained on real data).

Why: produce the "Real (Daro)" reference row of the result tables, by
evaluating his three models exactly like ours (same real test set, same
metric code). His own scores remain in his xlsx files.

Inputs  : Daro's REAL data (not included in this repository)
          - models/entity_ner/ner_ft_final_DrBERT/
          - models/assertion_tox/final_alibert_7gb_assertion_model/
          - models/relation_5fold_model_comparison/final_model/camembert_bio/
          - the real test set: models/entity_ner/test_reconstructed/ (step 2),
            models/assertion_tox/assertion_test.jsonl,
            models/relation_5fold_model_comparison/relation_test_holdout.jsonl
Outputs : models/synthetic/reference_real/<task>/results.json
          then rebuilds models/synthetic/results_real_test.xlsx

Usage (from the repository root, ner-env environment):
    python scripts/3_evaluate_daro_reference.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    _training.run_reference()
    _training.summary()


if __name__ == "__main__":
    main()
