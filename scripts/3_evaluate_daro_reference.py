"""ÉTAPE 3 - Ré-évaluer les modèles de Daro (entraînés sur données réelles).

Pourquoi : produire la ligne de référence « Réel (Daro) » des tableaux, en
évaluant ses trois modèles exactement comme les nôtres (même test réel, même
code de métriques). Ses propres scores restent dans ses fichiers xlsx.

Entrées : données RÉELLES de Daro (non fournies dans ce dépôt)
          - models/entity_ner/ner_ft_final_DrBERT/
          - models/assertion_tox/final_alibert_7gb_assertion_model/
          - models/relation_5fold_model_comparison/final_model/camembert_bio/
          - le test réel : models/entity_ner/test_reconstructed/ (étape 2),
            models/assertion_tox/assertion_test.jsonl,
            models/relation_5fold_model_comparison/relation_test_holdout.jsonl
Sorties : models/synthetic/reference_real/<tâche>/results.json
          puis regénère models/synthetic/results_real_test.xlsx

Usage (depuis la racine du dépôt, environnement ner-env) :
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
