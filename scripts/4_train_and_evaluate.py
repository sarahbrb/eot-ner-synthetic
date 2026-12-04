"""ÉTAPE 4 - Entraîner les 3 modèles sur une configuration synthétique, puis
les évaluer sur le test réel.

Pour chaque configuration et chaque tâche (NER, assertion, relations) :
  1. split 90/10 groupé par patiente synthétique, entraînement avec early
     stopping pour choisir le nombre d'epochs ;
  2. modèle final entraîné sur 100 % de la configuration pendant ce nombre
     d'epochs, à partir du modèle de base (DrBERT / AliBERT / CamemBERT-bio) ;
  3. évaluation sur le test réel de Daro. Si ce test est absent (cas de ce
     dépôt sans les données réelles), l'évaluation est sautée avec un message.

Entrées : inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl(.gz)
          (fourni) ; modèles de base téléchargés depuis le Hugging Face Hub.
Sorties : models/synthetic/<configuration>/<tâche>/model/        (poids, non versionnés)
          models/synthetic/<configuration>/<tâche>/results.json  (métriques, epoch retenue)
          puis regénère models/synthetic/results_real_test.xlsx

Une tâche déjà terminée (results.json présent) est ignorée : on peut relancer
après une interruption.

Configurations : medgemma_5shot_0.3, medgemma_5shot_0.5, fewshot_5parmi12,
fewshot_5parmi12_noms, fewshot_5parmi12_noms_forme, fewshot_6parmi12,
fewshot_7parmi12, sparcling_v3_t0.3, sparcling_v3_t0.5

Usage (depuis la racine du dépôt, environnement ner-env) :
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
        description="Entraîne et évalue les modèles sur une ou toutes les configurations synthétiques.")
    parser.add_argument("--config", required=True,
                        help="configuration ou 'all' : " + ", ".join(_training.CONFIGS))
    parser.add_argument("--tasks", default="ner,assertion,relation",
                        help="tâches à traiter, séparées par des virgules (défaut : les trois)")
    args = parser.parse_args()

    slugs = list(_training.CONFIGS) if args.config == "all" else [args.config]
    unknown = [s for s in slugs if s not in _training.CONFIGS]
    if unknown:
        parser.error(f"configuration inconnue : {unknown[0]}")
    tasks = [t for t in args.tasks.split(",") if t]

    _training.init_tokenizers()
    for slug in slugs:
        _training.run_config(slug, tasks)
    _training.summary()


if __name__ == "__main__":
    main()
