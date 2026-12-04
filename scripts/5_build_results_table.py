"""ÉTAPE 5 - Construire le tableau récapitulatif des résultats.

Rassemble tous les models/synthetic/*/<tâche>/results.json (référence de Daro
+ 9 configurations) dans un seul fichier Excel. Ne recalcule rien et n'a
besoin ni de GPU ni des données réelles : on peut le lancer à tout moment,
même pendant un entraînement.

Sortie : models/synthetic/results_real_test.xlsx
  - summary          : F1 strict / relaxed par type d'entité, micro / macro,
                       assertion macro, relations macro (une paire de colonnes
                       par configuration)
  - entities_detail  : précision, rappel, F1 (seqeval, strict, relaxed) et
                       effectif par configuration et par type d'entité
  - assertion_detail : précision, rappel, F1 et effectif par classe (niée / affirmée)
  - relations_detail : précision, rappel, F1 et effectif par relation, plus le
                       macro sur 6 types et sur 4 types (sans tox-tox ni grade-loc)

Fermez le fichier dans Excel avant de lancer le script, sinon l'écriture échoue.

Usage (depuis la racine du dépôt, environnement ner-env) :
    python scripts/5_build_results_table.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    _training.summary()


if __name__ == "__main__":
    main()
