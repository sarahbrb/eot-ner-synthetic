# Scripts

Les scripts sont **numérotés dans l'ordre d'exécution**. Les fichiers qui commencent par `_` sont des modules partagés : ils ne se lancent pas directement.

Tous les scripts se lancent **depuis la racine du dépôt**, dans l'environnement `ner-env` :

```bash
conda activate ner-env
python scripts/<script>.py
```

## Vue d'ensemble

| Étape | Script | Ce qu'il fait | Données réelles nécessaires ? | GPU | Durée |
|---|---|---|---|---|---|
| 1 | [`1_annotate_synthetic_reports.py`](1_annotate_synthetic_reports.py) | Annote les CR synthétiques avec les modèles de Daro et les filtres du notebook 5 (annotations « silver ») | **oui** (modèles de Daro) | oui | ≈ 20 min / 1 400 CR |
| 2 | [`2_reconstruct_real_ner_test.py`](2_reconstruct_real_ner_test.py) | Reconstruit le jeu de test NER réel de Daro et contrôle la reconstruction | **oui** | oui | ≈ 1 min |
| 3 | [`3_evaluate_daro_reference.py`](3_evaluate_daro_reference.py) | Ré-évalue les modèles de Daro sur le test réel (ligne de référence) | **oui** | oui | ≈ 1 min |
| 4 | [`4_train_and_evaluate.py`](4_train_and_evaluate.py) | Entraîne DrBERT / AliBERT / CamemBERT-bio sur une configuration synthétique, puis les évalue sur le test réel | non pour l'entraînement, oui pour l'évaluation | oui | 20 à 60 min / configuration |
| 5 | [`5_build_results_table.py`](5_build_results_table.py) | Rassemble tous les résultats dans `results_real_test.xlsx` | non | non | quelques secondes |

| Module partagé | Contenu |
|---|---|
| [`_notebook5.py`](_notebook5.py) | Charge le code du notebook 5 de Daro, `notebooks/5.inference_pdf_docx_reports_to_toxicity_events.ipynb` (appelé `5.inference_toxicity_event_extraction_portable.ipynb` dans son dossier à la clinique) : modèles, tokenisation, filtres, sans les recopier. Utilisé par les étapes 1, 2 et 4 |
| [`_training.py`](_training.py) | Toute la logique d'entraînement et d'évaluation : les 9 configurations, la construction des exemples, l'entraînement, les métriques, le tableau. Utilisé par les étapes 3, 4 et 5 |

**Sans les données réelles**, avec ce dépôt seul, on peut lancer l'étape 4 (entraînement seul, l'évaluation est sautée) et l'étape 5. Les annotations de l'étape 1 sont déjà fournies.

## Comment les étapes s'enchaînent

```
            synthetic_reports/*.jsonl
                     │
   [1] 1_annotate_synthetic_reports.py      (modèles de Daro, réels)
                     │
                     ▼
   inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl(.gz)
                     │
   [4] 4_train_and_evaluate.py ◄──────────── test réel ◄── [2] 2_reconstruct_real_ner_test.py
                     │                          │
                     ▼                          ▼
   models/synthetic/<config>/<tâche>/     [3] 3_evaluate_daro_reference.py
        results.json                            │
                     │                          ▼
                     │                models/synthetic/reference_real/<tâche>/results.json
                     ▼                          │
   [5] 5_build_results_table.py ◄───────────────┘
                     │
                     ▼
   models/synthetic/results_real_test.xlsx
```

## Détail de chaque script

### 1. `1_annotate_synthetic_reports.py` : annoter les CR synthétiques

- **Entrée :** `synthetic_reports/<famille>/<configuration>/{metabric,seer}.jsonl` (champ `cr_text`), pour les familles listées dans `FAMILIES`.
- **Modèles :** les trois modèles de Daro entraînés sur données réelles, attendus dans `models/entity_ner/`, `models/assertion_tox/` et `models/relation_5fold_model_comparison/`.
- **Sorties**, dans `inference_analysis_results/synthetic_reports/` :
  - `synthetic_annotations_graph.jsonl` : **les données d'entraînement de l'étape 4** (format graphe : entités, assertions, relations, confiances) ;
  - `synthetic_toxicity_events_filtered.jsonl` / `_raw.jsonl` : événements de toxicité au format `all_toxicity_events.jsonl`, avec et sans les filtres de Daro ;
  - `synthetic_toxicity_table.xlsx` et ses CSV : une ligne par toxicité (grade, localisation, assertion…) ;
  - `synthetic_removed_toxicities.tsv` : toxicités retirées par les filtres, par rapport.
- **Options :**
  - `--limit 20` : test rapide sur 20 rapports ;
  - `--tables-only` : régénère seulement les tableaux à partir des JSONL.
- **Reprise :** les rapports déjà annotés sont ignorés. Les `.jsonl.gz` fournis sont décompressés automatiquement.

### 2. `2_reconstruct_real_ner_test.py` : reconstruire le test NER réel

Le fichier `test.bioes.jsonl` de Daro n'est pas disponible. Le script le reconstruit à partir de `assertion_test.jsonl` (les toxicités) et de `relation_test_holdout.jsonl` (les autres entités), qui couvrent les mêmes 150 documents.

- **Sortie :** `models/entity_ner/test_reconstructed/test.bioes.reconstructed.jsonl`, qui sert aux étapes 3 et 4.
- **Contrôle :** le DrBERT de Daro obtient 0,918 en F1 sur le test reconstruit, contre 0,9235 dans ses résultats. Il manque 1 entité sur 898.

### 3. `3_evaluate_daro_reference.py` : référence « Réel (Daro) »

Évalue les trois modèles de Daro sur le test réel, avec exactement le même code que pour les modèles synthétiques, pour que la comparaison soit juste.

- **Sortie :** `models/synthetic/reference_real/<tâche>/results.json`, puis le tableau de l'étape 5.

### 4. `4_train_and_evaluate.py` : entraîner sur une configuration synthétique

```bash
python scripts/4_train_and_evaluate.py --config fewshot_6parmi12           # une configuration
python scripts/4_train_and_evaluate.py --config all                        # les 9
python scripts/4_train_and_evaluate.py --config all --tasks ner,assertion  # certaines tâches seulement
```

Pour chaque tâche :
1. choix du nombre d'epochs avec early stopping, sur un split 90/10 groupé par patiente synthétique ;
2. modèle final entraîné sur 100 % de la configuration, à partir du modèle de base ;
3. évaluation sur le test réel, sautée avec un message si les fichiers réels sont absents.

- **Sorties :**
  - `models/synthetic/<configuration>/<tâche>/model/` : les poids (environ 1 Go, non versionnés) ;
  - `results.json` : métriques, epoch retenue, historique de validation, durées.
- **Reprise :** une tâche déjà terminée (`results.json` présent) est ignorée.
- **Configurations :** `medgemma_5shot_0.3`, `medgemma_5shot_0.5`, `fewshot_5parmi12`, `fewshot_5parmi12_noms`, `fewshot_5parmi12_noms_forme`, `fewshot_6parmi12`, `fewshot_7parmi12`, `sparcling_v3_t0.3`, `sparcling_v3_t0.5`.

> Ne lancez pas l'étape 1 pendant une étape 4 : les deux utilisent le même fichier d'annotations, et l'entraînement pourrait lire un fichier en cours d'écriture.

### 5. `5_build_results_table.py` : tableau récapitulatif

Ne recalcule rien : il lit les `results.json` et écrit `models/synthetic/results_real_test.xlsx`, avec 4 onglets :

| Onglet | Contenu |
|---|---|
| `summary` | F1 strict et relaxed par type d'entité, micro / macro, assertion, relations |
| `entities_detail` | précision, rappel, F1 (seqeval, strict, relaxed), effectif, par entité |
| `assertion_detail` | précision, rappel, F1, effectif, par classe (niée / affirmée) |
| `relations_detail` | précision, rappel, F1, effectif, par relation ; macro sur 6 types et sur 4 types |

Les étapes 3 et 4 le lancent déjà à la fin. On peut aussi le relancer à tout moment, même pendant un entraînement. Fermez le fichier dans Excel avant de le lancer.

## Reproduire tout depuis zéro (avec les données réelles)

```bash
python scripts/1_annotate_synthetic_reports.py        # ≈ 3 h 30 pour 12 600 CR
python scripts/2_reconstruct_real_ner_test.py
python scripts/3_evaluate_daro_reference.py
python scripts/4_train_and_evaluate.py --config all   # ≈ 5 h
python scripts/5_build_results_table.py               # déjà fait à la fin des étapes 3 et 4
```
