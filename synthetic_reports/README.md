# Comptes rendus synthétiques de fin de radiothérapie

Ce dossier contient 12 600 comptes rendus (CR) de fin de radiothérapie du sein, **entièrement générés par LLM**, répartis en 9 configurations de 1 400 CR. Ce sont les données d'entrée de `scripts/1_annotate_synthetic_reports.py`.

Ce n'est qu'une partie de l'ensemble des CR générés. Les familles `02_rag` et `03_finetuning`, ainsi que les autres modèles de `01_comparaison_modeles`, ne sont pas incluses.

## Organisation

```
synthetic_reports/
├── 01_comparaison_modeles/medgemma27b/
│   ├── 5shot_0.3/{metabric,seer}.jsonl
│   └── 5shot_0.5/{metabric,seer}.jsonl
├── 04_fewshot/
│   ├── 5parmi12/  5parmi12_noms/  5parmi12_noms_forme/  6parmi12/  7parmi12/
│   │   └── {metabric,seer}.jsonl
└── 05_sparcling_integre_v3/
    ├── integre_v3_t0.3/{metabric,seer}.jsonl
    └── integre_v3_t0.5/{metabric,seer}.jsonl
```

Chaque configuration contient deux fichiers de 700 CR :
- `metabric.jsonl` : CR générés à partir de profils cliniques du jeu de données public **METABRIC** ;
- `seer.jsonl` : CR générés à partir de profils du jeu de données public **SEER**.

## Format (une ligne JSON par CR)

| Champ | Contenu |
|---|---|
| `idx` | numéro du profil dans le jeu source (0 à 699). Avec `dataset`, il identifie la patiente synthétique |
| `dataset` | `metabric` ou `seer` |
| `cr_text` | **le texte du compte rendu**, seul champ lu par l'annotation |
| `model` | générateur, par exemple `google/medgemma-27b-it` |
| `temperature`, `top_p`, `repetition_penalty` | paramètres de génération |
| `context` | profil utilisé pour la génération : âge, stade, traitement, et identité fictive (nom, date de naissance, dates) |
| `condition`, `k`, `exemples` | fewshot uniquement : nom de la condition, nombre d'exemples, CR exemples utilisés |
| `batch_duration_s` | temps de génération |

Le même profil (`dataset` + `idx`) peut apparaître dans plusieurs configurations. À l'intérieur d'une configuration, le découpage entraînement / validation se fait par profil.

## Configurations

| Famille | Configuration | Génération |
|---|---|---|
| `01_comparaison_modeles` | `medgemma27b/5shot_0.3`, `5shot_0.5` | MedGemma-27B, prompt avec 5 exemples, température 0,3 ou 0,5 |
| `04_fewshot` | `5parmi12`, `6parmi12`, `7parmi12` | MedGemma-27B, k exemples tirés parmi 12 CR réels anonymisés |
| `04_fewshot` | `5parmi12_noms` | idem (k = 5), en variant les noms (médecins, patientes) |
| `04_fewshot` | `5parmi12_noms_forme` | idem, en variant aussi la forme du CR |
| `05_sparcling_integre_v3` | `integre_v3_t0.3`, `integre_v3_t0.5` | corpus SPARCLING intégré v3 (pool de sections INCa), température 0,3 ou 0,5 |

## Confidentialité

- Les **noms, dates de naissance, dates et établissements sont fictifs**, générés par le modèle ou tirés d'une liste. Certains, comme Dr MARTIN, Dr DUBOIS ou Dr BRUN, sont des noms de famille très courants, utilisés ici sans lien avec des personnes réelles.
- Les profils cliniques viennent de **jeux de données publics** (METABRIC, SEER).
- Les configurations `04_fewshot` ont été générées en montrant au modèle des **CR réels anonymisés** comme exemples. Nous avons vérifié qu'**aucune phrase de ces CR synthétiques ne reprend mot pour mot l'une des 950 phrases réelles disponibles** (phrases d'au moins 40 caractères contenant une toxicité). Cette vérification ne couvre pas la totalité du corpus réel.
