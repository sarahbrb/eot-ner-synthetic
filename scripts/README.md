# Scripts

The scripts are **numbered in execution order**. Files starting with `_` are shared modules and are not meant to be run directly.

All scripts are run **from the repository root**, in the `ner-env` environment:

```bash
conda activate ner-env
python scripts/<script>.py
```

## Overview

| Step | Script | What it does | Real data needed? | GPU | Runtime |
|---|---|---|---|---|---|
| 1 | [`1_annotate_synthetic_reports.py`](1_annotate_synthetic_reports.py) | Annotates the synthetic reports with Daro's models and notebook-5 filters ("silver" annotations) | **yes** (Daro's models) | yes | ≈ 20 min / 1,400 reports |
| 2 | [`2_reconstruct_real_ner_test.py`](2_reconstruct_real_ner_test.py) | Rebuilds Daro's real NER test set and checks the reconstruction | **yes** | yes | ≈ 1 min |
| 3 | [`3_evaluate_daro_reference.py`](3_evaluate_daro_reference.py) | Re-evaluates Daro's models on the real test set (reference row) | **yes** | yes | ≈ 1 min |
| 4 | [`4_train_and_evaluate.py`](4_train_and_evaluate.py) | Trains DrBERT / AliBERT / CamemBERT-bio on one synthetic configuration, then evaluates them on the real test set | no for training, yes for evaluation | yes | 20–60 min / configuration |
| 5 | [`5_build_results_table.py`](5_build_results_table.py) | Collects all results into `results_real_test.xlsx` | no | no | a few seconds |
| 6 | [`6_error_analysis_real_test.py`](6_error_analysis_real_test.py) | Error analysis on the real test set: error types, missed entities vs training vocabulary, negation cues, relation confusions. `--cv5`: same on the step-7 models | **yes** | yes | ≈ 10 min (seconds once cached) |
| 7 | [`7_train_daro_protocol.py`](7_train_daro_protocol.py) | Trains one configuration with Daro's exact epoch selection (5-fold CV, median best epoch), then evaluates on the real test set | no for training, yes for evaluation | yes | ≈ 3 h / configuration |
| 8 | [`8_te_repair_variant.py`](8_te_repair_variant.py) | Variant (not retained): silver annotation with a TE-only BIOES repair, then step 7 | **yes** (Daro's models) | yes | ≈ 3 h 15 / configuration |
| 9 | [`9_seed_check_ner.py`](9_seed_check_ner.py) | Retrains the final NER model with 5 seeds (robustness check) | no for training, yes for evaluation | yes | ≈ 5 min / model |
| 10 | [`10_diag_te_fragments.py`](10_diag_te_fragments.py) | TE diagnostic on `sparcling_cas_tol`: ablation of the reports with fragmented *en fin de traitement*, with a random control | no for training, yes for evaluation | yes | ≈ 30 min |
| 11 | [`11_build_additional_tables.py`](11_build_additional_tables.py) | Collects the results of steps 7 to 10 into `models/results_additional_experiments.xlsx` | no | no | a few seconds |
| 12 | [`12_plan_table_stats.py`](12_plan_table_stats.py) | Generation-plan statistics: tolerance cases per report in the real corpus, the real test set and the silver of each step-7 configuration, into `models/plan_table_stats.xlsx` | **yes** for the real columns | no | ≈ 1 min |

| Shared module | Content |
|---|---|
| [`_notebook5.py`](_notebook5.py) | Loads the code of Daro's notebook 5, `notebooks/5.inference_pdf_docx_reports_to_toxicity_events.ipynb` (named `5.inference_toxicity_event_extraction_portable.ipynb` in his folder at the clinic): models, tokenisation, filters, without copying them. Used by steps 1, 2 and 4 |
| [`_training.py`](_training.py) | All the training and evaluation logic: the 15 configurations, example construction, training, metrics, results table. Used by steps 3 to 11 |

**Without the real data** (this repository alone), you can run steps 4, 7, 9 and 10 (training only, evaluation is skipped) and steps 5 and 11. The step-1 annotations are already provided.

## How the steps fit together

```
            synthetic_reports/*.jsonl
                     │
   [1] 1_annotate_synthetic_reports.py      (Daro's models, real)
                     │
                     ▼
   inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl(.gz)
                     │
   [4] 4_train_and_evaluate.py ◄──────────── real test set ◄── [2] 2_reconstruct_real_ner_test.py
                     │                          │
                     ▼                          ▼
   models/synthetic/<config>/<task>/      [3] 3_evaluate_daro_reference.py
        results.json                            │
                     │                          ▼
                     │                models/synthetic/reference_real/<task>/results.json
                     ▼                          │
   [5] 5_build_results_table.py ◄───────────────┘
                     │
                     ▼
   models/synthetic/results_real_test.xlsx
```

## Each script in detail

### 1. `1_annotate_synthetic_reports.py`: annotate the synthetic reports

- **Input:** `synthetic_reports/<family>/<configuration>/{metabric,seer}.jsonl` (`cr_text` field), for the families listed in `FAMILIES`.
- **Models:** Daro's three models trained on real data, expected in `models/entity_ner/`, `models/assertion_tox/` and `models/relation_5fold_model_comparison/`.
- **Outputs**, in `inference_analysis_results/synthetic_reports/`:
  - `synthetic_annotations_graph.jsonl`: **the training data of step 4** (graph format: entities, assertions, relations, confidences);
  - `synthetic_toxicity_events_filtered.jsonl` / `_raw.jsonl`: toxicity events in the `all_toxicity_events.jsonl` format, with and without Daro's filters;
  - `synthetic_toxicity_table.xlsx` and its CSVs: one row per toxicity (grade, location, assertion…);
  - `synthetic_removed_toxicities.tsv`: toxicities removed by the filters, per report.
- **Options:**
  - `--limit 20`: quick test on 20 reports;
  - `--tables-only`: only rebuild the tables from the JSONL files.
- **Resuming:** reports already annotated are skipped. The `.jsonl.gz` files shipped with the repository are unpacked automatically.

### 2. `2_reconstruct_real_ner_test.py`: rebuild the real NER test set

Daro's `test.bioes.jsonl` is not available. The script rebuilds it from `assertion_test.jsonl` (the toxicities) and `relation_test_holdout.jsonl` (the other entities), which cover the same 150 documents.

- **Output:** `models/entity_ner/test_reconstructed/test.bioes.reconstructed.jsonl`, used by steps 3 and 4.
- **Check:** Daro's DrBERT reaches 0.918 F1 on the reconstructed set, vs 0.9235 in his results. 1 of the 898 entities is missing.

### 3. `3_evaluate_daro_reference.py`: "Real (Daro)" reference

Evaluates Daro's three models on the real test set with exactly the same code as the synthetic models, so the comparison is fair.

- **Output:** `models/synthetic/reference_real/<task>/results.json`, then the step-5 table.

### 4. `4_train_and_evaluate.py`: train on a synthetic configuration

```bash
python scripts/4_train_and_evaluate.py --config fewshot_6parmi12           # one configuration
python scripts/4_train_and_evaluate.py --config all                        # all 11
python scripts/4_train_and_evaluate.py --config all --tasks ner,assertion  # only some tasks
```

For each task:
1. choice of the number of epochs with early stopping, on a 90/10 split grouped by synthetic patient;
2. final model trained on 100% of the configuration, starting from the base model;
3. evaluation on the real test set, skipped with a message if the real files are absent.

- **Outputs:**
  - `models/synthetic/<configuration>/<task>/model/`: the weights (about 1 GB, not versioned);
  - `results.json`: metrics, selected epoch, validation history, runtimes.
- **Resuming:** a task that is already done (`results.json` present) is skipped.
- **Configurations:** `medgemma_5shot_0.3`, `medgemma_5shot_0.5`, `fewshot_5parmi12`, `fewshot_5parmi12_noms`, `fewshot_5parmi12_noms_forme`, `fewshot_6parmi12`, `fewshot_7parmi12`, `sparcling_v3_t0.3`, `sparcling_v3_t0.5`, `sparcling_cas_tol`, `sparcling_cas_tol_v3` (also accepted: `sparcling_cas_tol_v4`, `sparcling_cas_tol_te`, `sparcling_cas_tol_v3_te`, `sparcling_cas_tol_v4_te`, which were only trained with step 7).

> Do not run step 1 during a step-4 run: both use the same annotation file, and the training could read a file that is being written.

### 5. `5_build_results_table.py`: results summary table

Recomputes nothing: it reads the `results.json` files and writes `models/synthetic/results_real_test.xlsx`, with 4 sheets:

| Sheet | Content |
|---|---|
| `summary` | strict and relaxed F1 per entity type, micro / macro, assertion, relations |
| `entities_detail` | precision, recall, F1 (seqeval, strict, relaxed), support, per entity type |
| `assertion_detail` | precision, recall, F1, support, per class (negated / affirmed) |
| `relations_detail` | precision, recall, F1, support, per relation; macro over 6 types and over 4 types |

Steps 3 and 4 already run it at the end. It can also be run at any time, even during a training run. Close the file in Excel before running it.

### 6. `6_error_analysis_real_test.py`: error analysis on the real test set

Predicts every item of the real test set with Daro's models and the configurations trained with step 4, and keeps each prediction.

- **NER:** each gold entity is classified as exact, partial (same label), wrong label or missed, with the same matching as the strict / relaxed metrics. Each missed entity is looked up, with the same label, in the silver annotations of the configuration.
- **Assertion:** the negation cue of each sentence (*absence de*, *pas de*, *sans*…), recall per cue, and how often each cue occurs among the negated training examples.
- **Relations:** gold vs predicted confusion matrix.
- **Outputs:**
  - `models/synthetic/error_analysis_summary.xlsx`: counts only, versioned;
  - `models/synthetic/error_analysis/`: per-item predictions (CSV) and the full 13-sheet workbook. They contain **real text**: the folder is git-ignored and must stay at the clinic.
- **Cache:** predictions are saved in `error_analysis/_predictions_cache.pkl`. Delete it after retraining a model.

### 7. `7_train_daro_protocol.py`: Daro's exact protocol

```bash
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v3
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v3 --tasks ner
```

For each task:
1. 5-fold cross-validation with early stopping (patience 3), seed 42 + fold id. NER folds: `MultilabelStratifiedKFold` over documents (notebook 2, needs `iterative-stratification`). Assertion and relation folds: `StratifiedGroupKFold` grouped by document (notebooks 3 and 4);
2. final number of epochs = rounded median of the 5 best epochs;
3. final model on 100% of the data, seed 42, then evaluation on the real test set.

- **Input:** the unmodified silver annotations of step 1.
- **Outputs:** `models/synthetic_cv5/<configuration>/<task>/results.json` (best epoch and validation history of each fold, final epochs, metrics) and `model/` (weights, not versioned).
- **Resuming:** a task that is already done is skipped.
- **Configurations trained with this step:** `sparcling_v3_t0.5`, `sparcling_cas_tol`, `sparcling_cas_tol_v3`, `sparcling_cas_tol_v4`, `sparcling_cas_tol_te`, `sparcling_cas_tol_v3_te`, `sparcling_cas_tol_v4_te`.

### 8. `8_te_repair_variant.py`: TE-repair variant (not retained)

On the synthetic title *Bilan de fin de traitement*, Daro's NER produces temporal-expression spans without a B- tag, which notebook 5 decodes as one-token fragments. This script rewrites such orphan TE runs into well-formed spans **before** decoding, for temporal expressions only, then runs step 7.

```bash
python scripts/8_te_repair_variant.py --selftest                       # toy cases
python scripts/8_te_repair_variant.py --config sparcling_cas_tol_v3
```

- **Outputs:** `inference_analysis_results/synthetic_reports_te_repair/` (silver, not versioned) and `models/synthetic_cv5_te_repair/<configuration>/<task>/results.json`.
- On `sparcling_cas_tol_v3` it brought no gain, so the published results use the unmodified silver.

### 9. `9_seed_check_ner.py`: seed sensitivity

Retrains the final NER model on 100% of the silver data with the number of epochs of step 7, for seeds 42 to 46. Seed 42 reproduces the step-7 model exactly.

```bash
python scripts/9_seed_check_ner.py                                          # cas_tol (10 epochs), cas_tol_v3 (9 epochs)
python scripts/9_seed_check_ner.py --config sparcling_cas_tol_v3 --epochs 9
```

- **Outputs:** `models/synthetic_seed_check/<configuration>/seed<N>/results.json`.

### 10. `10_diag_te_fragments.py`: TE diagnostic

Tests whether the 14 `sparcling_cas_tol` reports where a body occurrence of *en fin de traitement* is annotated as fragments explain its low temporal-expression score. Two arms, 3 seeds each, 10 NER epochs:
- **test:** without these 14 reports;
- **control:** without 14 random reports that do not have the problem.

- **Outputs:** `models/synthetic_diag_te/removed_docs.json` (synthetic report ids) and `models/synthetic_diag_te/<arm>/seed<N>/results.json`.

### 11. `11_build_additional_tables.py`: table of the additional experiments

Reads the `results.json` files of steps 3 and 7 to 10 and writes `models/results_additional_experiments.xlsx`:

| Sheet | Content |
|---|---|
| `daro_protocol` | Daro's models vs step-7 (and step-8) models: F1 per entity, assertion, relation, macros, final and per-fold epochs |
| `daro_protocol_rel` | precision, recall, F1 and support per relation |
| `seed_check` | NER F1 per seed, mean and standard deviation |
| `te_ablation` | NER F1 of the two diagnostic arms |
| `silver_counts` | silver entities and relations of each step-7 configuration (counts and % of the total), read from the graph file |

### 12. `12_plan_table_stats.py`: generation-plan statistics

Counts, per report, the tolerance cases targeted by the generation plan: LD (a toxicity with a location and a descriptor), GS (grade → location), ASSOC (tox → tox), their combinations with and without a temporal expression, temporal-expression types (moment, duration, shared reference), descriptor forms and descriptors without a location.

- **Inputs:** Daro's relation files (train + dev + test, 745 reports; test, 150 reports) for the real columns; the silver graph file for the step-7 configurations. Without the real files, only the silver columns are computed.
- **Output:** `models/plan_table_stats.xlsx` (counts and %, no text).
- Moment / duration and the descriptor forms use word lists built from the real vocabulary, so they are only computed for the real data. The forms of the 19 real reports with grades per site come from a manual reading and are written as constants.

## Reproducing everything from scratch (with the real data)

```bash
python scripts/1_annotate_synthetic_reports.py        # ≈ 5 h 45 for 21,000 reports
python scripts/2_reconstruct_real_ner_test.py
python scripts/3_evaluate_daro_reference.py
python scripts/4_train_and_evaluate.py --config all   # ≈ 20-60 min per configuration
python scripts/5_build_results_table.py               # already done at the end of steps 3 and 4
python scripts/6_error_analysis_real_test.py          # ≈ 10 min
python scripts/6_error_analysis_real_test.py --cv5    # ≈ 10 min, step-7 models
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol      # ≈ 3 h
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v3   # ≈ 3 h
python scripts/7_train_daro_protocol.py --config sparcling_v3_t0.5      # ≈ 3 h
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v4   # ≈ 3 h
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_te   # ≈ 3 h 15
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v3_te
python scripts/7_train_daro_protocol.py --config sparcling_cas_tol_v4_te
python scripts/8_te_repair_variant.py --config sparcling_cas_tol_v3     # ≈ 3 h 15 (optional)
python scripts/9_seed_check_ner.py                    # ≈ 50 min
python scripts/10_diag_te_fragments.py                # ≈ 30 min
python scripts/11_build_additional_tables.py
python scripts/12_plan_table_stats.py
```
