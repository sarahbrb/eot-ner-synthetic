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
| 6 | [`6_error_analysis_real_test.py`](6_error_analysis_real_test.py) | Error analysis on the real test set: error types, missed entities vs training vocabulary, negation cues, relation confusions | **yes** | yes | ≈ 10 min (seconds once cached) |

| Shared module | Content |
|---|---|
| [`_notebook5.py`](_notebook5.py) | Loads the code of Daro's notebook 5, `notebooks/5.inference_pdf_docx_reports_to_toxicity_events.ipynb` (named `5.inference_toxicity_event_extraction_portable.ipynb` in his folder at the clinic): models, tokenisation, filters, without copying them. Used by steps 1, 2 and 4 |
| [`_training.py`](_training.py) | All the training and evaluation logic: the 9 configurations, example construction, training, metrics, results table. Used by steps 3 to 6 |

**Without the real data** (this repository alone), you can run step 4 (training only, evaluation is skipped) and step 5. The step-1 annotations are already provided.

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
python scripts/4_train_and_evaluate.py --config all                        # all 9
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
- **Configurations:** `medgemma_5shot_0.3`, `medgemma_5shot_0.5`, `fewshot_5parmi12`, `fewshot_5parmi12_noms`, `fewshot_5parmi12_noms_forme`, `fewshot_6parmi12`, `fewshot_7parmi12`, `sparcling_v3_t0.3`, `sparcling_v3_t0.5`.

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

Predicts every item of the real test set with Daro's models and the 9 configurations, and keeps each prediction.

- **NER:** each gold entity is classified as exact, partial (same label), wrong label or missed, with the same matching as the strict / relaxed metrics. Each missed entity is looked up, with the same label, in the silver annotations of the configuration.
- **Assertion:** the negation cue of each sentence (*absence de*, *pas de*, *sans*…), recall per cue, and how often each cue occurs among the negated training examples.
- **Relations:** gold vs predicted confusion matrix.
- **Outputs:**
  - `models/synthetic/error_analysis_summary.xlsx`: counts only, versioned;
  - `models/synthetic/error_analysis/`: per-item predictions (CSV) and the full 13-sheet workbook. They contain **real text**: the folder is git-ignored and must stay at the clinic.
- **Cache:** predictions are saved in `error_analysis/_predictions_cache.pkl`. Delete it after retraining a model.

## Reproducing everything from scratch (with the real data)

```bash
python scripts/1_annotate_synthetic_reports.py        # ≈ 3 h 30 for 12,600 reports
python scripts/2_reconstruct_real_ner_test.py
python scripts/3_evaluate_daro_reference.py
python scripts/4_train_and_evaluate.py --config all   # ≈ 5 h
python scripts/5_build_results_table.py               # already done at the end of steps 3 and 4
python scripts/6_error_analysis_real_test.py          # ≈ 10 min
```
