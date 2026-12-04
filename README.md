# Extraction des toxicités de radiothérapie : entraîner sur des comptes rendus synthétiques, évaluer sur des comptes rendus réels

Ce dépôt teste si l'on peut entraîner les modèles d'extraction des toxicités radio-induites **uniquement sur des comptes rendus de fin de radiothérapie synthétiques** (générés par LLM), et quelles performances on obtient ensuite sur les **comptes rendus réels**.

Le point de départ est le pipeline de Daro SIM (stage GHM-IDH, 2026), entraîné sur des comptes rendus réels annotés à la main. Il enchaîne trois modèles :

| Tâche | Ce qui est prédit | Modèle de base |
|---|---|---|
| **Entités (NER)** | toxicité, grade, localisation, descripteur, expression temporelle (étiquetage BIOES) | DrBERT-7GB |
| **Assertion** | la toxicité est-elle affirmée ou niée ? | AliBERT-7GB |
| **Relations** | quelle entité se rapporte à quelle toxicité (tox→grade, tox→localisation, tox→descripteur, tox→temps, tox→tox, grade→localisation) | CamemBERT-bio |

La démarche suivie ici :

1. **Annoter automatiquement** 12 600 comptes rendus synthétiques avec les modèles de Daro entraînés sur données réelles. Ce sont des annotations « silver », produites par des modèles et non relues à la main.
2. **Ré-entraîner les trois modèles de base** sur ces seules annotations synthétiques, séparément pour chacune des 9 configurations de génération. On part de DrBERT, AliBERT et CamemBERT-bio non fine-tunés, avec le protocole de Daro.
3. **Évaluer** chaque modèle sur le **jeu de test réel de Daro** (150 documents annotés à la main), le même que pour ses modèles, afin de comparer directement les résultats.

> **Aucune donnée réelle n'est incluse dans ce dépôt** : ni comptes rendus, ni annotations manuelles, ni jeu de test réel, ni modèles entraînés sur données réelles. La section [Données](#données) détaille ce qui est inclus et ce qui ne l'est pas.

---

## Sommaire

- [Résultats principaux](#résultats-principaux)
- [Pipeline](#pipeline)
- [Données](#données)
- [Annotation automatique des comptes rendus synthétiques](#annotation-automatique-des-comptes-rendus-synthétiques)
- [Protocole d'entraînement et d'évaluation](#protocole-dentraînement-et-dévaluation)
- [Résultats détaillés](#résultats-détaillés)
- [Reproduire](#reproduire)
- [Structure du dépôt](#structure-du-dépôt)
- [Limites](#limites)
- [Crédits](#crédits)

---

## Résultats principaux

Tous les scores sont mesurés sur le **même jeu de test réel**. La première ligne correspond aux modèles de Daro, entraînés sur données réelles. Dans chaque colonne, le **gras** marque la meilleure configuration synthétique.

| Données d'entraînement | Entités F1 micro (strict) | Entités F1 macro (strict) | Assertion F1 macro | Relations F1 macro (6 types) | Relations F1 macro (4 types) |
|---|---|---|---|---|---|
| ***Réel (Daro)*** | ***0,912*** | ***0,851*** | ***1,000*** | ***0,860*** | ***0,957*** |
| medgemma 5shot t0.3 | 0,739 | 0,623 | 0,837 | 0,504 | 0,756 |
| medgemma 5shot t0.5 | 0,798 | 0,717 | 0,834 | 0,511 | 0,766 |
| fewshot 5parmi12 | 0,834 | 0,732 | 0,850 | 0,682 | 0,834 |
| fewshot 5parmi12_noms | 0,846 | **0,757** | 0,975 | 0,679 | 0,828 |
| fewshot 5parmi12_noms_forme | 0,839 | 0,743 | 0,945 | 0,559 | 0,836 |
| fewshot 6parmi12 | **0,850** | 0,753 | 0,875 | **0,709** | 0,820 |
| fewshot 7parmi12 | 0,833 | 0,722 | 0,940 | 0,658 | **0,857** |
| sparcling v3 t0.3 | 0,748 | 0,547 | **0,981** | 0,517 | 0,778 |
| sparcling v3 t0.5 | 0,788 | 0,645 | **0,981** | 0,533 | 0,797 |

*Strict : l'entité prédite doit avoir exactement les bornes de l'entité de référence. Relations sur 4 types : tox→grade, tox→localisation, tox→descripteur et tox→temps. On exclut tox→tox et grade→localisation, presque absentes des textes synthétiques.*

**Ce qu'il faut retenir :**

- **Aucune configuration synthétique n'atteint le modèle réel**, mais la famille **fewshot** s'en approche : environ 0,85 en F1 micro sur les entités, contre 0,91.
- **fewshot_6parmi12** obtient les meilleures entités et les meilleures relations. **fewshot_5parmi12_noms** est la plus équilibrée sur les trois tâches.
- **Le grade (F1 ≈ 0,95) et la toxicité (≈ 0,89) sont bien appris.** L'écart avec le réel vient surtout de la **localisation** (0,30 à 0,62 contre 0,74) et des **descripteurs** (0,25 à 0,50 contre 0,73). Pour ces deux types, le problème est surtout un **manque de rappel**.
- **Les relations tox→tox et grade→localisation ne sont presque jamais apprises**, parce que ces tournures sont quasi absentes des textes synthétiques. Par exemple, deux grades différents dans la même phrase concernent 0,1 à 0,3 % des phrases synthétiques, contre 9,6 % des phrases réelles. C'est l'essentiel de l'écart sur le macro-F1 des relations.
- **L'assertion dépend de la façon dont les négations sont écrites** dans les textes synthétiques. Selon la configuration, le rappel des toxicités niées varie de 0,59 à 0,98.
- **La température 0,5 donne de meilleurs résultats que 0,3**, aussi bien pour 5shot que pour sparcling.

Tous les détails (précision, rappel, F1 et effectif par entité, par classe et par relation) se trouvent dans [`models/synthetic/results_real_test.xlsx`](models/synthetic/results_real_test.xlsx). La section [Résultats détaillés](#résultats-détaillés) en reprend l'essentiel.

---

## Pipeline

```
Comptes rendus synthétiques (9 configurations x 1 400 CR)
   synthetic_reports/<famille>/<configuration>/{metabric,seer}.jsonl
        |
        |  annotate_synthetic_reports.py
        |  = modèles de Daro entraînés sur données réelles + filtres du notebook 5
        v
Annotations "silver" au format graphe (entités, assertions, relations)
   inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl.gz
        |
        |  train_synthetic_models.py --config <configuration>
        |  = DrBERT / AliBERT / CamemBERT-bio de base, ré-entraînés sur une configuration
        v
3 modèles par configuration  ──>  évaluation sur le test réel de Daro (150 docs)
                                    models/synthetic/<configuration>/<tâche>/results.json
                                    models/synthetic/results_real_test.xlsx
```

---

## Données

### Inclus dans ce dépôt

| Contenu | Emplacement | Taille |
|---|---|---|
| Comptes rendus synthétiques des 9 configurations (12 600 CR) | `synthetic_reports/` | ≈ 55 Mo |
| Annotations silver au format graphe (données d'entraînement) | `inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl.gz` | 45 Mo décompressé |
| Événements de toxicité, versions filtrée et brute (format `all_toxicity_events.jsonl`) | `…/synthetic_toxicity_events_{filtered,raw}.jsonl.gz` | |
| Tableau une ligne par toxicité (onglets summary / filtered / raw) | `…/synthetic_toxicity_table.xlsx` et `.csv.gz` | |
| Toxicités retirées par les filtres, par rapport | `…/synthetic_removed_toxicities.tsv` | |
| Métriques sur le test réel (métriques uniquement, aucun texte) | `models/synthetic/*/*/results.json`, `models/synthetic/results_real_test.xlsx` | |
| Notebooks de Daro, **sans aucune sortie** | `1.` à `7.*.ipynb` | |
| Scripts de ce travail | `annotate_synthetic_reports.py`, `train_synthetic_models.py`, `reconstruct_ner_test.py` | |

Les gros fichiers JSONL et CSV sont compressés en `.gz`. Le script d'entraînement lit directement la version compressée. Pour les ouvrir à la main :

```bash
python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl.gz','rb'), open('inference_analysis_results/synthetic_reports/synthetic_annotations_graph.jsonl','wb'))"
```

### Non inclus (données réelles ou trop lourdes)

| Contenu | Pourquoi |
|---|---|
| Comptes rendus réels, annotations manuelles, splits BIOES | données de patients |
| Jeux de test réels (`assertion_test.jsonl`, `relation_test_holdout.jsonl`, test NER reconstruit) | données de patients |
| Modèles fine-tunés de Daro (`models/entity_ner/`, `models/assertion_tox/`, `models/relation_5fold_model_comparison/`) | entraînés sur données réelles, et volumineux |
| Poids des modèles entraînés sur synthétique (`models/synthetic/*/*/model/`) | ≈ 1 Go par modèle, 27 modèles |
| Sorties d'inférence sur les CR réels (`all_toxicity_events.jsonl`, export INCEpTION, EDA) | données de patients |

Le `.gitignore` bloque tous ces chemins, pour éviter de les ajouter par erreur.

**Nettoyage des notebooks :** toutes les sorties de cellules ont été supprimées, car elles contenaient des extraits du corpus réel. L'unique phrase réelle présente dans le code (cellule 9 du notebook 4) a été remplacée par une phrase neutre : le nom du médecin, la date et le poids ont été retirés, et les positions des entités sont conservées. Les chemins d'origine (`C:\Users\sim\...`) ont été laissés tels quels : il faut les adapter pour relancer ces notebooks.

### Les 9 configurations synthétiques

Chaque configuration contient 1 400 comptes rendus. 700 sont générés à partir de profils de patientes du jeu de données public **METABRIC**, et 700 à partir de **SEER**. Les noms, dates et établissements sont fictifs. La fiche [`synthetic_reports/README.md`](synthetic_reports/README.md) décrit les données en détail.

| Famille | Configuration | Génération |
|---|---|---|
| `01_comparaison_modeles` | `medgemma27b/5shot_0.3`, `medgemma27b/5shot_0.5` | MedGemma-27B, prompt avec 5 exemples, température 0,3 ou 0,5 |
| `04_fewshot` | `5parmi12`, `6parmi12`, `7parmi12` | MedGemma-27B, 5, 6 ou 7 exemples tirés parmi 12 CR réels anonymisés |
| `04_fewshot` | `5parmi12_noms`, `5parmi12_noms_forme` | idem avec 5 exemples, en variant les noms (et la forme du CR pour `_forme`) |
| `05_sparcling_integre_v3` | `integre_v3_t0.3`, `integre_v3_t0.5` | corpus SPARCLING intégré v3 (pool de sections INCa), température 0,3 ou 0,5 |

Les rapports fewshot sont générés à partir d'exemples réels anonymisés. Avant publication, nous avons vérifié qu'**aucune des quelque 290 000 phrases synthétiques ne reprend mot pour mot l'une des 950 phrases réelles disponibles** (phrases d'au moins 40 caractères contenant une toxicité, tirées des fichiers d'entraînement, de validation et de test). Cette vérification ne couvre pas tout le corpus réel, mais seulement les phrases qui contiennent une toxicité.

---

## Annotation automatique des comptes rendus synthétiques

`annotate_synthetic_reports.py` **exécute directement le code du notebook 5** de Daro, sans le recopier, pour garantir exactement le même comportement :

- extraction de la section « tolérance / fin de traitement » (`extract_focus`), avec le CR complet en secours ;
- normalisation des mentions OMS ;
- NER (seuil de confiance de 0,96 sur les toxicités), puis assertion, puis relations ;
- filtres de Daro : listes `valid_tox` / `invalid_tox` établies par les annotateurs, et règle des 25 premiers tokens quand la section a été trouvée ;
- fusion des localisations et expressions temporelles fragmentées, dédoublonnage des relations tox→tox.

Seules l'entrée (le champ `cr_text` des JSONL au lieu de PDF ou DOCX) et la forme de la sortie changent. Deux versions sont produites :

- **filtrée** : le pipeline exact du notebook 5. C'est elle qui sert de données d'entraînement ;
- **brute** : les modèles seuls, appliqués au CR entier, sans filtres.

| Configuration | Section ciblée trouvée | Toxicités (filtrée) | Toxicités (brute) | Entités | Relations |
|---|---|---|---|---|---|
| medgemma 5shot t0.3 | 100 % | 7 055 | 10 162 | 17 694 | 8 777 |
| medgemma 5shot t0.5 | 100 % | 6 959 | 10 137 | 17 461 | 8 713 |
| fewshot 5parmi12 | 100 % | 5 718 | 10 051 | 17 246 | 7 726 |
| fewshot 5parmi12_noms | 99 % | 5 425 | 8 998 | 16 335 | 7 158 |
| fewshot 5parmi12_noms_forme | 66 % | 4 189 | 6 986 | 10 931 | 5 013 |
| fewshot 6parmi12 | 100 % | 5 796 | 10 015 | 17 395 | 7 825 |
| fewshot 7parmi12 | 100 % | 5 791 | 10 015 | 17 371 | 7 892 |
| sparcling v3 t0.3 | 90 % | 4 895 | 7 791 | 13 874 | 6 023 |
| sparcling v3 t0.5 | 90 % | 4 928 | 7 860 | 13 738 | 5 993 |

Toutes configurations confondues : 12 600 rapports, aucun échec, 50 756 toxicités dans la version filtrée et 82 015 dans la version brute. Quand la section ciblée n'est pas trouvée, seules les toxicités de la liste `valid_tox` sont conservées. Sur un échantillon de ces rapports, environ 86 % des toxicités restent repérées.

Le fichier graphe reprend le format des annotations de Daro (`doc_id`, `text`, `entities`, `relations`, `meta`), avec en plus les confiances des modèles.

---

## Protocole d'entraînement et d'évaluation

Le protocole reprend celui des notebooks de Daro, pour que les scores soient comparables :

| Élément | Choix (identique à Daro sauf mention) |
|---|---|
| Modèles de base | `Dr-BERT/DrBERT-7GB`, `quinten-datalab/AliBERT-7GB`, `almanach/camembert-bio-base` (modèles de base, pas les versions fine-tunées) |
| Construction des exemples | NER : phrases contenant au moins une entité, BIOES (notebook 1). Assertion : toxicité entre balises `<tox>` (notebook 3). Relations : paires entre balises `<e1_x>` / `<e2_x>`, paires NONE ramenées à 2 fois le nombre de paires positives (notebook 4) |
| Hyperparamètres | lr 2e-5, batch 8, weight decay 0,01, perte pondérée par classe (assertion et relations), early stopping de patience 3 |
| Nombre maximal d'epochs | NER 30, assertion 20, relations 20 |
| Métrique de sélection | `macro_entity_f1` (NER), `macro_f1` (assertion), `positive_macro_f1` (relations) |
| Choix du nombre d'epochs | **différent** : un seul split 90/10, groupé par patiente synthétique, au lieu de 5 folds de validation croisée avec l'epoch médiane |
| Modèle final | ré-entraîné sur 100 % de la configuration pendant le nombre d'epochs retenu |
| Test | le **test réel de Daro** (150 documents), avec ses fonctions de calcul des métriques : seqeval, appariement strict / relaxed (notebook 2), métriques d'assertion (notebook 3) et de relations (notebook 4) |

**Jeu de test NER :** le fichier `test.bioes.jsonl` de Daro n'était pas disponible. `reconstruct_ner_test.py` le **reconstruit** à partir des fichiers de test d'assertion et de relations, construits sur les mêmes 150 documents. Le résultat compte 257 phrases et 897 entités sur 898 (une expression temporelle manque). Contrôle : le modèle NER de Daro obtient **0,918** en F1 seqeval sur le test reconstruit, contre **0,9235** dans ses résultats. La ligne « Réel (Daro) » des tableaux est ré-évaluée de la même façon (`--reference`).

Durées sur une RTX 4000 Ada (20 Go) : environ 20 à 60 min par configuration pour les trois tâches, soit environ 5 h pour les 9 configurations.

| Configuration | NER : exemples / epoch retenue | Assertion : exemples / epoch retenue | Relations : exemples / epoch retenue |
|---|---|---|---|
| medgemma 5shot t0.3 | 5 843 / 6 | 7 055 / 1 | 16 356 / 5 |
| medgemma 5shot t0.5 | 5 742 / 15 | 6 959 / 3 | 16 329 / 4 |
| fewshot 5parmi12 | 5 472 / 6 | 5 718 / 7 | 15 038 / 16 |
| fewshot 5parmi12_noms | 5 150 / 6 | 5 425 / 3 | 14 434 / 10 |
| fewshot 5parmi12_noms_forme | 3 915 / 10 | 4 189 / 2 | 9 494 / 2 |
| fewshot 6parmi12 | 5 538 / 4 | 5 796 / 4 | 15 143 / 14 |
| fewshot 7parmi12 | 5 519 / 13 | 5 791 / 1 | 14 965 / 3 |
| sparcling v3 t0.3 | 4 555 / 10 | 4 895 / 6 | 13 111 / 2 |
| sparcling v3 t0.5 | 4 566 / 11 | 4 928 / 2 | 12 935 / 2 |

---

## Résultats détaillés

### Entités : F1 par type (strict / relaxed)

Effectifs du test réel : TOX 422, GRADE 248, LOC 109, DESC 58, TE 61.

| Données d'entraînement | Toxicité | Grade | Localisation | Descripteur | Expr. temporelle |
|---|---|---|---|---|---|
| ***Réel (Daro)*** | *0,953 / 0,974* | *0,980 / 0,988* | *0,738 / 0,876* | *0,734 / 0,752* | *0,848 / 0,896* |
| 5shot t0.3 | 0,759 / 0,776 | 0,947 / 0,963 | 0,303 / 0,664 | 0,247 / 0,272 | **0,857** / 0,872 |
| 5shot t0.5 | 0,811 / 0,835 | 0,954 / 0,962 | 0,592 / 0,798 | 0,447 / 0,485 | 0,780 / 0,823 |
| fewshot 5parmi12 | 0,889 / 0,912 | 0,958 / 0,962 | 0,563 / 0,771 | 0,427 / 0,485 | 0,821 / 0,851 |
| fewshot 5parmi12_noms | 0,888 / 0,911 | **0,966 / 0,974** | 0,612 / **0,810** | **0,505 / 0,525** | 0,812 / 0,857 |
| fewshot 5parmi12_noms_forme | 0,891 / 0,918 | 0,957 / 0,965 | 0,558 / 0,779 | 0,500 / 0,521 | 0,809 / 0,853 |
| fewshot 6parmi12 | **0,900 / 0,923** | 0,952 / 0,960 | **0,618** / 0,807 | 0,462 / 0,484 | 0,831 / **0,877** |
| fewshot 7parmi12 | 0,891 / 0,916 | 0,960 / 0,964 | 0,589 / 0,805 | 0,440 / 0,462 | 0,731 / 0,800 |
| sparcling t0.3 | 0,877 / 0,903 | 0,948 / 0,961 | 0,398 / 0,760 | 0,312 / 0,390 | 0,199 / 0,547 |
| sparcling t0.5 | 0,875 / 0,900 | 0,950 / 0,963 | 0,367 / 0,725 | 0,333 / 0,359 | 0,702 / 0,754 |

### Assertion

Effectifs du test réel : 44 toxicités niées, 378 affirmées.

| Données d'entraînement | Niée : précision | Niée : rappel | Niée : F1 | Affirmée : F1 | F1 macro |
|---|---|---|---|---|---|
| ***Réel (Daro)*** | *1,000* | *1,000* | *1,000* | *1,000* | *1,000* |
| 5shot t0.3 | 0,867 | 0,591 | 0,703 | 0,971 | 0,837 |
| 5shot t0.5 | 0,681 | 0,727 | 0,703 | 0,964 | 0,834 |
| fewshot 5parmi12 | 0,848 | 0,636 | 0,727 | 0,973 | 0,850 |
| fewshot 5parmi12_noms | 0,955 | 0,955 | 0,955 | 0,995 | 0,975 |
| fewshot 5parmi12_noms_forme | 0,872 | 0,932 | 0,901 | 0,988 | 0,945 |
| fewshot 6parmi12 | 0,725 | 0,841 | 0,779 | 0,972 | 0,875 |
| fewshot 7parmi12 | 0,949 | 0,841 | 0,892 | 0,988 | 0,940 |
| sparcling t0.3 | **0,956** | **0,977** | **0,966** | **0,996** | **0,981** |
| sparcling t0.5 | **0,956** | **0,977** | **0,966** | **0,996** | **0,981** |

### Relations : F1 par type

Effectifs du test réel : tox→grade 255, tox→loc 99, tox→desc 67, tox→temp 109, tox→tox 25, grade→loc 6, NONE 945.

| Données d'entraînement | tox→grade | tox→loc | tox→desc | tox→temp | tox→tox | grade→loc | Macro 6 types | Macro 4 types |
|---|---|---|---|---|---|---|---|---|
| ***Réel (Daro)*** | *1,00* | *0,93* | *0,92* | *0,97* | *0,80* | *0,53* | *0,86* | *0,96* |
| 5shot t0.3 | 0,94 | 0,71 | 0,49 | 0,89 | 0,00 | 0,00 | 0,50 | 0,76 |
| 5shot t0.5 | 0,94 | 0,80 | 0,43 | 0,89 | 0,00 | 0,00 | 0,51 | 0,77 |
| fewshot 5parmi12 | **0,97** | 0,82 | **0,74** | 0,80 | **0,76** | 0,00 | 0,68 | 0,83 |
| fewshot 5parmi12_noms | 0,96 | 0,82 | 0,66 | 0,87 | **0,76** | 0,00 | 0,68 | 0,83 |
| fewshot 5parmi12_noms_forme | 0,94 | 0,81 | 0,64 | **0,96** | 0,00 | 0,00 | 0,56 | 0,84 |
| fewshot 6parmi12 | 0,96 | 0,85 | 0,67 | 0,78 | 0,74 | **0,25** | **0,71** | 0,82 |
| fewshot 7parmi12 | 0,96 | **0,86** | 0,66 | 0,94 | 0,53 | 0,00 | 0,66 | **0,86** |
| sparcling t0.3 | 0,94 | 0,80 | 0,55 | 0,81 | 0,00 | 0,00 | 0,52 | 0,78 |
| sparcling t0.5 | 0,95 | 0,78 | 0,53 | 0,94 | 0,00 | 0,00 | 0,53 | 0,80 |

Le fichier `results_real_test.xlsx` donne aussi la précision, le rappel et l'effectif pour chaque relation.

**Point à vérifier :** l'expression temporelle de *sparcling t0.3* n'obtient que 0,20 de F1 strict, contre 0,70 pour t0.5 et environ 0,80 ailleurs. Cela peut venir d'une façon d'écrire les dates propre à ces rapports, ou des annotations silver de cette configuration.

---

## Reproduire

### 1. Environnement

Python 3.10, conda. Testé avec torch 2.11 (CUDA 12.6) et transformers 5.6 sur une RTX 4000 Ada.

```bash
conda env create -f environment.yml
conda activate ner-env
```

Le tokenizer de DrBERT ne se charge pas avec `AutoTokenizer` dans les versions récentes de transformers. Le script reprend le contournement de Daro : il reconstruit un `PreTrainedTokenizerFast` à partir de `tokenizer.json`. Le message `[warning] AutoTokenizer failed for Dr-BERT/DrBERT-7GB` est donc normal.

### 2. Entraîner sur les données synthétiques (possible sans données réelles)

Les modèles de base sont téléchargés automatiquement depuis le Hugging Face Hub.

```bash
python train_synthetic_models.py --config fewshot_6parmi12   # une configuration
python train_synthetic_models.py --config all                # les 9 configurations
```

Les modèles sont écrits dans `models/synthetic/<configuration>/<tâche>/model/`. Si le jeu de test réel est absent, l'évaluation est simplement sautée et un message l'indique. Une configuration déjà traitée (`results.json` présent) est ignorée, ce qui permet de reprendre après une interruption.

### 3. Évaluer sur le test réel (accès aux données réelles nécessaire)

Placez les fichiers de Daro aux emplacements attendus :

```
models/assertion_tox/assertion_test.jsonl
models/relation_5fold_model_comparison/relation_test_holdout.jsonl
models/entity_ner/ner_ft_final_DrBERT/                          # pour --reference et la reconstruction
models/assertion_tox/final_alibert_7gb_assertion_model/          # pour --reference
models/relation_5fold_model_comparison/final_model/camembert_bio/   # pour --reference
```

puis :

```bash
python reconstruct_ner_test.py                    # reconstruit le test NER réel
python train_synthetic_models.py --reference      # ré-évalue les modèles de Daro (ligne de référence)
python train_synthetic_models.py --config all     # entraînement + évaluation
python train_synthetic_models.py --summary        # régénère results_real_test.xlsx
```

### 4. Ré-annoter les comptes rendus synthétiques (modèles de Daro nécessaires)

```bash
python annotate_synthetic_reports.py              # tout (reprend là où il s'est arrêté)
python annotate_synthetic_reports.py --limit 20   # test rapide
python annotate_synthetic_reports.py --tables-only
```

Seules les familles `01_comparaison_modeles`, `04_fewshot` et `05_sparcling_integre_v3` sont annotées (constante `FAMILIES`).

> Ce script et `train_synthetic_models.py` relisent les mêmes fichiers d'annotations. Ne lancez pas une annotation pendant un entraînement : l'entraînement pourrait lire un fichier en cours d'écriture.

---

## Structure du dépôt

```
.
├── README.md
├── environment.yml                         # environnement conda ner-env
├── annotate_synthetic_reports.py           # annotation silver des CR synthétiques (code du notebook 5)
├── train_synthetic_models.py               # entraînement par configuration + évaluation sur le test réel
├── reconstruct_ner_test.py                 # reconstruction du test NER réel de Daro
├── 1.bioes-tag-prep-for-NER-and-stats.ipynb               # Daro : préparation BIOES, statistiques
├── 2.eot_entity_ner_models.ipynb                          # Daro : comparaison de modèles NER, validation croisée, test
├── 2.eot_entity_ner_models_gliner_per_model_labels.ipynb  # Daro : variante GLiNER
├── 3.tox_property_prediction_model.ipynb                  # Daro : assertion affirmée / niée
├── 4.relation_5fold_model_comparison_logging_style.ipynb  # Daro : relations
├── 5.inference_toxicity_event_extraction_portable.ipynb   # Daro : inférence + filtres
├── 6.tox_event_to_inception_viewer.ipynb                  # Daro : export INCEpTION
├── 7.EDA_extracted_entities.ipynb                         # Daro : analyse des extractions
├── synthetic_reports/                      # CR synthétiques (9 configurations) + fiche de données
├── inference_analysis_results/
│   └── synthetic_reports/                  # annotations silver (.jsonl.gz), tableaux
└── models/
    └── synthetic/
        ├── results_real_test.xlsx          # tableau récapitulatif + onglets détaillés
        ├── reference_real/<tâche>/results.json      # modèles de Daro ré-évalués
        └── <configuration>/<tâche>/results.json     # métriques, epoch retenue, historique
```

---

## Limites

- **Les annotations sont « silver ».** Elles reprennent les erreurs des modèles de Daro et le biais de ses filtres. Sur les rapports où la section ciblée n'est pas trouvée, environ 14 % des toxicités sont manquées, par exemple *radioépithélite* (jamais détectée), *réaction cutanée*, ou *sécheresse* sous le seuil de 0,96. Les modèles entraînés ici apprennent donc à imiter le pipeline réel, et non une annotation de référence.
- **L'epoch est choisie avec un seul split** au lieu de la validation croisée à 5 folds de Daro : la sélection est un peu plus bruitée.
- **Le test NER est reconstruit** : il manque 1 entité sur 898, et l'écart avec Daro est de -0,005 en F1.
- **Petits effectifs :** grade→localisation ne compte que 6 exemples dans le test, et tox→tox 25. Leurs scores sont très instables.
- **La vérification d'absence de copie** des CR réels dans les rapports fewshot ne porte que sur les phrases réelles contenant une toxicité, pas sur le corpus réel entier.

Prochaines étapes possibles : corriger les annotations avec des règles, entraîner sur un mélange réel + synthétique, entraîner sur plusieurs configurations combinées, et analyser les erreurs (localisation, descripteurs, tox→tox).

---

## Crédits

- **Pipeline sur données réelles, notebooks 1 à 7, modèles fine-tunés :** Daro SIM, stage au GHM-IDH (février à août 2026). Les listes `valid_tox` / `invalid_tox` et les annotations réelles ont été établies par l'équipe clinique du GHM-IDH.
- **Génération des comptes rendus synthétiques :** projets `synthetic-rt-reports-fr`, `diverse-rt-reports` et SPARCLING.
- **Annotation des comptes rendus synthétiques, entraînement par configuration, évaluation :** Sarah Bouaraba.

Les notebooks de Daro sont reproduits sans leurs sorties, pour documenter le pipeline d'origine. Ils restent son travail : parlez-lui avant toute diffusion hors de l'équipe.
