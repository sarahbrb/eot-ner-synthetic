"""STEP 12 - Counts behind the generation-plan tables (real corpus vs silver).

The generation plan of the sparcling_cas_tol* configurations targets "tolerance
cases". This script counts, per report, which cases occur:

- LD  : a toxicity that has both a location and a descriptor;
- GS  : a grade -> location relation (grades given per site);
- ASSOC: a tox -> tox relation (associated toxicities);
- TE  : a tox -> time relation, split into "moment", "duration" (real data
        only) and "shared reference" (one temporal expression linked to >= 2
        toxicities);
- descriptor forms (real data only): adverb, intensity / evolution, adjective,
  negation;
- descriptor without location: a report with descriptors but no LD case.

It is run on:
- the real corpus (Daro's relation files: train + dev + test, 745 reports)
  and the real test set (150 reports). Needs the real data (clinic only);
- the silver annotations of every step-7 configuration (no real data needed).

Output: models/plan_table_stats.xlsx (counts and % only, no text).

The classification of the 19 real reports with grades per site into "two
sites", "three sites" and "compact" was done by reading the sentences; those
counts are written as constants (REAL_GS_FORMS) since they cannot be recomputed
without a human reading.

Usage (from the repository root):
    python scripts/12_plan_table_stats.py
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

M = T.PROJECT_ROOT / "models"
OUT = M / "plan_table_stats.xlsx"
REAL_FILES = [M / "relation_5fold_model_comparison" / f for f in (
    "relation_train_original_fold1_balanced.jsonl", "relation_dev_original_fold1.jsonl",
    "relation_test_holdout.jsonl")]

# Descriptor forms (lower-cased descriptor text). Anything else is "adjective".
ADVERB = {"un peu", "à peine", "très", "plus marquée", "très peu", "peu", "modérément", "plus", "moins",
          "bien marquée", "peu marquée", "peu exsudative", "très importante", "très important",
          "très modérée", "assez importante", "assez triste", "plutôt bien tolérée", "plutôt", "à minima",
          "manière majeure", "peu de", "physiquement", "moralement", "bien tolérés"}
EVOLUTION = {"diminution", "début", "amélioration", "améliorée", "améliorées", "amélioré", "baisse", "cédé",
             "cédant", "disparu", "cicatrisation", "cicatrisation quasi\xadcomplète", "évoluant",
             "en majoration", "une régression", "a régressé", "stabilité", "stable", "restée stable",
             "bonne amélioration", "résolutif", "cicatrisé", "cicatrisée", "amendée", "soulagé", "calmé",
             "diminué", "accentuée"}
NEGATION = {"non exsudative", "non compliquée", "quasiment aucune"}
DESC_FORMS = ["adverb", "intensity / evolution", "adjective", "negation"]

# Temporal expressions of the real corpus describing a duration or a course
# rather than a moment (all the others are "moment").
DURATION = {"plusieurs semaines", "derniers mois", "qui ont cédé après la 2ème semaine", "assez rapide",
            "très rapidement", "persistance", "épisodes intermittents", "par moment", "stable"}
REAL_TEST_REPORTS = 150  # one test report has no candidate relation pair at all

COMBOS = [("none", (0, 0, 0)), ("LD only", (1, 0, 0)), ("ASSOC only", (0, 0, 1)), ("GS only", (0, 1, 0)),
          ("LD + ASSOC", (1, 0, 1)), ("LD + GS", (1, 1, 0)), ("GS + ASSOC", (0, 1, 1)), ("LD + GS + ASSOC", (1, 1, 1))]

# Manual reading of the real reports with grades per site (all / test).
REAL_GS_FORMS = {"two sites": (4, 0), "compact": (12, 2), "three sites": (3, 1),
                 "of which 'general grade + exception'": (15, None)}


def desc_form(text):
    t = text.strip().lower()
    if t in NEGATION:
        return "negation"
    if t in ADVERB:
        return "adverb"
    if t in EVOLUTION:
        return "intensity / evolution"
    return "adjective"


def real_relations():
    """Positive relations of Daro's files as (doc, label, e1_id, e2_id, e2_text)."""
    rows, docs, test_docs = [], set(), set()
    for path in REAL_FILES:
        for r in T.read_jsonl(path):
            docs.add(r["doc_id"])
            if path.name.endswith("test_holdout.jsonl"):
                test_docs.add(r["doc_id"])
            if r["label_text"] != "NONE":
                rows.append((r["doc_id"], r["label_text"], r["e1_id"], r["e2_id"], r["e2_text"]))
    return rows, docs, test_docs


def silver_relations(slug):
    family, config = T.CONFIGS[slug]
    rows, docs = [], set()
    for d in T.read_jsonl(T.GRAPH_JSONL):
        if d["meta"]["family"] != family or d["meta"]["config"] != config:
            continue
        docs.add(d["doc_id"])
        text = {e["entity_id"]: e["text"] for e in d["entities"]}
        for r in d.get("relations", []):
            rows.append((d["doc_id"], r["relation_type"], r["source_id"], r["target_id"], text[r["target_id"]]))
    return rows, docs


def stats(rows, docs, name, n_reports=None, real=True):
    """Counts for one report set. Reports absent from ``docs`` (no relation pair)
    count as "none". The descriptor-form and duration lists were built from the
    real vocabulary, so those rows are only computed for real data."""
    n = n_reports or len(docs)
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r[0]].append(r)
    out = []

    def add(section, item, count):
        out.append({"data": name, "reports": n, "section": section, "item": item,
                    "count": count, "%": round(100 * count / n, 1) if n else None})

    flags = {}
    for d in docs:
        rs = by_doc.get(d, [])
        loc = {r[2] for r in rs if r[1] == "rel_tox_loc"}
        desc = {r[2] for r in rs if r[1] == "rel_tox_desc"}
        flags[d] = (int(bool(loc & desc)), int(any(r[1] == "rel_grade_loc" for r in rs)),
                    int(any(r[1] == "rel_tox_tox" for r in rs)), int(any(r[1] == "rel_tox_temp" for r in rs)))
    c = Counter(flags.values())
    c[(0, 0, 0, 0)] += n - len(docs)
    for label, (a, b, cc) in COMBOS:
        add("combinations", f"{label}, without TE", c[(a, b, cc, 0)])
        add("combinations", f"{label}, with TE", c[(a, b, cc, 1)])

    temp = [r for r in rows if r[1] == "rel_tox_temp"]
    te_tox = defaultdict(set)
    for r in temp:
        te_tox[(r[0], r[3])].add(r[2])
    add("temporal expressions", "report with >= 1 TE", len({r[0] for r in temp}))
    if real:
        add("temporal expressions", "moment", len({r[0] for r in temp if r[4].strip().lower() not in DURATION}))
        add("temporal expressions", "duration", len({r[0] for r in temp if r[4].strip().lower() in DURATION}))
    add("temporal expressions", "shared reference (TE linked to >= 2 toxicities)",
        len({d for (d, _), t in te_tox.items() if len(t) >= 2}))

    desc_rows = [r for r in rows if r[1] == "rel_tox_desc"]
    with_desc = {r[0] for r in desc_rows}
    add("descriptors", "report with >= 1 descriptor", len(with_desc))
    add("descriptors", "descriptor without location (no LD case)", len({d for d in with_desc if not flags[d][0]}))
    if real:
        for form in DESC_FORMS:
            add("descriptors", f"form: {form}", len({r[0] for r in desc_rows if desc_form(r[4]) == form}))

    add("grades", "report with a graded toxicity", len({r[0] for r in rows if r[1] == "rel_tox_graimp"}))
    add("grades", "grades per site (>= 1 grade -> location)", sum(f[1] for f in flags.values()))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows_out = []
    if all(p.exists() for p in REAL_FILES):
        rows, docs, test_docs = real_relations()
        rows_out += stats(rows, docs, "real")
        rows_out += stats([r for r in rows if r[0] in test_docs], test_docs, "real test", REAL_TEST_REPORTS)
        for form, (n_all, n_test) in REAL_GS_FORMS.items():
            for name, value in (("real", n_all), ("real test", n_test)):
                if value is not None:
                    rows_out.append({"data": name, "reports": None, "section": "grades per site: form (manual)",
                                     "item": form, "count": value, "%": None})
    else:
        T.log("Real relation files not found: only the silver columns are computed.")
    for d in sorted((M / "synthetic_cv5").glob("*")):
        if d.is_dir() and d.name in T.CONFIGS:
            rows, docs = silver_relations(d.name)
            rows_out += stats(rows, docs, f"silver {d.name}", real=False)

    long = pd.DataFrame(rows_out)
    wide = long.pivot_table(index=["section", "item"], columns="data", values="count", sort=False, aggfunc="first")
    with pd.ExcelWriter(OUT, engine="openpyxl") as w:
        wide.reset_index().to_excel(w, sheet_name="counts", index=False)
        long.to_excel(w, sheet_name="counts_and_percent", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 100):
        T.log(wide.to_string())
    T.log(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
