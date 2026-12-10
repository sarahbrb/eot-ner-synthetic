"""STEP 11 - Results table of the additional experiments (steps 7 to 10).

Reads the results.json files of steps 3 and 7 to 10 and writes
models/results_additional_experiments.xlsx. Recomputes nothing, needs neither
a GPU nor the real data.

Sheets:
  daro_protocol      : Daro's models vs the configurations trained with
                       Daro's 5-fold protocol (step 7) and the TE-repair
                       variant (step 8); F1 per entity type, assertion,
                       relation; final epochs and fold best epochs
  daro_protocol_rel  : precision / recall / F1 per relation type
  seed_check         : NER F1 per seed (step 9), with mean and std
  te_ablation        : NER F1 of the TE diagnostic arms (step 10)

Usage (from the repository root):
    python scripts/11_build_additional_tables.py
"""

import json
import statistics
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

M = T.PROJECT_ROOT / "models"
OUT = M / "results_additional_experiments.xlsx"
NER_KEYS = [("TOX", "strict_TOX_f1"), ("GRADE", "strict_GRADE_f1"), ("LOC", "strict_LOC_f1"),
            ("DESC", "strict_DESC_f1"), ("DESC relaxed", "relaxed_DESC_f1"), ("TE", "strict_TE_f1"),
            ("TE relaxed", "relaxed_TE_f1"), ("micro", "strict_micro_f1"), ("macro", "strict_macro_f1")]
REL = T.REL_LABELS[1:]
MACRO4 = REL[:4]


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def daro_protocol_runs():
    runs = [("Real (Daro)", M / "synthetic" / "reference_real")]
    for root, suffix in (("synthetic_cv5", ""), ("synthetic_cv5_te_repair", " + TE repair")):
        for d in sorted((M / root).glob("*")) if (M / root).exists() else []:
            if d.is_dir() and not d.name.startswith("_"):
                runs.append((d.name + suffix, d))
    return runs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows, rel_rows = [], []
    for name, d in daro_protocol_runs():
        res = {t: load(d / t / "results.json") for t in T.TASKS}
        if not all(r and r.get("test_metrics") for r in res.values()):
            continue
        ner, asr, rel = (res[t]["test_metrics"] for t in T.TASKS)
        row = {"training data": name}
        row.update({k: ner[v] for k, v in NER_KEYS})
        row["assertion macro"] = asr["macro_f1"]
        row.update({r: rel[f"{r}_f1"] for r in REL})
        row["relations macro (6)"] = rel["positive_macro_f1"]
        row["relations macro (4)"] = statistics.mean(rel[f"{r}_f1"] for r in MACRO4)
        for t in T.TASKS:
            if "final_epochs" in res[t]:
                row[f"{t} epochs"] = res[t]["final_epochs"]
                row[f"{t} fold best epochs"] = str([f["best_epoch"] for f in res[t]["folds"]])
        rows.append(row)
        for r in REL + ["NONE"]:
            rel_rows.append({"training data": name, "relation": r, "support": rel[f"{r}_support"],
                             "precision": rel[f"{r}_precision"], "recall": rel[f"{r}_recall"],
                             "f1": rel[f"{r}_f1"]})

    seed_rows = []
    for d in sorted((M / "synthetic_seed_check").glob("*")) if (M / "synthetic_seed_check").exists() else []:
        vals = [load(p) for p in sorted(d.glob("seed*/results.json"))]
        vals = [v for v in vals if v and v["test_metrics"]]
        for v in vals:
            seed_rows.append({"config": d.name, "seed": v["seed"], "epochs": v["epochs"],
                              **{k: v["test_metrics"][key] for k, key in NER_KEYS}})
        if len(vals) > 1:
            for stat, fn in (("mean", statistics.mean), ("std", statistics.stdev)):
                seed_rows.append({"config": d.name, "seed": stat,
                                  **{k: fn(v["test_metrics"][key] for v in vals) for k, key in NER_KEYS}})

    abl_rows = []
    diag = M / "synthetic_diag_te"
    for arm in ("test", "control"):
        vals = [load(p) for p in sorted((diag / arm).glob("seed*/results.json"))]
        vals = [v for v in vals if v and v["test_metrics"]]
        for v in vals:
            abl_rows.append({"arm": arm, "seed": v["seed"], "reports removed": v["n_removed"],
                             **{k: v["test_metrics"][key] for k, key in NER_KEYS}})
        if len(vals) > 1:
            for stat, fn in (("mean", statistics.mean), ("std", statistics.stdev)):
                abl_rows.append({"arm": arm, "seed": stat,
                                 **{k: fn(v["test_metrics"][key] for v in vals) for k, key in NER_KEYS}})

    with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
        for sheet, data in (("daro_protocol", rows), ("daro_protocol_rel", rel_rows),
                            ("seed_check", seed_rows), ("te_ablation", abl_rows)):
            if data:
                pd.DataFrame(data).round(3).to_excel(writer, sheet_name=sheet, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        T.log(pd.DataFrame(rows).round(3).to_string())
    T.log(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
