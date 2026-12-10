"""STEP 5 - Build the results summary table.

Collects every models/synthetic/*/<task>/results.json (Daro's reference + all
synthetic configurations) into a single Excel file. Recomputes nothing and needs
neither a GPU nor the real data: it can be run at any time, even during a
training run.

Output: models/synthetic/results_real_test.xlsx
  - summary          : strict / relaxed F1 per entity type, micro / macro,
                       assertion macro, relation macro (one column pair per
                       configuration)
  - entities_detail  : precision, recall, F1 (seqeval, strict, relaxed) and
                       support per configuration and entity type
  - assertion_detail : precision, recall, F1 and support per class (negated / affirmed)
  - relations_detail : precision, recall, F1 and support per relation, plus the
                       macro over 6 types and over 4 types (without tox-tox and grade-loc)

Close the file in Excel before running the script, otherwise writing fails.

Usage (from the repository root, ner-env environment):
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
