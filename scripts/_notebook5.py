"""Shared module (not meant to be run directly).

Loads the code of Daro's notebook 5
(``notebooks/5.inference_pdf_docx_reports_to_toxicity_events.ipynb``, named
``5.inference_toxicity_event_extraction_portable.ipynb`` in Daro's folder at
the clinic) without copying it, so the scripts behave exactly the same:

- ``ToxicityEventExtractor``: the three models (NER, assertion, relation),
  sentence splitting and tokenisation (``split_sentences_with_offsets``,
  ``tokenize_with_offsets``), focus-section extraction (``extract_focus``);
- ``valid_tox`` / ``invalid_tox``: the lists curated by the annotators;
- the filters and post-processing of cell 7 (OMS normalisation, first-25-token
  rule, location merging, tox-tox de-duplication).

Used by:
    1_annotate_synthetic_reports.py   (the whole inference pipeline)
    2_reconstruct_real_ner_test.py    (tokenisation)
    _training.py                      (sentence splitting + tokenisation)
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "5.inference_pdf_docx_reports_to_toxicity_events.ipynb"

# Part of notebook cell 7 holding the filter / post-processing definitions:
# everything between these two markers (the Tkinter selection before and the
# PDF/DOCX loop after are skipped).
CELL7_START = "def normalize_toxicity(text):"
CELL7_END = 'print(f"Found {len(document_paths)} reports.")'


def load_notebook_namespace() -> dict:
    """Execute the relevant cells of notebook 5 and return their namespace."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    model_cell = next(c for c in code_cells if "class ToxicityEventExtractor" in c)
    lists_cell = next(c for c in code_cells if "valid_tox = [" in c)
    loop_cell = next(c for c in code_cells if CELL7_START in c)

    start = loop_cell.index(CELL7_START)
    end = loop_cell.index(CELL7_END)
    filters_code = loop_cell[start:end]

    namespace = {"__name__": "notebook5"}
    exec(compile(model_cell, "notebook5_models", "exec"), namespace)
    exec(compile(lists_cell, "notebook5_tox_lists", "exec"), namespace)
    exec(
        compile(
            "import json, logging, re, unicodedata\n"
            "FIRST_TOXICITY_TOKEN_LIMIT = 25\n" + filters_code,
            "notebook5_filters",
            "exec",
        ),
        namespace,
    )
    return namespace
