"""Module partagé (ne se lance pas directement).

Charge le code du notebook 5 de Daro
(``notebooks/5.inference_pdf_docx_reports_to_toxicity_events.ipynb``, appelé
``5.inference_toxicity_event_extraction_portable.ipynb`` dans le dossier de
Daro à la clinique) sans le recopier, pour que les scripts utilisent exactement le même comportement :

- ``ToxicityEventExtractor`` : les trois modèles (NER, assertion, relations),
  le découpage en phrases et la tokenisation (``split_sentences_with_offsets``,
  ``tokenize_with_offsets``), l'extraction de la section ciblée (``extract_focus``) ;
- ``valid_tox`` / ``invalid_tox`` : les listes établies par les annotateurs ;
- les filtres et post-traitements de la cellule 7 (normalisation OMS, règle
  des 25 premiers tokens, fusion des localisations, dédoublonnage tox-tox).

Utilisé par :
    1_annotate_synthetic_reports.py   (tout le pipeline d'inférence)
    2_reconstruct_real_ner_test.py    (tokenisation)
    _training.py                      (découpage en phrases + tokenisation)
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "5.inference_pdf_docx_reports_to_toxicity_events.ipynb"

# Partie de la cellule 7 qui contient les filtres / post-traitements : tout ce
# qui se trouve entre ces deux marqueurs (la sélection Tkinter avant et la
# boucle sur les PDF/DOCX après sont ignorées).
CELL7_START = "def normalize_toxicity(text):"
CELL7_END = 'print(f"Found {len(document_paths)} reports.")'


def load_notebook_namespace() -> dict:
    """Exécute les cellules utiles du notebook 5 et renvoie leur espace de noms."""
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
