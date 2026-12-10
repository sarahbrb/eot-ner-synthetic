"""STEP 10 (diagnostic, not a published variant) - Do the few sparcling_cas_tol
reports where "en fin de traitement" is fragmented in the body text explain
its low TE score?

Arms (same silver as step 7, same 10 NER epochs, seeds 42 / 43 / 44):
  test    : sparcling_cas_tol minus the reports where a body occurrence of
            "en fin de traitement" is annotated as fragments (14 reports)
  control : sparcling_cas_tol minus the same number of random reports
            without such fragments (random.Random(0))

Outputs: models/synthetic_diag_te/removed_docs.json (doc ids of both arms)
         models/synthetic_diag_te/<arm>/seed<N>/results.json
Runtime: about 30 min (6 models).

Usage (from the repository root, ner-env environment):
    python scripts/10_diag_te_fragments.py
"""

import gc
import random
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

SLUG, EPOCHS, SEEDS = "sparcling_cas_tol", 10, [42, 43, 44]
OUT = T.PROJECT_ROOT / "models" / "synthetic_diag_te"


def fragmented(doc):
    tes = [e for e in doc["entities"] if e["label"] == "expression_temporelle"]
    for m in re.finditer(r"\ben fin de traitement\b", doc["text"], re.I):
        b, e = m.start(), m.end()
        inside = [x for x in tes if x["begin"] < e and x["end"] > b]
        if inside and not any(x["begin"] <= b and x["end"] >= e for x in inside):
            return True
    return False


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T.init_tokenizers()
    family, config = T.CONFIGS[SLUG]
    docs = [d for d in T.read_jsonl(T.GRAPH_JSONL)
            if d["meta"]["family"] == family and d["meta"]["config"] == config]
    bad = {d["doc_id"] for d in docs if fragmented(d)}
    rng = random.Random(0)
    ctrl = set(rng.sample(sorted(d["doc_id"] for d in docs if d["doc_id"] not in bad), len(bad)))
    T.log(f"{len(docs)} docs; {len(bad)} with fragmented body 'en fin de traitement'")
    T.write_json(OUT / "removed_docs.json", {"test": sorted(bad), "control": sorted(ctrl)})
    for arm, removed in (("test", bad), ("control", ctrl)):
        rows = T.BUILDERS["ner"]([d for d in docs if d["doc_id"] not in removed])
        for seed in SEEDS:
            out = OUT / arm / f"seed{seed}"
            if (out / "results.json").exists():
                continue
            trainer, tok, _ = T.train_model("ner", rows, None, out / "_tmp", EPOCHS, seed)
            trainer.save_model(str(out / "model"))
            tok.save_pretrained(str(out / "model"))
            del trainer
            gc.collect()
            shutil.rmtree(out / "_tmp", ignore_errors=True)
            m = T.evaluate_on_real("ner", out / "model")
            T.write_json(out / "results.json", {"arm": arm, "seed": seed, "n_removed": len(removed),
                                                "test_metrics": m})
            if m:
                T.log(f"[{arm}] seed {seed}: micro {m['strict_micro_f1']:.3f} "
                      f"TE {m['strict_TE_f1']:.3f}/{m['relaxed_TE_f1']:.3f} DESC {m['strict_DESC_f1']:.3f}")
            import torch
            torch.cuda.empty_cache()
    T.log("DONE")


if __name__ == "__main__":
    main()
