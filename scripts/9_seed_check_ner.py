"""STEP 9 (robustness check) - Seed sensitivity of the final NER model.

Retrains the final NER model of a configuration on 100% of its silver data,
with the number of epochs selected by step 7 (Daro's protocol), for several
seeds. Only the seed changes. Seed 42 reproduces the step-7 model exactly.

Outputs: models/synthetic_seed_check/<configuration>/seed<N>/results.json
         (weights in .../model/, not versioned)
Runtime: about 5 min per model.

Usage (from the repository root, ner-env environment):
    python scripts/9_seed_check_ner.py                                   # default runs below
    python scripts/9_seed_check_ner.py --config sparcling_cas_tol_v3 --epochs 9
"""

import argparse
import gc
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _training as T  # noqa: E402

# Configuration -> final NER epochs selected by step 7.
DEFAULT_RUNS = {"sparcling_cas_tol": 10, "sparcling_cas_tol_v3": 9}
SEEDS = [42, 43, 44, 45, 46]
OUT = T.PROJECT_ROOT / "models" / "synthetic_seed_check"


def run(slug, epochs, seeds):
    family, config = T.CONFIGS[slug]
    docs = [d for d in T.read_jsonl(T.GRAPH_JSONL)
            if d["meta"]["family"] == family and d["meta"]["config"] == config]
    rows = T.BUILDERS["ner"](docs)
    for seed in seeds:
        out = OUT / slug / f"seed{seed}"
        if (out / "results.json").exists():
            continue
        trainer, tok, _ = T.train_model("ner", rows, None, out / "_tmp", epochs, seed)
        trainer.save_model(str(out / "model"))
        tok.save_pretrained(str(out / "model"))
        del trainer
        gc.collect()
        shutil.rmtree(out / "_tmp", ignore_errors=True)
        m = T.evaluate_on_real("ner", out / "model")
        T.write_json(out / "results.json", {"config": slug, "seed": seed, "epochs": epochs, "test_metrics": m})
        if m:
            T.log(f"[{slug}] seed {seed}: micro {m['strict_micro_f1']:.3f} "
                  f"TE {m['strict_TE_f1']:.3f}/{m['relaxed_TE_f1']:.3f} DESC {m['strict_DESC_f1']:.3f}")
        import torch
        torch.cuda.empty_cache()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", choices=list(T.CONFIGS))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    runs = {args.config: args.epochs} if args.config else DEFAULT_RUNS
    if args.config and not args.epochs:
        parser.error("--epochs is required with --config")
    T.init_tokenizers()
    for slug, epochs in runs.items():
        run(slug, epochs, [int(s) for s in args.seeds.split(",")])
    T.log("DONE")


if __name__ == "__main__":
    main()
