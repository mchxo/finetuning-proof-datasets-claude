#!/usr/bin/env python3
"""
eval.py — Evaluate a Pythia model on a dataset.

Usage:
    # Base model
    python eval.py --model pythia-1b --eval-dataset gsm8k-test

    # Finetuned model
    python eval.py --model pythia-1b --eval-dataset gsm8k-test --finetuned --train-dataset gsm8k-train

    # Random subset (same subset across all models for the same seed+dataset)
    python eval.py --model pythia-1b --eval-dataset gsm8k-test --subset 200 --seed 42
"""

import argparse
import gc
import json
import logging
import os
import random
from pathlib import Path

import data as D
import model as M

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

RESULTS_DIR = "./results"
MODELS_DIR = "./models"
HUB_REPO = None
MAX_NEW_TOKENS = 128


def run_evaluation(model, tokenizer, dataset, ds_name: str) -> dict:
    import torch

    correct = 0
    total = 0

    for i, example in enumerate(dataset):
        try:
            gt = D.extract_ground_truth(example["answer"], ds_name)
        except Exception:
            continue

        prompt = example["text"]
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)

        pred = D.extract_final_answer(response, ds_name)
        if pred == gt:
            correct += 1

        total += 1

        if (i + 1) % 50 == 0:
            pct = 100.0 * correct / total if total else 0.0
            log.info(
                "[%4d/%d]  acc: %d/%d (%.1f%%)",
                i + 1,
                len(dataset),
                correct,
                total,
                pct,
            )

    acc = correct / total if total > 0 else 0.0
    log.info("→ %s: %d/%d (%.1f%%)", ds_name, correct, total, 100.0 * acc)
    return {"correct": correct, "total": total, "accuracy": acc}


def main(
    model: str,
    eval_dataset: str,
    finetuned: bool = False,
    train_dataset: str = None,
    adapter_dir: str = None,
    subset: int = None,
    seed: int = 42,
    output_dir: str = None,
    hub_repo: str = HUB_REPO,
):
    spec = M.MODEL_SPECS[model]

    # ── Output path ───────────────────────────────────────────────────────────
    results_dir = output_dir or RESULTS_DIR
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    if finetuned:
        result_filename = f"{spec.short}-ft-{train_dataset}-eval-{eval_dataset}.json"
    else:
        result_filename = f"{spec.short}-base-eval-{eval_dataset}.json"
    result_path = Path(results_dir) / result_filename

    if result_path.exists():
        log.info("Results already exist at %s — skipping.", result_path)
        return json.loads(result_path.read_text())

    # ── HF login ──────────────────────────────────────────────────────────────
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        from huggingface_hub import login

        login(token=hf_token)

    log.info("=" * 60)
    log.info("Model:    %s", spec.name)
    if finetuned:
        log.info("Adapter:  finetuned on %s", train_dataset)
    else:
        log.info("Mode:     base (no finetuning)")
    log.info("Eval on:  %s", eval_dataset)
    log.info("=" * 60)

    # ── Load model ────────────────────────────────────────────────────────────
    if finetuned:
        if adapter_dir:
            adapter_path = adapter_dir
        else:
            local_path = Path(MODELS_DIR) / f"{spec.short}-{train_dataset}"
            if local_path.exists():
                adapter_path = str(local_path)
            elif hub_repo:
                adapter_path = f"{hub_repo}-{spec.short.lower()}-{train_dataset}"
            else:
                raise FileNotFoundError(
                    f"No adapter found at {local_path} and no hub_repo set."
                )
        log.info("Loading finetuned model from %s…", adapter_path)
        mdl, tokenizer = M.load_model_tokenizer(
            model, finetuned=True, adapter_repo=adapter_path
        )
    else:
        log.info("Loading base model…")
        mdl, tokenizer = M.load_model_tokenizer(model, finetuned=False)

    mdl.eval()

    # ── Load eval dataset ─────────────────────────────────────────────────────
    log.info("Loading %s…", eval_dataset)
    formatted_data = D.load_formatted_data(eval_dataset, is_eval=True)

    if subset is not None:
        # Seed depends only on dataset + seed, NOT the model, so all models
        # evaluated with the same dataset+seed get the exact same subset.
        rng = random.Random(f"{eval_dataset}-{seed}")
        indices = sorted(
            rng.sample(range(len(formatted_data)), min(subset, len(formatted_data)))
        )
        formatted_data = formatted_data.select(indices)
        log.info("Using subset of %d examples (seed=%d).", len(formatted_data), seed)
    else:
        log.info("Using full dataset (%d examples).", len(formatted_data))

    # ── Evaluate ──────────────────────────────────────────────────────────────
    metrics = run_evaluation(mdl, tokenizer, formatted_data, eval_dataset)

    # ── Save ──────────────────────────────────────────────────────────────────
    result = dict(
        model=spec.name,
        short_name=spec.short,
        params_b=spec.params_b,
        finetuned=finetuned,
        train_dataset=train_dataset if finetuned else None,
        eval_dataset=eval_dataset,
        subset=subset,
        seed=seed,
        **metrics,
    )
    result_path.write_text(json.dumps(result, indent=2))
    log.info("Results saved → %s", result_path)

    del mdl
    gc.collect()
    import torch

    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a Pythia model on a dataset."
    )
    parser.add_argument("--model", required=True, choices=M.VALID_MODELS)
    parser.add_argument("--eval-dataset", required=True, choices=D.VALID_DATASETS)
    parser.add_argument(
        "--finetuned",
        action="store_true",
        help="Evaluate the finetuned adapter instead of the base model",
    )
    parser.add_argument(
        "--train-dataset",
        default=None,
        choices=D.VALID_DATASETS,
        help="Dataset the model was finetuned on (required if --finetuned)",
    )
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Explicit path to adapter directory (overrides default)",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Evaluate on a random subset of this many examples",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for subset sampling (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=f"Directory for result JSON (default: {RESULTS_DIR})",
    )
    parser.add_argument(
        "--hub-repo",
        default=HUB_REPO,
        help="HuggingFace repo prefix for adapter lookup",
    )
    args = parser.parse_args()

    if args.finetuned and args.train_dataset is None:
        parser.error("--train-dataset is required when --finetuned is set")

    main(
        model=args.model,
        eval_dataset=args.eval_dataset,
        finetuned=args.finetuned,
        train_dataset=args.train_dataset,
        adapter_dir=args.adapter_dir,
        subset=args.subset,
        seed=args.seed,
        output_dir=args.output_dir,
        hub_repo=args.hub_repo,
    )
