#!/usr/bin/env python3
"""
train.py — Finetune a single Pythia model on a dataset.

Usage:
    python train.py --model pythia-70m --dataset gsm8k-train

    # Upload adapter to your HuggingFace Hub repo after training:
    python train.py --model pythia-70m --dataset gsm8k-train --hub-repo your-username/adapters
"""

import argparse
import gc
import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path

import data as D
import model as M

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

VOL = "./models"
SEED = 42
HUB_REPO = None       # Upload is opt-in: pass --hub-repo <owner/repo> to enable.
PRIVATE_REPO = True


def main(model: str, dataset: str, output_dir: str = None, hub_repo: str = HUB_REPO, no_upload: bool = False):
    from transformers import set_seed

    set_seed(SEED)

    spec = M.MODEL_SPECS[model]

    # -- Local and remote path handling ────────────────────────────────────────
    run_dir = output_dir or str(Path(VOL) / f"{spec.short}-{dataset}")
    Path(run_dir).mkdir(parents=True, exist_ok=True)

    if no_upload:
        hub_repo = None
    if hub_repo:
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            from huggingface_hub import login
            login(token=hf_token)

    # ── Existence check ───────────────────────────────────────────────────────
    # PEFT saves adapter_config.json at the top of run_dir when save_pretrained is called.
    if (Path(run_dir) / "adapter_config.json").exists():
        log.info("Adapter already exists locally at %s — skipping.", run_dir)
        return None

    if hub_repo:
        from huggingface_hub import repo_exists, snapshot_download

        rid = f"{hub_repo}-{spec.short.lower()}-{dataset}"
        if repo_exists(rid, repo_type="model"):
            log.info("Adapter found on Hub (%s), downloading to %s…", rid, run_dir)
            snapshot_download(repo_id=rid, local_dir=run_dir)
            log.info("Downloaded → %s", run_dir)
            return None

    # ── Fine-tuning ───────────────────────────────────────────────────────────

    log.info("=" * 60)
    log.info("Model:   %s", spec.name)
    log.info("Dataset: %s", dataset)
    log.info("Output:  %s", run_dir)
    log.info("=" * 60)

    log.info("Loading dataset…")
    train_data = D.load_formatted_data(dataset)
    log.info("%d examples loaded.", len(train_data))

    log.info("Loading model…")
    mdl, tokenizer = M.load_model_tokenizer(model, finetuned=False)
    trainer = M.build_trainer(mdl, tokenizer, train_data, spec, run_dir)

    log.info("Training…")
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0
    log.info("Training done in %.1f min", elapsed / 60)

    # ── Saving adapter and results ────────────────────────────────────────────

    mdl.save_pretrained(run_dir)
    tokenizer.save_pretrained(run_dir)
    log.info("Adapter saved → %s", run_dir)

    if hub_repo:
        from huggingface_hub import create_repo

        rid = f"{hub_repo}-{spec.short.lower()}-{dataset}"
        try:
            create_repo(rid, repo_type="model", private=PRIVATE_REPO, exist_ok=True)
            mdl.push_to_hub(rid, private=PRIVATE_REPO, commit_message=f"QLoRA adapter for {spec.name}")
            tokenizer.push_to_hub(rid, private=PRIVATE_REPO)
            log.info("Uploaded → https://huggingface.co/%s", rid)
        except Exception as e:
            log.warning("Hub upload failed: %s", e)

    result = dict(
        model=spec.name,
        short_name=spec.short,
        params_b=spec.params_b,
        dataset=dataset,
        train_min=round(elapsed / 60, 1),
    )
    result_path = Path(run_dir) / "train_result.json"
    result_path.write_text(json.dumps(result, indent=2))
    log.info("Result saved → %s", result_path)

    del mdl, trainer
    gc.collect()
    import torch
    torch.cuda.empty_cache()

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finetune a Pythia model on a dataset.")
    parser.add_argument("--model", required=True, choices=M.VALID_MODELS)
    parser.add_argument("--dataset", required=True, choices=D.VALID_DATASETS)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--hub-repo", default=HUB_REPO,
                        help="HuggingFace repo prefix to upload the adapter (e.g. your-username/adapters)")
    parser.add_argument("--no-upload", action="store_true",
                        help="Skip Hub upload even if --hub-repo is set")
    args = parser.parse_args()

    main(
        model=args.model,
        dataset=args.dataset,
        output_dir=args.output_dir,
        hub_repo=args.hub_repo,
        no_upload=args.no_upload,
    )
