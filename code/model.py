"""Model loading and training-setup utilities for the Pythia scaling study."""

import json
import logging
import torch
from dataclasses import dataclass, asdict
from pathlib import Path
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM
from peft import (
    PeftModel,
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

log = logging.getLogger(__name__)

SEED = 42

@dataclass
class ModelSpec:
    name: str
    short: str
    params_b: float
    grad_ckpt: bool
    bs: int
    ga: int
    gpu: str
    finetune_time: str
    eval_time: str
    lora: bool = True
    fourbit: bool = True

VALID_MODELS = [
    "pythia-70m",
    "pythia-160m",
    "pythia-410m",
    "pythia-1b",
    "pythia-2.8b",
    "pythia-6.9b",
    "pythia-12b",
]

MODEL_SPECS = {
    "pythia-70m": ModelSpec(
        name="EleutherAI/pythia-70m",
        short="pythia-70m",
        params_b=0.07,
        grad_ckpt=False,
        bs=16,
        ga=1,
        gpu="a10g",
        finetune_time="04:00:00",
        eval_time="02:00:00",
    ),
    "pythia-160m": ModelSpec(
        name="EleutherAI/pythia-160m",
        short="pythia-160m",
        params_b=0.16,
        grad_ckpt=False,
        bs=16,
        ga=1,
        gpu="a10g",
        finetune_time="04:00:00",
        eval_time="02:00:00",
    ),
    "pythia-410m": ModelSpec(
        name="EleutherAI/pythia-410m",
        short="pythia-410m",
        params_b=0.41,
        grad_ckpt=False,
        bs=8,
        ga=2,
        gpu="a10g",
        finetune_time="06:00:00",
        eval_time="02:00:00",
    ),
    "pythia-1b": ModelSpec(
        name="EleutherAI/pythia-1b",
        short="pythia-1b",
        params_b=1.0,
        grad_ckpt=False,
        bs=4,
        ga=4,
        gpu="a10g",
        finetune_time="08:00:00",
        eval_time="04:00:00",
    ),
    "pythia-2.8b": ModelSpec(
        name="EleutherAI/pythia-2.8b",
        short="pythia-2.8b",
        params_b=2.8,
        grad_ckpt=False,
        bs=4,
        ga=4,
        gpu="a10g",
        finetune_time="12:00:00",
        eval_time="04:00:00",
    ),
    "pythia-6.9b": ModelSpec(
        name="EleutherAI/pythia-6.9b",
        short="pythia-6.9b",
        params_b=6.9,
        grad_ckpt=True,
        bs=2,
        ga=8,
        gpu="a100",
        finetune_time="24:00:00",
        eval_time="08:00:00",
    ),
    "pythia-12b": ModelSpec(
        name="EleutherAI/pythia-12b",
        short="pythia-12b",
        params_b=12.0,
        grad_ckpt=True,
        bs=1,
        ga=16,
        gpu="h100",
        finetune_time="48:00:00",
        eval_time="12:00:00",
    ),
}

# Write specs to JSON so run_experiment.sh can read GPU/time limits without
# duplicating them. Re-generated every time this module is imported.
_SPECS_JSON = Path(__file__).parent / "models.json"
_SPECS_JSON.write_text(
    json.dumps({k: asdict(v) for k, v in MODEL_SPECS.items()}, indent=2)
)

def load_base_model(model_name: str, fourbit: bool = False):
    if fourbit:
        bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        )
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
    else:
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    return tokenizer


def apply_lora(model, grad_ckpt: bool):
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules="all-linear",
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_ckpt)
    model = get_peft_model(model, lora)
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    log.info("Trainable: %s / %s (%.2f%%)", f"{tr:,}", f"{tot:,}", 100 * tr / tot)
    return model


def load_model_tokenizer(
    model_name: str,
    finetuned: bool = False,
    adapter_repo: str = None,
):
    if model_name not in VALID_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {VALID_MODELS}")
    spec = MODEL_SPECS[model_name]
    model = load_base_model(spec.name, spec.fourbit)
    tokenizer = load_tokenizer(spec.name)
    if finetuned:
        if adapter_repo is None:
            raise ValueError("adapter_repo is required when finetuned=True")
        model = PeftModel.from_pretrained(model, adapter_repo)

    if not finetuned and spec.lora:
        model = apply_lora(model, spec.grad_ckpt)

    return model, tokenizer


def build_trainer(model, tokenizer, train_dataset, spec: ModelSpec, run_dir: str):
    """Build an SFTTrainer (TRL). Raises ImportError if trl is not installed."""
    from trl import SFTConfig, SFTTrainer

    cfg = SFTConfig(
        output_dir=run_dir,
        max_length=512,
        num_train_epochs=3,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=spec.bs,
        gradient_accumulation_steps=spec.ga,
        gradient_checkpointing=spec.grad_ckpt,
        bf16=True,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=SEED,
        optim="paged_adamw_8bit",
    )
    return SFTTrainer(
        model=model,
        args=cfg,
        processing_class=tokenizer,
        train_dataset=train_dataset,
    )
