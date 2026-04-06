"""Data loading, formatting, and sampling utilities for the Pythia scaling study."""

import logging
import re

from datasets import load_dataset, Dataset

log = logging.getLogger(__name__)

VALID_DATASETS = [
    "gsm8k-train",
    "gsm8k-test",
    "gsm-symbolic-test",
]


def format_gsm_question(ex: dict, is_eval: bool = False) -> dict:
    """Format a GSM8K example for supervised fine-tuning or evaluation.

    In eval mode the original answer string is preserved alongside the prompt
    so that run_evaluation can extract the ground truth from example["answer"].
    """
    if is_eval:
        return {
            "text": f"Question: {ex['question'].strip()}\nAnswer: ",
            "answer": ex["answer"],
        }
    else:
        return {"text": f"Question: {ex['question'].strip()}\nAnswer: {ex['answer'].strip()}"}


def load_formatted_data(name: str, is_eval: bool = False) -> Dataset:
    if name not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {VALID_DATASETS}")
    if name == "gsm8k-train":
        raw = load_dataset("gsm8k", "main", split="train")
        formatted = raw.map(lambda x: format_gsm_question(x, is_eval), remove_columns=raw.column_names)
    elif name == "gsm8k-test":
        raw = load_dataset("gsm8k", "main", split="test")
        formatted = raw.map(lambda x: format_gsm_question(x, is_eval), remove_columns=raw.column_names)
    elif name == "gsm-symbolic-test":
        raw = load_dataset("apple/GSM-Symbolic", "main", split="test")
        formatted = raw.map(lambda x: format_gsm_question(x, is_eval), remove_columns=raw.column_names)
    else:
        raise ValueError(f"Dataset '{name}' is valid, but not implemented yet.")
    return formatted


def extract_final_answer_gsm(model_resp: str) -> float:
    """Extract the last number from a model response as the predicted answer."""
    model_resp = model_resp.replace(",", "")
    extracted_num = re.findall(r"-?\d+\.?\d*", model_resp)[-1]
    return float(extracted_num)


def extract_final_answer(model_resp: str, dataset: str) -> float:
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {VALID_DATASETS}")
    if dataset in ("gsm8k-train", "gsm8k-test", "gsm-symbolic-test"):
        return extract_final_answer_gsm(model_resp)
    raise ValueError(f"Dataset '{dataset}' is valid, but not implemented yet.")


def extract_ground_truth_gsm(answer_str: str) -> float:
    """Extract the numeric ground truth from a GSM8K / GSM-Symbolic answer."""
    answer_str = answer_str.replace(",", "")
    if "####" in answer_str:
        after_hash = answer_str.split("####")[-1].strip()
        nums = re.findall(r"-?\d+\.?\d*", after_hash)
    else:
        nums = re.findall(r"-?\d+\.?\d*", answer_str)
    if not nums:
        raise ValueError(f"No number found in: {answer_str!r}")
    return float(nums[0])


def extract_ground_truth(answer_str: str, dataset: str) -> float:
    if dataset not in VALID_DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {VALID_DATASETS}")
    if dataset in ("gsm8k-train", "gsm8k-test", "gsm-symbolic-test"):
        return extract_ground_truth_gsm(answer_str)
    raise ValueError(f"Dataset '{dataset}' is valid, but not implemented yet.")
