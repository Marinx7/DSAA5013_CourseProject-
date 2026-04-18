#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import os
import gc
import json
import math
import re
import time
import types
from typing import Any, Dict, List, Optional
import pandas as pd
import torch
from datasets import Features, Sequence, Value, load_dataset, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
)

# transformers>=5 的多种量化集成会调用 model.set_submodule(...)。
# 部分 trust_remote_code 模型类可能未实现该方法，这里做兼容补丁。
if not hasattr(torch.nn.Module, "set_submodule"):
    def _set_submodule(self: torch.nn.Module, target: str, module: torch.nn.Module) -> None:
        if not target:
            raise ValueError("target must be non-empty")
        if "." in target:
            parent_path, child_name = target.rsplit(".", 1)
            parent = self.get_submodule(parent_path)
        else:
            parent = self
            child_name = target
        setattr(parent, child_name, module)

    torch.nn.Module.set_submodule = _set_submodule  # type: ignore[attr-defined]

MODELS: List[str] = [
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-1.7B",
]
DATASETS: List[str] = ["go_emotions"]
LORA_RANKS: List[int] = [
    4,
    8,
    16,
]
LORA_ALPHA: int = 32
LORA_DROPOUT: float = 0.05
LORA_TARGET_MODULES: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]

LEARNING_RATE: float = 2e-4
NUM_TRAIN_EPOCHS: int = int(os.environ.get("COLAB_EPOCHS", "2"))
PER_DEVICE_TRAIN_BATCH_SIZE: int = int(os.environ.get("COLAB_TRAIN_BATCH", "32"))
PER_DEVICE_EVAL_BATCH_SIZE: int = int(os.environ.get("COLAB_EVAL_BATCH", "32"))
GRADIENT_ACCUMULATION_STEPS: int = int(os.environ.get("COLAB_GRAD_ACCUM", "2"))
MAX_SEQ_LEN: int = int(os.environ.get("COLAB_MAX_SEQ_LEN", "512"))

LOGGING_STEPS: int = 10
USE_FP16: bool = True
USE_SDPA: bool = os.environ.get("COLAB_USE_SDPA", "").strip().lower() in ("1", "true", "yes")

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DATASETS_CACHE_DIR = os.environ.get("HF_DATASETS_CACHE", os.path.join(_PROJECT_ROOT, ".hf_cache", "datasets"))
_LOCAL_GO_EMOTIONS_DIR = os.environ.get(
    "GO_EMOTIONS_DIR",
    os.path.join(_PROJECT_ROOT, "data", "go_emotions_single"),
)

# ====== 修复点1: 补充遗漏的字典和字符串定义 ======
EMOTION_LABELS = {
    0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
    5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
    10: "disapproval", 11: "disgust", 12: "embarrassment", 13: "excitement", 14: "fear",
    15: "gratitude", 16: "grief", 17: "joy", 18: "love", 19: "nervousness",
    20: "optimism", 21: "pride", 22: "realization", 23: "relief", 24: "remorse",
    25: "sadness", 26: "surprise", 27: "neutral"
}
ALL_EMOTIONS = ", ".join([f"{k}: {v}" for k, v in EMOTION_LABELS.items()])


PROMPT_GO = (
    "Classify the primary emotion of the following text as exactly one word.\n"
    "Choose one from: {all_emotions}\n"
    "Text: {text}\n"
    "Answer as below\n"
    "answer: <emotion>"
)
# ===============================================

PLAIN_TEXT_LABEL_FEATURES = Features({"text": Value("string"), "label": Value("int64")})
TOKENIZED_FEATURES = Features(
    {
        "input_ids": Sequence(Value("int64")),
        "attention_mask": Sequence(Value("int64")),
        "labels": Sequence(Value("int64")),
    }
)

def _safe_run_dir(model_id: str, dataset_name: str, r_value: int) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_id.replace("/", "_"))
    return os.path.abspath(os.path.join("checkpoints", f"{slug}_{dataset_name}_r{r_value}"))

def _keep_only_text_label(ds):
    drop = [c for c in ds.column_names if c not in ("text", "label")]
    if drop:
        ds = ds.remove_columns(drop)
    return ds

def _strip_classification_metadata(ds):
    return _keep_only_text_label(ds).cast(PLAIN_TEXT_LABEL_FEATURES)

def preprocess_go_emotions(examples, tokenizer):
    input_ids_batch = []
    attention_mask_batch = []
    labels_batch = []
    for text, label in zip(examples["text"], examples["label"]):
        # 1. 构造与测试完全一致的 Prompt
        prompt = PROMPT_GO.format(all_emotions=ALL_EMOTIONS, text=text)
        
        # 2. 构造严格符合预期的 Target 输出
        target = "\nanswer: " + EMOTION_LABELS[int(label)]
        
        # 3. 转换为 token
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        
        # 4. 拼接
        input_ids = (prompt_ids + target_ids + [tokenizer.eos_token_id])[:MAX_SEQ_LEN]
        labels = ([-100] * len(prompt_ids) + target_ids + [tokenizer.eos_token_id])[:MAX_SEQ_LEN]
        attention_mask = [1] * len(input_ids)
        
        input_ids_batch.append(input_ids)
        attention_mask_batch.append(attention_mask)
        labels_batch.append(labels)
        
    return {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch, "labels": labels_batch}

def load_train_eval_pairs(dataset_name: str, max_samples: int = 1000, test_size: float = 0.2, seed: int = 42):
    if dataset_name == "go_emotions":
        if os.path.isdir(_LOCAL_GO_EMOTIONS_DIR):
            ds = load_from_disk(_LOCAL_GO_EMOTIONS_DIR)
            return ds["train"], ds["test"]

        ds = load_dataset("google-research-datasets/go_emotions", cache_dir=_DATASETS_CACHE_DIR)
        single = ds["train"].filter(lambda x: len(x["labels"]) == 1)
        single = single.map(lambda x: {"text": x["text"], "label": x["labels"][0]}, remove_columns=single.column_names)
        sub = single.select(range(len(single)))
        sp = sub.train_test_split(test_size=test_size, seed=seed)
        return sp["train"], sp["test"]
    raise ValueError(f"未知数据集: {dataset_name}")

def get_lora_config(r_value: int) -> LoraConfig:
    return LoraConfig(
        r=r_value,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

# ====== 修复点2: 将 save_steps 作为参数动态传入 ======
def _build_training_args(output_dir: str, save_steps_value: int) -> TrainingArguments:
    kwargs: Dict[str, Any] = dict(
        output_dir=output_dir,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        logging_steps=LOGGING_STEPS,
        
        save_strategy="steps",
        save_steps=save_steps_value,  # 动态步数
        save_total_limit=6,           # 保留足够多的 Checkpoint
        
        report_to="none",
        load_best_model_at_end=False,
        fp16=USE_FP16,
        gradient_checkpointing=True,
    )
    try:
        return TrainingArguments(**kwargs, eval_strategy="steps", eval_steps=save_steps_value)
    except TypeError:
        return TrainingArguments(**kwargs, evaluation_strategy="steps", eval_steps=save_steps_value)

def _reset_vram_stats() -> None:
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()

def _peak_vram_mb() -> Optional[float]:
    if not torch.cuda.is_available(): return None
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)

def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

def train_once(model_id: str, dataset_name: str, r_value: int) -> Dict[str, Any]:
    output_dir = _safe_run_dir(model_id, dataset_name, r_value)
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds, eval_ds = load_train_eval_pairs(dataset_name)
    train_ds = _strip_classification_metadata(train_ds)
    eval_ds = _strip_classification_metadata(eval_ds)

    preprocess = lambda b: preprocess_go_emotions(b, tokenizer)
    tokenized_train = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    tokenized_eval =  eval_ds.map(preprocess, batched=True, remove_columns=eval_ds.column_names)
    
    # ====== 修复点3: 动态计算每多少步保存一次 ======
    # 计算当前设定下，跑完 1 个 Epoch 需要的步数
    total_train_samples = len(tokenized_train)
    steps_per_epoch = math.ceil(total_train_samples / (PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
    
    # 为了每个 Epoch 存 2 个，我们将 steps_per_epoch 除以 2
    save_steps_value = max(1, (steps_per_epoch + 1) // 2)
    print(f"📊 动态计算: 共 {total_train_samples} 条数据, 每轮需 {steps_per_epoch} 步.")
    print(f"📊 策略: 设置每 {save_steps_value} 步保存和验证一次 (达成每 Epoch 存 2 个 Checkpoint).")
    # ==============================================

    load_kw: Dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if USE_FP16:
        load_kw["torch_dtype"] = torch.float16
        
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    load_kw["quantization_config"] = bnb_config

    if USE_SDPA:
        load_kw["attn_implementation"] = "sdpa"
        
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    except TypeError:
        load_kw.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)

    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, get_lora_config(r_value))

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    trainer = Trainer(
        model=model,
        args=_build_training_args(output_dir, save_steps_value), # 传入动态步数
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, 
            model=model, 
            label_pad_token_id=-100,
            padding=True
        ),
    )

    _reset_vram_stats()
    t0 = time.perf_counter()
    trainer.train()
    train_time_sec = time.perf_counter() - t0
    peak_mb = _peak_vram_mb()
    metrics = trainer.evaluate()
    eval_loss = metrics.get("eval_loss")
    ppl = math.exp(eval_loss) if eval_loss is not None else None

    trainer.save_model(os.path.join(output_dir, "final_model"))
    tokenizer.save_pretrained(os.path.join(output_dir, "final_model"))
    
    row: Dict[str, Any] = {
        "model_id": model_id,
        "dataset": dataset_name,
        "lora_rank": r_value,
        "learning_rate": LEARNING_RATE,
        "num_train_epochs": NUM_TRAIN_EPOCHS,
        "fp16": USE_FP16,
        "train_time_sec": round(train_time_sec, 3),
        "peak_vram_mb": round(peak_mb, 3) if peak_mb is not None else None,
        "eval_loss": eval_loss,
        "eval_perplexity": ppl,
        "checkpoint_dir": output_dir,
    }
    row.update({k: v for k, v in metrics.items() if k != "eval_loss"})

    with open(os.path.join(output_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=2)

    del trainer
    del model
    _cleanup()
    return row


def _parse_csv_list(raw: str) -> List[str]:
    parts = [p.strip() for p in raw.split(",")]
    return [p for p in parts if p]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA training benchmark (GoEmotions)")
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma-separated model ids/paths. Empty uses built-in MODELS.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated dataset names. Empty uses built-in DATASETS.",
    )
    parser.add_argument(
        "--ranks",
        type=str,
        default="",
        help="Comma-separated LoRA ranks (ints). Empty uses built-in LORA_RANKS.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="benchmark_results_day2.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default="benchmark_results_qlora.json",
        help="Output JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models = _parse_csv_list(args.models) if args.models else MODELS
    datasets = _parse_csv_list(args.datasets) if args.datasets else DATASETS
    ranks = [int(x) for x in _parse_csv_list(args.ranks)] if args.ranks else LORA_RANKS

    results: List[Dict[str, Any]] = []
    for model_id in models:
        for dataset_name in datasets:
            for r in ranks:
                print(f"\n{'='*50}\n>>> Training {model_id} | {dataset_name} | r={r}\n{'='*50}")
                try:
                    results.append(train_once(model_id, dataset_name, r))
                except Exception as exc:
                    print(f"Error: {exc}")
                    results.append({"model_id": model_id, "dataset": dataset_name, "lora_rank": r, "error": str(exc)})
                    _cleanup()

    pd.DataFrame(results).to_csv(args.out_csv, index=False)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\nsaved: {args.out_csv}, {args.out_json}")

if __name__ == "__main__":
    main()
