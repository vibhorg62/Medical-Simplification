"""
MedSimplify — Fine-Tuning BART-Base on Med-EASi Dataset
Research Script for Medical Text Simplification using BART-base.

Usage:
    python train.py --epochs 3 --batch_size 2 --gradient_accumulation_steps 4 --lr 2e-5
    python train.py --smoke_test  # Quick verification run
"""

import os
import sys
import time
import json
import argparse
import logging
from typing import Dict, Any, List, Set, Tuple
import torch
from datasets import load_dataset, Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("medsimplify.train")


def preprocess_data(raw_datasets: DatasetDict) -> Tuple[DatasetDict, Dict[str, Any]]:
    """
    Cleans and inspects the Med-EASi dataset according to protocol:
    1. Filter rows with missing or empty Expert or Simple text.
    2. Strip unnecessary leading and trailing whitespace.
    3. Remove exact duplicate Expert-Simple pairs within each split.
    4. Inspect and report overlap across official splits without modifying test split.
    5. Record example counts before and after preprocessing.
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING MED-EASI DATASET")
    logger.info("=" * 60)

    cleaned_dict = {}
    stats: Dict[str, Any] = {"splits": {}, "cross_split_overlap": {}}

    for split_name in ["train", "validation", "test"]:
        split_data = raw_datasets[split_name]
        raw_count = len(split_data)
        seen_pairs: Set[Tuple[str, str]] = set()
        cleaned_rows: List[Dict[str, str]] = []

        empty_or_missing = 0
        duplicate_pairs = 0

        for row in split_data:
            expert = row.get("Expert")
            simple = row.get("Simple")

            if expert is None or simple is None:
                empty_or_missing += 1
                continue

            e_str = str(expert).strip()
            s_str = str(simple).strip()

            if not e_str or not s_str:
                empty_or_missing += 1
                continue

            pair = (e_str, s_str)
            if pair in seen_pairs:
                duplicate_pairs += 1
                continue

            seen_pairs.add(pair)
            cleaned_rows.append({"Expert": e_str, "Simple": s_str})

        cleaned_dict[split_name] = Dataset.from_list(cleaned_rows)
        clean_count = len(cleaned_rows)

        stats["splits"][split_name] = {
            "raw_count": raw_count,
            "cleaned_count": clean_count,
            "empty_or_missing_removed": empty_or_missing,
            "within_split_duplicates_removed": duplicate_pairs
        }
        logger.info(
            f"Split '{split_name}': Raw={raw_count} -> Cleaned={clean_count} "
            f"(Dropped: {empty_or_missing} empty, {duplicate_pairs} duplicate pairs)"
        )

    # Inspect cross-split overlap (Do NOT modify test split)
    train_exp = set(cleaned_dict["train"]["Expert"])
    val_exp = set(cleaned_dict["validation"]["Expert"])
    test_exp = set(cleaned_dict["test"]["Expert"])

    train_pairs = set((r["Expert"], r["Simple"]) for r in cleaned_dict["train"])
    val_pairs = set((r["Expert"], r["Simple"]) for r in cleaned_dict["validation"])
    test_pairs = set((r["Expert"], r["Simple"]) for r in cleaned_dict["test"])

    stats["cross_split_overlap"] = {
        "train_val_expert_overlap": len(train_exp.intersection(val_exp)),
        "train_test_expert_overlap": len(train_exp.intersection(test_exp)),
        "val_test_expert_overlap": len(val_exp.intersection(test_exp)),
        "train_val_pair_overlap": len(train_pairs.intersection(val_pairs)),
        "train_test_pair_overlap": len(train_pairs.intersection(test_pairs)),
        "val_test_pair_overlap": len(val_pairs.intersection(test_pairs))
    }

    logger.info("Cross-Split Overlap Analysis (official splits preserved):")
    logger.info(f" - Train/Val Expert overlap: {stats['cross_split_overlap']['train_val_expert_overlap']}")
    logger.info(f" - Train/Test Expert overlap: {stats['cross_split_overlap']['train_test_expert_overlap']}")
    logger.info(f" - Val/Test Expert overlap: {stats['cross_split_overlap']['val_test_expert_overlap']}")
    logger.info(f" - Train/Val Pair overlap: {stats['cross_split_overlap']['train_val_pair_overlap']}")
    logger.info(f" - Train/Test Pair overlap: {stats['cross_split_overlap']['train_test_pair_overlap']}")
    logger.info(f" - Val/Test Pair overlap: {stats['cross_split_overlap']['val_test_pair_overlap']}")

    return DatasetDict(cleaned_dict), stats


def train(
    model_name_or_path: str = "facebook/bart-base",
    output_dir: str = "./models/bart-base-medeasi-finetuned",
    epochs: int = 3,
    lr: float = 2e-5,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    weight_decay: float = 0.01,
    max_source_length: int = 256,
    max_target_length: int = 128,
    seed: int = 42,
    smoke_test: bool = False,
    max_train_samples: int = None,
    max_val_samples: int = None
) -> Dict[str, Any]:
    start_time = time.time()
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("=" * 60)
    logger.info(f"MedSimplify: Fine-Tuning BART-Base on Med-EASi")
    logger.info(f"Device: {device} (CUDA Available: {torch.cuda.is_available()})")
    logger.info(f"Base Model: {model_name_or_path}")
    logger.info(f"Target Output Directory: {output_dir}")
    logger.info("=" * 60)

    # 1. Load Dataset
    logger.info("Loading 'cbasu/Med-EASi' dataset from Hugging Face Hub...")
    raw_datasets = load_dataset("cbasu/Med-EASi")

    # 2. Preprocess Dataset
    cleaned_datasets, prep_stats = preprocess_data(raw_datasets)

    train_data = cleaned_datasets["train"]
    val_data = cleaned_datasets["validation"]

    if smoke_test:
        logger.info("Running SMOKE TEST: Truncating train to 8 samples, val to 4 samples, 1 epoch.")
        train_data = train_data.select(range(min(8, len(train_data))))
        val_data = val_data.select(range(min(4, len(val_data))))
        epochs = 1
    else:
        if max_train_samples is not None and max_train_samples > 0:
            train_data = train_data.select(range(min(max_train_samples, len(train_data))))
            logger.info(f"Limited training samples to: {len(train_data)}")
        if max_val_samples is not None and max_val_samples > 0:
            val_data = val_data.select(range(min(max_val_samples, len(val_data))))
            logger.info(f"Limited validation samples to: {len(val_data)}")

    # 3. Load Tokenizer & Model
    logger.info(f"Loading tokenizer and model from '{model_name_or_path}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

    # 4. Tokenization Function (No T5 prefix for BART)
    def preprocess_function(examples):
        inputs = examples["Expert"]
        targets = examples["Simple"]

        model_inputs = tokenizer(
            inputs,
            max_length=max_source_length,
            truncation=True,
            padding=False
        )
        labels = tokenizer(
            text_target=targets,
            max_length=max_target_length,
            truncation=True,
            padding=False
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    logger.info("Tokenizing train and validation splits...")
    tokenized_train = train_data.map(
        preprocess_function,
        batched=True,
        remove_columns=train_data.column_names,
        desc="Tokenizing training split"
    )
    tokenized_val = val_data.map(
        preprocess_function,
        batched=True,
        remove_columns=val_data.column_names,
        desc="Tokenizing validation split"
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding="longest")

    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 5. Training Arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        weight_decay=weight_decay,
        num_train_epochs=epochs,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        predict_with_generate=False,
        fp16=torch.cuda.is_available(),
        logging_steps=25 if not smoke_test else 2,
        seed=seed,
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=data_collator
    )

    # 6. Execute Fine-Tuning
    logger.info("Starting BART-Base fine-tuning on Med-EASi...")
    train_result = trainer.train()

    # 7. Evaluate on Validation Set
    logger.info("Evaluating best model checkpoint on validation set...")
    val_metrics = trainer.evaluate()
    logger.info(f"Validation Results: {val_metrics}")

    # 8. Save Final Model & Tokenizer
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Saving best model checkpoint and tokenizer to '{output_dir}'...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    total_time = round(time.time() - start_time, 2)

    # 9. Save Detailed Training Summary Report
    report = {
        "model_architecture": "facebook/bart-base",
        "dataset": "cbasu/Med-EASi",
        "output_dir": os.path.abspath(output_dir),
        "runtime_seconds": total_time,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "hyperparameters": {
            "epochs": epochs,
            "learning_rate": lr,
            "per_device_batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "effective_batch_size": batch_size * gradient_accumulation_steps,
            "weight_decay": weight_decay,
            "max_source_length": max_source_length,
            "max_target_length": max_target_length,
            "seed": seed,
            "smoke_test": smoke_test
        },
        "dataset_preprocessing": prep_stats,
        "training_samples_used": len(tokenized_train),
        "validation_samples_used": len(tokenized_val),
        "train_loss": train_result.training_loss,
        "validation_metrics": val_metrics,
        "training_history": trainer.state.log_history
    }

    report_path = os.path.join(output_dir, "training_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("=" * 60)
    logger.info(f"Training successfully completed in {total_time}s!")
    logger.info(f"Final model & tokenizer saved to: {output_dir}")
    logger.info(f"Training report saved to: {report_path}")
    logger.info("=" * 60)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune BART-base on Med-EASi dataset")
    parser.add_argument("--model_name_or_path", type=str, default="facebook/bart-base", help="Base model identifier")
    parser.add_argument("--output_dir", type=str, default="./models/bart-base-medeasi-finetuned", help="Directory to save fine-tuned model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=2, help="Per-device batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max_source_length", type=int, default=256, help="Max source tokens")
    parser.add_argument("--max_target_length", type=int, default=128, help="Max target tokens")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--smoke_test", action="store_true", help="Run quick 2-step verification smoke test")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Truncate training samples")
    parser.add_argument("--max_val_samples", type=int, default=None, help="Truncate validation samples")
    args = parser.parse_args()

    train(
        model_name_or_path=args.model_name_or_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        seed=args.seed,
        smoke_test=args.smoke_test,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples
    )

