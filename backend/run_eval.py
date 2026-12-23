"""
MedSimplify — Evaluation Pipeline for Medical Text Simplification
Evaluates fine-tuned or baseline Seq2Seq models (BART / T5) on held-out test splits.
Computes:
  - SARI (Simplification metric via HF Evaluate)
  - ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum
  - Flesch Reading Ease (FRE) for Source, Prediction, and Reference
  - Flesch-Kincaid Grade Level (FKGL) for Source, Prediction, and Reference
  - Readability deltas and improvement percentages

Usage:
    python run_eval.py --model_path ./models/bart-base-medeasi-finetuned
"""

import os
import sys
import time
import json
import argparse
import logging
from typing import Dict, Any, List

import torch
import textstat
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate as hf_evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("medsimplify.evaluate")


def safe_fre(text: str) -> float:
    try:
        return round(float(textstat.flesch_reading_ease(text)), 2)
    except Exception:
        return 0.0


def safe_fkgl(text: str) -> float:
    try:
        return round(float(textstat.flesch_kincaid_grade(text)), 2)
    except Exception:
        return 0.0


def evaluate_model(
    model_path: str = "./models/bart-base-medeasi-finetuned",
    dataset_name: str = "cbasu/Med-EASi",
    split: str = "test",
    output_file: str = None,
    batch_size: int = 16,
    max_source_length: int = 256,
    max_target_length: int = 128,
    num_beams: int = 4,
    task_prefix: str = "",
    max_samples: int = None
) -> Dict[str, Any]:
    start_time = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("=" * 65)
    logger.info("MEDSIMPLIFY MODEL EVALUATION PIPELINE")
    logger.info(f"Model: {model_path}")
    logger.info(f"Dataset: {dataset_name} (split: {split})")
    logger.info(f"Device: {device} (CUDA: {torch.cuda.is_available()})")
    logger.info(f"Beam size: {num_beams}, Max Target Length: {max_target_length}")
    logger.info("=" * 65)

    # 1. Load dataset split
    logger.info(f"Loading '{dataset_name}' [{split}] split...")
    dataset = load_dataset(dataset_name, split=split)
    raw_count = len(dataset)
    logger.info(f"Raw test set count: {raw_count}")

    # Clean rows (same protocol as train: non-empty, strip whitespace)
    cleaned_rows = []
    for row in dataset:
        expert = str(row.get("Expert", "")).strip()
        simple = str(row.get("Simple", "")).strip()
        if expert and simple:
            cleaned_rows.append({"Expert": expert, "Simple": simple})

    if max_samples and max_samples > 0:
        cleaned_rows = cleaned_rows[:max_samples]
        logger.info(f"Sample limit applied: evaluating {len(cleaned_rows)} examples.")

    logger.info(f"Cleaned test examples for evaluation: {len(cleaned_rows)}")
    sources = [r["Expert"] for r in cleaned_rows]
    references = [r["Simple"] for r in cleaned_rows]

    # 2. Load Tokenizer & Model
    logger.info(f"Loading tokenizer and model from '{model_path}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    model.eval()

    # 3. Batch Generation (with caching to disk so predictions are never lost)
    cache_path = os.path.join(model_path if os.path.isdir(model_path) else ".", "test_predictions_cache.json")
    predictions: List[str] = []

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                if len(cached) == len(sources):
                    logger.info(f"Loaded all {len(cached)} cached predictions from {cache_path}")
                    predictions = cached
        except Exception:
            predictions = []

    if len(predictions) != len(sources):
        predictions = []
        logger.info(f"Generating predictions on {len(sources)} test inputs (batch size: {batch_size})...")
        gen_start = time.time()
        for i in range(0, len(sources), batch_size):
            batch_src = sources[i:i + batch_size]
            batch_inputs = [f"{task_prefix}{s}" for s in batch_src] if task_prefix else batch_src

            inputs = tokenizer(
                batch_inputs,
                max_length=max_source_length,
                truncation=True,
                padding=True,
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=max_target_length,
                    num_beams=num_beams,
                    early_stopping=True,
                    no_repeat_ngram_size=3
                )

            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            predictions.extend([d.strip() for d in decoded])

            logger.info(f"Progress: {len(predictions)}/{len(sources)} predictions generated...")

        gen_time = round(time.time() - gen_start, 2)
        logger.info(f"Generation completed in {gen_time}s ({round(len(sources)/gen_time, 2)} samples/sec).")

        # Save cache
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(predictions, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not write prediction cache: {e}")
    else:
        gen_time = 0.0

    # 4. Compute SARI
    logger.info("Computing SARI metric via evaluate...")
    sari_metric = hf_evaluate.load("sari")
    sari_references = [[r] for r in references]
    sari_res = sari_metric.compute(
        sources=sources,
        predictions=predictions,
        references=sari_references
    )
    sari_score = round(float(sari_res["sari"]), 2)

    # 5. Compute ROUGE
    logger.info("Computing ROUGE metrics via evaluate...")
    rouge_metric = hf_evaluate.load("rouge")
    rouge_res = rouge_metric.compute(
        predictions=predictions,
        references=references
    )
    rouge_scores = {
        "rouge1": round(float(rouge_res["rouge1"]) * 100, 2),
        "rouge2": round(float(rouge_res["rouge2"]) * 100, 2),
        "rougeL": round(float(rouge_res["rougeL"]) * 100, 2),
        "rougeLsum": round(float(rouge_res["rougeLsum"]) * 100, 2)
    }

    # 6. Compute Readability Metrics (FRE & FKGL)
    logger.info("Computing readability metrics (Flesch Reading Ease & Flesch-Kincaid Grade Level)...")
    source_fres = [safe_fre(s) for s in sources]
    pred_fres = [safe_fre(p) for p in predictions]
    ref_fres = [safe_fre(r) for r in references]

    source_fkgls = [safe_fkgl(s) for s in sources]
    pred_fkgls = [safe_fkgl(p) for p in predictions]
    ref_fkgls = [safe_fkgl(r) for r in references]

    n = len(sources)
    mean_src_fre = round(sum(source_fres) / n, 2)
    mean_pred_fre = round(sum(pred_fres) / n, 2)
    mean_ref_fre = round(sum(ref_fres) / n, 2)
    fre_delta = round(mean_pred_fre - mean_src_fre, 2)

    mean_src_fkgl = round(sum(source_fkgls) / n, 2)
    mean_pred_fkgl = round(sum(pred_fkgls) / n, 2)
    mean_ref_fkgl = round(sum(ref_fkgls) / n, 2)
    fkgl_delta = round(mean_pred_fkgl - mean_src_fkgl, 2)

    fre_improved_count = sum(1 for p, s in zip(pred_fres, source_fres) if (p - s) > 0.5)
    fkgl_improved_count = sum(1 for p, s in zip(pred_fkgls, source_fkgls) if (s - p) > 0.3)
    fre_improved_pct = round((fre_improved_count / n) * 100, 1)
    fkgl_improved_pct = round((fkgl_improved_count / n) * 100, 1)

    total_eval_time = round(time.time() - start_time, 2)

    sample_evaluations = []
    for idx in range(min(10, n)):
        sample_evaluations.append({
            "id": idx + 1,
            "source_expert": sources[idx],
            "reference_simple": references[idx],
            "prediction_model": predictions[idx],
            "source_fre": source_fres[idx],
            "pred_fre": pred_fres[idx],
            "source_fkgl": source_fkgls[idx],
            "pred_fkgl": pred_fkgls[idx]
        })

    report = {
        "model_path": model_path,
        "dataset": dataset_name,
        "split": split,
        "evaluation_samples": n,
        "runtime_seconds": total_eval_time,
        "generation_seconds": gen_time,
        "generation_parameters": {
            "num_beams": num_beams,
            "max_source_length": max_source_length,
            "max_target_length": max_target_length,
            "batch_size": batch_size,
            "task_prefix": task_prefix
        },
        "metrics": {
            "sari": sari_score,
            "rouge": rouge_scores,
            "readability": {
                "source_fre_mean": mean_src_fre,
                "prediction_fre_mean": mean_pred_fre,
                "reference_fre_mean": mean_ref_fre,
                "fre_delta": fre_delta,
                "fre_improved_pct": fre_improved_pct,
                "source_fkgl_mean": mean_src_fkgl,
                "prediction_fkgl_mean": mean_pred_fkgl,
                "reference_fkgl_mean": mean_ref_fkgl,
                "fkgl_delta": fkgl_delta,
                "fkgl_improved_pct": fkgl_improved_pct
            }
        },
        "sample_predictions": sample_evaluations
    }

    # Print formatted summary table
    print("\n" + "=" * 70)
    print("                    MEDSIMPLIFY EVALUATION RESULTS                   ")
    print("=" * 70)
    print(f"Model Evaluated        : {model_path}")
    print(f"Test Split Size        : {n} examples")
    print(f"Total Evaluation Time  : {total_eval_time}s")
    print("-" * 70)
    print(f"SARI Score             : {sari_score}")
    print(f"ROUGE-1                : {rouge_scores['rouge1']}")
    print(f"ROUGE-2                : {rouge_scores['rouge2']}")
    print(f"ROUGE-L                : {rouge_scores['rougeL']}")
    print("-" * 70)
    print("READABILITY METRICS:")
    print(f"  Source FRE (mean)    : {mean_src_fre} (Grade {mean_src_fkgl})")
    print(f"  Prediction FRE (mean): {mean_pred_fre} (Grade {mean_pred_fkgl})")
    print(f"  Reference FRE (mean) : {mean_ref_fre} (Grade {mean_ref_fkgl})")
    print(f"  FRE Delta (Higher=Easier): {fre_delta:+0.2f} (Improved in {fre_improved_pct}% of cases)")
    print(f"  FKGL Delta (Lower=Easier): {fkgl_delta:+0.2f} (Improved in {fkgl_improved_pct}% of cases)")
    print("=" * 70 + "\n")

    if output_file is None:
        if os.path.isdir(model_path):
            output_file = os.path.join(model_path, "evaluation_report.json")
        else:
            output_file = "./evaluation_report.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Evaluation report saved to: {output_file}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate text simplification model on Med-EASi test set")
    parser.add_argument("--model_path", type=str, default="./models/bart-base-medeasi-finetuned", help="Path or HuggingFace ID of model")
    parser.add_argument("--dataset_name", type=str, default="cbasu/Med-EASi", help="Dataset name")
    parser.add_argument("--split", type=str, default="test", help="Split to evaluate on")
    parser.add_argument("--output_file", type=str, default=None, help="Path to save evaluation JSON report")
    parser.add_argument("--batch_size", type=int, default=16, help="Inference batch size")
    parser.add_argument("--max_source_length", type=int, default=256, help="Max source tokens")
    parser.add_argument("--max_target_length", type=int, default=128, help="Max target tokens")
    parser.add_argument("--num_beams", type=int, default=4, help="Beam size for generation")
    parser.add_argument("--task_prefix", type=str, default="", help="Prefix string for source inputs")
    parser.add_argument("--max_samples", type=int, default=None, help="Truncate test samples for fast test")
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        dataset_name=args.dataset_name,
        split=args.split,
        output_file=args.output_file,
        batch_size=args.batch_size,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        num_beams=args.num_beams,
        task_prefix=args.task_prefix,
        max_samples=args.max_samples
    )

