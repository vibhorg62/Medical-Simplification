"""
MedSimplify — Fine-Tuning T5-Small on Med-EASi Dataset
Research Script for Training Medical Text Simplification Models.

Usage:
    python train_medeasi.py --epochs 3 --batch_size 8 --lr 3e-4
"""

import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq
)

def train(epochs: int = 3, batch_size: int = 8, lr: float = 3e-4, output_dir: str = "./checkpoints/med-t5-small"):
    print("=" * 60)
    print("MedSimplify: Fine-Tuning T5-Small on Med-EASi Dataset")
    print("=" * 60)
    
    model_id = "t5-small"
    task_prefix = "Simplify the following medical text for a general reader: "

    print(f"Loading dataset 'cbasu/Med-EASi' from Hugging Face...")
    dataset = load_dataset("cbasu/Med-EASi")
    print(f"Dataset loaded: {len(dataset['train'])} training examples.")

    print(f"Loading tokenizer and model from '{model_id}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

    def preprocess_function(examples):
        inputs = [task_prefix + doc for doc in examples["Expert"]]
        model_inputs = tokenizer(inputs, max_length=256, truncation=True)

        labels = tokenizer(text_target=examples["Simple"], max_length=256, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(preprocess_function, batched=True, remove_columns=dataset["train"].column_names)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="no",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        weight_decay=0.01,
        save_total_limit=1,
        num_train_epochs=epochs,
        predict_with_generate=False,
        fp16=torch.cuda.is_available(),
        logging_steps=25,
        save_strategy="epoch"
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets.get("validation", None),
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"Saving fine-tuned checkpoint to '{output_dir}'...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Fine-tuning completed successfully!")
    print(f"To use this checkpoint, update backend/.env:")
    print(f"MODEL_PATH={output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune T5-small on Med-EASi")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size per device")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="./checkpoints/med-t5-small", help="Output directory")
    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, output_dir=args.output_dir)
