#!/usr/bin/env python3
"""
Fine-tune a transformer for web-attack detection.

Model: distilbert-base-uncased
Dataset: YangYang-Research/web-attack-detection
Fields:  Sentence (input text), Label1 (class label)
Task:    binary classification -> payload (attack) vs benign (normal)

"""

import inspect
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


PATCH = "Patch v1"

MODEL_NAME = "distilbert/distilbert-base-uncased"
DATASET_ID = "YangYang-Research/web-attack-detection"
OUTPUT_DIR = "web_attack_finetuned"

LABEL2ID = {"benign": 0, "payload": 1}
ID2LABEL = {0: "benign", 1: "payload"}

# PARAMETERS
MAX_TRAIN_ROWS = 5000
MAX_VAL_ROWS = 800
NUM_EPOCHS = 8
LEARNING_RATE = 2e-5
BATCH_SIZE = 32

MAX_LENGTH = 256
SEED = 42


def print_patch():
    """Print the submission patch identifier"""
    print(f"{PATCH} -- web-attack fine-tuning script")


def normalise_columns(ds):

    if "Sentence" in ds.column_names:
        ds = ds.rename_column("Sentence", "text")
    elif "text" not in ds.column_names:
        raise ValueError(f"Expected a 'Sentence' column; got {ds.column_names}")

    if "Label" in ds.column_names:
        ds = ds.rename_column("Label", "label")
    elif "labels" in ds.column_names:
        ds = ds.rename_column("labels", "label")

    if "label" not in ds.column_names:
        raise ValueError(f"Expected a label column after mapping; got {ds.column_names}")

    return ds


def take_slice(ds, n, seed=SEED):
    ds = ds.shuffle(seed=seed)
    if n is not None and n < len(ds):
        return ds.select(range(n))
    return ds


def build_splits(max_train_rows=MAX_TRAIN_ROWS, max_val_rows=MAX_VAL_ROWS):
    """
    Load the dataset, hold out a validation split that does not overlap training.

    Returns (train_raw, val_raw, val_source) where val_source is a short string
    to quote in the evidence note.
    """
    bundle = load_dataset(DATASET_ID)

    if hasattr(bundle, "column_names") and not hasattr(bundle, "keys"):
        # Single split returned; slice train first, then take the next rows as val.
        data = normalise_columns(bundle).shuffle(seed=SEED)
        train_raw = data.select(range(min(max_train_rows, len(data))))
        rest_start = len(train_raw)
        rest_end = min(rest_start + max_val_rows, len(data))
        if rest_start >= len(data):
            raise ValueError("Not enough rows to make a validation split.")
        val_raw = data.select(range(rest_start, rest_end))
        val_source = "held-out remainder of the only available split"
    else:
        train_raw = take_slice(normalise_columns(bundle["train"]), max_train_rows)
        if "validation" in bundle:
            val_raw = take_slice(normalise_columns(bundle["validation"]), max_val_rows)
            val_source = "official validation split"
        elif "test" in bundle:
            val_raw = take_slice(normalise_columns(bundle["test"]), max_val_rows)
            val_source = "official test split (held out from training)"
        else:
            leftover = normalise_columns(bundle["train"]).shuffle(seed=SEED)
            # Skip the same leading rows used for training (same shuffle seed).
            start = len(train_raw)
            end = min(start + max_val_rows, len(leftover))
            if start >= len(leftover):
                raise ValueError("Not enough train rows for a held-out validation split.")
            val_raw = leftover.select(range(start, end))
            val_source = "held-out remainder of the train split"

    return train_raw, val_raw, val_source


class PrintEpochMetricsCallback(TrainerCallback):
    """Print training and validation metrics after each epoch for overfitting analysis."""
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        acc = metrics.get("eval_accuracy")
        acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
        epoch_s = f"{state.epoch:.0f}" if state.epoch is not None else "?"
        print(f"Epoch {epoch_s}  eval_loss={metrics['eval_loss']:.4f}  eval_accuracy={acc_s}")


def compute_metrics(eval_pred):
    """Accuracy, the metric the brief uses for model comparison."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    accuracy = float((preds == labels).mean())
    return {"accuracy": accuracy}


def training_arguments(output_dir):
    """Return a TrainingArguments object with the homework parameters."""
    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        logging_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        report_to="none",
        seed=SEED,
        use_cpu=True,
    )
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    else:
        kwargs["evaluation_strategy"] = "epoch"
    return TrainingArguments(**kwargs)


def finetune(model_name=MODEL_NAME, output_dir=OUTPUT_DIR, max_train_rows=MAX_TRAIN_ROWS, max_val_rows=MAX_VAL_ROWS):
    """
    Fine-tune a sequence-classification model on the dataset.

    Steps: load splits -> tokenise -> build model -> Trainer -> train -> save.
    Returns the output folder path.
    """
    # --- 1) Load tokenizer + classification head (2 labels) ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # --- 2) Training rows plus a validation split the model is not trained on ---
    train_raw, val_raw, val_source = build_splits(max_train_rows, max_val_rows)
    print(f"Training rows: {len(train_raw)}  Validation rows: {len(val_raw)} ({val_source})")
    print(f"Epochs: {NUM_EPOCHS}  LR: {LEARNING_RATE}  Batch: {BATCH_SIZE}  Seed: {SEED}\n")
    print("After each epoch, validation loss and accuracy are printed.")
    print("If validation loss rises while training continues, that can be overfitting;")
    print("lower NUM_EPOCHS on the next run if you want to stop earlier.\n")

    def tokenize(batch):
        # Trainer expects input_ids / attention_mask; we keep "label" as-is.
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
        )

    def prepare(ds):
        drop_cols = [c for c in ds.column_names if c != "label"]
        return ds.map(tokenize, batched=True, remove_columns=drop_cols)

    train_ds = prepare(train_raw)
    val_ds = prepare(val_raw)

    # --- 3) TrainingArguments: evaluate on the held-out split after every epoch ---
    args = training_arguments(output_dir)

    # --- 4) Trainer wires model + data + args together ---
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[PrintEpochMetricsCallback()],
    )

    trainer.train()

    # Print a compact table you can paste into the evidence note.
    print_patch()
    print("\nPer-epoch summary (paste into evidence note):")
    print("epoch  train_loss  eval_loss  eval_accuracy")
    train_loss_by_epoch = {
        int(r["epoch"]): r["loss"]
        for r in trainer.state.log_history
        if "loss" in r and "epoch" in r and "eval_loss" not in r
    }
    for row in trainer.state.log_history:
        if "eval_loss" in row:
            ep = int(row.get("epoch", 0))
            acc = row.get("eval_accuracy")
            acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else "n/a"
            tr = train_loss_by_epoch.get(ep)
            tr_s = f"{tr:.4f}" if isinstance(tr, float) else "n/a"
            print(f"{ep:<6} {tr_s:<11} {row['eval_loss']:.4f}     {acc_s}")

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    model.config.save_pretrained(output_dir)
    print(f"\nSaved Hugging Face-format model to: {output_dir}/")
    return output_dir


def main():
    """Entry point: run the fine-tuning job and report where the model was saved."""
    print_patch()
    saved = finetune()
    print(f"Done. Upload '{saved}/' to your Hugging Face Hub repository.")
    print("Next: point app.py at your Hub id and deploy on Streamlit Community Cloud.")


if __name__ == "__main__":
    main()