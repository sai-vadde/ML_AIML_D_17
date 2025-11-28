# finetune_t5_small.py  (compatible with older Transformers versions)
import json
import random
import os
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
import torch

# ---------- CONFIG ----------
DATA_JSONL = r"C:\CTI_Pipeline\data\dataset_summaries.jsonl"
OUTPUT_DIR = r"C:\CTI_Pipeline\outputs\t5_small_finetuned"

SAMPLE_SIZE = 300      # keep small for fast toy model
TRAIN_FRAC = 0.8
MODEL_NAME = "t5-small"
MAX_SOURCE_LEN = 512
MAX_TARGET_LEN = 128
NUM_EPOCHS = 2
PER_DEVICE_BATCH = 4
LEARNING_RATE = 5e-5
SEED = 42
# -----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)
random.seed(SEED)

print("Loading dataset:", DATA_JSONL)
records = []
with open(DATA_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        if obj.get("events") and obj.get("summary"):
            records.append({"input": obj["events"], "target": obj["summary"]})

print("Total samples:", len(records))
sample_n = min(SAMPLE_SIZE, len(records))
sampled = random.sample(records, sample_n)

train_n = int(sample_n * TRAIN_FRAC)
train_records = sampled[:train_n]
val_records = sampled[train_n:]

print(f"Train: {len(train_records)}, Val: {len(val_records)}")

train_ds = Dataset.from_list(train_records)
val_ds = Dataset.from_list(val_records)

print("Loading T5-small…")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

def preprocess(batch):
    inputs = tokenizer(batch["input"], padding="max_length", truncation=True, max_length=MAX_SOURCE_LEN)
    targets = tokenizer(batch["target"], padding="max_length", truncation=True, max_length=MAX_TARGET_LEN)
    inputs["labels"] = [
        [(t if t != tokenizer.pad_token_id else -100) for t in lbl]
        for lbl in targets["input_ids"]
    ]
    return inputs

print("Tokenizing…")
train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
val_tok = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

print("Setting Trainer arguments (old-version safe)…")

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    do_train=True,
    do_eval=True,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=PER_DEVICE_BATCH,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    logging_steps=50,
    prediction_loss_only=False,
    save_total_limit=2,
    save_steps=1000,   # used instead of save_strategy
    eval_steps=1000,   # used instead of evaluation_strategy
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_tok,
    eval_dataset=val_tok,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("Training…")
trainer.train()

print("Saving model…")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Done. Model saved to:", OUTPUT_DIR)
