import json
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from tqdm import tqdm

MODEL_DIR = r"C:\CTI_Pipeline\outputs\t5_small_finetuned"
SEQ_FILE = r"C:\CTI_Pipeline\data\dataset_summaries.jsonl"
OUT_FILE = r"C:\CTI_Pipeline\outputs\predicted_summaries.jsonl"

BATCH_SIZE = 32  # GPU: 32–64, CPU: 4–8

device = "cuda" if torch.cuda.is_available() else "cpu"
fp16 = torch.cuda.is_available()
print(f"Device: {device}   FP16: {fp16}")

# ---------------- Load model ----------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)

if fp16:
    model = model.half()

model.to(device)
model.eval()

# ---------------- Load dataset ----------------
with open(SEQ_FILE, "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]
total_items = len(data)

print("Total items:", total_items)

# ---------------- Resume logic: count completed lines ----------------
if os.path.exists(OUT_FILE):
    with open(OUT_FILE, "r", encoding="utf-8") as f:
        completed = sum(1 for _ in f)
else:
    completed = 0

print(f"Found existing output with {completed} completed predictions.")

# Open file for append
fw = open(OUT_FILE, "a", encoding="utf-8")

# ---------------- Batch prediction with resume ----------------
with torch.no_grad():
    for i in tqdm(range(completed, total_items, BATCH_SIZE), desc="Generating"):
        batch = data[i:i + BATCH_SIZE]
        texts = [item["events"] for item in batch]

        enc = tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True
        ).to(device)

        out = model.generate(
            **enc,
            max_length=128,
            num_beams=2,     # faster
            early_stopping=True
        )

        preds = [tokenizer.decode(o, skip_special_tokens=True) for o in out]

        for item, pred in zip(batch, preds):
            fw.write(json.dumps({
                "id": item["id"],
                "events": item["events"],
                "pred_summary": pred
            }) + "\n")

fw.close()
print("DONE. Predictions saved to:", OUT_FILE)
