import json
import csv
import random
import os
from tqdm import tqdm

DATA_FILE = r"C:\CTI_Pipeline\data\dataset_summaries.jsonl"
PRED_FILE = r"C:\CTI_Pipeline\outputs\predicted_summaries.jsonl"
OUT_CSV = r"C:\CTI_Pipeline\outputs\human_eval_sample.csv"
SAMPLE_N = 30
RANDOM_SEED = 42

# Ensure output directory exists
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

# -------------------------------
# Load JSONL data
# -------------------------------
def load_jsonl(path, key_field, value_field):
    result = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                result[obj[key_field]] = obj[value_field]
            except Exception:
                continue
    return result

print("Loading reference summaries...")
refs = load_jsonl(DATA_FILE, "id", "summary")
events = load_jsonl(DATA_FILE, "id", "events")
print("Loading model predictions...")
preds = load_jsonl(PRED_FILE, "id", "pred_summary")

# -------------------------------
# Prepare sampling
# -------------------------------
common_ids = list(set(refs.keys()) & set(preds.keys()))
if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED)

# Resume: skip IDs already in output CSV
done_ids = set()
if os.path.exists(OUT_CSV):
    with open(OUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        done_ids = {row[0] for row in reader if row}

remaining_ids = [cid for cid in common_ids if cid not in done_ids]
sample_ids = random.sample(remaining_ids, min(SAMPLE_N, len(remaining_ids)))

# -------------------------------
# Write CSV
# -------------------------------
write_header = not os.path.exists(OUT_CSV) or len(done_ids) == 0

with open(OUT_CSV, "a", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    if write_header:
        writer.writerow([
            "id", "events", "reference_summary", "model_summary",
            "fluency_1_5", "completeness_1_5",
            "accuracy_1_5", "usefulness_1_5",
            "hallucination_yes_no", "comments"
        ])
    for sid in tqdm(sample_ids, desc="Writing rows"):
        writer.writerow([
            sid,
            events.get(sid, ""),
            refs.get(sid, ""),
            preds.get(sid, ""),
            "", "", "", "", "", ""
        ])

print("Saved human eval CSV →", OUT_CSV)
