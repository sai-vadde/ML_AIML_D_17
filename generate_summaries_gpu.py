import json
import os
import pickle
import time
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# -----------------------------
# 🔧 PATHS
# -----------------------------
SEQ_FILE = r"C:\CTI_Pipeline\data\sequences_20s.jsonl"
BM25_PKL = r"C:\CTI_Pipeline\mitre_kb\bm25_index.pkl"
OUT_FILE = r"C:\CTI_Pipeline\data\dataset_summaries.jsonl"

# -----------------------------
# 🔧 MODEL
# -----------------------------
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    quantization_config=bnb_config,
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model.eval()
if hasattr(torch, "compile"):
    model = torch.compile(model)

# -----------------------------
# 🔧 LOAD BM25
# -----------------------------
print("Loading BM25 index...")
with open(BM25_PKL, "rb") as f:
    obj = pickle.load(f)
bm25 = obj["bm25"]
raw_kb = obj["raw"]
print("BM25 loaded.\n")

def retrieve_topk(sequence_text, k=3):
    tokens = sequence_text.lower().split()
    scores = bm25.get_scores(tokens)
    idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [raw_kb[i] for i in idxs]

# -----------------------------
# 🔧 RESUME SUPPORT
# -----------------------------
processed_ids = set()
if os.path.exists(OUT_FILE):
    with open(OUT_FILE, "r", encoding="utf-8") as fw:
        for line in fw:
            try:
                obj = json.loads(line)
                processed_ids.add(obj["id"])
            except:
                continue
    print(f"Found {len(processed_ids)} already processed sequences.\n")

# -----------------------------
# 🔧 DYNAMIC BATCH SIZE BASED ON GPU
# -----------------------------
def get_max_batch():
    """Estimate largest batch based on free GPU memory."""
    if device == "cpu":
        return 8  # small CPU batch
    # Rough heuristic: 8GB VRAM → batch 64–128 for 0.5B model, 1024 tokens
    return 64

BATCH_SIZE = get_max_batch()
print(f"Using batch size: {BATCH_SIZE}\n")

# -----------------------------
# 🔧 GENERATE SUMMARIES
# -----------------------------
def generate_summaries_batch(sequences, context_list, max_new_tokens=80):
    prompts = []
    for seq_text, ctx_snippets in zip(sequences, context_list):
        context_text = "\n".join([f"{c['technique_id']} {c['name']}: {c['desc']}" for c in ctx_snippets])
        prompt = (
            "You are an expert SOC analyst.\n"
            "Write a concise 1-2 sentence summary of the Sysmon sequence.\n"
            "Mention processes, file changes, network connections, and suspicious behavior.\n\n"
            f"EVENTS:\n{seq_text}\n\nMITRE CONTEXT:\n{context_text}\n\nSUMMARY:\n"
        )
        prompts.append(prompt)

    inputs = tokenizer(prompts, return_tensors="pt", truncation=True, max_length=1024, padding="longest").to(model.device)

    with torch.cuda.amp.autocast(), torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    return [tokenizer.decode(o, skip_special_tokens=True).split("SUMMARY:")[-1].strip() for o in out]

# -----------------------------
# 🔧 MAIN LOOP
# -----------------------------
print("Starting summary generation...\n")
start_time = time.time()

with open(SEQ_FILE, "r", encoding="utf-8") as fr, open(OUT_FILE, "a", encoding="utf-8") as fw:
    batch_seq, batch_ctx, batch_ids = [], [], []

    for line in tqdm(fr, desc="Generating summaries"):
        obj = json.loads(line)
        seq_id = obj["id"]
        if seq_id in processed_ids:
            continue

        batch_seq.append(obj["events"])
        batch_ctx.append(retrieve_topk(obj["events"], k=3))
        batch_ids.append(seq_id)

        if len(batch_seq) >= BATCH_SIZE:
            try:
                summaries = generate_summaries_batch(batch_seq, batch_ctx)
            except:
                summaries = ["ERROR"] * len(batch_seq)

            for sid, seq_text, s, c in zip(batch_ids, batch_seq, summaries, batch_ctx):
                out = {
                    "id": sid,
                    "events": seq_text,
                    "summary": s,
                    "context": [ci["technique_id"] + " " + ci["name"] for ci in c]
                }
                fw.write(json.dumps(out, ensure_ascii=False) + "\n")
                processed_ids.add(sid)

            batch_seq, batch_ctx, batch_ids = [], [], []

    if batch_seq:
        try:
            summaries = generate_summaries_batch(batch_seq, batch_ctx)
        except:
            summaries = ["ERROR"] * len(batch_seq)

        for sid, seq_text, s, c in zip(batch_ids, batch_seq, summaries, batch_ctx):
            out = {
                "id": sid,
                "events": seq_text,
                "summary": s,
                "context": [ci["technique_id"] + " " + ci["name"] for ci in c]
            }
            fw.write(json.dumps(out, ensure_ascii=False) + "\n")
            processed_ids.add(sid)

end_time = time.time()
print(f"\nSaved dataset with summaries to {OUT_FILE}")
print(f"Total time: {end_time - start_time:.2f} s (~{end_time/60:.2f} mins)")
