import json
from rank_bm25 import BM25Okapi

INP = r"C:\CTI_Pipeline\mitre_kb\technique_snippets.jsonl"
OUT = r"C:\CTI_Pipeline\mitre_kb\bm25_index.pkl"

import pickle

docs = []
raw = []

with open(INP, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        raw.append(obj)
        docs.append(obj["desc"])

tokenized = [d.lower().split() for d in docs]

bm25 = BM25Okapi(tokenized)

with open(OUT, "wb") as f:
    pickle.dump({
        "bm25": bm25,
        "raw": raw
    }, f)

print("BM25 index built and saved to:", OUT)
