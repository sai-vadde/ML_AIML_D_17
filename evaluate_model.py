# evaluate_model.py
import json
from tqdm import tqdm
import evaluate

REF_FILE = r"C:\CTI_Pipeline\data\dataset_summaries.jsonl"
PRED_FILE = r"C:\CTI_Pipeline\outputs\predicted_summaries.jsonl"

# Load reference summaries
refs = {}
with open(REF_FILE, "r", encoding="utf-8") as f:
    for line in f:
        o = json.loads(line)
        refs[o["id"]] = o["summary"]

preds = []
references = []

with open(PRED_FILE, "r", encoding="utf-8") as f:
    for line in f:
        o = json.loads(line)
        rid = o["id"]
        if rid in refs:
            preds.append(o["pred_summary"])
            references.append(refs[rid])

print("Loaded", len(preds), "summary pairs.")

rouge = evaluate.load("rouge")
bertscore = evaluate.load("bertscore")
sacrebleu = evaluate.load("sacrebleu")

print("\nComputing ROUGE...")
rg = rouge.compute(predictions=preds, references=references)
print("ROUGE-L:", rg["rougeL"])

print("\nComputing BERTScore...")
bs = bertscore.compute(predictions=preds, references=references, lang="en")
print("BERTScore mean F1:", sum(bs["f1"]) / len(bs["f1"]))

print("\nComputing BLEU...")
bleu = sacrebleu.compute(
    predictions=preds,
    references=[[r] for r in references]
)
print("BLEU:", bleu["score"])

with open(r"C:\CTI_Pipeline\outputs\evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump({
        "rouge": rg,
        "bertscore_mean_f1": float(sum(bs["f1"]) / len(bs["f1"])),
        "bleu": bleu["score"]
    }, f, indent=2)

print("\nSaved evaluation results → C:\\CTI_Pipeline\\outputs\\evaluation_results.json")
