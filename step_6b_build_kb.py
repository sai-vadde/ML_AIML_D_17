import json
import os

INP = r"C:\CTI_Pipeline\mitre_kb\enterprise_attack.json"
OUT = r"C:\CTI_Pipeline\mitre_kb\technique_snippets.jsonl"

with open(INP, "r", encoding="utf-8") as f:
    data = json.load(f)

techniques = []

for obj in data["objects"]:
    if obj.get("type") == "attack-pattern":

        tid = None
        for ref in obj.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                tid = ref.get("external_id")
                break

        if not tid:
            continue

        desc = obj.get("description", "").replace("\n", " ").strip()
        name = obj.get("name", "")

        techniques.append({
            "technique_id": tid,
            "name": name,
            "desc": desc
        })

with open(OUT, "w", encoding="utf-8") as f:
    for t in techniques:
        f.write(json.dumps(t) + "\n")

print("Saved", len(techniques), "MITRE techniques.")
print("Output:", OUT)
