import requests
import json
import os

OUT = r"C:\CTI_Pipeline\mitre_kb\enterprise_attack.json"
URL = "https://raw.githubusercontent.com/mitre/cti/master/enterprise-attack/enterprise-attack.json"

print("Downloading MITRE ATT&CK Enterprise dataset...")

r = requests.get(URL, timeout=30)

if r.status_code == 200:
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(r.text)
    print("Saved MITRE JSON to:", OUT)
else:
    print("Download failed:", r.status_code)
