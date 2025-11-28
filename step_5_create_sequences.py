import pandas as pd
import json
import os

INPUT = r"C:\CTI_Pipeline\data\structured_events.csv"
OUT_FILE = r"C:\CTI_Pipeline\data\sequences_20s.jsonl"

WINDOW_SECONDS = 20
MAX_EVENTS = 25

def load_events():
    df = pd.read_csv(INPUT, parse_dates=["timestamp"], infer_datetime_format=True)
    df = df.sort_values("timestamp")
    df = df.fillna("")
    return df

def build_sequences(df):
    sequences = []
    n = len(df)

    for i in range(n):
        start = df.iloc[i]["timestamp"]
        end = start + pd.Timedelta(seconds=WINDOW_SECONDS)

        window = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
        window = window.head(MAX_EVENTS)

        if len(window) < 2:
            continue

        lines = []
        for _, row in window.iterrows():
            line = (
                f"{row['timestamp']} | Evt:{row['event_id']} | "
                f"PID:{row['process_id']} | Image:{row['image']} | "
                f"Cmd:{row['command_line']}"
            )
            lines.append(line)

        seq_text = "\n".join(lines)

        sequences.append({
            "id": f"seq_{i:06d}",
            "events": seq_text
        })

    # deduplicate identical sequences
    uniq = {}
    for s in sequences:
        uniq.setdefault(s["events"], s)

    sequences = list(uniq.values())
    return sequences

if __name__ == "__main__":
    print("Loading structured events...")
    df = load_events()

    print(f"Loaded {len(df)} events. Building sequences...")
    sequences = build_sequences(df)

    print(f"Saving {len(sequences)} sequences to {OUT_FILE}")
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for seq in sequences:
            f.write(json.dumps(seq) + "\n")

    print("Done.")
