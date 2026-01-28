# experiments/instrument.py
import csv
from pathlib import Path
from datetime import datetime

LOG_FILE = Path("experiments/data/belief_logs.csv")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# header: time, sender, receiver, stock, belief_before, belief_after
if not LOG_FILE.exists():
    with open(LOG_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time","sender","receiver","stock","b_before","b_after","sender_degree","receiver_degree"])

def log_message(time, sender_id, receiver_id, stock, b_before, b_after, sender_degree=0, receiver_degree=0):
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow([time, sender_id, receiver_id, stock, b_before, b_after, sender_degree, receiver_degree])
