"""Win/loss record saved to disk, with CSV export and import."""
import io
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "history_v2.json")
ZONE = ZoneInfo("America/Los_Angeles")
COLUMNS = ["start", "version", "call", "grade", "confidence", "flip_at_lock",
           "worst_flip", "ticker", "official", "outcome", "price"]


def load():
    try:
        with open(PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(log):
    with open(PATH + ".tmp", "w") as f:
        json.dump(log, f)
    os.replace(PATH + ".tmp", PATH)


def settle(row, official):
    row["official"] = official
    row["outcome"] = "Correct" if official == row["call"] else "Wrong"


def to_csv(log):
    rows = [{"start": k, **v} for k, v in sorted(log.items())]
    return pd.DataFrame(rows, columns=COLUMNS).to_csv(index=False)


def from_csv(text, log, now=None):
    """Merge a download from this version or the old one. Returns rows added."""
    df = pd.read_csv(io.StringIO(text), dtype=str).fillna("")
    now = now or datetime.now(ZONE)
    added = 0
    for r in df.to_dict("records"):
        if "start" in r:                       # this version
            key = r.pop("start")
            row = {c: (r.get(c) or None) for c in COLUMNS[1:]}
        else:                                  # old scorecard.csv
            when = datetime.strptime(f"{now.year}-{r['Window (Pacific)']}",
                                     "%Y-%m-%d %H:%M").replace(tzinfo=ZONE)
            if when > now + timedelta(days=1):
                when = when.replace(year=when.year - 1)
            key = str(int(when.timestamp()))
            done = r["Result"] in ("Correct", "Wrong")
            row = {"version": "old", "call": r["Call"], "grade": r["Grade"],
                   "confidence": r["Confidence"], "flip_at_lock": None,
                   "worst_flip": None, "ticker": None, "official": None,
                   "outcome": r["Result"] if done else None}
        key = f"{row['version']}:{key.split(':')[-1]}"
        if key not in log:
            log[key] = row
            added += 1
    return added


def tally(rows):
    done = [r for r in rows if r.get("outcome")]
    right = sum(r["outcome"] == "Correct" for r in done)
    return {"Correct": right, "Wrong": len(done) - right,
            "Accuracy": f"{right / len(done):.0%}" if done else "n/a"}
