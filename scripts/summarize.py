import json, pathlib
import pandas as pd

root = pathlib.Path(__file__).resolve().parents[1]
files = sorted((root / "results" / "runs").glob("*.json"))
print("found", len(files), "result files")

rows = []
for f in files:
    r = json.loads(f.read_text())
    if "strategy" not in r["args"]:
        print("skipping old run:", f.name)
        continue
    rows.append(dict(strategy=r["args"]["strategy"], frac=r["args"]["frac"],
                     val=r["history"][-1]["val_acc"]))

t = pd.DataFrame(rows).groupby(["strategy", "frac"])["val"].agg(["mean", "std", "count"])
print(t.round(4))