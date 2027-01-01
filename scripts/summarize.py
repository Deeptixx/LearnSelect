import json, pathlib
import pandas as pd

rows = []
for f in pathlib.Path("results/runs").glob("*.json"):
    r = json.loads(f.read_text())
    if "strategy" not in r["args"]:
        print("skipping old run:", f.name)
        continue
    rows.append(dict(strategy=r["args"]["strategy"], frac=r["args"]["frac"],
                     val=r["history"][-1]["val_acc"]))