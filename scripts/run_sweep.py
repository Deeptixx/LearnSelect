import pathlib, subprocess, sys

SEEDS, FRACS = [0, 1, 2], [0.3, 0.4, 0.5, 0.7]
jobs = [("full", 1.0, s) for s in SEEDS]
jobs += [(st, f, s) for s in SEEDS for f in FRACS for st in ["random", "balanced","loss","forgetting","el2n"]]

for strategy, frac, seed in jobs:
    out = pathlib.Path(f"results/runs/{strategy}_{round(frac * 100)}_s{seed}.json")
    if out.exists():
        continue
    print("running", out.stem, flush=True)
    subprocess.run([sys.executable, "scripts/run_train.py", "--strategy", strategy,
                    "--frac", str(frac), "--seed", str(seed)], check=True)