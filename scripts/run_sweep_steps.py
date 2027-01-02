import pathlib, subprocess, sys

for seed in [0, 1, 2]:
    for frac in [0.3, 0.4, 0.5, 0.7]:
        out = pathlib.Path(f"results/runs/random_{round(frac * 100)}_steps_s{seed}.json")
        if not out.exists():
            subprocess.run([sys.executable, "scripts/run_train.py", "--strategy", "random",
                            "--frac", str(frac), "--seed", str(seed), "--same-steps"], check=True)