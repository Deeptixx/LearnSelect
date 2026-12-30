import argparse, json, pathlib
import numpy as np
import torch
from data.cifar import load_cifar100
from data.splits import make_splits
from models.vit import ViT
from train.loop import train
from utils.seed import set_seed

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default="baseline")
args = p.parse_args()

set_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x, y = load_cifar100(True, device)
splits = make_splits(y.cpu().numpy())
train_idx = torch.tensor(splits.train, device=device)
val_idx = torch.tensor(splits.val, device=device)

model = ViT().to(device)
history, stats = train(model, x, y, train_idx, val_idx, args.epochs, args.batch, args.lr)

for d in ("results/runs", "results/scores"):
    pathlib.Path(d).mkdir(parents=True, exist_ok=True)
run = dict(args=vars(args), history=history,
           total_train_seconds=sum(h["train_seconds"] for h in history),
           peak_gpu_mb=torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else None)
pathlib.Path(f"results/runs/{args.name}_s{args.seed}.json").write_text(json.dumps(run, indent=2))
np.savez_compressed(f"results/scores/{args.name}_s{args.seed}.npz", **stats)