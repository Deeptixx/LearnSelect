import argparse, json, pathlib
import numpy as np
import torch
from data.cifar import load_cifar100
from data.splits import make_splits
from models.vit import ViT
from train.loop import train,evaluate
from utils.seed import set_seed
from selection.subset import random_subset, balanced_subset,top_per_class
from scoring.scores import SCORES

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default=None)
p.add_argument("--conv-stem", action="store_true") #
p.add_argument("--cutout", type=int, default=0) #
p.add_argument("--out", default="results/runs") #
p.add_argument("--strategy", default="full",
               choices=["full", "random", "balanced", *SCORES])
p.add_argument("--frac", type=float, default=1.0)
p.add_argument("--same-steps", action="store_true")
p.add_argument("--score-epochs", type=int, default=10)
args = p.parse_args()

set_seed(args.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x, y = load_cifar100(True, device)
splits = make_splits(y.cpu().numpy())
train_idx = torch.tensor(splits.train, device=device)
val_idx = torch.tensor(splits.val, device=device)
if args.strategy != "full":
    labels = y[train_idx].cpu().numpy()
    if args.strategy in SCORES:
        prior = np.load(f"results/scores/full_100_s{args.seed}.npz")
        assert np.array_equal(prior["train_idx"], train_idx.cpu().numpy())
        scores = SCORES[args.strategy](prior, args.score_epochs)
        scores = scores + 1e-6 * np.random.default_rng(args.seed).random(len(scores))  # break ties
        pos = top_per_class(scores, labels, args.frac)
    else:
        pick = {"random": random_subset, "balanced": balanced_subset}[args.strategy]
        pos = pick(labels, args.frac, args.seed)
    train_idx = train_idx[torch.from_numpy(pos).to(device)]
    if args.same_steps:
        args.epochs = round(args.epochs / args.frac)
if args.name is None:
    args.name = f"{args.strategy}_{round(args.frac * 100)}" + ("_steps" if args.same_steps else "")
# 2 lines changed to add conv stem to vit constructor and pass cutout to train function 
model = ViT(conv_stem=args.conv_stem).to(device)
history, stats = train(model, x, y, train_idx, val_idx, args.epochs, args.batch, args.lr, args.cutout)
xt, yt = load_cifar100(False, device)
test_acc, test_f1 = evaluate(model, xt, yt)
# rest of these lines changed to add cutout to train function and save cutout in output json
for d in (args.out, "results/scores"):
    pathlib.Path(d).mkdir(parents=True, exist_ok=True)

run = dict(args=vars(args), history=history,
           total_train_seconds=sum(h["train_seconds"] for h in history),
           peak_gpu_mb=torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else None,
           test_acc=test_acc,
           test_f1=test_f1)

pathlib.Path(f"{args.out}/{args.name}_s{args.seed}.json").write_text(json.dumps(run, indent=2))
np.savez_compressed(f"results/scores/{args.name}_s{args.seed}.npz", **stats)