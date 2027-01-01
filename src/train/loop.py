import time
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from data.cifar import augment, normalize

@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    preds = torch.cat([model(normalize(x[i:i + 1000])).argmax(1) for i in range(0, len(x), 1000)])
    acc = (preds == y).float().mean().item()
    return acc, f1_score(y.cpu(), preds.cpu(), average="macro")

def train(model, x, y, train_idx, val_idx, epochs=50, batch=512, lr=1e-3,cutout=0):
    device, n = x.device, len(train_idx)
    amp = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = (n + batch - 1) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # one row per epoch, one column per training example: the raw material for scoring
    correct = torch.zeros(epochs, n, dtype=torch.bool, device=device)
    losses = torch.zeros(epochs, n, device=device)
    el2n = torch.zeros(epochs, n, device=device)
    history = []

    for ep in range(epochs):
        model.train()
        start = time.time()
        for pos in torch.randperm(n, device=device).split(batch):
            idx = train_idx[pos]
            xb, yb = normalize(augment(x[idx], cutout=cutout)), y[idx]
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            with torch.no_grad():
                z = logits.detach().float()
                correct[ep, pos] = z.argmax(1) == yb
                losses[ep, pos] = F.cross_entropy(z, yb, reduction="none")
                el2n[ep, pos] = (z.softmax(1) - F.one_hot(yb, z.shape[1])).norm(dim=1)
        if amp:
            torch.cuda.synchronize()
        seconds = time.time() - start
        val_acc, val_f1 = evaluate(model, x[val_idx], y[val_idx])
        history.append(dict(epoch=ep, train_seconds=seconds, val_acc=val_acc, val_f1=val_f1))
        print(f"epoch {ep:3d} | {seconds:5.1f}s | val acc {val_acc:.3f} | val f1 {val_f1:.3f}", flush=True)

    stats = dict(correct=correct.cpu().numpy(), loss=losses.cpu().numpy().astype("float16"),
                 el2n=el2n.cpu().numpy().astype("float16"), train_idx=train_idx.cpu().numpy())
    return history, stats