import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR100

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)

def load_cifar100(train: bool, device, root="data"):
    ds = CIFAR100(root=root, train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().to(device)   # uint8, stays on GPU
    y = torch.tensor(np.array(ds.targets), device=device)
    return x, y

def normalize(x):
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255 - mean) / std

def augment(x, pad=4,cutout=0):
    """Random crop and horizontal flip for a whole batch at once, on the GPU."""
    B, _, H, W = x.shape
    padded = F.pad(x.float(), (pad,) * 4, mode="reflect")
    dy = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (B, 1), device=x.device)
    rows = dy + torch.arange(H, device=x.device)
    cols = dx + torch.arange(W, device=x.device)
    b = torch.arange(B, device=x.device)[:, None, None]
    out = padded[b, :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
    out = torch.where(flip, out.flip(-1), out) #change 
    if cutout:
        half = cutout // 2
        cy = torch.randint(0, H, (B, 1, 1), device=x.device)
        cx = torch.randint(0, W, (B, 1, 1), device=x.device)
        ys = torch.arange(H, device=x.device).view(1, H, 1)
        xs = torch.arange(W, device=x.device).view(1, 1, W)
        hole = (ys >= cy - half) & (ys < cy + half) & (xs >= cx - half) & (xs < cx + half)
        out = out.masked_fill(hole[:, None], 128.0)
    return out