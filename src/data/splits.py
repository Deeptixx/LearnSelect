from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Splits:
    train: np.ndarray   # indices into the 50k CIFAR training set
    val: np.ndarray     # held-out "selector validation" indices from the same set

def make_splits(labels: np.ndarray, val_per_class: int = 50, split_seed: int = 0) -> Splits:
    rng = np.random.default_rng(split_seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val_idx.append(idx[:val_per_class])
        train_idx.append(idx[val_per_class:])
    return Splits(train=np.sort(np.concatenate(train_idx)),
                  val=np.sort(np.concatenate(val_idx)))