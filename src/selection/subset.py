import numpy as np

def random_subset(labels, frac, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(labels), round(frac * len(labels)), replace=False))

def top_per_class(scores, labels, frac):
    """Keep the highest-scoring fraction of every class. All later methods reuse this."""
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        k = round(frac * len(idx))
        keep.append(idx[np.argsort(-scores[idx], kind="stable")[:k]])
    return np.sort(np.concatenate(keep))

def balanced_subset(labels, frac, seed):
    scores = np.random.default_rng(seed).random(len(labels))
    return top_per_class(scores, labels, frac)