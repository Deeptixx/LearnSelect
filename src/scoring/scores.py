import numpy as np

def mean_loss(stats, k):
    return stats["loss"][:k].astype(np.float32).mean(0)

def el2n(stats, k):
    return stats["el2n"][:k].astype(np.float32).mean(0)

def forgetting(stats, k):
    c = stats["correct"][:k]                                     # (epochs, examples)
    events = (c[:-1] & ~c[1:]).sum(0).astype(np.float32)         # right, then wrong
    events[~c.any(0)] = k                                        # never learned = hardest
    return events

SCORES = {"loss": mean_loss, "forgetting": forgetting, "el2n": el2n}