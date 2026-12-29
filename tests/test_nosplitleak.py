import numpy as np
from data.splits import make_splits

def fake_labels():
    return np.repeat(np.arange(100), 500)        # same layout as CIFAR-100's training set

def test_disjoint_and_complete():
    labels = fake_labels()
    s = make_splits(labels)
    assert len(np.intersect1d(s.train, s.val)) == 0
    assert len(s.train) == 45_000 and len(s.val) == 5_000

def test_stratified():
    labels = fake_labels()
    s = make_splits(labels)
    assert (np.bincount(labels[s.val], minlength=100) == 50).all()

def test_split_is_deterministic():
    labels = fake_labels()
    a, b = make_splits(labels), make_splits(labels)
    assert (a.train == b.train).all() and (a.val == b.val).all()