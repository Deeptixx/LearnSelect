import numpy as np
from selection.subset import random_subset, balanced_subset

labels = np.repeat(np.arange(100), 450)

def test_random_size_and_unique():
    s = random_subset(labels, 0.3, seed=0)
    assert len(s) == len(np.unique(s)) == 13_500

def test_balanced_class_counts():
    s = balanced_subset(labels, 0.3, seed=0)
    assert (np.bincount(labels[s], minlength=100) == 135).all()

def test_seed_controls_selection():
    a, b, c = (balanced_subset(labels, 0.3, seed) for seed in (0, 0, 1))
    assert np.array_equal(a, b) and not np.array_equal(a, c)