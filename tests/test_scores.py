import numpy as np
from scoring.scores import forgetting

def test_forgetting_counts():
    correct = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 0], [1, 0, 0]], dtype=bool)
    assert forgetting({"correct": correct}, 4).tolist() == [0, 2, 4]