"""battle_bot.data_curve: the Greedy reference line it draws the curve against."""

import math

import numpy as np

from battle_bot.data_curve import default_accuracy


def test_default_accuracy_is_the_share_of_labels_equal_to_the_default_move(tmp_path):
    a, b = tmp_path / "shard-00000.npz", tmp_path / "shard-00001.npz"
    np.savez(a, action_index=np.array([1, 2, 3, 4]), default_index=np.array([1, 2, 0, 0]))
    np.savez(b, action_index=np.array([5, 6]), default_index=np.array([5, 0]))
    assert default_accuracy([a, b]) == 0.5                       # 3 of 6
    old = tmp_path / "shard-00002.npz"
    np.savez(old, action_index=np.array([1]))                    # collected before default_index was recorded
    assert math.isnan(default_accuracy([a, old]))
