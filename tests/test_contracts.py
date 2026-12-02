import numpy as np

from freshflow.contracts import (
    HIST,
    HORIZON,
    SHAPES,
    TEST_ORIGIN,
    TRAIN_ORIGINS,
    VAL_ORIGIN,
    classify_shapes,
    hist_slice,
    target_slice,
)


def _day(hours_out):
    d = np.zeros(16, bool)
    d[list(hours_out)] = True
    return d


def test_classify_shapes():
    days = np.stack(
        [
            _day([]),
            _day(range(10, 16)),
            _day(range(16)),
            _day([0, 1, 2]),
            _day([5, 6, 7]),
            _day([2, 3, 9, 15]),
        ]
    )
    got = classify_shapes(days)
    want = [-1] + [
        SHAPES.index(s) for s in ("end_block", "whole_day", "start_block", "interior_block", "several_blocks")
    ]
    assert got.tolist() == want


def test_windows_do_not_leak():
    last_train_target = max(TRAIN_ORIGINS) + HORIZON
    assert last_train_target < VAL_ORIGIN + 1
    assert target_slice(VAL_ORIGIN) == slice(83, 90)
    assert hist_slice(TEST_ORIGIN) == slice(62, 90)
    assert hist_slice(min(TRAIN_ORIGINS)).start == 0 and HIST == 28
