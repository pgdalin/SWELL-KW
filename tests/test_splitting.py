
import numpy as np
import pandas as pd
import pytest

from cogload_ml.splitting import splitting_cogload

groups = pd.Series(
    [
        "PP1",
        "PP1",
        "PP1",  # positions 0, 1, 2
        "PP2",
        "PP2",
        "PP2",  # positions 3, 4, 5
        "PP3",
        "PP3",
        "PP3",  # positions 6, 7, 8
        "PP4",
        "PP4",
        "PP4",  # positions 9, 10, 11
    ],
    name="PP",
)


def test_loso_no_subject_leakage() -> None:

    splits = splitting_cogload(groups=groups, strategy="loso")

    # Check les doublons

    assert len(splits) == 4

    all_test_idx = []

    for train_idx, test_idx in splits:
        all_test_idx.extend(test_idx)
        test_subjects = set(groups.iloc[test_idx])
        assert len(test_subjects) == 1
        train_subjects = set(groups.iloc[train_idx])
        assert test_subjects.isdisjoint(train_subjects)

    assert np.array_equal(np.sort(all_test_idx), np.arange(len(groups)))


def test_group_kfold_no_subject_leakage() -> None:

    splits = splitting_cogload(groups=groups, strategy="group_kfold", n_splits=2)
    all_test_idx = []
    for train_idx, test_idx in splits:
        all_test_idx.extend(test_idx)
        test_subjects = set(groups.iloc[test_idx])
        train_subjects = set(groups.iloc[train_idx])
        assert train_subjects.isdisjoint(test_subjects)
        assert len(test_subjects) == len(train_subjects)

    assert np.array_equal(np.sort(all_test_idx), np.arange(len(groups)))


# Reverse checks

valid_group = pd.Series(["PP1", "PP2", "PP3"])


# None
def test_splitting_cogload_invalid_group_raises_value_error() -> None:

    with pytest.raises(ValueError):
        splitting_cogload(groups=pd.Series([None, "PP2", "PP3"]), strategy="loso")

    with pytest.raises(ValueError):
        splitting_cogload(groups=pd.Series(["PP1", "PP1"]))

    with pytest.raises(ValueError):
        splitting_cogload(groups=pd.Series([], dtype="str"))


def test_splitting_cogload_raises_value_error_invalid_strategy_n_splits() -> None:
    with pytest.raises(ValueError):
        splitting_cogload(groups=valid_group, strategy="missing_one")

    with pytest.raises(ValueError):
        splitting_cogload(groups=valid_group, strategy="group_kfold", n_splits=4)

    with pytest.raises(ValueError):
        splitting_cogload(groups=valid_group, strategy="group_kfold", n_splits=None)

    with pytest.raises(ValueError):
        splitting_cogload(groups=valid_group, strategy="group_kfold", n_splits=1)

    with pytest.raises(ValueError):
        splitting_cogload(groups=valid_group, strategy="loso", n_splits=2)
