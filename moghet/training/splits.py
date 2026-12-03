"""Donor-grouped splits for sample-level classification.

Import ``grouped_train_test_split`` without starting a training run. The
grouping key is the donor ``patient_id`` (TCGA 12-character id). A donor's
tumor and adjacent-normal samples never land on both sides of a split.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def grouped_train_test_split(
    ids: Sequence[str],
    groups: Sequence[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hold out whole donors with ``GroupShuffleSplit``.

    Parameters
    ----------
    ids : sequence of str
        One identifier per sample (the graph key).
    groups : sequence of str
        Donor id for each sample, aligned with ``ids``. No donor id is
        returned in both arrays.
    test_size : float, default=0.2
        Fraction of donors placed in the test split.
    random_state : int, default=42
        Shuffle seed passed to ``GroupShuffleSplit``.

    Returns
    -------
    train_ids, test_ids : np.ndarray
        Sample ids. Donors do not overlap.
    """
    ids_arr, groups_arr = _aligned_ids_and_groups(ids, groups)
    n_groups = len(np.unique(groups_arr))
    if n_groups < 2:
        raise ValueError("grouped_train_test_split needs at least 2 distinct groups")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(np.zeros(len(ids_arr)), groups=groups_arr))
    _assert_groups_disjoint(groups_arr[train_idx], groups_arr[test_idx])
    return ids_arr[train_idx], ids_arr[test_idx]


def grouped_kfold_splits(
    ids: Sequence[str],
    groups: Sequence[str],
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``GroupKFold`` over samples. Each donor is entirely train or validation.

    Sample order is permuted with ``random_state`` before folding so the seed
    changes which donors land in which fold. ``GroupKFold`` itself has no
    ``random_state``.
    """
    ids_arr, groups_arr = _aligned_ids_and_groups(ids, groups)
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    n_groups = len(np.unique(groups_arr))
    if n_groups < n_splits:
        raise ValueError(
            f"GroupKFold needs at least n_splits={n_splits} groups, found {n_groups}"
        )

    order = np.random.RandomState(random_state).permutation(len(ids_arr))
    ids_arr = ids_arr[order]
    groups_arr = groups_arr[order]

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in GroupKFold(n_splits=n_splits).split(
        np.zeros(len(ids_arr)), groups=groups_arr
    ):
        _assert_groups_disjoint(groups_arr[train_idx], groups_arr[val_idx])
        folds.append((ids_arr[train_idx], ids_arr[val_idx]))
    return folds


def prepare_grouped_cv_splits(
    sample_ids: Sequence[str],
    group_ids: Sequence[str],
    n_splits: int,
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, List[Dict[str, List[str]]]]:
    """Held-out donor test set plus grouped train/validation folds.

    The fold dicts use the same keys as survival CV (``train_patient_ids``
    and so on) because those strings are the graph-file keys. For
    classification they are sample ids. Grouping uses ``group_ids`` (donors).

    Returns
    -------
    test_ids : np.ndarray
    fold_splits : list of dict
        Each dict has ``fold``, ``train_patient_ids``, ``val_patient_ids``,
        and ``test_patient_ids``. A donor never appears in more than one of
        train, validation, and test within a fold.
    """
    sample_ids_arr, group_ids_arr = _aligned_ids_and_groups(sample_ids, group_ids)
    id_to_group = {str(sample_id): str(group) for sample_id, group in zip(sample_ids_arr, group_ids_arr)}

    train_val_ids, test_ids = grouped_train_test_split(
        sample_ids_arr,
        group_ids_arr,
        test_size=test_size,
        random_state=random_state,
    )
    train_val_groups = np.array([id_to_group[str(sample_id)] for sample_id in train_val_ids])
    folds = grouped_kfold_splits(
        train_val_ids,
        train_val_groups,
        n_splits=n_splits,
        random_state=random_state,
    )
    test_list = [str(sample_id) for sample_id in test_ids.tolist()]
    test_groups = [id_to_group[sample_id] for sample_id in test_list]

    fold_splits: List[Dict[str, List[str]]] = []
    for fold_idx, (train_ids, val_ids) in enumerate(folds):
        train_list = [str(sample_id) for sample_id in train_ids.tolist()]
        val_list = [str(sample_id) for sample_id in val_ids.tolist()]
        _assert_groups_disjoint(
            [id_to_group[sample_id] for sample_id in train_list],
            test_groups,
        )
        _assert_groups_disjoint(
            [id_to_group[sample_id] for sample_id in val_list],
            test_groups,
        )
        fold_splits.append(
            {
                "fold": fold_idx + 1,
                "train_patient_ids": train_list,
                "val_patient_ids": val_list,
                "test_patient_ids": list(test_list),
            }
        )
    return np.array(test_list), fold_splits


def _aligned_ids_and_groups(
    ids: Sequence[str],
    groups: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    ids_arr = np.asarray([str(value) for value in ids], dtype=object)
    groups_arr = np.asarray([str(value) for value in groups], dtype=object)
    if ids_arr.shape[0] != groups_arr.shape[0]:
        raise ValueError(
            f"ids and groups must have the same length, got {ids_arr.shape[0]} and {groups_arr.shape[0]}"
        )
    if ids_arr.shape[0] == 0:
        raise ValueError("Cannot split an empty id list")
    if len(set(ids_arr.tolist())) != len(ids_arr):
        raise ValueError("ids must be unique")
    if any(group in {"", "nan", "None"} for group in groups_arr.tolist()):
        raise ValueError("group ids contain missing values")
    return ids_arr, groups_arr


def _assert_groups_disjoint(groups_a: Sequence[str], groups_b: Sequence[str]) -> None:
    overlap = set(map(str, groups_a)) & set(map(str, groups_b))
    if overlap:
        preview = ", ".join(sorted(overlap)[:5])
        raise RuntimeError(f"Grouped split leaked donors onto both sides: {preview}")
