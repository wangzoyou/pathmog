#!/usr/bin/env python
"""
Shared single-fold training helpers used by sequential and multi-GPU trainers.

Keep fold training logic here so orchestrators stay thin (DRY).
"""

from __future__ import annotations

import json
import os
import os.path as osp
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader

# Project root on sys.path for package imports
_CURRENT_DIR = osp.dirname(osp.abspath(__file__))
_PROJECT_ROOT = osp.dirname(_CURRENT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from core.data_loader import ClassificationDataset, HierarchicalDataset, hierarchical_collate_fn
from models import HierarchicalGNNModel
from training.engine import evaluate, train_one_epoch
from training.loss import bce_pos_weight_from_labels
from training.verbosity import log


def set_seed(seed: int) -> None:
    """Set RNG seeds for reproducibility within a process."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _to_jsonable(obj: Any) -> Any:
    """Convert nested tuples (e.g. PyG metadata) into JSON-serializable lists."""
    if isinstance(obj, tuple):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, list):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    return obj


_TASKS = ("survival", "classification")


def build_config(
    project_root: str,
    dataset_name: str,
    *,
    seed: int = 42,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-4,
    n_folds: int = 5,
    patience: int = 20,
    smoke_test: bool = False,
    output_suffix: str = "model",
    num_pathways: Optional[int] = None,
    task: str = "survival",
    accumulation_steps: int = 4,
    use_amp: bool = False,
    pos_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Build the training config dict shared by trainers.

    Parameters
    ----------
    output_suffix : str
        Suffix after dataset name in results/<dataset>_<suffix>.
        Classification appends ``_cls`` so it does not overwrite a survival run.
    task : str
        ``survival`` (Cox, default) or ``classification`` (BCE-with-logits).
    accumulation_steps : int
        Gradient accumulation steps. Default 4 matches the previous hardcoded value.
    use_amp : bool
        Enable CUDA automatic mixed precision when True.
    pos_weight : float, optional
        BCE positive-class weight. ``None`` computes ``n_neg / n_pos`` on each
        train fold.
    """
    if task not in _TASKS:
        raise ValueError(
            f"Unknown task {task!r}. Expected one of: {', '.join(_TASKS)}."
        )
    if accumulation_steps < 1:
        raise ValueError(f"accumulation_steps must be >= 1, got {accumulation_steps}")
    if pos_weight is not None:
        pos_weight = float(pos_weight)
        if not np.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("pos_weight must be a positive finite number")

    dataset_dir = dataset_name if task == "survival" else f"{dataset_name}_cls"
    processed_data_dir = osp.join(project_root, "data", "processed", dataset_dir)
    if num_pathways is None:
        with open(osp.join(processed_data_dir, "id_mappings.json"), "r") as f:
            id_mappings = json.load(f)
        num_pathways = len(id_mappings["pathway_id_to_idx"])

    suffix = f"{dataset_name.lower()}_{output_suffix}"
    if task == "classification":
        suffix = f"{suffix}_cls"
    if smoke_test:
        suffix = f"{suffix}_smoke"

    config: Dict[str, Any] = {
        "dataset": dataset_name,
        "task": task,
        "loss": "cox" if task == "survival" else "bce_with_logits",
        "data_path": osp.join(processed_data_dir, "hierarchical_patient_data"),
        "id_mappings_path": osp.join(processed_data_dir, "id_mappings.json"),
        "output_dir": osp.join(project_root, "results", suffix),
        "epochs": 2 if smoke_test else epochs,
        "batch_size": batch_size,
        "lr": lr,
        "n_splits": 2 if smoke_test else n_folds,
        "test_size": 0.2,
        "random_state": seed,
        "accumulation_steps": accumulation_steps,
        "use_amp": bool(use_amp),
        "pos_weight": pos_weight,
        "weight_decay": 0.0,
        "smoke_test": smoke_test,
        "model_params": {
            "num_pathways": num_pathways,
            "pathway_embedding_dim": 8,
            "gnn_hidden_channels": 64,
            "pathway_out_channels": 128,
            "intra_attention_hidden_channels": 128,
            "inter_attention_hidden_channels": 128,
            "clinical_hidden_channels": 32,
            "final_hidden_channels": 64,
            "task": task,
        },
        "early_stopping": {
            "patience": patience if not smoke_test else 2,
            "min_delta": 0.001,
        },
    }
    if task == "survival":
        config["clinical_data_path"] = osp.join(processed_data_dir, "patient_clinical_features.csv")
        config["survival_data_path"] = osp.join(processed_data_dir, "patient_survival.csv")
    else:
        config["sample_labels_path"] = osp.join(processed_data_dir, "sample_labels.csv")
        config["clinical_in_features"] = 1
    return config


def load_aligned_patient_ids(config: Dict[str, Any]) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Load clinical/survival tables and return patient IDs that have graph files.

    Returns
    -------
    all_patient_ids, survival_df, clinical_df
    """
    survival_df = pd.read_csv(config["survival_data_path"], index_col=0)
    clinical_df = pd.read_csv(config["clinical_data_path"], index_col=0)

    common_patients = sorted(list(set(survival_df.index) & set(clinical_df.index)))
    data_files_path = config["data_path"]
    existing_patient_ids = {
        f.replace(".pt", "") for f in os.listdir(data_files_path) if f.endswith(".pt")
    }
    all_patient_ids = np.array([pid for pid in common_patients if pid in existing_patient_ids])

    if config.get("smoke_test"):
        all_patient_ids = all_patient_ids[: min(50, len(all_patient_ids))]

    return all_patient_ids, survival_df, clinical_df


def load_classification_samples(config: Dict[str, Any]) -> pd.DataFrame:
    """Load ``sample_labels.csv`` for samples that have a graph file.

    Does not read ``OS`` or ``OS.time``. Rows are keyed by ``sample_id``.
    ``patient_id`` is the donor id used for grouped splits.

    Returns
    -------
    pd.DataFrame
        Columns ``sample_id``, ``patient_id``, ``label``, ``sample_type``.
    """
    path = config["sample_labels_path"]
    labels = pd.read_csv(path)
    required = ["sample_id", "patient_id", "label", "sample_type"]
    missing = [column for column in required if column not in labels.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}. Expected {required}.")

    labels = labels.loc[:, required].copy()
    if labels["sample_id"].isna().any() or labels["patient_id"].isna().any():
        raise ValueError(f"{path} has missing sample_id or patient_id values")
    if labels["label"].isna().any():
        raise ValueError(f"{path} has missing label values")

    labels["sample_id"] = labels["sample_id"].astype(str)
    labels["patient_id"] = labels["patient_id"].astype(str)
    labels["label"] = labels["label"].astype(float)
    unexpected = sorted(set(labels["label"].unique()) - {0.0, 1.0})
    if unexpected:
        raise ValueError(f"Classification labels must be 0 or 1, found {unexpected}")
    if labels["sample_id"].duplicated().any():
        raise ValueError(f"{path} has duplicate sample_id values")

    existing = {
        filename.replace(".pt", "")
        for filename in os.listdir(config["data_path"])
        if filename.endswith(".pt")
    }
    labels = labels[labels["sample_id"].isin(existing)]
    labels = labels.sort_values("sample_id").reset_index(drop=True)
    if config.get("smoke_test"):
        labels = labels.iloc[: min(50, len(labels))].reset_index(drop=True)
    if labels.empty:
        raise ValueError(f"No classification graphs found in {config['data_path']}")
    return labels


def prepare_cv_splits(
    all_patient_ids: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, List[Dict[str, List[str]]]]:
    """
    Create a held-out test set and K-fold train/val splits on the remainder.

    Returns
    -------
    test_patient_ids : np.ndarray
    fold_splits : list of dicts with keys train/val/test_patient_ids (lists)
                  Length equals config['n_splits']; fold index is 0-based in the list.
    """
    train_val_ids, test_patient_ids = train_test_split(
        all_patient_ids,
        test_size=config["test_size"],
        random_state=config["random_state"],
        shuffle=True,
    )
    kf = KFold(
        n_splits=config["n_splits"],
        shuffle=True,
        random_state=config["random_state"],
    )
    fold_splits: List[Dict[str, List[str]]] = []
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_val_ids)):
        fold_splits.append(
            {
                "fold": fold_idx + 1,
                "train_patient_ids": train_val_ids[train_idx].tolist(),
                "val_patient_ids": train_val_ids[val_idx].tolist(),
                "test_patient_ids": test_patient_ids.tolist(),
            }
        )
    return test_patient_ids, fold_splits


def save_fold_splits(output_dir: str, fold_splits: Sequence[Dict[str, Any]]) -> None:
    """Write split_info.json under each fold_* directory before training starts."""
    for split in fold_splits:
        fold_dir = osp.join(output_dir, f"fold_{split['fold']}")
        os.makedirs(fold_dir, exist_ok=True)
        with open(osp.join(fold_dir, "split_info.json"), "w") as f:
            json.dump(split, f, indent=2)


def load_cv_splits(output_dir: str) -> Optional[List[Dict[str, Any]]]:
    """Load previously saved ``cv_splits.json`` if present (needed for --resume)."""
    path = osp.join(output_dir, "cv_splits.json")
    if not osp.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def fold_is_complete(output_dir: str, fold: int) -> bool:
    """True if this fold already wrote fold_result.json (finished train+test)."""
    return osp.exists(osp.join(output_dir, f"fold_{fold}", "fold_result.json"))


def load_fold_result(output_dir: str, fold: int) -> Optional[Dict[str, Any]]:
    path = osp.join(output_dir, f"fold_{fold}", "fold_result.json")
    if not osp.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def train_one_fold(
    fold: int,
    train_patient_ids: Sequence[str],
    val_patient_ids: Sequence[str],
    test_patient_ids: Sequence[str],
    config: Dict[str, Any],
    device: torch.device,
    *,
    num_workers: int = 0,
    resume: bool = False,
    verbosity: int = 1,
) -> Dict[str, Any]:
    """
    Train and evaluate a single CV fold on ``device``.

    Reloads clinical/survival CSVs from ``config`` paths so worker processes
    do not need large pickled DataFrames.

    With ``resume=True``:
    - skip entirely if ``fold_result.json`` exists
    - otherwise continue from ``checkpoint.pt`` when present
    """
    task = config.get("task", "survival")
    if task == "classification":
        return _train_classification_fold(
            fold=fold,
            train_patient_ids=train_patient_ids,
            val_patient_ids=val_patient_ids,
            test_patient_ids=test_patient_ids,
            config=config,
            device=device,
            num_workers=num_workers,
            resume=resume,
            verbosity=verbosity,
        )
    if task != "survival":
        raise ValueError(
            f"Unknown task {task!r}. Expected 'survival' or 'classification'."
        )

    fold_output_dir = osp.join(config["output_dir"], f"fold_{fold}")
    os.makedirs(fold_output_dir, exist_ok=True)

    if resume and fold_is_complete(config["output_dir"], fold):
        result = load_fold_result(config["output_dir"], fold)
        log(
            verbosity,
            f"[Fold {fold}] Already complete — skipping "
            f"(test C-index={result.get('test_c_index', float('nan')):.4f})",
            min_level=0,
        )
        return result

    set_seed(config["random_state"] + fold)

    survival_df = pd.read_csv(config["survival_data_path"], index_col=0)
    clinical_df = pd.read_csv(config["clinical_data_path"], index_col=0)

    train_patient_ids = np.array(list(train_patient_ids))
    val_patient_ids = np.array(list(val_patient_ids))
    test_patient_ids = np.array(list(test_patient_ids))

    log(
        verbosity,
        f"[Fold {fold}] device={device} | "
        f"train={len(train_patient_ids)} val={len(val_patient_ids)} "
        f"test={len(test_patient_ids)}",
        min_level=0,
    )

    train_clinical_df = clinical_df.loc[train_patient_ids]
    val_clinical_df = clinical_df.loc[val_patient_ids]
    test_clinical_df = clinical_df.loc[test_patient_ids]

    numeric_features = train_clinical_df.select_dtypes(include=np.number).columns.tolist()
    categorical_features = train_clinical_df.select_dtypes(include="object").columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="passthrough",
    )

    train_features = preprocessor.fit_transform(train_clinical_df)
    val_features = preprocessor.transform(val_clinical_df)
    test_features = preprocessor.transform(test_clinical_df)

    train_features_dict = {pid: f for pid, f in zip(train_patient_ids, train_features)}
    val_features_dict = {pid: f for pid, f in zip(val_patient_ids, val_features)}
    test_features_dict = {pid: f for pid, f in zip(test_patient_ids, test_features)}

    # HierarchicalDataset prints on init; silence under quiet/normal
    _stdout = sys.stdout
    if verbosity < 2:
        sys.stdout = open(os.devnull, "w")
    try:
        train_dataset = HierarchicalDataset(
            config["data_path"], train_patient_ids, survival_df, train_features_dict
        )
        val_dataset = HierarchicalDataset(
            config["data_path"], val_patient_ids, survival_df, val_features_dict
        )
        test_dataset = HierarchicalDataset(
            config["data_path"], test_patient_ids, survival_df, test_features_dict
        )
    finally:
        if verbosity < 2:
            sys.stdout.close()
            sys.stdout = _stdout

    # Keep DataLoader workers low: graph loading is I/O-bound and high counts can hang
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=hierarchical_collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=hierarchical_collate_fn,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=hierarchical_collate_fn,
        num_workers=num_workers,
    )

    sample_data = train_dataset[0]["intra_pathway_graphs"][0]
    metadata = sample_data.metadata()
    clinical_in_features = train_features.shape[1]

    fold_params = {
        "metadata": _to_jsonable(metadata),
        "clinical_in_features": int(clinical_in_features),
        **config["model_params"],
    }
    with open(osp.join(fold_output_dir, "model_params.json"), "w") as f:
        json.dump(fold_params, f, indent=2)

    split_info = {
        "fold": fold,
        "train_patient_ids": train_patient_ids.tolist(),
        "val_patient_ids": val_patient_ids.tolist(),
        "test_patient_ids": test_patient_ids.tolist(),
        "device": str(device),
    }
    with open(osp.join(fold_output_dir, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    model = HierarchicalGNNModel(
        metadata=metadata,
        clinical_in_features=clinical_in_features,
        **config["model_params"],
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    start_epoch = 0
    best_val_c_index = 0.0
    best_val_auc = 0.5
    best_epoch = -1
    early_stopping_counter = 0

    checkpoint_file = osp.join(fold_output_dir, "checkpoint.pt")
    best_model_file = osp.join(fold_output_dir, "best_model.pt")
    use_amp = bool(config.get("use_amp", False))
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None

    if resume and osp.exists(checkpoint_file):
        checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_val_c_index = float(checkpoint["best_val_c_index"])
        best_val_auc = float(checkpoint["best_val_auc"])
        best_epoch = int(checkpoint["best_epoch"])
        early_stopping_counter = int(checkpoint["early_stopping_counter"])
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        log(
            verbosity,
            f"[Fold {fold}] Resumed from epoch {start_epoch} "
            f"(best val C-index={best_val_c_index:.4f} @ epoch {best_epoch})",
            min_level=0,
        )

    for epoch in range(start_epoch, config["epochs"]):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config["accumulation_steps"],
            verbosity=verbosity,
            use_amp=use_amp,
            scaler=scaler,
        )
        val_results = evaluate(model, val_loader, device, verbosity=verbosity)
        val_c_index = val_results["c_index"]
        val_auc = val_results["auc"]

        log(
            verbosity,
            f"[Fold {fold}] Epoch {epoch + 1:03d}/{config['epochs']:03d} | "
            f"Loss: {train_loss:.4f} | Val C-Index: {val_c_index:.4f} | Val AUC: {val_auc:.4f}",
            min_level=1,
        )

        if val_c_index > best_val_c_index + config["early_stopping"]["min_delta"]:
            best_val_c_index = val_c_index
            best_val_auc = val_auc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_file)
            log(
                verbosity,
                f"[Fold {fold}] Saved best model "
                f"(Epoch {best_epoch}, C-Index: {best_val_c_index:.4f})",
                min_level=1,
            )
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= config["early_stopping"]["patience"]:
                log(
                    verbosity,
                    f"[Fold {fold}] Early stopping at epoch {epoch + 1}",
                    min_level=0,
                )
                break

        # Persist after every epoch so a killed session can resume.
        # Keys stay the same when AMP is off. The scaler is stored only for --amp.
        checkpoint_payload = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_c_index": best_val_c_index,
            "best_val_auc": best_val_auc,
            "best_epoch": best_epoch,
            "early_stopping_counter": early_stopping_counter,
        }
        if scaler is not None:
            checkpoint_payload["scaler_state_dict"] = scaler.state_dict()
        torch.save(checkpoint_payload, checkpoint_file)

    if not osp.exists(best_model_file):
        # Never improved: fall back to last checkpoint weights
        log(
            verbosity,
            f"[Fold {fold}] No best_model.pt; using last checkpoint for test",
            min_level=0,
        )
        torch.save(model.state_dict(), best_model_file)

    model.load_state_dict(torch.load(best_model_file, map_location=device, weights_only=False))
    test_results = evaluate(
        model, test_loader, device, return_predictions=True, verbosity=verbosity
    )
    test_c_index = test_results["c_index"]
    test_auc = test_results["auc"]

    if "predictions" in test_results:
        predictions_df = pd.DataFrame(
            {
                "patient_id": test_patient_ids,
                "risk_score": test_results["predictions"]["risk_scores"],
                "survival_time": test_results["predictions"]["survival_times"],
                "event": test_results["predictions"]["events"],
            }
        )
        predictions_df.to_csv(osp.join(fold_output_dir, "test_predictions.csv"), index=False)

    result = {
        "fold": fold,
        "device": str(device),
        "best_validation_c_index": float(best_val_c_index),
        "best_validation_auc": float(best_val_auc),
        "test_c_index": float(test_c_index),
        "test_auc": float(test_auc),
        "best_epoch": int(best_epoch),
    }
    with open(osp.join(fold_output_dir, "fold_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    log(
        verbosity,
        f"[Fold {fold}] Done | Test C-Index: {test_c_index:.4f} | AUC: {test_auc:.4f}",
        min_level=0,
    )
    return result


def _train_classification_fold(
    fold: int,
    train_patient_ids: Sequence[str],
    val_patient_ids: Sequence[str],
    test_patient_ids: Sequence[str],
    config: Dict[str, Any],
    device: torch.device,
    *,
    num_workers: int = 0,
    resume: bool = False,
    verbosity: int = 1,
) -> Dict[str, Any]:
    """Train one classification fold. Labels come from sample_labels.csv.

    ``train_patient_ids`` are sample ids (graph keys). Donor ids in the label
    file are not required at train time because the split is already grouped.
    Clinical features are ``[1, 1]`` zeros. There is no C-index.
    """
    fold_output_dir = osp.join(config["output_dir"], f"fold_{fold}")
    os.makedirs(fold_output_dir, exist_ok=True)

    if resume and fold_is_complete(config["output_dir"], fold):
        result = load_fold_result(config["output_dir"], fold)
        log(
            verbosity,
            f"[Fold {fold}] Already complete — skipping "
            f"({format_test_metrics(result)})",
            min_level=0,
        )
        return result

    set_seed(config["random_state"] + fold)

    train_ids = [str(sample_id) for sample_id in train_patient_ids]
    val_ids = [str(sample_id) for sample_id in val_patient_ids]
    test_ids = [str(sample_id) for sample_id in test_patient_ids]
    if not train_ids or not val_ids or not test_ids:
        raise ValueError(f"Fold {fold} has an empty train, validation, or test split")

    labels_df = load_classification_samples(config).set_index("sample_id")
    for split_name, split_ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        missing = [sample_id for sample_id in split_ids if sample_id not in labels_df.index]
        if missing:
            preview = ", ".join(missing[:5])
            raise KeyError(f"Fold {fold} {split_name} ids missing from sample_labels.csv: {preview}")

    train_labels = labels_df.reindex(train_ids)["label"].to_numpy(dtype=float)
    if config.get("pos_weight") is not None:
        pos_weight = float(config["pos_weight"])
        pos_weight_source = "override"
    else:
        pos_weight = bce_pos_weight_from_labels(train_labels)
        pos_weight_source = "train_fold_counts"
    n_pos = int(np.sum(train_labels >= 0.5))
    n_neg = int(train_labels.shape[0] - n_pos)
    use_amp = bool(config.get("use_amp", False))

    log(
        verbosity,
        f"[Fold {fold}] device={device} task=classification | "
        f"train={len(train_ids)} (pos={n_pos}, neg={n_neg}) "
        f"val={len(val_ids)} test={len(test_ids)} | "
        f"pos_weight={pos_weight:.4f} ({pos_weight_source}) | "
        f"amp={use_amp} accumulation_steps={config['accumulation_steps']}",
        min_level=0,
    )

    labels_by_sample = labels_df["label"].to_dict()
    donor_by_sample = labels_df["patient_id"].astype(str).to_dict()

    _stdout = sys.stdout
    if verbosity < 2:
        sys.stdout = open(os.devnull, "w")
    try:
        train_dataset = ClassificationDataset(
            config["data_path"], train_ids, labels_by_sample, donor_by_sample
        )
        val_dataset = ClassificationDataset(
            config["data_path"], val_ids, labels_by_sample, donor_by_sample
        )
        test_dataset = ClassificationDataset(
            config["data_path"], test_ids, labels_by_sample, donor_by_sample
        )
    finally:
        if verbosity < 2:
            sys.stdout.close()
            sys.stdout = _stdout

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=hierarchical_collate_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=hierarchical_collate_fn,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=hierarchical_collate_fn,
        num_workers=num_workers,
    )

    first_package = train_dataset[0]
    if not first_package.get("intra_pathway_graphs"):
        raise ValueError(f"Sample {train_ids[0]} has no intra_pathway_graphs")
    metadata = first_package["intra_pathway_graphs"][0].metadata()
    clinical_in_features = int(first_package["clinical_features"].shape[-1])

    fold_params = {
        "metadata": _to_jsonable(metadata),
        "clinical_in_features": clinical_in_features,
        **config["model_params"],
    }
    with open(osp.join(fold_output_dir, "model_params.json"), "w") as f:
        json.dump(fold_params, f, indent=2)

    split_info = {
        "fold": fold,
        "task": "classification",
        "train_patient_ids": train_ids,
        "val_patient_ids": val_ids,
        "test_patient_ids": test_ids,
        "device": str(device),
        "pos_weight": pos_weight,
        "pos_weight_source": pos_weight_source,
    }
    with open(osp.join(fold_output_dir, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    model = HierarchicalGNNModel(
        metadata=metadata,
        clinical_in_features=clinical_in_features,
        **config["model_params"],
    ).to(device)
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=float(config.get("weight_decay", 0.0)),
    )

    start_epoch = 0
    best_val_auroc = 0.0
    best_val_auprc = float("nan")
    best_val_balanced_accuracy = float("nan")
    best_epoch = -1
    early_stopping_counter = 0
    checkpoint_file = osp.join(fold_output_dir, "checkpoint.pt")
    best_model_file = osp.join(fold_output_dir, "best_model.pt")
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == "cuda" else None

    if resume and osp.exists(checkpoint_file):
        checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        best_val_auroc = float(checkpoint["best_val_auroc"])
        best_val_auprc = float(checkpoint["best_val_auprc"])
        best_val_balanced_accuracy = float(checkpoint["best_val_balanced_accuracy"])
        best_epoch = int(checkpoint["best_epoch"])
        early_stopping_counter = int(checkpoint["early_stopping_counter"])
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        log(
            verbosity,
            f"[Fold {fold}] Resumed from epoch {start_epoch} "
            f"(best val AUROC={best_val_auroc:.4f} @ epoch {best_epoch})",
            min_level=0,
        )

    for epoch in range(start_epoch, config["epochs"]):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            config["accumulation_steps"],
            verbosity=verbosity,
            task="classification",
            pos_weight=pos_weight,
            use_amp=use_amp,
            scaler=scaler,
        )
        val_results = evaluate(
            model, val_loader, device, verbosity=verbosity, task="classification"
        )
        val_auroc = float(val_results["auroc"])
        val_auprc = float(val_results["auprc"])
        val_balanced_accuracy = float(val_results["balanced_accuracy"])
        log(
            verbosity,
            f"[Fold {fold}] Epoch {epoch + 1:03d}/{config['epochs']:03d} | "
            f"Loss: {train_loss:.4f} | Val AUROC: {val_auroc:.4f} | "
            f"Val AUPRC: {val_auprc:.4f} | Val BalAcc: {val_balanced_accuracy:.4f}",
            min_level=1,
        )

        min_delta = config["early_stopping"]["min_delta"]
        if np.isfinite(val_auroc) and val_auroc > best_val_auroc + min_delta:
            best_val_auroc = val_auroc
            best_val_auprc = val_auprc
            best_val_balanced_accuracy = val_balanced_accuracy
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_file)
            log(
                verbosity,
                f"[Fold {fold}] Saved best model "
                f"(Epoch {best_epoch}, AUROC: {best_val_auroc:.4f})",
                min_level=1,
            )
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
            if early_stopping_counter >= config["early_stopping"]["patience"]:
                log(
                    verbosity,
                    f"[Fold {fold}] Early stopping at epoch {epoch + 1}",
                    min_level=0,
                )
                break

        checkpoint_payload = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_auroc": best_val_auroc,
            "best_val_auprc": best_val_auprc,
            "best_val_balanced_accuracy": best_val_balanced_accuracy,
            "best_epoch": best_epoch,
            "early_stopping_counter": early_stopping_counter,
            "pos_weight": pos_weight,
            "task": "classification",
        }
        if scaler is not None:
            checkpoint_payload["scaler_state_dict"] = scaler.state_dict()
        torch.save(checkpoint_payload, checkpoint_file)

    if not osp.exists(best_model_file):
        log(
            verbosity,
            f"[Fold {fold}] No best_model.pt; using last checkpoint for test",
            min_level=0,
        )
        torch.save(model.state_dict(), best_model_file)

    model.load_state_dict(torch.load(best_model_file, map_location=device, weights_only=False))
    test_results = evaluate(
        model,
        test_loader,
        device,
        return_predictions=True,
        verbosity=verbosity,
        task="classification",
    )
    _write_classification_predictions(
        fold_output_dir, test_results, test_ids, labels_df
    )

    result = {
        "fold": fold,
        "task": "classification",
        "device": str(device),
        "pos_weight": float(pos_weight),
        "pos_weight_source": pos_weight_source,
        "best_validation_auroc": float(best_val_auroc),
        "best_validation_auprc": float(best_val_auprc),
        "best_validation_balanced_accuracy": float(best_val_balanced_accuracy),
        "test_auroc": float(test_results["auroc"]),
        "test_auprc": float(test_results["auprc"]),
        "test_balanced_accuracy": float(test_results["balanced_accuracy"]),
        "best_epoch": int(best_epoch),
    }
    with open(osp.join(fold_output_dir, "fold_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    log(
        verbosity,
        f"[Fold {fold}] Done | {format_test_metrics(result)}",
        min_level=0,
    )
    return result


def _write_classification_predictions(fold_output_dir, test_results, test_ids, labels_df) -> None:
    predictions = test_results.get("predictions")
    if not predictions:
        return
    logits = np.asarray(predictions["logits"], dtype=float).reshape(-1)
    probabilities = np.asarray(predictions["probabilities"], dtype=float).reshape(-1)
    labels = np.asarray(predictions["labels"], dtype=float).reshape(-1)
    pred_ids = [str(sample_id) for sample_id in predictions.get("patient_ids", [])]
    if len(pred_ids) != len(logits):
        if len(logits) == len(test_ids):
            pred_ids = list(test_ids)
        else:
            raise RuntimeError(
                "Classification predictions are not aligned with sample ids "
                f"({len(pred_ids)} ids, {len(logits)} logits)"
            )
    donor_ids = [
        str(labels_df.loc[sample_id, "patient_id"]) if sample_id in labels_df.index else ""
        for sample_id in pred_ids
    ]
    pd.DataFrame(
        {
            "sample_id": pred_ids,
            "patient_id": donor_ids,
            "label": labels,
            "logit": logits,
            "probability": probabilities,
        }
    ).to_csv(osp.join(fold_output_dir, "test_predictions.csv"), index=False)


def format_test_metrics(result: Dict[str, Any]) -> str:
    """One-line test metric summary. Classification has no C-index."""
    if result is None:
        return "no result"
    if "test_c_index" in result:
        return f"test C-index={float(result['test_c_index']):.4f}"
    return (
        f"test AUROC={float(result.get('test_auroc', float('nan'))):.4f} "
        f"AUPRC={float(result.get('test_auprc', float('nan'))):.4f} "
        f"balanced_acc={float(result.get('test_balanced_accuracy', float('nan'))):.4f}"
    )


def aggregate_cv_results(
    output_dir: str,
    n_splits: int,
    dataset: str,
    seed: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Collect per-fold results and write summary + aggregated predictions."""
    if config.get("task", "survival") == "classification":
        return _aggregate_classification_results(output_dir, n_splits, dataset, seed, config)

    fold_results: List[Dict[str, Any]] = []
    test_c_indices: List[float] = []
    test_aucs: List[float] = []

    for fold in range(1, n_splits + 1):
        result_path = osp.join(output_dir, f"fold_{fold}", "fold_result.json")
        if not osp.exists(result_path):
            print(f"Warning: missing {result_path}")
            continue
        with open(result_path, "r") as f:
            result = json.load(f)
        fold_results.append(result)
        test_c_indices.append(result["test_c_index"])
        test_aucs.append(result["test_auc"])

    mean_c = float(np.mean(test_c_indices)) if test_c_indices else float("nan")
    std_c = float(np.std(test_c_indices)) if test_c_indices else float("nan")
    mean_auc = float(np.mean(test_aucs)) if test_aucs else float("nan")
    std_auc = float(np.std(test_aucs)) if test_aucs else float("nan")

    summary = {
        "dataset": dataset,
        "seed": seed,
        "cross_validation_summary": {
            "mean_test_c_index": mean_c,
            "std_test_c_index": std_c,
            "all_test_c_indices": test_c_indices,
            "mean_test_auc": mean_auc,
            "std_test_auc": std_auc,
            "all_test_aucs": test_aucs,
        },
        "fold_details": fold_results,
        "config": config,
    }
    with open(osp.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    all_predictions = []
    for fold in range(1, n_splits + 1):
        pred_path = osp.join(output_dir, f"fold_{fold}", "test_predictions.csv")
        if osp.exists(pred_path):
            fold_preds = pd.read_csv(pred_path)
            fold_preds["fold"] = fold
            all_predictions.append(fold_preds)

    if all_predictions:
        combined = pd.concat(all_predictions, ignore_index=True)
        combined.to_csv(osp.join(output_dir, "all_test_predictions.csv"), index=False)
        avg = (
            combined.groupby("patient_id")
            .agg(
                {
                    "risk_score": "mean",
                    "survival_time": "first",
                    "event": "first",
                    "fold": lambda x: ",".join(map(str, sorted(x))),
                }
            )
            .reset_index()
        )
        avg.to_csv(osp.join(output_dir, "averaged_test_predictions.csv"), index=False)
        avg[["patient_id", "risk_score"]].to_csv(
            osp.join(output_dir, "all_patients_predictions.csv"), index=False
        )

    return summary


def _aggregate_classification_results(
    output_dir: str,
    n_splits: int,
    dataset: str,
    seed: int,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Mean AUROC, AUPRC, and balanced accuracy. No C-index."""
    metric_names = ("test_auroc", "test_auprc", "test_balanced_accuracy")
    collected = {name: [] for name in metric_names}
    fold_results: List[Dict[str, Any]] = []

    for fold in range(1, n_splits + 1):
        result_path = osp.join(output_dir, f"fold_{fold}", "fold_result.json")
        if not osp.exists(result_path):
            print(f"Warning: missing {result_path}")
            continue
        with open(result_path, "r") as handle:
            result = json.load(handle)
        fold_results.append(result)
        for name in metric_names:
            collected[name].append(float(result[name]))

    def _mean_std(values: List[float]) -> Tuple[float, float]:
        if not values:
            return float("nan"), float("nan")
        array = np.asarray(values, dtype=float)
        return float(np.nanmean(array)), float(np.nanstd(array))

    mean_auroc, std_auroc = _mean_std(collected["test_auroc"])
    mean_auprc, std_auprc = _mean_std(collected["test_auprc"])
    mean_bal, std_bal = _mean_std(collected["test_balanced_accuracy"])
    summary = {
        "dataset": dataset,
        "task": "classification",
        "seed": seed,
        "cross_validation_summary": {
            "mean_test_auroc": mean_auroc,
            "std_test_auroc": std_auroc,
            "all_test_aurocs": collected["test_auroc"],
            "mean_test_auprc": mean_auprc,
            "std_test_auprc": std_auprc,
            "all_test_auprcs": collected["test_auprc"],
            "mean_test_balanced_accuracy": mean_bal,
            "std_test_balanced_accuracy": std_bal,
            "all_test_balanced_accuracies": collected["test_balanced_accuracy"],
        },
        "fold_details": fold_results,
        "config": config,
    }
    with open(osp.join(output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    all_predictions = []
    for fold in range(1, n_splits + 1):
        pred_path = osp.join(output_dir, f"fold_{fold}", "test_predictions.csv")
        if osp.exists(pred_path):
            fold_preds = pd.read_csv(pred_path)
            fold_preds["fold"] = fold
            all_predictions.append(fold_preds)
    if all_predictions:
        combined = pd.concat(all_predictions, ignore_index=True)
        combined.to_csv(osp.join(output_dir, "all_test_predictions.csv"), index=False)
        averaged = (
            combined.groupby("sample_id")
            .agg(
                {
                    "patient_id": "first",
                    "label": "first",
                    "logit": "mean",
                    "probability": "mean",
                    "fold": lambda folds: ",".join(map(str, sorted(set(folds)))),
                }
            )
            .reset_index()
        )
        averaged.to_csv(osp.join(output_dir, "averaged_test_predictions.csv"), index=False)
        averaged[["sample_id", "probability"]].to_csv(
            osp.join(output_dir, "all_samples_predictions.csv"), index=False
        )
    return summary
