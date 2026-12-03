"""CPU tests for sample ids, classification config, BCE, and grouped splits."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

MOGHET = Path(__file__).resolve().parents[1] / "moghet"
if str(MOGHET) not in sys.path:
    sys.path.insert(0, str(MOGHET))

from data_processing.prepare_classification import (  # noqa: E402
    patient_id_from_sample,
    standardize_sample_id,
)
from models.hierarchical_model import HierarchicalGNNModel  # noqa: E402
from training.fold_train import build_config  # noqa: E402
from training.loss import bce_logits_loss  # noqa: E402
from training.splits import grouped_train_test_split, prepare_grouped_cv_splits  # noqa: E402


def test_sample_id_keeps_tumor_and_normal_and_shares_donor():
    tumor = standardize_sample_id("TCGA-XX-XXXX-01A-11R-A123-07")
    normal = standardize_sample_id("TCGA-XX-XXXX-11A-02R-A123-13")
    assert tumor == "TCGA-XX-XXXX-01"
    assert normal == "TCGA-XX-XXXX-11"
    assert tumor != normal

    short_tumor = standardize_sample_id("TCGA-XX-XXXX-01")
    short_normal = standardize_sample_id("TCGA-XX-XXXX-11")
    assert short_tumor == "TCGA-XX-XXXX-01"
    assert short_normal == "TCGA-XX-XXXX-11"

    donor_tumor = patient_id_from_sample(tumor)
    donor_normal = patient_id_from_sample(normal)
    assert donor_tumor == "TCGA-XX-XXXX"
    assert donor_normal == "TCGA-XX-XXXX"
    assert donor_tumor == donor_normal
    assert len(donor_tumor) == 12
    assert len(patient_id_from_sample("TCGA-XX-XXXX-01")) == 12
    assert len(patient_id_from_sample("TCGA-XX-XXXX-11")) == 12


def test_build_config_classification_and_unknown_task(tmp_path):
    cfg = build_config(
        str(tmp_path),
        "BRCA",
        task="classification",
        num_pathways=2,
        output_suffix="unit",
    )
    assert cfg["task"] == "classification"
    assert cfg["loss"] == "bce_with_logits"
    assert cfg["model_params"]["task"] == "classification"
    assert cfg["model_params"]["gnn_hidden_channels"] == 64
    assert cfg["clinical_in_features"] == 1
    assert cfg["sample_labels_path"].endswith("BRCA_cls/sample_labels.csv")
    assert "survival_data_path" not in cfg
    assert cfg["output_dir"].endswith("brca_unit_cls")

    survival = build_config(
        str(tmp_path),
        "BRCA",
        num_pathways=2,
        output_suffix="unit",
    )
    assert survival["task"] == "survival"
    assert survival["loss"] == "cox"
    assert survival["model_params"]["task"] == "survival"
    assert "sample_labels_path" not in survival

    with pytest.raises(ValueError, match="Unknown task"):
        build_config(str(tmp_path), "BRCA", task="regression", num_pathways=2)


def test_classification_head_bce_is_finite_on_cpu():
    torch.manual_seed(0)
    metadata = (["gene"], [("gene", "to", "gene")])
    model = HierarchicalGNNModel(
        gnn_hidden_channels=4,
        pathway_out_channels=4,
        metadata=metadata,
        num_pathways=2,
        pathway_embedding_dim=4,
        intra_attention_hidden_channels=4,
        inter_attention_hidden_channels=4,
        clinical_in_features=1,
        clinical_hidden_channels=4,
        final_hidden_channels=4,
        dropout_rate=0.0,
        task="classification",
    )
    model.train()
    assert model.task == "classification"
    assert hasattr(model, "classification_head")
    assert not hasattr(model, "survival_head")

    fusion = torch.randn(5, 4 + 4)
    logits = model.classification_head(fusion)
    assert logits.shape == (5, 1)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    loss = bce_logits_loss(logits, labels, pos_weight=2.0)
    assert loss.shape == torch.Size([])
    assert bool(torch.isfinite(loss))
    loss.backward()
    weight_grad = model.classification_head[0].weight.grad
    assert weight_grad is not None
    assert bool(torch.isfinite(weight_grad).all())


def _paired_samples(n_donors: int):
    sample_ids = []
    patient_ids = []
    for index in range(n_donors):
        donor = f"TCGA-A1-{index:04d}"
        sample_ids.append(f"{donor}-01")
        patient_ids.append(donor)
        sample_ids.append(f"{donor}-11")
        patient_ids.append(donor)
    return sample_ids, patient_ids


def _groups_of(sample_ids, patient_ids, selected):
    donor_of = {sample_id: donor for sample_id, donor in zip(sample_ids, patient_ids)}
    return {donor_of[str(sample_id)] for sample_id in selected}


def test_grouped_splits_keep_each_donor_on_one_side():
    sample_ids, patient_ids = _paired_samples(12)
    train_ids, test_ids = grouped_train_test_split(
        sample_ids,
        patient_ids,
        test_size=0.25,
        random_state=0,
    )
    train_donors = _groups_of(sample_ids, patient_ids, train_ids)
    test_donors = _groups_of(sample_ids, patient_ids, test_ids)
    assert train_donors.isdisjoint(test_donors)
    assert train_donors
    assert test_donors

    _, folds = prepare_grouped_cv_splits(
        sample_ids,
        patient_ids,
        n_splits=3,
        test_size=0.2,
        random_state=0,
    )
    assert len(folds) == 3
    for fold in folds:
        train_groups = _groups_of(sample_ids, patient_ids, fold["train_patient_ids"])
        val_groups = _groups_of(sample_ids, patient_ids, fold["val_patient_ids"])
        test_groups = _groups_of(sample_ids, patient_ids, fold["test_patient_ids"])
        assert train_groups.isdisjoint(val_groups)
        assert train_groups.isdisjoint(test_groups)
        assert val_groups.isdisjoint(test_groups)
        for donor in train_groups | val_groups | test_groups:
            tumor = f"{donor}-01"
            normal = f"{donor}-11"
            sides = []
            if tumor in fold["train_patient_ids"] or normal in fold["train_patient_ids"]:
                sides.append("train")
            if tumor in fold["val_patient_ids"] or normal in fold["val_patient_ids"]:
                sides.append("val")
            if tumor in fold["test_patient_ids"] or normal in fold["test_patient_ids"]:
                sides.append("test")
            assert sides == [sides[0]]
