#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Prepare TCGA sample-level graphs for tumor vs adjacent-normal classification.

Solid Tissue Normal samples are adjacent normals from tumor-bearing TCGA
donors, not population healthy controls. Label 1 is Primary Tumor
(malignant). Label 0 is Solid Tissue Normal. Metastatic samples and every
other sample_type are dropped.

Run from the ``moghet/`` directory::

    python -m data_processing.prepare_classification --dataset BRCA
    python -m data_processing.prepare_classification --dataset PRAD

Survival preparation still collapses barcodes to ``TCGA-XX-XXXX`` in
``data_preparation.py``. This script keeps the sample barcode
``TCGA-XX-XXXX-YY`` (vial and analyte suffixes stripped) and stores the
12-character patient id only for grouped splits.

Gene channels on each pathway graph match the survival builder:
expression, CNV, mutation. ``clinical_features`` is a ``[1, 1]`` tensor of
zeros. Stage, Gleason, PSA, and similar fields are omitted because they
exist mainly on tumors and would leak the label.

Output layout under ``<project>/moghet/data/processed/<DATASET>_cls``:

- ``sample_labels.csv`` with columns ``sample_id``, ``patient_id``, ``label``,
  ``sample_type``
- ``sample_gene_expression.csv``, ``sample_gene_mutation.csv``,
  ``sample_gene_cnv.csv`` aligned to those samples (index ``sample_id``).
  Missing mutation or CNV samples are 0
- ``hierarchical_patient_data/<sample_id>.pt`` dict keys ``patient_id``
  (the sample id), ``donor_id`` (``TCGA-XX-XXXX``), ``intra_pathway_graphs``,
  ``clinical_features``
"""

from __future__ import annotations

import argparse
import gzip
import logging
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Exact Xena phenotype strings. Anything else, including metastatic, is dropped.
LABEL_BY_SAMPLE_TYPE = {
    "Primary Tumor": 1,
    "Solid Tissue Normal": 0,
}

SAMPLE_LABEL_COLUMNS = ["sample_id", "patient_id", "label", "sample_type"]

# Same stack order as HierarchicalGraphBuilder.generate_and_save_hierarchical_data
# and HierarchicalOmicsModulation: column 0 expression, 1 CNV, 2 mutation.
OMICS_CHANNEL_ORDER = ("expression", "cnv", "mutation")

ADJACENT_NORMAL_NOTE = (
    "Solid Tissue Normal samples are adjacent normals from tumor-bearing "
    "TCGA donors, not population healthy controls."
)

# Mirrors DataPreparation folder names. Kept here so the survival path is unchanged.
_RAW_FOLDER_BY_DATASET = {
    "COAD": "Colon",
    "KIRC": "Kidney",
    "OV": "Ovarian",
    "SKCM": "SKCM",
    "LIHC": "liver",
    "LUSC": "LUSC",
    "STAD": "STAD",
    "UCEC": "UCEC",
    "HNSC": "HNSC",
    "PAAD": "PAAD",
    "LGG": "LGG",
}

_SAMPLE_TYPE_KEYS = ("sample_type", "_sample_type", "sampletype")
_SAMPLE_ID_KEYS = ("sample_id", "sampleid", "sample", "bcr_sample_barcode")
_SAMPLE_CODE_RE = re.compile(r"(\d{2})")


def moghet_dir() -> Path:
    """Return the ``moghet/`` package directory."""
    return Path(__file__).resolve().parent.parent


def project_root() -> Path:
    """Return the repository root (parent of ``moghet/``)."""
    return moghet_dir().parent


def default_output_dir(dataset: str) -> Path:
    """Return ``<project>/moghet/data/processed/<DATASET>_cls``."""
    dataset = dataset.strip().upper()
    return project_root() / "moghet" / "data" / "processed" / f"{dataset}_cls"


def default_raw_dir(dataset: str) -> Path:
    """Return the cohort directory under ``moghet/data/raw``."""
    dataset = dataset.strip().upper()
    folder = _RAW_FOLDER_BY_DATASET.get(dataset, dataset)
    return moghet_dir() / "data" / "raw" / folder


def standardize_sample_id(barcode: object) -> str:
    """Reduce a TCGA aliquot barcode to the sample id ``TCGA-XX-XXXX-YY``.

    Vial and analyte suffixes are removed (``01A`` and ``01A-11R-...`` become
    ``01``). Primary tumor (``-01``) and adjacent normal (``-11``) stay
    distinct. This does not collapse to the 3-token patient id.

    Parameters
    ----------
    barcode : object
        Raw TCGA barcode or an already shortened sample id.

    Returns
    -------
    str
        Four-token sample id when ``barcode`` is a TCGA aliquot, otherwise
        the stripped original text.
    """
    if barcode is None or (isinstance(barcode, float) and np.isnan(barcode)):
        return ""
    text = str(barcode).strip()
    if text.lower() in {"", "nan", "none"}:
        return ""
    if "." in text:
        text = text.split(".", 1)[0]
    if text.startswith("TCGA_"):
        text = "TCGA-" + text[5:]
    parts = text.split("-")
    if len(parts) >= 4 and parts[0] == "TCGA":
        code_match = _SAMPLE_CODE_RE.match(parts[3])
        code = code_match.group(1) if code_match else parts[3][:2]
        return f"{parts[0]}-{parts[1]}-{parts[2]}-{code}"
    return text


def patient_id_from_sample(sample_id: object) -> str:
    """Return the donor id ``TCGA-XX-XXXX`` (first three barcode tokens).

    The same donor is shared by that donor's primary tumor and adjacent
    normal. Callers use it only to group splits.

    Parameters
    ----------
    sample_id : object
        Sample id or a longer TCGA barcode.

    Returns
    -------
    str
        Twelve-character patient id for a standard TCGA barcode.
    """
    text = str(sample_id).strip() if sample_id is not None else ""
    if "." in text:
        text = text.split(".", 1)[0]
    parts = text.split("-")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])
    return text


def sample_type_to_label(sample_type: object) -> Optional[int]:
    """Map a Xena ``sample_type`` string to 1, 0, or None if it is dropped.

    Parameters
    ----------
    sample_type : object
        Phenotype value such as ``Primary Tumor`` or ``Solid Tissue Normal``.

    Returns
    -------
    int or None
        1 for primary tumor, 0 for adjacent normal, None for every other type.
    """
    if sample_type is None or (isinstance(sample_type, float) and np.isnan(sample_type)):
        return None
    return LABEL_BY_SAMPLE_TYPE.get(str(sample_type).strip())


def find_sample_type_column(columns: Sequence[object]) -> str:
    """Return the clinical column that holds Xena sample-type labels."""
    normalized = {str(column).strip().lower().replace(" ", "_"): column for column in columns}
    for key in _SAMPLE_TYPE_KEYS:
        if key in normalized:
            return str(normalized[key])
    preview = [str(column) for column in list(columns)[:30]]
    raise KeyError(
        "Clinical matrix has no sample_type column. "
        f"Looked for {_SAMPLE_TYPE_KEYS}. First columns: {preview}"
    )


def _sample_id_series(clinical: pd.DataFrame) -> pd.Series:
    """Use the index when it holds TCGA barcodes, otherwise a sample-id column."""
    index_text = pd.Series(clinical.index.astype(str), index=clinical.index)
    if index_text.str.startswith("TCGA").any():
        return index_text
    normalized = {str(column).strip().lower().replace(" ", "_"): column for column in clinical.columns}
    for key in _SAMPLE_ID_KEYS:
        if key in normalized:
            column = normalized[key]
            return clinical[column].astype(str)
    return index_text


def build_sample_labels(clinical: pd.DataFrame) -> pd.DataFrame:
    """Build the classification label table from a sample-level clinical matrix.

    Solid Tissue Normal rows are adjacent normals from tumor-bearing TCGA
    donors, not population healthy controls. Metastatic and every other
    ``sample_type`` are dropped. Duplicate sample ids after vial stripping
    keep the first row; a later row with a different label is ignored.

    Parameters
    ----------
    clinical : pandas.DataFrame
        Clinical matrix indexed by sample barcode, with a ``sample_type`` column.

    Returns
    -------
    pandas.DataFrame
        Columns ``sample_id``, ``patient_id``, ``label``, ``sample_type``,
        sorted by ``sample_id``.
    """
    sample_type_column = find_sample_type_column(clinical.columns)
    raw_ids = _sample_id_series(clinical)
    labels_by_sample: Dict[str, int] = {}
    type_by_sample: Dict[str, str] = {}
    for raw_id, sample_type in zip(raw_ids.tolist(), clinical[sample_type_column].tolist()):
        sample_id = standardize_sample_id(raw_id)
        if not sample_id or "/" in sample_id or "\\" in sample_id:
            continue
        label = sample_type_to_label(sample_type)
        if label is None:
            continue
        if sample_id in labels_by_sample:
            if labels_by_sample[sample_id] != label:
                logger.warning(
                    "Sample %s has conflicting labels (%s vs %s); keeping the first.",
                    sample_id,
                    labels_by_sample[sample_id],
                    label,
                )
            continue
        labels_by_sample[sample_id] = label
        type_by_sample[sample_id] = str(sample_type).strip()

    records = [
        {
            "sample_id": sample_id,
            "patient_id": patient_id_from_sample(sample_id),
            "label": int(label),
            "sample_type": type_by_sample[sample_id],
        }
        for sample_id, label in labels_by_sample.items()
    ]
    labels = pd.DataFrame(records, columns=SAMPLE_LABEL_COLUMNS)
    if labels.empty:
        observed = clinical[sample_type_column].astype(str).value_counts().head(12)
        raise ValueError(
            "No Primary Tumor or Solid Tissue Normal samples were found. "
            f"Observed sample_type counts:\n{observed.to_string()}"
        )
    labels = labels.sort_values("sample_id").reset_index(drop=True)
    labels["label"] = labels["label"].astype(int)
    return labels


def select_samples_with_expression(
    labels: pd.DataFrame,
    expression_ids: Iterable[object],
) -> pd.DataFrame:
    """Keep labeled samples that have an expression row.

    Parameters
    ----------
    labels : pandas.DataFrame
        Output of :func:`build_sample_labels`.
    expression_ids : iterable
        Sample ids present in the expression matrix.

    Returns
    -------
    pandas.DataFrame
        Label rows whose ``sample_id`` is in ``expression_ids``.
    """
    available = {standardize_sample_id(sample_id) for sample_id in expression_ids}
    available.discard("")
    kept = labels[labels["sample_id"].isin(available)].copy()
    dropped = len(labels) - len(kept)
    if dropped:
        logger.info("Dropped %d labeled samples with no expression.", dropped)
    if kept.empty:
        raise ValueError("Expression is required, and no labeled sample has an expression row.")
    return kept.sort_values("sample_id").reset_index(drop=True)


def placeholder_clinical_features():
    """Return the leakage-free clinical placeholder, shape ``[1, 1]`` of zeros."""
    import torch

    return torch.zeros((1, 1), dtype=torch.float32)


def build_sample_data_package(
    sample_id: str,
    donor_id: str,
    intra_pathway_graphs: list,
    clinical_features=None,
) -> dict:
    """Assemble one sample package for ``hierarchical_patient_data/<sample_id>.pt``.

    ``patient_id`` is the sample id so existing loaders, which open
    ``{patient_id}.pt``, find the file. ``donor_id`` is the 12-character
    patient id used for grouped splits.

    Parameters
    ----------
    sample_id : str
        ``TCGA-XX-XXXX-YY``.
    donor_id : str
        ``TCGA-XX-XXXX``.
    intra_pathway_graphs : list
        Pathway ``HeteroData`` objects for this sample.
    clinical_features : torch.Tensor, optional
        Defaults to a ``[1, 1]`` float tensor of zeros.

    Returns
    -------
    dict
        Keys ``patient_id``, ``donor_id``, ``intra_pathway_graphs``,
        ``clinical_features``.
    """
    if clinical_features is None:
        clinical_features = placeholder_clinical_features()
    return {
        "patient_id": sample_id,
        "donor_id": donor_id,
        "intra_pathway_graphs": intra_pathway_graphs,
        "clinical_features": clinical_features,
    }


def assemble_pathway_graph(
    structure: Mapping,
    pathway_idx: int,
    expr_vals: np.ndarray,
    cnv_vals: np.ndarray,
    mut_vals: np.ndarray,
):
    """Build one intra-pathway graph, or None when every channel is missing.

    Feature columns are expression, CNV, then mutation. NaN measurements,
    including a missing mutation or CNV sample, become 0.

    Parameters
    ----------
    structure : mapping
        One entry from ``HierarchicalGraphBuilder.pathway_structures``.
    pathway_idx : int
        Index into the builder's pathway id map.
    expr_vals, cnv_vals, mut_vals : numpy.ndarray
        One value per gene in ``structure['genes']``.

    Returns
    -------
    torch_geometric.data.HeteroData or None
        None when expression, CNV, and mutation are all NaN.
    """
    import torch
    from torch_geometric.data import HeteroData

    expr_vals = np.asarray(expr_vals, dtype=float)
    cnv_vals = np.asarray(cnv_vals, dtype=float)
    mut_vals = np.asarray(mut_vals, dtype=float)
    if expr_vals.shape != cnv_vals.shape or expr_vals.shape != mut_vals.shape:
        raise ValueError("Expression, CNV, and mutation vectors must share a gene axis.")
    if int(structure["num_genes"]) != int(expr_vals.shape[0]):
        raise ValueError("Pathway num_genes does not match the omics vector length.")
    if np.isnan(expr_vals).all() and np.isnan(cnv_vals).all() and np.isnan(mut_vals).all():
        return None

    features = np.stack([expr_vals, cnv_vals, mut_vals], axis=1)
    graph = HeteroData()
    graph["gene"].x = torch.tensor(np.nan_to_num(features, nan=0.0), dtype=torch.float32)
    graph["gene"].num_nodes = int(structure["num_genes"])
    for edge_type, edge_index in structure.get("edge_indices", {}).items():
        graph[edge_type].edge_index = edge_index
    graph.pathway_idx = torch.tensor([int(pathway_idx)], dtype=torch.long)
    return graph


def dataset_config(dataset: str) -> dict:
    """Return the Xena filenames for ``dataset``.

    Known cohorts come from ``DATASET_CONFIGS``. Other cohorts, including
    PRAD, use the same filename pattern.
    """
    from data_processing.data_preparation import DATASET_CONFIGS

    dataset = dataset.strip().upper()
    if dataset in DATASET_CONFIGS:
        return dict(DATASET_CONFIGS[dataset])
    logger.info(
        "Dataset %s is not in DATASET_CONFIGS; using the standard Xena filenames.",
        dataset,
    )
    return {
        "expression_file": "HiSeqV2",
        "mutation_file": f"{dataset}_mc3_gene_level.txt",
        "cnv_file": "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes",
        "clinical_file": f"TCGA.{dataset}.sampleMap_{dataset}_clinicalMatrix",
    }


def _unique_names(names: Iterable[str]) -> List[str]:
    unique: List[str] = []
    seen = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def _candidate_names(dataset: str, config: Mapping[str, str]) -> Dict[str, List[str]]:
    return {
        "expression": _unique_names([
            config["expression_file"],
            f"TCGA.{dataset}.HiSeqV2",
            "HiSeqV2",
        ]),
        "mutation": _unique_names([
            config["mutation_file"],
            f"{dataset}_mc3_gene_level.txt",
        ]),
        "cnv": _unique_names([
            config["cnv_file"],
            f"TCGA.{dataset}.Gistic2_thresholded",
            "Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes",
            "Gistic2_CopyNumber_Gistic2_all_data_by_genes",
        ]),
        "clinical": _unique_names([
            config["clinical_file"],
            f"TCGA.{dataset}.sampleMap_{dataset}_clinicalMatrix",
            f"TCGA.{dataset}.clinicalMatrix",
            f"{dataset}_clinicalMatrix",
        ]),
    }


def _first_existing(directory: Path, names: Sequence[str]) -> Optional[Path]:
    for name in names:
        plain = directory / name
        if plain.exists() and plain.is_file():
            return plain
        compressed = directory / f"{name}.gz"
        if compressed.exists() and compressed.is_file():
            return compressed
    return None


def resolve_input_files(dataset: str, raw_dir: Path) -> Dict[str, Optional[Path]]:
    """Locate clinical and omics files inside ``raw_dir``."""
    names = _candidate_names(dataset, dataset_config(dataset))
    found = {key: _first_existing(raw_dir, candidates) for key, candidates in names.items()}
    if found["clinical"] is None:
        raise FileNotFoundError(
            f"No clinical matrix for {dataset} in {raw_dir}. Tried: {names['clinical']}"
        )
    if found["expression"] is None:
        raise FileNotFoundError(
            f"Expression is required. No expression file for {dataset} in {raw_dir}. "
            f"Tried: {names['expression']}"
        )
    for optional in ("mutation", "cnv"):
        if found[optional] is None:
            logger.warning(
                "No %s file for %s in %s. Those features will be zeros. Tried: %s",
                optional,
                dataset,
                raw_dir,
                names[optional],
            )
    return found


def resolve_kegg_dir(raw_dir: Path) -> Path:
    """Find the shared KEGG directory used by survival preparation."""
    candidates = [
        raw_dir / "kegg_data",
        raw_dir.parent / "kegg_data",
        moghet_dir() / "data" / "raw" / "kegg_data",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        "KEGG directory not found. Looked in: " + ", ".join(str(path) for path in candidates)
    )


def _read_table(path: Path, index_col: Optional[int] = 0) -> pd.DataFrame:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
    separator = "\t" if header.count("\t") >= header.count(",") else ","
    return pd.read_csv(path, sep=separator, index_col=index_col, low_memory=False)


def load_omics_matrix(path: Path) -> pd.DataFrame:
    """Load a genes-by-samples table and return samples-by-genes with sample ids.

    Parameters
    ----------
    path : pathlib.Path
        Xena expression, mutation, or CNV matrix.

    Returns
    -------
    pandas.DataFrame
        Index is ``TCGA-XX-XXXX-YY``. Columns are gene symbols.
    """
    frame = _read_table(path, index_col=0).transpose()
    frame.index = pd.Index([standardize_sample_id(sample_id) for sample_id in frame.index])
    frame = frame[frame.index != ""]
    frame.columns = pd.Index([str(gene).strip() for gene in frame.columns])
    duplicate_samples = int(frame.index.duplicated().sum())
    if duplicate_samples:
        logger.warning(
            "%s has %d duplicate sample ids after barcode shortening; keeping the first.",
            path.name,
            duplicate_samples,
        )
        frame = frame[~frame.index.duplicated(keep="first")]
    if frame.columns.has_duplicates:
        frame = frame.loc[:, ~frame.columns.duplicated(keep="first")]
    return frame.apply(pd.to_numeric, errors="coerce")


def load_kegg_annotations(kegg_dir: Path):
    """Parse KEGG with ``DataPreparation.parse_kegg_pathways`` (no ID collapse)."""
    from data_processing.data_preparation import DataPreparation

    parser = DataPreparation.__new__(DataPreparation)
    parser.kegg_data_dir = Path(kegg_dir)
    parser.pathway_info = {}
    parser.gene_info = {}
    parser.gene_gene_relations = []
    parser.gene_pathway_relations = []
    parser.gene_id_to_symbol = {}
    parser.gene_symbol_to_id = {}
    DataPreparation.parse_kegg_pathways(parser)
    if not parser.gene_pathway_relations:
        raise ValueError(f"No gene-pathway relations were parsed from {kegg_dir}.")
    return parser


def _relation_frames(parser, expression_genes: Iterable[str]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Filter KEGG relations to genes that also appear in expression."""
    kegg_symbols = {str(symbol) for symbol in parser.gene_info.keys()}
    shared = set(str(gene) for gene in expression_genes) & kegg_symbols

    gene_pathway = pd.DataFrame(parser.gene_pathway_relations)
    gene_pathway["gene_id"] = gene_pathway["gene_id"].astype(str)
    gene_pathway["pathway_id"] = gene_pathway["pathway_id"].astype(str)
    gene_pathway = gene_pathway[gene_pathway["gene_id"].isin(shared)].copy()

    if parser.gene_gene_relations:
        gene_gene = pd.DataFrame(parser.gene_gene_relations)
        gene_gene["source_gene"] = gene_gene["source_gene"].astype(str)
        gene_gene["target_gene"] = gene_gene["target_gene"].astype(str)
        gene_gene["relation_type"] = gene_gene["relation_type"].fillna("interacts_with").astype(str)
        gene_gene = gene_gene[
            gene_gene["source_gene"].isin(shared) & gene_gene["target_gene"].isin(shared)
        ].copy()
    else:
        gene_gene = pd.DataFrame(columns=["source_gene", "target_gene", "relation_type"])

    if gene_pathway.empty:
        raise ValueError("No KEGG pathway genes were found in the expression matrix.")
    genes = sorted(set(gene_pathway["gene_id"].astype(str)))
    return gene_pathway, gene_gene, genes


def precompute_pathway_structures(output_dir: Path, dataset: str, parser, genes: Sequence[str], gene_pathway, gene_gene):
    """Run ``HierarchicalGraphBuilder.precompute_pathway_structures``.

    ``HierarchicalGraphBuilder.__init__`` deletes any existing
    ``hierarchical_patient_data`` directory. This helper skips that
    constructor and only fills the attributes the pathway-structure method
    reads, so a survival output directory is never touched.
    """
    from data_processing.build_hetero_graph import HierarchicalGraphBuilder

    builder = HierarchicalGraphBuilder.__new__(HierarchicalGraphBuilder)
    builder.input_path = str(output_dir)
    builder.output_path = str(output_dir)
    builder.dataset_name = dataset
    builder.pathway_structures = {}
    builder.gene_pathway_relations = gene_pathway
    builder.gene_gene_relations = gene_gene
    pathway_ids = sorted(
        str(pathway_id)
        for pathway_id in parser.pathway_info.keys()
        if str(pathway_id) not in {"ID", "id", "Id"}
    )
    # Include pathways that only appear in the relation table.
    pathway_ids = sorted(set(pathway_ids) | set(gene_pathway["pathway_id"].astype(str)))
    builder.pathway_id_to_idx = {pathway_id: index for index, pathway_id in enumerate(pathway_ids)}
    builder.gene_id_to_idx = {gene: index for index, gene in enumerate(genes)}
    if not builder.precompute_pathway_structures():
        raise RuntimeError("Pathway structure precomputation failed.")
    if not builder.pathway_structures:
        raise RuntimeError("No pathway had at least two genes in the expression overlap.")
    return builder


def _align_matrix(
    frame: Optional[pd.DataFrame],
    sample_ids: Sequence[str],
    genes: Sequence[str],
) -> pd.DataFrame:
    """Reindex to ``sample_ids`` by ``genes``, leaving missing entries as NaN."""
    if frame is None:
        return pd.DataFrame(np.nan, index=list(sample_ids), columns=list(genes), dtype=float)
    aligned = frame.reindex(index=list(sample_ids), columns=list(genes))
    return aligned.apply(pd.to_numeric, errors="coerce")


def _graphs_for_sample(
    builder,
    gene_positions: Dict[str, Dict[str, np.ndarray]],
    expression: np.ndarray,
    cnv: np.ndarray,
    mutation: np.ndarray,
    row_index: int,
) -> list:
    graphs = []
    for pathway_id, structure in builder.pathway_structures.items():
        positions = gene_positions[pathway_id]
        graph = assemble_pathway_graph(
            structure,
            builder.pathway_id_to_idx[pathway_id],
            expression[row_index, positions],
            cnv[row_index, positions],
            mutation[row_index, positions],
        )
        if graph is not None:
            graphs.append(graph)
    return graphs


def write_sample_graphs(
    builder,
    labels: pd.DataFrame,
    expression: pd.DataFrame,
    cnv: pd.DataFrame,
    mutation: pd.DataFrame,
    output_dir: Path,
) -> List[str]:
    """Write ``hierarchical_patient_data/<sample_id>.pt`` packages.

    Returns
    -------
    list of str
        Sample ids that received at least one pathway graph.
    """
    import torch
    from tqdm import tqdm

    graph_dir = output_dir / "hierarchical_patient_data"
    if graph_dir.exists():
        shutil.rmtree(graph_dir)
    graph_dir.mkdir(parents=True, exist_ok=True)

    genes = list(expression.columns)
    gene_index = {gene: index for index, gene in enumerate(genes)}
    gene_positions = {
        pathway_id: np.asarray([gene_index[gene] for gene in structure["genes"]], dtype=int)
        for pathway_id, structure in builder.pathway_structures.items()
    }
    expression_values = expression.to_numpy(dtype=float)
    cnv_values = cnv.to_numpy(dtype=float)
    mutation_values = mutation.to_numpy(dtype=float)

    saved: List[str] = []
    sample_ids = labels["sample_id"].tolist()
    donors = labels["patient_id"].tolist()
    for row_index, (sample_id, donor_id) in enumerate(
        tqdm(list(zip(sample_ids, donors)), desc="Sample pathway graphs")
    ):
        graphs = _graphs_for_sample(
            builder,
            gene_positions,
            expression_values,
            cnv_values,
            mutation_values,
            row_index,
        )
        if not graphs:
            logger.warning("Sample %s produced no pathway graphs and was skipped.", sample_id)
            continue
        package = build_sample_data_package(sample_id, donor_id, graphs)
        torch.save(package, graph_dir / f"{sample_id}.pt")
        saved.append(sample_id)
    if not saved:
        raise RuntimeError("No sample produced a pathway graph.")
    logger.info("Wrote %d sample graphs to %s", len(saved), graph_dir)
    return saved


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    table = frame.copy()
    table.index.name = "sample_id"
    table.to_csv(path)


def write_outputs(
    output_dir: Path,
    labels: pd.DataFrame,
    expression: pd.DataFrame,
    cnv: pd.DataFrame,
    mutation: pd.DataFrame,
) -> None:
    """Write ``sample_labels.csv`` and the sample-aligned omics tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    label_path = output_dir / "sample_labels.csv"
    ordered = labels.loc[:, SAMPLE_LABEL_COLUMNS].copy()
    ordered["label"] = ordered["label"].astype(int)
    ordered.to_csv(label_path, index=False)
    logger.info("%s", ADJACENT_NORMAL_NOTE)
    logger.info("Wrote %d rows to %s", len(ordered), label_path)

    _write_table(expression, output_dir / "sample_gene_expression.csv")
    _write_table(mutation.fillna(0.0), output_dir / "sample_gene_mutation.csv")
    _write_table(cnv.fillna(0.0), output_dir / "sample_gene_cnv.csv")


def prepare_classification(
    dataset: str,
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
) -> Path:
    """Build sample-level labels, aligned omics, and pathway graphs.

    Parameters
    ----------
    dataset : str
        TCGA cohort code, for example ``BRCA`` or ``PRAD``.
    raw_dir : pathlib.Path, optional
        Directory that contains this cohort's Xena files. Defaults to
        ``moghet/data/raw/<cohort>``.
    output_dir : pathlib.Path, optional
        Defaults to ``<project>/moghet/data/processed/<DATASET>_cls``.

    Returns
    -------
    pathlib.Path
        The output directory.
    """
    dataset = dataset.strip().upper()
    if not dataset:
        raise ValueError("dataset is required.")
    cohort_dir = Path(raw_dir) if raw_dir is not None else default_raw_dir(dataset)
    destination = Path(output_dir) if output_dir is not None else default_output_dir(dataset)
    if (destination / "patient_survival.csv").exists() and not destination.name.endswith("_cls"):
        raise ValueError(
            f"{destination} contains patient_survival.csv. Classification prep writes "
            "to a separate <DATASET>_cls directory and does not overwrite survival outputs."
        )
    logger.info("Classification prep for %s", dataset)
    logger.info("Raw cohort directory: %s", cohort_dir)
    logger.info("Output directory: %s", destination)
    logger.info("%s", ADJACENT_NORMAL_NOTE)

    files = resolve_input_files(dataset, cohort_dir)
    clinical = _read_table(files["clinical"], index_col=0)
    labels = build_sample_labels(clinical)

    expression = load_omics_matrix(files["expression"])
    labels = select_samples_with_expression(labels, expression.index)
    mutation = load_omics_matrix(files["mutation"]) if files["mutation"] is not None else None
    cnv = load_omics_matrix(files["cnv"]) if files["cnv"] is not None else None

    kegg = load_kegg_annotations(resolve_kegg_dir(cohort_dir))
    gene_pathway, gene_gene, genes = _relation_frames(kegg, expression.columns)
    logger.info(
        "Using %d pathway genes present in both KEGG and expression.",
        len(genes),
    )

    sample_ids = labels["sample_id"].tolist()
    expression = _align_matrix(expression, sample_ids, genes)
    mutation_aligned = _align_matrix(mutation, sample_ids, genes)
    cnv_aligned = _align_matrix(cnv, sample_ids, genes)

    builder = precompute_pathway_structures(
        destination, dataset, kegg, genes, gene_pathway, gene_gene
    )
    saved_ids = write_sample_graphs(
        builder, labels, expression, cnv_aligned, mutation_aligned, destination
    )
    saved_set = set(saved_ids)
    labels = labels[labels["sample_id"].isin(saved_set)].reset_index(drop=True)
    keep_index = labels["sample_id"].tolist()
    expression = expression.loc[keep_index]
    mutation_aligned = mutation_aligned.loc[keep_index]
    cnv_aligned = cnv_aligned.loc[keep_index]
    write_outputs(destination, labels, expression, cnv_aligned, mutation_aligned)

    n_tumor = int((labels["label"] == 1).sum())
    n_normal = int((labels["label"] == 0).sum())
    logger.info(
        "Finished %s classification prep: %d primary tumors, %d adjacent normals, %d donors.",
        dataset,
        n_tumor,
        n_normal,
        labels["patient_id"].nunique(),
    )
    return destination


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for ``python -m data_processing.prepare_classification``."""
    parser = argparse.ArgumentParser(
        description=(
            "Prepare TCGA tumor vs adjacent-normal classification data. "
            "Solid Tissue Normal samples are adjacent normals, not population healthy controls."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="TCGA cohort code, for example BRCA or PRAD.",
    )
    parser.add_argument(
        "--raw-dir",
        default=None,
        help=(
            "Directory containing this cohort's clinical matrix and omics files. "
            "Default: moghet/data/raw/<cohort>."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory. Default: <project>/moghet/data/processed/<DATASET>_cls, "
            "where <project> is the parent of moghet/."
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    prepare_classification(
        args.dataset,
        raw_dir=Path(args.raw_dir) if args.raw_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
