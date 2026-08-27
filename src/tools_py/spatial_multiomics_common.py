"""Shared input handling for newly integrated within-slice multi-omics tools."""

from __future__ import annotations

from typing import Dict, Tuple

import anndata
import pandas as pd


def select_rna_and_second_modality(
    adata: anndata.AnnData,
) -> Tuple[anndata.AnnData, anndata.AnnData, str, dict]:
    """Select RNA plus raw-peak ATAC or ADT without silently substituting GAM."""
    config = adata.uns["config"]
    datasets = adata.uns["dataset"]

    if not bool(config.get("multiomics_one_slice", False)):
        raise ValueError(
            "This adapter is restricted to SOI-bench within-slice inputs "
            "(config['multiomics_one_slice'] must be true)."
        )
    if "rna" not in datasets:
        raise ValueError("The tool requires an 'rna' modality.")

    available = [name for name in ("atac", "adt") if name in datasets]
    if len(available) != 1:
        raise ValueError(
            "Expected exactly one supported second modality ('atac' raw peaks or "
            f"'adt'); found {available}. GAM is not a substitute for raw ATAC peaks."
        )

    modality = available[0]
    return datasets["rna"].copy(), datasets[modality].copy(), modality, config


def _canonical_obs_name(name: str, modality: str) -> str:
    text = str(name)
    for prefix in (f"{modality}_", f"{modality}-"):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def align_paired_modalities(
    rna: anndata.AnnData,
    second: anndata.AnnData,
    second_modality: str,
) -> Tuple[anndata.AnnData, anndata.AnnData, Dict[str, str]]:
    """Align paired spots by removing only the known modality prefix."""
    rna_canonical = [_canonical_obs_name(name, "rna") for name in rna.obs_names]
    second_canonical = [
        _canonical_obs_name(name, second_modality) for name in second.obs_names
    ]

    if len(set(rna_canonical)) != len(rna_canonical):
        raise ValueError("RNA spot IDs are not unique after removing the modality prefix.")
    if len(set(second_canonical)) != len(second_canonical):
        raise ValueError(
            f"{second_modality.upper()} spot IDs are not unique after removing the "
            "modality prefix."
        )

    second_position = {name: i for i, name in enumerate(second_canonical)}
    rna_positions = [
        i for i, name in enumerate(rna_canonical) if name in second_position
    ]
    if not rna_positions:
        raise ValueError(
            f"RNA and {second_modality.upper()} have no paired spot IDs after "
            "modality-prefix normalization."
        )

    shared_names = [rna_canonical[i] for i in rna_positions]
    second_positions = [second_position[name] for name in shared_names]
    original_rna_names = [str(rna.obs_names[i]) for i in rna_positions]

    rna = rna[rna_positions].copy()
    second = second[second_positions].copy()
    shared_index = pd.Index(shared_names)
    rna.obs_names = shared_index
    second.obs_names = shared_index.copy()

    original_name_map = dict(zip(shared_names, original_rna_names))
    return rna, second, original_name_map


def restore_primary_obs_names(
    adata: anndata.AnnData, original_name_map: Dict[str, str]
) -> anndata.AnnData:
    """Restore RNA-prefixed IDs and the original order of surviving spots."""
    missing = [name for name in adata.obs_names if str(name) not in original_name_map]
    if missing:
        raise ValueError(
            "The method returned spot IDs that cannot be mapped to the input RNA: "
            f"{missing[:3]}"
        )
    returned_names = {str(name) for name in adata.obs_names}
    ordered_names = [
        name for name in original_name_map if name in returned_names
    ]
    adata = adata[ordered_names].copy()
    adata.obs_names = [original_name_map[str(name)] for name in adata.obs_names]
    return adata


def ground_truth_cluster_count(adata: anndata.AnnData) -> int:
    if "Ground Truth" not in adata.obs:
        raise ValueError("Missing required adata.obs['Ground Truth'] labels.")
    labels = adata.obs["Ground Truth"].dropna().astype(str)
    labels = labels[~labels.str.lower().isin({"nan", "none", "na"})]
    n_clusters = int(labels.nunique())
    if n_clusters < 2:
        raise ValueError(
            f"At least two non-missing Ground Truth clusters are required; got {n_clusters}."
        )
    return n_clusters
