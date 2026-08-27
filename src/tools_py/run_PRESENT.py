"""SOI-bench adapter for PRESENT on one co-profiled spatial slice."""

import gc

import torch

from PRESENT import PRESENT_function
from utils import create_lightweight_adata, set_seed

from spatial_multiomics_common import (
    align_paired_modalities,
    ground_truth_cluster_count,
    restore_primary_obs_names,
    select_rna_and_second_modality,
)


def run_PRESENT(adata, **args_dict):
    seed = int(args_dict["seed"])
    set_seed(seed)

    rna, second, modality, config = select_rna_and_second_modality(adata)
    del adata
    gc.collect()

    rna.var_names_make_unique()
    second.var_names_make_unique()
    rna, second, original_name_map = align_paired_modalities(
        rna, second, modality
    )
    n_clusters = ground_truth_cluster_count(rna)

    model_args = {
        "adata_rna": rna,
        "num_hvg": min(3000, rna.n_vars),
        "nclusters": n_clusters,
        "epochs": int(args_dict.get("epochs", 100)),
        "batch_size": min(int(args_dict.get("batch_size", 320)), rna.n_obs),
        "k_neighbors": min(int(args_dict.get("knn", 6)), rna.n_obs - 1),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "device_id": 0,
    }
    if modality == "atac":
        model_args["adata_atac"] = second
        model_args["peak_min_cells_fraction"] = float(
            args_dict.get("peak_min_cells_fraction", 0.03)
        )
    else:
        model_args["adata_adt"] = second
        model_args["protein_min_cells"] = int(args_dict.get("protein_min_cells", 1))

    result = PRESENT_function(**model_args)
    result = restore_primary_obs_names(result, original_name_map)
    result.obsm["integrated"] = result.obsm["embeddings"].copy()
    result.obs["benchmark_cluster"] = result.obs["LeidenClusters"].copy()

    del rna, second
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return create_lightweight_adata(result, config, args_dict=args_dict)
