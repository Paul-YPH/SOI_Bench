"""SOI-bench adapter for MultiSP on one co-profiled spatial slice."""

from __future__ import annotations

import gc

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import PCA

from multisp.model import MultiSP

from clustering import clustering
from utils import create_lightweight_adata, set_seed

from spatial_multiomics_common import (
    align_paired_modalities,
    restore_primary_obs_names,
    select_rna_and_second_modality,
)


def _validate_raw_counts(adata, modality):
    values = adata.X.data if sparse.issparse(adata.X) else np.asarray(adata.X)
    if values.size and not np.isfinite(values).all():
        raise ValueError(f"MultiSP {modality} input contains non-finite values.")
    if values.size and float(values.min()) < 0:
        raise ValueError(
            f"MultiSP requires non-negative raw {modality} counts."
        )


def _official_profile(dataset, modality, args_dict):
    """Select the closest profile exposed by the official MultiSP tutorials."""
    name = str(dataset or "").strip().lower().replace("_", "")
    if modality == "adt":
        return {
            "data_type": str(args_dict.get("data_type", "10x")),
            "modality_type": "RNA and Protein",
            "decoder_type2": str(args_dict.get("decoder_type2", "MSE")),
            "lamda": float(args_dict.get("lamda", 0.2)),
        }

    is_misar = name in {"misarseq", "d49"}
    return {
        "data_type": str(
            args_dict.get(
                "data_type",
                "MISAR_seq" if is_misar else "Spatial_ATAC_RNA_seq",
            )
        ),
        "modality_type": "RNA and ATAC",
        "decoder_type2": str(
            args_dict.get("decoder_type2", "ZIP" if is_misar else "MSE")
        ),
        "lamda": float(args_dict.get("lamda", 0.0)),
    }


def run_MultiSP(adata, dataset=None, **args_dict):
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
    if rna.n_obs <= 20:
        raise ValueError(
            "MultiSP requires more than 20 paired spots because its official "
            "feature graph uses 20 neighbors."
        )
    if "spatial" not in rna.obsm:
        raise ValueError("MultiSP requires RNA coordinates in adata.obsm['spatial'].")

    _validate_raw_counts(rna, "RNA")
    _validate_raw_counts(second, modality.upper())

    n_neighbors = min(int(args_dict.get("knn", 3)), rna.n_obs - 1)
    if n_neighbors < 1:
        raise ValueError("MultiSP KNN construction requires at least two spots.")

    profile = _official_profile(dataset, modality, args_dict)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MultiSP(
        data={"adata_omics1": rna, "adata_omics2": second},
        lamda=profile["lamda"],
        ad_weight=float(args_dict.get("ad_weight", 0.1)),
        k_neighbors=n_neighbors,
        data_type=profile["data_type"],
        device=device,
        random_seed=seed,
        modality_type=profile["modality_type"],
        decoder_type1=str(args_dict.get("decoder_type1", "ZINB")),
        decoder_type2=profile["decoder_type2"],
    )
    if "pre_epochs" in args_dict:
        model.pre_epoch = int(args_dict["pre_epochs"])
    if "epochs" in args_dict:
        model.epoch = int(args_dict["epochs"])

    result, _ = model.train()
    embedding = np.asarray(result.obsm["MultiSP"], dtype=np.float32)
    result.obsm["integrated"] = embedding

    n_components = min(20, result.n_obs - 1, embedding.shape[1])
    result.obsm["MultiSP_pca"] = PCA(
        n_components=n_components,
        random_state=seed,
    ).fit_transform(embedding)
    cluster_method = str(args_dict.get("clust", "mclust"))
    result = clustering(
        result,
        use_rep="MultiSP_pca",
        label_key="Ground Truth",
        method=cluster_method,
        mclust_version="2",
    )
    result.obs["benchmark_cluster"] = result.obs[cluster_method].copy()
    result = restore_primary_obs_names(result, original_name_map)

    for key in (
        "count",
        "normalized",
        "feat",
        "adj_spatial",
        "adj_combined",
        "denoised_expr",
    ):
        result.obsm.pop(key, None)

    del rna, second, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return create_lightweight_adata(result, config, args_dict=args_dict)
