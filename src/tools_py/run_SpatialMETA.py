"""SOI-bench adapter for SpatialMETA on one co-profiled spatial slice."""

from __future__ import annotations

from copy import deepcopy
import gc

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import spatialmeta as smt
import torch

from spatial_multiomics_common import (
    align_paired_modalities,
    restore_primary_obs_names,
)
from utils import create_lightweight_adata, set_seed


def _select_modalities(adata):
    config = deepcopy(adata.uns["config"])
    datasets = adata.uns["dataset"]

    if not bool(config.get("multiomics_one_slice", False)):
        raise ValueError(
            "SpatialMETA is restricted to SOI-bench within-slice inputs."
        )
    if bool(config.get("multiomics_cross_slice", False)):
        raise ValueError(
            "SpatialMETA does not use the cross-slice benchmark branch."
        )
    if "rna" not in datasets:
        raise ValueError("SpatialMETA requires an 'rna' modality.")

    has_atac = "atac" in datasets
    has_adt = "adt" in datasets
    if has_atac == has_adt:
        raise ValueError(
            "SpatialMETA expects exactly one target combination: RNA+ATAC or RNA+ADT."
        )

    if has_atac:
        if "gam" not in datasets:
            raise ValueError(
                "SpatialMETA represents ATAC with its gene activity matrix; "
                "the required 'gam' modality is missing."
            )
        second_modality = "gam"
    else:
        second_modality = "adt"

    return (
        datasets["rna"].copy(),
        datasets[second_modality].copy(),
        second_modality,
        config,
    )


def _require_nonnegative(adata, modality):
    values = adata.X.data if sparse.issparse(adata.X) else np.asarray(adata.X)
    if values.size and (not np.isfinite(values).all() or values.min() < 0):
        raise ValueError(
            f"SpatialMETA requires finite, non-negative raw {modality.upper()} input."
        )


def _select_spatial_features(adata, n_top):
    n_top = min(int(n_top), adata.n_vars)
    if n_top < 1:
        raise ValueError("No features remain for spatial feature selection.")
    if adata.n_vars <= n_top:
        return adata.copy()

    normalized = adata.copy()
    sc.pp.normalize_total(normalized, target_sum=1e4)
    smt.pp.spatial_variable(
        normalized,
        n_top_variable=n_top,
        add_key="spatialmeta_variable",
    )
    selected = normalized.var_names[normalized.var["spatialmeta_variable"]]
    if len(selected) < 1:
        raise ValueError("SpatialMETA selected no spatially variable features.")
    return adata[:, selected].copy()


def _normalize_gam(gam):
    sc.pp.normalize_total(gam, target_sum=1e4)
    sc.pp.log1p(gam)


def _clr_by_spot(adt):
    if sparse.issparse(adt.X):
        values = adt.X.tocsr().astype(np.float32)
        denominators = np.exp(
            np.asarray(values.log1p().sum(axis=1)).ravel() / values.shape[1]
        )
        values.data /= np.repeat(denominators, values.getnnz(axis=1))
        np.log1p(values.data, out=values.data)
        adt.X = values
    else:
        values = np.asarray(adt.X, dtype=np.float32)
        denominators = np.exp(
            np.log1p(values).sum(axis=1, keepdims=True) / values.shape[1]
        )
        adt.X = np.log1p(values / denominators)


def _as_csr32(values):
    if sparse.issparse(values):
        return values.tocsr().astype(np.float32)
    return sparse.csr_matrix(np.asarray(values, dtype=np.float32))


def _build_joint(rna, second, second_modality):
    joint_x = sparse.hstack(
        [_as_csr32(second.X), _as_csr32(rna.X)],
        format="csr",
        dtype=np.float32,
    )
    joint_var = pd.DataFrame(
        {
            "type": ["SM"] * second.n_vars + ["ST"] * rna.n_vars,
            "source_modality": [second_modality] * second.n_vars
            + ["rna"] * rna.n_vars,
        },
        index=[f"{second_modality}:{name}" for name in second.var_names]
        + [f"rna:{name}" for name in rna.var_names],
    )
    return smt.AnnDataJointSMST(
        X=joint_x,
        obs=rna.obs.copy(),
        var=joint_var,
        obsm={key: np.asarray(value).copy() for key, value in rna.obsm.items()},
    )


def run_SpatialMETA(adata, **args_dict):
    seed = int(args_dict["seed"])
    set_seed(seed)

    rna, second, second_modality, config = _select_modalities(adata)
    del adata
    gc.collect()

    rna.var_names_make_unique()
    second.var_names_make_unique()
    rna, second, original_name_map = align_paired_modalities(
        rna,
        second,
        second_modality,
    )
    _require_nonnegative(rna, "rna")
    _require_nonnegative(second, second_modality)

    min_cells = min(int(args_dict.get("min_cells", 10)), rna.n_obs)
    sc.pp.filter_genes(rna, min_cells=min_cells)
    sc.pp.filter_genes(second, min_cells=1)
    rna = _select_spatial_features(rna, int(args_dict.get("n_hvg", 2500)))

    if second_modality == "gam":
        second = _select_spatial_features(
            second,
            int(args_dict.get("n_hvf", 1000)),
        )
        _normalize_gam(second)
    else:
        _clr_by_spot(second)

    joint = _build_joint(rna, second, second_modality)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_latent = int(args_dict.get("n_latent", 10))
    batch_size = min(int(args_dict.get("batch_size", 128)), joint.n_obs)

    print(
        "SpatialMETA input: "
        f"RNA+{second_modality.upper()}, spots={joint.n_obs}, "
        f"rna_features={rna.n_vars}, second_features={second.n_vars}, "
        f"device={device}"
    )
    model = smt.model.ConditionalVAESTSM(
        joint,
        hidden_stacks=[int(args_dict.get("hidden_dim", 128))],
        n_latent=n_latent,
        device=device,
        reconstruction_method_sm="g",
        reconstruction_method_st="zinb",
    )
    model.fit(
        max_epoch=int(args_dict.get("epochs", 35)),
        n_per_batch=batch_size,
        lr=float(args_dict.get("lr", 1e-3)),
        random_seed=seed,
        kl_loss_reduction="mean",
        mode="single",
    )
    embedding = model.get_latent_embedding(
        n_per_batch=batch_size,
        show_progress=bool(args_dict.get("verbose", True)),
    )
    if embedding.shape != (joint.n_obs, n_latent):
        raise ValueError(
            "SpatialMETA returned an unexpected embedding shape: "
            f"{embedding.shape}, expected {(joint.n_obs, n_latent)}."
        )
    if not np.isfinite(embedding).all():
        raise ValueError("SpatialMETA returned NaN or infinite embedding values.")

    result = rna.copy()
    result.obsm["integrated"] = np.asarray(embedding, dtype=np.float32)
    n_neighbors = min(int(args_dict.get("knn", 20)), result.n_obs - 1)
    if n_neighbors < 1:
        raise ValueError("SpatialMETA Leiden clustering requires at least two spots.")
    sc.pp.neighbors(
        result,
        use_rep="integrated",
        n_neighbors=n_neighbors,
        random_state=seed,
    )
    sc.tl.leiden(
        result,
        resolution=float(args_dict.get("resolution", 1.0)),
        random_state=seed,
        key_added="spatialmeta_cluster",
    )
    result.obs["benchmark_cluster"] = result.obs[
        "spatialmeta_cluster"
    ].copy()
    result = restore_primary_obs_names(result, original_name_map)

    config["effective_modalities"] = np.array(["rna", second_modality])
    config["spatialmeta_second_modality"] = second_modality
    del rna, second, joint, model, embedding
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return create_lightweight_adata(result, config, args_dict=args_dict)
