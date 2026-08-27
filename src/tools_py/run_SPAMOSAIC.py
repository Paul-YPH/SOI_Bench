"""SOI-bench adapter for SpaMosaic spatial multi-omics integration."""

from copy import deepcopy
import gc

import numpy as np
import scanpy as sc
import torch
from spamosaic.framework import SpaMosaic
from spamosaic.preprocessing import (
    ADT_preprocess,
    Epigenome_preprocess,
    RNA_preprocess,
)
from spamosaic.utils import clustering

from spatial_multiomics_common import (
    align_paired_modalities,
    ground_truth_cluster_count,
    restore_primary_obs_names,
    select_rna_and_second_modality,
)
from utils import create_lightweight_adata, set_seed


_BATCH_KEY = "_spamosaic_batch"
_INPUT_KEY = "_spamosaic_input"


def run_SPAMOSAIC(adata, **args_dict):
    seed = int(args_dict["seed"])
    set_seed(seed)

    config = deepcopy(adata.uns["config"])
    datasets = adata.uns["dataset"]
    is_cross_slice = bool(config.get("multiomics_cross_slice", False))
    is_within_slice = bool(config.get("multiomics_one_slice", False))
    if is_cross_slice == is_within_slice:
        raise ValueError(
            "SpaMosaic requires exactly one of multiomics_cross_slice or "
            "multiomics_one_slice to be true."
        )

    if is_cross_slice:
        missing = [name for name in ("rna", "gam") if name not in datasets]
        if missing:
            raise ValueError(
                "Cross-slice SpaMosaic uses RNA plus ATAC-derived GAM; "
                f"missing {missing}."
            )

        rna = datasets["rna"].copy()
        second = datasets["gam"].copy()
        rna.var_names_make_unique()
        second.var_names_make_unique()
        shared_genes = rna.var_names.intersection(second.var_names)
        if len(shared_genes) < 3:
            raise ValueError(
                "RNA and GAM need at least three shared genes for horizontal "
                f"integration; found {len(shared_genes)}."
            )
        rna = rna[:, shared_genes].copy()
        second = second[:, shared_genes].copy()
        rna.obs[_BATCH_KEY] = "rna"
        second.obs[_BATCH_KEY] = "gam"

        n_comps = min(
            int(args_dict.get("n_comps", 50)),
            rna.n_obs + second.n_obs - 1,
            len(shared_genes) - 1,
        )
        RNA_preprocess(
            [rna, second],
            batch_corr=True,
            favor="scanpy",
            n_hvg=min(int(args_dict.get("n_hvg", 5000)), len(shared_genes)),
            lognorm=True,
            scale=False,
            n_comps=n_comps,
            batch_key=_BATCH_KEY,
            key=_INPUT_KEY,
        )
        model_inputs = {"gene_space": [rna, second]}
        default_epochs = 60
        default_lr = 0.001
        default_w_rec_g = 1.0
        config["effective_modalities"] = np.array(["rna", "gam"])
        config["evaluation_modalities"] = np.array(["rna", "gam"])
        original_name_map = None
    else:
        rna, second, modality, _ = select_rna_and_second_modality(adata)
        rna.var_names_make_unique()
        second.var_names_make_unique()
        rna, second, original_name_map = align_paired_modalities(
            rna, second, modality
        )
        rna.obs[_BATCH_KEY] = "section0"
        second.obs[_BATCH_KEY] = "section0"

        n_comps = min(
            int(args_dict.get("n_comps", 50)),
            rna.n_obs - 1,
            second.n_obs - 1,
            rna.n_vars - 1,
            second.n_vars - 1,
        )
        RNA_preprocess(
            [rna],
            batch_corr=False,
            n_hvg=min(int(args_dict.get("n_hvg", 5000)), rna.n_vars),
            n_comps=n_comps,
            batch_key=_BATCH_KEY,
            key=_INPUT_KEY,
        )
        if modality == "atac":
            Epigenome_preprocess(
                [second],
                batch_corr=False,
                n_peak=min(int(args_dict.get("n_peak", 50000)), second.n_vars),
                n_comps=n_comps,
                batch_key=_BATCH_KEY,
                key=_INPUT_KEY,
            )
            default_w_rec_g = 1.0
        else:
            ADT_preprocess(
                [second],
                batch_corr=False,
                n_comps=n_comps,
                batch_key=_BATCH_KEY,
                key=_INPUT_KEY,
            )
            default_w_rec_g = 0.0
        model_inputs = {"rna": [rna], modality: [second]}
        default_epochs = 100
        default_lr = 0.01
        config["effective_modalities"] = np.array(["rna", modality])

    n_clusters = ground_truth_cluster_count(rna)
    n_spots_min = min(
        current.n_obs
        for modality_data in model_inputs.values()
        for current in modality_data
        if current is not None
    )
    n_neighbors = min(int(args_dict.get("knn", 10)), n_spots_min - 1)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = SpaMosaic(
        modBatch_dict=model_inputs,
        input_key=_INPUT_KEY,
        batch_key=_BATCH_KEY,
        intra_knns=n_neighbors,
        inter_knn_base=n_neighbors,
        w_g=float(args_dict.get("w_g", 0.8)),
        seed=seed,
        num_workers=int(args_dict.get("num_workers", 1)),
        device=device,
    )
    model.train(
        net="wlgcn",
        lr=float(args_dict.get("lr", default_lr)),
        T=float(args_dict.get("temperature", 0.01)),
        n_epochs=int(args_dict.get("epochs", default_epochs)),
        w_rec_g=float(args_dict.get("w_rec_g", default_w_rec_g)),
    )
    section_embeddings = model.infer_emb(
        model_inputs,
        emb_key="_spamosaic_modality_embedding",
        final_latent_key="integrated",
    )

    if is_cross_slice:
        result = sc.concat(section_embeddings, join="outer", index_unique=None)
    else:
        result = rna.copy()
        result.obsm["integrated"] = section_embeddings[0].obsm["integrated"].copy()
        result = restore_primary_obs_names(result, original_name_map)

    result.obs.drop(columns=[_BATCH_KEY], errors="ignore", inplace=True)
    clust = str(args_dict.get("clust", "mclust"))
    if clust not in {"mclust", "kmeans"}:
        raise ValueError("SpaMosaic clustering must be 'mclust' or 'kmeans'.")
    result = clustering(
        result,
        n_cluster=n_clusters,
        used_obsm="integrated",
        algo=clust,
        key="spamosaic_cluster",
    )
    result.obs["benchmark_cluster"] = result.obs["spamosaic_cluster"].copy()

    del adata, rna, second, model, model_inputs, section_embeddings
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return create_lightweight_adata(result, config, args_dict=args_dict)
