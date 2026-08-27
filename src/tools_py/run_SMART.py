"""SOI-bench adapter for SMART on one co-profiled spatial slice."""

import gc
import sys

import numpy as np
import scanpy as sc
import torch
from muon import atac as atac_preprocessing
from muon import prot as protein_preprocessing
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

if "/opt/SMART-main" not in sys.path:
    sys.path.insert(0, "/opt/SMART-main")

from smart.MNN import Mutual_Nearest_Neighbors
from smart.build_graph import Cal_Spatial_Net
from smart.train import train_SMART
from smart.utils import clustering, pca, set_seed
from utils import create_lightweight_adata

from spatial_multiomics_common import (
    align_paired_modalities,
    ground_truth_cluster_count,
    restore_primary_obs_names,
    select_rna_and_second_modality,
)


def _preprocess_rna(rna):
    sc.pp.filter_genes(rna, min_cells=10 if rna.n_obs >= 10 else 1)
    n_hvg = min(3000, rna.n_vars)
    sc.pp.highly_variable_genes(
        rna, flavor="seurat_v3", n_top_genes=n_hvg
    )
    sc.pp.normalize_total(rna, target_sum=1e4)
    sc.pp.log1p(rna)
    sc.pp.scale(rna)
    selected = rna[:, rna.var["highly_variable"]].copy()
    n_components = min(30, selected.n_obs - 1, selected.n_vars - 1)
    rna.obsm["feat"] = pca(selected, n_comps=n_components)


def _preprocess_atac(atac, seed):
    atac_preprocessing.pp.tfidf(atac, scale_factor=1e4)
    sc.pp.normalize_total(atac, target_sum=1e4)
    sc.pp.log1p(atac)
    n_components = min(60, atac.n_obs - 1, atac.n_vars - 1)
    if sparse.issparse(atac.X):
        atac.obsm["feat"] = TruncatedSVD(
            n_components=n_components, random_state=seed
        ).fit_transform(atac.X)
    else:
        atac.obsm["feat"] = pca(atac, n_comps=n_components)


def _preprocess_adt(adt):
    protein_preprocessing.pp.clr(adt)
    sc.pp.scale(adt)
    n_components = min(30, adt.n_obs - 1, adt.n_vars - 1)
    adt.obsm["feat"] = pca(adt, n_comps=n_components)


def run_SMART(adata, **args_dict):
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

    _preprocess_rna(rna)
    if modality == "atac":
        _preprocess_atac(second, seed)
        farthest_ratio = 0.4
    else:
        _preprocess_adt(second)
        farthest_ratio = 0.6

    n_neighbors = min(int(args_dict.get("knn", 4)), rna.n_obs - 1)
    for current in (rna, second):
        Cal_Spatial_Net(
            current, model="KNN", n_neighbors=n_neighbors, verbose=False
        )

    adata_list = [rna, second]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    features = [
        torch.as_tensor(current.obsm["feat"], dtype=torch.float32)
        for current in adata_list
    ]
    edges = [
        torch.as_tensor(current.uns["edgeList"], dtype=torch.long)
        for current in adata_list
    ]
    triplet_neighbors = min(3, rna.n_obs - 1)
    triplets = [
        Mutual_Nearest_Neighbors(
            current,
            key="feat",
            n_nearest_neighbors=triplet_neighbors,
            farthest_ratio=farthest_ratio,
        )
        for current in adata_list
    ]

    model = train_SMART(
        features=features,
        edges=edges,
        triplet_samples_list=triplets,
        weights=[1, 1, 1, 1],
        emb_dim=int(args_dict.get("emb_dim", 64)),
        n_epochs=int(args_dict.get("epochs", 300)),
        lr=float(args_dict.get("lr", 1e-4)),
        device=device,
        window_size=int(args_dict.get("window_size", 10)),
        slope=float(args_dict.get("slope", 1e-4)),
    )
    device_features = [value.to(device) for value in features]
    device_edges = [value.to(device) for value in edges]
    embedding = model(device_features, device_edges)[0].detach().cpu().numpy()

    result = rna.copy()
    result.obsm["SMART"] = np.asarray(embedding)
    clust = str(args_dict.get("clust", "mclust"))
    clustering(
        result,
        key="SMART",
        add_key="SMART_cluster",
        n_clusters=n_clusters,
        method=clust,
        use_pca=True,
        n_comps=min(20, result.n_obs - 1, embedding.shape[1] - 1),
    )
    result = restore_primary_obs_names(result, original_name_map)
    result.obsm["integrated"] = result.obsm["SMART"].copy()
    result.obs["benchmark_cluster"] = result.obs["SMART_cluster"].copy()

    del rna, second, model, features, edges, device_features, device_edges
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return create_lightweight_adata(result, config, args_dict=args_dict)
