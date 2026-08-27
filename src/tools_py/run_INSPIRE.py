import warnings
warnings.filterwarnings("ignore")

import torch
import threading
import time
import subprocess

def _gpu_util_percent(device_index=0):
    try:
        out = subprocess.check_output(
            ['nvidia-smi',
             '--query-gpu=utilization.gpu',
             '--format=csv,noheader,nounits',
             '-i', str(device_index)],
            stderr=subprocess.DEVNULL, timeout=5,
        )
        return int(out.decode().strip())
    except Exception:
        return None

def _start_gpu_keepalive(interval_sec=60, util_threshold=5, mat_size=256):
    if not torch.cuda.is_available():
        return None
    def _loop():
        x = torch.randn(mat_size, mat_size, device='cuda')
        while True:
            util = _gpu_util_percent(0)
            if util is None or util < util_threshold:
                x = x @ x
                x = x / (x.norm() + 1e-8)
                torch.cuda.synchronize()
            time.sleep(interval_sec)
    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t

_gpu_keepalive_thread = _start_gpu_keepalive(interval_sec=60, util_threshold=5)

import os
import sys
import pandas as pd
import numpy as np
import scanpy as sc
import anndata as ad
import scipy.sparse
import INSPIRE
import gc
from utils import get_ann_list, create_lightweight_adata,set_seed
from clustering import clustering   
from sklearn.metrics import pairwise_distances

# https://inspire-tutorial.readthedocs.io/en/latest/tutorials/3d_reconstruction/3d_stereoseq_rigid.html

def _lgcn_per_slice_cuda(loc_np, X_np, rad_coef):
    loc = torch.as_tensor(np.asarray(loc_np), device='cuda', dtype=torch.float64)
    pair_dist = torch.cdist(loc, loc)
    del loc

    zero_mask = pair_dist == 0
    pair_dist[zero_mask] = float('inf')
    min_dist = pair_dist.min().item()
    pair_dist[zero_mask] = 0.0
    del zero_mask
    rad_cutoff = float(min_dist * rad_coef)

    G_bool = pair_dist < rad_cutoff
    del pair_dist
    G = G_bool.to(torch.float64)
    del G_bool

    deg = G.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    del deg

    G.mul_(deg_inv_sqrt.view(-1, 1))
    G.mul_(deg_inv_sqrt.view(1, -1))
    del deg_inv_sqrt

    X = torch.as_tensor(np.asarray(X_np, dtype=np.float64), device='cuda')
    AX = G @ X
    del G, X

    result = AX.cpu().numpy()
    del AX
    torch.cuda.empty_cache()
    return rad_cutoff, result


def prepare_inputs_LGCN(adata_list, num_hvgs, rad_coef=1.1, min_genes_qc=1, min_cells_qc=1, min_concat_dist=50, use_gpu_prep=False):
    n_slices = len(adata_list)
    print(f"[LGCN] start, n_slices={n_slices}, use_gpu_prep={use_gpu_prep}", flush=True)
    adata_list = [adata.copy() for adata in adata_list]

    for i in range(n_slices):
        adata = adata_list[i]
        print(f"[LGCN] slice {i}: shape before QC = {adata.shape}", flush=True)
        adata.var_names_make_unique()
        adata = adata[:, np.array(~adata.var.index.isna())
                       & np.array(~adata.var_names.str.startswith("mt-"))
                       & np.array(~adata.var_names.str.startswith("MT-"))]

        sc.pp.filter_cells(adata, min_genes=min_genes_qc)
        sc.pp.filter_genes(adata, min_cells=min_cells_qc)
        print(f"[LGCN] slice {i}: shape after QC  = {adata.shape}", flush=True)

        adata.layers["raw_counts"] = adata.X.copy()

        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        if scipy.sparse.issparse(adata.X):
            adata.X = adata.X.toarray()

        loc = adata.obsm["spatial"]
        if use_gpu_prep:
            print(f"[LGCN] slice {i}: GPU(float64) graph + adjG@X, n={loc.shape[0]} ...", flush=True)
            rad_cutoff, AX = _lgcn_per_slice_cuda(loc, adata.X, rad_coef)
            print(f"[LGCN] slice {i}: rad_cutoff={rad_cutoff:.4f}, AX shape={AX.shape}, done", flush=True)
            adata.obsm["node_features_AX"] = AX
        else:
            print(f"[LGCN] slice {i}: pairwise_distances on n={loc.shape[0]} ...", flush=True)
            pair_dist = pairwise_distances(loc)

            min_dist = np.sort(np.unique(pair_dist), axis=None)[1]
            rad_cutoff = min_dist * rad_coef
            print(f"[LGCN] slice {i}: rad_cutoff={rad_cutoff:.4f}, building graph ...", flush=True)

            G = (pair_dist < rad_cutoff).astype(float)
            del pair_dist

            deg = np.sum(G, axis=1)
            sG = scipy.sparse.coo_matrix(G)
            n_spots = G.shape[0]
            del G
            row, col, edge_weight = sG.row, sG.col, sG.data
            del sG
            deg_inv_sqrt = np.power(deg, -0.5)
            deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
            edge_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
            adjG = scipy.sparse.coo_array((edge_weight, (row, col)), shape=(n_spots, n_spots)).toarray()

            print(f"[LGCN] slice {i}: adjG @ X (shape {adjG.shape} @ {adata.X.shape}) ...", flush=True)
            adata.obsm["node_features_AX"] = adjG @ adata.X
        adata_list[i] = adata
        print(f"[LGCN] slice {i}: graph done", flush=True)

    print(f"[LGCN] computing HVGs (n_top={num_hvgs}) across {n_slices} slices ...", flush=True)
    for i in range(n_slices):
        adata = adata_list[i]
        adata_temp = ad.AnnData(X=adata.layers["raw_counts"].copy())
        adata_temp.var_names = adata.var_names
        adata_temp.obs_names = adata.obs_names
        sc.pp.highly_variable_genes(adata_temp, flavor='seurat_v3', n_top_genes=num_hvgs)
        hvgs = adata_temp.var[adata_temp.var.highly_variable == True].sort_values(by="highly_variable_rank").index
        if i == 0:
            hvgs_shared = set(hvgs)
        else:
            hvgs_shared = hvgs_shared & set(hvgs)
        print(f"[LGCN] slice {i}: HVG done, |shared|={len(hvgs_shared)}", flush=True)
    hvgs_shared = sorted(list(hvgs_shared))
    print(f"[LGCN] final shared HVGs: {len(hvgs_shared)}", flush=True)

    print(f"[LGCN] assembling adata_st_list ...", flush=True)
    adata_st_list = []
    for i in range(n_slices):
        adata = adata_list[i]
        st_mtx = adata[:, hvgs_shared].layers["raw_counts"].copy()
        if scipy.sparse.issparse(st_mtx):
            st_mtx = st_mtx.toarray()
        
        adata_st_slice = ad.AnnData(np.zeros(st_mtx.shape))
        adata_st_slice.var.index = hvgs_shared
        adata_st_slice.obs.index = adata.obs.index
        adata_st_slice.obsm["count"] = st_mtx
        adata_st_slice.obs["library_size"] = np.sum(st_mtx, axis=1)
        
        st_lognorm = adata[:, hvgs_shared].X.copy()
        if scipy.sparse.issparse(st_lognorm):
            st_lognorm = st_lognorm.toarray()

        adata_st_slice.obsm["node_features"] = st_lognorm
        adata_st_slice.obsm["spatial"] = adata.obsm["spatial"].copy()
        adata_st_slice.obs['slice'] = i
        adata_st_slice.obs["slice"] = adata_st_slice.obs["slice"].values.astype(int)
        adata_st_list.append(adata_st_slice)

    for i in range(n_slices):
        hvg_idx = [adata_list[i].var_names.tolist().index(g) for g in hvgs_shared]
        node_fts = adata_list[i].obsm["node_features_AX"][:, hvg_idx].copy()
        if scipy.sparse.issparse(node_fts):
            node_fts = node_fts.toarray()
        adata_st_list[i].obsm["node_features"] = np.concatenate([adata_st_list[i].obsm["node_features"], node_fts], axis=1)
        adata_st_list[i].obs.index = adata_st_list[i].obs.index + "-" + str(i)

    for i in range(n_slices):
        if i > 0:
            xmax_1 = np.max(adata_st_list[i-1].obsm["spatial"][:,0])
            xmin_2 = np.min(adata_st_list[i].obsm["spatial"][:,0])
            ymax_1 = np.max(adata_st_list[i-1].obsm["spatial"][:,1])
            ymax_2 = np.max(adata_st_list[i].obsm["spatial"][:,1])
            adata_st_list[i].obsm["spatial"][:,0] = adata_st_list[i].obsm["spatial"][:,0] + (xmax_1 - xmin_2) + min_concat_dist
            adata_st_list[i].obsm["spatial"][:,1] = adata_st_list[i].obsm["spatial"][:,1] + (ymax_1 - ymax_2)
    
    loc_full = np.concatenate([adata_st_list[i].obsm["spatial"] for i in range(n_slices)], axis=0)
    for i in range(n_slices):
        ad_tmp = ad.AnnData(np.zeros((adata_st_list[i].shape[0], 1)))
        ad_tmp.obs.index = adata_st_list[i].obs.index
        ad_tmp.var.index = ["gene1"]
        ad_tmp.obs["slice_label"] = i
        ad_tmp.obs["slice_label"] = ad_tmp.obs["slice_label"].values.astype(int)
        if i == 0:
            adata_viz = ad_tmp.copy()
        else:
            adata_viz = ad.concat([adata_viz, ad_tmp.copy()], join="outer")
    del ad_tmp
    adata_viz.obsm["spatial"] = loc_full
    print(f"[LGCN] prepare_inputs_LGCN done", flush=True)

    return adata_st_list, adata_viz

def spatial_registration(adata_full, batch_key='batch'):
    adata_light = ad.AnnData(obs=adata_full.obs.copy(), obsm=adata_full.obsm.copy())
    
    if "spatial_regi" not in adata_light.obsm:
        adata_light.obsm["spatial_regi"] = adata_light.obsm["spatial"].copy()

    slices = list(set(adata_light.obs[batch_key]))
    slices.sort()
    n_slice = len(slices)
    
    adata_st_list = []
    for i_slice in range(n_slice):
        adata_st_list.append(adata_light[adata_light.obs[batch_key] == slices[i_slice]].copy())

    for i_slice in range(n_slice - 1):
        print("Spatially register slice", slices[i_slice], "with slice", slices[i_slice+1])

        loc0 = adata_st_list[i_slice].obsm["spatial_regi"]
        loc1 = adata_st_list[i_slice+1].obsm["spatial_regi"]
        
        latent_0 = adata_st_list[i_slice].obsm['latent']
        latent_1 = adata_st_list[i_slice+1].obsm['latent']

        if min(latent_0.shape[0], latent_1.shape[0]) > 30000:   
            n_sample = 20000
        else:
            n_sample = min(latent_0.shape[0], latent_1.shape[0]) // 2
        
        ss_0 = np.random.choice(latent_0.shape[0], size=n_sample, replace=False)
        ss_1 = np.random.choice(latent_1.shape[0], size=n_sample, replace=False)
        
        loc0 = loc0[ss_0, :]
        loc1 = loc1[ss_1, :]
        latent_0 = latent_0[ss_0, :]
        latent_1 = latent_1[ss_1, :]

        mnn_mat = INSPIRE.utils.acquire_pairs(latent_0, latent_1, k=1, metric='euclidean')
        
        rows, cols = np.where(mnn_mat > 0)
        
        if len(rows) == 0:
            continue

        loc0_pair = loc0[rows, :]
        loc1_pair = loc1[cols, :]

        T, R, t = INSPIRE.utils.best_fit_transform(loc1_pair, loc0_pair)
        
        loc1_full = adata_st_list[i_slice+1].obsm["spatial_regi"] 
        loc1_new = np.dot(loc1_full, R.T) + t.T
        adata_st_list[i_slice+1].obsm["spatial_regi"] = loc1_new

    if "spatial_regi" not in adata_full.obsm:
            adata_full.obsm["spatial_regi"] = adata_full.obsm["spatial"].copy()
    for i_slice in range(n_slice):
        indices = adata_st_list[i_slice].obs.index
        coords = adata_st_list[i_slice].obsm["spatial_regi"]
        full_indices = adata_full.obs.index.get_indexer(indices)
        adata_full.obsm["spatial_regi"][full_indices] = coords

    return adata_full

def run_INSPIRE(adata, **args_dict):
    clust = args_dict['clust']
    seed = args_dict['seed']
    set_seed(seed)
    
    ann_list, config = get_ann_list(adata)
    del adata
    gc.collect()

    for ann in ann_list:
        for key in list(ann.obsm.keys()):
            if hasattr(ann.obsm[key], 'values'):
                ann.obsm[key] = ann.obsm[key].values
    
    # Preprocess data
    for ann in ann_list:
        ann.obsm['spatial_tmp'] = ann.obsm['spatial'].copy()
    
    min_cells = min(adata.n_obs for adata in ann_list)
    min_genes = min(adata.n_vars for adata in ann_list)
    # Perform INSPIRE
    rad_coef = 1.1
    use_gpu_prep = (
        'data_id' in ann_list[0].obs.columns
        and ann_list[0].obs['data_id'].unique()[0] == 'D35'
        and torch.cuda.is_available()
    )
    if any(ann.n_obs > 10000 for ann in ann_list):
        adata_st_list, adata_full = prepare_inputs_LGCN(adata_list = ann_list,
                                                        num_hvgs = min(3000, min_genes, min_cells),
                                                        min_genes_qc=1,
                                                        min_cells_qc=1,
                                                        min_concat_dist=100,
                                                        use_gpu_prep=use_gpu_prep)
        if 'data_id' in ann_list[0].obs.columns:
            data_id = ann_list[0].obs['data_id'].unique()[0]
            if data_id in ['D36','D37','D38','D39','D40','D43','D44','D45','D46','D47']:
                different_platforms = True
            else:
                different_platforms = False

        model = INSPIRE.model.Model_LGCN(adata_st_list=adata_st_list,
                                 n_spatial_factors=20,
                                 n_training_steps=20000,
                                 batch_size=1024,
                                 different_platforms = different_platforms
                                )
        model.train(adata_st_list) ###
        adata_full, basis_df = model.eval_minibatch(adata_st_list,
                                            adata_full,
                                            batch_size=100
                                           )
        adata = sc.concat(ann_list, join='inner', index_unique=None)
        adata.obsm['latent'] = adata_full.obsm['latent']
    else:
        ann_list, adata = INSPIRE.utils.preprocess(adata_st_list=ann_list,
                                                        num_hvgs=min(3000, min_genes, min_cells),
                                                        min_genes_qc=1,#
                                                        min_cells_qc=1,#
                                                        spot_size=100)
        ann_list = INSPIRE.utils.build_graph_GAT(adata_st_list=ann_list,
                                                    rad_coef=rad_coef)
        model = INSPIRE.model.Model_GAT(adata_st_list=ann_list,
                                        n_spatial_factors=20,
                                        n_training_steps=10000)
        model.train() ###
        adata, basis_df = model.eval(adata)
    del ann_list
    gc.collect()
    
    # Alignment
    adata = spatial_registration(adata, batch_key='batch')
    adata.obsm['integrated'] = adata.obsm['latent'].copy()
    adata.obsm['spatial_aligned'] = adata.obsm['spatial_regi'].copy()
    adata.obsm['spatial'] = adata.obsm['spatial_tmp'].copy()
    # Clustering
    print('### Clustering...')
    adata = clustering(adata, use_rep='integrated', label_key='Ground Truth', method=clust)
    adata.obs['benchmark_cluster'] = adata.obs[clust]
    
    adata = create_lightweight_adata(adata, config, args_dict=args_dict)
    
    return adata

