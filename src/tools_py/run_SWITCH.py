"""SOI-bench adapter for SWITCH cross-slice RNA-ATAC integration."""

from copy import deepcopy
import gc
from itertools import chain
from pathlib import Path

import anndata
import numpy as np
import scanpy as sc
import torch
import switch as sw

from clustering import clustering
from utils import create_lightweight_adata, set_seed


DEFAULT_MOUSE_GTF = Path(
    "/nfs/roberts/project/pi_xz735/py95/SOI_bench/code/tools_py/"
    "nichecompass/gene_annotations/"
    "gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz"
)


def _set_peak_coordinates(atac):
    coordinates = atac.var_names.to_series().str.extract(
        r"^(?P<chrom>.+)[:-](?P<chromStart>\d+)[:-](?P<chromEnd>\d+)$"
    )
    invalid = coordinates.isna().any(axis=1)
    if invalid.any():
        examples = atac.var_names[invalid][:3].tolist()
        raise ValueError(
            "SWITCH requires raw ATAC peaks named as chromosome-start-end; "
            f"invalid examples: {examples}."
        )
    coordinates.index = atac.var_names
    coordinates["chromStart"] = coordinates["chromStart"].astype(int)
    coordinates["chromEnd"] = coordinates["chromEnd"].astype(int)
    atac.var[["chrom", "chromStart", "chromEnd"]] = coordinates[
        ["chrom", "chromStart", "chromEnd"]
    ]


def _lightweight_modality(adata, embedding):
    return anndata.AnnData(
        obs=adata.obs.copy(),
        obsm={
            "spatial": np.asarray(adata.obsm["spatial"]).copy(),
            "integrated": np.asarray(embedding).copy(),
        },
    )


def _filter_zero_library_spots(adata, modality, layer=None):
    matrix = adata.layers[layer] if layer else adata.X
    selected = np.asarray(adata.var["highly_variable"], dtype=bool)
    row_sums = np.asarray(matrix[:, selected].sum(axis=1)).ravel()
    if not np.isfinite(row_sums).all():
        raise ValueError(f"SWITCH {modality} selected-feature counts are non-finite.")

    keep = row_sums > 0
    removed = int((~keep).sum())
    if removed:
        print(
            f"SWITCH {modality}: removed {removed} spots with zero counts "
            "across selected features."
        )
    if not keep.any():
        raise ValueError(f"SWITCH {modality} has no nonzero spots after filtering.")
    return adata[keep].copy()


def run_SWITCH(adata, **args_dict):
    seed = int(args_dict["seed"])
    set_seed(seed)

    config = deepcopy(adata.uns["config"])
    datasets = adata.uns["dataset"]
    if not bool(config.get("multiomics_cross_slice", False)):
        raise ValueError(
            "SWITCH is restricted to SOI-bench cross-slice RNA-ATAC inputs."
        )
    if bool(config.get("multiomics_one_slice", False)):
        raise ValueError(
            "SWITCH does not support the within-slice RNA-ATAC/ADT benchmark branch."
        )
    missing = [name for name in ("rna", "atac") if name not in datasets]
    if missing:
        raise ValueError(f"SWITCH requires RNA and raw peak ATAC; missing {missing}.")

    rna = datasets["rna"].copy()
    atac = datasets["atac"].copy()
    del adata
    gc.collect()

    rna.var_names_make_unique()
    atac.var_names_make_unique()
    gtf = Path(args_dict.get("gtf", DEFAULT_MOUSE_GTF))
    if not gtf.is_file():
        raise FileNotFoundError(f"SWITCH GTF does not exist: {gtf}")

    species = (
        set(rna.obs["species"].dropna().astype(str).unique())
        if "species" in rna.obs
        else set()
    )
    if "gtf" not in args_dict and species and species != {"mouse"}:
        raise ValueError(
            "The default SWITCH GTF is mouse GENCODE vM25; provide a matching "
            f"'gtf' argument for species {sorted(species)}."
        )

    sw.pp.get_gene_annotation(
        rna,
        gtf=gtf,
        gtf_by=str(args_dict.get("gtf_by", "gene_name")),
        drop_na=True,
    )
    rna.layers["counts"] = rna.X.copy()
    hvg_args = {
        "n_top_genes": min(int(args_dict.get("n_hvg", 2000)), rna.n_vars),
        "flavor": "seurat_v3",
        "layer": "counts",
    }
    if "hvg_span" in args_dict:
        hvg_args["span"] = float(args_dict["hvg_span"])
    try:
        sc.pp.highly_variable_genes(rna, **hvg_args)
    except ValueError as error:
        if "singular" not in str(error).lower() or "hvg_span" in args_dict:
            raise
        hvg_args["span"] = 0.6
        sc.pp.highly_variable_genes(rna, **hvg_args)
    _set_peak_coordinates(atac)

    guidance = sw.pp.rna_anchored_guidance_graph(
        rna,
        atac,
        promoter_len=int(args_dict.get("promoter_len", 2000)),
        extend_range=int(args_dict.get("extend_range", 0)),
    )
    technology = (
        str(rna.obs["technology"].dropna().iloc[0])
        if "technology" in rna.obs and not rna.obs["technology"].dropna().empty
        else ""
    )
    is_embryo = technology == "spatialatacrnaseq"
    default_peak_min_cells = (
        20
        if is_embryo
        else max(1, int(np.ceil(0.01 * atac.n_obs)))
    )
    sc.pp.filter_genes(
        atac,
        min_cells=int(args_dict.get("peak_min_cells", default_peak_min_cells)),
    )
    if not atac.var["highly_variable"].any():
        raise ValueError("No ATAC peaks linked to highly variable RNA genes remain.")

    rna = _filter_zero_library_spots(rna, "RNA", layer="counts")
    atac = _filter_zero_library_spots(atac, "ATAC")

    sw.pp.setup_data(
        rna,
        "NB",
        use_highly_variable=True,
        use_layer="counts",
    )
    sw.pp.setup_data(
        atac,
        "NB",
        use_highly_variable=True,
    )
    n_neighbors = min(
        int(args_dict.get("knn", 10)),
        rna.n_obs - 1,
        atac.n_obs - 1,
    )
    if n_neighbors < 1:
        raise ValueError("SWITCH KNN graph requires at least two spots per modality.")
    args_dict["knn"] = n_neighbors
    for current in (rna, atac):
        sw.pp.cal_spatial_net(
            current,
            cutoff=n_neighbors,
            model="KNN",
            verbose=False,
        )

    guidance_hvf = guidance.subgraph(
        chain(
            rna.var.query("highly_variable").index,
            atac.var.query("highly_variable").index,
        )
    ).copy()
    model_inputs = {"rna": rna, "atac": atac}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = sw.SWITCH(
        adatas=model_inputs,
        vertices=sorted(guidance_hvf.nodes),
        latent_dim=int(args_dict.get("latent_dim", 50)),
        h_dim=int(args_dict.get("h_dim", 256)),
        dropout=float(args_dict.get("dropout", 0.25)),
        seed=seed,
        device=device,
    )

    compile_args = {
        "lam_graph": float(args_dict.get("lam_graph", 0.35 if is_embryo else 0.4)),
        "lam_align": float(args_dict.get("lam_align", 0.3 if is_embryo else 0.75)),
    }
    if is_embryo:
        compile_args["dsc_lr"] = float(args_dict.get("dsc_lr", 5e-5))
    model.compile(**compile_args)
    model.pretrain(
        adatas=model_inputs,
        graph=guidance_hvf,
        max_epochs=int(args_dict.get("pretrain_epochs", 3000)),
        dsc_k=int(args_dict.get("pretrain_dsc_k", 4 if is_embryo else 1)),
    )
    model.train(
        adatas=model_inputs,
        graph=guidance_hvf,
        max_epochs=int(args_dict.get("epochs", 800 if is_embryo else 500)),
        dsc_k=int(args_dict.get("dsc_k", 12 if is_embryo else 2)),
    )

    rna_embedding = model.encode_data("rna", rna)
    atac_embedding = model.encode_data("atac", atac)
    result = anndata.concat(
        [
            _lightweight_modality(rna, rna_embedding),
            _lightweight_modality(atac, atac_embedding),
        ],
        join="outer",
        index_unique=None,
    )
    clust = str(args_dict.get("clust", "mclust"))
    if clust not in {"mclust", "leiden", "louvain"}:
        raise ValueError("SWITCH clustering must be mclust, leiden, or louvain.")
    result = clustering(
        result,
        use_rep="integrated",
        label_key="Ground Truth",
        method=clust,
        mclust_version="2",
    )
    result.obs["benchmark_cluster"] = result.obs[clust].copy()

    config["effective_modalities"] = np.array(["rna", "atac"])
    config["evaluation_modalities"] = np.array(["rna", "atac"])
    config["evaluation_join"] = "outer"
    del rna, atac, model, model_inputs, guidance, guidance_hvf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return create_lightweight_adata(result, config, args_dict=args_dict)
