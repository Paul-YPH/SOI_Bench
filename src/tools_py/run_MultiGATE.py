"""SOI-bench adapter for MultiGATE on one co-profiled spatial slice."""

from __future__ import annotations

import gc
import gzip
from pathlib import Path

import MultiGATE
import numpy as np
import scanpy as sc
from scipy import sparse

from clustering import clustering
from utils import create_lightweight_adata, set_seed

from spatial_multiomics_common import (
    align_paired_modalities,
    restore_primary_obs_names,
    select_rna_and_second_modality,
)


DEFAULT_MOUSE_GTF = (
    Path(__file__).resolve().parent
    / "nichecompass"
    / "gene_annotations"
    / "gencode.vM25.chr_patch_hapl_scaff.annotation.gtf.gz"
)


def _highly_variable(adata, n_top):
    """Run the Seurat-v3 selection used by the official preprocessing script."""
    n_top = min(int(n_top), adata.n_vars)
    if n_top < 1:
        raise ValueError("No features remain for highly-variable feature selection.")
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=n_top,
    )
    if not bool(adata.var["highly_variable"].any()):
        raise ValueError("Seurat-v3 selected no highly-variable features.")


def _preprocess_rna(rna, n_hvg):
    sc.pp.filter_genes(rna, min_cells=min(10, rna.n_obs))
    _highly_variable(rna, n_hvg)
    sc.pp.normalize_total(rna, target_sum=1e4)
    sc.pp.log1p(rna)
    sc.pp.scale(rna)


def _preprocess_atac(atac, n_hvp):
    sc.pp.filter_genes(atac, min_cells=min(10, atac.n_obs))
    _highly_variable(atac, n_hvp)

    if sparse.issparse(atac.X):
        values = atac.X.tocsr().astype(np.float32)
        row_sums = np.asarray(values.sum(axis=1)).ravel()
        col_sums = np.asarray(values.sum(axis=0)).ravel()
        inv_rows = np.divide(
            1.0,
            row_sums,
            out=np.zeros_like(row_sums, dtype=np.float32),
            where=row_sums != 0,
        )
        idf = np.divide(
            atac.n_obs,
            col_sums,
            out=np.zeros_like(col_sums, dtype=np.float32),
            where=col_sums != 0,
        )
        atac.X = values.multiply(inv_rows[:, None]).multiply(idf).tocsr()
    else:
        values = np.asarray(atac.X, dtype=np.float32)
        row_sums = values.sum(axis=1)
        col_sums = values.sum(axis=0)
        inv_rows = np.divide(
            1.0,
            row_sums,
            out=np.zeros_like(row_sums, dtype=np.float32),
            where=row_sums != 0,
        )
        idf = np.divide(
            atac.n_obs,
            col_sums,
            out=np.zeros_like(col_sums, dtype=np.float32),
            where=col_sums != 0,
        )
        atac.X = values * inv_rows[:, None] * idf[None, :]

    sc.pp.normalize_total(atac, target_sum=1e4)
    sc.pp.log1p(atac)


def _preprocess_adt(adt):
    """Apply the CLR transform used for the official protein input, then scale."""
    if sparse.issparse(adt.X):
        values = adt.X.tocsc().astype(np.float32)
        denominators = np.exp(
            np.asarray(values.log1p().sum(axis=0)).ravel() / values.shape[0]
        )
        values.data /= np.repeat(denominators, values.getnnz(axis=0))
        np.log1p(values.data, out=values.data)
        adt.X = values.tocsr()
    else:
        values = np.asarray(adt.X, dtype=np.float32)
        denominators = np.exp(np.log1p(values).sum(axis=0) / values.shape[0])
        adt.X = np.log1p(values / denominators[None, :])
    sc.pp.scale(adt)


def _gtf_contigs(gtf_file):
    opener = gzip.open if str(gtf_file).endswith(".gz") else open
    contigs = set()
    with opener(gtf_file, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            contigs.add(line.split("\t", 1)[0])
    if not contigs:
        raise ValueError(f"No contigs were found in GTF: {gtf_file}")
    return contigs


def _canonicalize_peaks_for_gtf(atac, gtf_file):
    """Make peak contigs exactly match the supplied GTF before the official parser."""
    contigs = _gtf_contigs(gtf_file)
    keep = []
    canonical_names = []
    normalized = 0

    for index, raw_name in enumerate(map(str, atac.var_names)):
        if ":" in raw_name:
            chrom, coordinates = raw_name.split(":", 1)
            parts = coordinates.split("-")
            if len(parts) != 2:
                continue
            start, end = parts
        else:
            parts = raw_name.rsplit("-", 2)
            if len(parts) != 3:
                continue
            chrom, start, end = parts

        if not start.isdigit() or not end.isdigit() or int(end) <= int(start):
            continue

        matched_contig = chrom
        if matched_contig not in contigs and "-" in chrom:
            prefix, suffix = chrom.rsplit("-", 1)
            dotted_contig = f"{prefix}.{suffix}"
            if dotted_contig in contigs:
                matched_contig = dotted_contig

        if matched_contig not in contigs:
            continue

        canonical = f"{matched_contig}-{start}-{end}"
        keep.append(index)
        canonical_names.append(canonical)
        normalized += int(canonical != raw_name)

    removed = atac.n_vars - len(keep)
    if not keep:
        raise ValueError(
            f"No ATAC peak names could be matched to GTF contigs in {gtf_file}."
        )

    atac = atac[:, keep].copy()
    atac.var_names = canonical_names
    if atac.var_names.has_duplicates:
        raise ValueError("Peak-name normalization produced duplicate ATAC features.")

    print(
        "MultiGATE GTF peak validation: "
        f"kept={atac.n_vars}, normalized={normalized}, removed={removed}"
    )
    return atac


def _build_spatial_graphs(rna, second, n_neighbors):
    for current in (rna, second):
        MultiGATE.Cal_Spatial_Net(
            current,
            k_cutoff=n_neighbors,
            model="KNN",
            verbose=True,
        )


def _build_gene_peak_graph(rna, atac, gtf_file, distance):
    MultiGATE.Cal_gene_peak_Net_new(
        rna,
        atac,
        range=distance,
        file=str(gtf_file),
        verbose=True,
    )
    rna.uns["gene_peak_Net"] = atac.uns["gene_peak_Net"].copy()
    graph = rna.uns["gene_peak_Net"]
    if graph.empty:
        raise ValueError(
            "The official MultiGATE GTF mapping produced an empty gene-peak graph."
        )
    print(
        "MultiGATE gene-peak mapping: "
        f"edges={len(graph)}, genes={graph['Gene'].nunique()}, "
        f"peaks={graph['Peak'].nunique()}"
    )


def _build_gene_protein_graph(rna, adt):
    # This is the exact rule used by the official breast-cancer reproduction:
    # case-insensitive direct gene/protein-name equality, with no added aliases.
    MultiGATE.Cal_gene_protein_Net(rna, adt, verbose=True)
    rna.uns["gene_peak_Net"] = adt.uns["gene_peak_Net"].copy()
    graph = rna.uns["gene_peak_Net"]
    if graph.empty:
        raise ValueError(
            "The official MultiGATE direct-name rule produced no gene-protein links."
        )
    linked = set(graph["Peak"].astype(str))
    unlinked = [str(name) for name in adt.var_names if str(name) not in linked]
    print(
        "MultiGATE gene-protein mapping: "
        f"links={len(graph)}, linked_proteins={len(linked)}, "
        f"unlinked_proteins={unlinked}"
    )


def run_MultiGATE(adata, **args_dict):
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

    n_neighbors = min(int(args_dict.get("knn", 10)), rna.n_obs - 1)
    if n_neighbors < 1:
        raise ValueError("MultiGATE KNN construction requires at least two spots.")

    n_hvg = int(args_dict.get("n_hvg", 3000))
    latent_dim = int(args_dict.get("latent_dim", 30))
    hidden_dim = int(args_dict.get("hidden_dim", 512))
    epochs = int(
        args_dict.get("epochs", 3000 if modality == "atac" else 1000)
    )

    _preprocess_rna(rna, n_hvg)

    if modality == "atac":
        gtf_file = Path(args_dict.get("gtf_file", DEFAULT_MOUSE_GTF)).resolve()
        if not gtf_file.is_file():
            raise FileNotFoundError(f"MultiGATE GTF not found: {gtf_file}")
        second = _canonicalize_peaks_for_gtf(second, gtf_file)
        _preprocess_atac(second, int(args_dict.get("n_hvp", 30000)))
        _build_spatial_graphs(rna, second, n_neighbors)

        rna = rna[:, rna.var["highly_variable"]].copy()
        second = second[:, second.var["highly_variable"]].copy()
        _build_gene_peak_graph(
            rna,
            second,
            gtf_file,
            int(args_dict.get("gene_peak_distance", 150000)),
        )
        train_options = {
            "type": "ATAC",
            "bp_width": int(args_dict.get("bp_width", 400)),
        }
    else:
        _preprocess_adt(second)
        _build_spatial_graphs(rna, second, n_neighbors)

        rna = rna[:, rna.var["highly_variable"]].copy()
        _build_gene_protein_graph(rna, second)
        train_options = {
            "type": "protein",
            "temp": float(args_dict.get("temp", -12)),
            "protein_value": float(args_dict.get("protein_value", 1)),
        }

    rna, second = MultiGATE.train_MultiGATE(
        rna,
        second,
        hidden_dims=[hidden_dim, latent_dim],
        n_epochs=epochs,
        lr=float(args_dict.get("lr", 1e-4)),
        random_seed=seed,
        verbose=bool(args_dict.get("verbose", True)),
        **train_options,
    )

    result = rna.copy()
    result.obsm["integrated"] = np.asarray(
        rna.obsm["MultiGATE_clip_all"], dtype=np.float32
    )
    clust = str(args_dict.get("clust", "mclust"))
    result = clustering(
        result,
        use_rep="integrated",
        label_key="Ground Truth",
        method=clust,
        mclust_version="2",
    )
    result.obs["benchmark_cluster"] = result.obs[clust].copy()
    result = restore_primary_obs_names(result, original_name_map)

    del rna, second
    gc.collect()
    return create_lightweight_adata(result, config, args_dict=args_dict)
