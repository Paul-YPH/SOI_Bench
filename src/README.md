# `src` Directory: Pipeline Templates, Method Wrappers, and Evaluation Modules

This directory contains the Nextflow workflow demo/template, shared utilities, complete runner scripts for all 44 benchmarked integration methods, and all evaluation metric implementations for `SOI_Bench`.

```
src/
├── main.nf                     # Nextflow workflow template entry point (demo)
├── nextflow.config             # Example SLURM + Singularity configuration (demo)
├── modules/                    # Nextflow process templates (demo)
│   ├── load_datasets.nf        # Dataset loading and gene selection process
│   ├── run_methods.nf          # Per-tool execution process template (RunBANKSY demo)
│   └── run_evaluation.nf       # Metric computation process
├── shared_py/                  # Shared Python/R utilities
│   ├── utils.py                # AnnData I/O, format validation, and ResourceMonitor
│   ├── gene_selection.py       # HVG / SVG gene filtering (via SPARK-X)
│   ├── clustering.py           # mclust and Leiden clustering wrappers
│   └── run_sparkx.R            # R script for spatially variable gene selection
├── tools_py/                   # Complete per-method runner scripts and auxiliary resources
│   ├── run_<Tool>.py           # 48 runner scripts covering all 44 methods
│   ├── spatial_multiomics_common.py # Shared multi-omics preprocessing helpers
│   ├── best_params.csv         # Pre-tuned hyperparameters (multi-slice tasks)
│   ├── best_params_omics.csv   # Pre-tuned hyperparameters (multi-omics tasks)
│   ├── GLUE/                   # Reference mouse GTF annotation for peak-to-gene graphs
│   ├── STG3Net/                # Default STG3Net model configuration (Config.yaml)
│   └── nichecompass/           # Gene annotations and prior gene program networks
└── metrics_py/                 # Evaluation metric implementations
    ├── __init__.py             # Package-level exports
    ├── evaluation.py           # High-level evaluation orchestration
    ├── knn_graph/              # C++ kNN graph helper used by LISI (compile via g++)
    └── *.py                    # Individual metric modules (see table below)
```

---

## `modules/` (Nextflow Workflow Demo)

Nextflow (DSL2) process templates illustrating the three pipeline stages on an HPC cluster:

- **`load_datasets.nf`**: Reads each dataset's `.h5ad`, applies basic QC filters (`filter_cells`, `filter_genes`), and performs gene selection according to the configured mode (`all`, `hvg<N>`, or `svg<N>`). Outputs a filtered `.h5ad` ready for method execution.
- **`run_methods.nf`**: Demonstrates the per-method `process` template using `RunBANKSY`. All 48 method tasks across the 44 benchmarked tools follow the identical process structure, loading the method-specific environment/container, importing the corresponding `run_<Tool>` function from `tools_py/`, and writing the standardized `.h5ad` output (with `ResourceMonitor` wrapping GPU-accelerated methods to log peak GPU/CPU memory and wall-clock duration).
- **`run_evaluation.nf`**: Reconstructs the evaluation `AnnData` object from the method output and invokes the applicable metric modules from `metrics_py/` based on the method output type (spatial alignment, integrated embedding, cluster assignments) and task configuration.

---

## `shared_py/`

Utilities shared across all tool runner scripts and Nextflow processes:

| File | Purpose |
| :--- | :--- |
| `utils.py` | `get_ann_list` (unpacks multi-sample `AnnData`), `check_adata` (validates/repairs `obs` metadata), `create_lightweight_adata` (strips expression matrix for alignment/embedding outputs), `ResourceMonitor` (tracks peak GPU/CPU usage) |
| `gene_selection.py` | `compute_hvg` (Scanpy highly variable genes) and `compute_svg` (spatially variable genes via SPARK-X, invoked through `rpy2`) |
| `clustering.py` | `mclust_R` (model-based clustering via the R `mclust` package) and Leiden-based clustering wrappers used post-embedding to generate `benchmark_cluster` labels |
| `run_sparkx.R` | R script invoked by `gene_selection.py` to run SPARK-X per sample and return ranked gene lists |

---

## `tools_py/`

Contains **48 runner scripts** (`run_<Tool>.py`) covering all **44 benchmarked methods** (including rigid/non-rigid variants `Spateo_R`/`Spateo_NR` and `moscot_R`/`moscot_NR`, as well as multi-slice/multi-omics variants `NicheCompass_batch`/`NicheCompass_omics` and `spaVAE_batch`/`spaVAE_omics`), together with `spatial_multiomics_common.py`.

Each `run_<Tool>.py` exposes a `run_<Tool>(adata, **kwargs)` entry point that:

1. Extracts per-sample or per-modality `AnnData` objects from `adata.uns['dataset']`
2. Runs the integration method with fixed random seeds and provided hyperparameters
3. Writes standardized outputs back into:
   - `adata.obsm['integrated']`: integrated low-dimensional embedding
   - `adata.obsm['spatial_aligned']`: aligned spatial coordinates
   - `adata.obs['benchmark_cluster']`: spatial domain cluster assignments
4. Returns the standardized `adata` object

Auxiliary annotation and configuration resources bundled under `tools_py/`:

| Directory | Contents |
| :--- | :--- |
| `GLUE/` | Reference mouse gene annotation (`gencode.vM30.annotation.gtf.gz`) used for genomic coordinate annotation (for example, in `run_scSLAT.py`) |
| `STG3Net/` | Default model hyperparameter configuration (`Config.yaml`) loaded by `run_STG3Net.py` |
| `nichecompass/` | Reference gene annotations (`gencode.vM25` GTF and human/mouse gene ortholog tables) and prior gene program networks (`omnipath`, `collectri`, and metabolite-sensor programs) used by `run_NicheCompass_*.py` and `run_SWITCH.py` |

Pre-tuned hyperparameters identified during parameter optimization:

- **`best_params.csv`**: Selected `knn` / `pcs` configurations per method and dataset for multi-slice tasks
- **`best_params_omics.csv`**: Selected hyperparameter configurations for spatial multi-omics tasks

---

## `metrics_py/`

A self-contained Python package implementing all evaluation metrics. Before computing LISI metrics (`lisi.py`), compile the C++ kNN graph helper once:

```bash
cd src/metrics_py/knn_graph && g++ -std=c++11 -O3 knn_graph.cpp -o knn_graph.o
```

Each metric module exposes a `compute_<metric>(adata)` function returning a tidy `DataFrame` with columns `metric`, `value`, `group`, and `seed`.

| Category | Metrics | Files |
| :--- | :--- | :--- |
| **Spatial pattern** | Moran's I, CHAOS, PAS, ASW-spatial, SCS | `morani.py`, `chaos.py`, `pas.py`, `asw_spatial.py`, `scs.py` |
| **Batch correction** | ASW-batch, ASW-annotation, ASW-F1, cLISI, iLISI, LISI-F1, BEMS | `asw.py`, `lisi.py`, `bems.py` |
| **Clustering** | ARI, NMI, Homogeneity, Completeness, Purity, V-measure | `ari.py`, `nmi.py`, `hom.py`, `com.py`, `purity.py`, `vmeasure.py` |
| **Spatial mapping** | CI, PCC (pair/grid), SSIM (pair/grid) | `ci.py`, `pcc.py`, `ssim.py` |
| **Cross-slice** | PAA, LTARI, CLC | `paa.py`, `ltari.py`, `clc.py` |
| **Alignment quality** | AAS (rotation accuracy), MAE (distortion) | `aas.py`, `mae.py` |
