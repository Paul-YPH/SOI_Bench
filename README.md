# SOI_Bench

### Benchmarking integration methods for spatially resolved multi-sample and multi-omics data

#### Penghui Yang<sup>†</sup>, Siyu Hou<sup>†</sup>, Hui Wan<sup>†</sup>, Xiang Zhou*

<sup>†</sup> These authors contributed equally to this work.

In this Registered Report, we present a comprehensive benchmark to systematically evaluate computational methods for spatial omics data integration across multi-slice and multi-omics settings. By providing a structured comparison across six evaluation dimensions and scenario-specific guidelines, `SOI_Bench` aims to assist researchers in selecting suitable integration methods for spatial omics studies and facilitating reproducible integrative analyses.

> **🌐 Interactive Web Recommendation Agent**: Try the zero-install browser interface at **[https://paul-yph.github.io/SOI_Bench/](https://paul-yph.github.io/SOI_Bench/)** (or open `docs/index.html` locally). Supports structured benchmark lookup via the Dataset Profile filter panel without an API key, and full conversational LLM Q&A when connected to your own OpenAI-compatible API key.

![Overview of SOI_Bench](images/overview.png)

## 🧬 Methods Information

In total, our benchmarking study includes 58 experimental datasets and 60 simulated datasets, derived from 33 distinct source datasets, and systematically assesses a total of 44 integration methods (37 Stage 1 preregistered methods and 7 Stage 2 Exploratory Analysis methods).

### 🔬 Multi-slice Integration

| Method | Version | Stage | GitHub Link | Article |
| :--- | :--- | :--- | :--- | :--- |
| **STAGATE** | v1.0.0 | Stage 1 (Preregistered) | [Link](https://github.com/zhanglabtools/STAGATE) | [Link](https://doi.org/10.1038/s41467-022-29439-6) |
| **DeepST** | github (1daa513) | Stage 1 (Preregistered) | [Link](https://github.com/JiangBioLab/DeepST) | [Link](https://doi.org/10.1093/nar/gkac901) |
| **GraphST** | v1.1.1 | Stage 1 (Preregistered) | [Link](https://github.com/JinmiaoChenLab/GraphST) | [Link](https://doi.org/10.1038/s41467-023-36796-3) |
| **PRECAST** | v1.6.5 | Stage 1 (Preregistered) | [Link](https://github.com/feiyoung/PRECAST) | [Link](https://doi.org/10.1038/s41467-023-35947-w) |
| **STG3Net** | github (c94bff4) | Stage 1 (Preregistered) | [Link](https://github.com/wenwenmin/STG3Net) | [Link](https://doi.org/10.1109/BIBM62325.2024.10822331) |
| **spatiAlign** | v1.0.2 | Stage 1 (Preregistered) | [Link](https://github.com/STOmics/Spatialign) | [Link](https://doi.org/10.1093/gigascience/giae042) |
| **SEDR** | github (ef48360) | Stage 1 (Preregistered) | [Link](https://github.com/JinmiaoChenLab/SEDR/) | [Link](https://doi.org/10.1186/s13073-024-01283-x) |
| **CellCharter** | v0.3.5 | Stage 1 (Preregistered) | [Link](https://github.com/CSOgroup/cellcharter) | [Link](https://doi.org/10.1038/s41588-023-01588-4) |
| **BANKSY** | v1.4.0 | Stage 1 (Preregistered) | [Link](https://github.com/prabhakarlab/Banksy) | [Link](https://doi.org/10.1038/s41588-024-01664-3) |
| **STADIA** | v1.0.1 | Stage 1 (Preregistered) | [Link](https://github.com/zhanglabtools/STADIA) | [Link](https://doi.org/10.1093/bioinformatics/btae611) |
| **SpaDo** | v1.2.0 | Stage 1 (Preregistered) | [Link](https://github.com/bm2-lab/SpaDo) | [Link](https://doi.org/10.1186/s13059-024-03213-x) |
| **STAMP** | v0.1.3 | Stage 1 (Preregistered) | [Link](https://github.com/JinmiaoChenLab/scTM) | [Link](https://doi.org/10.1038/s41592-024-02463-8) |
| **spaVAE** | github (3673cad) | Stage 1 (Preregistered) | [Link](https://github.com/ttgump/spaVAE) | [Link](https://doi.org/10.1038/s41592-024-02257-y) |
| **spCLUE** | github (bbd2c34) | Stage 1 (Preregistered) | [Link](https://github.com/EnchantedJoy/spCLUE) | [Link](https://doi.org/10.1186/s13059-025-03636-0) |
| **Tacos** | github (843e50b) | Stage 1 (Preregistered) | [Link](https://github.com/0617spec/tacos) | [Link](https://doi.org/10.1371/journal.pcbi.1012948) |
| **stClinic** | v0.0.10 | Stage 1 (Preregistered) | [Link](https://github.com/cmzuo11/stClinic) | [Link](https://doi.org/10.1038/s41467-025-60575-x) |
| **NicheCompass** | v0.2.3 | Stage 1 (Preregistered) | [Link](https://github.com/Lotfollahi-lab/nichecompass) | [Link](https://doi.org/10.1038/s41588-025-02120-6) |
| **STAligner** | v1.0.0 | Stage 1 (Preregistered) | [Link](https://github.com/zhoux85/STAligner) | [Link](https://doi.org/10.1038/s43588-023-00528-w) |
| **INSPIRE** | github (12b7516) | Stage 1 (Preregistered) | [Link](https://github.com/jiazhao97/INSPIRE) | [Link](https://doi.org/10.1038/s41588-026-02579-x) |
| **stMSA** | github (221730c) | Stage 1 (Preregistered) | [Link](https://github.com/hannshu/stMSA) | [Link](https://doi.org/10.1101/gr.280584.125) |
| **SPIRAL** | v1.0 | Stage 1 (Preregistered) | [Link](https://github.com/guott15/SPIRAL) | [Link](https://doi.org/10.1186/s13059-023-03078-6) |
| **STitch3D** | v1.0.3 | Stage 1 (Preregistered) | [Link](https://github.com/YangLabHKUST/STitch3D) | [Link](https://doi.org/10.1038/s42256-023-00734-1) |
| **SPACEL** | v1.1.8 | Stage 1 (Preregistered) | [Link](https://github.com/QuKunLab/SPACEL) | [Link](https://doi.org/10.1038/s41467-023-43220-3) |
| **SANTO** | github (b82a7b9) | Stage 1 (Preregistered) | [Link](https://github.com/leihouyeung/SANTO) | [Link](https://doi.org/10.1038/s41467-024-50308-x) |
| **PASTE** | v1.4.0 | Stage 1 (Preregistered) | [Link](https://github.com/raphael-group/paste) | [Link](https://doi.org/10.1038/s41592-022-01459-6) |
| **PASTE2** | v1.0.1 | Stage 1 (Preregistered) | [Link](https://github.com/raphael-group/paste2) | [Link](https://doi.org/10.1101/gr.277670.123) |
| **scSLAT** | v0.3.0 | Stage 1 (Preregistered) | [Link](https://github.com/gao-lab/SLAT) | [Link](https://doi.org/10.1038/s41467-023-43105-5) |
| **Spateo** | v1.1.0 | Stage 1 (Preregistered) | [Link](https://github.com/aristoteleo/spateo-release) | [Link](https://doi.org/10.1016/j.cell.2024.10.011) |
| **moscot** | v0.3.5 | Stage 1 (Preregistered) | [Link](https://github.com/theislab/moscot) | [Link](https://doi.org/10.1038/s41586-024-08453-2) |
| **STalign** | v1.0 | Stage 1 (Preregistered) | [Link](https://github.com/JEFworks-Lab/Stalign) | [Link](https://doi.org/10.1038/s41467-023-43915-7) |
| **GPSA** | v0.8 | Stage 1 (Preregistered) | [Link](https://github.com/andrewcharlesjones/spatial-alignment) | [Link](https://doi.org/10.1038/s41592-023-01972-2) |
| **CAST** | v0.4 | Stage 1 (Preregistered) | [Link](https://github.com/wanglab-broad/CAST) | [Link](https://doi.org/10.1038/s41592-024-02410-7) |

### 🧪 Spatial Multi-omics Integration

| Method | Version | Stage | GitHub Link | Article |
| :--- | :--- | :--- | :--- | :--- |
| **SpatialGlue** | v1.1.5 | Stage 1 (Preregistered) | [Link](https://github.com/JinmiaoChenLab/SpatialGlue) | [Link](https://doi.org/10.1038/s41592-024-02316-4) |
| **SMOPCA** | v0.1.1 | Stage 1 (Preregistered) | [Link](https://github.com/cmhimself/SMOPCA) | [Link](https://doi.org/10.1186/s13059-025-03576-9) |
| **COSMOS** | v1.0.1 | Stage 1 (Preregistered) | [Link](https://github.com/Lin-Xu-lab/COSMOS) | [Link](https://doi.org/10.1038/s41467-024-55204-y) |
| **spaMGCN** | github (77dfe67) | Stage 1 (Preregistered) | [Link](https://github.com/hongfeiZhang-source/spaMGCN) | [Link](https://doi.org/10.1186/s13059-025-03637-z) |
| **MultiGATE** | v0.1.0 | Stage 2 (Exploratory Analysis) | [Link](https://github.com/cuhklinlab/MultiGATE) | [Link](https://doi.org/10.1038/s41467-025-63418-x) |
| **SpatialMETA** | v0.0.3.0 | Stage 2 (Exploratory Analysis) | [Link](https://github.com/WanluLiuLab/SpatialMETA) | [Link](https://doi.org/10.1038/s41467-025-63915-z) |
| **SpaMosaic** | v1.0.3 | Stage 2 (Exploratory Analysis) | [Link](https://github.com/JinmiaoChenLab/SpaMosaic) | [Link](https://doi.org/10.1038/s41588-026-02573-3) |
| **MultiSP** | v1.1.1 | Stage 2 (Exploratory Analysis) | [Link](https://github.com/jinworks/MultiSP) | [Link](https://doi.org/10.1016/j.xgen.2026.101141) |
| **PRESENT** | v1.0.2 | Stage 2 (Exploratory Analysis) | [Link](https://github.com/lizhen18THU/PRESENT) | [Link](https://doi.org/10.1093/bib/bbag214) |
| **SMART** | v0.1.1 | Stage 2 (Exploratory Analysis) | [Link](https://github.com/Xubin-s-Lab/SMART-main) | [Link](https://doi.org/10.1038/s41467-026-70821-5) |
| **SSGATE** | github (706bc56) | Stage 1 (Preregistered) | [Link](https://github.com/Lv-BioInfo/SSGATE) | [Link](https://doi.org/10.1093/bib/bbae450) |
| **SWITCH** | github (cd575f9) | Stage 2 (Exploratory Analysis) | [Link](https://github.com/zzli123/SWITCH) | [Link](https://doi.org/10.1038/s43588-025-00891-w) |

## 📊 Dataset Information

The benchmark is built on 33 public source datasets spanning multiple species, tissues, and spatial omics technologies. Each source dataset is used to derive experimental and/or simulated benchmark instances.

| ID | Species | Tissue | Technology | Source | Article |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Human | Brain | Visium | [Link](https://github.com/LieberInstitute/HumanPilot) | [Link](https://doi.org/10.1038/s41593-020-00787-0) |
| 2 | Mouse | Brain | STARmap | [Link](https://zenodo.org/records/8316334) | [Link](https://doi.org/10.1126/science.aat5691) |
| 3 | Mouse | Brain | STARmap PLUS | [Link](https://singlecell.broadinstitute.org/single_cell/study/SCP1375) | [Link](https://doi.org/10.1038/s41593-022-01251-x) |
| 4 | Mouse | Brain | MERFISH | [Link](https://cellxgene.cziscience.com/collections/31937775-0602-4e52-a799-b6acdd2bac2e) | [Link](https://doi.org/10.1016/j.cell.2022.12.010) |
| 5 | Mouse | Brain (Olfactory bulb) | Stereo-seq | [Link](https://db.cngb.org/stomics/mosta/download/) | [Link](https://doi.org/10.1016/j.cell.2022.04.003) |
| 6 | Mouse | Brain | Slide-seqV2 | [Link](https://www.braincelldata.org/) | [Link](https://doi.org/10.1038/s41586-023-06818-7) |
| 7 | Mouse | Brain | MERSCOPE | [Link](https://github.com/AllenInstitute/abc_atlas_access/blob/main/descriptions/MERFISH-C57BL6J-638850.md) | [Link](https://doi.org/10.1038/s41586-023-06812-z) |
| 8 | Mouse | Brain | Xenium | [Link](https://zenodo.org/records/11120307) | [Link](https://doi.org/10.1038/s41592-025-02617-2) |
| 9 | Human | Lung | Visium | [Link](https://fetal-lung.cellgeni.sanger.ac.uk/visium.html) | [Link](https://doi.org/10.1016/j.cell.2022.11.005) |
| 10 | Mouse | Lung | Visium | [Link](https://www.ebi.ac.uk/biostudies/studies/S-BSST1409) | [Link](https://doi.org/10.1038/s41588-024-01819-2) |
| 11 | Human | Heart | Visium | [Link](https://www.heartcellatlas.org/) | [Link](https://doi.org/10.1038/s41586-023-06311-1) |
| 12 | Mouse | Heart | Visium | [Link](https://figshare.com/collections/Reovirus_Induced_Myocarditis/5726372) | [Link](https://doi.org/10.1038/s44161-022-00138-1) |
| 13 | Human | Liver | Visium | [Link](https://www.livercellatlas.org/index.php) | [Link](https://doi.org/10.1016/j.cell.2021.12.018) |
| 14 | Mouse | Liver | Visium | [Link](https://www.livercellatlas.org/index.php) | [Link](https://doi.org/10.1016/j.cell.2021.12.018) |
| 15 | Mouse | Brain | Visium | [Link](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE220442) | [Link](https://doi.org/10.1186/s40478-022-01494-6) |
| 16 | Mouse | Embryo | Visium | [Link](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE237308) | [Link](https://doi.org/10.1038/s41467-023-40155-7) |
| 17 | Human | Bowel | Visium | [Link](https://zenodo.org/records/7760264) | [Link](https://doi.org/10.1038/s41698-023-00488-4) |
| 18 | Human | Prostate | Visium | [Link](https://data.mendeley.com/datasets/svw96g68dv/1) | [Link](https://doi.org/10.1038/s41586-022-05023-2) |
| 19 | Human | Pancreas | Visium | [Link](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211895) | [Link](https://doi.org/10.1016/j.crmeth.2022.100340) |
| 20 | Human | Breast | Visium | [Link](https://cf.10xgenomics.com/samples/spatial-exp/1.1.0/V1_Breast_Cancer_Block_A_Section_2/V1_Breast_Cancer_Block_A_Section_2_web_summary.html) | N/A |
| 21 | Mouse | Brain | MERFISH | [Link](https://zenodo.org/records/8316334) | [Link](https://doi.org/10.1038/s41586-021-03705-x) |
| 22 | Mouse | Embryo | Stereo-seq | [Link](https://db.cngb.org/stomics/mosta/download/) | [Link](https://doi.org/10.1016/j.cell.2022.04.003) |
| 23 | Mouse | Brain | Visium | [Link](https://figshare.com/collections/Squidpy_a_scalable_framework_for_spatial_single_cell_analysis/5273297/1) | N/A |
| 24 | Mouse | Brain | Visium HD | [Link](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-mouse-brain-he) | N/A |
| 25 | Mouse | Brain (Olfactory bulb) | Visium | [Link](https://www.10xgenomics.com/datasets/adult-mouse-olfactory-bulb-1-standard-1) | N/A |
| 26 | Mouse | Brain | MERFISH | [Link](https://alleninstitute.github.io/abc_atlas_access/descriptions/Zhuang-ABCA-1.html) | [Link](https://doi.org/10.1038/s41586-023-06808-9) |
| 27 | Mouse | Brain (Olfactory bulb) | Slide-seqV2 | [Link](https://ftp.cngb.org/pub/SciRAID/stomics/STDS0000172/stomics/STSP0005412/) | [Link](https://doi.org/10.1038/s41593-022-01030-8) |
| 28 | Mouse | Brain | Visium | [Link](https://genographix.com/home) | [Link](https://doi.org/10.1038/s41592-024-02325-3) |
| 29 | Mouse | Brain (Olfactory bulb) | Visium | [Link](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153859) | [Link](https://doi.org/10.1093/nar/gkad169) |
| 30 | Mouse | Brain | Spatial ATAC-RNA-seq | [Link](https://zenodo.org/records/13932144) | [Link](https://doi.org/10.1038/s41586-023-05795-1) |
| 31 | Mouse | Embryo | MISAR-seq | [Link](https://www.biosino.org/node/project/detail/OEP003285) | [Link](https://doi.org/10.1038/s41592-023-01884-1) |
| 32 | Human | Lymph node | Visium (RNA+Protein) | [Link](https://zenodo.org/records/12654113) | [Link](https://doi.org/10.1101/2024.10.02.616189) |
| 33 | Human | Tonsil | Visium (RNA+Protein) | [Link](https://zenodo.org/records/12654113) | [Link](https://doi.org/10.1101/2024.10.02.616189) |

## ⚙️ Requirements and Installation

In our benchmark, each integration method was executed inside an isolated [Singularity](https://sylabs.io/singularity/) container (`.sif`) orchestrated by [Nextflow](https://www.nextflow.io/) (v25.10.2.10555) to guarantee consistent software dependencies across HPC compute nodes. Because the compiled `.sif` container images total tens of gigabytes, pre-built `.sif` binaries are not hosted in this repository. Users can:

1. **Build method-specific environments or containers** from the official repositories and exact package versions / Git commits documented in the **Methods Information** tables above; or
2. **Create standalone Conda environments** using the complete exported container environment specifications (`45` `.yaml` files covering all `44` integration methods plus `evaluation.yaml`) provided under `conda_info/`:

```bash
conda env create -f conda_info/<method>.yaml
conda activate <method>
```

Before running the LISI evaluation metrics (`src/metrics_py/lisi.py`), compile the bundled C++ kNN graph helper once:

```bash
cd src/metrics_py/knn_graph && g++ -std=c++11 -O3 knn_graph.cpp -o knn_graph.o
```

To execute the Nextflow workflow template on an HPC cluster, verify that Nextflow and Singularity/Apptainer are available:

```bash
nextflow -version
singularity --version
```

## 🚀 Benchmarking Workflow and Demo Dataset

### Repository Structure & Demo Dataset (`demo_data/SD44/`)

- **`src/tools_py/`**: Complete Python/R runner wrappers (`48` task scripts covering all `44` integration methods), shared multi-omics helpers (`spatial_multiomics_common.py`), and pre-tuned hyperparameter tables (`best_params.csv`, `best_params_omics.csv`).
- **`src/metrics_py/` & `src/shared_py/`**: Complete implementations of all evaluation metrics, HVG/SVG gene selection (`SPARK-X`), clustering wrappers (`mclust`, Leiden), and `AnnData` validation helpers.
- **`src/main.nf`, `src/nextflow.config`, & `src/modules/`**: A Nextflow (DSL2) workflow template/demo illustrating how dataset loading (`LoadDatasets`), per-method execution (`RunBANKSY` template), and metric evaluation (`RunEvaluation`) are connected on SLURM + Singularity clusters. See `src/README.md` for module-level documentation.
- **`demo_data/SD44/adata.h5ad`**: An example multi-slice benchmark dataset formatted in the standardized `SOI_Bench` `AnnData` schema (with per-slice `AnnData` objects stored in `adata.uns['dataset']` and task metadata in `adata.uns['config']`), which can be passed directly to `src/tools_py/run_<Tool>.py` or configured in `src/nextflow.config` (`params.datasets = ['SD44']`) for testing.

### Running the Nextflow Workflow Template

After updating the cluster placeholders (`params.base_dir`, container paths, and SLURM queue names) in `src/nextflow.config`:

**Option 1: Run Nextflow directly** (interactive or within a `screen`/`tmux` session):

```bash
cd src
nextflow run main.nf
```

**Option 2: Submit via SLURM `sbatch`** (recommended for HPC clusters):

```bash
#!/bin/bash
#SBATCH --job-name=soi_bench
#SBATCH --output=logs/nf_%j.log
#SBATCH --time=24:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2

cd src
nextflow run main.nf -with-trace -resume
```

Save the script above as `run.sh` and submit with `sbatch run.sh`. Nextflow runs as a lightweight coordinator process and dispatches compute-intensive method tasks as individual SLURM jobs defined in `nextflow.config`.

### Resource Configuration & Parameter Search

GPU-accelerated methods are dispatched to GPU partitions (`python_gpu_process`), while CPU/R methods use `python_cpu_process` or `r_process`. For methods with tunable hyperparameters (such as `knn` and `pcs`), `main.nf` supports grid sweeps via `param_space` and automatically loads pre-selected configurations from `best_params.csv` and `best_params_omics.csv`:

```groovy
param_space = [
    seed: [42, 101, 123, 456, 789],
    knn:  [5, 10, 15, 20, 30],
    pcs:  [10, 20, 30, 50, 100, 150, 200],
    gene: ['all']
]
```

All random seeds are fixed across Python and R to ensure deterministic replication across runs.

## 🤖 LLM-Assisted Method Recommendation Agent (`docs/` Web App & `soi_bench_agent/` CLI)

We provide both a **zero-install browser web application** (`docs/`) and a **multi-turn terminal CLI package** (`soi_bench_agent/`), grounded in the identical empirical `SOI_Bench` knowledge base across all 44 benchmarked methods, 118 experimental and simulated datasets, and 314 evaluation scenarios. Given a user's dataset profile (integration task, spatial platform, species, tissue, number of slices/modalities, dataset scale, and runtime/memory constraints), the agent retrieves empirical rankings and provides scenario-specific method recommendations and trade-off analyses.

### Option A: Interactive Web Interface (Zero Installation)

- **Online (GitHub Pages)**: Visit **[https://paul-yph.github.io/SOI_Bench/](https://paul-yph.github.io/SOI_Bench/)**
- **Local Offline Browser**: Double-click `docs/index.html` directly in any modern web browser (no local server or Python installation required).
- **Bring Your Own Key (for Natural-Language Q&A)**: Use the right-hand Dataset Profile filter panel without an API key for exact benchmark lookups, or click **API Key Settings** in the top bar to connect your own OpenAI (or OpenAI-compatible) API key for free-text conversation and cross-scenario reasoning.

### Option B: Local Terminal CLI (`soi_bench_agent/`)

Quick start (using [`uv`](https://docs.astral.sh/uv/)):

```bash
cd soi_bench_agent
cp .env.example .env   # set OPENAI_API_KEY in .env (optional: runs deterministic local retrieval if unset)
uv sync
uv run soi-bench-agent chat
```

See [`soi_bench_agent/README.md`](soi_bench_agent/README.md) for full configuration and usage details.

## 📬 Contact & License

This project is released under the [MIT License](LICENSE). For questions or issues, please contact [penghui.yang@yale.edu](mailto:penghui.yang@yale.edu).
