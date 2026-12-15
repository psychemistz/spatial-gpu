# spatial-gpu

**GPU-accelerated spatial omics analysis framework for the scverse ecosystem**

[![CI](https://github.com/psychemistz/spatial-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/psychemistz/spatial-gpu/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://psychemistz.github.io/spatial-gpu/)
[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org)

spatial-gpu is a pure-Python reimplementation of [SpaCET](https://github.com/data2intelligence/SpaCET) with full GPU acceleration. The entire pipeline -- deconvolution, cell-cell interaction, gene set scoring, spatial correlation, and SecAct signaling -- runs on GPU when available, with automatic CPU fallback. Zero R dependency.

## Installation

```bash
pip install spatial-gpu            # CPU
pip install spatial-gpu[cuda]      # GPU (CUDA 12.x)
pip install spatial-gpu[secact]    # + SecAct
pip install spatial-gpu[all]       # Everything
pip install "spatial-gpu[flashreg]"  # + deconvolution (FlashReg's engine)
```

Deconvolution (`deconvolution` and the `deconvolution_*` functions) solves on
[FlashReg](https://github.com/data2intelligence/FlashRegPy)'s engine, `flashregpy`, installed by the
`flashreg` extra (pinned to the FlashRegPy tag `v0.3.1`). FlashRegPy is private until FlashReg's
release, so the extra needs access to that repository and `[all]` does not include it. Without
`flashregpy`, `import spatialgpu` and every other step work; deconvolution raises an `ImportError`
that names the extra.

### Docker

```bash
docker run -it --rm -v $(pwd):/workspace psychemistz/spatial-gpu:latest       # CPU
docker run -it --rm --gpus all -v $(pwd):/workspace psychemistz/spatial-gpu:gpu  # GPU
```

Available tags: `latest`, `gpu`, `with-r`, `gpu-with-r`. See [DOCKER.md](DOCKER.md) for details.

## Quick Start

```python
import spatialgpu.deconvolution as spacet

# Load and deconvolve
adata = spacet.create_spacet_object_10x("path/to/visium/")
adata = spacet.quality_control(adata)
adata = spacet.deconvolution(adata, cancer_type="BRCA")

# Cell-cell interaction
adata = spacet.cci_colocalization(adata)
adata = spacet.cci_lr_network_score(adata)

# Visualize
spacet.visualize_spatial_feature(adata, spatial_type="CellFraction", spatial_features=["All"])
```

## Tutorials

Full documentation at **[psychemistz.github.io/spatial-gpu](https://psychemistz.github.io/spatial-gpu/)**

| Tutorial | Topic |
|----------|-------|
| [T1: Visium BC](https://psychemistz.github.io/spatial-gpu/visium_BC.html) | Deconvolution + CCI + interface analysis |
| [T2: Old ST PDAC](https://psychemistz.github.io/spatial-gpu/oldST_PDAC.html) | Matched scRNA-seq deconvolution |
| [T3: Hi-Res ST CRC](https://psychemistz.github.io/spatial-gpu/hiresST_CRC.html) | High-resolution deconvolution |
| [T4: Gene Set Score](https://psychemistz.github.io/spatial-gpu/GeneSetScore.html) | Hallmark, CancerCellState, TLS scoring |
| [T5: Spatial Correlation](https://psychemistz.github.io/spatial-gpu/SpatialCorrelation.html) | Moran's I (univariate, bivariate, pairwise) |
| [T6: Signaling Patterns](https://psychemistz.github.io/spatial-gpu/stPattern.html) | SecAct + NMF patterns + velocity |
| [T7: Cell-Cell Communication](https://psychemistz.github.io/spatial-gpu/stCCC.html) | Single-cell CCC (CosMx 443K cells) |

## GPU Acceleration

GPU is used automatically when CuPy is installed. Every pipeline step has a GPU code path:

| Function | What it accelerates |
|----------|-------------------|
| `deconvolution` | Constrained least squares on FlashReg's CUDA kernel |
| `cormat` | Spearman/Pearson correlation |
| `cci_colocalization` | Pairwise Spearman |
| `cci_lr_network_score` | Bipartite edge swap + permutation scoring |
| `distance_to_interface` | Pairwise distance + permutation test |
| `gene_set_score` | UCell rank-based scoring |
| `secact_signaling_patterns` | Spearman filtering + NMF |
| `secact_signaling_velocity` | Spatial weight matrix ops |
| `cal_weights` | RBF kernel spatial weights |
| `spatial_neighbors` | kNN graph construction |
| `nhood_enrichment` | Permutation test with CUDA kernel |

```python
import spatialgpu as sp
sp.set_backend("auto")  # GPU if available, else CPU
sp.set_backend("gpu")   # Force GPU (raises if unavailable)
sp.set_backend("cpu")   # Force CPU
```

## Deconvolution solvers

`deconvolution(..., solver=...)` runs SpaCET 1.4.0's `SpatialDeconv` as `flashregpy.spacet_deconv`.
Each mode is one of FlashReg's solvers:

| Mode (`solver=`) | FlashReg solver | What it computes | Device |
|----------|-----------------|------------------|--------|
| `"auto"` (default) | `exact` | The exact optimum of SpaCET's constrained least squares, both passes, every level | GPU (CUDA kernel) or CPU (OpenMP kernel) |
| `"r_compat"` | `spacet` | SpaCET's own `constrOptim` search: identical to R SpaCET 1.4.0 on its goldens | CPU |
| `"fast"` | `fast` | NNLS rescaled to the bound at Level 1; exact at Level 2 | GPU or CPU |

FlashReg's solver names are accepted as aliases with identical results: `solver="exact"` is `"auto"` and
`solver="spacet"` is `"r_compat"`.

Changes from spatial-gpu's own solvers, which FlashReg's engine replaced:

- `"auto"` used NNLS with a rescale wherever the lower bound on the sum is 0 (Level 1, and the
  Macrophage sub-lineages when `MacrophageOther` is on) and the exact QP elsewhere. It is now the exact
  QP everywhere. A fraction changes only on a spot whose NNLS fractions summed above the bound.
- A spot with no non-malignant fraction left (`theta_sum <= 0.01`) is split as SpaCET splits it,
  `theta_sum / k` before the final clip, so a fully malignant spot reports `Unidentifiable` = 1e-5
  (it was 0).
- `"r_compat"` was a port of R's `constrOptim`. It now runs FlashReg's clean-room implementation, which
  reproduces SpaCET 1.4.0 exactly on its golden outputs. A spot whose start lies outside the
  constraint region raises a `ValueError`; before, it returned the start point.
- `"fast"` solved Level 2 by NNLS, trust-constr (CPU) or projected gradient (GPU). Level 2 is now exact.
- An unknown `solver` raises a `ValueError`; before, it ran `"auto"`.
- A reference with collinear profiles (a duplicated profile, or more cell types than genes) no longer
  fails the Level-2 solve.

## Citation

If you use spatial-gpu in your research, please cite:

Beibei Ru, Jinlin Huang, Yu Zhang, Kenneth Aldape, Peng Jiang. Estimation of cell lineages in tumors from spatial transcriptomics data. *Nature Communications* 14, 568 (2023). [Full Text](https://www.nature.com/articles/s41467-023-36062-6)

```bibtex
@article{ru2023spacet,
  title={Estimation of cell lineages in tumors from spatial transcriptomics data},
  author={Ru, Beibei and Huang, Jinlin and Zhang, Yu and Aldape, Kenneth and Jiang, Peng},
  journal={Nature Communications},
  volume={14},
  pages={568},
  year={2023},
  doi={10.1038/s41467-023-36062-6}
}
```

## Related Projects

- [SpaCET](https://github.com/data2intelligence/SpaCET) -- Original R package
- [SecActPy](https://github.com/data2intelligence/SecActpy) -- Secreted protein activity
- [Squidpy](https://squidpy.readthedocs.io/) -- Spatial single-cell analysis
- [Scanpy](https://scanpy.readthedocs.io/) -- Single-cell analysis

## License

BSD 3-Clause for spatial-gpu's own code. See [LICENSE](LICENSE). The deconvolution code is a Python translation of [SpaCET](https://github.com/data2intelligence/SpaCET) (GPL-3), and `spatialgpu/data/` holds data converted from SpaCET; both keep SpaCET's licence. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
