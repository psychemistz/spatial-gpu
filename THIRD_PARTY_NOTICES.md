# Third-party notices

spatial-gpu's own code is licensed under BSD-3-Clause (see `LICENSE`). It reimplements methods from,
and ships data converted from, the projects below, which keep their own licences.

## SpaCET

- **Source:** <https://github.com/data2intelligence/SpaCET>
- **Author:** Beibei Ru
- **Licence:** GPL-3

**Code.** The deconvolution pipeline and its extensions are Python translations of SpaCET's R
functions:

- `spatialgpu/deconvolution/core.py`: `inferMal_cor`, `SpatialDeconv`
- `extensions.py`: `SpaCET.deconvolution.malignant` and related functions
- `spatial_correlation.py`: `calWeights`, `SpatialCorrelation`
- `io.py`: `utilities.R`

The constrained solves run in FlashReg's engine (`flashregpy.spacet_deconv`).

**Data.** Every file under `spatialgpu/data/` is converted from SpaCET's bundled `inst/extdata`:

- `cancerDict_*` and `cancerDictionary_index.json`, from `cancerDictionary.rda`
- `combRef_*`, from `combRef_0.5.rda`
- `Ref_Normal_LIHC_*`, from `Ref_Normal_LIHC.rda`
- `GeneSets/`
- `Ramilowski2015.txt`
- `Mouse2Human_filter.csv`

These files remain under SpaCET's licence.

`Ramilowski2015.txt` is the ligand–receptor list from Ramilowski et al., *Nat. Commun.* 6, 7866
(2015), as distributed with SpaCET.

## MUDAN

- **Source:** <https://github.com/JEFworks/MUDAN>
- **Authors:** Fan et al.

`spatialgpu/deconvolution/mudan.py` reimplements the MUDAN normalization and clustering steps that
SpaCET uses internally. See the upstream repository for its licence.
