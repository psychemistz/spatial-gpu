# Technical debt ledger: spatial-gpu

Pass 1 · 2026-12-04 · base `main` 8a26c75 · branch `chore/techdebt-pass-1`

**Status (2026-12-05):**

- HIGH: H1–H15 fixed and verified on CPU, and on an L40S for the GPU paths (job 55888309). H15 was
  checked against the cellpose 3.1.1.3 and 4.2.1.1 wheels.
- MEDIUM FIX: 30 of 30 fixed (M17 GPU-verified in job 55889038, which also ran the tracked
  scripts/slurm_test_gpu.sh). M18 and M26 are partly done.
- LOW FIX: L1–L5 done (Pass 2), except the .gitignore cleanup, which became decision D-L7.
  L2–L4 were checked output-identical with a before/after harness (see 4a); the whole tracked GPU
  suite ran on the final code (job 55891705: 504 passed, 22 skipped, 0 failed; log in
  /scratch/cluster_scratch/parks34/sg_techdebt_gpu/tests_gpu_55891705.out).
- DECISION items are open (sections 1e, 3, 4b). In section 7, N1 and N2 are closed (both match R)
  and N3 is fixed.

This ledger combines a repository review (correctness) and a tech-debt scan. The scan follows the
`techdebt` checklist: duplication, dead code, outdated patterns, smells, and missing best practice.

---

## How to read this ledger

Every finding is listed as:

```
ID   file:line                               SEVERITY · CLASS · status
     Defect   what is wrong
     Impact   concrete consequence for a user (why it matters)
     Action   the fix (FIX), the reason (KEEP), or the question (DECISION)
     Verify   how a test proves it (FIX); "fails before" names the check that must fail on main
```

**Severity**

- **HIGH**: wrong results, a crash or hang, data loss, a security issue, or a test that cannot fail
  on a critical path.
- **MEDIUM**: a real maintainability, robustness, performance or UX defect.
- **LOW**: style, naming, or a minor smell.

**Class**

- **FIX**: safe and verifiable by a test, and it clearly improves the code.
- **KEEP**: intentional, constrained by the public API, or a generic smell with no concrete gain.
  The reason is given.
- **DECISION**: needs the maintainer, because it changes behaviour, the API or policy.

**Rules for FIX items**

- Numerics are frozen except where the item is itself a correctness bug.
- Refactors must produce identical output.
- The public API is frozen: no renames, removals, new defaults or signature changes.

**Evidence tags**

- `[verified]`: reproduced with a runnable snippet during this review.
- `[read]`: established by reading the code.
- `[unverified]`: plausible, but not reproducible here.

**Already fixed in PR #3/#4; not re-listed here:**

- Ward.D emulation
- spot alignment in plots, SecAct and `cci_cell_type_pair`
- the `generate_ref` annotation order
- DE BH over all genes
- exact Level-2 QP
- UCell
- kNN self-loops
- Ripley F/G
- NaN cluster labels
- `gpu_cdist`
- the batched edge swap
- CoxPH exception handling
- `read_xenium`
- co-occurrence (now squidpy's definition)
- the Docker CI gate
- Jupyter exposure

---

## Summary

| Severity | FIX | DECISION | KEEP |
|----------|----:|---------:|-----:|
| HIGH     | 15 (H1–H15) | 3 (D-H1–D-H3) | 0 |
| MEDIUM   | 30 (M1–M30) | 12 (D-M1–D-M12) | 0 |
| LOW      | 5 bundles (L1–L5) | 7 (D-L1–D-L7) | 9 (K1–K9) |

The HIGH items cluster in four places:

1. **Code paths that were never tested:**
   - GPU radius graph
   - `export_to_spatialdata`
   - the CSV/parquet readers
   - `deconvolution_malignant`
2. **CPU/GPU divergence on real data shapes.** One example: the Visium grid puts 36% of neighbour pairs
   exactly at the default radius.
3. **Positional alignment** in the two plots that PR #3 missed.
4. **Segmentation edge cases:** a hang, crashes, and tiling.

---

## 1. HIGH

### 1a. Deconvolution

```
H1   deconvolution/core.py:113-118                   HIGH · FIX · fixed f7865fd   [verified]
     Defect   deconvolution() stores a fresh load_comb_ref() as uns[...]["Ref"]. That is not the
              reference it actually used: for LIHC/CHOL the used reference also includes
              Hepatocyte/Cholangiocyte. The stored object is the lru_cache instance itself
              (`Ref is load_comb_ref()`), and a bare `except Exception` hides load errors.
     Impact   deconvolution_malignant never subtracts Hepatocyte/Cholangiocyte, so malignant
              fractions are over-estimated for LIHC/CHOL. cci_colocalization gives NaN
              reference_rho for those cell types. Editing the stored Ref in place corrupts every
              later run in the process.
     Action   Return the used ref from _deconvolution_python and store copy.deepcopy(ref).
              Remove the reload and the try/except.
     Verify   deconvolution(adata, "LIHC"): "Hepatocyte" in Ref["refProfiles"].columns and
              Ref is not load_comb_ref(). Both fail before the fix.

H2   deconvolution/extensions.py:740-745, 943-956    HIGH · FIX · fixed 0025f45   [verified]
     Defect   New malignant states are never written into Ref["lineageTree"], so the guard
              "already includes multiple malignant states" can never fire. Both entry points
              (the default path and custom_scrnaseq) have this problem.
     Impact   A second deconvolution_malignant call silently duplicates the "Malignant cell
              state A..." rows. The duplicate index labels then break .loc downstream.
     Action   Store a copied Ref with lineageTree[malignant] = state names, in both paths.
     Verify   A second call raises ValueError. Before the fix it duplicates rows.
```

### 1b. CPU/GPU parity

```
H3   deconvolution/spatial_correlation.py:533-539    HIGH · FIX · fixed 76bd35e  GPU-verified 55888309   [verified]
     Defect   The GPU cal_weights decides `d <= radius` from gpu_cdist's ||a||²+||b||²-2ab
              distances. io.py puts Visium spots on an exact grid, so about 36% of neighbour pairs
              sit exactly at radius=200 µm. Rounding then decides those pairs at random.
     Impact   On an 80x40 Visium grid, 2,726 in/out decisions differ from the exact CPU distance.
              Each affected pair has weight e^-2. Moran's I and the SecAct patterns/velocity
              differ on GPU nodes once there are more than 1000 spots. The PR #3 test used
              random coordinates, so it could not hit a tie.
     Action   Use the GPU only to select candidates (d <= r·(1+1e-6)). Recompute the exact
              distance from coordinate differences and keep (d>0)&(d<=r), exactly as the CPU does.
     Verify   Add a Visium hex-grid case to TestGPUCalWeightsEquivalence (GPU job).
              Today nnz and entries differ.

H4   deconvolution/secact.py:301-309                  HIGH · FIX · fixed 0b0ce17  GPU-verified 55888309   [verified]
     Defect   The GPU Spearman filter in secact_signaling_patterns gives constant rows r=0, p=1.
              The CPU gives NaN, and NaN is excluded from BH.
     Impact   A constant row is common: any protein whose z-scores are all negative becomes all
              zeros after clip(lower=0). With 400 proteins, half of them constant, the CPU kept 81
              proteins and the GPU kept 64.
     Action   Set NaN where the denominator is 0. Factor the filter into
              _sp_correlation_filter(act, expr, xp); secact_spatial_ccc (1086-1106) repeats it.
     Verify   Call the helper with xp=numpy on constant rows: padj must equal scipy + BH.

H6   graph/neighbors.py:398, 419-423                  HIGH · FIX · fixed c376f37  GPU-verified 55888309   [verified]
     Defect   _radius_graph_gpu has the bug class fixed for kNN in PR #3. It computes float32
              distances by expansion on uncentred coordinates and excludes self-pairs with
              `dist > 0`. On CPU (472-475), coincident points stay in connectivities but are
              dropped from distances.
     Impact   At Xenium-scale coordinates, 276 of 3000 cells get self-loops. Edges are wrong:
              286 against 212 true edges, with distances off by up to 2.5 units.
     Action   Centre the coordinates and use float64. Mask i==j by index and zero rounding
              residue. On CPU, drop only the diagonal from both matrices.
     Verify   GPU vs CPU radius graph at coordinates +1e4. A duplicate-coordinate case must have
              an empty diagonal and conn.nnz == dist.nnz.

H10  graph/analysis.py:124, 172-187, 242              HIGH · FIX · fixed dbbbdc9  GPU-verified 55888309   [read]
     Defect   nhood_enrichment counts are float32, so they saturate at 2^24. The GPU kernel
              reads indptr/indices assuming CSR.
     Impact   Above about 16.7M edges for one cluster pair, the z-scores are silently wrong.
              CSC input gives transposed counts, COO input raises, and explicit zeros are counted
              on GPU but not on CPU.
     Action   Normalise the adjacency once: csr_matrix, eliminate_zeros, sum_duplicates.
              Use int64 counts (CPU) and unsigned long long atomicAdd (GPU).
     Verify   CSR, CSC, COO and explicit-zero inputs give equal counts; the counts dtype is
              integer.
```

### 1c. Plots, I/O and graph transforms

```
H5   deconvolution/visualization.py:501-574, 1052    HIGH · FIX · fixed fe696e3   [verified]
     Defect   visualize_cell_type_pair matches spot groups (in propMat order) to coordinates and
              LR scores (in obs order) by position. _prepare_interface does the same.
     Impact   An IndexError when deconvolution dropped a spot. When the order differs, the plot is
              wrong: only 10 of 17 "Both" spots were drawn in the right place.
     Action   Reindex with _align_to_spots (as in PR #3). Reindex LR values by
              LRNetworkScore_columns.
     Verify   Reuse the existing _drop_first_spot / reversed-column fixtures.

H7   graph/neighbors.py:561-581                       HIGH · FIX · fixed 68a4411   [verified]
     Defect   transform="cosine" takes the cosine of raw coordinate vectors, measured from the
              origin.
     Impact   Shifting the tissue by 1000 changes the weights by up to 0.28. The result does not
              match squidpy, which uses cosine_similarity(adj); the maximum difference is 1.0.
     Action   Use sklearn cosine_similarity(adj, dense_output=False).
     Verify   Match sq.gr.spatial_neighbors(transform="cosine"); the result is translation-invariant.

H8   io/writers.py:146-182                            HIGH · FIX · fixed c10dca2   [verified]
     Defect   export_to_spatialdata always crashes. With spatialdata 0.4.0 it fails with
              "Column 'radius' not found". It also passes the wrong region/instance keys and uses
              the wrong SpatialData constructor.
     Impact   The documented export does not work at all.
     Action   Add a radius column and obs region/cell_id, and call
              SpatialData(shapes={..}, tables={..}).
     Verify   Round-trip test with importorskip("spatialdata").

H9   io/readers.py:384-401, 440-459                   HIGH · FIX · fixed 30eb046   [verified]
     Defect   With coord_file=None, read_spatial_csv/parquet load x_col/y_col as genes and set
              no obsm.
     Impact   var gets "x" and "y" as genes, and there are no coordinates.
     Action   Pop x_col/y_col out of counts into obsm[spatial_key].
     Verify   A CSV with x/y columns gives 2 genes and correct obsm (the same test for parquet).
```

### 1d. Segmentation and visualization

```
H11  segmentation/evaluation.py:190-212               HIGH · FIX · fixed 6fa2f2b   [verified]
     Defect   With iou_threshold <= 0, greedy matching never ends: best_iou stays 0 and index -1
              keeps being appended.
     Impact   compute_segmentation_metrics hangs forever. In this review it returned in 0.9 s at
              0.5 and had still not returned after 115 s at 0.0.
     Action   Break when best_pred_idx < 0 or best_iou < threshold.
     Verify   With threshold 0.0 the call returns TP=2 (run under a timeout).

H12  visualization/plotting.py:227-234                HIGH · FIX · fixed 3e0f5c9   [verified]
     Defect   With a single gene, spatial_heatmap wraps a 1x4 axes array into shape (1,1,4).
     Impact   AttributeError for one gene with the default n_cols.
     Action   plt.subplots(..., squeeze=False); drop the three reshape branches.
     Verify   One gene gives 4 axes, 3 of them hidden.

H13  segmentation/transcript.py:72-74, 292-298        HIGH · FIX · fixed 50bdee3   [read]
     Defect   density[cid] is indexed by the raw cell ID. Out-of-bounds or NaN transcripts are
              clipped onto the edge pixels.
     Impact   IndexError for non-contiguous labels (for example after remove_edge_cells or a
              tiled merge). Transcripts outside the image are counted for cells at the edge.
     Action   Map IDs to positions. Assign out-of-bounds transcripts to 0.
     Verify   A mask with id 5 does not raise; an off-image transcript gets cell 0.

H14  segmentation/core.py:188; utils.py:164-244       HIGH · FIX · fixed 6cdd127   [read]
     Defect   overlap == tile_size raises a range() ValueError. overlap > tile_size silently
              returns an all-zero mask.
     Impact   An empty segmentation with no error.
     Action   Validate 0 <= overlap < tile_size. Splitting cells larger than the overlap is D-H1b.
     Verify   overlap >= tile_size raises ValueError.

H15  pyproject.toml:67; segmentation/models.py:93,142 HIGH · FIX · fixed f619f49   [verified]
     Defect   cellpose>=2.0 has no upper bound. Confirmed from the wheels: cellpose 4.2.1.1 has
              no models.Cellpose (only CellposeModel, which ignores model_type) and its eval
              returns 3 values; cellpose 3.1.1.3 matches the calls made here.
     Impact   A fresh `pip install spatial-gpu[segmentation]` may crash on the default model.
     Action   Pin cellpose>=2.0,<4. If cellpose 4 is installed anyway, raise ImportError naming
              'cellpose<4' instead of an AttributeError.
     Verify   TestCellposeApi: stubbed cellpose.models in the v3 shape segments correctly; the v4
              shape raises the clear error; the pyproject spec admits 3.1.1 and excludes 4.0.
              The last two failed before the fix.
```

### 1e. HIGH decisions

```
D-H1 segmentation/models.py:327-388                   HIGH · DECISION      [read]
     Defect   The ensemble vote/union/intersection reduces masks to foreground and relabels them
              with ndimage.label, so touching cells merge into one. A failing model is dropped
              with only a warning.
     Question Rewrite the ensemble as an instance-level consensus (behaviour change), or document
              it as foreground-only? At minimum, record the dropped models in result.metadata.
D-H1b segmentation tiling (merge_tiled_masks)
     Question Cells larger than the overlap are split into two IDs. Change the merge rule
              (behaviour change)?

D-H2 benchmarks/pseudobulk.py:186-187, 289            HIGH · DECISION      [read]
     Defect   Ground truth is the Dirichlet draw, not the realised cell_counts/n. Titration
              rounding makes totals differ from n_cells_per_sample.
     Question Switch the truth to the realised fractions? This changes published benchmark
              numbers.

D-H3 tests/test_deconvolution/test_integration.py, test_core.py:174-208   HIGH · DECISION
     Defect   All 24 R-parity tests always skip, because /validation/ is gitignored and absent.
              Even with the data present, they only check the R CSV files or use loose bounds.
     Question Commit a small R reference fixture (a few hundred spots) and tighten the bounds,
              or delete the data-only tests and document R parity as a manual check?
```

---

## 2. MEDIUM · FIX

### 2a. Deconvolution and SecAct

```
M1   deconvolution/core.py:1340-1345, 1455, 1562      [verified]
     Status   fixed 4baf5d2
     Defect   n_jobs>1 is slower: the closures capture the whole B, and joblib pickles it for
              every batch. Measured 1.79 s with n_jobs=1 against 4.79 s with n_jobs=4.
     Action   Use a module-level worker over spot chunks. Output is identical.
     Verify   array_equal between n_jobs=1 and n_jobs=2.

M2   tests/ (deconvolution)
     Status   fixed 3a8e15b
     Defect   No tests cover deconvolution_malignant, the custom-scRNA path, the LIHC/CHOL merge,
              or the >20k-spot path (_infer_mal_large, chunked Stage 2). H1 and H2 both sit in
              this untested code.
     Action   Synthetic-Visium tests with LARGE_DATASET_THRESHOLD and CHUNK_SIZE monkeypatched.

M3   deconvolution/extensions.py:442-545                [verified]
     Status   fixed 122f914 (pin 2812dc6)
     Defect   The custom path copies four helpers. That duplication is why H2 is broken in both
              places.
     Action   Reuse the helpers. Output is identical. _prepare_counts gains to_human (the custom
              path passes False, see D-M2); _merge_and_store_results gains parent.
     Verify   propMat, obsm and malRef columns equal tests/data/custom_malignant.npz (recorded
              at cb2f383, atol 1e-9); states recorded, second call refused. A mutation of the
              custom merge fails both tests.

M4   deconvolution/secact.py:1343-1356                 [verified]
     Status   fixed 3456062
     Defect   secact_survival_data(cutoff="median") puts NaN samples in the "low" group.
     Action   Drop NaN first, as secact_coxph_regression does.
     Verify   A NaN sample is in neither group.

M5   deconvolution/visualization.py:690-724
     Status   fixed ddaa944
     Defect   visualize_distance_to_interface re-runs the permutation itself, with a different RNG
              and without resampling, so the plotted P does not match the stored pvalue.
     Action   Share one permutation helper with interaction.distance_to_interface.
     Verify   The P in the title equals the stored pvalue.

M6   deconvolution/visualization_secact.py:910-925, 1103
     Status   fixed 94ef002
     Defect   The arrow_color parameter is ignored (hard-coded "black").
     Action   Use the parameter. The default stays "black", so default plots are unchanged.

M7   deconvolution/secact.py:515-585, 782, 879          [verified]
     Status   fixed e465fe5 (pin 6347007, GPU test 697e1b8); GPU-verified in job 55890707
     Defect   Velocity builds 2-3 dense n×n float64 arrays (about 20 GB each at 50k spots) and
              densifies genes×cells to use a single gene.
     Action   Use diag(expr)·W·diag(act) on sparse matrices and extract only the gene row
              (_expression_row; duplicates resolved by the same sort as _rm_duplicates).
              _densify_weights removed. The GPU branch scales only the stored weights.
     Verify   Arrows and points for both modes, two genes and the scST variant equal
              tests/data/velocity_golden.npz (recorded at 2812dc6, rtol 1e-12), with duplicate
              gene names that change the kept row and the TPM column sums; keep="last" in
              _rm_duplicates fails it. test_no_dense_expression_or_weights fails on the old
              code. test_gpu_matches_cpu compares the GPU branch with CPU.

M8   deconvolution/spatial_correlation.py:528-533
     Status   fixed 936ebaa
     Defect   The GPU distance blocks are 5000 × n_spots dense, which is 24 GB or more at
              Visium HD scale.
     Action   Size the blocks from a memory budget, as done for the edge swap.

M9   deconvolution/secact.py:464
     Status   fixed 52ecd55
     Defect   secact_pattern_genes(n=0) silently returns the last pattern (index -1).
     Action   Raise unless 1 <= n <= k.
```

### 2b. I/O and graph

```
M10  io/readers.py:298, 321, 397, 457                  [verified]
     Status   fixed efcb522
     Defect   reindex silently gives cells that are missing from the metadata NaN coordinates
              (MERSCOPE, CSV, parquet). The MERSCOPE metadata file is picked with an arbitrary
              glob.
     Action   Raise on missing IDs, as read_xenium does.

M11  io/readers.py:226, 240-247 (read_cosmx)
     Status   fixed 01500ef
     Defect   Coordinates are read from exprMat, which has none. The index is synthetic, and
              background cell_ID==0 rows are kept.
     Action   Merge the metadata on (fov, cell_ID); index f"{fov}_{cell_ID}"; drop ID 0.
              (needs a synthetic fixture)

M12  io/readers.py:55-62 (read_visium)
     Status   fixed db170c0
     Defect   obsm[spatial_key] is never set when spatial_key != "spatial".
     Action   adata.obsm[spatial_key] = adata.obsm["spatial"].

M13  graph/analysis.py:117,209,223; ripley.py:182,261,290; graph/utils.py:265;
     Status   fixed be011cd
     core/gpu_ops.py:449; deconvolution/extensions.py:715,1316           [verified]
     Defect   np.random.seed / cp.random.seed reset the process-wide RNG as a side effect.
     Action   Use a local RandomState(seed). Output is bit-identical.
     Verify   Global RNG state is unchanged after the call, and output matches a golden file.

M14  graph/analysis.py:537-539                         [verified]
     Status   fixed cd23e81
     Defect   For n>1000, the betweenness centrality samples k=1000 without a seed, so results
              are not reproducible.
     Action   Pass a fixed seed.

M15  graph/ripley.py:107-120, 185-198, 264-273         [verified]
     Status   fixed 5a784d5
     Defect   An empty category crashes (zero-size min), and a single-cell category divides by 0.
     Action   Skip categories with fewer than 2 points, with a warning.

M16  core/backend.py:134, 194
     Status   fixed c123ea1
     Defect   The device_id setter re-detects the GPU, which switches the backend back to CUDA
              after set_backend("cpu").
     Action   Preserve _backend_type across the refresh.

M17  core/array_utils.py:53-72, 190-200
     Status   fixed 71f4d7f; GPU-verified 55889038 (fails before the fix, passes after)
     Defect   cupyx sparse matrices are not recognised by is_gpu_array or to_cpu. This is latent:
              no current caller passes one.
     Action   Check cupyx.scipy.sparse.issparse and return .get().
```

### 2c. Segmentation, benchmarks and visualization

```
M18  segmentation/utils.py:80-117; evaluation.py:251-309; visualization/segmentation.py:148-156
     Status   fixed 0368eee (partial: GPU IoU and overlay unchanged)
     Defect   Several loops are O(n_cells·H·W): one erosion per cell (compute_boundaries), an
              IoU matrix comparing full images for every pair, and three full-image np.where calls
              per cell in the overlay.
     Action   Use a min/max filter for boundaries, np.unique over pair codes for overlaps, and a
              colour LUT for the overlay. Output is identical (equality-tested against the old
              loops).

M19  visualization/plotting.py:113,172,262,...; visualization/segmentation.py:175,...
     Status   fixed e631ce0
     Defect   plt.savefig saves whichever figure is current, not ax.figure. The legend handles
              draw onto gca().
     Action   ax.figure.savefig(...); build the legend handles with Line2D.

M20  visualization/plotting.py:94-116
     Status   fixed 632fc41
     Defect   NaN categories get the last palette colour. More than 20 categories wrap around.
              A string palette indexes characters.
     Action   Grey for NaN, a larger palette, and resolve named colormaps.

M21  segmentation/evaluation.py:28 vs 231-236
     Status   fixed 64322c0
     Defect   SegmentationMetrics.iou is documented as "mean IoU" but is foreground IoU.
     Action   Correct the docstring. The numbers are unchanged.

M22  benchmarks/runner.py:180,188, 212-288
     Status   fixed b1a2889
     Defect   compare_backends leaves the global backend changed. Timing synchronises only the
              null stream.
     Action   try/finally to restore the backend; cp.cuda.Device().synchronize().

M23  segmentation/core.py:448-451
     Status   fixed 4b44494
     Defect   segment_cells(tile_size=...) drops `channels`.
     Action   Forward the argument. Output is unchanged when channels is None.
```

### 2d. Tests and infrastructure

```
M24  tests/ (GPU tests)
     Status   fixed 4f24d7f
     Defect   All 47 GPU tests skip in CI and nothing tracked runs them. A broken CuPy install
              skips them silently.
     Action   Track scripts/slurm_test_gpu.sh. Add SPATIALGPU_REQUIRE_GPU=1 so that GPU skips
              fail instead.

M25  tests/ (shared infrastructure)
     Status   fixed 4f24d7f
     Defect   There is no conftest.py. Tests flip the global backend without try/finally,
              gpu_available() is copied 5 times, and the mock AnnData builders are copied 4 times.
     Action   A conftest with an autouse fixture that restores the backend, plus shared helpers.

M26  tests/test_deconvolution/test_spatial_correlation.py:100-153; test_secact.py:174-180, 262-271
     Status   fixed 69c0047, 96a215a (partial: CCC planted test still open)
     Defect   No test checks Moran's I against a known value. Two SecAct tests cannot fail
              except by raising.
     Action   A closed-form Moran's I on the 5x5 grid fixture, and a planted pattern / CCC pair.

M27  tests/test_real_datasets.py:12-45
     Status   fixed 2a50615
     Defect   The test downloads 10x data over the network at test time, has no marker, and
              writes ./data into the repo.
     Action   Add a `network` marker and deselect it in CI.

M28  pyproject.toml:39-49; Dockerfile
     Status   fixed be512d1
     Defect   Imports that are not declared as dependencies: statsmodels and matplotlib (at
              module level), lifelines, pycirclize, pyarrow, spatialdata. Because of this, the T7
              circle plot and survival analysis fail in the Docker image.
     Action   Declare them (base or extras); install the [secact] extra in the image.

M29  CONTRIBUTING.md:20-23
     Status   fixed 9cee40b
     Defect   It says to run `pre-commit install`, but there is no .pre-commit-config.yaml, so
              every commit is then blocked.
     Action   Add a minimal config (black + ruff) or drop the step.

M30  scripts/slurm_tutorial_t4t5_gpu.sh, _t7_gpu.sh, slurm_gen_figs_gpu_t1_t4_t5.sh
     Status   fixed bf256c3
     Defect   These request a GPU but never assert that the GPU backend is active. t7 runs
              pip install at job time.
     Action   Copy the is_gpu_active assert; check for the dependency instead of installing it.
```

---

## 3. MEDIUM · DECISION

| ID | Where | Question |
|----|-------|----------|
| D-M1 | `deconvolution/core.py:349-367, 541-600` | Above 20k spots the code requires a CNA signature, so PANCAN and expression-only cancer types raise, and `signature_type` is ignored. Fall back the same way as the small path? **Closed 2026-12-08: matches R.** R's >20k-spot branch also hard-codes `CNA_expr <- "CNA"` with no fallback and ignores the signature type, and also clips at a fixed 100 spots (SpaCET eed9666, `R/deconvolution.R:381-411`). No change. |
| D-M2 | `deconvolution/extensions.py:479` (`_prepare_counts(adata, to_human=False)`) | The custom-scRNA path skips the mouse→human conversion of ST counts. Should it convert? That depends on the species of the scRNA input. **Closed 2026-12-08: matches R.** R's `SpaCET.deconvolution.malignant.customized.scRNAseq` (`R/extensions.R:288-289`, SpaCET eed9666) also uses the raw ST counts with no `mouse2human_mat`; R converts only in `deconvolution.R:34`, `extensions.R:58` (deconvolution.malignant) and `interaction.R:195`. No change. Caveat (R has it too): for a mouse sample this path mixes mouse ST genes with the human `refProfiles` used as `malRef` for the known cell types. |
| D-M3 | `deconvolution/extensions.py:766-779` | Malignant-state clustering uses ward.D2. Does R use ward.D? This needs the R source, which is not installed here. **Resolved 2026-12-08: ported to R.** R (`R/extensions.R:61-112`, SpaCET eed9666) clusters malignant spots with MUDAN normalizeVariance + log10 + PCs of the overdispersed genes, `hclust(1 - cor, "ward.D")`, k in 2:9 by the *highest* mean silhouette, letters in cutree order. Python used scanpy HVG/scale/PCA + ward.D2. Now `_cluster_malignant_spots` calls `mudan.mudan_cluster_max_silhouette` (shared tree code with Stage 1's `mudan_cluster`). Malignant-state results change. A uniform tumour now raises "No overdispersed genes" (R's getPcs fails there too); the old pipeline split such a tumour into 9 noise states. Tests: `TestMalignantClusteringMatchesR` (independent naive ward.D; catches ward.D2, fcluster numbering and the max-drop k rule), planted-subclone recovery, and `malignant_states` re-recorded on two-subclone data. |
| D-M4 | `graph/ripley.py:93, 212-218` | The per-category null is drawn in the category's own bounding box, not the tissue window (squidpy uses the tissue window). Changing this changes the results. **Resolved 2026-12-08 (d1e0701): match squidpy's window.** Every category's null is now drawn in the tissue bounding box (the window whose area K uses), CPU and GPU. squidpy uses the convex hull as window and area; the bounding box is kept here. Output without cluster_key is unchanged. Test: a category confined to one corner is clustered against the tissue null (failed before). |
| D-M5 | `core/config.py` | Nothing reads most config fields (compute.*, graph.*, segmentation.*). Wire them up, or document them as reserved? **Resolved 2026-12-08 (a9545fc): documented as reserved.** Only gpu.device_id, gpu.memory_limit (via GPUConfig.apply) and gpu.chunk_size are read; every other field's docstring now says "Reserved: not read by spatial-gpu yet". The Config example used compute.backend, which never did anything; it now shows sp.set_backend. test_config_reserved_fields_documented fails if a reserved field starts being read or a read field is marked reserved. |
| D-M6 | `graph/neighbors.py:24-103`; `analysis.py:454-459` | Squidpy divergences: `coord_type="grid"` and `n_rings` are ignored, `percentile` has different semantics, and `interaction_matrix` is normalised differently. Implement squidpy's behaviour, or raise NotImplementedError? **Resolved 2026-12-08 (a9fe821).** coord_type="grid" and n_rings != 1 raise NotImplementedError. `percentile` now prunes edges longer than that percentile of the built graph's edge distances (squidpy's PercentilePostprocessor; kNN or radius), instead of estimating a radius. interaction_matrix: default normalized=False (raw counts) and normalized=True gives row fractions, both equal to squidpy on the same graph; the old default (divide by expected) is gone. The uns storage key is unchanged. See N5 for the kNN graph itself. |
| D-M7 | `segmentation/utils.py:145-159` | Circularity comes out above 1 (pixel-count perimeter). Change the estimator, or document the bias? **Resolved 2026-12-08 (6401972).** Perimeter is skimage's regionprops estimate (4-connectivity contour length) instead of a boundary-pixel count: a disk of radius 20 went from 1.26 to 0.91, a square is ~pi/4, values clipped to [0, 1]. scikit-image is now a declared base dependency (squidpy already required it). Changes compute_quality_metrics' mean_circularity. |
| D-M8 | `segmentation/models.py:245-248` | StarDist skips normalisation for float32 input outside 0-1. Add percentile normalisation (changes outputs)? **Resolved 2026-12-08 (fcad315).** StarDistModel.segment percentile-normalises every input (1st-99.8th percentile to 0-1, csbdeep's normalize default), including float32 outside 0-1, which used to pass through; normalize=False skips it. Changes StarDist results for inputs that were not already 0-1 or were max-scaled. |
| D-M9 | public signatures | Parameters that are accepted but ignored: `assign_transcripts_to_cells(adata)`, `segment_transcripts(gene_col)`, `show_boundaries(linewidth)`, `read_cosmx(region)`, `read_spatial_*(cell_col)`, `n_jobs`, `scale_factor`, `knn_graph(return_distance)`. Document them as ignored, or deprecate them? **Resolved 2026-12-08 (ff3f4b0): warn + deprecate.** `spatialgpu.core._deprecation.warn_ignored` raises a DeprecationWarning at the caller when a non-default value is passed, for 12 parameters: generate_ref/cci_lr_network_score/secact_spatial_ccc(n_jobs), secact_signaling_velocity_scst(scale_factor), knn_graph(return_distance), get_spatial_coords(library_id), read_merscope(region) (was listed as read_cosmx), read_spatial_csv(gene_col, cell_col), segment_transcripts(gene_col), assign_transcripts_to_cells(adata), show_boundaries(linewidth). Docstrings say so; internal callers no longer pass them. merge_tiled_masks(overlap) is also unused but belongs to D-H1b. |
| D-M10 | `scripts/` (about 19 files) | The T8 bulk-benchmark scripts are orphaned: their drivers were deleted in 9a3be37. Delete them, or move them to a branch? **Resolved 2026-12-08 (D-M10 commit on fix/decisions-batch2).** 22 T8 files removed from main (the 20 listed plus run_dwls_minor_trial.R and run_music_trial.R); all exist on benchmark-t8-real (PR #2), 14 byte-identical. The 8 SLURM wrappers on main differed only by later policy edits (relative log paths, A100 -> L40S/H200 constraint); the branch copies still request A100. |
| D-M11 | `docs/generate_*.py` | These duplicate `docs/run_full_tutorial_*`, and one is unreferenced. Delete them and point the SLURM script at `run_full_tutorial_*`? **Resolved 2026-12-08.** docs/generate_figures.py, generate_all_figures.py and generate_stccc_figures.py removed: every figure they write is written under the same name by docs/run_full_tutorial_*, which produced the published figures (ae0e7f0) and have their own slurm_tutorial_tN_gpu.sh. scripts/slurm_gen_figs_gpu_t1_t4_t5.sh now runs run_full_tutorial_t1.py and run_full_tutorial_t4_t5.py (two of the three generate scripts were in fact referenced there). |
| D-M12 | `benchmarks/runner.py:331-418` | `benchmark_suite` writes unseeded random `cluster` labels into the caller's adata. Seed them, or work on a copy? **Resolved 2026-12-08 (b69cdb4).** benchmark_suite works on a copy (the caller's obs/obsp/uns are untouched) and makes missing cluster labels with RandomState(seed), new parameter seed=0. |

---

## 4. LOW

### 4a. LOW · FIX (output-identical cleanups)

Status (Pass 2): L1 8d4765d, L2 836ac34, L3 a1fbcee, L4 6d394ae, L5 157a22a. Every commit was gated
on the full CPU suite (L1, dead code only, had no other check). For L2–L4, a harness recorded the outputs of each touched function at
8d4765d (deconvolution BRCA/PANCAN/LIHC and the large path, SecAct patterns and CCC, kNN, Ripley
K/L, benchmark_suite, the velocity plots as pixels). The outputs after each commit were compared
with it (rtol 1e-12): no differences. Swapping the background pairs of one CCC direction made it
report `ccc`, so the harness can fail. Behaviour changes, each with a test that failed first:
L3 warns when the QP solver has not converged (never fires on the synthetic data); L4 raises on
a missing signature file, writes 1-D and 4-D+ coordinates, recomputes the CCC filter on every call
(revised after N1: R reuses ccc.SP, so the filter is now reused when radius, scale_factor and the
cell set match, see N4),
and warns when the velocity plot's signal_mode does not match the data; L5 fixes the progress
total. Not done: the Stage-1 "normalise" helper (the two CPM blocks normalise different inputs) and
the .gitignore cleanup (D-L7).

- **L1 · dead code**
  - `secact.py`:
    - the double `expr @ weights` (269-274)
    - the unused `sil_scores`
    - the no-op `w_sub` slice (565)
  - `graph/`:
    - bare `get_backend()` calls
    - the `coords.shape[0]` no-op
    - always-true mode checks
    - the dead `uns` branch in `get_spatial_coords`
  - `pseudobulk._collapse_to_level1`
  - identical branches: `models.py:135-139`, `extensions.py:1281-1284`
  - the dead `io.py` sparse-DataFrame branch
  - `_remove_nan_spots`: its isinstance check is always true
- **L2 · deduplication**
  - one shared signature-candidate list (`core.py:432-441` and `reference.py:202-211`, the mechanical
    duplicate)
  - one shared SecAct expression-prep, reused 4 times
  - `secact_spatial_ccc`'s two direction blocks become one loop
  - one kNN sparse-assembly helper
  - one Ripley K-count helper
  - Stage-1 index, normalise and mal-ref helpers
  - the rotated-marker loop, used 3 times
  - a `benchmark_suite` dispatch table
- **L3 · constants and diagnostics**
  - Name the magic numbers 1e-5, 2e-5 and 0.01, and the degenerate-spot rule that 6 solvers repeat.
  - `_qp_box_sum_ipm` should warn if it has not converged.
- **L4 · smaller defects**
  - `reference.py:71-78`: a dead `safe_name`, `import re` inside a loop, and missing signature files
    skipped silently.
  - `write_spatial_csv` crashes on 1-D or 4-D coordinates.
  - `_vst_normalize_python` copies all of `uns`.
  - `secact_spatial_ccc` reuses a stale `ccc_SP`.
  - `signal_mode` in the velocity plot is only a label; warn when it does not match.
- **L5 · CI and configuration**
  - `ci.yml` overrides black's target and leaves black/ruff unpinned.
  - `addopts --cov` breaks a plain `pytest`; add `--strict-markers`.
  - The ruff ignore comments still say "needs 3.10+".
  - About 27 dead `.gitignore` entries.
  - `segment_batch`: its tqdm total is off by one.

### 4b. LOW · DECISION

- **D-L1 · public functions that nothing uses** (not in any `__init__`; no production caller). Deprecate,
  then remove?
  - `gpu_bipartite_edge_swap`: duplicates the CPU swap and is superseded by the batch version
  - `gpu_nnls_batch`, `gpu_solve_qp_batch`
  - `graph.utils.{compute_graph_laplacian, subsample_graph, graph_connected_components, filter_edges_by_distance}`.
    The last one raises IndexError on mismatched sparsity, and the Laplacian differs from scipy.
  - `array_utils.{ensure_contiguous, as_float32, as_float64, chunked_operation, sparse_to_dense_chunked}`
  - `format_benchmark_results` (broken), `segment_batch`, `EnsembleModel`, `transcript_density`,
    `expand_masks`, `compare_segmentations`
- **D-L2 · `cormat`**: with a multi-column `Y` it silently uses only the first column. Raise, or
  document it?
- **D-L3 · `gene_set_score`**: re-running it concatenates duplicate set rows. Mirror R's `rbind`, or
  replace the rows?
- **D-L4 · `sc_counts`**: the signatures accept `np.ndarray`, but `generate_ref` rejects it. Drop it
  from the type hints?
- **D-L5 · Visium x-flip**: the flip reads a key that is never set (`uns['spacet']['platform']`). Fix
  the key (which changes plot orientation), or delete the flip?
- **D-L6 · colour shuffles**: the segmentation overlay and boundary colour shuffles reset the global
  RNG and give different colours on every run.
- **D-L7 · `.gitignore` legacy entries**: the 25 `/scripts/...` R-parity entries match no file in
  this checkout, but their comment says the scripts are kept locally. Dropping the entries could get
  them committed from a machine that has them. Delete the entries, or keep them?

### 4c. LOW · KEEP

- **K1 · many parameters on public entry points.** For example `deconvolution_matched_scrnaseq`
  (12 parameters, about 170 lines), `generate_ref`, and the plotting functions.
  Reason: the public API is frozen and these functions read linearly. Splitting them internally gives
  no concrete gain.
- **K2 · private `_run_level1/2_*` functions with 13-14 parameters.**
  Reason: private, linear, called once.
- **K3 · magic-value comparisons** (73 PLR2004 hits).
  Reason: mostly shape and dimension checks (`ndim == 2`). Only L3's numeric thresholds deserve names.
- **K4 · blind except at `core/backend.py:145`.**
  Reason: a deliberate fallback to CPU, because CUDA error types vary; it warns with the message.
  Add `# noqa: BLE001` with that reason.
- **K5 · ERA001 hits at `secact.py:342` and `visualization_secact.py:485`.**
  Reason: false positives; these are prose comments. The genuinely commented-out `# ROCM` line at
  `backend.py:24` is in L1.
- **K6 · large tracked files** (`docs/figures/*.html`/`.gif`, `combRef_refProfiles.csv`).
  Reason: the Pages tutorials embed them, and the CSV is runtime data.
- **K7 · visualization smoke tests that only assert a figure exists.**
  Reason: plots, not a numeric path.
- **K8 · `get_cancer_signature` matches on substrings.**
  Reason: probably mirrors R's `grepl`; record it, don't change it.
- **K9 · `Backend.get_cugraph` and `memory_info`.**
  Reason: small methods on an exported class.

---

## 5. Public functions with no test

- **deconvolution:**
  - `secact_inference`
  - `deconvolution_malignant`, `deconvolution_malignant_custom_scrnaseq`
  - `combine_interface`
  - `secact_signaling_velocity_scst`
  - `visualize_distance_to_interface`
  - `visualize_secact_{circle, sankey, velocity_scst, survival}`
- **io:** every reader except `read_xenium`, and every writer
- **segmentation:**
  - `segment_cells`, `segment_nuclei`
  - `CellSegmenter`, `CellposeModel`, `StarDistModel`
  - `segment_transcripts`, `assign_transcripts_to_cells`
  - `evaluate_segmentation`
- **graph:** `get_spatial_coords`, `adjacency_to_edge_list`, `edge_list_to_adjacency`
- **visualization:**
  - `spatial_heatmap`
  - `interaction_matrix_plot`, `ripley_plot`
  - `segmentation_overlay`, `show_masks`, `show_boundaries`
- **benchmarks:** `compare_backends`, `benchmark_suite`, `generate_synthetic_data`,
  `generate_spatial_clusters`

---

## 6. Proposed fix order

1. **Pass 1a — HIGH FIX** (H1–H14): one atomic commit per item, each with a test that fails first.
   H3, H4, H6 and H10 also get a GPU job on L40S/H200.
2. **Pass 1b — MEDIUM FIX** (M1–M30), grouped by module.
3. **Pass 1c — LOW FIX** (L1–L5), as output-identical refactors.
4. **H15** after the cellpose 4 API has been confirmed.
5. **DECISION items** only after the maintainer answers.

**Stopping rule** (from the FlashReg practice): after pass 1, run a diff-scoped re-scan. Stop when it
finds no MEDIUM or HIGH FIX, at most 2 further passes.

---

## 7. New findings during Pass 1

```
N1   deconvolution/secact.py (neighbour aggregation in patterns/CCC)   MEDIUM · DECISION · closed: keep
     Defect   The Spearman filter correlates activity with expr @ W, where W is the raw RBF
              weights: a neighbour SUM, not a mean. On data with uneven density (scattered single
              cells, tissue edges), the number of neighbours can dominate the signal. In the M26
              test, a y-gradient was lost on randomly placed spots (aggregated r = 0.07, while the
              raw expression had r = 0.88).
     Question Does R's SecAct row-normalise the weights? Match R, or row-normalise (changes outputs)?
     Finding  No. R SecAct (data2intelligence/SecAct 8d9ce83) also sums: calWeights (R/ifun.R:83-110)
              returns raw RBF weights; SecAct.signaling.pattern computes exp_new %*% weights
              (R/downstream.R:43) and SecAct.CCC.scST uses a 0/1 adjacency the same way (:621).
     Decision Keep R's sum (2026-12-05). The density sensitivity is documented in the docstrings
              of secact_signaling_patterns and secact_spatial_ccc. No output change.

N2   deconvolution/core.py (small-path malignant inference)   MEDIUM · investigate · closed: warn
     Defect   On synthetic Visium with a small tumour region (seed 2, 16x16), the small-path
              malignant fraction is anti-correlated with the truth (r = -0.14). With seed 0 it is
              0.94. The likely cause is the malignant cluster choice when few spots are malignant.
     Action   Reproduce on real data with a known tumour region before changing anything; the
              synthetic tumour model is crude.
     Finding  Root cause: R SpaCET's tumour-cluster rule (R/deconvolution.R:235-239, SpaCET
              eed9666) requires above-average detected genes (seq_depth_diff > 0); with no
              passing cluster it falls back to the top 5% of spots by detected genes (:350-358).
              Python matches both. make_counts gives every spot the same depth, so
              r(depth, tumour) ~ 0 and the rule fails by chance: seeds 2/3/5 each had one
              cluster with a clear CNA signal (Wilcoxon p ~ 0) but depth_diff < 0, fell back,
              and gave r = -0.14/-0.27/-0.13; seeds 0/1/4 used CNA BRCA, r = 0.94/0.89/0.93.
     Decision Keep R's rule (2026-12-05); no output change. The automatic fallback now raises a
              UserWarning (at the deconvolution() call) naming each signature tried and how
              many clusters correlated with it but had below-average depth. An explicit
              signature_type="seq_depth" does not warn.
     Verify   TestSeqDepthFallbackWarning: seed 2 warns once (failed before), seed 0 and an
              explicit seq_depth request do not.

N3   benchmarks/synthetic.py:60,149,267   LOW · FIX · fixed 3a40db4
     Defect   np.random.seed(seed) resets the global stream (same class as M13); not in M13's list.
     Action   Local RandomState(seed), as in M13.
     Verify   tests/test_rng_isolation.py: the global stream is untouched (failed before); outputs
              equal tests/data/synthetic_golden.npz, recorded at the commit before the fix.

N4   deconvolution/secact.py secact_spatial_ccc   LOW · R parity
     Finding  While checking N1 against R: R's SecAct.CCC.scST reuses a stored ccc.SP
              (R/downstream.R:623-628) and stores it after each run (:752). L4 (6d394ae) had made
              the Python filter recompute on every call, which departs from R.
     Decision Reuse as R does, but only when the stored ccc_SP_key (radius, scale_factor, SHA-1 of
              the cell names) matches; a ccc_SP without a key is recomputed (2026-12-05).
     Verify   test_ccc_filter_reused_for_same_inputs failed before; with the key check removed,
              the changed-radius and no-key tests fail.
     Open     R's find_neighbors caps neighbours at k = 100 per cell (R/ifun.R:65-81); the Python
              CCC has no cap. Only matters at > 100 cells within the radius. Not changed.

N5   graph/neighbors.py knn_graph   MEDIUM · DECISION · resolved 2106dba
     Finding  squidpy's generic kNN graph is directed: each cell has exactly n_neighs out-edges
              (not symmetric). spatialgpu symmetrises it (union of both directions): on 200
              random cells with n_neighs=6, squidpy has 1200 edges, ours 1446 (6-12 per cell);
              every squidpy edge is in ours, with equal distances. Everything downstream of the
              graph (nhood_enrichment, interaction_matrix counts, centrality) differs from
              squidpy for kNN graphs.
     Question Keep the symmetric graph (document it), or match squidpy's directed graph (changes
              all kNN-based results and the GPU path)?
     Evidence On 2,000 cells with a dense cluster (squidpy 1.8.4, still directed), nhood
              enrichment z-scores from the two graphs correlate at 0.999 with the same signs; the
              directed graph gives an asymmetric z matrix (A->B -20.9, B->A -23.0).
     Decision Offer both (2026-12-08); default directed as squidpy (spatial_neighbors is
              documented as a squidpy drop-in). spatial_neighbors/knn_graph gain symmetric=False;
              symmetric=True restores the previous union graph. Changes every default kNN-based
              result (nhood_enrichment, interaction_matrix, centrality inputs). The radius graph
              is unchanged (symmetric either way). The RNG golden pins symmetric=True, the graph
              its values were recorded on.
     Verify   TestKnnDirection: default has exactly k out-edges and is asymmetric; symmetric=True
              equals the union of both directions (connectivities and distances); graph,
              distances and interaction_matrix equal squidpy's. All three failed before.
```
