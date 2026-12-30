# Changelog

All notable changes to `panbiota` are documented in this file.

## 0.4.2 (2026-12-30)

- **`pb.spatial` / `pb.run_spatial` compatibility with `solstice-spatial>=0.24.0` (#28):** Inspect `SOLSTICE.fit_anndata` before forwarding legacy signaling kwargs (`prior_free`, `include_nonlinear`, `discover_downstream_program`), preventing `TypeError` on `solstice-spatial>=0.24.0` while preserving backwards compatibility with older releases; also record `uns/solstice_ccc_responses` and `uns/solstice_ccc_by_cell_type` in provenance when produced.

## 0.4.1 (2026-12-30)

- **PBX1 v1 (`packer 1.3.0`) typed gene & boolean column interop:** Added `PbxReader.gene_columns` and `PbxReader.gene_column(name)` (supporting `gene/ensembl_id` with `""` gaps, categorical, boolean, integer, and float32 `gene/<col>` blocks), automatic `var` exposure in `to_dict()` / `to_anndata()`, boolean decoding (`"boolean": true` -> `bool`, including `cell/is_doublet`) in `cell_column()`, `gene_column()`, `to_dict()`, and `to_anndata()`, and aligned `.pbx` `obsm` names with the frozen PBX1 method contract (`X_meridian` for `cell/xy`, plus `X_meniscus` alongside `X_latent` on RNA files).

## 0.4.0 (2026-12-29)

- **Native zero-dependency PBX1 v1 (`.pbx`) ingestion & pass-through:** Added `pb.open_pbx`, `pb.read`, `pb.read_pbx`, `pb.pbx_fixture`, `pb.is_pbx_source`, `pb.PbxReader`, and `pb.PbxError` with CRC-32 verification (`verify()`), local and HTTP(S) byte-range streaming, Zstandard cell-chunk decoding with pure-stdlib deflate-raw gene-shard fallback, held-back legacy block filtering, and transparent `.pbx` pass-through across all AnnData wrappers (`pb.pp`, `pb.embed`, `pb.cluster`, `pb.traj`, `pb.da`, `pb.de`, `pb.de_bulk`, `pb.grn`, `pb.spatial`, `pb.atac`), pipelines (`pb.run_scrna`, `pb.run_spatial`, `pb.run_atac`), `pb.explore`, and CLI (`info`, `run-scrna`, `run-spatial`).
- **Bundled `.pbx` v1 test fixture:** Shipped `tiny_fixture.pbx` (64 cells x 24 genes, small integers + fractional counts + float32 escapes, cell chunks + gene shards) and `tiny_fixture_expected.json` (SHA-256 and exact `expected_gene_totals`) accessible via `pb.pbx_fixture()`, verified for both local file reads and HTTP `206 Partial Content` byte-range reads.
- **Cross-package compatibility & correctness fixes merged since `0.3.0`:**
  - `pb.de`: supports `isocline>=1.0.0` (omitting deprecated `compute_stratum_shrink` by default and accepting `"within"`/`"between"` `block_mode`).
  - `pb.da`: resolves explicit-design `condition` contrasts (instead of testing the first term), supports numeric contrast vectors in `pb.run_scrna`, records `inference_status` (`"completed"`/`"unavailable"` with `n_sig_cells=None`), and warns when `block_key` duplicates 2-condition auto-paired donor strata.
  - `pb.pp` & `pb.de`: forwards keyword-only `sample_key=` (`pb.pp`) and `block=` (`pb.de`).
  - `pb.grn`: combines `(batch_key, donor_key)` pairs when both are supplied for `nomos-grn>=2.0`, and rejects ambiguous duplicate TF names cleanly.
  - `pb.spatial`: refreshes `X_panbiota` when owned by prior `X_solstice` and gates signaling history on active `lr_pairs`/`prior_free`.
  - `pb.traj`: raises on read-only backed AnnData (`backed="r"`).
  - `pb.index_proteins` / `pb.search` / `pb.tree` / `run_genomics`: supports `parallax-align>=0.8.0` (`encode_chunk`, `tblastn`/`tblastx`), aligns `pb.tree` with CLADON's calibrated defaults, and supports gzipped `protein_db` FASTAs with hit-ID filtering.
  - `schema`: handles pandas/PyArrow nullable columns across `pb.da`, `pb.de`, `pb.de_bulk`, and `schema.write_h5ad`, extends `inference_status` across `pb.traj`/`pb.da`/`pb.spatial`/`pb.segment`, and logs upstream doublet-probability summary metadata.

## 0.3.0

- Re-landed raw-count normalization delegation to `SOLSTICE >= 0.6.0` without Scanpy (PR #5) and pinned `solstice-spatial>=0.7.3` across all extras and `_registry.py` (cutting full-DLPFC Poisson null false SVGs from 7,793 to 0, lifting ARI from 0.530 to 0.571, and saving 157 MiB `pb.spatial` peak RSS at +43% 16-thread / +29% 1-thread full-DLPFC wall time).
- Updated minimum pins to verified fixed ecosystem releases (`meniscus-sc>=0.8.0`, `fulcrum-sc>=0.9.0`, `isocline>=0.3.3`, `nomos-grn>=2.0.0`, `solstice-spatial>=0.7.3`, `chiasm>=1.6.1`, `parallax-align>=0.10.2`, `intaglio-atac>=0.4.4`), cutting 5-seed end-to-end DA cell flip share on the 1,000-cell × 200-gene Kang 2018 subset from 71.9% to 0.0% and structured 3×-thinning DE false calls from 174 to 0 (with a documented upstream trade on structured Kang 3×-thinning DA false calls: 1,483 -> 3,379 of 12,315 cells).
- Propagated Meniscus zero-structure abstention (`has_latent_structure=False`, `(N, 0)` latent, or `K_raw == 0`) cleanly in `pb.run_scrna()` (matching `pb.run_atac()`).
- Defaulted `pb.grn(..., use_pseudotime=False)` so unoriented Rheon trajectories are opt-in, added missing-value-guarded `batch_key` and `donor_key` forwarding for `nomos-grn >= 2.0.0`, and added optional `block_key` forwarding and provenance logging for `fulcrum-sc >= 0.8.0`.
- Added optional `pb.segment()` (`septum>=0.3.1`, `[spatial-seg]` extra requiring a C++20 compiler) and `pb.run_spatial(transcripts_path=...)` wrapper for raw transcript clouds (not recommended over vendor segmentation by default), plus companion registry entries for `SOLVUS`, `APSIDAL`, `LITTORAL`, and `CUPELLA` in `panbiota doctor`.
- Added upstream known-issues cautions linking to each wrapped package's README and PANBIOTA's 5-class end-to-end null and invariance test suite (`tests/test_panbiota_nulls.py`).
- Merged community PRs: numeric donor categorical blocking (`C(donor)`, PR #3), collision-free paired sample IDs (PR #4), live cross-package scRNA tests (PR #6), and Patsy formula quoting for non-identifier/keyword column names (PR #7).

## 0.2.0

- Added one-click phased trio/duo/proband calling (`pb.call_trio`, `pb.trio_call`, `panbiota trio-call`, and `panbiota[trio]` extra) chaining `carina-asm >= 0.4.0` and `chiasm >= 1.4.0` with uniform-FASTA `.fai` validation and workdir collision guards (PR #2).
- Added optional `maternal`, `paternal`, `out_hap1`, and `out_hap2` forwarding to `pb.assemble_genome`.

## 0.1.2

- Defaulted `pb.de(basis="auto")` to Isocline's condition-orthogonal `"within_donor_pca"`, exposed `de_basis` / `--de-basis`, forwarded `donor` as `split_key` into `pb.grn`, added `inference_status` (`completed`/`unavailable`/`disabled`) with `.h5ad` sentinel round-trip across `anndata 0.10-0.14`, and warned when `batch_key` is omitted from DA/DE formulas.

## 0.1.1

- Added `schema.write_h5ad` nullable-string handling, `pb.run_atac` 0-rank null abstention, `pb.map(..., out_sam=...)` validation, `pb.run_genomics` argument validation, compiler-aware `panbiota doctor`, semantic `DataFrame` prior alignment in `pb.grn`, and Rheon uncertainty checks.

## 0.1.0

- Initial release unifying all 16 OpenEvidence zero-tuning computational biology packages (plus optional Orrery) behind a lazy-imported canonical AnnData and sequence workflow layer.
