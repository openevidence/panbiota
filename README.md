# PANBIOTA (`panbiota`)

**Unified zero-tuning computational biology ecosystem and canonical workflow layer** — uniting single-cell RNA-seq, spatial transcriptomics, peak-free scATAC-seq, de novo assembly, isoform reconstruction, variant calling, gene annotation, remote protein homology, phylogenetics, proteomics, genetics, and metagenomics behind one AnnData contract and native `.pbx` (PBX1) ingestion.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

![PANBIOTA Ecosystem Overview](https://raw.githubusercontent.com/openevidence/panbiota/main/figures/fig1_panbiota_ecosystem.png)

## All Open-Source Tools

Every tool below is open-source (MIT), live on PyPI, and requires **no dataset-specific tuning**:

| Domain | Tool | Install | What it does |
| :--- | :--- | :--- | :--- |
| **Single-Cell & Spatial** | [**Meniscus**](https://github.com/openevidence/meniscus) | `pip install meniscus-sc` | Ambient RNA removal, doublet scoring, denoising, and batch integration |
| **Single-Cell & Spatial** | [**MERIDIAN**](https://github.com/openevidence/meridian) | `pip install meridian-embed` | Multi-scale 2D/3D manifold embedding with online zero-drift transform |
| **Single-Cell & Spatial** | [**FISSURE**](https://github.com/openevidence/fissure) | `pip install fissure-cluster` | Zero-tuning hierarchical clustering and online label assignment |
| **Single-Cell & Spatial** | [**Rheon**](https://github.com/openevidence/rheon) | `pip install rheon-sc` | Splicing-free manifold flow, pseudotime, cell cycles, and fate inference |
| **Single-Cell & Spatial** | [**Fulcrum**](https://github.com/openevidence/fulcrum) | `pip install fulcrum-sc` | Cluster-free, donor-aware differential abundance and state-shift testing |
| **Single-Cell & Spatial** | [**Isocline**](https://github.com/openevidence/isocline) | `pip install isocline` | Donor-aware continuous single-cell and bulk differential expression |
| **Single-Cell & Spatial** | [**Nomos**](https://github.com/openevidence/nomos) | `pip install nomos-grn` | Causal gene regulatory network inference and perturbation simulation |
| **Single-Cell & Spatial** | [**SOLSTICE**](https://github.com/openevidence/solstice) | `pip install solstice-spatial` | Spatial tissue domains, spatially variable genes, and cell-cell signaling |
| **Single-Cell & Spatial** | [**SEPTUM**](https://github.com/openevidence/septum) | `pip install septum` | 2D/3D subcellular spatial transcript-to-cell segmentation |
| **Single-Cell & Spatial** | [**INTAGLIO**](https://github.com/openevidence/intaglio) | `pip install intaglio-atac` | Peak-free scATAC-seq embedding, TF footprinting, and cis-regulatory linking |
| **Genomics & Variants** | [**Stadia**](https://github.com/openevidence/stadia) | `pip install stadia` | Universal genomic DNA read and assembly aligner (HiFi, ONT, Illumina PE, assemblies) |
| **Genomics & Variants** | [**VERNIER**](https://github.com/openevidence/vernier) | `pip install vernier-sc` | Blind-chemistry single-cell short- and long-read mapper and quantifier |
| **Genomics & Variants** | [**CHIASM**](https://github.com/openevidence/chiasm) | `pip install chiasm` | Unified SNP, indel, mosaic, and structural variant calling |
| **Genomics & Variants** | [**SOLVUS**](https://github.com/openevidence/solvus) | `pip install solvus` | Joint somatic SNV/indel, allele-specific CNV, purity/ploidy, and clonal caller |
| **Assembly & Annotation** | [**Carina**](https://github.com/openevidence/carina) | `pip install carina-asm` | Haplotype-resolved de novo genome assembly and trio phasing |
| **Assembly & Annotation** | [**WEFT**](https://github.com/openevidence/weft) | `pip install weft-asm` | De novo and reference-guided isoform transcriptome assembly |
| **Assembly & Annotation** | [**SCANSION**](https://github.com/openevidence/scansion) | `pip install scansion` | Zero-retrain eukaryotic and prokaryotic gene prediction |
| **Assembly & Annotation** | [**PARALLAX**](https://github.com/openevidence/parallax) | `pip install parallax-align` | Structure-aware protein and translated-DNA remote homology search |
| **Assembly & Annotation** | [**CLADON**](https://github.com/openevidence/cladon) | `pip install cladon` | Structure-aware multiple sequence alignment and maximum-likelihood phylogeny |
| **Proteomics, Genetics & Metagenomics** | [**CUPELLA**](https://github.com/openevidence/cupella) | `pip install cupella` | Entrapment-audited DIA/DDA mass-spectrometry proteomics and PTM localization |
| **Proteomics, Genetics & Metagenomics** | [**APSIDAL**](https://github.com/openevidence/apsidal) | `pip install apsidal` | LD-mismatch-robust GWAS fine-mapping, colocalization, and variant-to-gene linking |
| **Proteomics, Genetics & Metagenomics** | [**LITTORAL**](https://github.com/openevidence/littoral) | `pip install littoral` | Low-RAM clinical metagenomics profiler, pathogen detector, and AMR caller |
| **Visualization & Ecosystem** | [**Orrery**](https://github.com/openevidence/orrery) | `pip install orrery-sc` | Interactive billion-scale single-cell observatory for `.h5ad` and `.pbx` datasets |

## Why PANBIOTA?

**PANBIOTA** provides a lightweight, strictly lazy-imported glue layer (`import panbiota` takes `< 0.15 s` with zero eager backend imports) that connects the ecosystem behind:

- **One canonical `AnnData` contract and provenance ledger (`pb.schema`):** standardizes `.layers["counts"]`, `.layers["panbiota_clean"]`, `.obsm["X_panbiota"]`, `.obsm["X_meridian"]`, `.obs["panbiota_cluster"]`, `.obs["panbiota_pseudotime"]`, `.obs["panbiota_doublet_prob"]`, `.obs["panbiota_spatial_domain"]`, and an HDF5-safe append-only history log in `.uns["panbiota"]["history"]` (including uniform `inference_status` and nullable-column handling).
- **Native `.pbx` ingestion everywhere:** `pb.open_pbx`, `pb.read`, `pb.read_pbx`, every single-cell/spatial/ATAC wrapper and pipeline, `pb.explore`, and the CLI all read local `.pbx` files and HTTP(S) byte-range `.pbx` URLs directly with CRC-32 verification and zero extra mandatory dependencies (`zstandard` accelerates cell chunks when installed, falling back transparently to pure-stdlib deflate-raw gene shards).
- **One-line end-to-end pipelines:** `pb.run_scrna`, `pb.run_spatial`, `pb.run_atac`, `pb.run_genomics`, and `pb.call_trio` chain the stack without manual format glue.

## Installation

```bash
# Minimal glue layer (lazy imports, native .pbx reader, CLI & provenance schema)
pip install panbiota

# Complete ecosystem + optional Orrery observatory
pip install "panbiota[all]"

# Focused domain extras: [core-live], [scrna], [spatial], [sc], [genomics], [trio], [explore]
pip install "panbiota[scrna]"
```

Run `panbiota doctor` at any time to inspect installed backends, versions, and acceleration status.

## Quickstart

### Single-Cell, Spatial & Chromatin Workflows

```python
import panbiota as pb

# Read .h5ad or .pbx (local file or HTTP(S) Range URL) seamlessly
adata = pb.read("pbmc_raw_counts.pbx")

# Run the complete single-cell stack in one call
pb.run_scrna(adata, batch_key="batch", condition="label", donor="replicate")

# Or pass a .pbx path directly into spatial, ATAC, or individual wrappers
pb.run_spatial("visium_cortex.pbx", spatial_key="spatial")
pb.run_atac("pbmc_tiles.pbx")
```

### Bundled `.pbx` Test Fixture (Local & HTTP Byte-Range)

PANBIOTA ships a tiny self-contained `.pbx` fixture (`64` cells, `24` genes) with verified per-gene totals so downstream tools can test local and HTTP `Range` readers out of the box:

```python
import numpy as np
import panbiota as pb

fx = pb.pbx_fixture()
with pb.open_pbx(fx["path"]) as f:          # works identically with an https://... .pbx URL
    f.verify()                              # checks all block, cell-chunk, and gene-shard CRCs
    totals = f.gene_totals()                # exact per-gene sums from CSR counts
assert np.array_equal(totals, fx["expected_gene_totals"])
```

### Genomics, Phylogenetics & CLI

```python
# Genome FASTA -> SCANSION gene prediction -> PARALLAX homology -> CLADON MSA & tree
res = pb.run_genomics("genome_to_tree", genome_fasta="contigs.fa", protein_db="proteins.faa.gz", out_dir="out")

# One-click proband / trio phased assembly & joint calling (CARINA + CHIASM)
trio = pb.call_trio(ref="ref.fa.gz", proband="child.fq.gz", maternal="mom.fq.gz", paternal="dad.fq.gz", out_vcf="trio.vcf.gz")
```

```bash
panbiota doctor
panbiota info cohort.pbx --json
panbiota run-scrna cohort.pbx -o processed.h5ad --condition label --donor replicate
panbiota run-spatial slide.pbx -o slide_processed.h5ad
```

## Practical Notes & Limitations

- **Bundled `.pbx` reader:** Reads local files and HTTP(S) byte-range URLs without extra dependencies, hides legacy uncalibrated trajectory blocks per the PBX1 specification, and preserves raw floating-point EM counts; round only when a downstream count model strictly requires whole integers.
- **Safe wrapper defaults:** `pb.da` defaults `test_intrinsic=False` and warns when `block_key` duplicates 2-condition auto-paired donor strata; `pb.grn` defaults `use_pseudotime=False`, combines `(batch_key, donor_key)` pairs for Nomos, and rejects ambiguous duplicate TF names; `pb.traj` raises on read-only backed AnnData (`backed="r"`).
- **Upstream limitations:** Each wrapped method documents its own statistical and scaling limitations in its repository README (for example, seed sensitivity in SVG/GRN selection, binary `0/1` spatial count bypass, unrooted trajectory orientation, and hard-masked FASTAs in gene prediction). Version history is maintained in [CHANGELOG.md](CHANGELOG.md).

## Citation

```bibtex
@software{tarashansky2026panbiota,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {PANBIOTA: Unified Zero-Tuning Computational Biology Ecosystem and Canonical Workflow Layer},
  year    = {2026},
  url     = {https://github.com/openevidence/panbiota},
  note    = {Corresponding author: OpenEvidence}
}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
