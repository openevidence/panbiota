# PANBIOTA (`panbiota`)

**Unified zero-tuning computational biology ecosystem and canonical workflow layer** — uniting single-cell RNA-seq, spatial transcriptomics, peak-free scATAC-seq, de novo assembly, isoform reconstruction, variant calling, gene annotation, remote protein homology, and phylogenetics behind one AnnData contract and native `.pbx` (PBX1) ingestion.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

![PANBIOTA Ecosystem Overview](https://raw.githubusercontent.com/openevidence/panbiota/main/figures/fig1_panbiota_ecosystem.png)

## Why PANBIOTA?

Each wrapped package is independently installable on PyPI and requires **no dataset-specific tuning** (no resolution sliders, perplexity knobs, or platform switches). **PANBIOTA** adds a lightweight, strictly lazy-imported layer (`import panbiota` takes `< 0.15 s` with zero eager backend imports) that gives you:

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

## Ecosystem Overview

| Domain | PANBIOTA API | Wrapped Packages |
| :--- | :--- | :--- |
| **Single-cell RNA** | `pb.pp`, `pb.embed`, `pb.cluster`, `pb.traj`, `pb.da`, `pb.de`, `pb.grn`, `pb.run_scrna` | `meniscus-sc`, `meridian-embed`, `fissure-cluster`, `rheon-sc`, `fulcrum-sc`, `isocline`, `nomos-grn` |
| **Spatial** | `pb.spatial`, `pb.segment`, `pb.run_spatial` | `solstice-spatial`, `meridian-embed`, optional `septum` |
| **Chromatin (scATAC)** | `pb.atac`, `pb.run_atac` | `intaglio-atac`, `meridian-embed`, `fissure-cluster` |
| **Sequencing & Assembly** | `pb.map`, `pb.assemble_genome`, `pb.assemble_transcriptome`, `pb.call_variants`, `pb.call_trio` | `vernier-sc`, `carina-asm`, `weft-asm`, `chiasm` |
| **Annotation & Phylogeny** | `pb.annotate`, `pb.index_proteins`, `pb.search`, `pb.align`, `pb.tree`, `pb.run_genomics` | `scansion`, `parallax-align`, `cladon` |
| **Observatory & `.pbx` I/O** | `pb.open_pbx`, `pb.read`, `pb.read_pbx`, `pb.pbx_fixture`, `pb.explore` | Built-in zero-dep `.pbx` reader, optional `orrery-sc` |

## Practical Notes & Limitations

- **Bundled `.pbx` reader:** Reads local files and HTTP(S) byte-range URLs without extra dependencies, hides legacy uncalibrated trajectory blocks per the PBX1 specification, and preserves raw floating-point EM counts; round only when a downstream count model strictly requires whole integers.
- **Safe wrapper defaults:** `pb.da` defaults `test_intrinsic=False` and warns when `block_key` duplicates 2-condition auto-paired donor strata; `pb.grn` defaults `use_pseudotime=False`, combines `(batch_key, donor_key)` pairs for Nomos, and rejects ambiguous duplicate TF names; `pb.traj` raises on read-only backed AnnData (`backed="r"`).
- **Upstream limitations:** Each wrapped method documents its own statistical and scaling limitations in its repository README (for example, seed sensitivity in SVG/GRN selection, binary `0/1` spatial count bypass, unrooted trajectory orientation, and hard-masked FASTAs in gene prediction). Version history is maintained in [CHANGELOG.md](CHANGELOG.md).

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
