"""Live cross-package end-to-end integration tests across single-cell, spatial, ATAC, and genomics.

Each test runs only when its required backend packages are installed in the active environment
(skipped cleanly in minimal `[dev]` CI, executed in full when optional backends are installed).
"""
from __future__ import annotations

import importlib.util
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import pytest

import panbiota as pb
from panbiota import schema


def _has(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _make_structured_scrna(n_cells: int = 240, n_genes: int = 80, seed: int = 42) -> ad.AnnData:
    """Create a realistic donor-replicated multi-type raw-count scRNA-seq dataset."""
    rng = np.random.default_rng(seed)
    n_donors = 6
    n_types = 3
    per_donor = n_cells // n_donors
    donors, conds, ctypes = [], [], []
    rows = []

    base_profiles = rng.gamma(shape=1.5, scale=1.0, size=(n_types, n_genes))
    for k in range(n_types):
        base_profiles[k, k * 15 : (k + 1) * 15] += 8.0

    for d in range(n_donors):
        cond = "ctrl" if d < 3 else "stim"
        probs = [0.45, 0.45, 0.10] if cond == "ctrl" else [0.25, 0.25, 0.50]
        ct_assign = rng.choice(n_types, size=per_donor, p=probs)
        for c in ct_assign:
            rate = base_profiles[c].copy()
            if cond == "stim":
                rate[60:70] *= 5.0
            rows.append(rng.poisson(rate))
            donors.append(f"donor_{d}")
            conds.append(cond)
            ctypes.append(f"type_{c}")

    X = sp.csr_matrix(np.asarray(rows, dtype=np.float32))
    obs = pd.DataFrame(
        {"donor": donors, "condition": conds, "true_type": ctypes},
        index=[f"cell_{i}" for i in range(len(donors))],
    )
    var = pd.DataFrame(index=[f"GENE_{j:03d}" for j in range(n_genes)])
    return ad.AnnData(X=X, obs=obs, var=var)


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "nomos"),
    reason="Live scRNA backends not installed",
)
def test_live_scrna_pipeline_end_to_end(tmp_path: Path):
    """Pipeline 1: Meniscus -> MERIDIAN -> FISSURE -> Rheon -> Fulcrum -> (Isocline) -> Nomos."""
    adata = _make_structured_scrna()
    has_isocline = _has("isocline")

    pb.run_scrna(
        adata,
        condition="condition",
        donor="donor",
        tfs=["GENE_000", "GENE_015", "GENE_030", "GENE_060", "GENE_061"],
        run_traj=True,
        run_da=True,
        run_de=has_isocline,
        run_grn=True,
        device="cpu",
        seed=0,
    )

    assert "counts" in adata.layers
    assert "panbiota_clean" in adata.layers
    assert "X_panbiota" in adata.obsm
    assert "X_meridian" in adata.obsm and adata.obsm["X_meridian"].shape == (adata.n_obs, 2)
    assert "panbiota_cluster" in adata.obs.columns
    assert "panbiota_pseudotime" in adata.obs.columns
    assert "panbiota_doublet_prob" in adata.obs.columns
    assert "panbiota_da_lfc" in adata.obs.columns
    assert "panbiota_da_fdr" in adata.obs.columns
    assert "nomos" in adata.uns
    if has_isocline:
        assert "panbiota_de" in adata.uns
        de_df = adata.uns["panbiota_de"]
        assert "padj" in de_df.columns

    # Verify zero-drift online MERIDIAN transform via pb.embed(..., model=fitted)
    _, mer_model = pb.embed(adata, device="cpu", seed=0, return_model=True)
    ad_q = adata[:16].copy()
    del ad_q.obsm["X_meridian"]
    pb.embed(ad_q, model=mer_model)
    assert ad_q.obsm["X_meridian"].shape == (16, 2)

    # Verify append-only provenance & clean .h5ad roundtrip
    hist = schema.get_history(adata)
    expected_steps = ["pp", "embed", "cluster", "traj", "da"] + (["de"] if has_isocline else []) + ["grn", "embed"]
    assert [h["step"] for h in hist] == expected_steps

    h5_path = tmp_path / "scrna_out.h5ad"
    adata.write_h5ad(h5_path)
    reloaded = ad.read_h5ad(h5_path)
    assert [h["step"] for h in schema.get_history(reloaded)] == expected_steps


@pytest.mark.skipif(
    not _has("solstice", "meridian"),
    reason="SOLSTICE/MERIDIAN backends not installed",
)
def test_live_spatial_pipeline_end_to_end():
    """Pipeline 2: SOLSTICE spatial domains + SVGs + signaling -> MERIDIAN embedding."""
    rng = np.random.default_rng(7)
    gx, gy = np.meshgrid(np.arange(12), np.arange(12))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    n_spots = coords.shape[0]
    n_genes = 40
    X = rng.poisson(2.0, size=(n_spots, n_genes)).astype(np.float32)
    left = coords[:, 0] < 6
    X[left, :10] += rng.poisson(20.0, size=(int(left.sum()), 10))
    X[~left, 10:20] += rng.poisson(20.0, size=(int((~left).sum()), 10))

    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=[f"spot_{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=[f"SG_{j}" for j in range(n_genes)]),
    )
    adata.obsm["spatial"] = coords

    _, sp_model = pb.spatial(
        adata,
        spatial_key="spatial",
        run_svgs=True,
        lr_pairs=[("SG_0", "SG_10")],
        device="cpu",
        seed=0,
        return_model=True,
    )
    pb.embed(adata, use_rep="X_solstice", device="cpu", seed=0)

    assert "panbiota_spatial_domain" in adata.obs.columns
    assert "X_solstice" in adata.obsm
    assert "X_panbiota" in adata.obsm
    assert "X_meridian" in adata.obsm
    assert "solstice_svg_qval" in adata.var.columns
    assert "solstice_ccc" in adata.uns
    import inspect

    if "prior_free" in inspect.signature(sp_model.fit_anndata).parameters:
        assert "solstice_ccc_downstream" in adata.uns
    else:
        assert "solstice_ccc_responses" in adata.uns
    assert adata.uns["solstice_meta"]["normalized"] is True
    assert sp_model._anndata_normalized_ is True
    assert [h["step"] for h in schema.get_history(adata)] == ["spatial", "embed"]


@pytest.mark.skipif(
    not _has("intaglio", "meridian", "fissure"),
    reason="INTAGLIO/MERIDIAN/FISSURE backends not installed",
)
def test_live_atac_pipeline_end_to_end():
    """Pipeline 3: INTAGLIO peak-free scATAC -> MERIDIAN -> FISSURE."""
    rng = np.random.default_rng(11)
    n_cells, n_tiles = 120, 160
    X = rng.poisson(0.15, size=(n_cells, n_tiles)).astype(np.float32)
    X[:60, :40] += rng.poisson(1.8, size=(60, 40))
    X[60:, 40:80] += rng.poisson(1.8, size=(60, 40))
    var_names = [f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(n_tiles)]
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=[f"atac_{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=var_names),
    )

    pb.run_atac(adata, max_rank=16, n_neighbors=10, device="cpu", seed=0)

    assert "X_intaglio" in adata.obsm
    assert "X_panbiota" in adata.obsm
    assert "X_meridian" in adata.obsm
    assert "panbiota_cluster" in adata.obs.columns
    assert "panbiota_doublet_prob" in adata.obs.columns
    assert [h["step"] for h in schema.get_history(adata)] == ["atac", "embed", "cluster"]


@pytest.mark.skipif(
    not _has("scansion", "parallax", "cladon"),
    reason="SCANSION/PARALLAX/CLADON backends not installed",
)
def test_live_genomics_scansion_parallax_cladon_handoff(tmp_path: Path):
    """Pipeline 4: SCANSION gene prediction -> PARALLAX homology search -> CLADON MSA & tree (non-vacuous)."""
    biased_codons = [
        ("CTG", "L"), ("GAA", "E"), ("AAA", "K"), ("GCG", "A"), ("CCG", "P"),
        ("GGC", "G"), ("ATT", "I"), ("ACC", "T"), ("AAC", "N"), ("GAT", "D"),
        ("TTC", "F"), ("TAT", "Y"), ("CAG", "Q"), ("CGT", "R"), ("AGC", "S"),
        ("GTG", "V"), ("GAT", "D"), ("GAA", "E"), ("CTG", "L"), ("GCG", "A"),
    ]
    aa_table = list("AELKVPGITNDFYQRSWMHE")
    rng = np.random.default_rng(123)

    orf_seqs = []
    prot_seqs = []
    for _ in range(25):
        idxs = rng.integers(0, len(biased_codons), size=220)
        dna = "AGGAGGTAAAAA" + "ATG" + "".join(biased_codons[i][0] for i in idxs) + "TAA"
        aa = "M" + "".join(biased_codons[i][1] for i in idxs)
        orf_seqs.append(dna)
        prot_seqs.append(aa)

    spacer = "TTTTAAAATTTTAAAA" * 4
    contig = spacer + spacer.join(orf_seqs) + spacer
    genome_fa = tmp_path / "mini_genome.fa"
    genome_fa.write_text(f">contig_1\n{contig}\n", encoding="utf-8")

    # Protein DB containing 4 divergent homologs of ORF 0 + decoys
    db_lines = []
    for k in range(4):
        seq = list(prot_seqs[0])
        for pos in rng.choice(range(1, len(seq)), size=15 + 5 * k, replace=False):
            seq[pos] = aa_table[int(rng.integers(0, len(aa_table)))]
        db_lines.append(f">homolog_{k}\n" + "".join(seq) + "\n")
    for g in range(1, 6):
        db_lines.append(f">other_{g}\n{prot_seqs[g]}\n")
    db_fa = tmp_path / "ref_db.faa"
    db_fa.write_text("".join(db_lines), encoding="utf-8")

    res = pb.run_genomics(
        "genome_to_tree",
        genome_fasta=genome_fa,
        protein_db=db_fa,
        out_dir=tmp_path / "g2t_out",
        device="cpu",
        run_null_calibration=False,
    )
    assert res["proteins_fasta"].exists()
    assert res["hits_tsv"].exists()
    assert len(res["annotation"].genes) >= 5, "SCANSION should predict genes on the synthetic prokaryotic contig"
    assert len(res["hits"]) >= 4, "PARALLAX should recover DB homolog hits"
    assert res["msa"] is not None and res["tree"] is not None
    assert any(n.startswith("homolog_") for n in res["msa"].names), f"Expected DB homologs in MSA, got {res['msa'].names}"
    assert ";" in res["tree"].newick


def _make_gapped_family(letters: str, n_seqs: int = 16, length: int = 240, seed: int = 0) -> list[tuple[str, str]]:
    """Evolve one random sequence along a random tree with substitutions and short deletions."""
    rng = np.random.default_rng(seed)
    alphabet = np.array(list(letters))
    lineages = [rng.choice(alphabet, size=length)]
    while len(lineages) < n_seqs:
        parent = lineages.pop(int(rng.integers(len(lineages))))
        for _ in range(2):
            child = parent.copy()
            mutated = rng.random(child.size) < 0.12
            child[mutated] = rng.choice(alphabet, size=int(mutated.sum()))
            start = int(rng.integers(child.size - 12))
            lineages.append(np.delete(child, slice(start, start + int(rng.integers(3, 12)))))
    return [(f"s{i:02d}", "".join(seq)) for i, seq in enumerate(lineages)]


@pytest.mark.skipif(not _has("cladon"), reason="CLADON backend not installed")
@pytest.mark.parametrize("letters", ["ACGT", "ACDEFGHIKLMNPQRSTVWY"], ids=["dna", "protein"])
def test_live_tree_of_alignment_matches_align_and_tree(letters: str):
    import cladon

    records = _make_gapped_family(letters)
    aligned = pb.align(records, device="cpu", run_null_calibration=False)
    joint_aligned, joint = pb.align_and_tree(records, device="cpu", run_null_calibration=False)
    assert aligned.aligned_seqs == joint_aligned.aligned_seqs
    assert any("-" in seq for seq in aligned.aligned_seqs)

    split = pb.tree(aligned, device="cpu")
    direct = cladon.infer_tree(aligned, device="cpu")
    assert split.newick == joint.newick == direct.newick
    # Threaded sums can differ in the last bits between runs.
    assert split.loglik == pytest.approx(joint.loglik, rel=1e-9)
    assert split.loglik == pytest.approx(direct.loglik, rel=1e-9)

    # Explicit options still reach CLADON and change the model on a gapped alignment.
    by_indel = {v: pb.tree(aligned, device="cpu", use_indel_model=v).loglik for v in (True, False)}
    for v, loglik in by_indel.items():
        assert loglik == pytest.approx(cladon.infer_tree(aligned, device="cpu", use_indel_model=v).loglik, rel=1e-9)
    assert abs(by_indel[True] - by_indel[False]) > 1.0


@pytest.mark.skipif(
    not _has("vernier", "meniscus"),
    reason="VERNIER/Meniscus backends not installed",
)
def test_live_vernier_to_meniscus_handoff(tmp_path: Path):
    """Pipeline 5: Raw paired-end FASTQ -> VERNIER (pb.map) -> Meniscus (pb.pp) handoff."""
    rng = np.random.default_rng(99)
    bases = np.array(list("ACGT"))

    n_genes = 12
    gene_len = 400
    spacer = "A" * 200
    gene_seqs = []
    gtf_lines = []
    contig_parts = []
    pos = 1
    for g in range(n_genes):
        seq = "".join(rng.choice(bases, size=gene_len))
        gene_seqs.append(seq)
        contig_parts.append(seq)
        contig_parts.append(spacer)
        start = pos
        end = pos + gene_len - 1
        gtf_lines.append(
            f'chr1\tpanbiota\texon\t{start}\t{end}\t.\t+\t.\tgene_id "G{g:02d}"; transcript_id "T{g:02d}"; gene_name "G{g:02d}";'
        )
        pos = end + 1 + len(spacer)

    fa_path = tmp_path / "mini_ref.fa"
    gtf_path = tmp_path / "mini_ref.gtf"
    fa_path.write_text(">chr1\n" + "".join(contig_parts) + "\n", encoding="utf-8")
    gtf_path.write_text("\n".join(gtf_lines) + "\n", encoding="utf-8")

    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(24)]
    r1_lines, r2_lines = [], []
    read_id = 0
    for c_idx, cb in enumerate(cbs):
        pref_genes = range(0, 6) if c_idx < 12 else range(6, 12)
        for g in pref_genes:
            for _ in range(4):
                umi = "".join(rng.choice(bases, size=12))
                offset = int(rng.integers(0, gene_len - 75))
                r2_seq = gene_seqs[g][offset : offset + 75]
                r1_seq = cb + umi
                r1_lines.append(f"@r{read_id}/1\n{r1_seq}\n+\n{'I'*len(r1_seq)}\n")
                r2_lines.append(f"@r{read_id}/2\n{r2_seq}\n+\n{'I'*len(r2_seq)}\n")
                read_id += 1

    r1_path = tmp_path / "sample_R1.fastq"
    r2_path = tmp_path / "sample_R2.fastq"
    r1_path.write_text("".join(r1_lines), encoding="utf-8")
    r2_path.write_text("".join(r2_lines), encoding="utf-8")

    sam_out = tmp_path / "sam_out" / "vernier.sam"
    adata = pb.map(
        [r1_path, r2_path],
        fasta_path=fa_path,
        gtf_path=gtf_path,
        out_sam=sam_out,
        n_threads=2,
    )
    assert sam_out.is_file() and sam_out.stat().st_size > 0
    assert "@HD" in sam_out.read_text(encoding="utf-8")
    assert adata.n_obs >= 10
    assert "counts" in adata.layers
    assert "spliced" in adata.layers

    pb.pp(adata, device="cpu", seed=0)
    assert "X_panbiota" in adata.obsm
    assert "panbiota_clean" in adata.layers
    assert [h["step"] for h in schema.get_history(adata)] == ["map", "pp"]


@pytest.mark.skipif(
    not _has("intaglio", "meridian", "fissure"),
    reason="INTAGLIO/MERIDIAN/FISSURE backends not installed",
)
def test_live_atac_null_poisson_abstains_gracefully():
    """Null flat Poisson ATAC data yields 0-rank INTAGLIO embedding and pb.run_atac abstains cleanly."""
    rng = np.random.default_rng(7)
    X = sp.csr_matrix(rng.poisson(0.4, size=(200, 600)).astype(np.float32))
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 300 + ["chr2"] * 300,
            "start": list(range(0, 150000, 500)) * 2,
            "width": [500] * 600,
            "gc": rng.uniform(0.35, 0.65, size=600).astype(np.float32),
        },
        index=[f"t{i}" for i in range(600)],
    )
    adata = ad.AnnData(X=X, var=var)
    with pytest.warns(UserWarning, match="0-dimensional"):
        out = pb.run_atac(adata, device="cpu", seed=0, copy=True)
    assert out.obsm["X_intaglio"].shape == (200, 0)
    assert out.obsm["X_panbiota"].shape == (200, 0)
    assert "X_meridian" not in out.obsm
    assert out.uns["panbiota"]["null_abstention"] is True


@pytest.mark.skipif(
    not _has("nomos"),
    reason="Nomos backend not installed",
)
def test_live_grn_dataframe_prior_permutation_invariance():
    """Metamorphic test: permuting DataFrame prior rows/cols must produce identical Nomos GRN weights."""
    adata = _make_structured_scrna(n_cells=180, n_genes=40, seed=17)
    tfs = ["GENE_000", "GENE_015", "GENE_030", "GENE_005"]
    genes = list(adata.var_names)

    rng = np.random.default_rng(77)
    raw_prior = rng.uniform(0.0, 1.0, size=(len(tfs), len(genes))).astype(np.float64)
    prior_canonical = pd.DataFrame(raw_prior, index=tfs, columns=genes)

    # Alphabetically sorted / shuffled prior (matching intaglio.to_nomos_prior ordering)
    tfs_shuf = sorted(tfs, reverse=True)
    genes_shuf = list(reversed(genes))
    prior_shuffled = prior_canonical.loc[tfs_shuf, genes_shuf]

    _, res_a = pb.grn(adata.copy(), tf_names=tfs, prior=prior_canonical, compute_fdr=False, device="cpu", seed=0, return_result=True)
    _, res_b = pb.grn(adata.copy(), tf_names=tfs, prior=prior_shuffled, compute_fdr=False, device="cpu", seed=0, return_result=True)

    assert res_a.tf_names == res_b.tf_names
    assert res_a.gene_names == res_b.gene_names
    assert np.allclose(res_a.weights, res_b.weights, atol=1e-6)


@pytest.mark.skipif(
    not _has("meniscus", "isocline"),
    reason="Meniscus/Isocline backends not installed",
)
def test_live_case_control_de_power_parity_and_unavailable_status(tmp_path: Path):
    """Verify pb.de default basis achieves full parity with standalone Isocline on case-control DE
    and reports inference_status='unavailable' (not 0 hits) when residual df == 0."""
    import isocline

    rng = np.random.default_rng(2026)
    n_donors, per_d, n_genes = 8, 100, 120
    base = rng.gamma(1.8, 1.2, size=(3, n_genes))
    for k in range(3):
        base[k, k * 20 : (k + 1) * 20] += 5.0

    rows, ds, cs = [], [], []
    for d in range(n_donors):
        cond = "ctrl" if d < 4 else "stim"
        donor_shift = np.exp(rng.normal(0, 0.25, size=n_genes))
        cts = rng.choice(3, size=per_d)
        for c in cts:
            rate = base[c] * donor_shift
            if cond == "stim":
                rate[80:95] *= 2.5  # 15 planted DE genes
            rows.append(rng.poisson(rate))
            ds.append(f"d{d}")
            cs.append(cond)

    adata = ad.AnnData(
        X=sp.csr_matrix(np.asarray(rows, dtype=np.float32)),
        obs=pd.DataFrame({"donor": ds, "cond": cs}, index=[f"c{i}" for i in range(len(ds))]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    # Run pb.pp without batch_key (putting condition signal into X_panbiota)
    pb.pp(adata, device="cpu", seed=0)
    _, res_pb = pb.de(adata, condition="cond", donor="donor", return_result=True)
    res_iso = isocline.de(adata, donor_key="donor", formula="~ cond", contrast="cond", basis="within_donor_pca", layer="counts")

    true_set = {f"G{j}" for j in range(80, 95)}
    sig_pb = set(res_pb.table.loc[res_pb.table["padj"] < 0.05, "gene"])
    sig_iso = set(res_iso.table.loc[res_iso.table["padj"] < 0.05, "gene"])
    assert sig_pb == sig_iso, "pb.de(basis='auto') must match standalone Isocline within_donor_pca exactly"
    assert len(sig_pb & true_set) >= 12, f"Expected high planted DE power, got {len(sig_pb & true_set)}/15"

    h_de = schema.get_history(adata)[-1]
    assert h_de["inputs"]["basis"] == "within_donor_pca"
    assert h_de["meta"]["inference_status"] == "completed"
    assert h_de["meta"]["n_sig_fdr05"] == len(sig_pb)

    # Now test 2-donor (0 residual df) dataset -> inference_status == "unavailable", n_sig_fdr05 is None
    ad_2d = adata[adata.obs["donor"].isin(["d0", "d4"])].copy()
    pb.de(ad_2d, condition="cond", donor="donor")
    h_2d = schema.get_history(ad_2d)[-1]
    assert h_2d["meta"]["inference_status"] == "unavailable"
    assert h_2d["meta"]["n_sig_fdr05"] is None
    p_h5 = tmp_path / "two_donor_de.h5ad"
    schema.write_h5ad(ad_2d, p_h5)
    assert schema.get_history(ad.read_h5ad(p_h5))[-1]["meta"]["n_sig_fdr05"] is None


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "nomos"),
    reason="Meniscus/MERIDIAN/FISSURE/Nomos backends not installed",
)
def test_live_grn_donor_split_key_and_inference_statuses():
    """Verify run_scrna forwards donor as split_key to pb.grn (controlling donor-confounded FPs)
    and records disabled/unavailable/completed statuses accurately."""
    rng = np.random.default_rng(1337)
    n_donors, per_d, n_genes = 8, 60, 40
    # Strong shared donor-level latent factors across genes 0..19 (induce spurious correlation across cells!)
    # plus genuine within-donor causal regulation TF G0 -> G20, G21, G22
    rows, donors = [], []
    for d in range(n_donors):
        z_donor = rng.normal(0.0, 1.5)
        for _ in range(per_d):
            base = np.full(n_genes, 1.5, dtype=np.float64)
            # Donor-shared confounding factor on genes 0..19
            base[:20] *= np.exp(0.6 * z_donor)
            # True within-donor TF activity for G0 -> G20..G23
            tf0 = rng.gamma(shape=2.0, scale=2.0)
            base[0] = 1.0 + tf0
            base[20:24] = 0.5 + 1.5 * tf0
            rows.append(rng.poisson(np.clip(base, 0.05, 100.0)))
            donors.append(f"donor_{d}")

    adata = ad.AnnData(
        X=sp.csr_matrix(np.asarray(rows, dtype=np.float32)),
        obs=pd.DataFrame({"donor": donors}, index=[f"cell_{i}" for i in range(len(donors))]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    tfs = ["G0", "G1", "G2", "G3"]

    # Run via run_scrna with donor -> automatically forwards split_key="donor"
    pb.run_scrna(
        adata,
        donor="donor",
        tfs=tfs,
        run_traj=False,
        run_da=False,
        run_de=False,
        run_grn=True,
        device="cpu",
        seed=0,
    )
    h_grn = schema.get_history(adata)[-1]
    assert h_grn["step"] == "grn"
    assert h_grn["inputs"]["split_key"] == "donor"
    assert h_grn["inputs"]["compute_fdr"] is True
    assert h_grn["meta"]["inference_status"] == "completed"
    assert isinstance(h_grn["meta"]["n_selected_edges"], int)

    # Compare against cell-split (no split_key) on the same donor-confounded data
    _, res_cell = pb.grn(adata.copy(), tf_names=tfs, split_key=None, device="cpu", seed=0, return_result=True)
    # Count false discoveries among donor-confounded genes (1..19) for confounded TFs (G1, G2, G3)
    sel_donor = np.asarray(adata.uns["nomos"]["selected"], dtype=bool)
    sel_cell = np.asarray(res_cell.selected, dtype=bool)
    fp_donor = int(sel_donor[1:, 1:20].sum())
    fp_cell = int(sel_cell[1:, 1:20].sum())
    assert fp_donor <= fp_cell, f"Donor split_key should not increase donor-confounded FPs ({fp_donor} vs {fp_cell})"

    # compute_fdr=False -> disabled, n_selected_edges is None
    ad_dis = pb.grn(adata.copy(), tf_names=tfs, compute_fdr=False, device="cpu", seed=0)
    h_dis = schema.get_history(ad_dis)[-1]
    assert h_dis["meta"]["inference_status"] == "disabled"
    assert h_dis["meta"]["n_selected_edges"] is None

    # A 1-donor split_key leaves nothing to split. Since 2.2.0 Nomos no longer splits and ignores the key.
    ad_1d = adata.copy()
    ad_1d.obs["one_donor"] = "only"
    pb.grn(ad_1d, tf_names=tfs, split_key="one_donor", compute_fdr=True, device="cpu", seed=0)
    h_1d = schema.get_history(ad_1d)[-1]
    if tuple(int(v) for v in version("nomos-grn").split(".")[:2]) >= (2, 2):
        assert h_1d["meta"]["inference_status"] == "completed"
        assert h_1d["meta"]["n_selected_edges"] == int(res_cell.selected.sum())
    else:
        assert h_1d["meta"]["inference_status"] == "unavailable"
        assert h_1d["meta"]["n_selected_edges"] is None


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "nomos"),
    reason="MENISCUS/MERIDIAN/FISSURE/NOMOS backends not installed",
)
@pytest.mark.parametrize("crossed", [False, True])
def test_live_run_scrna_grn_with_batch_and_donor(crossed):
    """`run_scrna` forwards both columns, and the edges match a direct Nomos fit on the pair."""
    import nomos

    rng = np.random.default_rng(0)
    n, donor = 480, np.repeat(np.arange(8), 60)
    batch = np.arange(n) % 2 if crossed else donor % 2
    tf0 = rng.gamma(2.0, 2.0, n)
    mu = np.full((n, 40), 1.5)
    mu[:, 0] = 1.0 + tf0
    mu[:, 20:24] = (0.5 + 1.5 * tf0)[:, None]
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(mu).astype(np.float32)),
        obs=pd.DataFrame({"donor": donor, "batch": batch}, index=[f"c{i}" for i in range(n)]).astype(str),
        var=pd.DataFrame(index=[f"G{j}" for j in range(40)]),
    )
    tfs = ["G0", "G1", "G2", "G3"]
    pair = (adata.obs["batch"] + "|" + adata.obs["donor"]).to_numpy()
    want = nomos.fit(adata.copy(), tf_names=tfs, batch_key=pair, device="cpu", seed=0)
    pb.run_scrna(
        adata, batch_key="batch", donor="donor", tfs=tfs, run_traj=False, run_da=False, run_de=False, device="cpu", seed=0
    )
    np.testing.assert_allclose(adata.uns["nomos"]["weights"], want.weights, rtol=1e-5, atol=1e-8)
    assert np.abs(want.weights).max() > 0


@pytest.mark.skipif(
    not _has("septum", "solstice", "meridian"),
    reason="SEPTUM/SOLSTICE/MERIDIAN backends not installed",
)
def test_live_septum_to_run_spatial_handoff(tmp_path: Path):
    """Live SEPTUM segmentation -> pb.run_spatial (SOLSTICE + MERIDIAN) end-to-end handoff."""
    rng = np.random.default_rng(17)
    rows = []
    # 24 synthetic cells on a 6x4 grid in 2 clear expression domains (12 left, 12 right)
    cid = 1
    for gx in range(6):
        for gy in range(4):
            cx, cy = gx * 20.0 + 10.0, gy * 20.0 + 10.0
            dom = 0 if gx < 3 else 1
            for _ in range(45):
                g = int(rng.integers(0, 6) if dom == 0 else rng.integers(6, 12))
                rows.append({
                    "x": cx + float(rng.normal(0.0, 2.0)),
                    "y": cy + float(rng.normal(0.0, 2.0)),
                    "gene": f"G{g:02d}",
                    "cell_id": cid,
                })
            cid += 1
    csv_path = tmp_path / "synth_tx.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    adata_seg = pb.segment(
        csv_path,
        x_col="x",
        y_col="y",
        gene_col="gene",
        prior_col="cell_id",
        backend="cpu",
        n_threads=2,
    )
    out = pb.run_spatial(adata_seg, device="cpu", seed=0)
    assert out.n_obs >= 18
    assert schema.COUNTS_LAYER in out.layers
    assert "spatial" in out.obsm
    assert schema.SPATIAL_DOMAIN_KEY in out.obs.columns
    assert schema.EMBED_KEY in out.obsm
    steps = [h["step"] for h in schema.get_history(out)]
    assert steps == ["segment", "spatial", "embed"]
