"""Contract & regression tests for all single-cell, genomics, explorer, and pipeline wrappers."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import pytest

import panbiota as pb
from panbiota import pipelines as pb_pipe
from panbiota import sc as pb_sc
from panbiota import schema


def _make_toy_adata(n_obs: int = 24, n_vars: int = 12, paired: bool = False) -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(2.0, size=(n_obs, n_vars)).astype(np.float32))
    if paired:
        donors = [f"d{i % 4}" for i in range(n_obs)]
        conds = ["ctrl" if (i // 4) % 2 == 0 else "stim" for i in range(n_obs)]
    else:
        donors = [f"d{i % 6}" for i in range(n_obs)]
        conds = ["ctrl" if (i % 6) < 3 else "stim" for i in range(n_obs)]
    obs = pd.DataFrame(
        {"donor": donors, "condition": conds, "batch": ["b0" if i < n_obs // 2 else "b1" for i in range(n_obs)]},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"G{j}" for j in range(n_vars)])
    return ad.AnnData(X=X, obs=obs, var=var)


def test_paired_unpaired_and_external_donor_metadata_design():
    ad_unpaired = _make_toy_adata(paired=False)
    s_key, design, contrast = pb_sc._resolve_sample_design(
        ad_unpaired, condition="condition", donor="donor", sample_key=None, design=None, auto_contrast=True
    )
    assert (s_key, design, contrast) == ("donor", "~ condition", "condition")

    ad_paired = _make_toy_adata(paired=True)
    s_key2, design2, contrast2 = pb_sc._resolve_sample_design(
        ad_paired, condition="condition", donor="donor", sample_key=None, design=None, auto_contrast=True
    )
    assert (s_key2, design2, contrast2) == ("panbiota_sample", "~ condition + donor", "condition")

    # External donor_metadata holding condition outside adata.obs
    ad_ext = _make_toy_adata(paired=False)
    del ad_ext.obs["condition"]
    donor_meta = pd.DataFrame({"treatment": ["a", "a", "a", "b", "b", "b"]}, index=[f"d{i}" for i in range(6)])
    s_key3, design3, contrast3 = pb_sc._resolve_sample_design(
        ad_ext, condition="treatment", donor="donor", sample_key=None, design=None,
        donor_metadata=donor_meta, auto_contrast=True,
    )
    assert (s_key3, design3, contrast3) == ("donor", "~ treatment", "treatment")


def test_pp_copy_semantics_and_custom_layer_provenance():
    adata = _make_toy_adata()
    adata.layers["raw_umi"] = adata.X.copy()

    class FakeMeniscus:
        def __init__(self, device="auto", seed=0):
            pass

        def fit_transform(self, target, batch_key=None, batch_idx=None, layer=None, empty_profile=None, empty_adata=None, copy=False):
            assert layer == "raw_umi"
            n = target.n_obs
            target.obsm["X_meniscus"] = np.ones((n, 5), dtype=np.float32)
            target.layers["meniscus_clean"] = target.layers[layer].copy()
            target.obs["meniscus_doublet_prob"] = np.zeros(n, dtype=np.float32)
            target.obs["meniscus_ambient_fraction"] = np.full(n, 0.05, dtype=np.float32)
            target.uns["meniscus"] = {"K_star": 5}
            return target

    fake_mod = SimpleNamespace(Meniscus=FakeMeniscus)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["pp"], "0.5.0")):
        out = pb.pp(adata, batch_key="batch", layer="raw_umi", copy=True)

    assert "X_panbiota" not in adata.obsm
    assert "X_panbiota" in out.obsm
    hist = schema.get_history(out)
    assert "layers/raw_umi" in hist[0]["outputs"]
    assert "layers/counts" not in hist[0]["outputs"]


def test_embed_explicit_X_online_model_and_neighbors_key():
    adata = _make_toy_adata()
    adata.obsm["X_pca"] = np.ones((adata.n_obs, 4), dtype=np.float32)

    calls = []

    def fake_embed_anndata(target, **kwargs):
        calls.append(kwargs)
        target.obsm[kwargs["key_added"]] = np.zeros((target.n_obs, 2), dtype=np.float32)
        return (target, "fitted_model") if kwargs.get("return_model") else target

    fake_mod = SimpleNamespace(embed_anndata=fake_embed_anndata)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["embed"], "0.6.0")):
        # 1. Explicit use_rep="X" must forward "X" (not None!)
        pb.embed(adata, use_rep="X")
        assert calls[-1]["use_rep"] == "X"
        assert "n_components" in calls[-1]

        # 2. Online model transform must NOT pass constructor kwargs
        pb.embed(adata, model="fitted_model")
        assert calls[-1]["model"] == "fitted_model"
        assert "n_components" not in calls[-1]
        assert "device" not in calls[-1]
        assert "seed" not in calls[-1]

        # 3. neighbors_key must pass use_rep=None
        pb.embed(adata, neighbors_key="neighbors")
        assert calls[-1]["neighbors_key"] == "neighbors"
        assert calls[-1]["use_rep"] is None


def test_traj_barcode_root_not_hijacked_by_cluster_key():
    adata = _make_toy_adata()
    adata.obsm["X_panbiota"] = np.ones((adata.n_obs, 4), dtype=np.float32)
    adata.obs["panbiota_cluster"] = pd.Categorical(["0"] * 12 + ["1"] * 12)
    seen = {}

    def fake_fit_anndata(target, **kwargs):
        seen.update(kwargs)
        target.obs["rheon_pseudotime"] = np.linspace(0, 1, target.n_obs, dtype=np.float32)
        return target, "rheon_model"

    fake_mod = SimpleNamespace(fit_anndata=fake_fit_anndata)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["traj"], "0.4.0")):
        # Cell barcode root must NOT force root_cluster_key
        pb.traj(adata, root="cell_0")
        assert seen["root"] == "cell_0"
        assert seen["root_cluster_key"] is None

        # Cluster label root binds root_cluster_key="panbiota_cluster"
        pb.traj(adata, root="1")
        assert seen["root_cluster_key"] == "panbiota_cluster"


def test_grn_defaults_to_counts_not_clean_layer():
    adata = _make_toy_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.layers["panbiota_clean"] = adata.X.toarray() * 0.5
    seen = {}

    class FakeRes:
        tf_names = ["G0"]
        gene_names = ["G0", "G1"]
        selected = np.zeros((1, 2), dtype=bool)

        def to_anndata(self, target, key="nomos"):
            target.uns[key] = {"selected": self.selected}

    def fake_fit(target, **kwargs):
        seen.update(kwargs)
        return FakeRes()

    fake_mod = SimpleNamespace(fit=fake_fit)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        pb.grn(adata, tf_names=["G0"])
    assert seen["layer"] == "counts"


def test_atac_fragments_uses_model_dataset_and_populates_var():
    n_cells, n_leaves = 6, 4

    class FakeIntaglio:
        def __init__(self, device="auto", seed=0):
            self.dataset = None

        def fit_fragments(self, **kwargs):
            self.dataset = SimpleNamespace(
                X_leaf=sp.csr_matrix(np.ones((n_cells, n_leaves), dtype=np.float32)),
                barcodes=[f"bc_{i}" for i in range(n_cells)],
                chroms=["chr1"],
                leaf_chrom_idx=np.zeros(n_leaves, dtype=np.int32),
                leaf_start_bp=np.arange(n_leaves, dtype=np.int64) * 500,
                leaf_width_bp=np.full(n_leaves, 500, dtype=np.int64),
                leaf_gc=np.full(n_leaves, 0.45, dtype=np.float32),
            )
            return SimpleNamespace(
                embedding=np.ones((n_cells, 3), dtype=np.float32),
                doublet_posterior=np.zeros(n_cells, dtype=np.float32),
                doublet_collision_z=np.zeros(n_cells, dtype=np.float32),
                rank=3,
                n_input_leaves=n_leaves,
                n_selected_features=n_leaves,
                null_spectral_edge=1.2,
            )

    fake_mod = SimpleNamespace(Intaglio=FakeIntaglio)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["atac"], "0.1.0")):
        out = pb.atac(frag_path="frags.tsv.gz", barcodes=[f"bc_{i}" for i in range(n_cells)], chrom_sizes={"chr1": 10000})
    assert out.shape == (n_cells, n_leaves)
    assert list(out.var.columns) == ["chrom", "start", "width", "gc"]
    assert "X_panbiota" in out.obsm


def test_parallax_blast6_parsing_and_no_nonhomolog_fallback(tmp_path: Path):
    # Verify BLAST6 TSV string parsing directly
    assert pb_pipe._parse_parallax_hit("pred_3\thom_1\t78.4\t140\t20\t0\t1\t140\t1\t140\t1e-40\t180\n") == ("pred_3", "hom_1")

    # Verify genome_to_tree sends ONLY query + matched DB homologs to CLADON (never unrelated ORFs)
    prot_fa = tmp_path / "g2t" / "scansion_proteins.faa"
    prot_fa.parent.mkdir(parents=True, exist_ok=True)
    prot_fa.write_text(">pred_0\nMAAAA\n>pred_1\nMCCCC\n>pred_2\nMDDDD\n>pred_3\nMEEEE\n", encoding="utf-8")
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(">hom_0\nMEEEA\n>hom_1\nMEEEC\n>hom_2\nMEEED\n>decoy\nMKKKK\n", encoding="utf-8")
    genome_fa = tmp_path / "g.fa"
    genome_fa.write_text(">c1\nATGAAATAA\n", encoding="utf-8")

    blast6_hits = [
        "pred_3\thom_0\t90.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t50\n",
        "pred_3\thom_1\t85.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t45\n",
        "pred_3\thom_2\t80.0\t5\t0\t0\t1\t5\t1\t5\t1e-8\t40\n",
    ]
    captured = {}

    class FakeMSA:
        def __init__(self, names):
            self.names = names

        def to_fasta(self, path):
            Path(path).write_text(">x\nM\n", encoding="utf-8")

    def fake_align_and_tree(records, **kwargs):
        captured["names"] = [n for n, _ in records]
        return FakeMSA(captured["names"]), SimpleNamespace(newick="(query_pred_3:0.1,hom_0:0.1);")

    with mock.patch("panbiota.pipelines._genomics.annotate", return_value="ann_ok"), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=blast6_hits), \
         mock.patch("panbiota.pipelines._genomics.align_and_tree", side_effect=fake_align_and_tree):
        res = pb.run_genomics("genome_to_tree", genome_fasta=genome_fa, protein_db=db_fa, out_dir=tmp_path / "g2t")
    assert captured["names"] == ["query_pred_3", "hom_0", "hom_1", "hom_2"]
    assert res["tree"] is not None

    # When 0 hits exist, must NOT pad with unrelated predicted genes
    with mock.patch("panbiota.pipelines._genomics.annotate", return_value="ann_ok"), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=[]):
        res_empty = pb.run_genomics("genome_to_tree", genome_fasta=genome_fa, protein_db=db_fa, out_dir=tmp_path / "g2t")
    assert res_empty["msa"] is None and res_empty["tree"] is None and res_empty["selected_sequences"] == 0


def test_rna_to_tree_bam_uses_separate_gtf_and_fasta(tmp_path: Path):
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(">h0\nMAAAA\n>h1\nMAAAC\n>h2\nMAAAD\n", encoding="utf-8")
    asm_calls = []

    def fake_asm(inputs, out_path, **kwargs):
        asm_calls.append((inputs, Path(out_path), kwargs))
        return ["tx"]

    with mock.patch("panbiota.pipelines._genomics.assemble_transcriptome", side_effect=fake_asm), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=[]):
        # Reference BAM mode without ref_fasta must raise ValueError
        with pytest.raises(ValueError, match="ref_fasta"):
            pb.run_genomics("rna_to_tree", inputs="aligned.bam", protein_db=db_fa, out_dir=tmp_path / "r2t")

        # Reference BAM mode with ref_fasta writes .gtf as out_path and .fa as out_fasta
        pb.run_genomics("rna_to_tree", inputs="aligned.bam", ref_fasta="ref.fa", protein_db=db_fa, out_dir=tmp_path / "r2t")
    assert asm_calls[-1][1].suffix == ".gtf"
    assert Path(asm_calls[-1][2]["out_fasta"]).suffix == ".fa"


def test_genomics_wrappers_forward_exact_signatures():
    # Carina (auto threads when None)
    fake_carina = SimpleNamespace(assemble=mock.MagicMock(return_value="asm_ok"))
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.2.0")):
        res = pb.assemble_genome("r1.fq.gz", "out.fa", reads2="r2.fq.gz", out_gfa="out.gfa")
    assert res == "asm_ok"
    fake_carina.assemble.assert_called_once_with(
        reads="r1.fq.gz", out_fasta="out.fa", reads2="r2.fq.gz", out_gfa="out.gfa", out_stats=None
    )

    # WEFT auto-dispatch & empty input guard
    fake_weft = SimpleNamespace(
        assemble_reference=mock.MagicMock(return_value=["tx1"]),
        assemble_denovo=mock.MagicMock(return_value="denovo_res"),
    )
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_weft, pb.TOOLS_BY_KEY["assemble_transcriptome"], "0.2.0")):
        assert pb.assemble_transcriptome("aligned.bam", "out.gtf", ref_fasta="ref.fa") == ["tx1"]
        assert pb.assemble_transcriptome("reads_R1.fastq.gz", "out.fa", r2_paths="reads_R2.fastq.gz") == "denovo_res"
        with pytest.raises(ValueError):
            pb.assemble_transcriptome([], "out.fa")

    # CHIASM
    fake_chiasm = SimpleNamespace(call_variants=mock.MagicMock(return_value=0))
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.1.0")):
        rc = pb.call_variants("sample.bam", "ref.fa", "out.vcf", region="chr1:1-1000", threads=4)
    assert rc == 0
    fake_chiasm.call_variants.assert_called_once_with(
        bam_path="sample.bam", ref_path="ref.fa", out_vcf="out.vcf",
        region="chr1:1-1000", sample_name="SAMPLE", threads=4, paradigm="unified", verbose=False,
    )


def test_atac_region_var_parsing():
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((4, 3), dtype=np.float32)),
        var=pd.DataFrame(index=["chr1:100-600", "chr1:1000-1500", "chr2:50-550"]),
    )
    chroms, starts, widths = pb_sc._parse_region_var(adata)
    assert chroms == ["chr1", "chr1", "chr2"]
    assert starts == [100, 1000, 50]
    assert widths == [500, 500, 500]


def test_explore_defaults_and_mode_guards(tmp_path: Path):
    adata = _make_toy_adata()
    adata.obsm["X_panbiota"] = np.zeros((adata.n_obs, 4), dtype=np.float32)
    adata.obsm["X_meridian"] = np.zeros((adata.n_obs, 2), dtype=np.float32)
    adata.obs["panbiota_cluster"] = pd.Categorical(["0"] * adata.n_obs)

    # mode="info" works directly on in-memory AnnData
    info = pb.explore(adata, mode="info")
    assert info["n_obs"] == adata.n_obs

    fake_orrery = SimpleNamespace(
        launch=mock.MagicMock(return_value="launched"),
        build=mock.MagicMock(return_value=tmp_path / "b.orrery"),
        serve=mock.MagicMock(return_value=None),
    )
    with mock.patch("panbiota._explore.load_backend", return_value=(fake_orrery, pb.TOOLS_BY_KEY["explore"], "0.1.0")):
        assert pb.explore(adata, open_browser=False) == "launched"
        _, kwargs = fake_orrery.launch.call_args
        assert kwargs["layout"] == "X_meridian"
        assert kwargs["space"] == "X_panbiota"
        assert kwargs["color_by"] == "panbiota_cluster"

        # mode="build" accepts explicit layouts= without duplicate-kwarg TypeError
        pb.explore(adata, mode="build", out_dir=tmp_path / "b", layouts=["X_meridian"])
        assert fake_orrery.build.call_args.kwargs["layouts"] == ["X_meridian"]

        # mode="serve" rejects in-memory AnnData cleanly
        with pytest.raises(TypeError, match="prebuilt"):
            pb.explore(adata, mode="serve")


def test_rna_to_tree_groups_homologs_by_query_transcript(tmp_path: Path):
    """rna_to_tree must never pool unrelated gene families from distinct transcripts into one tree."""
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(
        ">famA_0\nMAAAA\n>famA_1\nMAAAC\n>famA_2\nMAAAD\n>famA_3\nMAAAE\n"
        ">famB_0\nMKKKK\n>famB_1\nMKKKL\n>famB_2\nMKKKM\n",
        encoding="utf-8",
    )
    mixed_hits = [
        "tx_B\tfamB_0\t90.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t50\n",
        "tx_B\tfamB_1\t85.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t45\n",
        "tx_B\tfamB_2\t80.0\t5\t0\t0\t1\t5\t1\t5\t1e-8\t40\n",
        "tx_A\tfamA_0\t95.0\t5\t0\t0\t1\t5\t1\t5\t1e-12\t60\n",
        "tx_A\tfamA_1\t92.0\t5\t0\t0\t1\t5\t1\t5\t1e-11\t55\n",
        "tx_A\tfamA_2\t88.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t50\n",
        "tx_A\tfamA_3\t84.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t45\n",
    ]
    captured = {}

    class FakeMSA:
        def to_fasta(self, path):
            Path(path).write_text(">x\nM\n", encoding="utf-8")

    def fake_align_and_tree(records, **kwargs):
        captured["names"] = [n for n, _ in records]
        return FakeMSA(), SimpleNamespace(newick="(famA_0:0.1,famA_1:0.1);")

    with mock.patch("panbiota.pipelines._genomics.assemble_transcriptome", return_value="asm_ok"), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=mixed_hits), \
         mock.patch("panbiota.pipelines._genomics.align_and_tree", side_effect=fake_align_and_tree):
        res = pb.run_genomics("rna_to_tree", inputs="reads.fastq.gz", protein_db=db_fa, out_dir=tmp_path / "r2t_2fam")

    assert captured["names"] == ["famA_0", "famA_1", "famA_2", "famA_3"]
    assert res["selected_sequences"] == 4
    assert res["tree"] is not None


def test_run_atac_null_0col_abstains_gracefully():
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((10, 8), dtype=np.float32)),
        var=pd.DataFrame(index=[f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(8)]),
    )

    class FakeNullIntaglio:
        def __init__(self, device="auto", seed=0):
            pass

        def fit_tile_matrix(self, X, **kwargs):
            n = X.shape[0]
            return SimpleNamespace(
                embedding=np.zeros((n, 0), dtype=np.float32),
                doublet_posterior=np.zeros(n, dtype=np.float32),
                doublet_collision_z=np.zeros(n, dtype=np.float32),
                rank=0,
                n_input_leaves=X.shape[1],
                n_selected_features=0,
                null_spectral_edge=1.0,
            )

    fake_mod = SimpleNamespace(Intaglio=FakeNullIntaglio)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["atac"], "0.1.0")):
        with pytest.warns(UserWarning, match="0-dimensional"):
            out = pb.run_atac(adata, device="cpu", seed=0, copy=True)

    assert out.obsm["X_intaglio"].shape == (10, 0)
    assert out.obsm["X_panbiota"].shape == (10, 0)
    assert "X_meridian" not in out.obsm
    assert "panbiota_cluster" not in out.obs.columns
    assert out.uns["panbiota"]["null_abstention"] is True

    # Direct pb.embed / pb.cluster on 0-feature latent raise crisp ValueError
    with mock.patch("panbiota.sc.load_backend", return_value=(SimpleNamespace(), pb.TOOLS_BY_KEY["embed"], "0.6.0")):
        with pytest.raises(ValueError, match="0 features"):
            pb.embed(out)
    with mock.patch("panbiota.sc.load_backend", return_value=(SimpleNamespace(), pb.TOOLS_BY_KEY["cluster"], "0.4.1")):
        with pytest.raises(ValueError, match="0 features"):
            pb.cluster(out)


def test_map_out_sam_validation_and_verification(tmp_path: Path):
    class FakeIndex:
        def map_and_quantify_long_native(self, fq_list, anchor_seq="", cb_len=0, umi_len=0):
            return None, {}

    class FakeVernier:
        def __init__(self, write_sam: bool = True):
            self.index = FakeIndex()
            self._write_sam = write_sam

        @classmethod
        def load_index(cls, index_path, n_threads=0):
            return cls(write_sam=getattr(cls, "_next_write_sam", True))

        def map_and_quantify(self, fastq_paths, out_sam="", **kwargs):
            if out_sam and self._write_sam:
                Path(out_sam).write_text("@HD\tVN:1.6\n", encoding="utf-8")
            return ad.AnnData(X=sp.csr_matrix(np.ones((4, 3), dtype=np.float32)))

    fake_mod = SimpleNamespace(Vernier=FakeVernier)
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["map"], "0.2.1")):
        # Single-end / long-read with out_sam raises ValueError instead of silently ignoring
        with pytest.raises(ValueError, match="paired-end"):
            pb.map("long_reads.fastq.gz", index_path="idx.vidx", out_sam=tmp_path / "out.sam")

        # Paired-end creates parent dir and succeeds when SAM is written
        sam_path = tmp_path / "nested" / "aligned.sam"
        FakeVernier._next_write_sam = True
        out = pb.map(["r1.fq.gz", "r2.fq.gz"], index_path="idx.vidx", out_sam=sam_path)
        assert sam_path.is_file()
        assert "file/aligned.sam" in schema.get_history(out)[0]["outputs"]

        # Paired-end raises RuntimeError if backend silently fails to create SAM file
        FakeVernier._next_write_sam = False
        with pytest.raises(RuntimeError, match="without writing the requested SAM"):
            pb.map(["r1.fq.gz", "r2.fq.gz"], index_path="idx.vidx", out_sam=tmp_path / "missing.sam")


def test_run_genomics_raises_typeerror_on_missing_or_typo_kwargs():
    with pytest.raises(TypeError) as exc_info:
        pb.run_genomics("genome_to_tree", genome_fasta="dummy.fa", target_fasta="db.faa")
    msg = str(exc_info.value)
    assert "protein_db" in msg
    assert "out_dir" in msg
    assert "target_fasta" in msg


def test_grn_dataframe_prior_aligns_by_name_and_rejects_mismatches():
    adata = _make_toy_adata(n_obs=12, n_vars=4)
    # var_names are G0, G1, G2, G3; pass TFs in non-alphabetical order [G2, G0]
    tfs = ["G2", "G0"]
    # Build DataFrame prior in reversed/alphabetical order (like intaglio.to_nomos_prior)
    prior_canonical = pd.DataFrame(
        [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        index=["G2", "G0"],
        columns=["G0", "G1", "G2", "G3"],
    )
    prior_permuted = prior_canonical.loc[["G0", "G2"], ["G3", "G1", "G0", "G2"]]

    captured = []

    class FakeRes:
        tf_names = tfs
        gene_names = list(adata.var_names)
        selected = np.zeros((2, 4), dtype=bool)

        def to_anndata(self, target, key="nomos"):
            target.uns[key] = {"selected": self.selected}

    def fake_fit(target, **kwargs):
        captured.append(np.asarray(kwargs["prior"], dtype=np.float64))
        return FakeRes()

    fake_mod = SimpleNamespace(fit=fake_fit)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        pb.grn(adata.copy(), tf_names=tfs, prior=prior_canonical)
        out_perm = pb.grn(adata.copy(), tf_names=tfs, prior=prior_permuted)

        assert np.allclose(captured[0], prior_canonical.to_numpy())
        assert np.allclose(captured[1], prior_canonical.to_numpy())
        assert schema.get_history(out_perm)[-1]["inputs"]["prior_aligned_by_name"] is True

        # Missing gene raises clear ValueError
        with pytest.raises(ValueError, match="missing 1 gene"):
            pb.grn(adata.copy(), tf_names=tfs, prior=prior_canonical.iloc[:, :3])

        # Extra TF raises clear ValueError
        extra_tf = pd.concat([prior_canonical, pd.DataFrame([[0, 0, 0, 0]], index=["EXTRA_TF"], columns=prior_canonical.columns)])
        with pytest.raises(ValueError, match="extra TF"):
            pb.grn(adata.copy(), tf_names=tfs, prior=extra_tf)

        # Duplicate index raises clear ValueError
        dup_tf = pd.concat([prior_canonical.iloc[[0]], prior_canonical.iloc[[0]]])
        with pytest.raises(ValueError, match="duplicate TF"):
            pb.grn(adata.copy(), tf_names=tfs, prior=dup_tf)

        # Transposed DataFrame gives helpful transpose hint
        with pytest.raises(ValueError, match="transposed"):
            pb.grn(adata.copy(), tf_names=tfs, prior=prior_canonical.T)


def test_grn_rheon_direction_uncertainty_propagation():
    adata = _make_toy_adata(n_obs=12, n_vars=4)
    adata.obs["panbiota_pseudotime"] = np.linspace(0.0, 1.0, adata.n_obs, dtype=np.float32)

    seen_pt = []

    class FakeRes:
        tf_names = ["G0"]
        gene_names = list(adata.var_names)
        selected = np.zeros((1, 4), dtype=bool)

        def to_anndata(self, target, key="nomos"):
            target.uns[key] = {"selected": self.selected}

    def fake_fit(target, **kwargs):
        seen_pt.append(kwargs["pseudotime"])
        return FakeRes()

    fake_mod = SimpleNamespace(fit=fake_fit)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        # 1. H5AD-sanitized dict components with orientation_identifiable=False -> auto-pseudotime skipped with warning
        ad_unorient = adata.copy()
        ad_unorient.uns["rheon"] = {
            "summary": {
                "abstained": False,
                "components": {"item_0": {"cid": 0, "regime": "acyclic", "is_static": False, "orientation_identifiable": False}},
            }
        }
        # Default use_pseudotime=False keeps pseudotime=None without wiring unoriented Rheon
        pb.grn(ad_unorient.copy(), tf_names=["G0"])
        assert seen_pt[-1] is None

        # Opt-in use_pseudotime=True still enforces Rheon uncertainty guard with warning
        with pytest.warns(UserWarning, match="rheon_orientation_unidentifiable"):
            pb.grn(ad_unorient, tf_names=["G0"], use_pseudotime=True)
        assert seen_pt[-1] is None
        assert schema.get_history(ad_unorient)[-1]["inputs"]["pseudotime_skipped_reason"] == "rheon_orientation_unidentifiable"

        # 2. Abstained Rheon with opt-in use_pseudotime=True -> auto-pseudotime skipped with warning
        ad_abs = adata.copy()
        ad_abs.uns["rheon"] = {"summary": {"abstained": True, "components": []}}
        with pytest.warns(UserWarning, match="rheon_abstained"):
            pb.grn(ad_abs, tf_names=["G0"], use_pseudotime=True)
        assert seen_pt[-1] is None

        # 3. Explicit opt-in still warns but honors caller's explicit pseudotime
        with pytest.warns(UserWarning, match="rheon_orientation_unidentifiable"):
            pb.grn(ad_unorient.copy(), tf_names=["G0"], pseudotime="panbiota_pseudotime")
        assert seen_pt[-1] == "panbiota_pseudotime"

        # 4. Valid identifiable Rheon trajectory -> auto-consumes cleanly with no warning
        ad_ok = adata.copy()
        ad_ok.uns["rheon"] = {
            "summary": {
                "abstained": False,
                "components": [{"cid": 0, "regime": "acyclic", "is_static": False, "orientation_identifiable": True}],
            }
        }
        pb.grn(ad_ok, tf_names=["G0"], use_pseudotime=True)
        assert seen_pt[-1] == "panbiota_pseudotime"


def test_grn_numpy_integer_tf_indices_with_dataframe_and_array_priors():
    adata = _make_toy_adata(n_obs=12, n_vars=4)
    tf_arr = np.array([2, 0], dtype=np.int64)  # resolves to ["G2", "G0"]
    prior_canonical = pd.DataFrame(
        [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        index=["G2", "G0"],
        columns=["G0", "G1", "G2", "G3"],
    )
    prior_permuted = prior_canonical.loc[["G0", "G2"], ["G3", "G1", "G0", "G2"]]
    captured = []

    class FakeRes:
        tf_names = ["G2", "G0"]
        gene_names = list(adata.var_names)
        selected = np.zeros((2, 4), dtype=bool)

        def to_anndata(self, target, key="nomos"):
            target.uns[key] = {"selected": self.selected}

    def fake_fit(target, **kwargs):
        captured.append(np.asarray(kwargs["prior"], dtype=np.float64))
        return FakeRes()

    fake_mod = SimpleNamespace(fit=fake_fit)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        # DataFrame prior with np.ndarray integer tf_names
        pb.grn(adata.copy(), tf_names=tf_arr, prior=prior_permuted)
        assert np.allclose(captured[-1], prior_canonical.to_numpy())
        # Raw numpy array prior with np.ndarray integer tf_names passes straight through
        raw = prior_canonical.to_numpy()
        pb.grn(adata.copy(), tf_names=tf_arr, prior=raw)
        assert np.allclose(captured[-1], raw)


def test_de_defaults_to_within_donor_pca_and_records_status(tmp_path: Path):
    adata = _make_toy_adata(n_obs=24, n_vars=6)
    adata.obsm["X_panbiota"] = np.ones((adata.n_obs, 4), dtype=np.float32)
    seen = []

    def make_fake_de(d0_val: float, se_val: float, basis_used: str):
        def _fake_de(target, **kwargs):
            seen.append(kwargs)
            tbl = pd.DataFrame({
                "gene": list(target.var_names),
                "log2fc": np.zeros(target.n_vars),
                "se": np.full(target.n_vars, se_val),
                "pval": np.full(target.n_vars, 0.001 if np.isfinite(se_val) else 1.0),
                "padj": np.full(target.n_vars, 0.01 if np.isfinite(se_val) else 1.0),
            })
            return SimpleNamespace(
                table=tbl,
                diagnostics={
                    "mode": "continuous_manifold" if np.isfinite(d0_val) else "continuous_manifold_global_fallback",
                    "basis_used": basis_used,
                    "d0_global": d0_val,
                    "n_strata_identifiable": 3 if np.isfinite(d0_val) else 0,
                    "reference_measure_mode": "shared_support",
                },
            )
        return _fake_de

    # 1. Default basis="auto" uses Isocline's condition-orthogonal within_donor_pca
    fake_mod_ok = SimpleNamespace(de=make_fake_de(5.0, 0.2, "within_donor_pca"))
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod_ok, pb.TOOLS_BY_KEY["de"], "0.1.0")):
        out = pb.de(adata, condition="condition", donor="donor", copy=True)
    assert seen[-1]["basis"] == "within_donor_pca"
    h = schema.get_history(out)[-1]
    assert h["inputs"]["basis"] == "within_donor_pca"
    assert h["meta"]["inference_status"] == "completed"
    assert h["meta"]["n_sig_fdr05"] == 6

    # 2. Explicit basis="X_panbiota" is honored
    fake_mod_xpb = SimpleNamespace(de=make_fake_de(5.0, 0.2, "obsm:X_panbiota"))
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod_xpb, pb.TOOLS_BY_KEY["de"], "0.1.0")):
        out_xpb = pb.de(adata, condition="condition", donor="donor", basis="X_panbiota", copy=True)
    assert seen[-1]["basis"] == "X_panbiota"
    assert schema.get_history(out_xpb)[-1]["inputs"]["basis"] == "obsm:X_panbiota"

    # 3. Unestimable dispersion (d0_global=nan, se=nan) records inference_status="unavailable" & n_sig_fdr05=None
    fake_mod_unavail = SimpleNamespace(de=make_fake_de(float("nan"), float("nan"), "within_donor_pca"))
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod_unavail, pb.TOOLS_BY_KEY["de"], "0.1.0")):
        out_u = pb.de(adata, condition="condition", donor="donor", copy=True)
    hu = schema.get_history(out_u)[-1]
    assert hu["meta"]["inference_status"] == "unavailable"
    assert hu["meta"]["n_sig_fdr05"] is None

    # Survives .h5ad round-trip cleanly with None preserved
    p_h5 = tmp_path / "de_unavail.h5ad"
    schema.write_h5ad(out_u, p_h5)
    reloaded = ad.read_h5ad(p_h5)
    hu_r = schema.get_history(reloaded)[-1]
    assert hu_r["meta"]["inference_status"] == "unavailable"
    assert hu_r["meta"]["n_sig_fdr05"] is None


def test_grn_inference_status_disabled_unavailable_completed_and_provenance(tmp_path: Path):
    adata = _make_toy_adata(n_obs=24, n_vars=4)

    def make_fake_grn(selected_val):
        class FakeRes:
            tf_names = ["G0"]
            gene_names = list(adata.var_names)
            selected = selected_val

            def to_anndata(self, target, key="nomos"):
                target.uns[key] = {"selected": np.zeros((1, 4), dtype=bool) if selected_val is None else selected_val}

        return SimpleNamespace(fit=lambda target, **kw: FakeRes())

    # 1. compute_fdr=False -> disabled, n_selected_edges=None
    with mock.patch("panbiota.sc.load_backend", return_value=(make_fake_grn(None), pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        ad_dis = pb.grn(adata, tf_names=["G0"], split_key="donor", compute_fdr=False, fdr_alpha=0.1, copy=True)
    hd = schema.get_history(ad_dis)[-1]
    assert hd["inputs"]["split_key"] == "donor"
    assert hd["inputs"]["compute_fdr"] is False
    assert hd["inputs"]["fdr_alpha"] == 0.1
    assert hd["meta"]["inference_status"] == "disabled"
    assert hd["meta"]["n_selected_edges"] is None

    # 2. compute_fdr=True but selected=None -> unavailable, n_selected_edges=None
    with mock.patch("panbiota.sc.load_backend", return_value=(make_fake_grn(None), pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        ad_un = pb.grn(adata, tf_names=["G0"], split_key="donor", compute_fdr=True, copy=True)
    hu = schema.get_history(ad_un)[-1]
    assert hu["meta"]["inference_status"] == "unavailable"
    assert hu["meta"]["n_selected_edges"] is None

    # 3. compute_fdr=True with selected array -> completed, integer count (even when 0)
    with mock.patch("panbiota.sc.load_backend", return_value=(make_fake_grn(np.zeros((1, 4), dtype=bool)), pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        ad_ok = pb.grn(adata, tf_names=["G0"], split_key="donor", compute_fdr=True, copy=True)
    hok = schema.get_history(ad_ok)[-1]
    assert hok["meta"]["inference_status"] == "completed"
    assert hok["meta"]["n_selected_edges"] == 0

    # Round-trip None cleanly through write_h5ad
    p_h5 = tmp_path / "grn_disabled.h5ad"
    schema.write_h5ad(ad_dis, p_h5)
    reloaded = ad.read_h5ad(p_h5)
    assert schema.get_history(reloaded)[-1]["meta"]["n_selected_edges"] is None


def test_run_scrna_forwards_donor_split_key_de_basis_and_warns_batch_omitted():
    adata = _make_toy_adata(n_obs=24, n_vars=6)
    seen: dict[str, dict] = {}

    def fake_pp(target, **kw):
        target.obsm["X_panbiota"] = np.ones((target.n_obs, 4), dtype=np.float32)
        schema.record_step(target, step="pp", package="meniscus-sc", version="0.5.0", inputs=kw, outputs=[], elapsed_s=0.0)
        return target

    def fake_embed(target, **kw):
        target.obsm["X_meridian"] = np.zeros((target.n_obs, 2), dtype=np.float32)
        schema.record_step(target, step="embed", package="meridian-embed", version="0.6.0", inputs=kw, outputs=[], elapsed_s=0.0)
        return target

    def fake_cluster(target, **kw):
        target.obs["panbiota_cluster"] = pd.Categorical(["0"] * target.n_obs)
        schema.record_step(target, step="cluster", package="fissure-cluster", version="0.4.1", inputs=kw, outputs=[], elapsed_s=0.0)
        return target

    def fake_da(target, **kw):
        seen["da"] = kw
        design_str = kw["design"] or f"~ {kw['condition']}"
        schema.record_step(target, step="da", package="fulcrum-sc", version="0.5.0", inputs={"design": design_str}, outputs=[], elapsed_s=0.0)
        return target

    def fake_de(target, **kw):
        seen["de"] = kw
        formula_str = kw["formula"] or f"~ {kw['condition']}"
        schema.record_step(target, step="de", package="isocline", version="0.1.0", inputs={"formula": formula_str, "basis": kw["basis"]}, outputs=[], elapsed_s=0.0)
        return target

    def fake_grn(target, **kw):
        seen["grn"] = kw
        schema.record_step(target, step="grn", package="nomos-grn", version="1.4.0", inputs={"split_key": kw.get("split_key")}, outputs=[], elapsed_s=0.0)
        return target

    with mock.patch("panbiota.pipelines._sc.pp", side_effect=fake_pp), \
         mock.patch("panbiota.pipelines._sc.embed", side_effect=fake_embed), \
         mock.patch("panbiota.pipelines._sc.cluster", side_effect=fake_cluster), \
         mock.patch("panbiota.pipelines._sc.da", side_effect=fake_da), \
         mock.patch("panbiota.pipelines._sc.de", side_effect=fake_de), \
         mock.patch("panbiota.pipelines._sc.grn", side_effect=fake_grn):
        # 1. batch_key without batch in formula warns and logs batch_key_in_design=False; donor forwards to grn split_key; de_basis forwards to de
        with pytest.warns(UserWarning, match="not automatically added to the DA/DE design formula"):
            out = pb.run_scrna(
                adata,
                batch_key="batch",
                condition="condition",
                donor="donor",
                de_basis="X_panbiota",
                tfs=["G0"],
                run_traj=False,
                copy=True,
            )
        assert seen["de"]["basis"] == "X_panbiota"
        assert seen["grn"]["split_key"] == "donor"
        hist_by_step = {h["step"]: h for h in schema.get_history(out)}
        assert hist_by_step["da"]["inputs"]["batch_key"] == "batch"
        assert hist_by_step["da"]["inputs"]["batch_key_in_design"] is False
        assert hist_by_step["de"]["inputs"]["batch_key"] == "batch"
        assert hist_by_step["de"]["inputs"]["batch_key_in_design"] is False

        # 2. Explicit formula including batch_key produces NO batch omission warning and logs batch_key_in_design=True
        import warnings
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            out2 = pb.run_scrna(
                adata,
                batch_key="batch",
                donor="donor",
                formula="~ condition + batch",
                contrast="condition",
                tfs=["G0"],
                run_traj=False,
                copy=True,
            )
        batch_warns = [w for w in rec if "not automatically added" in str(w.message)]
        assert len(batch_warns) == 0
        hist2 = {h["step"]: h for h in schema.get_history(out2)}
        assert hist2["da"]["inputs"]["batch_key_in_design"] is True
        assert hist2["de"]["inputs"]["batch_key_in_design"] is True

        # 3. Single-donor dataset does not forward degenerate 1-level split_key to grn
        ad_one = adata.copy()
        ad_one.obs["donor"] = "only_one"
        pb.run_scrna(ad_one, donor="donor", tfs=["G0"], run_traj=False, run_da=False, run_de=False, run_grn=True)
        assert seen["grn"]["split_key"] is None


def test_run_scrna_nan_donor_warns_and_batch_equal_donor_no_rank_deficient_advice():
    adata = _make_toy_adata(n_obs=24, n_vars=6)
    seen: dict[str, dict] = {}

    def fake_pp(target, **kw):
        target.obsm["X_panbiota"] = np.ones((target.n_obs, 4), dtype=np.float32)
        schema.record_step(target, step="pp", package="meniscus-sc", version="0.5.0", inputs=kw, outputs=[], elapsed_s=0.0)
        return target

    def fake_embed(target, **kw):
        target.obsm["X_meridian"] = np.zeros((target.n_obs, 2), dtype=np.float32)
        schema.record_step(target, step="embed", package="meridian-embed", version="0.6.0", inputs=kw, outputs=[], elapsed_s=0.0)
        return target

    def fake_cluster(target, **kw):
        target.obs["panbiota_cluster"] = pd.Categorical(["0"] * target.n_obs)
        schema.record_step(target, step="cluster", package="fissure-cluster", version="0.4.1", inputs=kw, outputs=[], elapsed_s=0.0)
        return target

    def fake_da(target, **kw):
        schema.record_step(
            target, step="da", package="fulcrum-sc", version="0.5.0",
            inputs={"design": "~ condition", "sample_key": kw["donor"]}, outputs=[], elapsed_s=0.0,
        )
        return target

    def fake_grn(target, **kw):
        seen["grn"] = kw
        schema.record_step(target, step="grn", package="nomos-grn", version="1.4.0", inputs={"split_key": kw.get("split_key")}, outputs=[], elapsed_s=0.0)
        return target

    with mock.patch("panbiota.pipelines._sc.pp", side_effect=fake_pp), \
         mock.patch("panbiota.pipelines._sc.embed", side_effect=fake_embed), \
         mock.patch("panbiota.pipelines._sc.cluster", side_effect=fake_cluster), \
         mock.patch("panbiota.pipelines._sc.da", side_effect=fake_da), \
         mock.patch("panbiota.pipelines._sc.grn", side_effect=fake_grn):
        # F2: missing (NaN) donor values warn and do NOT forward split_key into Nomos
        ad_nan = adata.copy()
        ad_nan.obs.loc[ad_nan.obs.index[0], "donor"] = np.nan
        with pytest.warns(UserWarning, match="contains missing"):
            pb.run_scrna(ad_nan, donor="donor", tfs=["G0"], run_traj=False, run_da=False, run_de=False, run_grn=True)
        assert seen["grn"]["split_key"] is None

        # F3: batch_key == donor (unpaired replicate key) must NOT advise adding donor to ~ condition (rank-deficient)
        import warnings
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            out = pb.run_scrna(adata, batch_key="donor", condition="condition", donor="donor", run_traj=False, run_de=False, copy=True)
        assert not any("not automatically added" in str(w.message) for w in rec)
        h_da = [h for h in schema.get_history(out) if h["step"] == "da"][0]
        assert h_da["inputs"]["batch_key"] == "donor"
        assert h_da["inputs"]["batch_key_in_design"] is False


def test_grn_forwards_batch_and_donor_keys_and_skips_nan_covariates():
    adata = _make_toy_adata(n_obs=24, n_vars=6)
    adata.obs["batch"] = ["B0"] * 12 + ["B1"] * 12
    seen = []

    def fake_fit(
        target,
        *,
        tf_names=None,
        layer=None,
        pseudotime=None,
        prior=None,
        split_key=None,
        batch_key=None,
        donor_key=None,
        compute_fdr=True,
        fdr_alpha=0.05,
        device="auto",
        seed=42,
    ):
        seen.append({"batch_key": batch_key, "donor_key": donor_key, "split_key": split_key})

        class _R:
            tf_names = ["G0", "G1"]
            gene_names = list(target.var_names)
            selected = np.zeros((2, target.n_vars), dtype=bool)

            def to_anndata(self, a, key="nomos"):
                a.uns[key] = {"n_edges": 0}

        return _R()

    fake_mod = SimpleNamespace(fit=fake_fit)
    with mock.patch(
        "panbiota.sc.load_backend",
        return_value=(fake_mod, pb.TOOLS_BY_KEY["grn"], "2.1.2"),
    ):
        pb.grn(adata, tf_names=["G0", "G1"], batch_key="batch", donor_key="donor", split_key="donor")
        assert seen[-1] == {"batch_key": "batch", "donor_key": "donor", "split_key": "donor"}

        adata_nan = adata.copy()
        adata_nan.obs.loc[adata_nan.obs.index[0], "batch"] = np.nan
        with pytest.warns(UserWarning, match="missing \\(NaN/None\\)"):
            pb.grn(adata_nan, tf_names=["G0", "G1"], batch_key="batch", donor_key="donor")
        assert seen[-1]["batch_key"] is None
        assert seen[-1]["donor_key"] == "donor"


def test_run_scrna_propagates_meniscus_k_raw_zero_abstention():
    adata = _make_toy_adata(n_obs=24, n_vars=6)
    called = []

    def fake_pp(target, **kwargs):
        called.append("pp")
        target.obsm["X_panbiota"] = np.zeros((target.n_obs, 2), dtype=np.float32)
        target.uns["meniscus"] = {"K_raw": 0, "K_star": 2}
        return target

    def fake_de(target, **kwargs):
        called.append("de")
        target.uns[schema.DE_UNS_KEY] = pd.DataFrame({"gene": list(target.var_names), "padj": [1.0] * target.n_vars})
        return target

    def fail_called(name):
        def _fn(*args, **kwargs):
            raise AssertionError(f"{name} must not run when Meniscus K_raw == 0")
        return _fn

    with (
        mock.patch("panbiota.pipelines._sc.pp", side_effect=fake_pp),
        mock.patch("panbiota.pipelines._sc.embed", side_effect=fail_called("embed")),
        mock.patch("panbiota.pipelines._sc.cluster", side_effect=fail_called("cluster")),
        mock.patch("panbiota.pipelines._sc.traj", side_effect=fail_called("traj")),
        mock.patch("panbiota.pipelines._sc.da", side_effect=fail_called("da")),
        mock.patch("panbiota.pipelines._sc.de", side_effect=fake_de),
    ):
        with pytest.warns(UserWarning, match="meniscus_k_raw_zero"):
            out = pb.run_scrna(adata, condition="cond", donor="donor", copy=True)

    assert called == ["pp", "de"]
    assert int(out.obs[schema.CLUSTER_KEY].nunique()) == 1
    assert out.uns[schema.PROVENANCE_KEY]["null_abstention"] is True
    assert out.uns[schema.PROVENANCE_KEY]["null_abstention_reason"] == "meniscus_k_raw_zero"


def test_run_scrna_handles_meniscus_080_zero_column_latent_end_to_end(tmp_path: Path):
    """Meniscus 0.8.0 returns (N, 0) X_meniscus and has_latent_structure=False on structureless nulls."""
    adata = _make_toy_adata(n_obs=24, n_vars=6)
    called = []

    def fake_pp(target, **kwargs):
        called.append("pp")
        target.layers["counts"] = target.X.copy()
        target.obsm["X_panbiota"] = np.empty((target.n_obs, 0), dtype=np.float32)
        target.uns["meniscus"] = {"K_raw": 0, "K_star": 0, "has_latent_structure": False}
        return target

    def fake_de(target, **kwargs):
        called.append("de")
        target.uns[schema.DE_UNS_KEY] = pd.DataFrame({"gene": list(target.var_names), "padj": [1.0] * target.n_vars})
        return target

    def fake_grn(target, **kwargs):
        called.append("grn")
        target.uns["nomos"] = {"n_edges": 0}
        return target

    def fail_called(name):
        def _fn(*args, **kwargs):
            raise AssertionError(f"{name} must not run on Meniscus 0.8.0 0-column latent")
        return _fn

    with (
        mock.patch("panbiota.pipelines._sc.pp", side_effect=fake_pp),
        mock.patch("panbiota.pipelines._sc.embed", side_effect=fail_called("embed")),
        mock.patch("panbiota.pipelines._sc.cluster", side_effect=fail_called("cluster")),
        mock.patch("panbiota.pipelines._sc.traj", side_effect=fail_called("traj")),
        mock.patch("panbiota.pipelines._sc.da", side_effect=fail_called("da")),
        mock.patch("panbiota.pipelines._sc.de", side_effect=fake_de),
        mock.patch("panbiota.pipelines._sc.grn", side_effect=fake_grn),
    ):
        with pytest.warns(UserWarning, match="meniscus_no_latent_structure"):
            out = pb.run_scrna(adata, condition="cond", donor="donor", tfs=["G0", "G1"], run_grn=True, copy=True)

    assert called == ["pp", "de", "grn"]
    assert out.obsm[schema.LATENT_KEY].shape == (24, 0)
    assert int(out.obs[schema.CLUSTER_KEY].nunique()) == 1
    assert out.uns[schema.PROVENANCE_KEY]["null_abstention"] is True
    assert out.uns[schema.PROVENANCE_KEY]["null_abstention_reason"] == "meniscus_no_latent_structure"
    h5_p = tmp_path / "meniscus080_null.h5ad"
    schema.write_h5ad(out, h5_p)
    reloaded = ad.read_h5ad(h5_p)
    assert reloaded.obsm[schema.LATENT_KEY].shape == (24, 0)


def test_segment_and_run_spatial_transcripts_handoff_contract(tmp_path: Path):
    tx_file = tmp_path / "tx.parquet"
    tx_file.write_bytes(b"FAKE")

    class _FakeSegRes:
        n_cells = 8
        n_transcripts = 40
        assigned_fraction = 0.9

        def to_anndata(self, x, y, gene_id, z=None, gene_names=None, weights=None):
            a = ad.AnnData(
                np.ones((8, 4), dtype=np.int32),
                obs=pd.DataFrame(index=[f"c{i}" for i in range(8)]),
                var=pd.DataFrame(index=list(gene_names)),
            )
            a.obsm["spatial"] = np.column_stack([np.arange(8), np.arange(8)]).astype(np.float64)
            return a

    fake_septum = SimpleNamespace(
        load_transcripts=lambda p, **kw: {
            "x": np.zeros(40),
            "y": np.zeros(40),
            "gene_id": np.zeros(40, dtype=np.int32),
            "gene_names": ["G0", "G1", "G2", "G3"],
            "prior_cell_id": np.ones(40, dtype=np.int64),
        },
        segment=lambda *a, **kw: _FakeSegRes(),
    )
    called_spatial = []

    def fake_spatial(target, **kw):
        called_spatial.append(target.shape)
        target.obs[schema.SPATIAL_DOMAIN_KEY] = pd.Categorical(["0"] * target.n_obs)
        return target

    with (
        mock.patch("panbiota.sc.load_backend", return_value=(fake_septum, pb.TOOLS_BY_KEY["segment"], "0.3.1")),
        mock.patch("panbiota.pipelines._sc.spatial", side_effect=fake_spatial),
    ):
        out = pb.run_spatial(transcripts_path=tx_file, run_embed=False)
    assert called_spatial == [(8, 4)]
    assert schema.COUNTS_LAYER in out.layers
    hist = schema.get_history(out)
    assert hist[0]["step"] == "segment" and hist[0]["package"] == "septum"


def test_read_fasta_dict_supports_gzip_fifo_filtering_and_rejects_empty_header(tmp_path: Path):
    import gzip
    import os
    import threading
    from panbiota.pipelines import _read_fasta_dict

    payload = b">p1 desc\nMAAA\nAA\n>p2\nMCCC\n>p3\nMDDD\n"
    gz_path = tmp_path / "db.faa.gz"
    gz_path.write_bytes(gzip.compress(payload))
    assert _read_fasta_dict(gz_path) == {"p1": "MAAAAA", "p2": "MCCC", "p3": "MDDD"}
    assert _read_fasta_dict(gz_path, keep_ids={"p2"}) == {"p2": "MCCC"}

    bad_path = tmp_path / "empty_hdr.faa"
    bad_path.write_text(">   \nMAAA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty FASTA header"):
        _read_fasta_dict(bad_path)

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "stream.faa.gz"
        os.mkfifo(fifo)
        gz_bytes = gzip.compress(payload)
        t = threading.Thread(target=lambda: fifo.write_bytes(gz_bytes), daemon=True)
        t.start()
        try:
            assert _read_fasta_dict(fifo, keep_ids={"p1", "p3"}) == {"p1": "MAAAAA", "p3": "MDDD"}
        finally:
            t.join(timeout=5)


def test_genomics_tree_pipelines_handle_gzipped_protein_db_and_skip_unmatched_db(tmp_path: Path):
    import gzip

    db_gz = tmp_path / "swissprot.faa.gz"
    db_gz.write_bytes(gzip.compress(b">h0\nMAAAA\n>h1\nMAAAC\n>h2\nMAAAD\n>unused\nMZZZZ\n"))
    hits = [
        "tx0\th0\t95.0\t5\t0\t0\t1\t5\t1\t5\t1e-12\t60\n",
        "tx0\th1\t90.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t55\n",
        "tx0\th2\t85.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t50\n",
    ]
    captured: list[list[tuple[str, str]]] = []
    fake_msa = SimpleNamespace(to_fasta=lambda p: Path(p).write_text(">x\nM\n", encoding="utf-8"))
    fake_tree = SimpleNamespace(newick="(h0,h1,h2);")

    def fake_align_and_tree(records, **kwargs):
        captured.append(list(records))
        return fake_msa, fake_tree

    with mock.patch("panbiota.pipelines._genomics.assemble_transcriptome", return_value="ok"),          mock.patch("panbiota.pipelines._genomics.search", return_value=hits),          mock.patch("panbiota.pipelines._genomics.align_and_tree", side_effect=fake_align_and_tree):
        res = pb.run_genomics("rna_to_tree", inputs="reads.fq.gz", protein_db=db_gz, out_dir=tmp_path / "r2t")
    assert res["selected_sequences"] == 3
    assert captured[-1] == [("h0", "MAAAA"), ("h1", "MAAAC"), ("h2", "MAAAD")]

    with mock.patch("panbiota.pipelines._genomics.annotate", return_value="ok"),          mock.patch("panbiota.pipelines._genomics.search", return_value=[]),          mock.patch("panbiota.pipelines._read_fasta_dict", side_effect=AssertionError("should not read DB on 0 hits")):
        res0 = pb.run_genomics("genome_to_tree", genome_fasta=tmp_path / "g.fa", protein_db=db_gz, out_dir=tmp_path / "g2t")
    assert res0["selected_sequences"] == 0 and res0["tree"] is None


@pytest.mark.parametrize("chunk_size, expected", [(None, 8192), (16, 16)])
def test_index_proteins_matches_parallax_index_signature(tmp_path: Path, chunk_size, expected):
    calls = []

    # Signature of `parallax.index` since parallax-align 0.8.0.
    def fake_index(
        target_fasta, out_dir, model_dir=None, device="auto", models=None,
        block_aa_limit=None, encode_chunk=8192, resume=False, quiet=False,
    ):
        calls.append((target_fasta, out_dir, model_dir, device, models, encode_chunk))
        return "index"

    fake_mod = SimpleNamespace(index=fake_index)
    kwargs = {} if chunk_size is None else {"chunk_size": chunk_size}
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["search"], "0.10.2")):
        out = pb.index_proteins("db.faa", tmp_path, models="m", model_dir="md", device="cpu", **kwargs)

    assert out == "index"
    assert calls == [("db.faa", tmp_path, "md", "cpu", "m", expected)]


def test_index_proteins_binds_to_installed_parallax(tmp_path: Path):
    """Check the call against the installed `parallax.index` signature without loading model weights."""
    pytest.importorskip("parallax")
    with mock.patch("parallax.index", autospec=True, return_value="index") as index:
        assert pb.index_proteins("db.faa", tmp_path) == "index"
        assert "encode_chunk" not in index.call_args.kwargs
        assert pb.index_proteins("db.faa", tmp_path, chunk_size=16) == "index"
        assert index.call_args.kwargs["encode_chunk"] == 16


@pytest.mark.parametrize("mode", ["tblastn", "tblastx"])
def test_translated_subject_search_matches_parallax_signature(mode):
    # Shared part of the `parallax.tblastn` and `parallax.tblastx` signatures since parallax-align 0.8.0.
    def fake(
        query, subject, out_tsv=None, model_dir=None, device="auto", models=None, evalue=10.0,
        max_target_seqs=500, genetic_code=1, outfmt=None, quiet=False, return_stats=False,
    ):
        return locals()

    settings = dict(
        out_tsv="o.tsv", model_dir="weights", device="cpu", models="m", evalue=1.0, max_target_seqs=3, return_stats=True
    )
    fake_mod = SimpleNamespace(**{mode: fake})
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["search"], "0.10.2")):
        got = pb.search("q", "s", mode=mode, **settings)
        assert {k: got[k] for k in ("query", "subject", *settings)} == {"query": "q", "subject": "s", **settings}
        with pytest.raises(TypeError, match="use_joint_channel"):
            pb.search("q", "s", mode=mode, use_joint_channel=False)


@pytest.mark.parametrize("mode", ["blastx", "blastp", "tblastn", "tblastx"])
def test_search_binds_to_installed_parallax(mode):
    """Check the call against the installed PARALLAX signature without loading model weights."""
    pytest.importorskip("parallax")
    with mock.patch(f"parallax.{mode}", autospec=True, return_value=[]):
        assert pb.search("q.fa", "target", mode=mode) == []
