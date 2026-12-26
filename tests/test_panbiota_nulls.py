"""End-to-end 5-class null and invariance test suite for PANBIOTA workflows.

Covers the five mandatory null/invariance classes across PANBIOTA's integrated pipelines:
  Class 1: Depth-preserving count nulls (and between-group depth shifts)
  Class 2: Input-order (row/column) permutation invariance
  Class 3: Multi-seed stability across >= 5 seeds
  Class 4: Role-swap symmetry on null pairs tested in both orders
  Class 5: Structureless inputs at >= 3 constant-density sizes per workflow

Also covers schema drift: nullable dtypes, duplicate names, and read strand/mate order.
"""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import schema


def _has(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _make_homogeneous_scrna_null(n_cells: int, n_genes: int = 80, seed: int = 0) -> ad.AnnData:
    """Structureless IID Poisson count matrix with random donor/condition labels."""
    rng = np.random.default_rng(seed)
    n_donors = 6
    donors = [f"D{i % n_donors}" for i in range(n_cells)]
    conds = ["ctrl" if (i % n_donors) < 3 else "stim" for i in range(n_cells)]
    X = sp.csr_matrix(rng.poisson(3.0, size=(n_cells, n_genes)).astype(np.float32))
    return ad.AnnData(
        X=X,
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )


def _make_homogeneous_spatial_null(n_side: int, n_genes: int = 60, seed: int = 0) -> ad.AnnData:
    """Structureless uniform-grid IID Poisson spatial matrix."""
    rng = np.random.default_rng(seed)
    n_spots = n_side * n_side
    coords = np.indices((n_side, n_side)).reshape(2, n_spots).T.astype(np.float64)
    X = sp.csr_matrix(rng.poisson(4.0, size=(n_spots, n_genes)).astype(np.float32))
    a = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"s{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    a.obsm["spatial"] = coords
    return a


def _make_homogeneous_atac_null(n_cells: int, n_tiles: int = 160, seed: int = 0) -> ad.AnnData:
    """Structureless IID Poisson scATAC tile matrix."""
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix(rng.poisson(0.25, size=(n_cells, n_tiles)).astype(np.float32))
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * n_tiles,
            "start": [i * 500 for i in range(n_tiles)],
            "width": [500] * n_tiles,
        },
        index=[f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(n_tiles)],
    )
    return ad.AnnData(X=X, obs=pd.DataFrame(index=[f"a{i}" for i in range(n_cells)]), var=var)


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline", "nomos"),
    reason="Full scRNA backends not installed",
)
def test_null_class1_depth_preserving_poisson_scrna():
    """Class 1: Depth-preserving Poisson redraw (wide realistic library sizes) yields zero false discoveries."""
    rng = np.random.default_rng(101)
    n_cells, n_genes = 300, 100
    totals = rng.lognormal(mean=np.log(600.0), sigma=0.55, size=n_cells)
    shares = rng.gamma(shape=1.5, scale=1.0, size=n_genes)
    shares /= shares.sum()
    X = sp.csr_matrix(rng.poisson(totals[:, None] * shares[None, :]).astype(np.float32))
    donors = [f"D{i % 6}" for i in range(n_cells)]
    conds = ["ctrl" if (i % 6) < 3 else "stim" for i in range(n_cells)]
    a = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    out = pb.run_scrna(
        a,
        condition="condition",
        donor="donor",
        tfs=[f"G{j}" for j in range(6)],
        run_grn=True,
        device="cpu",
        seed=0,
    )
    assert int(out.obs[schema.CLUSTER_KEY].nunique()) == 1
    assert out.uns[schema.PROVENANCE_KEY].get("null_abstention") is True or int(out.obs[schema.DA_SIG_KEY].sum()) == 0
    assert int((out.uns[schema.DE_UNS_KEY]["padj"] < 0.05).sum()) == 0
    hist_by_step = {h["step"]: h for h in schema.get_history(out)}
    grn_edges = hist_by_step["grn"]["meta"]["n_selected_edges"]
    assert grn_edges is None or int(grn_edges) == 0


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "fulcrum", "isocline"),
    reason="scRNA backends not installed",
)
@pytest.mark.parametrize("axis", ["cells", "genes"])
def test_null_class2_order_invariance_scrna(axis):
    """Class 2: Shuffling cells or genes produces consistent end-to-end DA/DE/cluster results."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(42)
    n_cells, n_genes = 240, 60
    base = rng.gamma(1.6, 1.0, size=(2, n_genes))
    base[0, :15] += 8.0
    base[1, 15:30] += 8.0
    rows, donors, conds = [], [], []
    for d in range(6):
        cond = "ctrl" if d < 3 else "stim"
        probs = [0.7, 0.3] if cond == "ctrl" else [0.3, 0.7]
        for ct in rng.choice(2, size=40, p=probs):
            rt = base[ct].copy()
            if cond == "stim":
                rt[40:48] *= 2.5
            rows.append(rng.poisson(rt))
            donors.append(f"D{d}")
            conds.append(cond)
    a = ad.AnnData(
        X=sp.csr_matrix(np.asarray(rows, dtype=np.float32)),
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    perm = np.random.default_rng(7).permutation(n_cells if axis == "cells" else n_genes)
    a_shuf = a[perm].copy() if axis == "cells" else a[:, perm].copy()

    o1 = pb.run_scrna(a, condition="condition", donor="donor", run_traj=False, device="cpu", seed=0, copy=True)
    o2 = pb.run_scrna(a_shuf, condition="condition", donor="donor", run_traj=False, device="cpu", seed=0, copy=True)

    c1 = o1.obs[schema.CLUSTER_KEY].astype(str)
    c2 = o2.obs[schema.CLUSTER_KEY].reindex(o1.obs_names).astype(str)
    assert adjusted_rand_score(c1, c2) >= 0.95

    de1 = set(o1.uns[schema.DE_UNS_KEY].loc[o1.uns[schema.DE_UNS_KEY]["padj"] < 0.05, "gene"])
    de2 = set(o2.uns[schema.DE_UNS_KEY].loc[o2.uns[schema.DE_UNS_KEY]["padj"] < 0.05, "gene"])
    assert len(de1 ^ de2) <= 2

    status1, status2 = (
        {h["step"]: h.get("meta", {}).get("inference_status") for h in schema.get_history(o)} for o in (o1, o2)
    )
    assert status1 == status2
    assert status1["da"] == status1["de"] == "completed"


@pytest.mark.skipif(
    not _has("meridian", "fissure", "solstice", "intaglio"),
    reason="Spatial/ATAC backends not installed",
)
@pytest.mark.parametrize("axis", ["cells", "genes"])
def test_null_class2_order_invariance_spatial_and_atac(axis):
    """Class 2: Reordered input keeps domains, SVG and cluster calls; shuffled positions remove them."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(5)
    spots = _make_homogeneous_spatial_null(16, n_genes=40, seed=5)
    tiles = _make_homogeneous_atac_null(240, seed=5)
    left, first = spots.obsm["spatial"][:, 0] < 8, np.arange(240) < 120
    spots.X[np.ix_(left, range(8))] += rng.poisson(6.0, (left.sum(), 8))
    spots.X[np.ix_(~left, range(8, 16))] += rng.poisson(6.0, ((~left).sum(), 8))
    tiles.X[np.ix_(first, range(40))] += rng.poisson(1.0, (120, 40))
    tiles.X[np.ix_(~first, range(40, 80))] += rng.poisson(1.0, (120, 40))
    for a, run, key, truth in (
        (spots, pb.run_spatial, schema.SPATIAL_DOMAIN_KEY, left),
        (tiles, pb.run_atac, schema.CLUSTER_KEY, first),
    ):
        perm = rng.permutation(a.shape[axis == "genes"])
        moved = a[perm].copy() if axis == "cells" else a[:, perm].copy()
        base, out = (run(x, device="cpu", seed=0, copy=True) for x in (a, moved))
        assert adjusted_rand_score(truth, base.obs[key]) >= 0.95
        assert adjusted_rand_score(base.obs[key], out.obs[key].reindex(base.obs_names)) >= 0.95
        if a is spots:
            svg, svg_moved = (x.var["solstice_svg_qval"].lt(0.05) for x in (base, out))
            assert set(svg[svg].index) == set(svg_moved[svg_moved].index) >= {f"G{j}" for j in range(16)}

    spots.obsm["spatial"] = rng.permutation(spots.obsm["spatial"])
    null = pb.run_spatial(spots, device="cpu", seed=0)
    assert null.obs[schema.SPATIAL_DOMAIN_KEY].nunique() == 1
    assert int(null.var["solstice_svg_qval"].lt(0.05).sum()) <= 2  # 5% of 40 genes


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "fulcrum", "isocline"),
    reason="scRNA backends not installed",
)
def test_null_class3_five_seed_stability_scrna():
    """Class 3: Cluster and DE calls remain stable across 5 independent random seeds."""
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(77)
    n_genes = 60
    base = rng.gamma(1.6, 1.0, size=(2, n_genes))
    base[0, :15] += 9.0
    base[1, 15:30] += 9.0
    rows, donors, conds = [], [], []
    for d in range(6):
        cond = "ctrl" if d < 3 else "stim"
        for ct in rng.choice(2, size=40):
            rt = base[ct].copy()
            if cond == "stim":
                rt[40:48] *= 2.8
            rows.append(rng.poisson(rt))
            donors.append(f"D{d}")
            conds.append(cond)
    a = ad.AnnData(
        X=sp.csr_matrix(np.asarray(rows, dtype=np.float32)),
        obs=pd.DataFrame({"donor": donors, "condition": conds}, index=[f"c{i}" for i in range(len(rows))]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(n_genes)]),
    )
    clusters = []
    de_sets = []
    for s in range(5):
        out = pb.run_scrna(a, condition="condition", donor="donor", run_traj=False, device="cpu", seed=s, copy=True)
        clusters.append(out.obs[schema.CLUSTER_KEY].astype(str).to_numpy())
        de_sets.append(set(out.uns[schema.DE_UNS_KEY].loc[out.uns[schema.DE_UNS_KEY]["padj"] < 0.05, "gene"]))

    min_ari = min(adjusted_rand_score(clusters[0], c) for c in clusters[1:])
    assert min_ari >= 0.95
    union_de = set().union(*de_sets)
    inter_de = set.intersection(*de_sets)
    flip_share = len(union_de - inter_de) / max(1, len(union_de))
    assert flip_share <= 0.15


@pytest.mark.skipif(
    not _has("meniscus", "fulcrum", "isocline"),
    reason="scRNA DA/DE backends not installed",
)
def test_null_class4_role_swap_symmetry_da_and_de():
    """Class 4: Swapping case/control labels on a null dataset yields zero false calls in both orders."""
    a = _make_homogeneous_scrna_null(240, n_genes=60, seed=31)
    pb.pp(a, device="cpu", seed=0)

    a_swap = a.copy()
    a_swap.obs["condition"] = np.where(a_swap.obs["condition"] == "ctrl", "stim", "ctrl")

    for obj in (a, a_swap):
        pb.da(obj, condition="condition", donor="donor", device="cpu", seed=0)
        pb.de(obj, condition="condition", donor="donor", backend="cpu")
        assert int(obj.obs[schema.DA_SIG_KEY].sum()) == 0
        assert int((obj.uns[schema.DE_UNS_KEY]["padj"] < 0.05).sum()) == 0


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline", "solstice", "intaglio"),
    reason="Full single-cell/spatial/ATAC backends not installed",
)
def test_null_class5_structureless_three_sizes():
    """Class 5: Structureless IID Poisson inputs across 3 sizes produce no fabricated structure."""
    for n_cells in (180, 600, 1800):
        a = _make_homogeneous_scrna_null(n_cells, n_genes=60, seed=n_cells)
        out = pb.run_scrna(a, condition="condition", donor="donor", device="cpu", seed=0)
        assert int(out.obs[schema.CLUSTER_KEY].nunique()) == 1
        assert out.uns[schema.PROVENANCE_KEY].get("null_abstention") is True or int(out.obs[schema.DA_SIG_KEY].sum()) == 0
        assert int((out.uns[schema.DE_UNS_KEY]["padj"] < 0.05).sum()) == 0

    for n_side in (8, 14, 24):
        sp_a = _make_homogeneous_spatial_null(n_side, n_genes=50, seed=n_side)
        sp_out = pb.run_spatial(sp_a, device="cpu", seed=0)
        assert int(sp_out.obs[schema.SPATIAL_DOMAIN_KEY].nunique()) == 1
        assert int(sp_out.var["solstice_svg_qval"].lt(0.05).sum()) == 0

    for n_cells in (120, 400, 1200):
        at_a = _make_homogeneous_atac_null(n_cells, n_tiles=120, seed=n_cells)
        with pytest.warns(UserWarning, match="0-dimensional"):
            at_out = pb.run_atac(at_a, device="cpu", seed=0)
        assert at_out.obsm[schema.LATENT_KEY].shape == (n_cells, 0)
        assert at_out.uns[schema.PROVENANCE_KEY].get("null_abstention") is True


def _paired_nullable(n_cells: int = 240) -> ad.AnnData:
    """Paired design held in nullable columns, two of them with missing values."""
    a = _make_homogeneous_scrna_null(n_cells, n_genes=40)
    i = np.arange(n_cells)
    a.obs["donor"] = pd.array(i % 6, dtype="Int64")
    a.obs["condition"] = pd.array(i // 6 % 2 == 1, dtype="boolean")
    a.obs["age"] = pd.array([None, *i[1:]], dtype="Int64")
    a.obs["smoker"] = pd.array([None, *(i[1:] % 2 == 1)], dtype="boolean")
    latent = np.random.default_rng(1).normal(size=(n_cells, 6)) + 2.0 * (i // 6 % 2)[:, None]
    a.obsm[schema.LATENT_KEY] = latent.astype(np.float32)  # Shifted by condition so the DA field is nonzero.
    return a


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_write_h5ad_round_trips_nullable_columns(tmp_path, axis):
    columns = {
        "Float64": pd.array([0.5, None, 2.0, 0.5], dtype="Float64"),
        "Int64": pd.array([1, None, 2, 1], dtype="Int64"),
        "boolean": pd.array([True, None, False, True], dtype="boolean"),
    }
    if hasattr(getattr(ad, "settings", None), "allow_write_nullable_strings"):  # anndata >= 0.11
        columns["string"] = pd.array(["a", None, "b", "a"], dtype="string")
        columns["category"] = pd.Categorical(columns["string"])
    a = ad.AnnData(np.ones((4, 4), dtype=np.float32))
    for name, values in columns.items():
        getattr(a, axis)[name] = values
    view = a[:, :]
    for i, obj in enumerate((view, a)):
        schema.write_h5ad(obj, tmp_path / f"{i}.h5ad")
        back = getattr(ad.read_h5ad(tmp_path / f"{i}.h5ad"), axis)
        assert back["Float64"].dtype == np.float64
        for name, values in columns.items():
            assert back[name].isna().tolist() == [False, True, False, False]
            assert back[name].dropna().tolist() == pd.Series(values).dropna().tolist()
    assert view.is_view
    assert isinstance(getattr(a, axis)["Float64"].dtype, pd.Float64Dtype)


@pytest.mark.parametrize("step", ["da", "de"])
def test_backends_receive_numpy_design_columns(step):
    a = _paired_nullable()
    a.obs["batch-1"] = pd.array(np.arange(a.n_obs) % 2, dtype="Int64")
    a.obs["unrelated"] = pd.array(np.arange(a.n_obs), dtype="Int64")
    before = a.obs.copy()
    seen = {}

    def backend(target, **_):
        seen.clear()
        seen.update(target.obs.dtypes)
        raise RuntimeError("stop")

    fake = (SimpleNamespace(fit=backend, de=backend), pb.TOOLS_BY_KEY[step], "0")
    formula_kw = "design" if step == "da" else "formula"
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        with pytest.raises(RuntimeError, match="stop"):
            getattr(pb, step)(
                a,
                donor="donor",
                contrast="condition",
                **{formula_kw: '~ condition + C(donor) + age + smoker + Q("batch-1")'},
            )
        assert [seen[c] for c in ("donor", "condition", "age", "smoker", "batch-1")] == [
            np.int64,
            bool,
            np.float64,
            object,
            np.int64,
        ]
        assert isinstance(seen["unrelated"], pd.Int64Dtype)
        pd.testing.assert_frame_equal(a.obs[before.columns], before)

        # Auto-paired design only converts the active design/key columns.
        with pytest.raises(RuntimeError, match="stop"):
            getattr(pb, step)(a, condition="condition", donor="donor")
        assert [seen[c] for c in ("donor", "condition")] == [np.int64, bool]
        assert isinstance(seen["age"], pd.Int64Dtype)
        assert isinstance(seen["smoker"], pd.BooleanDtype)
        assert isinstance(seen["unrelated"], pd.Int64Dtype)
    pd.testing.assert_frame_equal(a.obs[before.columns], before)


def test_da_preserves_new_results_over_seeded_nullable_fulcrum_columns():
    a = _paired_nullable(24)
    n = a.n_obs
    a.obs["fulcrum_da_lfc"] = pd.array([None, *([-99.0] * (n - 1))], dtype="Float64")
    a.obs["fulcrum_da_fdr"] = pd.array([1.0] * n, dtype="Float64")
    a.obs["fulcrum_da_sig"] = pd.array([None, *([False] * (n - 1))], dtype="boolean")
    a.obs["unrelated"] = pd.array([None, *range(1, n)], dtype="Int64")
    unrelated_before = a.obs["unrelated"].copy()

    new_lfc = np.linspace(-2.0, 2.0, n, dtype=np.float64)
    new_fdr = np.linspace(0.01, 0.5, n, dtype=np.float64)
    new_sig = new_fdr < 0.05

    def fake_fit(target, **_):
        assert target.obs["donor"].dtype == np.int64
        assert target.obs["condition"].dtype == bool
        target.obs["fulcrum_da_lfc"] = new_lfc.copy()
        target.obs["fulcrum_da_fdr"] = new_fdr.copy()
        target.obs["fulcrum_da_sig"] = new_sig.copy()
        return SimpleNamespace(calibration_regime="ok", n_draws_used=10, contrast_name="condition", da_sig=new_sig, n_leaves=4)

    fake = (SimpleNamespace(fit=fake_fit), pb.TOOLS_BY_KEY["da"], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        pb.da(a, condition="condition", donor="donor")

    for col, expected in [
        ("fulcrum_da_lfc", new_lfc),
        (schema.DA_LFC_KEY, new_lfc),
        ("fulcrum_da_fdr", new_fdr),
        (schema.DA_FDR_KEY, new_fdr),
        ("fulcrum_da_sig", new_sig),
        (schema.DA_SIG_KEY, new_sig),
    ]:
        np.testing.assert_array_equal(a.obs[col].to_numpy(), expected)
    pd.testing.assert_series_equal(a.obs["unrelated"], unrelated_before)
    assert isinstance(a.obs["donor"].dtype, pd.Int64Dtype)
    assert isinstance(a.obs["condition"].dtype, pd.BooleanDtype)

    # Even if a design explicitly references fulcrum_da_lfc, finally must not restore stale values.
    a.obs["fulcrum_da_lfc"] = pd.array([-50.0] * n, dtype="Float64")
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        pb.da(a, donor="donor", design="~ condition + fulcrum_da_lfc", contrast="condition")
    np.testing.assert_array_equal(a.obs["fulcrum_da_lfc"].to_numpy(), new_lfc)
    np.testing.assert_array_equal(a.obs[schema.DA_LFC_KEY].to_numpy(), new_lfc)


def test_numpy_backed_preserves_modified_columns_and_skips_duplicates():
    a = ad.AnnData(np.ones((4, 2), dtype=np.float32))
    a.obs["untouched"] = pd.array([1, 2, 3, 4], dtype="Int64")
    a.obs["replaced_diff"] = pd.array([1.0, None, 3.0, 4.0], dtype="Float64")
    a.obs["replaced_same"] = pd.array([0.0, 0.0, 0.0, 0.0], dtype="Float64")
    a.obs["mutated_float"] = pd.array([1.0, None, 3.0, 4.0], dtype="Float64")
    a.obs["mutated_bool"] = pd.array([True, None, False, True], dtype="boolean")
    a.obs["replaced_ext"] = pd.array([1, 2, 3, 4], dtype="Int64")
    a.obs["deleted"] = pd.array([5, 6, 7, 8], dtype="Int64")

    with schema.numpy_backed(a, "obs"):
        a.obs["replaced_diff"] = np.array([9.0, 8.0, 7.0, 6.0], dtype=np.float64)
        a.obs["replaced_same"] = np.zeros(4, dtype=np.float64)
        a.obs.iloc[0, a.obs.columns.get_loc("mutated_float")] = 42.0
        a.obs.iloc[0, a.obs.columns.get_loc("mutated_bool")] = False
        a.obs["replaced_ext"] = pd.array([1.5, None, 3.5, 4.5], dtype="Float64")
        del a.obs["deleted"]

    assert isinstance(a.obs["untouched"].dtype, pd.Int64Dtype)
    assert a.obs["replaced_diff"].dtype == np.float64
    np.testing.assert_array_equal(a.obs["replaced_diff"].to_numpy(), [9.0, 8.0, 7.0, 6.0])
    assert a.obs["replaced_same"].dtype == np.float64
    assert a.obs["mutated_float"].dtype == np.float64
    assert a.obs["mutated_float"].iloc[0] == 42.0
    assert a.obs["mutated_bool"].dtype == object
    assert a.obs["mutated_bool"].iloc[0] is False
    assert isinstance(a.obs["replaced_ext"].dtype, pd.Float64Dtype)
    assert "deleted" not in a.obs.columns

    # Zero-row AnnData: untouched column restores, replaced column stays replaced.
    empty = ad.AnnData(np.empty((0, 2), dtype=np.float32))
    empty.obs["keep"] = pd.array([], dtype="Float64")
    empty.obs["replace"] = pd.array([], dtype="Float64")
    with schema.numpy_backed(empty, "obs"):
        empty.obs["replace"] = np.array([], dtype=np.float64)
    assert isinstance(empty.obs["keep"].dtype, pd.Float64Dtype)
    assert empty.obs["replace"].dtype == np.float64

    # Duplicate column names are skipped cleanly instead of raising ambiguous truth-value errors.
    dup_obs = pd.concat(
        [
            pd.Series(pd.array([1, None], dtype="Int64"), name="dup"),
            pd.Series(pd.array([2, 3], dtype="Int64"), name="dup"),
            pd.Series(pd.array([4, None], dtype="Int64"), name="ok"),
        ],
        axis=1,
    )
    dup_obs.index = ["c0", "c1"]
    converted = schema.nullable_to_numpy(dup_obs)
    assert list(converted) == ["ok"]
    assert converted["ok"].dtype == np.float64
    dup_a = ad.AnnData(np.ones((2, 2), dtype=np.float32))
    dup_a.obs = dup_obs
    with schema.numpy_backed(dup_a, "obs"):
        assert dup_a.obs["ok"].dtype == np.float64
    assert isinstance(dup_a.obs["ok"].dtype, pd.Int64Dtype)


def test_nullable_to_numpy_pyarrow_bool_and_numeric():
    pytest.importorskip("pyarrow")
    a = ad.AnnData(np.ones((3, 2), dtype=np.float32))
    a.obs["b_clean"] = pd.array([True, False, True], dtype="bool[pyarrow]")
    a.obs["b_na"] = pd.array([True, None, False], dtype="bool[pyarrow]")
    a.obs["i_clean"] = pd.array([1, 2, 3], dtype="int64[pyarrow]")
    a.obs["i_na"] = pd.array([1, None, 3], dtype="int64[pyarrow]")
    a.obs["f_na"] = pd.array([1.5, None, 3.5], dtype="float64[pyarrow]")
    before = a.obs.copy()

    with schema.numpy_backed(a, "obs"):
        assert a.obs["b_clean"].dtype == bool
        assert a.obs["b_na"].dtype == object
        assert a.obs["b_na"].tolist() == [True, None, False]
        assert a.obs["i_clean"].dtype == np.int64
        assert a.obs["i_na"].dtype == np.float64
        assert a.obs["f_na"].dtype == np.float64

    pd.testing.assert_frame_equal(a.obs, before)


def test_de_and_de_bulk_convert_nullable_metadata_with_special_column_names():
    meta = pd.DataFrame(
        {
            "condition": pd.array([True, None, False, True], dtype="boolean"),
            "batch": pd.array([1, 1, 2, 2], dtype="Int64"),
            "score": pd.array([0.5, None, 1.5, 2.0], dtype="Float64"),
            "self": pd.array([10, 20, 30, 40], dtype="Int64"),
            0: pd.array([1.0, 2.0, None, 4.0], dtype="Float64"),
        },
        index=["s0", "s1", "s2", "s3"],
    )
    meta_before = meta.copy()
    seen_bulk = {}

    def fake_bulk(*, counts, metadata, formula, contrast, gene_names, backend):
        seen_bulk["dtypes"] = dict(metadata.dtypes)
        seen_bulk["self"] = metadata["self"].to_numpy()
        seen_bulk[0] = metadata[0].to_numpy()
        return SimpleNamespace(ok=True)

    fake = (SimpleNamespace(bulk=fake_bulk), pb.TOOLS_BY_KEY["de"], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        out = pb.de_bulk(np.ones((4, 3), dtype=np.float32), meta, "~ condition + batch", "condition")
    assert out.ok is True
    assert seen_bulk["dtypes"] == {
        "condition": object,
        "batch": np.int64,
        "score": np.float64,
        "self": np.int64,
        0: np.float64,
    }
    np.testing.assert_array_equal(seen_bulk["self"], [10, 20, 30, 40])
    np.testing.assert_array_equal(seen_bulk[0], [1.0, 2.0, np.nan, 4.0])
    pd.testing.assert_frame_equal(meta, meta_before)

    # pb.de with donor_metadata containing "self" and non-string label 0.
    a = _make_homogeneous_scrna_null(12, n_genes=4)
    donor_meta = pd.DataFrame(
        {
            "condition": pd.array([True, True, True, False, False, False], dtype="boolean"),
            "self": pd.array([1, 2, 3, 4, 5, 6], dtype="Int64"),
            0: pd.array([0.1, None, 0.3, 0.4, 0.5, 0.6], dtype="Float64"),
        },
        index=[f"D{i}" for i in range(6)],
    )
    donor_meta_before = donor_meta.copy()
    seen_de = {}

    def fake_de(target, *, donor_metadata, **_):
        seen_de["dtypes"] = dict(donor_metadata.dtypes)
        return SimpleNamespace(
            table=pd.DataFrame({"gene": list(target.var_names), "se": [0.1] * target.n_vars, "padj": [0.5] * target.n_vars}),
            diagnostics={"mode": "global_pseudobulk"},
        )

    fake_de_backend = (SimpleNamespace(de=fake_de), pb.TOOLS_BY_KEY["de"], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=fake_de_backend):
        pb.de(a, donor="donor", condition="condition", donor_metadata=donor_meta)
    assert seen_de["dtypes"] == {"condition": bool, "self": np.int64, 0: np.float64}
    pd.testing.assert_frame_equal(donor_meta, donor_meta_before)


def test_grn_materializes_generator_tf_names_and_handles_zero_genes():
    a = _make_homogeneous_scrna_null(12, n_genes=4)
    seen = []

    def fake_fit(target, **kwargs):
        tfs = kwargs["tf_names"]
        materialized = None if tfs is None else list(tfs)
        seen.append((tfs, materialized))
        return SimpleNamespace(tf_names=materialized or [], gene_names=list(target.var_names), selected=None, to_anndata=lambda *_, **__: None)

    fake = (SimpleNamespace(fit=fake_fit), pb.TOOLS_BY_KEY["grn"], "0")
    prior = pd.DataFrame(np.ones((2, 4), dtype=np.float32), index=["G0", "G2"], columns=a.var_names)
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        pb.grn(a, tf_names=(g for g in ("G0", "G2")))
        assert seen[-1] == (["G0", "G2"], ["G0", "G2"])
        pb.grn(a, tf_names=(g for g in ("G0", "G2")), prior=prior)
        assert seen[-1] == (["G0", "G2"], ["G0", "G2"])

        empty = ad.AnnData(np.empty((6, 0), dtype=np.float32))
        pb.grn(empty, tf_names=None)
        assert seen[-1] == (None, None)
        pb.grn(empty, tf_names=["G0"])
        assert seen[-1] == (["G0"], ["G0"])


@pytest.mark.skipif(not _has("fulcrum", "isocline"), reason="DA/DE backends not installed")
@pytest.mark.parametrize("drift", ["nullable", "duplicate_names"])
def test_live_da_de_unchanged_by_schema_drift(drift):
    """Nullable columns or duplicate cell/gene names give exactly the NumPy, unique-name statistics."""
    drifted = _paired_nullable()
    plain = drifted.copy()
    plain.obs = plain.obs[["donor", "condition"]].astype({"donor": np.int64, "condition": bool})
    if drift == "duplicate_names":
        drifted = plain.copy()
        drifted.obs_names = ["c0", "c0", *plain.obs_names[2:]]
        drifted.var_names = ["G0", "G0", *plain.var_names[2:]]
    lfc, tables = [], []
    for a in (plain, drifted):
        pb.da(a, condition="condition", donor="donor", device="cpu")
        pb.de(a, condition="condition", donor="donor", backend="cpu")
        lfc.append(a.obs[schema.DA_LFC_KEY].to_numpy())
        tables.append(a.uns[schema.DE_UNS_KEY].select_dtypes("number").to_numpy())
    assert np.ptp(lfc[0]) > 0
    np.testing.assert_array_equal(lfc[0], lfc[1])
    np.testing.assert_array_equal(tables[0], tables[1])


def test_grn_rejects_ambiguous_tf_name():
    a = _make_homogeneous_scrna_null(12, n_genes=3)
    a.var_names = ["G0", "G1", "G1"]
    fit = mock.Mock(side_effect=RuntimeError("fitted"))
    fake = (SimpleNamespace(fit=fit), pb.TOOLS_BY_KEY["grn"], "0")
    with mock.patch("panbiota.sc.load_backend", return_value=fake):
        with pytest.raises(ValueError, match="'G1' matches several columns"):
            pb.grn(a, tf_names=["G0", "G1"])
        with pytest.raises(RuntimeError, match="fitted"):
            pb.grn(a, tf_names=["G0", 2])


def test_live_grn_repeated_tf_with_dataframe_prior():
    pytest.importorskip("nomos")
    a = _make_homogeneous_scrna_null(120, n_genes=12)
    prior = pd.DataFrame(np.random.default_rng(0).random((2, 12)), index=["G3", "G7"], columns=a.var_names)
    weights = []
    for tfs in (["G3", "G7"], ["G3", "G7", "G3", 7]):
        _, res = pb.grn(a, tf_names=tfs, prior=prior, device="cpu", return_result=True)
        assert list(res.tf_names) == ["G3", "G7"]
        weights.append(np.asarray(res.weights))
    np.testing.assert_array_equal(weights[0], weights[1])


def test_live_denovo_assembly_strand_and_mate_swap(tmp_path):
    pytest.importorskip("weft")
    rng = np.random.default_rng(3)

    def rc(seq):
        return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    transcripts = ["".join(rng.choice(list("ACGT"), 900)) for _ in range(2)]
    fragments = [t[s : s + 250] for t in transcripts for s in rng.integers(0, 651, size=600)]
    mates = {"sense": [f[:100] for f in fragments], "antisense": [rc(f[-100:]) for f in fragments]}
    for name, reads in mates.items():
        (tmp_path / f"{name}.fq").write_text("".join(f"@r{i}\n{r}\n+\n{'I' * 100}\n" for i, r in enumerate(reads)))

    def assemble(r1, r2, stranded):
        out = tmp_path / "out.fa"
        pb.assemble_transcriptome(
            tmp_path / f"{r1}.fq", out, r2_paths=tmp_path / f"{r2}.fq", stranded=stranded, threads=1
        )
        return sorted("".join(rec.split("\n")[1:]) for rec in out.read_text().split(">")[1:])

    forward = assemble("sense", "antisense", "forward")
    assert len(forward) == 2 and all(any(c in t for t in transcripts) for c in forward)
    assert assemble("antisense", "sense", "reverse") == forward
    assert assemble("antisense", "sense", "forward") == sorted(map(rc, forward))
    unstranded = [
        sorted(min(c, rc(c)) for c in assemble(*pair, "auto"))
        for pair in (("sense", "antisense"), ("antisense", "sense"))
    ]
    assert unstranded[0] == unstranded[1] == sorted(min(c, rc(c)) for c in forward)
