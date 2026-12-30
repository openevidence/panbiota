"""Rerunning `pb.spatial` refreshes its own embedding and records only the outputs it computed."""
import importlib.util
import sys
import types

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import schema

CCC, DOWNSTREAM = "uns/solstice_ccc", "uns/solstice_ccc_downstream"
PAIRS = [("g0", "g1")]


class FakeSolstice:
    """Writes the same keys as SOLSTICE 0.20.0. The embedding is the coordinates."""

    def __init__(self, **_):
        pass

    def fit_anndata(self, adata, *, spatial_key, run_svgs, lr_pairs, prior_free, **_):
        coords = np.array(adata.obsm[spatial_key], dtype=np.float32)
        adata.obs["solstice_domain"] = pd.Categorical(["0"] * adata.n_obs)
        adata.obs["solstice_niche_score"] = np.zeros(adata.n_obs, dtype=np.float32)
        adata.obsm["X_solstice"] = coords
        adata.obsm["X_solstice_h1"] = -coords
        adata.uns["solstice_meta"] = {"normalized": False}
        if run_svgs:
            for col in ("pval", "qval", "category"):
                adata.var[f"solstice_svg_{col}"] = 1.0
        if lr_pairs is not None and len(lr_pairs) > 0:
            adata.uns["solstice_ccc"] = pd.DataFrame({"q_val": [0.5]}, index=["g0->g1"])
            if prior_free:
                adata.uns["solstice_ccc_downstream"] = np.zeros((1, adata.n_vars))


@pytest.fixture
def solstice(monkeypatch):
    """Install the fake backend and return a function that switches its reported version."""
    io = types.ModuleType("solstice.anndata_io")
    io._is_raw_integer_counts = lambda X: bool(np.all((X.data if sp.issparse(X) else np.asarray(X)) % 1 == 0))
    module = types.ModuleType("solstice")
    module.SOLSTICE, module.anndata_io = FakeSolstice, io
    monkeypatch.setitem(sys.modules, "solstice", module)
    monkeypatch.setitem(sys.modules, "solstice.anndata_io", io)

    def use(version):
        monkeypatch.setattr("panbiota.sc.load_backend", lambda *_, **__: (module, pb.TOOLS_BY_KEY["spatial"], version))

    use("0.20.0")
    return use


def _adata(coords=None):
    adata = ad.AnnData(np.arange(24, dtype=np.float32).reshape(6, 4))
    adata.obs_names, adata.var_names = [f"c{i}" for i in range(6)], [f"g{i}" for i in range(4)]
    adata.obsm["spatial"] = np.arange(12, dtype=float).reshape(6, 2) if coords is None else coords
    return adata


def _outputs(adata):
    return schema.get_history(adata)[-1]["outputs"]


def _assert_refreshed(adata, coords):
    np.testing.assert_array_equal(adata.obsm["X_solstice"], coords.astype(np.float32))
    np.testing.assert_array_equal(adata.obsm["X_panbiota"], adata.obsm["X_solstice"])
    assert "obsm/X_panbiota" in _outputs(adata)


@pytest.mark.parametrize("nan", [False, True])
@pytest.mark.parametrize("round_trip", [False, True])
def test_rerun_refreshes_own_embedding(tmp_path, solstice, round_trip, nan):
    adata = _adata()
    if nan:
        adata.obsm["spatial"][0, 0] = np.nan
    pb.spatial(adata)
    if round_trip:
        schema.write_h5ad(adata, tmp_path / "a.h5ad")
        adata = ad.read_h5ad(tmp_path / "a.h5ad")
    moved = adata.obsm["spatial"][::-1] * 2
    adata.obsm["spatial"] = moved

    pb.spatial(adata)

    _assert_refreshed(adata, moved)


def test_rerun_refreshes_own_embedding_on_legacy_solstice(monkeypatch, solstice):
    """SOLSTICE <0.6.0 without scanpy fits a normalized copy and copies the results back."""
    solstice("0.5.1")
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        "panbiota.sc.importlib.util.find_spec",
        lambda name, *args: None if name == "scanpy" else find_spec(name, *args),
    )
    adata = _adata()
    pb.spatial(adata, lr_pairs=PAIRS)
    assert adata.uns["solstice_meta"]["normalized"] is True
    moved = adata.obsm["spatial"][::-1] * 2
    adata.obsm["spatial"] = moved

    pb.spatial(adata)

    _assert_refreshed(adata, moved)
    assert not {CCC, DOWNSTREAM} & set(_outputs(adata))


@pytest.mark.parametrize("latent", [
    np.ones((6, 3), dtype=np.float32),
    np.ones((6, 2), dtype=np.float32),
    sp.csr_matrix(np.eye(6, 3, dtype=np.float32)),
], ids=["dense", "dense_same_shape", "sparse"])
def test_other_embeddings_are_kept(solstice, latent):
    adata = _adata()
    adata.obsm["X_panbiota"] = latent.copy()

    for _ in range(2):
        pb.spatial(adata)
        kept = adata.obsm["X_panbiota"]
        assert sp.issparse(kept) == sp.issparse(latent) and kept.dtype == latent.dtype
        np.testing.assert_array_equal(kept.toarray() if sp.issparse(kept) else kept,
                                      latent.toarray() if sp.issparse(latent) else latent)
        assert "obsm/X_panbiota" not in _outputs(adata)


@pytest.mark.parametrize("columns", [1, 2], ids=["other_shape", "same_shape"])
@pytest.mark.parametrize("kind", ["frame", "object_array"])
def test_non_numeric_embeddings_are_kept(solstice, kind, columns):
    adata = _adata()
    labels = np.array([f"s{i}" for i in range(6 * columns)], dtype=object).reshape(6, columns)
    latent = labels.copy()
    if kind == "frame":
        latent = pd.DataFrame(latent, index=adata.obs_names, columns=[f"label{i}" for i in range(columns)])
    adata.obsm["X_panbiota"] = latent

    for _ in range(2):
        pb.spatial(adata)
        kept = adata.obsm["X_panbiota"]
        assert type(kept) is type(latent)
        np.testing.assert_array_equal(np.asarray(kept), labels)
        assert "obsm/X_panbiota" not in _outputs(adata)


def test_copy_leaves_input_unchanged(solstice):
    adata = _adata()
    pb.spatial(adata)
    first = adata.obsm["X_panbiota"].copy()
    adata.obsm["spatial"] = adata.obsm["spatial"][::-1] * 2

    out = pb.spatial(adata, copy=True)

    _assert_refreshed(out, adata.obsm["spatial"])
    np.testing.assert_array_equal(adata.obsm["X_panbiota"], first)
    np.testing.assert_array_equal(adata.obsm["X_solstice"], first)
    assert len(schema.get_history(adata)) == 1


@pytest.mark.parametrize("pairs", [PAIRS, np.array(PAIRS * 2)], ids=["list", "array"])
@pytest.mark.parametrize("rerun, expected", [
    ({}, set()),
    ({"lr_pairs": []}, set()),
    ({"lr_pairs": "same", "prior_free": False}, {CCC}),
    ({"lr_pairs": "same", "discover_downstream_program": False}, {CCC, DOWNSTREAM}),
    ({"lr_pairs": "same"}, {CCC, DOWNSTREAM}),
])
def test_history_lists_only_ccc_outputs_of_this_run(solstice, pairs, rerun, expected):
    adata = _adata()
    pb.spatial(adata, lr_pairs=pairs)
    assert {CCC, DOWNSTREAM} <= set(_outputs(adata))
    rerun = {**rerun, "lr_pairs": pairs} if isinstance(rerun.get("lr_pairs"), str) else rerun

    pb.spatial(adata, run_svgs=False, **rerun)

    assert {CCC, DOWNSTREAM} & set(_outputs(adata)) == expected
    assert schema.get_history(adata)[-1]["meta"]["inference_status"] == ("completed" if expected else "disabled")
    assert "solstice_ccc" in adata.uns  # The earlier table stays; only the record changes.


def test_live_rerun_matches_a_fresh_object():
    pytest.importorskip("solstice")
    rng = np.random.default_rng(0)
    grid = np.indices((20, 20)).reshape(2, 400).T.astype(float)
    rates = np.ones((400, 40))
    rates[grid[:, 0] < 10, :10] = 6
    adata = ad.AnnData(sp.csr_matrix(rng.poisson(rates).astype(np.float32)))
    adata.obsm["spatial"] = rng.permutation(grid)
    pb.spatial(adata, device="cpu")
    first = adata.obsm["X_panbiota"].copy()

    adata.obsm["spatial"] = grid
    fresh = ad.AnnData(adata.X.copy(), obsm={"spatial": grid})
    pb.spatial(adata, device="cpu")
    pb.spatial(fresh, device="cpu")

    assert not np.array_equal(adata.obsm["X_panbiota"], first)
    np.testing.assert_array_equal(adata.obsm["X_panbiota"], fresh.obsm["X_panbiota"])


@pytest.mark.parametrize("kwargs, legacy_expected", [
    ({"prior_free": True}, {CCC, DOWNSTREAM}),
    ({"prior_free": True, "discover_downstream_program": False}, {CCC, DOWNSTREAM}),
    ({"prior_free": False}, {CCC}),
    ({"lr_pairs": None}, set()),
])
def test_live_history_matches_the_ccc_keys_solstice_writes(kwargs, legacy_expected):
    import inspect

    solstice = pytest.importorskip("solstice")
    has_legacy_ccc = "prior_free" in inspect.signature(solstice.SOLSTICE.fit_anndata).parameters
    adata = ad.AnnData(np.random.default_rng(0).poisson(3, (144, 8)).astype(np.float32))
    adata.var_names = [f"g{i}" for i in range(8)]
    adata.obsm["spatial"] = np.indices((12, 12)).reshape(2, 144).T.astype(float)
    kwargs = {"lr_pairs": PAIRS, "run_svgs": False, "device": "cpu", **kwargs}
    fresh = pb.spatial(adata, copy=True, **kwargs)
    written = {f"uns/{key}" for key in fresh.uns if key.startswith("solstice_ccc")}
    if has_legacy_ccc:
        assert written == legacy_expected
        expected = legacy_expected
    else:
        if kwargs["lr_pairs"] is None:
            assert written == set()
        else:
            assert CCC in written
        expected = written

    pb.spatial(adata, lr_pairs=PAIRS, run_svgs=False, device="cpu")
    pb.spatial(adata, **kwargs)

    for result in (fresh, adata):
        logged_ccc = {out for out in _outputs(result) if out.startswith("uns/solstice_ccc")}
        assert logged_ccc == expected


def test_spatial_omits_removed_ccc_kwargs_on_solstice_024_plus():
    """solstice-spatial >= 0.24.0 removed prior_free, include_nonlinear, discover_downstream_program from fit_anndata."""
    from types import SimpleNamespace
    from unittest import mock

    seen: list[dict] = []

    class StrictSolstice025:
        def __init__(self, device="auto", operator="auto", seed=0):
            pass

        def fit_anndata(
            self,
            adata,
            spatial_key="spatial",
            sample_key=None,
            n_domains=None,
            run_svgs=True,
            lr_pairs=None,
            normalize=None,
            auto_normalize=None,
            batch_genes=None,
            *,
            find_svgs=None,
            layer=None,
            lr_resource=None,
            cell_type_key=None,
            table_key=None,
        ):
            seen.append({"spatial_key": spatial_key, "run_svgs": run_svgs, "lr_pairs": lr_pairs, "normalize": normalize})
            adata.obs["solstice_domain"] = pd.Categorical(["0", "1"] * (adata.n_obs // 2))
            adata.obsm["X_solstice"] = np.ones((adata.n_obs, 4), dtype=np.float32)
            adata.uns["solstice_meta"] = {"version": "0.25.0"}
            if lr_pairs:
                adata.uns["solstice_ccc"] = {"pairs": 1}
                adata.uns["solstice_ccc_responses"] = {"n": 1}
                adata.uns["solstice_ccc_by_cell_type"] = {"n": 1}
            return adata

    fake_sol = SimpleNamespace(SOLSTICE=StrictSolstice025)
    fake_io = SimpleNamespace(_is_raw_integer_counts=lambda X: True, _normalize_cp10k_log1p=lambda X: X)
    fake_pkg = SimpleNamespace(anndata_io=fake_io)

    adata = ad.AnnData(
        sp.csr_matrix(np.ones((6, 4), dtype=np.float32)),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(6)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(4)]),
    )
    adata.obsm["spatial"] = np.arange(12, dtype=np.float32).reshape(6, 2)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_sol, pb.TOOLS_BY_KEY["spatial"], "0.25.0")), \
         mock.patch.dict("sys.modules", {"solstice": fake_pkg, "solstice.anndata_io": fake_io}):
        pb.spatial(adata, lr_pairs=[("G0", "G1")], device="cpu", seed=0)

    assert len(seen) == 1
    assert seen[0]["lr_pairs"] == [("G0", "G1")]
    outs = schema.get_history(adata)[-1]["outputs"]
    assert "uns/solstice_ccc" in outs
    assert "uns/solstice_ccc_responses" in outs
    assert "uns/solstice_ccc_by_cell_type" in outs


def test_spatial_forwards_legacy_ccc_kwargs_when_accepted():
    """solstice-spatial < 0.24.0 still receives prior_free, include_nonlinear, and discover_downstream_program."""
    from types import SimpleNamespace
    from unittest import mock

    seen: list[dict] = []

    class LegacySolstice023:
        def __init__(self, device="auto", operator="auto", seed=0):
            pass

        def fit_anndata(
            self,
            adata,
            spatial_key="spatial",
            n_domains=None,
            run_svgs=True,
            lr_pairs=None,
            prior_free=True,
            include_nonlinear=True,
            discover_downstream_program=True,
            normalize=None,
        ):
            seen.append(
                {
                    "prior_free": prior_free,
                    "include_nonlinear": include_nonlinear,
                    "discover_downstream_program": discover_downstream_program,
                }
            )
            adata.obs["solstice_domain"] = pd.Categorical(["0", "1"] * (adata.n_obs // 2))
            adata.obsm["X_solstice"] = np.ones((adata.n_obs, 4), dtype=np.float32)
            adata.uns["solstice_meta"] = {"version": "0.23.0"}
            return adata

    fake_sol = SimpleNamespace(SOLSTICE=LegacySolstice023)
    fake_io = SimpleNamespace(_is_raw_integer_counts=lambda X: True, _normalize_cp10k_log1p=lambda X: X)
    fake_pkg = SimpleNamespace(anndata_io=fake_io)

    adata = ad.AnnData(
        sp.csr_matrix(np.ones((6, 4), dtype=np.float32)),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(6)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(4)]),
    )
    adata.obsm["spatial"] = np.arange(12, dtype=np.float32).reshape(6, 2)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_sol, pb.TOOLS_BY_KEY["spatial"], "0.23.0")), \
         mock.patch.dict("sys.modules", {"solstice": fake_pkg, "solstice.anndata_io": fake_io}):
        pb.spatial(adata, prior_free=False, include_nonlinear=False, discover_downstream_program=False, device="cpu")

    assert seen == [{"prior_free": False, "include_nonlinear": False, "discover_downstream_program": False}]


def test_spatial_solstice_024_plus_does_not_log_stale_downstream_or_unchanged_ccc():
    """On solstice >= 0.24.0, pre-existing uns['solstice_ccc_downstream'] or untouched CCC keys must not be logged."""
    from types import SimpleNamespace
    from unittest import mock

    class StrictSolstice025Minimal:
        def __init__(self, device="auto", operator="auto", seed=0):
            pass

        def fit_anndata(self, adata, spatial_key="spatial", n_domains=None, run_svgs=True, lr_pairs=None, normalize=None):
            adata.obs["solstice_domain"] = pd.Categorical(["0", "1"] * (adata.n_obs // 2))
            adata.obsm["X_solstice"] = np.ones((adata.n_obs, 4), dtype=np.float32)
            adata.uns["solstice_meta"] = {"version": "0.25.0"}
            if lr_pairs:
                adata.uns["solstice_ccc"] = {"pairs": 1}
            return adata

    fake_sol = SimpleNamespace(SOLSTICE=StrictSolstice025Minimal)
    fake_io = SimpleNamespace(_is_raw_integer_counts=lambda X: True, _normalize_cp10k_log1p=lambda X: X)
    fake_pkg = SimpleNamespace(anndata_io=fake_io)

    adata = ad.AnnData(
        sp.csr_matrix(np.ones((6, 4), dtype=np.float32)),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(6)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(4)]),
    )
    adata.obsm["spatial"] = np.arange(12, dtype=np.float32).reshape(6, 2)
    adata.uns["solstice_ccc_downstream"] = {"stale": True}
    adata.uns["solstice_ccc_responses"] = {"stale": True}

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_sol, pb.TOOLS_BY_KEY["spatial"], "0.25.0")), \
         mock.patch.dict("sys.modules", {"solstice": fake_pkg, "solstice.anndata_io": fake_io}):
        pb.spatial(adata, lr_pairs=[("G0", "G1")], device="cpu", seed=0)

    outs = schema.get_history(adata)[-1]["outputs"]
    assert "uns/solstice_ccc" in outs
    assert "uns/solstice_ccc_downstream" not in outs
    assert "uns/solstice_ccc_responses" not in outs


def test_spatial_forwards_legacy_ccc_kwargs_to_varkw_signature():
    """Backends declaring **kwargs receive all three legacy signaling kwargs."""
    from types import SimpleNamespace
    from unittest import mock

    seen: list[dict] = []

    class VarKwSolstice:
        def __init__(self, device="auto", operator="auto", seed=0):
            pass

        def fit_anndata(self, adata, **kwargs):
            seen.append(dict(kwargs))
            adata.obs["solstice_domain"] = pd.Categorical(["0", "1"] * (adata.n_obs // 2))
            adata.obsm["X_solstice"] = np.ones((adata.n_obs, 4), dtype=np.float32)
            adata.uns["solstice_meta"] = {"version": "0.23.0"}
            return adata

    fake_sol = SimpleNamespace(SOLSTICE=VarKwSolstice)
    fake_io = SimpleNamespace(_is_raw_integer_counts=lambda X: True, _normalize_cp10k_log1p=lambda X: X)
    fake_pkg = SimpleNamespace(anndata_io=fake_io)

    adata = ad.AnnData(
        sp.csr_matrix(np.ones((6, 4), dtype=np.float32)),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(6)]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(4)]),
    )
    adata.obsm["spatial"] = np.arange(12, dtype=np.float32).reshape(6, 2)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_sol, pb.TOOLS_BY_KEY["spatial"], "0.23.0")), \
         mock.patch.dict("sys.modules", {"solstice": fake_pkg, "solstice.anndata_io": fake_io}):
        pb.spatial(adata, prior_free=False, include_nonlinear=False, discover_downstream_program=False, device="cpu")

    assert seen[0]["prior_free"] is False
    assert seen[0]["include_nonlinear"] is False
    assert seen[0]["discover_downstream_program"] is False
