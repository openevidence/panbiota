"""Regression tests for Track A ecosystem-glue integration fixes against Dec 2026 PyPI backends."""
from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import schema


def test_da_marks_p_min_attainable_one_unavailable_even_when_draws_ran(tmp_path: Path):
    """When p_min_attainable >= 1.0 (e.g. structured 1-vs-1 donors with explicit n_draws), DA is unavailable."""
    obs = pd.DataFrame(
        {"donor": ["d0"] * 8 + ["d1"] * 8, "condition": ["ctrl"] * 8 + ["stim"] * 8},
        index=[f"c{i}" for i in range(16)],
    )
    adata = ad.AnnData(np.ones((16, 3), dtype=np.float32), obs=obs)
    adata.obsm["X_panbiota"] = np.zeros((16, 2), dtype=np.float32)

    def fake_fit(target, **kwargs):
        target.obs["fulcrum_da_lfc"] = np.zeros(target.n_obs, dtype=np.float64)
        target.obs["fulcrum_da_fdr"] = np.ones(target.n_obs, dtype=np.float64)
        target.obs["fulcrum_da_sig"] = np.zeros(target.n_obs, dtype=bool)
        return NS(
            contrast_name="condition",
            da_sig=np.zeros(target.n_obs, dtype=bool),
            n_leaves=2,
            calibration_regime="multires_wild_cluster_bootstrap",
            n_draws_used=250,
            p_min_attainable=1.0,
        )

    fake_mod = NS(fit=fake_fit)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["da"], "0.14.0")):
        out = pb.da(adata, condition="condition", donor="donor", copy=True)

    meta = schema.get_history(out)[-1]["meta"]
    assert meta["inference_status"] == "unavailable"
    assert meta["n_sig_cells"] is None

    h5 = tmp_path / "da_pmin1.h5ad"
    schema.write_h5ad(out, h5)
    meta_reloaded = schema.get_history(ad.read_h5ad(h5))[-1]["meta"]
    assert meta_reloaded["inference_status"] == "unavailable"
    assert meta_reloaded["n_sig_cells"] is None


def test_live_da_structured_one_vs_one_is_unavailable(tmp_path: Path):
    """Structured (>=2 clusters) 1-vs-1 donor DA on fulcrum-sc >= 0.14 reports inference_status='unavailable'."""
    pytest.importorskip("fulcrum")
    rng = np.random.default_rng(0)
    obs = pd.DataFrame(
        {"donor": ["d0"] * 40 + ["d1"] * 40, "condition": ["ctrl"] * 40 + ["stim"] * 40},
        index=[f"c{i}" for i in range(80)],
    )
    Z = rng.normal(size=(80, 4)).astype(np.float32)
    Z[::2, 0] += 8.0  # Ensure >= 2 distinct leaves so Fulcrum does not short-circuit on M < 2.
    adata = ad.AnnData(np.ones((80, 3), dtype=np.float32), obs=obs)
    adata.obsm["X_panbiota"] = Z

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*distinct stratified permutation.*", category=UserWarning)
        out, res = pb.da(
            adata,
            condition="condition",
            donor="donor",
            align="none",
            n_draws=250,
            seed=0,
            copy=True,
            return_result=True,
        )

    assert res.n_leaves >= 2
    assert res.p_min_attainable == pytest.approx(1.0)
    assert not res.da_sig.any()
    meta = schema.get_history(out)[-1]["meta"]
    assert meta["inference_status"] == "unavailable"
    assert meta["n_sig_cells"] is None

    h5 = tmp_path / "da_live_1v1_structured.h5ad"
    schema.write_h5ad(out, h5)
    meta_reloaded = schema.get_history(ad.read_h5ad(h5))[-1]["meta"]
    assert meta_reloaded["inference_status"] == "unavailable"
    assert meta_reloaded["n_sig_cells"] is None


def test_spatial_normalize_true_does_not_write_noncount_X_into_counts_layer(monkeypatch):
    """pb.spatial(..., normalize=True) on non-count float X must not pollute layers['counts']."""
    rng = np.random.default_rng(0)
    X_log = np.log1p(rng.poisson(3.0, size=(16, 8)).astype(np.float32) * 1.7)
    adata = ad.AnnData(
        sp.csr_matrix(X_log),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(16)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(8)]),
    )
    adata.obsm["spatial"] = np.column_stack(np.indices((4, 4)).reshape(2, 16)).astype(np.float64)

    class FakeModel:
        def __init__(self, device="auto", operator="auto", seed=0):
            self._anndata_normalized_ = True

        def fit_anndata(self, target, **kwargs):
            target.obs["solstice_domain"] = pd.Categorical(["0"] * target.n_obs)
            target.obs["solstice_niche_score"] = np.zeros(target.n_obs, dtype=np.float32)
            target.obsm["X_solstice"] = np.zeros((target.n_obs, 2), dtype=np.float32)
            target.obsm["X_solstice_h1"] = np.zeros((target.n_obs, 2), dtype=np.float32)
            target.var["solstice_svg_pval"] = np.ones(target.n_vars, dtype=np.float64)
            target.var["solstice_svg_qval"] = np.ones(target.n_vars, dtype=np.float64)
            target.var["solstice_svg_category"] = ["none"] * target.n_vars
            target.uns["solstice_meta"] = {"normalized": True}

    fake_io = types.ModuleType("solstice.anndata_io")
    fake_io._is_raw_integer_counts = lambda X: False
    fake_io._normalize_cp10k_log1p = lambda X: X
    fake_solstice = types.ModuleType("solstice")
    fake_solstice.SOLSTICE = FakeModel
    fake_solstice.anndata_io = fake_io
    monkeypatch.setitem(sys.modules, "solstice", fake_solstice)
    monkeypatch.setitem(sys.modules, "solstice.anndata_io", fake_io)

    with mock.patch("panbiota.sc.load_backend", return_value=(fake_solstice, pb.TOOLS_BY_KEY["spatial"], "0.16.0")):
        out = pb.spatial(adata, normalize=True, device="cpu", seed=0, copy=True)

    assert schema.COUNTS_LAYER not in out.layers
    hist = schema.get_history(out)[-1]
    assert f"layers/{schema.COUNTS_LAYER}" not in hist["outputs"]
    assert "counts" not in out.uns[schema.PROVENANCE_KEY]["slots"]


def test_live_spatial_normalize_true_on_log1p_keeps_counts_layer_clean():
    """Live solstice-spatial check: normalize=True on log1p X does not write floats into layers['counts']."""
    pytest.importorskip("solstice")
    rng = np.random.default_rng(1)
    coords = np.indices((6, 6)).reshape(2, 36).T.astype(np.float64)
    counts = rng.poisson(3.0, size=(36, 20)).astype(np.float32)
    X_log = np.log1p(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0) * 1e4)
    adata = ad.AnnData(
        sp.csr_matrix(X_log),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(36)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(20)]),
    )
    adata.obsm["spatial"] = coords
    out = pb.spatial(adata, normalize=True, device="cpu", seed=0, copy=True)
    assert schema.COUNTS_LAYER not in out.layers
    assert "counts" not in out.uns[schema.PROVENANCE_KEY]["slots"]


def test_traj_records_factored_rheon_velocity_provenance():
    """pb.traj records rheon_velocity_left / rheon_velocity_right when Rheon emits factored velocity."""
    adata = ad.AnnData(
        np.ones((12, 4), dtype=np.float32),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(12)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(4)]),
    )
    adata.obsm["X_panbiota"] = np.ones((12, 3), dtype=np.float32)

    def fake_fit_anndata(target, **kwargs):
        target.obs["rheon_pseudotime"] = np.linspace(0.0, 1.0, target.n_obs, dtype=np.float64)
        target.obsm["rheon_velocity_left"] = np.zeros((target.n_obs, 2), dtype=np.float64)
        target.uns["rheon_velocity_right"] = np.zeros((2, 3), dtype=np.float64)
        target.uns["rheon"] = {"summary": {"abstained": False, "components": {"0": {"orientation_identifiable": True}}}}
        return target, None

    fake_mod = NS(fit_anndata=fake_fit_anndata)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["traj"], "0.13.0")):
        out = pb.traj(adata, copy=True)

    outputs = schema.get_history(out)[-1]["outputs"]
    assert "obsm/rheon_velocity_left" in outputs
    assert "uns/rheon_velocity_right" in outputs
