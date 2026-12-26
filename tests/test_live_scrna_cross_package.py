"""Live cross-package scRNA-seq tests for panbiota.run_scrna.

Covers three multi-donor handoff properties raised in Issue #1:
  1. Five-seed unpaired case-control DE power parity between pb.run_scrna and standalone isocline.de
     (with a non-vacuous minimum detection floor on standalone Isocline).
  2. Shuffled-donor null calibration across DE, DA, and donor-split GRN in pb.run_scrna.
  3. Insufficient-donor (0 residual df) reporting of inference_status='unavailable' and
     n_sig_fdr05=None through pb.run_scrna, preserved across .h5ad round-trip.

One check on data that hold real DE and DA effects:
  4. Renaming donors changes no call, and exchanging the two conditions only mirrors the effects.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import panbiota as pb
from panbiota import schema

_N_TYPES = 4
_TFS = [f"G{i:03d}" for i in range(8)]


def _has(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _simulate_multi_donor_scrna(
    seed: int,
    *,
    design: str = "separate",
    donors: int = 8,
    cells_per_sample: int = 150,
    genes: int = 300,
    de_fold: float = 1.0,
    n_de_genes: int = 15,
    donor_sd: float = 0.25,
    sample_sd: float = 0.10,
    mix_conc: float = 20.0,
    disp: float = 0.2,
    depth: float = 1500.0,
) -> ad.AnnData:
    """Simulate multi-donor raw-count scRNA-seq with donor gene shifts and cell-type mix variation."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(0.8, 1.0, size=genes) + 0.05
    prof = np.tile(base, (_N_TYPES, 1))
    for k in range(_N_TYPES):
        m = slice(30 + 25 * k, 30 + 25 * k + 25)
        prof[k, m] *= rng.uniform(3.0, 6.0, 25)
    prof /= prof.sum(axis=1, keepdims=True)

    gene_names = np.array([f"G{i:03d}" for i in range(genes)])
    de_idx = (
        rng.choice(np.arange(30 + 25 * _N_TYPES, genes), n_de_genes, replace=False)
        if de_fold != 1.0
        else np.array([], dtype=int)
    )

    if design == "separate":
        labels = rng.permutation(np.repeat(["a", "b"], donors // 2))
        samples = [(d, str(labels[d])) for d in range(donors)]
    elif design == "paired":
        samples = [(d, c) for d in range(donors) for c in ("a", "b")]
    else:
        raise ValueError(f"Unsupported design: {design!r}")

    donor_shift = np.exp(rng.normal(0.0, donor_sd, size=(donors, genes)))
    donor_mix = rng.dirichlet(np.full(_N_TYPES, mix_conc / _N_TYPES) * 2.0, size=donors)

    blocks, obs_rows = [], []
    for d, cond in samples:
        mix = rng.dirichlet(donor_mix[d] * mix_conc)
        shift = donor_shift[d] * np.exp(rng.normal(0.0, sample_sd, genes))
        if cond == "b" and de_fold != 1.0:
            shift = shift.copy()
            shift[de_idx] *= de_fold
        types = rng.choice(_N_TYPES, cells_per_sample, p=mix)
        lib = depth * np.exp(rng.normal(0.0, 0.35, cells_per_sample))
        mu = prof[types] * shift[None, :]
        mu = mu / mu.sum(axis=1, keepdims=True) * lib[:, None]
        lam = rng.gamma(1.0 / disp, mu * disp)
        blocks.append(rng.poisson(lam))
        obs_rows.extend((f"d{d}", cond, f"T{t}") for t in types)

    X = np.vstack(blocks).astype(np.float32)
    obs = pd.DataFrame(
        obs_rows,
        columns=["donor", "condition", "cell_type"],
        index=[f"c{i}" for i in range(len(obs_rows))],
    )
    for col in obs.columns:
        obs[col] = obs[col].astype("category")
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=gene_names))
    adata.uns["truth"] = {
        "de_genes": list(gene_names[de_idx]),
        "de_fold": float(de_fold),
        "design": design,
        "seed": int(seed),
    }
    return adata


def _planted_called(table: pd.DataFrame, var_names: pd.Index, truth: list[str]) -> int:
    q = table.set_index("gene").loc[list(var_names), "padj"].to_numpy()
    return int((np.isin(np.asarray(var_names), truth) & (q < 0.05)).sum())


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline"),
    reason="Live scRNA backends (including isocline) not installed",
)
def test_live_run_scrna_case_control_de_power_parity_5_seeds():
    """Five-seed unpaired case-control DE: pb.run_scrna matches standalone isocline.de power."""
    import isocline

    chain_hits: list[int] = []
    alone_hits: list[int] = []
    de_hists: list[dict] = []
    for seed in range(5):
        adata = _simulate_multi_donor_scrna(seed, design="separate", de_fold=2.0)
        truth = adata.uns["truth"]["de_genes"]

        res_alone = isocline.de(
            adata.copy(),
            donor_key="donor",
            formula="~ condition",
            contrast="condition",
            basis="auto",
            backend="auto",
        )
        alone_hits.append(_planted_called(res_alone.table, adata.var_names, truth))

        out = pb.run_scrna(
            adata.copy(),
            condition="condition",
            donor="donor",
            run_grn=False,
            device="cpu",
            seed=0,
        )
        chain_hits.append(_planted_called(out.uns["panbiota_de"], adata.var_names, truth))
        de_hists.append([h for h in schema.get_history(out) if h["step"] == "de"][-1])

    # Guard against vacuous passes where neither standalone Isocline nor the chain detects anything.
    assert sum(alone_hits) >= 15, f"Standalone Isocline detected too few planted genes: {alone_hits}"
    assert sum(chain_hits) >= 0.75 * sum(alone_hits), (
        f"pb.run_scrna lost planted DE power vs standalone Isocline: chain={chain_hits} vs alone={alone_hits}"
    )
    assert chain_hits == alone_hits, (
        f"pb.run_scrna(de_basis='auto') should match standalone isocline.de per seed: chain={chain_hits} vs alone={alone_hits}"
    )
    for de_hist in de_hists:
        assert de_hist["inputs"]["basis"] == "within_donor_pca"
        assert de_hist["meta"]["inference_status"] == "completed"


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline", "nomos"),
    reason="Live scRNA backends (including isocline and nomos) not installed",
)
def test_live_run_scrna_shuffled_donor_null_calibration():
    """Donor-heterogeneous null (no condition effect): DE/DA stay calibrated and GRN forwards split_key."""
    de_any_runs = 0
    da_any_runs = 0
    total_de_fp = 0
    for seed in range(10, 15):
        adata = _simulate_multi_donor_scrna(seed, design="separate", de_fold=1.0)
        out = pb.run_scrna(
            adata,
            condition="condition",
            donor="donor",
            tfs=_TFS,
            device="cpu",
            seed=0,
        )
        hist = {h["step"]: h for h in schema.get_history(out)}
        assert hist["de"]["meta"]["inference_status"] == "completed"
        assert isinstance(hist["de"]["meta"]["n_sig_fdr05"], int)
        assert hist["grn"]["inputs"]["split_key"] == "donor"

        n_de = int(hist["de"]["meta"]["n_sig_fdr05"])
        n_da = int(hist["da"]["meta"]["n_sig_cells"])
        total_de_fp += n_de
        if n_de > 0:
            de_any_runs += 1
        if n_da > 0:
            da_any_runs += 1

    # Across 5 independent null seeds at nominal alpha=0.05, false positive calls should remain rare.
    assert de_any_runs <= 2, f"Too many null runs with false DE calls: {de_any_runs}/5 (total genes={total_de_fp})"
    assert total_de_fp <= 5, f"Excessive false DE genes across 5 null runs: {total_de_fp}"
    assert da_any_runs <= 2, f"Too many null runs with false DA calls: {da_any_runs}/5"


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "isocline"),
    reason="Live scRNA backends (including isocline) not installed",
)
def test_live_run_scrna_insufficient_donors_reports_unavailable(tmp_path: Path):
    """Two-donor unpaired design (0 residual df) through pb.run_scrna marks DE as unavailable, not 0 hits."""
    adata = _simulate_multi_donor_scrna(0, design="separate", donors=2, de_fold=2.0)
    out = pb.run_scrna(
        adata,
        condition="condition",
        donor="donor",
        run_traj=False,
        run_da=False,
        run_de=True,
        run_grn=False,
        device="cpu",
        seed=0,
    )
    de_hist = [h for h in schema.get_history(out) if h["step"] == "de"][-1]
    assert de_hist["meta"]["inference_status"] == "unavailable"
    assert de_hist["meta"]["n_sig_fdr05"] is None

    h5_path = tmp_path / "insufficient_donors.h5ad"
    schema.write_h5ad(out, h5_path)
    reloaded = ad.read_h5ad(h5_path)
    de_hist_reloaded = [h for h in schema.get_history(reloaded) if h["step"] == "de"][-1]
    assert de_hist_reloaded["meta"]["inference_status"] == "unavailable"
    assert de_hist_reloaded["meta"]["n_sig_fdr05"] is None


def _simulate_real_effects(seed: int) -> ad.AnnData:
    """Planted 3x DE genes, and T0 enriched in "b" by dropping four fifths of its other cells.

    ``mix_conc=200`` keeps donor-to-donor composition noise small, so the DA effect is found on every seed tried.
    """
    a = _simulate_multi_donor_scrna(seed, design="separate", de_fold=3.0, mix_conc=200.0)
    keep = np.random.default_rng(seed).random(a.n_obs) < 1 / 5
    return a[keep | (a.obs["condition"] == "a") | (a.obs["cell_type"] == "T0")].copy()


def _calls(a: ad.AnnData) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """DE calls by gene, DA calls by cell, and the DE table by gene."""
    table = a.uns[schema.DE_UNS_KEY].set_index("gene").loc[a.var_names]
    return table["padj"] < 0.05, a.obs[schema.DA_SIG_KEY].astype(bool), table


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "isocline", "nomos"),
    reason="Live scRNA backends (including isocline and nomos) not installed",
)
def test_live_run_scrna_donor_names_and_condition_swap():
    """Renamed donors (sort order reversed) keep every call; swapped conditions flip only the signs."""
    base = _simulate_real_effects(6)
    renamed, swapped = base.copy(), base.copy()
    renamed.obs["donor"] = [f"p{9 - int(d[1:])}" for d in base.obs["donor"]]
    swapped.obs["condition"] = ["b" if c == "a" else "a" for c in base.obs["condition"]]
    outs = [
        pb.run_scrna(a, condition="condition", donor="donor", tfs=_TFS, device="cpu", seed=0)
        for a in (base, renamed, swapped)
    ]
    de, da, table = _calls(outs[0])
    assert de.sum() >= 3 and da.sum() >= 50  # Not vacuous: there are calls to lose.
    status = [{h["step"]: h.get("meta", {}).get("inference_status") for h in schema.get_history(o)} for o in outs]
    assert status[0] == status[1] == status[2]
    for out, sign in ((outs[1], 1), (outs[2], -1)):
        de_i, da_i, table_i = _calls(out)
        pd.testing.assert_series_equal(de_i, de)
        pd.testing.assert_series_equal(da_i, da)
        np.testing.assert_allclose(sign * table_i["log2fc"], table["log2fc"], atol=0.01)
        np.testing.assert_allclose(sign * out.obs[schema.DA_LFC_KEY], outs[0].obs[schema.DA_LFC_KEY], atol=0.01)
