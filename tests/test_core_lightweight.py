"""Lightweight core tests: import speed, lazy isolation, schema/H5AD provenance, doctor & CLI."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import panbiota as pb
from panbiota import CORE_TOOLS, TOOLS, MissingBackendError
from panbiota._doctor import collect_doctor_report, format_doctor_table
from panbiota.cli import main as cli_main
from panbiota import schema


def test_import_speed_and_lazy_isolation():
    """Fresh `import panbiota` must complete in < 0.15s with zero warnings and zero heavy imports."""
    code = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import panbiota as pb; "
        "dt = time.perf_counter() - t0; "
        "heavy = [m for m in ('anndata', 'scipy', 'pandas', 'torch', 'meniscus', 'meridian', "
        "'fissure', 'rheon', 'fulcrum', 'nomos', 'solstice', 'parallax', 'isocline', "
        "'intaglio', 'vernier', 'weft', 'chiasm', 'cladon', 'scansion', 'carina', 'orrery', 'panbiota.trio', 'panbiota._pbx') "
        "if m in sys.modules]; "
        "print(f'{dt:.4f}|{pb.__version__}|{heavy}')"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    dt_str, ver, heavy_str = proc.stdout.strip().split("|")
    assert float(dt_str) < 0.15, f"Import took {dt_str}s (>= 0.15s)"
    assert ver == pb.__version__
    assert heavy_str == "[]", f"Unexpected eager imports: {heavy_str}"


def test_registry_has_16_core_tools_plus_orrery():
    assert len(CORE_TOOLS) == 16
    assert len(TOOLS) == 22
    assert all(t.pypi_live for t in TOOLS)
    non_core = [t for t in TOOLS if not t.core]
    assert {t.dist_name for t in non_core} == {"septum", "solvus", "apsidal", "littoral", "cupella", "orrery-sc"}


def test_missing_backend_error_is_crisp():
    fn = pb.assemble_genome
    err = ModuleNotFoundError("No module named 'carina'", name="carina")
    with mock.patch("panbiota._registry.importlib.import_module", side_effect=err):
        with pytest.raises(MissingBackendError) as exc_info:
            fn("reads.fq", "out.fa")
    msg = str(exc_info.value)
    assert "carina-asm" in msg
    assert "pip install carina-asm" in msg
    assert 'pip install "panbiota[genomics]"' in msg
    assert isinstance(exc_info.value, ImportError)


def test_transitive_import_error_not_masked_as_missing_backend():
    fn = pb.pp
    err = ModuleNotFoundError("No module named 'broken_transitive_dep'", name="broken_transitive_dep")
    with mock.patch("panbiota._registry.importlib.util.find_spec", return_value=object()):
        with mock.patch("panbiota._registry.importlib.import_module", side_effect=err):
            with pytest.raises(ModuleNotFoundError) as exc_info:
                fn(None)
    assert not isinstance(exc_info.value, MissingBackendError)


def test_schema_resolvers_and_h5ad_provenance_roundtrip(tmp_path: Path):
    X = np.array([[1, 0, 3], [0, 2, 1], [4, 1, 0]], dtype=np.float32)
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame({"batch": ["a", "a", "b"]}, index=["c0", "c1", "c2"]),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    layer = schema.ensure_counts_layer(adata)
    assert layer == "counts"
    assert "counts" in adata.layers

    assert schema.resolve_latent(adata) == "X"
    adata.obsm["X_pca"] = np.ones((3, 2), dtype=np.float32)
    assert schema.resolve_latent(adata) == "X_pca"
    adata.obsm["X_meniscus"] = np.ones((3, 2), dtype=np.float32)
    assert schema.resolve_latent(adata) == "X_meniscus"
    adata.obsm["X_panbiota"] = np.ones((3, 2), dtype=np.float32)
    assert schema.resolve_latent(adata) == "X_panbiota"

    schema.record_step(
        adata,
        step="pp",
        package="meniscus-sc",
        version="0.5.0",
        inputs={"batch_key": "batch", "layer": "counts"},
        outputs=["obsm/X_panbiota", "layers/panbiota_clean"],
        elapsed_s=0.123,
        slots_written={"latent": "obsm/X_panbiota"},
    )
    schema.record_step(
        adata,
        step="embed",
        package="meridian-embed",
        version="0.6.0",
        inputs={"use_rep": "X_panbiota"},
        outputs=["obsm/X_meridian"],
        elapsed_s=0.045,
        slots_written={"embedding": "obsm/X_meridian"},
    )

    h5_path = tmp_path / "roundtrip.h5ad"
    adata.write_h5ad(h5_path)
    reloaded = ad.read_h5ad(h5_path)

    hist = schema.get_history(reloaded)
    assert [h["step"] for h in hist] == ["pp", "embed"]
    assert hist[0]["package"] == "meniscus-sc"
    assert hist[1]["package"] == "meridian-embed"
    summary = schema.summarize_anndata(reloaded)
    assert summary["n_history_steps"] == 2
    assert "X_panbiota" in summary["obsm"]


def test_doctor_and_cli(capsys, tmp_path: Path):
    report = collect_doctor_report(check_accel=False)
    assert report["total_core"] == 16
    assert len(report["tools"]) == 22
    table = format_doctor_table(report)
    assert "PANBIOTA" in table
    assert "Meniscus" in table
    assert "Carina" in table

    rc = cli_main(["doctor", "--json", "--no-accel"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_core"] == 16

    adata = ad.AnnData(X=np.ones((4, 3), dtype=np.float32))
    schema.record_step(
        adata,
        step="pp",
        package="meniscus-sc",
        version="0.5.0",
        inputs={},
        outputs=["obsm/X_panbiota"],
        elapsed_s=0.01,
    )
    p = tmp_path / "sample.h5ad"
    adata.write_h5ad(p)
    rc_info = cli_main(["info", str(p), "--json"])
    assert rc_info == 0
    info_json = json.loads(capsys.readouterr().out)
    assert info_json["n_obs"] == 4
    assert info_json["n_history_steps"] == 1


def test_schema_write_h5ad_handles_nullable_strings_and_restores_setting(tmp_path: Path):
    """schema.write_h5ad must succeed on nullable string arrays where plain write_h5ad fails, and restore settings."""
    idx = [f"c{i}" for i in range(4)]
    adata = ad.AnnData(
        X=np.ones((4, 3), dtype=np.float32),
        obs=pd.DataFrame(
            {"label": pd.Series(["c0_val", "c1_val", None, "c3_val"], index=idx, dtype="string")},
            index=idx,
        ),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    adata.uns["nullable_names"] = pd.array(["a", None, "b"], dtype="string")

    settings = getattr(ad, "settings", None)
    has_flag = settings is not None and hasattr(settings, "allow_write_nullable_strings")
    prev = getattr(settings, "allow_write_nullable_strings", None) if has_flag else None
    try:
        if has_flag:
            settings.allow_write_nullable_strings = False
            # Confirm plain adata.write_h5ad fails under this setting so the test is non-vacuous.
            with pytest.raises(Exception, match="allow_write_nullable_strings"):
                adata.write_h5ad(tmp_path / "plain_fail.h5ad")
        out_p = tmp_path / "nullable_str.h5ad"
        schema.write_h5ad(adata, out_p)
        assert out_p.is_file()
        if has_flag:
            assert settings.allow_write_nullable_strings is False
        reloaded = ad.read_h5ad(out_p)
        assert reloaded.shape == (4, 3)
    finally:
        if has_flag:
            settings.allow_write_nullable_strings = prev


def test_doctor_reports_needs_cpp_compiler_without_binary_or_cxx():
    from panbiota._doctor import _probe_tool_accel

    spec = pb.TOOLS_BY_KEY["assemble_genome"]
    fake_pkg = mock.MagicMock(submodule_search_locations=[])
    with mock.patch("panbiota._doctor.importlib.util.find_spec", return_value=fake_pkg), \
         mock.patch("panbiota._doctor.shutil.which", return_value=None), \
         mock.patch.dict("os.environ", {}, clear=True):
        assert _probe_tool_accel(spec, "CPU") == "needs C++ compiler"
