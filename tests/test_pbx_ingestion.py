"""Tests for native zero-dependency PBX1 v1 (.pbx) ingestion and pass-through across PANBIOTA."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
from unittest import mock
import zlib

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import panbiota as pb
from panbiota import PbxError, PbxReader, schema
from panbiota._pbx import CODEC_DEFLATE, CODEC_NONE, CODEC_ZSTD, ESCAPE, HEADER, MAGIC, VERSION
from panbiota.cli import main as cli_main


# ---------------------------------------------------------------------------
# Pure-stdlib PBX1 v1 writer for deterministic 0-ULP contract tests
# ---------------------------------------------------------------------------

def _deflate_raw(raw: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(raw) + co.flush()


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()


def _encode_shard(mat_csr_or_csc, *, lut_map: dict[float, int], width: int) -> bytes:
    indptr = mat_csr_or_csc.indptr
    indices = mat_csr_or_csc.indices
    data = mat_csr_or_csc.data.astype(np.float32, copy=False)
    n_rows = mat_csr_or_csc.shape[0]
    sizes = np.diff(indptr).astype("<u4")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx_u = indices.astype(dt, copy=False)
    gaps = np.empty_like(idx_u)
    if idx_u.size:
        gaps[0] = idx_u[0]
        if idx_u.size > 1:
            gaps[1:] = idx_u[1:] - idx_u[:-1]
    codes = np.empty(data.size, dtype=np.uint8)
    escapes: list[float] = []
    for i, val in enumerate(data):
        fv = float(val)
        if fv in lut_map:
            codes[i] = lut_map[fv]
        else:
            codes[i] = ESCAPE
            escapes.append(fv)
    parts = [_shuffle(sizes), _shuffle(gaps), codes.tobytes()]
    if escapes:
        parts.append(_shuffle(np.asarray(escapes, dtype="<f4")))
    return b"".join(parts)


def _write_pbx(
    path: Path,
    X: sp.csr_matrix,
    *,
    barcodes: list[str],
    gene_ids: list[str],
    gene_names: list[str] | None = None,
    obs_cat: dict[str, tuple[list[str], list[int]]] | None = None,
    obs_num: dict[str, np.ndarray] | None = None,
    spatial: np.ndarray | None = None,
    xy: np.ndarray | None = None,
    latent: np.ndarray | None = None,
    svg: tuple[np.ndarray, list[str]] | None = None,
    meta: dict[str, object] | None = None,
    cell_codec: int = CODEC_DEFLATE,
    n_cell_chunks: int = 2,
    n_gene_shards: int = 2,
) -> Path:
    X_csr = X.tocsr().astype(np.float32)
    X_csc = X_csr.tocsc()
    n_cells, n_genes = X_csr.shape
    gene_names = gene_names if gene_names is not None else list(gene_ids)

    lut_vals = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype="<f4")
    lut_map = {float(v): i for i, v in enumerate(lut_vals)}

    payload = bytearray()
    blocks: list[dict[str, object]] = []

    def add_block(name: str, arrays_spec: list[tuple[str, str, list[int], bytes, str | None]], extra: dict | None = None):
        raw = bytearray()
        specs = []
        for aname, adtype, ashape, abytes, afilter in arrays_spec:
            at = len(raw)
            raw.extend(abytes)
            sp_d: dict[str, object] = {"name": aname, "dtype": adtype, "shape": ashape, "filter": afilter or "none", "at": at, "bytes": len(abytes)}
            specs.append(sp_d)
        raw_bytes = bytes(raw)
        packed = _deflate_raw(raw_bytes)
        off = len(payload)
        payload.extend(packed)
        blk: dict[str, object] = {
            "name": name,
            "offset": off,
            "size": len(packed),
            "raw": len(raw_bytes),
            "codec": CODEC_DEFLATE,
            "crc": zlib.crc32(packed) & 0xFFFFFFFF,
            "arrays": specs,
        }
        if extra:
            blk.update(extra)
        blocks.append(blk)

    add_block("cell/barcode", [("barcode", "utf8", [n_cells], "\n".join(barcodes).encode("utf-8"), None)])
    add_block("gene/id", [("gene_id", "utf8", [n_genes], "\n".join(gene_ids).encode("utf-8"), None)])
    add_block("gene/name", [("gene_name", "utf8", [n_genes], "\n".join(gene_names).encode("utf-8"), None)])

    if obs_cat:
        for col, (cats, codes) in obs_cat.items():
            c_arr = np.asarray(codes, dtype="<u2")
            add_block(
                f"cell/{col}",
                [(col, "u16", [n_cells], _shuffle(c_arr), "shuffle")],
                extra={"categories": list(cats)},
            )
    if obs_num:
        for col, vals in obs_num.items():
            v_arr = np.asarray(vals, dtype="<f4")
            add_block(f"cell/{col}", [(col, "f32", [n_cells], _shuffle(v_arr), "shuffle")])
    if spatial is not None:
        sp_arr = np.asarray(spatial, dtype="<f4")
        add_block("cell/spatial", [("spatial", "f32", list(sp_arr.shape), _shuffle(sp_arr), "shuffle")])
    if xy is not None:
        xy_arr = np.asarray(xy, dtype="<f4")
        add_block("cell/xy", [("xy", "f32", list(xy_arr.shape), _shuffle(xy_arr), "shuffle")])
    if latent is not None:
        lat_arr = np.asarray(latent, dtype="<f4")
        add_block("latent", [("latent", "f32", list(lat_arr.shape), _shuffle(lat_arr), "shuffle")])
    if svg is not None:
        qval, cats = svg
        uniq_cats = sorted(set(cats))
        cat_to_code = {c: i for i, c in enumerate(uniq_cats)}
        q_arr = np.asarray(qval, dtype="<f8")
        c_arr = np.asarray([cat_to_code[c] for c in cats], dtype="|u1")
        add_block(
            "gene/svg",
            [
                ("qval", "f64", [n_genes], _shuffle(q_arr), "shuffle"),
                ("category", "u8", [n_genes], c_arr.tobytes(), None),
            ],
            extra={"categories": uniq_cats},
        )

    def compress_chunk(raw_b: bytes, codec: int) -> bytes:
        if codec == CODEC_NONE:
            return raw_b
        if codec == CODEC_DEFLATE:
            return _deflate_raw(raw_b)
        if codec == CODEC_ZSTD:
            try:
                from compression import zstd as _py_zstd
                return _py_zstd.compress(raw_b)
            except Exception:
                import zstandard
                return zstandard.ZstdCompressor().compress(raw_b)
        raise ValueError(codec)

    # Cell chunks
    c_starts = sorted({int(round(i * n_cells / n_cell_chunks)) for i in range(n_cell_chunks + 1)})
    c_offs, c_sizes, c_raws, c_crcs, c_vals = [], [], [], [], []
    for a, b in zip(c_starts[:-1], c_starts[1:]):
        sub = X_csr[a:b]
        raw_b = _encode_shard(sub, lut_map=lut_map, width=2)
        packed = compress_chunk(raw_b, cell_codec)
        c_offs.append(len(payload))
        c_sizes.append(len(packed))
        c_raws.append(len(raw_b))
        c_crcs.append(zlib.crc32(packed) & 0xFFFFFFFF)
        c_vals.append(int(sub.nnz))
        payload.extend(packed)

    # Gene shards (always deflate-raw per spec so zero-dep fallback works without zstandard)
    g_starts = sorted({int(round(i * n_genes / n_gene_shards)) for i in range(n_gene_shards + 1)})
    g_offs, g_sizes, g_raws, g_crcs, g_vals = [], [], [], [], []
    for a, b in zip(g_starts[:-1], g_starts[1:]):
        sub_t = X_csc[:, a:b].T.tocsr()
        raw_b = _encode_shard(sub_t, lut_map=lut_map, width=4)
        packed = _deflate_raw(raw_b)
        g_offs.append(len(payload))
        g_sizes.append(len(packed))
        g_raws.append(len(raw_b))
        g_crcs.append(zlib.crc32(packed) & 0xFFFFFFFF)
        g_vals.append(int(sub_t.nnz))
        payload.extend(packed)

    directory = {
        "meta": dict(meta or {"dataset": "toy_pbx", "modality": "rna"}),
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(lut_vals.tobytes()).decode("ascii"),
            "cells": {
                "start": c_starts,
                "offset": c_offs,
                "size": c_sizes,
                "raw": c_raws,
                "crc": c_crcs,
                "values": c_vals,
                "index_width": 2,
                "codec": cell_codec,
            },
            "genes": {
                "start": g_starts,
                "offset": g_offs,
                "size": g_sizes,
                "raw": g_raws,
                "crc": g_crcs,
                "values": g_vals,
                "index_width": 4,
                "codec": CODEC_DEFLATE,
            },
        },
    }
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_offset = HEADER.size
    data_offset = dir_offset + len(dir_packed)
    file_length = data_offset + len(payload)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF

    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC,
        VERSION,
        64,
        0,
        n_cells,
        n_genes,
        dir_offset,
        len(dir_packed),
        len(dir_raw),
        dir_crc,
        data_offset,
        file_length,
        data_offset,
    )
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    header_bytes = hdr_wo_crc + struct.pack("<I", hdr_crc)
    assert len(header_bytes) == 64

    path.write_bytes(header_bytes + dir_packed + bytes(payload))
    return path


def _make_sample_pbx(tmp_path: Path, name: str = "sample.pbx", *, atac: bool = False) -> tuple[Path, sp.csr_matrix]:
    rng = np.random.default_rng(7)
    n_cells, n_genes = 16, 6
    dense = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)
    # Include arbitrary non-LUT float values to exercise ESCAPE=255 path
    dense[0, 0] = 123.5
    dense[7, 4] = 987.25
    dense[15, 5] = 0.0
    X = sp.csr_matrix(dense)
    barcodes = [f"cell_{i}" for i in range(n_cells)]
    gene_ids = [f"chr1:{1000 * (j + 1)}-{1000 * (j + 1) + 500}" for j in range(n_genes)] if atac else [f"G{j}" for j in range(n_genes)]
    spatial = rng.uniform(0, 100, size=(n_cells, 2)).astype(np.float32)
    xy = rng.normal(size=(n_cells, 2)).astype(np.float32)
    latent = rng.normal(size=(n_cells, 4)).astype(np.float32)
    p = _write_pbx(
        tmp_path / name,
        X,
        barcodes=barcodes,
        gene_ids=gene_ids,
        obs_cat={
            "donor": (["d0", "d1", "d2", "d3"], [i % 4 for i in range(n_cells)]),
            "condition": (["ctrl", "stim"], [0 if i < 8 else 1 for i in range(n_cells)]),
            "batch": (["b0", "b1"], [i % 2 for i in range(n_cells)]),
        },
        obs_num={"score": np.linspace(0.0, 1.0, n_cells, dtype=np.float32)},
        spatial=spatial,
        xy=xy,
        latent=latent,
        svg=(np.linspace(0.01, 0.5, n_genes, dtype=np.float32), ["high"] * 3 + ["ns"] * 3),
        meta={"dataset": "unit_pbx", "n_donors": 4},
    )
    return p, X


# ---------------------------------------------------------------------------
# 1. Reader fidelity, CRC-32 checks, fallback, HTTP Range, and schema helpers
# ---------------------------------------------------------------------------

def test_pbx_reader_bit_exact_counts_fallback_and_dict_parity(tmp_path: Path):
    pbx_path, X_true = _make_sample_pbx(tmp_path)

    assert pb.is_pbx_source(pbx_path)
    assert pb.is_pbx_source(str(pbx_path))
    assert pb.is_pbx_source("https://example.org/atlas.pbx?token=xyz")
    assert not pb.is_pbx_source(tmp_path / "other.h5ad")
    assert not pb.is_pbx_source(None)

    # Extensionless file detected via PBX1 magic bytes
    magic_only = tmp_path / "mystery_blob"
    magic_only.write_bytes(pbx_path.read_bytes())
    assert pb.is_pbx_source(magic_only)

    with PbxReader(pbx_path) as r:
        assert pb.is_pbx_source(r)
        X_cells = r.read_counts_csr(force_gene_fallback=False)
        X_genes = r.read_counts_csr(force_gene_fallback=True)
        # 0-ULP bit-exact parity across both cell-chunk and deflate-raw gene-shard decoders
        np.testing.assert_array_equal(X_cells.toarray(), X_true.toarray())
        np.testing.assert_array_equal(X_genes.toarray(), X_true.toarray())
        # Open PbxReader pass-through via pb.read_pbx must not close caller's handle
        ad_from_reader = pb.read_pbx(r)
        assert ad_from_reader.shape == X_true.shape
        assert r.n_cells == 16

    ad_loaded = pb.read_pbx(pbx_path)
    d_loaded = pb.read_pbx(pbx_path, as_anndata=False)
    assert isinstance(ad_loaded, ad.AnnData)
    assert isinstance(d_loaded, dict)
    np.testing.assert_array_equal(ad_loaded.X.toarray(), X_true.toarray())
    np.testing.assert_array_equal(d_loaded["X"].toarray(), X_true.toarray())
    assert list(ad_loaded.obs["donor"].astype(str)) == [f"d{i % 4}" for i in range(16)]
    assert "spatial" in ad_loaded.obsm and ad_loaded.obsm["spatial"].shape == (16, 2)
    assert "X_meridian" in ad_loaded.obsm and ad_loaded.obsm["X_meridian"].shape == (16, 2)
    assert "X_latent" in ad_loaded.obsm and ad_loaded.obsm["X_latent"].shape == (16, 4)
    assert ad_loaded.uns["pbx"]["dataset"] == "unit_pbx"
    assert list(ad_loaded.var["svg_category"].astype(str)) == ["high", "high", "high", "ns", "ns", "ns"]
    assert list(d_loaded["var"]["svg_category"]) == ["high", "high", "high", "ns", "ns", "ns"]

    # Schema resolves PBX latent and embedding keys automatically
    assert schema.resolve_latent(ad_loaded) == "X_latent"
    assert schema.resolve_embedding(ad_loaded) == "X_meridian"

    # Unified pb.read handles .pbx, .h5ad, and AnnData seamlessly
    h5_path = tmp_path / "copy.h5ad"
    schema.write_h5ad(ad_loaded, h5_path)
    assert pb.read(pbx_path).shape == (16, 6)
    assert pb.read(h5_path).shape == (16, 6)
    assert pb.read(ad_loaded) is ad_loaded

    # Metadata-only load (load_counts=False)
    meta_only = pb.read_pbx(pbx_path, load_counts=False)
    assert meta_only.X is None
    assert meta_only.shape == (16, 6)


def test_pbx_crc_corruption_and_invalid_inputs_raise_pbx_error(tmp_path: Path):
    pbx_path, _ = _make_sample_pbx(tmp_path)
    raw = bytearray(pbx_path.read_bytes())

    # 1. Wrong magic
    bad_magic = tmp_path / "bad_magic.pbx"
    bad_magic.write_bytes(b"NOTPBX1!" + bytes(raw[8:]))
    with pytest.raises(PbxError, match="Not a PBX v1 file"):
        pb.read_pbx(bad_magic)

    # 2. Header CRC-32 mismatch
    bad_hdr = tmp_path / "bad_hdr.pbx"
    b = bytearray(raw)
    b[63] ^= 0xFF
    bad_hdr.write_bytes(bytes(b))
    with pytest.raises(PbxError, match="header CRC-32"):
        pb.read_pbx(bad_hdr)

    # 3. Directory CRC-32 mismatch
    bad_dir = tmp_path / "bad_dir.pbx"
    b = bytearray(raw)
    b[64] ^= 0xFF
    bad_dir.write_bytes(bytes(b))
    with pytest.raises(PbxError, match="directory CRC-32"):
        pb.read_pbx(bad_dir)

    # 4. Payload block / chunk CRC-32 mismatch
    bad_blk = tmp_path / "bad_blk.pbx"
    b = bytearray(raw)
    b[-1] ^= 0xFF
    bad_blk.write_bytes(bytes(b))
    with PbxReader(bad_blk) as r:
        with pytest.raises(PbxError, match="CRC-32 mismatch"):
            r.read_counts_csr(force_gene_fallback=True)


def test_pbx_http_range_url_streaming(tmp_path: Path):
    pbx_path, X_true = _make_sample_pbx(tmp_path)
    blob = pbx_path.read_bytes()

    class RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", rng_hdr)
                assert m is not None
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else len(blob) - 1
                chunk = blob[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/{len(blob)}")
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), RangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"HTTP://127.0.0.1:{port}/remote_atlas.pbx"
        assert pb.is_pbx_source(url)
        loaded = pb.read(url)
        np.testing.assert_array_equal(loaded.X.toarray(), X_true.toarray())
        assert loaded.uns["pbx"]["dataset"] == "unit_pbx"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


# ---------------------------------------------------------------------------
# 2. Composed PANBIOTA stack pass-through (sc wrappers, pipelines, explore, CLI)
# ---------------------------------------------------------------------------

def _make_fake_backends():
    class FakeMeniscus:
        def __init__(self, device="auto", seed=0):
            self.device = device
            self.seed = seed

        def fit_transform(self, target, **kwargs):
            n = target.n_obs
            target.obsm["X_meniscus"] = np.ones((n, 4), dtype=np.float32)
            target.layers["meniscus_clean"] = target.X.copy()
            target.obs["meniscus_doublet_prob"] = np.full(n, 0.05, dtype=np.float32)
            target.obs["meniscus_ambient_fraction"] = np.full(n, 0.02, dtype=np.float32)
            target.uns["meniscus"] = {"K_raw": 4, "has_latent_structure": True}
            return target

    fake_meniscus = SimpleNamespace(Meniscus=FakeMeniscus)

    def fake_embed(target, *, key_added="X_meridian", return_model=False, **kwargs):
        target.obsm[key_added] = np.zeros((target.n_obs, 2), dtype=np.float32)
        return (target, SimpleNamespace()) if return_model else target

    fake_meridian = SimpleNamespace(embed_anndata=fake_embed)

    def fake_cluster(target, *, key_added="panbiota_cluster", **kwargs):
        target.obs[key_added] = pd.Categorical(["0" if i < target.n_obs // 2 else "1" for i in range(target.n_obs)])
        target.uns[key_added] = {"n_clusters": 2}
        return target

    fake_fissure = SimpleNamespace(tl=SimpleNamespace(fissure=fake_cluster))

    def fake_traj(target, **kwargs):
        target.obs["rheon_pseudotime"] = np.linspace(0.0, 1.0, target.n_obs, dtype=np.float32)
        target.uns["rheon"] = {"summary": {"abstained": False, "components": {"0": {"orientation_identifiable": True}}}}
        return target, SimpleNamespace()

    fake_rheon = SimpleNamespace(fit_anndata=fake_traj)

    def fake_da_fit(target, **kwargs):
        target.obs["fulcrum_da_lfc"] = np.zeros(target.n_obs, dtype=np.float32)
        target.obs["fulcrum_da_fdr"] = np.ones(target.n_obs, dtype=np.float32)
        target.obs["fulcrum_da_sig"] = np.zeros(target.n_obs, dtype=bool)
        return SimpleNamespace(
            contrast_name="condition",
            da_sig=target.obs["fulcrum_da_sig"].to_numpy(),
            n_leaves=2,
            calibration_regime="exact_stratified_permutation",
            n_draws_used=16,
        )

    fake_fulcrum = SimpleNamespace(fit=fake_da_fit)

    def fake_de(target, *, block=None, **kwargs):
        tbl = pd.DataFrame(
            {"gene": list(target.var_names), "log2fc": 0.5, "se": 0.1, "padj": 0.01}
        )
        return SimpleNamespace(table=tbl, diagnostics={"mode": "within_donor_pca", "basis_used": "within_donor_pca", "d0_global": 5.0})

    def fake_bulk(**kwargs):
        return SimpleNamespace(table=pd.DataFrame({"gene": list(kwargs["gene_names"]), "padj": 0.02}), kwargs=kwargs)

    fake_isocline = SimpleNamespace(de=fake_de, bulk=fake_bulk)

    def fake_grn_fit(target, **kwargs):
        tfs = list(kwargs.get("tf_names") or target.var_names[:2])
        return SimpleNamespace(
            tf_names=tfs,
            gene_names=list(target.var_names),
            selected=np.zeros((len(tfs), target.n_vars), dtype=bool),
            to_anndata=lambda a, key="nomos": a.uns.__setitem__(key, {"ok": True}),
        )

    fake_nomos = SimpleNamespace(fit=fake_grn_fit)

    class FakeSolstice:
        def __init__(self, **kwargs):
            pass

        def fit_anndata(self, target, **kwargs):
            target.obs["solstice_domain"] = pd.Categorical(["0" if i < target.n_obs // 2 else "1" for i in range(target.n_obs)])
            target.obsm["X_solstice"] = np.ones((target.n_obs, 4), dtype=np.float32)
            target.var["solstice_svg_qval"] = np.full(target.n_vars, 0.01, dtype=np.float32)
            return target

    fake_solstice = SimpleNamespace(SOLSTICE=FakeSolstice)

    class FakeIntaglio:
        def __init__(self, **kwargs):
            pass

        def fit_tile_matrix(self, X_csr, **kwargs):
            n = X_csr.shape[0]
            return SimpleNamespace(
                embedding=np.ones((n, 3), dtype=np.float32),
                doublet_posterior=np.full(n, 0.03, dtype=np.float32),
                doublet_collision_z=np.zeros(n, dtype=np.float32),
                rank=3,
                n_input_leaves=X_csr.shape[1],
                n_selected_features=X_csr.shape[1],
                null_spectral_edge=1.0,
            )

    fake_intaglio = SimpleNamespace(Intaglio=FakeIntaglio)

    return {
        "pp": (fake_meniscus, pb.TOOLS_BY_KEY["pp"], "0.8.3"),
        "embed": (fake_meridian, pb.TOOLS_BY_KEY["embed"], "0.12.0"),
        "cluster": (fake_fissure, pb.TOOLS_BY_KEY["cluster"], "0.8.0"),
        "traj": (fake_rheon, pb.TOOLS_BY_KEY["traj"], "0.9.0"),
        "da": (fake_fulcrum, pb.TOOLS_BY_KEY["da"], "0.11.1"),
        "de": (fake_isocline, pb.TOOLS_BY_KEY["de"], "0.3.3"),
        "grn": (fake_nomos, pb.TOOLS_BY_KEY["grn"], "2.1.3"),
        "spatial": (fake_solstice, pb.TOOLS_BY_KEY["spatial"], "0.7.3"),
        "atac": (fake_intaglio, pb.TOOLS_BY_KEY["atac"], "0.4.4"),
    }


def test_all_sc_wrappers_accept_pbx_directly(tmp_path: Path):
    pbx_path, _ = _make_sample_pbx(tmp_path, "rna.pbx")
    atac_pbx, _ = _make_sample_pbx(tmp_path, "atac.pbx", atac=True)
    backends = _make_fake_backends()
    fake_solstice_io = SimpleNamespace(_is_raw_integer_counts=lambda X: True, _normalize_cp10k_log1p=lambda X: X)
    fake_solstice_pkg = SimpleNamespace(anndata_io=fake_solstice_io)

    with mock.patch("panbiota.sc.load_backend", side_effect=lambda key, caller=None: backends[key]):
        # pp (including sample_key validation and empty_adata=.pbx)
        out_pp = pb.pp(pbx_path, sample_key="batch", empty_adata=pbx_path, device="cpu")
        assert schema.LATENT_KEY in out_pp.obsm and schema.COUNTS_LAYER in out_pp.layers

        # embed / cluster / traj pick up X_latent (and X_xy) directly from .pbx!
        out_emb = pb.embed(pbx_path, device="cpu")
        assert schema.EMBED_KEY in out_emb.obsm
        assert schema.get_history(out_emb)[-1]["inputs"]["use_rep"] == "X_latent"

        out_cl = pb.cluster(pbx_path, device="cpu")
        assert schema.CLUSTER_KEY in out_cl.obs

        out_tr = pb.traj(pbx_path, device="cpu")
        assert schema.PSEUDOTIME_KEY in out_tr.obs

        # da / de / de_bulk / grn
        out_da = pb.da(pbx_path, condition="condition", donor="donor", device="cpu")
        assert schema.DA_SIG_KEY in out_da.obs

        out_de = pb.de(pbx_path, condition="condition", donor="donor", block="donor", backend="cpu")
        assert schema.DE_UNS_KEY in out_de.uns

        bulk_res = pb.de_bulk(pbx_path, None, "~ condition", "condition[T.stim]", backend="cpu")
        assert bulk_res.kwargs["counts"].shape == (16, 6)
        assert list(bulk_res.kwargs["gene_names"]) == [f"G{j}" for j in range(6)]

        out_grn = pb.grn(pbx_path, tf_names=["G0", "G1"], device="cpu")
        assert "nomos" in out_grn.uns

        # spatial & atac
        with mock.patch.dict("sys.modules", {"solstice": fake_solstice_pkg, "solstice.anndata_io": fake_solstice_io}):
            out_sp = pb.spatial(pbx_path, device="cpu")
        assert schema.SPATIAL_DOMAIN_KEY in out_sp.obs

        out_at = pb.atac(atac_pbx, device="cpu")
        assert "X_intaglio" in out_at.obsm


def test_pipelines_explore_and_cli_accept_pbx_end_to_end(tmp_path: Path, capsys):
    pbx_path, _ = _make_sample_pbx(tmp_path, "cohort.pbx")
    atac_pbx, _ = _make_sample_pbx(tmp_path, "cohort_atac.pbx", atac=True)
    backends = _make_fake_backends()
    fake_solstice_io = SimpleNamespace(_is_raw_integer_counts=lambda X: True, _normalize_cp10k_log1p=lambda X: X)
    fake_solstice_pkg = SimpleNamespace(anndata_io=fake_solstice_io)

    with mock.patch("panbiota.sc.load_backend", side_effect=lambda key, caller=None: backends[key]):
        # 1. Pipelines: run_scrna, run_spatial, run_atac
        sc_out = pb.run_scrna(pbx_path, condition="condition", donor="donor", tfs=["G0", "G1"], run_grn=True, device="cpu")
        assert [h["step"] for h in schema.get_history(sc_out)] == ["pp", "embed", "cluster", "traj", "da", "de", "grn"]

        with mock.patch.dict("sys.modules", {"solstice": fake_solstice_pkg, "solstice.anndata_io": fake_solstice_io}):
            sp_out = pb.run_spatial(pbx_path, device="cpu")
        assert [h["step"] for h in schema.get_history(sp_out)] == ["spatial", "embed"]

        at_out = pb.run_atac(atac_pbx, device="cpu")
        assert [h["step"] for h in schema.get_history(at_out)] == ["atac", "embed", "cluster"]

        # 2. pb.explore on .pbx (info without orrery, launch/build with mocked orrery, serve guard)
        exp_info = pb.explore(pbx_path, mode="info")
        assert exp_info["n_obs"] == 16 and exp_info["n_vars"] == 6

        with pytest.raises(TypeError, match="mode='serve'"):
            pb.explore(pbx_path, mode="serve")

        fake_orrery = SimpleNamespace(
            launch=mock.MagicMock(return_value="ok_launch"),
            build=mock.MagicMock(return_value=tmp_path / "bundle.orrery"),
        )
        with mock.patch("panbiota._explore.load_backend", return_value=(fake_orrery, pb.TOOLS_BY_KEY["explore"], "0.1.0")):
            assert pb.explore(pbx_path, mode="launch", open_browser=False) == "ok_launch"
            launch_kw = fake_orrery.launch.call_args.kwargs
            assert launch_kw["layout"] == "X_meridian"
            assert launch_kw["space"] == "X_latent"
            assert pb.explore(pbx_path, mode="build", out_dir=tmp_path / "orr_out") == tmp_path / "bundle.orrery"

        # 3. CLI: panbiota info / run-scrna / run-spatial directly on .pbx -> .h5ad
        assert cli_main(["info", str(pbx_path), "--json"]) == 0
        cli_info = json.loads(capsys.readouterr().out)
        assert cli_info["n_obs"] == 16 and cli_info["n_vars"] == 6

        sc_h5 = tmp_path / "cli_scrna.h5ad"
        assert cli_main(["run-scrna", str(pbx_path), "-o", str(sc_h5), "--condition", "condition", "--donor", "donor", "--device", "cpu"]) == 0
        capsys.readouterr()
        reloaded_sc = pb.read(sc_h5)
        assert [h["step"] for h in schema.get_history(reloaded_sc)] == ["pp", "embed", "cluster", "traj", "da", "de"]

        sp_h5 = tmp_path / "cli_spatial.h5ad"
        with mock.patch.dict("sys.modules", {"solstice": fake_solstice_pkg, "solstice.anndata_io": fake_solstice_io}):
            assert cli_main(["run-spatial", str(pbx_path), "-o", str(sp_h5), "--device", "cpu"]) == 0
        capsys.readouterr()
        reloaded_sp = pb.read(sp_h5)
        assert [h["step"] for h in schema.get_history(reloaded_sp)] == ["spatial", "embed"]


def test_pbx_zstd_cell_chunks_and_automatic_gene_shard_fallback(tmp_path: Path):
    """When cell chunks use ZSTD, reader decodes natively if available and falls back to deflate-raw gene shards otherwise."""
    from panbiota._pbx import _has_zstd

    if not _has_zstd():
        pytest.skip("Neither stdlib compression.zstd nor zstandard is installed")

    rng = np.random.default_rng(19)
    X = sp.csr_matrix(rng.poisson(2.0, size=(20, 8)).astype(np.float32))
    X[2, 3] = 777.5
    X[19, 0] = 0.0
    p_zstd = _write_pbx(
        tmp_path / "zstd_cohort.pbx",
        X,
        barcodes=[f"cell_{i}" for i in range(20)],
        gene_ids=[f"G{j}" for j in range(8)],
        cell_codec=CODEC_ZSTD,
    )

    # 1. Native ZSTD cell-chunk path
    ad_native = pb.read_pbx(p_zstd)
    np.testing.assert_array_equal(ad_native.X.toarray(), X.toarray())

    # 2. Automatic fallback to pure-stdlib deflate-raw gene shards when _has_zstd() is False
    with mock.patch("panbiota._pbx._has_zstd", return_value=False):
        ad_fallback = pb.read_pbx(p_zstd)
        np.testing.assert_array_equal(ad_fallback.X.toarray(), X.toarray())


def test_bundled_pbx_fixture_local_and_http_range_gene_totals():
    """Bundled tiny_fixture.pbx must verify cleanly and match expected_gene_totals on BOTH local and HTTP 206 Range reads."""
    import hashlib

    fx = pb.pbx_fixture()
    pbx_path = Path(fx["path"])
    exp_path = Path(fx["expected_path"])
    assert pbx_path.is_file()
    assert exp_path.is_file()
    blob = pbx_path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == fx["sha256"]
    assert len(blob) == fx["size_bytes"]

    want = np.asarray(fx["expected_gene_totals"], dtype=np.float64)
    assert want.shape == (fx["n_genes"],)

    # 1. Local file read: verify(), cell-chunk CSR, pure-stdlib gene-shard fallback, and read_pbx()
    with pb.open_pbx(pbx_path) as f:
        f.verify()
        assert f.n_cells == fx["n_cells"]
        assert f.n_genes == fx["n_genes"]
        assert f.gene_names() == fx["gene_names"]
        X_cells = f.to_csr()
        X_genes = f.read_counts_csr(force_gene_fallback=True)
        assert int(X_cells.nnz) == fx["nnz"]
        np.testing.assert_array_equal(X_cells.toarray(), X_genes.toarray())
        got_local = f.gene_totals()
        got_local_fallback = f.gene_totals(force_gene_fallback=True)
        assert float(np.max(np.abs(got_local - want))) == 0.0
        assert float(np.max(np.abs(got_local_fallback - want))) == 0.0
        assert float(got_local.sum()) == fx["expected_total_counts"]

    ad_local = pb.read_pbx(pbx_path)
    assert ad_local.shape == (fx["n_cells"], fx["n_genes"])
    assert float(np.max(np.abs(np.asarray(ad_local.X.sum(axis=0), dtype=np.float64).ravel() - want))) == 0.0

    # 2. HTTP byte-range read: assert server ONLY sees Range requests and serves 206 Partial Content!
    range_log: list[tuple[str | None, int, int]] = []

    class StrictRangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            rng_hdr = self.headers.get("Range")
            if not rng_hdr or not rng_hdr.startswith("bytes="):
                range_log.append((rng_hdr, 400, 0))
                self.send_response(400)
                self.end_headers()
                return
            m = re.match(r"bytes=(\d+)-(\d*)", rng_hdr)
            assert m is not None
            start = int(m.group(1))
            end = min(len(blob) - 1, int(m.group(2))) if m.group(2) else len(blob) - 1
            chunk = blob[start : end + 1]
            range_log.append((rng_hdr, 206, len(chunk)))
            self.send_response(206)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), StrictRangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/tiny_fixture.pbx"
        with pb.open_pbx(url) as rf:
            rf.verify()
            got_http = rf.gene_totals()
            got_http_fallback = rf.gene_totals(force_gene_fallback=True)
            assert float(np.max(np.abs(got_http - want))) == 0.0
            assert float(np.max(np.abs(got_http_fallback - want))) == 0.0
        # Also verify multi-request HTTP Range reads when front read is smaller than file_length
        with mock.patch("panbiota._pbx.FRONT_READ", 512):
            with pb.open_pbx(url) as rf_chunked:
                got_chunked = rf_chunked.gene_totals()
                assert float(np.max(np.abs(got_chunked - want))) == 0.0
        assert len(range_log) >= 3
        assert all(status == 206 and hdr is not None and hdr.startswith("bytes=") for hdr, status, _ in range_log)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)


def test_pbx_hides_held_back_legacy_blocks(tmp_path: Path):
    """Legacy uncalibrated trajectory blocks and meta.flow must be hidden per the PBX1 v1 contract."""
    rng = np.random.default_rng(3)
    X = sp.csr_matrix(rng.poisson(1.5, size=(8, 4)).astype(np.float32))
    p = _write_pbx(
        tmp_path / "legacy_held_back.pbx",
        X,
        barcodes=[f"c{i}" for i in range(8)],
        gene_ids=[f"G{j}" for j in range(4)],
        obs_num={
            "pseudotime": np.linspace(0, 1, 8, dtype=np.float32),
            "flow": np.zeros(8, dtype=np.float32),
            "branch": np.zeros(8, dtype=np.float32),
            "fates": np.zeros(8, dtype=np.float32),
            "fate_entropy": np.zeros(8, dtype=np.float32),
            "cyclic_phase": np.zeros(8, dtype=np.float32),
            "growth_rate": np.zeros(8, dtype=np.float32),
            "valid_score": np.ones(8, dtype=np.float32),
        },
        meta={"dataset": "legacy", "flow": {"stale": True}},
    )
    with pb.open_pbx(p) as f:
        assert "flow" not in f.meta
        assert "valid_score" in f.cell_columns
        for hidden in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
            assert hidden not in f.cell_columns
    ad_obj = pb.read_pbx(p)
    assert "valid_score" in ad_obj.obs.columns
    for hidden in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        assert hidden not in ad_obj.obs.columns


def test_pbx_gene_columns_ensembl_id_boolean_and_rna_obsm_contract(tmp_path: Path):
    """PbxReader.gene_columns / gene_column() decode typed gene/<col> blocks (incl. gene/ensembl_id with '' gaps),
    boolean cell/gene columns, X_meridian, and RNA X_meniscus alias cleanly through to_dict(), to_anndata(), and .h5ad."""
    rng = np.random.default_rng(42)
    n_cells, n_genes = 12, 5
    X = sp.csr_matrix(rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32))
    p = _write_pbx(
        tmp_path / "packer_130.pbx",
        X,
        barcodes=[f"bc_{i}" for i in range(n_cells)],
        gene_ids=[f"T2T_{j}" for j in range(n_genes)],
        gene_names=[f"SYM_{j}" for j in range(n_genes)],
        xy=rng.normal(size=(n_cells, 2)).astype(np.float32),
        latent=rng.normal(size=(n_cells, 4)).astype(np.float32),
        meta={"dataset": "t2t_human", "modality": "rna", "packer": "1.3.0"},
    )
    # Append packer 1.3.0 typed gene/<col> & boolean cell/is_doublet blocks via _write_pbx low-level helpers
    # Rebuild cleanly with extra blocks directly
    from panbiota._pbx import _decompress, CODEC_DEFLATE, HEADER

    raw_bytes = p.read_bytes()
    h = HEADER.unpack(raw_bytes[:64])
    dir_off, dir_len, dir_raw_len, data_off = int(h[6]), int(h[7]), int(h[8]), int(h[10])
    directory = json.loads(_decompress(raw_bytes[dir_off : dir_off + dir_len], CODEC_DEFLATE, dir_raw_len))
    payload = bytearray(raw_bytes[data_off:])

    def _add_extra(name: str, btype: str, aname: str, adtype: str, ashape: list[int], abytes: bytes, afilter: str = "none", extra: dict | None = None):
        rem = len(payload) & 7
        if rem:
            payload.extend(b"\x00" * (8 - rem))
        packed = _deflate_raw(abytes)
        off = len(payload)
        payload.extend(packed)
        blk: dict[str, object] = {
            "name": name,
            "type": btype,
            "codec": CODEC_DEFLATE,
            "offset": off,
            "size": len(packed),
            "raw": len(abytes),
            "crc": zlib.crc32(packed) & 0xFFFFFFFF,
            "arrays": [{"name": aname, "dtype": adtype, "shape": ashape, "filter": afilter, "at": 0, "bytes": len(abytes)}],
        }
        if extra:
            blk.update(extra)
        directory["blocks"].append(blk)

    ensembl_ids = ["ENSG000001", "", "ENSG000003", "ENSG000003", ""]
    biotype_cats = ["lncRNA", "protein_coding"]
    biotype_codes = np.array([1, 0, 1, 1, 0], dtype="|u1")
    is_tf = np.array([1, 0, 0, 1, 0], dtype="|u1")
    gc_vals = np.array([0.45, 0.52, 0.61, 0.39, 0.50], dtype="<f4")
    exon_cnt = np.array([3, 1, 8, 2, 5], dtype="<i4")
    is_doublet = np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype="|u1")

    for blk in directory["blocks"]:
        if blk["name"] == "latent":
            blk["source"] = "X_meniscus"
    _add_extra("gene/ensembl_id", "gene", "ensembl_id", "utf8", [n_genes], "\n".join(ensembl_ids).encode("utf-8"))
    _add_extra("gene/biotype", "gene", "biotype", "u8", [n_genes], biotype_codes.tobytes(), extra={"categories": biotype_cats})
    _add_extra("gene/is_tf", "gene", "is_tf", "u8", [n_genes], is_tf.tobytes(), extra={"boolean": True})
    _add_extra("gene/gc_content", "gene", "gc_content", "f32", [n_genes], _shuffle(gc_vals), afilter="shuffle")
    _add_extra("gene/exon_count", "gene", "exon_count", "i32", [n_genes], _shuffle(exon_cnt), afilter="shuffle")
    _add_extra("cell/is_doublet", "view", "is_doublet", "u8", [n_cells], is_doublet.tobytes(), extra={"boolean": True})

    new_dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    new_dir_packed = _deflate_raw(new_dir_raw)
    dir_pad = (8 - ((64 + len(new_dir_packed)) & 7)) & 7
    new_data_off = 64 + len(new_dir_packed) + dir_pad
    new_file_len = new_data_off + len(payload)
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, 64, int(h[3]), n_cells, n_genes,
        64, len(new_dir_packed), len(new_dir_raw), zlib.crc32(new_dir_packed) & 0xFFFFFFFF,
        new_data_off, new_file_len, new_data_off,
    )
    p130 = tmp_path / "packer_130_typed.pbx"
    p130.write_bytes(hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF) + new_dir_packed + (b"\x00" * dir_pad) + bytes(payload))

    with pb.open_pbx(p130) as f:
        f.verify()
        assert f.gene_columns == ["ensembl_id", "biotype", "is_tf", "gc_content", "exon_count"]
        assert f.gene_column("ensembl_id") == ensembl_ids
        assert list(f.gene_column("biotype")) == ["protein_coding", "lncRNA", "protein_coding", "protein_coding", "lncRNA"]
        got_tf = f.gene_column("is_tf")
        assert got_tf.dtype == np.bool_ and list(got_tf) == [True, False, False, True, False]
        np.testing.assert_array_equal(f.gene_column("gc_content"), gc_vals)
        np.testing.assert_array_equal(f.gene_column("exon_count"), exon_cnt)
        got_dbl = f.cell_column("is_doublet")
        assert got_dbl.dtype == np.bool_ and list(got_dbl) == [bool(x) for x in is_doublet]

        d = f.to_dict()
        assert d["var"]["ensembl_id"] == ensembl_ids
        assert d["var"]["is_tf"].dtype == np.bool_
        assert d["obs"]["is_doublet"].dtype == np.bool_
        assert "X_meridian" in d["obsm"] and "X_latent" in d["obsm"] and "X_meniscus" in d["obsm"]

        a = f.to_anndata()
        assert list(a.var["ensembl_id"]) == ensembl_ids
        assert list(a.var["biotype"].astype(str)) == ["protein_coding", "lncRNA", "protein_coding", "protein_coding", "lncRNA"]
        assert a.var["is_tf"].dtype == np.bool_ and list(a.var["is_tf"]) == [True, False, False, True, False]
        np.testing.assert_array_equal(a.var["gc_content"].to_numpy(), gc_vals)
        np.testing.assert_array_equal(a.var["exon_count"].to_numpy(), exon_cnt)
        assert a.obs["is_doublet"].dtype == np.bool_ and list(a.obs["is_doublet"]) == [bool(x) for x in is_doublet]
        assert "X_meridian" in a.obsm and "X_latent" in a.obsm and "X_meniscus" in a.obsm
        np.testing.assert_array_equal(a.obsm["X_meniscus"], a.obsm["X_latent"])

        # Round-trip through schema.write_h5ad cleanly
        h5p = tmp_path / "p130_roundtrip.h5ad"
        schema.write_h5ad(a, h5p)
        reloaded = pb.read(h5p)
        assert list(reloaded.var["ensembl_id"]) == ensembl_ids
        assert reloaded.obs["is_doublet"].dtype == np.bool_
