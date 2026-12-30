"""Zero-dependency reference reader for PBX v1 (.pbx) cell files.

Implements the exact PBX1 v1 binary specification using only Python's standard
library (`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy`
(with optional `scipy.sparse`, `anndata`/`pandas`, and `zstandard`/`compression.zstd`
or `panbiota_atlas` when available).

Key guarantees:
- Works identically on local paths (`str | os.PathLike`) and HTTP(S) Range URLs.
- Verifies header, directory, and block CRC-32 checksums on every read.
- Streams cell chunks natively via Zstandard (`compression.zstd` on Python 3.14+
  or `zstandard`) when installed, and transparently falls back to deflate-raw
  gene shards (pure stdlib `zlib`, zero extra dependencies) for bit-identical counts.
- Zero extra mandatory dependencies (pure stdlib + numpy, with optional zstandard).
"""
from __future__ import annotations

import base64
import json
import os
import struct
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
_HELD_BACK_BLOCKS = frozenset(
    {
        "cell/pseudotime",
        "cell/flow",
        "cell/branch",
        "cell/fates",
        "cell/fate_entropy",
        "cell/cyclic_phase",
        "cell/growth_rate",
    }
)


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `.pbx` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        out = zlib.decompress(data, -15, raw_size or 1)
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
        except ImportError:
            _py_zstd = None
        if _py_zstd is not None:
            try:
                out = _py_zstd.decompress(data)
            except Exception as exc:
                raise PbxError(f"Failed to decompress Zstandard .pbx block: {exc}") from exc
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts()` "
                    "which falls back automatically to deflate-raw gene shards."
                ) from exc
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    dt = np.dtype(DTYPES[spec["dtype"]])
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(spec["shape"]).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    q = p + width * nnz
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    if q + nnz < b.size:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Lightweight reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"] not in _HELD_BACK_BLOCKS
                and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    @property
    def gene_columns(self) -> list[str]:
        """Extra gene-level columns beyond name, id, detected, and svg (e.g. 'ensembl_id')."""
        return [
            n[5:]
            for n in self.blocks
            if n.startswith("gene/") and n[5:] not in ("name", "id", "detected", "svg")
        ]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            return list(next(iter(self._read_block("cell/barcode").values())))
        return [str(i) for i in range(self.n_cells)]

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return next(iter(self._read_block("latent").values())) if "latent" in self.blocks else None

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            return cats[arr]
        if b.get("boolean"):
            return np.asarray(arr, dtype=bool)
        return arr

    def gene_column(self, name: str) -> Any:
        """Read a `gene/<name>` column (e.g. `gene_column('ensembl_id')`), decoding categories & booleans."""
        b = self.blocks[f"gene/{name}"]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            return cats[arr]
        if b.get("boolean"):
            return np.asarray(arr, dtype=bool)
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, indptr, indices, data)` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut)
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False):
        """Return full `(n_cells, n_genes)` float32 `scipy.sparse.csr_matrix`."""
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            starts = t_cells["start"]
            total_nnz = int(sum(int(v) for v in t_cells["values"]))
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            return sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))

        # Pure-stdlib fallback via deflate-raw gene shards (zero external dependencies)
        t_genes = c["genes"]
        starts = t_genes["start"]
        width = int(t_genes["index_width"])
        codec = int(t_genes["codec"])
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
        g_indptr[0] = 0
        g_indices = np.empty(total_nnz, dtype=np.int32)
        g_data = np.empty(total_nnz, dtype=np.float32)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut)
            nnz = vals.size
            np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
            g_indptr[a + 1 : b + 1] += pos
            g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
            g_data[pos : pos + nnz] = vals
            pos += nnz
        return sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

    def to_csr(self, *, force_gene_fallback: bool = False):
        """Alias for `read_counts_csr()`, returning `(n_cells, n_genes)` float32 CSR counts."""
        return self.read_counts_csr(force_gene_fallback=force_gene_fallback)

    def gene_totals(self, *, force_gene_fallback: bool = False) -> np.ndarray:
        """Return exact per-gene count totals `(n_genes,)` as float64."""
        X = self.read_counts_csr(force_gene_fallback=force_gene_fallback)
        return np.asarray(X.sum(axis=0), dtype=np.float64).ravel()

    def verify(self) -> None:
        """Verify CRC-32 checksums of every block, cell chunk, and gene shard; raises `PbxError` on mismatch."""
        for b in self.directory.get("blocks", []):
            packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
                raise PbxError(f"CRC-32 mismatch on block {b['name']!r}")
        c = self.directory.get("counts") or {}
        for axis_key in ("cells", "genes"):
            tbl = c.get(axis_key)
            if not tbl:
                continue
            for i in range(len(tbl["start"]) - 1):
                packed = self._fetch(self.data_offset + int(tbl["offset"][i]), int(tbl["size"][i]))
                if (zlib.crc32(packed) & 0xFFFFFFFF) != int(tbl["crc"][i]):
                    raise PbxError(f"CRC-32 mismatch on {axis_key} shard {i}")

    def to_dict(self, *, load_counts: bool = True) -> dict[str, Any]:
        """Return a plain dict `{X, obs, var, obsm, uns}` usable without `anndata` or `pandas`."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = np.asarray(b["categories"], dtype=object)[arr]
            elif b.get("boolean"):
                obs[col] = np.asarray(arr, dtype=bool)
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm_key = "spatial" if col == "spatial" else ("X_meridian" if col == "xy" else f"X_{col}")
                obsm[obsm_key] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
            if self.blocks["latent"].get("source") == "X_meniscus":
                obsm["X_meniscus"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        for col in self.gene_columns:
            var[col] = self.gene_column(col)
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            var["svg_qval"] = svg["qval"]
            var["svg_category"] = (
                np.asarray(b_svg["categories"], dtype=object)[svg["category"]]
                if "categories" in b_svg
                else svg["category"]
            )
        return {
            "X": self.read_counts_csr() if load_counts else None,
            "barcodes": self.barcodes(),
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (self.n_cells, self.n_genes),
        }

    def to_anndata(self, *, load_counts: bool = True):
        """Materialize as an `anndata.AnnData` matching `panbiota_atlas.PbxFile.to_anndata()`."""
        import anndata as ad
        import pandas as pd

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode":
                continue
            b = self.blocks[f"cell/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                obs[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif b.get("boolean"):
                obs[col] = np.asarray(arr, dtype=bool)
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm_key = "spatial" if col == "spatial" else ("X_meridian" if col == "xy" else f"X_{col}")
                obsm[obsm_key] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
            if self.blocks["latent"].get("source") == "X_meniscus":
                obsm["X_meniscus"] = lat
        X = self.read_counts_csr() if load_counts else None
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(self.barcodes(), name="barcode")),
            var=pd.DataFrame({"gene_name": self.gene_names()}, index=pd.Index(self.gene_ids(), name="gene_id")),
            obsm=obsm,
        )
        for col in self.gene_columns:
            b = self.blocks[f"gene/{col}"]
            arr = next(iter(self._read_block(b["name"]).values()))
            if "categories" in b:
                a.var[col] = pd.Categorical.from_codes(arr, b["categories"])
            elif b.get("boolean"):
                a.var[col] = np.asarray(arr, dtype=bool)
            else:
                a.var[col] = arr
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            a.var["svg_qval"] = svg["qval"]
            a.var["svg_category"] = (
                pd.Categorical.from_codes(svg["category"], b_svg["categories"])
                if "categories" in b_svg
                else pd.Categorical(svg["category"])
            )
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))}
        return a


def read_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    as_anndata: bool = True,
    load_counts: bool = True,
) -> Any:
    """Open a `.pbx` file, HTTP(S) Range URL, or open `PbxReader` and return an `AnnData` or plain dict."""
    if isinstance(source, PbxReader):
        return source.to_anndata(load_counts=load_counts) if as_anndata else source.to_dict(load_counts=load_counts)
    with PbxReader(source) as r:
        return r.to_anndata(load_counts=load_counts) if as_anndata else r.to_dict(load_counts=load_counts)


def open_pbx(source: str | os.PathLike[str] | PbxReader) -> PbxReader:
    """Open a `.pbx` v1 file or HTTP(S) Range URL as a `PbxReader` context manager."""
    if isinstance(source, PbxReader):
        return source
    return PbxReader(source)


def pbx_fixture() -> dict[str, Any]:
    """Return paths and verified expected per-gene totals for the bundled tiny `.pbx` v1 test fixture.

    The returned dict contains ``path`` (``Path`` to ``tiny_fixture.pbx``), ``expected_path``
    (``Path`` to ``tiny_fixture_expected.json``), ``sha256``, ``n_cells``, ``n_genes``, ``nnz``,
    ``gene_names``, ``expected_gene_totals``, and ``expected_total_counts``.
    """
    data_dir = Path(__file__).resolve().parent / "data"
    pbx_path = data_dir / "tiny_fixture.pbx"
    exp_path = data_dir / "tiny_fixture_expected.json"
    info = json.loads(exp_path.read_text(encoding="utf-8"))
    info["path"] = pbx_path
    info["expected_path"] = exp_path
    return info
