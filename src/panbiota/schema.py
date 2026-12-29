"""Canonical AnnData slot contract and HDF5-safe append-only provenance ledger for PANBIOTA."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence

# Canonical AnnData slot names
COUNTS_LAYER = "counts"
CLEAN_LAYER = "panbiota_clean"
LATENT_KEY = "X_panbiota"
EMBED_KEY = "X_meridian"
CLUSTER_KEY = "panbiota_cluster"
PSEUDOTIME_KEY = "panbiota_pseudotime"
DOUBLET_PROB_KEY = "panbiota_doublet_prob"
AMBIENT_FRAC_KEY = "panbiota_ambient_fraction"
SPATIAL_DOMAIN_KEY = "panbiota_spatial_domain"
DA_LFC_KEY = "panbiota_da_lfc"
DA_FDR_KEY = "panbiota_da_fdr"
DA_SIG_KEY = "panbiota_da_sig"
DE_UNS_KEY = "panbiota_de"
PROVENANCE_KEY = "panbiota"

SCHEMA_VERSION = "0.1.0"

LATENT_FALLBACK_ORDER = (
    LATENT_KEY,
    "X_meniscus",
    "X_intaglio",
    "X_solstice",
    "X_latent",
    "X_pca",
)

EMBED_FALLBACK_ORDER = (
    EMBED_KEY,
    "X_umap",
    "X_xy",
)

CLEAN_LAYER_FALLBACK_ORDER = (
    CLEAN_LAYER,
    "meniscus_clean",
    COUNTS_LAYER,
)

PSEUDOTIME_FALLBACK_ORDER = (
    PSEUDOTIME_KEY,
    "rheon_pseudotime",
)


_NONE_SENTINEL = "__panbiota_none__"


def _h5_safe_value(val: Any) -> Any:
    """Convert metadata values into strictly HDF5/h5ad-serializable primitives or dicts.

    Encodes `None` with a sentinel string because `anndata < 0.12` (including Python 3.10's
    `anndata 0.11.4`) silently drops `None`-valued entries from `uns` mappings on write.
    `get_history()` decodes the sentinel back to `None`.
    """
    if val is None:
        return _NONE_SENTINEL
    if isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _h5_safe_value(v) for k, v in val.items()}
    return str(val)


def _decode_h5_value(val: Any) -> Any:
    """Recursively decode stored provenance metadata back to native Python values (`None` restored)."""
    if isinstance(val, str) and val == _NONE_SENTINEL:
        return None
    if isinstance(val, Mapping):
        return {str(k): _decode_h5_value(v) for k, v in val.items()}
    return val


def ensure_counts_layer(adata: Any, layer: str | None = None) -> str:
    """Ensure raw counts are preserved in `adata.layers['counts']` without overwriting an existing layer."""
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer {layer!r} not found in adata.layers {list(adata.layers.keys())}.")
        return layer
    if COUNTS_LAYER not in adata.layers:
        adata.layers[COUNTS_LAYER] = adata.X.copy() if hasattr(adata.X, "copy") else adata.X
    return COUNTS_LAYER


def resolve_latent(adata: Any, use_rep: str | None = None, *, allow_X: bool = True) -> str:
    """Resolve the upstream canonical latent representation key in `adata.obsm`."""
    if use_rep is not None:
        if use_rep == "X":
            return "X"
        if use_rep not in adata.obsm:
            raise KeyError(
                f"Representation {use_rep!r} not found in adata.obsm {list(adata.obsm.keys())}."
            )
        return use_rep
    for cand in LATENT_FALLBACK_ORDER:
        if cand in adata.obsm:
            return cand
    if allow_X:
        return "X"
    raise ValueError(
        "No latent representation found in adata.obsm "
        f"(checked {', '.join(LATENT_FALLBACK_ORDER)}). Run `pb.pp(adata)` or pass `use_rep=...`."
    )


def resolve_embedding(adata: Any, embedding_key: str | None = None) -> str | None:
    """Resolve a 2D/3D manifold embedding key in `adata.obsm`, or None if absent."""
    if embedding_key is not None:
        if embedding_key not in adata.obsm:
            raise KeyError(
                f"Embedding {embedding_key!r} not found in adata.obsm {list(adata.obsm.keys())}."
            )
        return embedding_key
    for cand in EMBED_FALLBACK_ORDER:
        if cand in adata.obsm:
            return cand
    return None


def resolve_counts_layer(adata: Any, layer: str | None = None) -> str | None:
    """Resolve raw count layer (`'counts'` if present, else None meaning `adata.X`)."""
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer {layer!r} not found in adata.layers {list(adata.layers.keys())}.")
        return layer
    if COUNTS_LAYER in adata.layers:
        return COUNTS_LAYER
    return None


def resolve_clean_layer(adata: Any, layer: str | None = None) -> str | None:
    """Resolve denoised/clean expression layer for downstream GRN or visualization."""
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer {layer!r} not found in adata.layers {list(adata.layers.keys())}.")
        return layer
    for cand in CLEAN_LAYER_FALLBACK_ORDER:
        if cand in adata.layers:
            return cand
    return None


def resolve_pseudotime(adata: Any, pseudotime: str | Any | None = None) -> str | Any | None:
    """Resolve canonical pseudotime obs key or array if available."""
    if pseudotime is not None:
        return pseudotime
    for cand in PSEUDOTIME_FALLBACK_ORDER:
        if cand in adata.obs.columns:
            return cand
    return None


def record_step(
    adata: Any,
    *,
    step: str,
    package: str,
    version: str,
    inputs: Mapping[str, Any],
    outputs: Sequence[str],
    elapsed_s: float,
    slots_written: Mapping[str, str] | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Append an HDF5/h5ad-safe provenance record to `adata.uns['panbiota']['history']`."""
    from . import __version__

    root = adata.uns.get(PROVENANCE_KEY)
    if not isinstance(root, dict):
        root = {}
        adata.uns[PROVENANCE_KEY] = root

    root["schema_version"] = SCHEMA_VERSION
    root["panbiota_version"] = __version__

    slots = root.get("slots")
    if not isinstance(slots, dict):
        slots = {}
        root["slots"] = slots
    if slots_written:
        for slot_role, slot_path in slots_written.items():
            slots[str(slot_role)] = str(slot_path)

    history = root.get("history")
    if not isinstance(history, dict):
        history = {}
        root["history"] = history

    step_idx = len(history)
    entry_key = f"{step_idx:04d}_{step}"
    entry: Dict[str, Any] = {
        "index": int(step_idx),
        "step": str(step),
        "package": str(package),
        "version": str(version),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": float(round(elapsed_s, 4)),
        "inputs": _h5_safe_value(inputs),
        "outputs": [str(o) for o in outputs],
    }
    if extra_meta:
        entry["meta"] = _h5_safe_value(extra_meta)

    history[entry_key] = entry
    return entry


def get_history(adata: Any) -> List[Dict[str, Any]]:
    """Return the append-only PANBIOTA provenance log as an ordered list of step dicts."""
    root = adata.uns.get(PROVENANCE_KEY, {})
    history = root.get("history", {}) if isinstance(root, dict) else {}
    if isinstance(history, dict):
        return [_decode_h5_value(v) for _, v in sorted(history.items(), key=lambda kv: kv[0])]
    if isinstance(history, list):
        return [_decode_h5_value(x) for x in history]
    return []


def summarize_anndata(adata: Any) -> Dict[str, Any]:
    """Inspect canonical PANBIOTA slots and provenance history present on an AnnData object."""
    present_layers = [k for k in (COUNTS_LAYER, CLEAN_LAYER) if k in adata.layers]
    present_obsm = [k for k in (LATENT_KEY, EMBED_KEY) if k in adata.obsm]
    present_obs = [
        k
        for k in (
            CLUSTER_KEY,
            PSEUDOTIME_KEY,
            DOUBLET_PROB_KEY,
            AMBIENT_FRAC_KEY,
            SPATIAL_DOMAIN_KEY,
            DA_LFC_KEY,
            DA_FDR_KEY,
            DA_SIG_KEY,
        )
        if k in adata.obs.columns
    ]
    history = get_history(adata)
    return {
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "layers": present_layers,
        "obsm": present_obsm,
        "obs": present_obs,
        "has_de": DE_UNS_KEY in adata.uns,
        "n_history_steps": len(history),
        "steps": [f"{h.get('step')} ({h.get('package')} {h.get('version')})" for h in history],
    }


def sanitize_uns_for_h5ad(obj: Any) -> Any:
    """Recursively ensure nested dicts/lists inside `adata.uns` are strictly HDF5/h5ad-serializable.

    Leaves NumPy arrays, pandas DataFrames, and scalar primitives untouched; converts lists of
    mappings (which h5py rejects with TypeError) into zero-indexed dicts.
    """
    if isinstance(obj, Mapping):
        return {str(k): sanitize_uns_for_h5ad(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if any(isinstance(x, (Mapping, list, tuple)) for x in obj):
            return {f"item_{i}": sanitize_uns_for_h5ad(v) for i, v in enumerate(obj)}
        return list(obj)
    return obj


def nullable_to_numpy(
    frame: Any,
    kinds: str = "biuf",
    columns: Iterable[Any] | None = None,
) -> Dict[Any, Any]:
    """Return NumPy versions of the nullable numeric/boolean columns of `frame`, keyed by name.

    Missing values become NaN, or None in an object array for booleans, as in NumPy-backed columns.
    Duplicate column names are skipped because `frame[name]` is ambiguous.
    """
    import pandas as pd
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    names = frame.columns if columns is None else columns
    converted: Dict[Any, Any] = {}
    seen: set[Any] = set()
    for name in names:
        if name in seen or name not in frame.columns:
            continue
        seen.add(name)
        col = frame[name]
        if not isinstance(col, pd.Series):
            continue
        dtype = col.dtype
        np_dtype = getattr(dtype, "numpy_dtype", None)  # Only pandas extension dtypes define this.
        if (
            np_dtype is None
            or not (is_numeric_dtype(dtype) or is_bool_dtype(dtype))
            or np_dtype.kind not in kinds
        ):
            continue
        if np_dtype.kind == "f":
            converted[name] = col.to_numpy(dtype=np_dtype, na_value=float("nan"))
        elif col.isna().any():
            if np_dtype.kind == "b":
                converted[name] = col.to_numpy(dtype=object, na_value=None)
            else:
                converted[name] = col.to_numpy(dtype=float, na_value=float("nan"))
        else:
            converted[name] = col.to_numpy(dtype=np_dtype)
    return converted


def _same_numpy_column(frame: Any, name: Any, placed: Any, expected: Any) -> bool:
    """Return True only when `frame[name]` still holds the unmodified swapped-in NumPy array."""
    import numpy as np
    import pandas as pd

    if name not in frame.columns:
        return False
    col = frame[name]
    if not isinstance(col, pd.Series) or col.dtype != placed.dtype:
        return False
    cur = col.to_numpy(copy=False)
    cur_base = cur if cur.base is None else cur.base
    placed_base = placed if placed.base is None else placed.base
    same_backing = (
        (cur_base is placed_base and cur.ctypes.data == placed.ctypes.data)
        or bool(cur.size and np.shares_memory(cur, placed))
    )
    if not same_backing:
        return False
    if cur.dtype == object:
        return len(cur) == len(expected) and all(a is b for a, b in zip(cur, expected))
    return bool(np.array_equal(cur, expected, equal_nan=cur.dtype.kind == "f"))


@contextmanager
def numpy_backed(
    adata: Any,
    *axes: str,
    kinds: str = "biuf",
    columns: Iterable[Any] | None = None,
) -> Iterator[None]:
    """Temporarily store nullable columns of `adata.obs`/`adata.var` as NumPy, then restore untouched ones."""
    import numpy as np

    col_list = None if columns is None else list(columns)
    saved = []
    try:
        for axis in axes:
            frame = getattr(adata, axis)
            for name, values in nullable_to_numpy(frame, kinds, columns=col_list).items():
                original = frame[name].array
                frame[name] = values
                placed = frame[name].to_numpy(copy=False)
                expected = values.copy() if np.shares_memory(placed, values) else values
                saved.append((axis, name, original, placed, expected))
        yield
    finally:
        for axis, name, original, placed, expected in saved:
            frame = getattr(adata, axis)
            if _same_numpy_column(frame, name, placed, expected):
                frame[name] = original


def write_h5ad(adata: Any, path: Any, **kwargs: Any) -> None:
    """Write an AnnData object to `.h5ad` safely across pandas 2.x/3.x and anndata 0.10-0.14+.

    On anndata 0.13.x (notably with pandas 2.3+ nullable `StringDtype` columns or arrays),
    `adata.write_h5ad()` raises unless `anndata.settings.allow_write_nullable_strings` is
    enabled. This helper scopes that setting temporarily (restoring its prior value) and
    sanitizes any nested list-of-dict metadata in `adata.uns["rheon"]` if present. Nullable float
    `obs`/`var` columns, which anndata cannot write, are stored as NumPy floats with NaN.
    """
    import anndata as ad

    if adata.is_view and any(nullable_to_numpy(df, "f") for df in (adata.obs, adata.var)):
        adata = adata.copy()  # Swapping columns in place would turn the caller's view into a copy.

    if "rheon" in adata.uns:
        adata.uns["rheon"] = sanitize_uns_for_h5ad(adata.uns["rheon"])

    settings = getattr(ad, "settings", None)
    has_flag = settings is not None and hasattr(settings, "allow_write_nullable_strings")
    prev = getattr(settings, "allow_write_nullable_strings", None) if has_flag else None
    try:
        if has_flag and not prev:
            settings.allow_write_nullable_strings = True
        with numpy_backed(adata, "obs", "var", kinds="f"):
            adata.write_h5ad(path, **kwargs)
    finally:
        if has_flag:
            settings.allow_write_nullable_strings = prev


def read_anndata(source: Any, *, load_counts: bool = True) -> Any:
    """Load an `AnnData` from an `.h5ad` path, `.pbx` file/URL/`PbxReader`, or pass through an `AnnData`."""
    if hasattr(source, "obs") and hasattr(source, "var"):
        return source
    from ._pbx import is_pbx_source, read_pbx

    if is_pbx_source(source):
        return read_pbx(source, as_anndata=True, load_counts=load_counts)

    import anndata as ad

    return ad.read_h5ad(source)


def coerce_anndata(adata: Any, *, copy: bool = False, load_counts: bool = True) -> Any:
    """Accept an in-memory `AnnData` or `.pbx` path/URL/`PbxReader` and return a mutable `AnnData`."""
    if hasattr(adata, "obs") and hasattr(adata, "var"):
        return adata.copy() if copy else adata
    from ._pbx import is_pbx_source, read_pbx

    if is_pbx_source(adata):
        return read_pbx(adata, as_anndata=True, load_counts=load_counts)
    return adata.copy() if copy else adata
