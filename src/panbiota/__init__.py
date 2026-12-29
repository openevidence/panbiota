"""PANBIOTA: Unified zero-tuning computational biology ecosystem and canonical workflow layer."""
from __future__ import annotations

import importlib
from typing import Any

from ._registry import CORE_TOOLS, TOOLS, TOOLS_BY_KEY, MissingBackendError, ToolSpec

__version__ = "0.4.0"

_LAZY_EXPORTS = {
    # Modules & unified AnnData / PBX I/O
    "schema": ("panbiota.schema", None),
    "read": ("panbiota.schema", "read_anndata"),
    "open_pbx": ("panbiota._pbx", "open_pbx"),
    "read_pbx": ("panbiota._pbx", "read_pbx"),
    "pbx_fixture": ("panbiota._pbx", "pbx_fixture"),
    "is_pbx_source": ("panbiota._pbx", "is_pbx_source"),
    "PbxReader": ("panbiota._pbx", "PbxReader"),
    "PbxError": ("panbiota._pbx", "PbxError"),
    # Single-cell wrappers
    "pp": ("panbiota.sc", "pp"),
    "embed": ("panbiota.sc", "embed"),
    "cluster": ("panbiota.sc", "cluster"),
    "traj": ("panbiota.sc", "traj"),
    "da": ("panbiota.sc", "da"),
    "de": ("panbiota.sc", "de"),
    "de_bulk": ("panbiota.sc", "de_bulk"),
    "grn": ("panbiota.sc", "grn"),
    "spatial": ("panbiota.sc", "spatial"),
    "segment": ("panbiota.sc", "segment"),
    "atac": ("panbiota.sc", "atac"),
    # Genomics & sequence wrappers
    "map": ("panbiota.genomics", "map"),
    "assemble_genome": ("panbiota.genomics", "assemble_genome"),
    "assemble_transcriptome": ("panbiota.genomics", "assemble_transcriptome"),
    "call_variants": ("panbiota.genomics", "call_variants"),
    "call_trio": ("panbiota.trio", "call_trio"),
    "trio_call": ("panbiota.trio", "trio_call"),
    "TrioCallResult": ("panbiota.trio", "TrioCallResult"),
    "annotate": ("panbiota.genomics", "annotate"),
    "index_proteins": ("panbiota.genomics", "index_proteins"),
    "search": ("panbiota.genomics", "search"),
    "align": ("panbiota.genomics", "align"),
    "tree": ("panbiota.genomics", "tree"),
    "align_and_tree": ("panbiota.genomics", "align_and_tree"),
    # Optional interactive observatory
    "explore": ("panbiota._explore", "explore"),
    # End-to-end pipelines
    "run_scrna": ("panbiota.pipelines", "run_scrna"),
    "run_spatial": ("panbiota.pipelines", "run_spatial"),
    "run_atac": ("panbiota.pipelines", "run_atac"),
    "run_genomics": ("panbiota.pipelines", "run_genomics"),
    # Diagnostics
    "doctor": ("panbiota._doctor", "doctor"),
}

__all__ = [
    "__version__",
    "TOOLS",
    "CORE_TOOLS",
    "TOOLS_BY_KEY",
    "ToolSpec",
    "MissingBackendError",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        value = mod if attr_name is None else getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'panbiota' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
