"""Optional Orrery single-cell observatory hook."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ._registry import load_backend
from . import schema


def _is_anndata(obj: Any) -> bool:
    return hasattr(obj, "obsm") and hasattr(obj, "obs") and hasattr(obj, "var")


def explore(
    source: str | Path | Any,
    *,
    mode: str = "launch",
    out_dir: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    layout: str | None = None,
    color_by: str | None = None,
    space: str | None = None,
    open_browser: bool = True,
    cache_dir: str | Path | None = None,
    workers: int = 4,
    name: str | None = None,
    **kwargs: Any,
) -> Any:
    """Launch, build, serve, or inspect an interactive Orrery observatory.

    - ``mode="launch"``: opens Orrery on an in-memory ``AnnData``, ``.h5ad``/``.pbx`` path or URL, or ``.orrery`` bundle.
    - ``mode="build"``: compiles an ``AnnData``, ``.h5ad``, or ``.pbx`` into a memory-mapped ``.orrery`` bundle in ``out_dir``.
    - ``mode="serve"``: serves one or more prebuilt ``.orrery`` bundles.
    - ``mode="info"``: returns metadata summary for an ``.h5ad``/``.pbx``/``.orrery`` path (or canonical PANBIOTA
      summary for an in-memory ``AnnData``).
    """
    is_ad = _is_anndata(source)
    is_pbx = False
    if not is_ad:
        from ._pbx import is_pbx_source

        is_pbx = is_pbx_source(source)

    if mode == "info" and (is_ad or is_pbx):
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='info': {', '.join(sorted(kwargs))}")
        ad_obj = schema.read_anndata(source, load_counts=False) if is_pbx else source
        return schema.summarize_anndata(ad_obj)

    if mode == "serve" and is_pbx:
        raise TypeError(
            "`mode='serve'` requires a prebuilt `.orrery` bundle path or `Bundle`; "
            "use `mode='launch'` or `mode='build'` for a `.pbx` file."
        )

    orrery, _, _ = load_backend("explore", caller="pb.explore")

    if is_pbx and mode in ("launch", "build"):
        source = schema.read_anndata(source)
        is_ad = True

    if is_ad:
        if layout is None:
            layout = schema.resolve_embedding(source)
        if space is None:
            for cand in (schema.LATENT_KEY, "X_latent"):
                if cand in source.obsm:
                    space = cand
                    break
        if color_by is None:
            for cand in (schema.CLUSTER_KEY, schema.SPATIAL_DOMAIN_KEY, schema.PSEUDOTIME_KEY):
                if cand in source.obs.columns:
                    color_by = cand
                    break

    if mode == "launch":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='launch': {', '.join(sorted(kwargs))}")
        return orrery.launch(
            source,
            host=host,
            port=port,
            layout=layout,
            color_by=color_by,
            space=space,
            open_browser=open_browser,
            cache_dir=cache_dir,
            workers=workers,
            name=name,
        )
    if mode == "build":
        if out_dir is None:
            raise ValueError("`pb.explore(..., mode='build')` requires `out_dir`.")
        build_kwargs = dict(kwargs)
        layouts = build_kwargs.pop("layouts", [layout] if layout is not None else None)
        spaces = build_kwargs.pop("spaces", [space] if space is not None else None)
        return orrery.build(
            source,
            out_dir,
            name=name,
            layouts=layouts,
            spaces=spaces,
            workers=workers,
            **build_kwargs,
        )
    if mode == "serve":
        if is_ad:
            raise TypeError(
                "`mode='serve'` requires a prebuilt `.orrery` bundle path or `Bundle`; "
                "use `mode='launch'` or `mode='build'` for an in-memory AnnData."
            )
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='serve': {', '.join(sorted(kwargs))}")
        return orrery.serve(
            source,
            host=host,
            port=port,
            layout=layout,
            color_by=color_by,
            space=space,
            open_browser=open_browser,
            workers=workers,
        )
    if mode == "info":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='info': {', '.join(sorted(kwargs))}")
        return orrery.info(source)
    raise ValueError(f"Unknown explore mode {mode!r}; expected 'launch', 'build', 'serve', or 'info'.")
