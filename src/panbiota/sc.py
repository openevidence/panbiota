"""Single-cell, spatial, and epigenomic wrappers with canonical AnnData slot wiring."""
from __future__ import annotations

import importlib.util
import keyword
import re
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from ._registry import load_backend
from . import schema


def _patsy_term(col: str) -> str:
    """Return a Patsy-safe formula term for an obs or metadata column name."""
    if col.isidentifier() and not keyword.iskeyword(col):
        return col
    escaped = col.replace("\\", "\\\\").replace('"', '\\"')
    return f'Q("{escaped}")'


def _formula_columns(formula: str | None, available: Any) -> list[Any] | None:
    """Return columns from `available` referenced in a Patsy `formula`, or None if unparseable."""
    if not formula:
        return []
    import ast
    import io
    import tokenize

    cols: list[Any] = []
    seen: set[Any] = set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(formula).readline):
            if tok.type == tokenize.NAME:
                name: Any = tok.string
            elif tok.type == tokenize.STRING:
                name = ast.literal_eval(tok.string)
            elif getattr(tokenize, "FSTRING_START", None) == tok.type:
                return None
            else:
                continue
            if name in available and name not in seen:
                seen.add(name)
                cols.append(name)
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return None
    return cols


def _active_obs_columns(obs: Any, formula: str | None, *keys: Any) -> list[Any] | None:
    """Collect active `obs` columns from explicit keys and a Patsy formula (None => all)."""
    available = obs.columns
    formula_cols = _formula_columns(formula, available)
    if formula_cols is None:
        return None
    cols: list[Any] = []
    seen: set[Any] = set()
    for name in (*keys, *formula_cols):
        if name is not None and name in available and name not in seen:
            seen.add(name)
            cols.append(name)
    return cols


def _numpy_backed_frame(frame: Any) -> Any:
    """Return a copy of `frame` with nullable numeric/boolean columns stored as NumPy, if any."""
    if frame is None or not hasattr(frame, "dtypes"):
        return frame
    updates = schema.nullable_to_numpy(frame)
    if not updates:
        return frame
    out = frame.copy()
    for col, values in updates.items():
        out[col] = values
    return out


def _condition_contrast(design: str, condition: str) -> str:
    """Return the term of `design` that tests `condition`, wherever it appears in the formula."""
    cond_term = _patsy_term(condition)
    if cond_term in (part.strip() for part in re.split(r"[~+]", design)):
        return cond_term

    import ast

    import patsy  # Installed with fulcrum-sc.

    def uses_condition(code: str) -> bool:
        return any(
            (isinstance(node, ast.Name) and node.id == condition)
            or (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "Q"
                and any(getattr(arg, "value", None) == condition for arg in node.args)
            )
            for node in ast.walk(ast.parse(code, mode="eval"))
        )

    terms = patsy.ModelDesc.from_formula(design).rhs_termlist
    names = [t.name() for t in terms if len(t.factors) == 1 and uses_condition(t.factors[0].name())]
    # An unmatched or ambiguous condition stays as-is so the backend rejects it by name.
    return names[0] if len(names) == 1 else cond_term


def _doublet_prob_meta(adata: Any) -> Dict[str, Any]:
    """Summarize upstream doublet probabilities for provenance; no cutoff, no filtering, `adata` untouched."""
    if schema.DOUBLET_PROB_KEY not in adata.obs.columns:
        return {}
    import numpy as np
    import pandas as pd

    vals = pd.to_numeric(adata.obs[schema.DOUBLET_PROB_KEY], errors="coerce")
    vals = vals.to_numpy(dtype=np.float64, na_value=np.nan)
    vals = vals[np.isfinite(vals)]
    mean, top = (float(vals.mean()), float(vals.max())) if vals.size else (None, None)
    return {
        "doublet_prob": {
            "n_obs": int(adata.n_obs),
            "n_finite": int(vals.size),
            "mean": mean,
            "max": top,
        }
    }


def _resolve_sample_design(
    adata: Any,
    *,
    condition: str | None,
    donor: str | None,
    sample_key: str | None,
    design: str | None,
    contrast: Any | None = None,
    donor_metadata: Any | None = None,
    auto_contrast: bool = False,
) -> Tuple[str, str, Any]:
    """Resolve `(sample_key, design_formula, contrast)` for unpaired, paired, or external-metadata designs."""
    eff_sample = sample_key or donor
    if eff_sample is None:
        raise ValueError(
            "Provide `donor` (or `sample_key`) naming the biological replicate column in `adata.obs`."
        )
    if eff_sample not in adata.obs.columns:
        raise KeyError(f"Column {eff_sample!r} not found in adata.obs {list(adata.obs.columns)}.")

    eff_design = design
    if eff_design is None:
        if condition is None:
            raise ValueError("Provide either `condition` or an explicit `design`/`formula` string.")
        cond_term = _patsy_term(condition)
        if donor_metadata is not None and condition in donor_metadata.columns:
            # External donor_metadata has one row per biological sample/donor.
            eff_design = f"~ {cond_term}"
        elif condition in adata.obs.columns:
            nunq = adata.obs.groupby(eff_sample, observed=True)[condition].nunique(dropna=False)
            if int(nunq.max()) > 1:
                import pandas as pd
                from pandas.api.types import is_numeric_dtype

                # Paired design (e.g., same donor profiled across multiple conditions):
                # each (donor, condition) pair is a biological sample blocked by donor.
                sample_term = _patsy_term(eff_sample)
                donor_term = f"C({sample_term})" if is_numeric_dtype(adata.obs[eff_sample]) else sample_term
                eff_design = f"~ {cond_term} + {donor_term}"
                paired_col = "panbiota_sample"
                pairs = pd.DataFrame(
                    {"donor": adata.obs[eff_sample], "condition": adata.obs[condition]}
                )
                sample_ids = pairs["donor"].astype(str) + "__" + pairs["condition"].astype(str)
                mapping = pairs.assign(sample_id=sample_ids).drop_duplicates()
                if not mapping["sample_id"].is_unique or mapping.duplicated(["donor", "condition"]).any():
                    # Preserve existing IDs when their string representation is one-to-one.
                    codes, _ = pd.MultiIndex.from_frame(pairs).factorize(sort=True)
                    sample_ids = [f"sample_{code}" for code in codes]
                adata.obs[paired_col] = sample_ids
                eff_sample = paired_col
            else:
                eff_design = f"~ {cond_term}"
        else:
            raise KeyError(
                f"Condition column {condition!r} not found in adata.obs"
                + (" or donor_metadata." if donor_metadata is not None else ".")
            )

    eff_contrast = contrast
    if auto_contrast and eff_contrast is None:
        if condition is None:
            raise ValueError("Provide `contrast` explicitly when `condition` is not specified.")
        eff_contrast = _patsy_term(condition)

    return eff_sample, eff_design, eff_contrast


def _parse_region_var(
    adata: Any,
    chrom_col: str = "chrom",
    start_col: str = "start",
    width_col: str = "width",
    end_col: str = "end",
) -> Tuple[list[str], list[int], list[int]]:
    """Extract genomic `(chroms, starts, widths)` from `adata.var` or `chr:start-end` var_names."""
    var = adata.var
    if chrom_col in var.columns and start_col in var.columns:
        chroms = var[chrom_col].astype(str).tolist()
        starts = [int(x) for x in var[start_col].to_numpy()]
        if width_col in var.columns:
            widths = [int(x) for x in var[width_col].to_numpy()]
        elif end_col in var.columns:
            ends = [int(x) for x in var[end_col].to_numpy()]
            widths = [max(1, e - s) for s, e in zip(starts, ends)]
        else:
            raise ValueError(
                f"adata.var has {chrom_col!r} and {start_col!r} but neither {width_col!r} nor {end_col!r}."
            )
        return chroms, starts, widths

    pat = re.compile(r"^([^:\s]+):(\d+)-(\d+)$")
    chroms, starts, widths = [], [], []
    for name in adata.var_names:
        m = pat.match(str(name))
        if not m:
            raise ValueError(
                "Could not parse genomic coordinates for INTAGLIO: provide `chrom`/`start`/`width` "
                "(or `end`) columns in `adata.var`, or name features as `chr:start-end`."
            )
        c, s_str, e_str = m.groups()
        s_val, e_val = int(s_str), int(e_str)
        chroms.append(c)
        starts.append(s_val)
        widths.append(max(1, e_val - s_val))
    return chroms, starts, widths


def pp(
    adata: Any,
    *,
    batch_key: str | None = None,
    sample_key: str | None = None,
    batch_idx: Any | None = None,
    layer: str | None = None,
    empty_profile: Any | None = None,
    empty_adata: Any | None = None,
    device: str = "auto",
    seed: int = 0,
    copy: bool = False,
    return_model: bool = False,
) -> Any:
    """Preprocess raw UMI counts with Meniscus (ambient removal, doublets, denoising & latent space).

    Preserves raw counts in ``adata.layers["counts"]`` (when ``layer=None``) and populates
    ``adata.obsm["X_panbiota"]``, ``adata.layers["panbiota_clean"]``,
    ``adata.obs["panbiota_doublet_prob"]``, and ``adata.obs["panbiota_ambient_fraction"]``.

    For multi-biopsy or multiplexed cohorts, pass ``sample_key`` to separate physical capture
    channels/lanes (PCR amplification factor, doublet simulation, and ambient decontamination)
    from the integration ``batch_key``: use the biopsy column when each biopsy is captured
    separately, or the channel/lane column when biopsies are hashed/multiplexed together. When
    ``sample_key=None``, Meniscus defaults to ``batch_key`` (or ``batch_idx`` when provided).
    """
    meniscus, spec, version = load_backend("pp", caller="pb.pp")
    t0 = time.perf_counter()

    src = schema.coerce_anndata(adata, copy=False)
    if sample_key is not None and sample_key not in src.obs.columns:
        raise KeyError(f"Column {sample_key!r} not found in adata.obs {list(src.obs.columns)}.")

    model = meniscus.Meniscus(device=device, seed=seed)
    extra_fit_kwargs: Dict[str, Any] = {}
    if sample_key is not None:
        import inspect

        ft_params = inspect.signature(model.fit_transform).parameters
        if "sample_key" not in ft_params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in ft_params.values()
        ):
            raise TypeError(
                f"Installed {spec.dist_name} {version} does not support `sample_key` in "
                "Meniscus.fit_transform(); upgrade to meniscus-sc>=0.8.0."
            )
        extra_fit_kwargs["sample_key"] = sample_key

    if empty_adata is not None:
        empty_adata = schema.coerce_anndata(empty_adata, copy=False)
    target = src.copy() if (copy and src is adata) else src
    counts_layer = schema.ensure_counts_layer(target, layer=layer)

    model.fit_transform(
        target,
        batch_key=batch_key,
        batch_idx=batch_idx,
        layer=counts_layer,
        empty_profile=empty_profile,
        empty_adata=empty_adata,
        copy=False,
        **extra_fit_kwargs,
    )

    target.obsm[schema.LATENT_KEY] = target.obsm["X_meniscus"]
    target.layers[schema.CLEAN_LAYER] = target.layers["meniscus_clean"]
    target.obs[schema.DOUBLET_PROB_KEY] = target.obs["meniscus_doublet_prob"]
    target.obs[schema.AMBIENT_FRAC_KEY] = target.obs["meniscus_ambient_fraction"]

    schema.record_step(
        target,
        step="pp",
        package=spec.dist_name,
        version=version,
        inputs={
            "layer": counts_layer,
            "batch_key": batch_key,
            "sample_key": sample_key,
            "device": device,
            "seed": seed,
        },
        outputs=[
            f"layers/{counts_layer}",
            f"layers/{schema.CLEAN_LAYER}",
            f"obsm/{schema.LATENT_KEY}",
            f"obs/{schema.DOUBLET_PROB_KEY}",
            f"obs/{schema.AMBIENT_FRAC_KEY}",
        ],
        elapsed_s=time.perf_counter() - t0,
        slots_written={
            "counts": f"layers/{counts_layer}",
            "clean": f"layers/{schema.CLEAN_LAYER}",
            "latent": f"obsm/{schema.LATENT_KEY}",
            "doublet_prob": f"obs/{schema.DOUBLET_PROB_KEY}",
            "ambient_fraction": f"obs/{schema.AMBIENT_FRAC_KEY}",
        },
        extra_meta={
            "K_star": int(target.uns.get("meniscus", {}).get("K_star", 0)),
            **(
                {"K_raw": int(target.uns["meniscus"]["K_raw"])}
                if isinstance(target.uns.get("meniscus"), dict) and "K_raw" in target.uns["meniscus"]
                else {}
            ),
            **(
                {"has_latent_structure": bool(target.uns["meniscus"]["has_latent_structure"])}
                if isinstance(target.uns.get("meniscus"), dict) and "has_latent_structure" in target.uns["meniscus"]
                else {}
            ),
        },
    )
    return (target, model) if return_model else target


def embed(
    adata: Any,
    *,
    use_rep: str | None = None,
    neighbors_key: str | None = None,
    n_components: int = 2,
    key_added: str = schema.EMBED_KEY,
    model: Any | None = None,
    device: str = "auto",
    seed: int = 42,
    copy: bool = False,
    return_model: bool = False,
    **meridian_kwargs: Any,
) -> Any:
    """Compute a 2D/3D multi-scale manifold embedding (or zero-drift online transform) with MERIDIAN.

    Automatically reads ``adata.obsm["X_panbiota"]`` (unless ``use_rep`` or ``neighbors_key`` is
    explicitly supplied) and writes ``adata.obsm["X_meridian"]``. Passing a fitted ``model``
    projects unseen cells via zero-drift online ``MERIDIAN.transform()``.

    Caution: MERIDIAN megascale streaming can pile points onto atlas atoms and curved unrolling
    can vary across seeds; see https://github.com/openevidence/meridian#honest-trade-offs-and-limitations.
    """
    meridian, spec, version = load_backend("embed", caller="pb.embed")
    t0 = time.perf_counter()

    target = schema.coerce_anndata(adata, copy=copy)
    if neighbors_key is not None and use_rep is not None:
        raise ValueError("Specify at most one of `use_rep` and `neighbors_key`.")

    rep: str | None = None
    if neighbors_key is None:
        rep = schema.resolve_latent(target, use_rep=use_rep, allow_X=True)
        mat = target.X if rep == "X" else target.obsm[rep]
        if mat.shape[1] == 0:
            raise ValueError(
                f"Representation {rep!r} has 0 features (no latent dimensions above noise); "
                "cannot run pb.embed()."
            )

    embed_kwargs: Dict[str, Any] = dict(meridian_kwargs)
    if model is None:
        embed_kwargs["n_components"] = n_components
        embed_kwargs["device"] = device
        embed_kwargs["seed"] = seed

    res = meridian.embed_anndata(
        target,
        use_rep=rep,
        neighbors_key=neighbors_key,
        key_added=key_added,
        model=model,
        copy=False,
        return_model=return_model,
        **embed_kwargs,
    )
    fitted_model = res[1] if return_model else None

    schema.record_step(
        target,
        step="embed",
        package=spec.dist_name,
        version=version,
        inputs={
            "use_rep": rep,
            "neighbors_key": neighbors_key,
            "mode": "transform" if model is not None else "fit",
            "n_components": int(target.obsm[key_added].shape[1]),
            **({"device": device, "seed": seed} if model is None else {}),
        },
        outputs=[f"obsm/{key_added}"],
        elapsed_s=time.perf_counter() - t0,
        slots_written={"embedding": f"obsm/{key_added}"},
    )
    return (target, fitted_model) if return_model else target


def cluster(
    adata: Any,
    *,
    use_rep: str | None = None,
    key_added: str = schema.CLUSTER_KEY,
    device: str = "auto",
    copy: bool = False,
) -> Any:
    """Run zero-tuning hierarchical clustering with FISSURE.

    Automatically reads ``adata.obsm["X_panbiota"]`` and writes ``adata.obs["panbiota_cluster"]``
    along with HDF5-safe hierarchy metadata in ``adata.uns[key_added]``.

    Caution: FISSURE can over-split skewed non-Gaussian nulls above 65,536 cells and miss rare
    populations at <=0.5%; see https://github.com/openevidence/fissure#known-limitations-v080.
    """
    fissure_mod, spec, version = load_backend("cluster", caller="pb.cluster")
    t0 = time.perf_counter()

    target = schema.coerce_anndata(adata, copy=copy)
    rep = schema.resolve_latent(target, use_rep=use_rep, allow_X=True)
    mat = target.X if rep == "X" else target.obsm[rep]
    if mat.shape[1] == 0:
        raise ValueError(
            f"Representation {rep!r} has 0 features (no latent dimensions above noise); "
            "cannot run pb.cluster()."
        )

    fissure_mod.tl.fissure(
        target,
        use_rep=rep,
        key_added=key_added,
        device=device,
        copy=False,
    )

    n_clusters = int(target.uns.get(key_added, {}).get("n_clusters", target.obs[key_added].nunique()))
    schema.record_step(
        target,
        step="cluster",
        package=spec.dist_name,
        version=version,
        inputs={"use_rep": rep, "device": device},
        outputs=[f"obs/{key_added}", f"uns/{key_added}"],
        elapsed_s=time.perf_counter() - t0,
        slots_written={"cluster": f"obs/{key_added}"},
        extra_meta={"n_clusters": n_clusters},
    )
    return target


def traj(
    adata: Any,
    *,
    use_rep: str | None = None,
    embedding_key: str | None = None,
    time_key: str | None = None,
    velocity_key: str | None = None,
    potency_key: str | None = None,
    root: Optional[int | str | Any] = None,
    root_cluster_key: str | None = None,
    counts_layer: str | None = None,
    device: str = "auto",
    random_state: int = 0,
    copy: bool = False,
    return_model: bool = False,
) -> Any:
    """Infer splicing-free manifold flow, pseudotime, cell cycles & fate probabilities with Rheon.

    Caution: Unrooted orientation is heuristic and seeded trajectories vary across ``random_state``;
    see https://github.com/openevidence/rheon#known-issues-090.
    """
    rheon, spec, version = load_backend("traj", caller="pb.traj")
    t0 = time.perf_counter()

    target = schema.coerce_anndata(adata, copy=copy)
    if getattr(target, "isbacked", False) and getattr(getattr(target, "file", None), "_filemode", "r") == "r":
        raise ValueError(
            "pb.traj() cannot write trajectory results to a read-only backed AnnData "
            "(backed='r'); reopen it with backed='r+' or call .to_memory() first."
        )
    rep = schema.resolve_latent(target, use_rep=use_rep, allow_X=False)
    emb_key = schema.resolve_embedding(target, embedding_key=embedding_key)
    c_layer = schema.resolve_counts_layer(target, layer=counts_layer)

    # Only bind root_cluster_key automatically when `root` actually matches a cluster label,
    # preserving direct cell-barcode root selection supported by Rheon.
    rc_key = root_cluster_key
    if rc_key is None and isinstance(root, str) and schema.CLUSTER_KEY in target.obs.columns:
        cluster_vals = set(target.obs[schema.CLUSTER_KEY].astype(str).unique())
        if root in cluster_vals and root not in target.obs_names:
            rc_key = schema.CLUSTER_KEY

    _, model = rheon.fit_anndata(
        target,
        use_rep=rep,
        time_key=time_key,
        velocity_key=velocity_key,
        potency_key=potency_key,
        root=root,
        root_cluster_key=rc_key,
        counts_layer=c_layer,
        embedding_key=emb_key,
        device=device,
        random_state=random_state,
        copy=False,
    )

    target.obs[schema.PSEUDOTIME_KEY] = target.obs["rheon_pseudotime"]
    if "rheon" in target.uns:
        target.uns["rheon"] = schema.sanitize_uns_for_h5ad(target.uns["rheon"])

    outputs = [f"obs/{schema.PSEUDOTIME_KEY}"]
    for col in ("rheon_pseudotime", "rheon_branch", "rheon_fate_entropy", "rheon_cyclic_phase"):
        if col in target.obs.columns:
            outputs.append(f"obs/{col}")
    for key in ("rheon_fate_probs", "rheon_velocity", "rheon_velocity_left"):
        if key in target.obsm:
            outputs.append(f"obsm/{key}")
    if "rheon_velocity_right" in target.uns:
        outputs.append("uns/rheon_velocity_right")
    if emb_key is not None:
        vel_emb_key = f"rheon_velocity_{emb_key.removeprefix('X_')}"
        if vel_emb_key in target.obsm:
            outputs.append(f"obsm/{vel_emb_key}")
        elif "rheon_velocity_umap" in target.obsm:
            outputs.append("obsm/rheon_velocity_umap")
    if "rheon" in target.uns:
        outputs.append("uns/rheon")

    # All-NaN or constant pseudotime is always "unavailable", even if Rheon also flagged cycle/orientation.
    pt_usable = _has_varying_finite_pseudotime(target, schema.PSEUDOTIME_KEY)
    pt_uncertainty = _rheon_summary_uncertainty(target)
    if pt_uncertainty is None and not pt_usable:
        pt_uncertainty = "pseudotime_constant_or_nan"
    no_fit = pt_uncertainty == "rheon_abstained" or not pt_usable

    traj_meta: Dict[str, Any] = {"inference_status": "unavailable" if no_fit else "completed"}
    if pt_uncertainty is not None:
        traj_meta["pseudotime_uncertainty"] = pt_uncertainty

    schema.record_step(
        target,
        step="traj",
        package=spec.dist_name,
        version=version,
        inputs={"use_rep": rep, "embedding_key": emb_key, "counts_layer": c_layer, "device": device},
        outputs=outputs,
        elapsed_s=time.perf_counter() - t0,
        slots_written={"pseudotime": f"obs/{schema.PSEUDOTIME_KEY}"},
        extra_meta=traj_meta,
    )
    return (target, model) if return_model else target


def da(
    adata: Any,
    *,
    condition: str | None = None,
    donor: str | None = None,
    sample_key: str | None = None,
    design: str | None = None,
    contrast: Any | None = None,
    use_rep: str | None = None,
    layer: str | None = None,
    alpha: float = 0.05,
    test_intrinsic: bool = False,
    align: str = "auto",
    n_draws: int | None = 250,
    seed: int = 0,
    block_key: str | None = None,
    device: str = "auto",
    copy: bool = False,
    return_result: bool = False,
) -> Any:
    """Test cluster-free donor-aware differential abundance & intrinsic state shifts with Fulcrum.

    Defaults to ``test_intrinsic=False`` to avoid Fulcrum's depth-confounded intrinsic-shift path.
    When ``contrast`` is omitted, tests the ``condition`` term of the design (all levels jointly for a
    multi-level factor), not whichever term an explicit ``design`` lists first.
    """
    fulcrum, spec, version = load_backend("da", caller="pb.da")
    t0 = time.perf_counter()

    target = schema.coerce_anndata(adata, copy=copy)
    rep = schema.resolve_latent(target, use_rep=use_rep, allow_X=False)
    c_layer = schema.resolve_counts_layer(target, layer=layer) if test_intrinsic else layer
    eff_sample_arg = sample_key or donor
    s_key, design_str, _ = _resolve_sample_design(
        target,
        condition=condition,
        donor=donor,
        sample_key=sample_key,
        design=design,
        contrast=contrast,
        auto_contrast=False,
    )
    if contrast is None and condition is not None:
        contrast = _condition_contrast(design_str, condition)

    import inspect

    fit_kwargs: Dict[str, Any] = dict(
        design=design_str,
        sample_key=s_key,
        contrast=contrast,
        use_rep=rep,
        layer=c_layer,
        alpha=alpha,
        test_intrinsic=test_intrinsic,
        align=align,
        n_draws=n_draws,
        seed=seed,
        device=device,
        copy=False,
    )
    if block_key is not None and "block_key" in inspect.signature(fulcrum.fit).parameters:
        if (
            design is None
            and align == "auto"
            and block_key == eff_sample_arg
            and s_key != block_key
            and condition is not None
            and condition in target.obs.columns
            and int(target.obs[condition].nunique(dropna=True)) == 2
            and int(target.obs.groupby(eff_sample_arg, observed=True)[condition].nunique(dropna=True).max()) == 2
        ):
            warnings.warn(
                f"Auto-generated paired design {design_str!r} with sample_key={s_key!r} already "
                f"stratifies by {block_key!r}; also passing block_key={block_key!r} leaves one "
                "block per stratum, switching Fulcrum WFR alignment from "
                "within-donor partner alignment to global leave-one-block-out alignment. "
                "Pass block_key=None to keep within-donor WFR alignment.",
                UserWarning,
                stacklevel=2,
            )
        fit_kwargs["block_key"] = block_key
    obs_cols = _active_obs_columns(
        target.obs, design_str, s_key, donor, sample_key, condition, block_key
    )
    with schema.numpy_backed(target, "obs", columns=obs_cols):  # Patsy rejects nullable dtypes in categorical terms.
        res = fulcrum.fit(target, **fit_kwargs)

    target.obs[schema.DA_LFC_KEY] = target.obs["fulcrum_da_lfc"]
    target.obs[schema.DA_FDR_KEY] = target.obs["fulcrum_da_fdr"]
    target.obs[schema.DA_SIG_KEY] = target.obs["fulcrum_da_sig"]

    outputs = [
        f"obs/{schema.DA_LFC_KEY}",
        f"obs/{schema.DA_FDR_KEY}",
        f"obs/{schema.DA_SIG_KEY}",
        "uns/fulcrum",
    ]
    if s_key == "panbiota_sample":
        outputs.append("obs/panbiota_sample")

    # Fulcrum returns all-ones FDR when it had no null to draw from (empty latent, or e.g. 1-vs-1 donors).
    # On fulcrum-sc >= 0.14 with explicit n_draws, 1-vs-1 designs with >=2 leaves still run draws while
    # clamping p >= p_min_attainable == 1.0, so p_min_attainable >= 1.0 is also unidentifiable/untested.
    p_min_att = getattr(res, "p_min_attainable", None)
    untested = (
        res.calibration_regime == "empty_latent"
        or getattr(res, "n_draws_used", None) == 0
        or (p_min_att is not None and float(p_min_att) >= 1.0)
    )

    schema.record_step(
        target,
        step="da",
        package=spec.dist_name,
        version=version,
        inputs={
            "use_rep": rep,
            "sample_key": s_key,
            "design": design_str,
            "contrast": res.contrast_name,
            "test_intrinsic": test_intrinsic,
            "block_key": block_key,
        },
        outputs=outputs,
        elapsed_s=time.perf_counter() - t0,
        slots_written={
            "da_lfc": f"obs/{schema.DA_LFC_KEY}",
            "da_fdr": f"obs/{schema.DA_FDR_KEY}",
            "da_sig": f"obs/{schema.DA_SIG_KEY}",
        },
        extra_meta={
            "inference_status": "unavailable" if untested else "completed",
            "n_sig_cells": None if untested else int(res.da_sig.sum()),
            "n_leaves": int(res.n_leaves),
            "calibration_regime": str(res.calibration_regime),
            **_doublet_prob_meta(target),
        },
    )
    return (target, res) if return_result else target


def _resolve_isocline_backend(backend: str) -> str:
    """Translate convenience `'cpu'` backend to a valid Isocline backend (`'cpp'` or `'numpy'`)."""
    if backend != "cpu":
        return backend
    try:
        from isocline._backends import resolve_backend

        return resolve_backend("cpp")
    except Exception:
        return "numpy"


def _classify_isocline_status(de_table: Any, diagnostics: Dict[str, Any]) -> Tuple[str, int | None]:
    """Distinguish completed DE inference from unestimable/unavailable inference (e.g., 0 residual df)."""
    import numpy as np

    d0_global = diagnostics.get("d0_global")
    d0_is_nan = isinstance(d0_global, (float, np.floating)) and bool(np.isnan(d0_global))

    has_finite_se = True
    if "se" in de_table.columns and len(de_table) > 0:
        se_vals = np.asarray(de_table["se"], dtype=np.float64)
        has_finite_se = bool(np.any(np.isfinite(se_vals)))

    if d0_is_nan or not has_finite_se:
        return "unavailable", None

    n_sig = int((de_table["padj"] < 0.05).sum()) if "padj" in de_table.columns else 0
    return "completed", n_sig


def de(
    adata: Any,
    *,
    donor: str | None = None,
    donor_key: str | None = None,
    condition: str | None = None,
    formula: str | None = None,
    contrast: Any | None = None,
    basis: str | None = "auto",
    strata_key: str | None = None,
    layer: str | None = None,
    donor_metadata: Any | None = None,
    block: str | None = None,
    compute_stratum_shrink: bool | None = None,
    backend: str = "auto",
    copy: bool = False,
    return_result: bool = False,
) -> Any:
    """Run donor-aware continuous single-cell differential expression with Isocline.

    With the default ``basis="auto"`` (and ``strata_key=None``), uses Isocline's condition-orthogonal
    ``"within_donor_pca"`` basis to avoid condition-driven splitting of shared cell states into
    disjoint micro-strata. Pass an explicit ``obsm`` key (e.g., ``basis="X_panbiota"``), discrete
    ``strata_key="panbiota_cluster"``, or ``basis=None`` (global pseudobulk) to override.

    For paired or repeated-measures multi-biopsy designs, pass ``block`` naming the donor/patient
    column in ``adata.obs`` (or in ``donor_metadata`` when provided) to forward blocking into
    ``isocline.de(..., block=...)`` (fixed-effect block-Schur for within-block contrasts, or
    random-intercept GLS for between-block contrasts). Pass a biopsy/sample-level ``donor_key``
    (or use auto-paired ``donor=`` with ``condition=``, which constructs ``panbiota_sample``);
    if each block has only one sample, Isocline keeps ``block_mode="none"``. (In ``pb.da()``, the
    analogous Fulcrum parameter is named ``block_key``.)
    """
    isocline, spec, version = load_backend("de", caller="pb.de")
    t0 = time.perf_counter()

    src = schema.coerce_anndata(adata, copy=False)
    extra_de_kwargs: Dict[str, Any] = {}
    if block is not None:
        import inspect

        if donor_metadata is not None:
            if hasattr(donor_metadata, "columns") and block not in donor_metadata.columns:
                raise ValueError(
                    f"block column {block!r} not found in donor_metadata {list(donor_metadata.columns)}."
                )
        elif block not in src.obs.columns:
            raise ValueError(
                f"block column {block!r} not found in adata.obs {list(src.obs.columns)}."
            )
        de_params = inspect.signature(isocline.de).parameters
        if "block" not in de_params and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in de_params.values()
        ):
            raise TypeError(
                f"Installed {spec.dist_name} {version} does not support `block` in "
                "isocline.de(); upgrade to isocline>=0.3.3."
            )
        extra_de_kwargs["block"] = block

    target = src.copy() if (copy and src is adata) else src
    c_layer = schema.resolve_counts_layer(target, layer=layer)
    d_key, formula_str, contrast_val = _resolve_sample_design(
        target,
        condition=condition,
        donor=donor,
        sample_key=donor_key,
        design=formula,
        contrast=contrast,
        donor_metadata=donor_metadata,
        auto_contrast=True,
    )

    if basis == "auto":
        basis_rep = None if strata_key is not None else "within_donor_pca"
    else:
        basis_rep = basis

    if compute_stratum_shrink is not None:
        extra_de_kwargs["compute_stratum_shrink"] = compute_stratum_shrink
    eff_backend = _resolve_isocline_backend(backend)
    donor_metadata = _numpy_backed_frame(donor_metadata)
    obs_cols = _active_obs_columns(
        target.obs, formula_str, d_key, donor, donor_key, condition, strata_key, block
    )
    with schema.numpy_backed(target, "obs", columns=obs_cols):
        res = isocline.de(
            target,
            donor_key=d_key,
            formula=formula_str,
            contrast=contrast_val,
            basis=basis_rep,
            strata_key=strata_key,
            layer=c_layer,
            donor_metadata=donor_metadata,
            backend=eff_backend,
            **extra_de_kwargs,
        )

    de_table = res.table.copy()
    if "gene" in de_table.columns:
        de_table.index = de_table["gene"].astype(str)
        de_table.index.name = None
    target.uns[schema.DE_UNS_KEY] = de_table

    diag = res.diagnostics if isinstance(getattr(res, "diagnostics", None), dict) else {}
    if "basis_used" in diag:
        effective_basis = diag["basis_used"]
    elif diag.get("mode") in ("bulk_unified", "global_pseudobulk"):
        effective_basis = None
    else:
        effective_basis = basis_rep
    inference_status, n_sig = _classify_isocline_status(de_table, diag)

    outputs = [f"uns/{schema.DE_UNS_KEY}"]
    if d_key == "panbiota_sample":
        outputs.append("obs/panbiota_sample")

    meta: Dict[str, Any] = {
        "inference_status": inference_status,
        "n_genes": int(len(de_table)),
        "n_sig_fdr05": n_sig,
        "isocline_mode": str(diag.get("mode", "unknown")),
        **_doublet_prob_meta(target),
    }
    if diag.get("block_mode") is not None:
        meta["block_mode"] = str(diag["block_mode"])
    if "n_strata_identifiable" in diag:
        meta["n_strata_identifiable"] = int(diag["n_strata_identifiable"])
    if "reference_measure_mode" in diag:
        meta["reference_measure_mode"] = str(diag["reference_measure_mode"])

    schema.record_step(
        target,
        step="de",
        package=spec.dist_name,
        version=version,
        inputs={
            "donor_key": d_key,
            "formula": formula_str,
            "contrast": str(contrast_val),
            "basis": effective_basis,
            "requested_basis": basis,
            "strata_key": strata_key,
            "layer": c_layer,
            "block": block,
        },
        outputs=outputs,
        elapsed_s=time.perf_counter() - t0,
        slots_written={"de": f"uns/{schema.DE_UNS_KEY}"},
        extra_meta=meta,
    )
    return (target, res) if return_result else target


def de_bulk(
    counts: Any,
    metadata: Any,
    formula: str,
    contrast: Any,
    *,
    gene_names: Sequence[str] | None = None,
    backend: str = "auto",
) -> Any:
    """Run zero-tuning bulk RNA-seq differential expression with Isocline.
    """
    isocline, _, _ = load_backend("de", caller="pb.de_bulk")
    if not (hasattr(counts, "shape") or isinstance(counts, (list, tuple))):
        from ._pbx import is_pbx_source

        if is_pbx_source(counts):
            pbx_ad = schema.read_anndata(counts)
            counts = pbx_ad.X
            if metadata is None:
                metadata = pbx_ad.obs
            if gene_names is None:
                gene_names = list(pbx_ad.var_names)
    return isocline.bulk(
        counts=counts,
        metadata=_numpy_backed_frame(metadata),
        formula=formula,
        contrast=contrast,
        gene_names=gene_names,
        backend=_resolve_isocline_backend(backend),
    )


def _resolve_grn_tf_names(
    gene_names: Sequence[str],
    tf_names: Optional[Sequence[str | int]],
) -> list[str]:
    """Resolve `tf_names` to ordered gene name strings matching `nomos.Nomos.fit`."""
    import numpy as np

    genes = [str(g) for g in gene_names]
    if tf_names is None:
        return genes
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    resolved: Dict[int, str] = {}  # Keyed by column so repeated TFs collapse as they do in Nomos.
    for t in tf_names:
        if isinstance(t, (int, np.integer)) and not isinstance(t, (bool, np.bool_)):
            ti = int(t)
            if 0 <= ti < len(genes):
                resolved.setdefault(ti, genes[ti])
        else:
            ts = str(t)
            if ts in gene_to_idx:
                if len(gene_to_idx) < len(genes) and genes.count(ts) > 1:
                    raise ValueError(
                        f"`tf_names` entry {ts!r} matches several columns of `adata.var_names`; "
                        "pass its integer column index or make the names unique."
                    )
                resolved.setdefault(gene_to_idx[ts], ts)
    if not resolved:
        raise ValueError("None of the supplied `tf_names` matched `adata.var_names`.")
    return list(resolved.values())


def _align_grn_prior(
    prior: Any,
    resolved_tfs: Sequence[str],
    gene_names: Sequence[str],
) -> Tuple[Any, bool]:
    """Align a `pd.DataFrame` TF x Gene prior strictly by name; leave raw arrays untouched."""
    import numpy as np
    import pandas as pd

    if prior is None or not isinstance(prior, pd.DataFrame):
        return prior, False

    row_labels = [str(x) for x in prior.index]
    col_labels = [str(x) for x in prior.columns]
    if len(set(row_labels)) != len(row_labels):
        raise ValueError("`prior` DataFrame contains duplicate TF row labels in `prior.index`.")
    if len(set(col_labels)) != len(col_labels):
        raise ValueError("`prior` DataFrame contains duplicate gene column labels in `prior.columns`.")

    tf_list = [str(t) for t in resolved_tfs]
    gene_list = [str(g) for g in gene_names]
    row_set, col_set = set(row_labels), set(col_labels)
    tf_set, gene_set = set(tf_list), set(gene_list)

    if row_set != tf_set or col_set != gene_set:
        hint = ""
        if row_set == gene_set and col_set == tf_set:
            hint = " Hint: `prior` appears transposed (expected TF rows x gene columns); pass `prior.T`."
        problems = []
        missing_tfs = sorted(tf_set - row_set)
        extra_tfs = sorted(row_set - tf_set)
        missing_genes = sorted(gene_set - col_set)
        extra_genes = sorted(col_set - gene_set)
        if missing_tfs:
            problems.append(f"missing {len(missing_tfs)} TF(s) (e.g. {missing_tfs[:5]})")
        if extra_tfs:
            problems.append(f"{len(extra_tfs)} extra TF(s) not in tf_names (e.g. {extra_tfs[:5]})")
        if missing_genes:
            problems.append(f"missing {len(missing_genes)} gene(s) (e.g. {missing_genes[:5]})")
        if extra_genes:
            problems.append(f"{len(extra_genes)} extra gene(s) not in adata.var_names (e.g. {extra_genes[:5]})")
        raise ValueError(
            "`prior` DataFrame names do not match resolved `(tf_names, adata.var_names)`: "
            + "; ".join(problems)
            + "."
            + hint
        )

    aligned = prior.copy()
    aligned.index = pd.Index(row_labels)
    aligned.columns = pd.Index(col_labels)
    return aligned.loc[tf_list, gene_list].to_numpy(dtype=np.float64), True


def _has_varying_finite_pseudotime(adata: Any, pt_key: str) -> bool:
    """Return True when `adata.obs[pt_key]` has at least two distinct finite numeric values."""
    if pt_key not in adata.obs.columns:
        return False
    import numpy as np
    import pandas as pd

    vals = pd.to_numeric(adata.obs[pt_key], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    finite = vals[np.isfinite(vals)]
    return finite.size > 0 and float(np.std(finite)) > 0.0


def _rheon_summary_uncertainty(adata: Any) -> str | None:
    """Return a reason code from `adata.uns['rheon']['summary']` if abstained or unoriented."""
    rheon_uns = adata.uns.get("rheon")
    if isinstance(rheon_uns, dict):
        summary = rheon_uns.get("summary")
        if isinstance(summary, dict):
            if bool(summary.get("abstained", False)):
                return "rheon_abstained"
            comps = summary.get("components")
            comp_list = (
                list(comps.values())
                if isinstance(comps, dict)
                else (list(comps) if isinstance(comps, (list, tuple)) else [])
            )
            if comp_list:
                has_oriented_dynamic = False
                for comp in comp_list:
                    if not isinstance(comp, dict):
                        continue
                    if bool(comp.get("is_static", False)):
                        continue
                    orient_val = comp.get("orientation_identifiable")
                    if orient_val is not None and not bool(orient_val):
                        return "rheon_orientation_unidentifiable"
                    if comp.get("regime") != "pure_cycle":
                        has_oriented_dynamic = True
                if not has_oriented_dynamic:
                    return "rheon_no_oriented_trajectory"
    return None


def _check_rheon_pseudotime_uncertainty(adata: Any, pt_key: str) -> str | None:
    """Return a reason code if canonical Rheon pseudotime is abstained or direction-unidentifiable."""
    reason = _rheon_summary_uncertainty(adata)
    if reason is not None:
        return reason
    if pt_key in adata.obs.columns and not _has_varying_finite_pseudotime(adata, pt_key):
        return "pseudotime_constant_or_nan"
    return None


def _sanitize_nomos_covariate(
    adata: Any,
    key: Optional[str | Any],
    *,
    param_name: str,
) -> Optional[str | Any]:
    """Skip obs covariate key if it contains NaN/None values (avoids Nomos batch_key None crash)."""
    if key is None:
        return None
    if isinstance(key, str):
        if key not in adata.obs.columns:
            raise KeyError(f"{param_name}={key!r} not found in adata.obs.")
        col = adata.obs[key]
        if col.isna().any():
            warnings.warn(
                f"Skipping {param_name}={key!r} in pb.grn() because adata.obs[{key!r}] contains "
                "missing (NaN/None) values.",
                UserWarning,
                stacklevel=3,
            )
            return None
        return key
    import pandas as pd

    if pd.isna(key).any():
        warnings.warn(
            f"Skipping array `{param_name}` in pb.grn() because it contains missing (NaN/None) values.",
            UserWarning,
            stacklevel=3,
        )
        return None
    return key


def grn(
    adata: Any,
    *,
    tf_names: Optional[Iterable[str | int]] = None,
    layer: str | None = None,
    pseudotime: Optional[str | Any] = None,
    use_pseudotime: bool = False,
    prior: Any | None = None,
    split_key: Optional[str | Any] = None,
    batch_key: Optional[str | Any] = None,
    donor_key: Optional[str | Any] = None,
    compute_fdr: bool = True,
    fdr_alpha: float = 0.05,
    key_added: str = "nomos",
    device: str = "auto",
    seed: int = 42,
    copy: bool = False,
    return_result: bool = False,
) -> Any:
    """Infer causal gene regulatory networks with Nomos.

    Defaults to raw counts (``adata.layers["counts"]`` if present, else ``adata.X``) so Nomos runs
    on its calibrated count regime rather than denoised fractional values; pass ``layer=...`` to
    override explicitly.

    Defaults to ``use_pseudotime=False`` so unoriented or seed-sensitive Rheon trajectories are not
    wired into Nomos automatically; pass ``pseudotime=...`` or ``use_pseudotime=True`` to opt in
    (with Rheon uncertainty checks enforced).

    When ``prior`` is a ``pandas.DataFrame`` (such as from ``intaglio.to_nomos_prior``), rows and
    columns are validated and aligned strictly by TF/gene name rather than positional order. Use
    soft ``prior=`` rather than hard ``prior_mask=``.

    Nomos takes one grouping, so when both ``batch_key`` and ``donor_key`` are given, cells are
    grouped by the pair.

    Caution: Nomos Mirror e-BH edge selection varies across seeds and row orders and depth nulls
    can leak at large scale; see https://github.com/openevidence/nomos#known-issues-213.
    """
    import inspect
    import pandas as pd

    nomos, spec, version = load_backend("grn", caller="pb.grn")
    t0 = time.perf_counter()

    target = schema.coerce_anndata(adata, copy=copy)
    expr_layer = schema.resolve_counts_layer(target, layer=layer)

    gene_names = [str(g) for g in target.var_names]
    if tf_names is not None:
        tf_names = list(tf_names)
    if isinstance(prior, pd.DataFrame):
        resolved_tfs = _resolve_grn_tf_names(gene_names, tf_names)
        prior_arg, prior_aligned = _align_grn_prior(prior, resolved_tfs, gene_names)
    else:
        if gene_names:
            _resolve_grn_tf_names(gene_names, tf_names)
        prior_arg, prior_aligned = prior, False

    if pseudotime is not None:
        pt_arg = pseudotime
    elif use_pseudotime:
        pt_arg = schema.resolve_pseudotime(target, pseudotime=None)
    else:
        pt_arg = None

    pt_uncertainty: str | None = None
    pt_skipped_reason: str | None = None
    if isinstance(pt_arg, str) and pt_arg in schema.PSEUDOTIME_FALLBACK_ORDER:
        reason = _check_rheon_pseudotime_uncertainty(target, pt_arg)
        if reason is not None:
            if pseudotime is None:
                warnings.warn(
                    f"Skipping automatic canonical pseudotime {pt_arg!r} in pb.grn() because Rheon "
                    f"reported `{reason}`; running Nomos without an unoriented time arrow. "
                    f"Pass `pseudotime={pt_arg!r}` explicitly to override.",
                    UserWarning,
                    stacklevel=2,
                )
                pt_arg = None
                pt_skipped_reason = reason
            else:
                warnings.warn(
                    f"Explicit pseudotime {pt_arg!r} passed to pb.grn() was flagged by Rheon as "
                    f"`{reason}`; causal edge directions may not be identifiable.",
                    UserWarning,
                    stacklevel=2,
                )
                pt_uncertainty = reason

    eff_batch_key = _sanitize_nomos_covariate(target, batch_key, param_name="batch_key")
    eff_donor_key = _sanitize_nomos_covariate(target, donor_key, param_name="donor_key")
    fit_batch_key, fit_donor_key = eff_batch_key, eff_donor_key
    if eff_batch_key is not None and eff_donor_key is not None:
        # Nomos raises if given both, so pass one label per batch and donor pair.
        cols = [target.obs[k] if isinstance(k, str) else k for k in (eff_batch_key, eff_donor_key)]
        fit_batch_key, fit_donor_key = pd.factorize(pd.MultiIndex.from_arrays(cols))[0], None

    nomos_params = inspect.signature(nomos.fit).parameters
    fit_kwargs: Dict[str, Any] = dict(
        tf_names=tf_names,
        layer=expr_layer,
        pseudotime=pt_arg,
        prior=prior_arg,
        split_key=split_key,
        compute_fdr=compute_fdr,
        fdr_alpha=fdr_alpha,
        device=device,
        seed=seed,
    )
    if fit_batch_key is not None and "batch_key" in nomos_params:
        fit_kwargs["batch_key"] = fit_batch_key
    if fit_donor_key is not None and "donor_key" in nomos_params:
        fit_kwargs["donor_key"] = fit_donor_key

    res = nomos.fit(target, **fit_kwargs)
    res.to_anndata(target, key=key_added)

    if not compute_fdr:
        grn_status = "disabled"
        n_edges: int | None = None
    elif res.selected is None:
        grn_status = "unavailable"
        n_edges = None
    else:
        grn_status = "completed"
        n_edges = int(res.selected.sum())

    split_key_rec = (
        split_key if isinstance(split_key, str) else ("array" if split_key is not None else None)
    )
    step_inputs: Dict[str, Any] = {
        "layer": expr_layer,
        "pseudotime": pt_arg if isinstance(pt_arg, str) else ("array" if pt_arg is not None else None),
        "split_key": split_key_rec,
        "batch_key": eff_batch_key if isinstance(eff_batch_key, str) else ("array" if eff_batch_key is not None else None),
        "donor_key": eff_donor_key if isinstance(eff_donor_key, str) else ("array" if eff_donor_key is not None else None),
        "compute_fdr": bool(compute_fdr),
        "fdr_alpha": float(fdr_alpha),
        "n_tfs": len(res.tf_names),
        "device": device,
        "prior_aligned_by_name": prior_aligned,
    }
    if pt_skipped_reason is not None:
        step_inputs["pseudotime_skipped_reason"] = pt_skipped_reason
    if pt_uncertainty is not None:
        step_inputs["pseudotime_uncertainty"] = pt_uncertainty

    schema.record_step(
        target,
        step="grn",
        package=spec.dist_name,
        version=version,
        inputs=step_inputs,
        outputs=[f"uns/{key_added}"],
        elapsed_s=time.perf_counter() - t0,
        slots_written={"grn": f"uns/{key_added}"},
        extra_meta={
            "inference_status": grn_status,
            "n_tfs": len(res.tf_names),
            "n_genes": len(res.gene_names),
            "n_selected_edges": n_edges,
            **_doublet_prob_meta(target),
        },
    )
    return (target, res) if return_result else target


def spatial(
    adata: Any,
    *,
    spatial_key: str = "spatial",
    n_domains: int | None = None,
    run_svgs: bool = True,
    lr_pairs: list[dict | tuple] | str | None = None,
    prior_free: bool = True,
    include_nonlinear: bool = True,
    discover_downstream_program: bool = True,
    normalize: bool | None = None,
    device: str = "auto",
    operator: str = "auto",
    seed: int = 0,
    copy: bool = False,
    return_model: bool = False,
) -> Any:
    """Identify spatial domains, SVGs, and cell-cell signaling with SOLSTICE.

    Writes ``adata.obs["panbiota_spatial_domain"]`` and mirrors ``X_solstice`` to
    ``adata.obsm["X_panbiota"]`` if absent or if it still matches the previous ``X_solstice``.
    """
    import inspect
    import numpy as np
    import scipy.sparse as sp

    solstice, spec, version = load_backend("spatial", caller="pb.spatial")
    from solstice.anndata_io import _is_raw_integer_counts
    import solstice.anndata_io as solstice_anndata_io

    t0 = time.perf_counter()
    target = schema.coerce_anndata(adata, copy=copy)
    has_lr_pairs = lr_pairs is not None and len(lr_pairs) > 0
    prev_lat_arr, prev_sol_arr = (
        None if value is None or sp.issparse(value) else np.asarray(value)
        for value in (target.obsm.get(schema.LATENT_KEY), target.obsm.get("X_solstice"))
    )
    owns_latent = (
        prev_lat_arr is not None
        and prev_sol_arr is not None
        and prev_lat_arr.shape == prev_sol_arr.shape
        # equal_nan raises TypeError on non-numeric data, such as a DataFrame of labels.
        and np.issubdtype(prev_lat_arr.dtype, np.number)
        and np.issubdtype(prev_sol_arr.dtype, np.number)
        and np.array_equal(prev_lat_arr, prev_sol_arr, equal_nan=True)
    )
    model = solstice.SOLSTICE(device=device, operator=operator, seed=seed)

    # Use SOLSTICE's exact raw-count detector so behavior is identical with or without scanpy.
    is_raw = bool(_is_raw_integer_counts(target.X))
    do_norm = normalize if normalize is not None else is_raw
    if do_norm and is_raw:
        schema.ensure_counts_layer(target)

    # Only fall back to local CP10k+log1p for legacy SOLSTICE (<0.6.0) without built-in
    # normalization when scanpy is missing. SOLSTICE 0.6.0 to 0.7.1 normalize internally,
    # and >=0.7.2 uses its depth-invariant count model on raw counts when normalize is True/None.
    ver_match = re.match(r"^\s*(\d+)\.(\d+)", version)
    ver_mm = (int(ver_match.group(1)), int(ver_match.group(2))) if ver_match else None
    solstice_has_builtin_norm = (
        callable(getattr(solstice_anndata_io, "_normalize_cp10k_log1p", None))
        or (ver_mm is not None and ver_mm >= (0, 6))
    )
    fit_target = target
    norm_arg = normalize
    normalized_without_scanpy = False
    if do_norm and not solstice_has_builtin_norm and importlib.util.find_spec("scanpy") is None:
        X_in = target.X
        X_csr = X_in.tocsr().astype(np.float32, copy=True) if sp.issparse(X_in) else sp.csr_matrix(X_in, dtype=np.float32)
        row_sums = np.asarray(X_csr.sum(axis=1)).ravel()
        scale = np.where(row_sums > 0, 1e4 / np.where(row_sums > 0, row_sums, 1.0), 0.0).astype(np.float32)
        X_norm = sp.diags(scale) @ X_csr
        X_norm.data = np.log1p(X_norm.data)
        fit_target = target.copy()
        fit_target.X = X_norm
        norm_arg = False
        normalized_without_scanpy = True

    fit_params = inspect.signature(model.fit_anndata).parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fit_params.values())
    fit_kwargs: Dict[str, Any] = {
        "spatial_key": spatial_key,
        "n_domains": n_domains,
        "run_svgs": run_svgs,
        "lr_pairs": lr_pairs,
        "normalize": norm_arg,
    }
    for kw_name, kw_val in (
        ("prior_free", prior_free),
        ("include_nonlinear", include_nonlinear),
        ("discover_downstream_program", discover_downstream_program),
    ):
        if accepts_varkw or kw_name in fit_params:
            fit_kwargs[kw_name] = kw_val

    _missing_ccc = object()
    prev_ccc_objs = {
        k: fit_target.uns.get(k, _missing_ccc)
        for k in ("solstice_ccc_responses", "solstice_ccc_by_cell_type")
    }
    model.fit_anndata(fit_target, **fit_kwargs)

    if fit_target is not target:
        for col in ("solstice_domain", "solstice_niche_score"):
            if col in fit_target.obs.columns:
                target.obs[col] = fit_target.obs[col]
        for k in ("X_solstice", "X_solstice_h1"):
            if k in fit_target.obsm:
                target.obsm[k] = fit_target.obsm[k]
        for col in ("solstice_svg_pval", "solstice_svg_qval", "solstice_svg_category"):
            if col in fit_target.var.columns:
                target.var[col] = fit_target.var[col]
        for k in list(fit_target.uns.keys()):
            if k.startswith("solstice"):
                target.uns[k] = fit_target.uns[k]

    if normalized_without_scanpy:
        model._anndata_normalized_ = True
        if isinstance(target.uns.get("solstice_meta"), dict):
            target.uns["solstice_meta"]["normalized"] = True

    target.obs[schema.SPATIAL_DOMAIN_KEY] = target.obs["solstice_domain"]
    outputs = [
        f"obs/{schema.SPATIAL_DOMAIN_KEY}",
        "obs/solstice_domain",
        "obs/solstice_niche_score",
        "obsm/X_solstice",
        "obsm/X_solstice_h1",
        "uns/solstice_meta",
    ]
    slots: Dict[str, str] = {"spatial_domain": f"obs/{schema.SPATIAL_DOMAIN_KEY}"}
    if do_norm and is_raw and schema.COUNTS_LAYER in target.layers:
        outputs.append(f"layers/{schema.COUNTS_LAYER}")
        slots["counts"] = f"layers/{schema.COUNTS_LAYER}"
    if schema.LATENT_KEY not in target.obsm or owns_latent:
        target.obsm[schema.LATENT_KEY] = target.obsm["X_solstice"]
        outputs.append(f"obsm/{schema.LATENT_KEY}")
        slots["latent"] = f"obsm/{schema.LATENT_KEY}"
    if run_svgs:
        outputs.extend(["var/solstice_svg_pval", "var/solstice_svg_qval", "var/solstice_svg_category"])
    if has_lr_pairs:
        if "solstice_ccc" in target.uns:
            outputs.append("uns/solstice_ccc")
        if "prior_free" in fit_kwargs and prior_free and "solstice_ccc_downstream" in target.uns:
            outputs.append("uns/solstice_ccc_downstream")
        for ccc_k in ("solstice_ccc_responses", "solstice_ccc_by_cell_type"):
            if ccc_k in target.uns and target.uns[ccc_k] is not prev_ccc_objs[ccc_k]:
                outputs.append(f"uns/{ccc_k}")

    schema.record_step(
        target,
        step="spatial",
        package=spec.dist_name,
        version=version,
        inputs={"spatial_key": spatial_key, "n_domains": n_domains, "run_svgs": run_svgs, "device": device},
        outputs=outputs,
        elapsed_s=time.perf_counter() - t0,
        slots_written=slots,
        extra_meta={
            # As in pb.grn, the status tracks the hypothesis tests (SVGs and/or LR signaling); domains are always computed.
            "inference_status": "completed" if (run_svgs or has_lr_pairs) else "disabled",
            "n_domains": int(target.obs[schema.SPATIAL_DOMAIN_KEY].nunique()),
        },
    )
    return (target, model) if return_model else target


def atac(
    adata: Any | None = None,
    *,
    frag_path: str | Path | None = None,
    barcodes: Sequence[str] | None = None,
    chrom_sizes: Dict[str, int] | None = None,
    fasta_path: str | Path | None = None,
    shard_dir: str | Path | None = None,
    chrom_col: str = "chrom",
    start_col: str = "start",
    width_col: str = "width",
    end_col: str = "end",
    gc_col: str | None = None,
    max_rank: int = 48,
    n_neighbors: int = 15,
    fit_tn5: bool = True,
    device: str = "auto",
    seed: int = 0,
    copy: bool = False,
    return_model: bool = False,
) -> Any:
    """Embed peak-free scATAC-seq data with INTAGLIO from either an AnnData tile matrix or fragments file.

    Writes ``adata.obsm["X_intaglio"]``, ``adata.obsm["X_panbiota"]``, and
    ``adata.obs["panbiota_doublet_prob"]`` (sigmoid-mapped diploid allelic collision score).

    Caution: Pass fragment-count matrices rather than 2x Tn5 insertion-count matrices, which inflate
    latent rank; see https://github.com/openevidence/intaglio#known-issues-044.
    """
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    intaglio, spec, version = load_backend("atac", caller="pb.atac")
    t0 = time.perf_counter()
    model = intaglio.Intaglio(device=device, seed=seed)

    if frag_path is not None:
        if barcodes is None or chrom_sizes is None:
            raise ValueError("`frag_path` requires both `barcodes` and `chrom_sizes`.")
        emb = model.fit_fragments(
            frag_path=frag_path,
            barcodes=barcodes,
            chrom_sizes=chrom_sizes,
            fasta_path=fasta_path,
            shard_dir=shard_dir,
            max_rank=max_rank,
            n_neighbors=n_neighbors,
            fit_tn5=fit_tn5,
        )
        ds = getattr(model, "dataset", None)
        if ds is not None and hasattr(ds, "X_leaf"):
            obs_index = pd.Index([str(b) for b in getattr(ds, "barcodes", barcodes)])
            chrom_list = list(getattr(ds, "chroms", []))
            c_idx = np.asarray(ds.leaf_chrom_idx, dtype=np.int64)
            starts = np.asarray(ds.leaf_start_bp, dtype=np.int64)
            widths = np.asarray(ds.leaf_width_bp, dtype=np.int64)
            chrom_names = [chrom_list[i] if 0 <= i < len(chrom_list) else str(i) for i in c_idx]
            var_index = pd.Index([f"{c}:{s}-{s + w}" for c, s, w in zip(chrom_names, starts, widths)])
            var_df = pd.DataFrame(
                {"chrom": chrom_names, "start": starts, "width": widths},
                index=var_index,
            )
            if getattr(ds, "leaf_gc", None) is not None:
                var_df["gc"] = np.asarray(ds.leaf_gc, dtype=np.float32)
            target = ad.AnnData(
                X=ds.X_leaf.tocsr(),
                obs=pd.DataFrame(index=obs_index),
                var=var_df,
            )
        else:
            target = ad.AnnData(
                X=sp.csr_matrix((emb.embedding.shape[0], 0), dtype=np.float32),
                obs=pd.DataFrame(index=pd.Index([str(b) for b in barcodes])),
            )
        input_mode = "fragments"
    elif adata is not None:
        target = schema.coerce_anndata(adata, copy=copy)
        chroms, starts, widths = _parse_region_var(
            target, chrom_col=chrom_col, start_col=start_col, width_col=width_col, end_col=end_col
        )
        X_csr = target.X.tocsr() if sp.issparse(target.X) else sp.csr_matrix(target.X)
        feat_gc = np.asarray(target.var[gc_col], dtype=np.float32) if (gc_col and gc_col in target.var.columns) else None
        emb = model.fit_tile_matrix(
            X_csr,
            chroms=chroms,
            starts=starts,
            widths=widths,
            barcodes=list(target.obs_names),
            feature_gc=feat_gc,
            max_rank=max_rank,
            n_neighbors=n_neighbors,
        )
        input_mode = "tile_matrix"
    else:
        raise ValueError("Provide either `adata` (tile/region AnnData) or `frag_path` (fragments.tsv.gz).")

    Z = np.asarray(emb.embedding, dtype=np.float32)
    target.obsm["X_intaglio"] = Z
    target.obsm[schema.LATENT_KEY] = Z
    target.obs[schema.DOUBLET_PROB_KEY] = np.asarray(emb.doublet_posterior, dtype=np.float32)
    target.obs["intaglio_doublet_z"] = np.asarray(emb.doublet_collision_z, dtype=np.float32)
    target.uns["intaglio"] = {
        "rank": int(emb.rank),
        "n_input_leaves": int(emb.n_input_leaves),
        "n_selected_features": int(emb.n_selected_features),
        "null_spectral_edge": float(emb.null_spectral_edge),
    }

    schema.record_step(
        target,
        step="atac",
        package=spec.dist_name,
        version=version,
        inputs={"mode": input_mode, "max_rank": max_rank, "n_neighbors": n_neighbors, "device": device},
        outputs=[
            "obsm/X_intaglio",
            f"obsm/{schema.LATENT_KEY}",
            f"obs/{schema.DOUBLET_PROB_KEY}",
            "uns/intaglio",
        ],
        elapsed_s=time.perf_counter() - t0,
        slots_written={
            "latent": f"obsm/{schema.LATENT_KEY}",
            "doublet_prob": f"obs/{schema.DOUBLET_PROB_KEY}",
        },
        extra_meta={"rank": int(emb.rank)},
    )
    return (target, model) if return_model else target


def segment(
    transcripts_path: str | Path,
    *,
    x_col: str | None = None,
    y_col: str | None = None,
    z_col: str | None = None,
    gene_col: str | None = None,
    prior_col: str | None = None,
    weight_col: str | None = None,
    backend: str = "auto",
    n_threads: int = 1,
    compute_polygons: bool = False,
    return_result: bool = False,
) -> Any:
    """Segment 2D/3D subcellular spatial transcripts into a canonical AnnData with SEPTUM.

    Loads raw transcripts (Xenium/CosMx/MERFISH parquet or CSV), runs zero-tuning SEPTUM
    segmentation (using nuclear/stain priors when present), and returns a canonical ``AnnData``
    with raw counts in ``X`` and ``layers["counts"]`` plus cell centroids in ``obsm["spatial"]``
    ready to pass directly into ``pb.spatial()`` or ``pb.run_spatial()``.

    Caution: Supply nuclear priors whenever available (stain-free mode lowers cytoplasm F1 on
    real tissues); see https://github.com/openevidence/septum#known-limitations.
    """
    septum, spec, version = load_backend("segment", caller="pb.segment")
    t0 = time.perf_counter()

    tx = septum.load_transcripts(
        transcripts_path,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        gene_col=gene_col,
        prior_col=prior_col,
        weight_col=weight_col,
    )
    res = septum.segment(
        tx["x"],
        tx["y"],
        tx["gene_id"],
        z=tx.get("z"),
        prior_cell_id=tx.get("prior_cell_id"),
        weights=tx.get("weights"),
        backend=backend,
        n_threads=n_threads,
        gene_names=tx.get("gene_names"),
        compute_polygons=compute_polygons,
    )
    adata = res.to_anndata(
        tx["x"],
        tx["y"],
        tx["gene_id"],
        z=tx.get("z"),
        gene_names=tx.get("gene_names"),
        weights=tx.get("weights"),
    )
    schema.ensure_counts_layer(adata)

    diag = getattr(res, "diagnostics", None)
    attr_conv = getattr(res, "converged", None)
    diag_conv = diag.get("converged") if isinstance(diag, dict) else None
    converged = (attr_conv is None or bool(attr_conv)) and (diag_conv is None or bool(diag_conv))
    seg_completed = int(res.n_transcripts) > 0 and converged

    schema.record_step(
        adata,
        step="segment",
        package=spec.dist_name,
        version=version,
        inputs={
            "transcripts_path": str(Path(transcripts_path).name),
            "has_prior": tx.get("prior_cell_id") is not None,
            "backend": backend,
            "n_threads": int(n_threads),
        },
        outputs=[f"layers/{schema.COUNTS_LAYER}", "obsm/spatial"],
        elapsed_s=time.perf_counter() - t0,
        slots_written={"counts": f"layers/{schema.COUNTS_LAYER}", "spatial": "obsm/spatial"},
        extra_meta={
            "inference_status": "completed" if seg_completed else "unavailable",
            "n_cells": int(res.n_cells),
            "n_transcripts": int(res.n_transcripts),
            "assigned_fraction": round(float(res.assigned_fraction), 6),
        },
    )
    return (adata, res) if return_result else adata
