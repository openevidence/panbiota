"""One-line canonical end-to-end pipelines across single-cell, spatial, ATAC, and genomics."""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

from . import genomics as _genomics
from . import sc as _sc
from . import schema


def _read_fasta_dict(path: str | Path, *, keep_ids: set[str] | None = None) -> Dict[str, str]:
    import io

    seqs: Dict[str, str] = {}
    if keep_ids is not None and not keep_ids:
        return seqs
    cur_id: str | None = None
    keep_cur = False
    chunks: list[str] = []
    with open(path, "rb") as raw_fh:
        head = raw_fh.read(2)
        if raw_fh.seekable():
            raw_fh.seek(0)
            src_fh: Any = raw_fh
        else:
            buf = head

            class _Prefixed(io.RawIOBase):
                def readable(self) -> bool:
                    return True

                def readinto(self, b: Any) -> int:
                    nonlocal buf
                    if buf:
                        n = min(len(buf), len(b))
                        b[:n], buf = buf[:n], buf[n:]
                        return n
                    return raw_fh.readinto(b)

            src_fh = io.BufferedReader(_Prefixed())
        if head == b"\x1f\x8b":
            import gzip

            stream: Any = gzip.open(src_fh, "rt", encoding="utf-8")
        else:
            stream = io.TextIOWrapper(src_fh, encoding="utf-8")
        with stream as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if cur_id is not None and keep_cur:
                        seqs[cur_id] = "".join(chunks)
                    parts = line[1:].split()
                    if not parts:
                        raise ValueError(f"Empty FASTA header in {path}")
                    cur_id = parts[0]
                    keep_cur = keep_ids is None or cur_id in keep_ids
                    chunks = []
                elif keep_cur:
                    chunks.append(line)
            if cur_id is not None and keep_cur:
                seqs[cur_id] = "".join(chunks)
    return seqs


def _parse_parallax_hit(hit: Any) -> Tuple[str | None, str | None]:
    """Parse `(query_id, target_id)` from a PARALLAX BLAST6 TSV line (or structured hit)."""
    if isinstance(hit, str):
        parts = hit.rstrip("\r\n").split("\t")
        if len(parts) >= 2:
            return parts[0].strip(), parts[1].strip()
        return None, None
    if isinstance(hit, (list, tuple)) and len(hit) >= 2:
        return str(hit[0]), str(hit[1])
    if isinstance(hit, dict):
        q = hit.get("qseqid") or hit.get("query") or hit.get("query_id")
        t = hit.get("sseqid") or hit.get("target") or hit.get("target_id")
        return (str(q) if q is not None else None), (str(t) if t is not None else None)
    q = getattr(hit, "query_id", None)
    t = getattr(hit, "target_id", None)
    return (str(q) if q is not None else None), (str(t) if t is not None else None)


def _record_batch_design_note(target: Any, step_name: str, batch_key: str) -> Tuple[str, bool, bool]:
    """Inspect the latest provenance entry for `step_name` and annotate whether `batch_key` is in its design.

    Returns `(effective_design, batch_in_design, is_sample_key)`.
    """
    history = target.uns.get(schema.PROVENANCE_KEY, {}).get("history", {})
    if not isinstance(history, dict) or not history:
        return "", False, False
    last_key = sorted(history.keys())[-1]
    entry = history[last_key]
    if not isinstance(entry, dict) or entry.get("step") != step_name:
        return "", False, False
    inputs = entry.get("inputs", {})
    eff_design = str(inputs.get("design") or inputs.get("formula") or "")
    eff_sample = inputs.get("sample_key") or inputs.get("donor_key")
    tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", eff_design))
    quoted_names = set(re.findall(r"""Q\(\s*['"]([^'"]+)['"]\s*\)""", eff_design))
    in_design = (batch_key in tokens) or (batch_key in quoted_names)
    is_sample_key = (eff_sample == batch_key)
    inputs["batch_key"] = batch_key
    inputs["batch_key_in_design"] = in_design
    return eff_design, in_design, is_sample_key


def run_scrna(
    adata: Any,
    *,
    batch_key: str | None = None,
    condition: str | None = None,
    donor: str | None = None,
    sample_key: str | None = None,
    formula: str | None = None,
    contrast: Any | None = None,
    de_basis: str | None = "auto",
    tfs: Optional[Sequence[str | int]] = None,
    run_traj: bool = True,
    run_da: bool = True,
    run_de: bool = True,
    run_grn: bool = False,
    test_intrinsic: bool = False,
    device: str = "auto",
    seed: int = 0,
    copy: bool = False,
) -> Any:
    """Run the zero-tuning scRNA-seq stack in a single call.

    Chains ``pp`` (Meniscus) -> ``embed`` (MERIDIAN) -> ``cluster`` (FISSURE) -> ``traj`` (Rheon),
    plus ``da`` (Fulcrum) & ``de`` (Isocline, using ``de_basis`` — condition-orthogonal
    ``"within_donor_pca"`` by default) when ``condition``/``formula`` and ``donor``/``sample_key``
    are supplied, and ``grn`` (Nomos, automatically forwarding ``split_key=donor`` when >=2 donors
    exist) when ``tfs`` is given or ``run_grn=True``.
    """
    has_factor = condition is not None or formula is not None
    has_rep = donor is not None or sample_key is not None
    if has_factor and not has_rep:
        raise ValueError("`condition`/`formula` requires `donor` (or `sample_key`) for donor-aware DA/DE.")
    if has_rep and not has_factor and (run_da or run_de):
        raise ValueError("`donor`/`sample_key` requires `condition` or `formula` for donor-aware DA/DE.")
    if has_factor and has_rep and run_de and formula is not None and condition is None and contrast is None:
        raise ValueError("`formula` without `condition` requires an explicit `contrast` when `run_de=True`.")

    target = schema.coerce_anndata(adata, copy=copy)

    _sc.pp(target, batch_key=batch_key, device=device, seed=seed, copy=False)

    meniscus_uns = target.uns.get("meniscus")
    has_struct = meniscus_uns.get("has_latent_structure") if isinstance(meniscus_uns, dict) else None
    meniscus_k_raw = meniscus_uns.get("K_raw") if isinstance(meniscus_uns, dict) else None
    latent_arr = target.obsm.get(schema.LATENT_KEY)
    zero_cols = latent_arr is not None and getattr(latent_arr, "ndim", 2) == 2 and latent_arr.shape[1] == 0
    is_spectral_null = (
        (has_struct is not None and not bool(has_struct))
        or zero_cols
        or (meniscus_k_raw is not None and int(meniscus_k_raw) == 0)
    )

    if is_spectral_null:
        import pandas as pd

        reason = (
            "meniscus_no_latent_structure"
            if (has_struct is not None and not bool(has_struct)) or zero_cols
            else "meniscus_k_raw_zero"
        )
        warnings.warn(
            f"pb.pp() (Meniscus) detected zero spectral signal above noise (`{reason}`); "
            "assigning a single cluster and skipping downstream embedding, clustering, trajectory, "
            "and manifold DA steps to avoid fabricating structure on noise.",
            UserWarning,
            stacklevel=2,
        )
        target.obs[schema.CLUSTER_KEY] = pd.Categorical(["0"] * target.n_obs)
        pb_uns = target.uns.setdefault(schema.PROVENANCE_KEY, {})
        pb_uns["null_abstention"] = True
        pb_uns["null_abstention_reason"] = reason
    else:
        _sc.embed(target, device=device, seed=seed, copy=False)
        _sc.cluster(target, device=device, copy=False)

        if run_traj:
            _sc.traj(target, device=device, random_state=seed, copy=False)

    has_design = has_factor and has_rep
    warned_batch_omitted = False

    if has_design and run_da and not is_spectral_null:
        da_contrast = contrast
        if contrast is not None and not isinstance(contrast, str):
            import numpy as np

            is_da_vec = False
            if isinstance(contrast, (np.ndarray, list, tuple)):
                try:
                    c_arr = np.asarray(contrast)
                    is_da_vec = (
                        c_arr.ndim in (1, 2)
                        and c_arr.dtype.kind in "iuf"
                        and c_arr.size > 0
                        and c_arr.size == c_arr.shape[-1]
                    )
                except ValueError:
                    is_da_vec = False
            if not is_da_vec:
                da_contrast = None
                tested = f"the {condition!r} term" if condition is not None else "the first design term"
                warnings.warn(
                    f"contrast={contrast!r} is only supported by DE (Isocline); DA (Fulcrum) tests "
                    f"{tested} instead. Call pb.da() with a column name, term name, or numeric "
                    "vector to test another contrast.",
                    UserWarning,
                    stacklevel=2,
                )
        _sc.da(
            target,
            condition=condition,
            donor=donor,
            sample_key=sample_key,
            design=formula,
            contrast=da_contrast,
            test_intrinsic=test_intrinsic,
            device=device,
            seed=seed,
            copy=False,
        )
        if batch_key is not None:
            eff_design, in_design, is_sample = _record_batch_design_note(target, "da", batch_key)
            if not in_design and not is_sample and not warned_batch_omitted:
                warnings.warn(
                    f"batch_key={batch_key!r} was applied during pb.pp() preprocessing but is not "
                    f"automatically added to the DA/DE design formula ({eff_design!r}). "
                    "Pass an explicit `formula` (and `contrast`) to adjust for batch in DA/DE.",
                    UserWarning,
                    stacklevel=2,
                )
                warned_batch_omitted = True

    if has_design and run_de:
        _sc.de(
            target,
            donor=donor,
            donor_key=sample_key,
            condition=condition,
            formula=formula,
            contrast=contrast,
            basis=de_basis,
            backend="cpu" if device == "cpu" else "auto",
            copy=False,
        )
        if batch_key is not None:
            eff_design, in_design, is_sample = _record_batch_design_note(target, "de", batch_key)
            if not in_design and not is_sample and not warned_batch_omitted:
                warnings.warn(
                    f"batch_key={batch_key!r} was applied during pb.pp() preprocessing but is not "
                    f"automatically added to the DA/DE design formula ({eff_design!r}). "
                    "Pass an explicit `formula` (and `contrast`) to adjust for batch in DA/DE.",
                    UserWarning,
                    stacklevel=2,
                )
                warned_batch_omitted = True

    if tfs is not None or run_grn:
        grn_split: str | None = None
        grn_donor: str | None = None
        grn_batch: str | None = None
        split_cand = donor or sample_key
        if split_cand is not None and split_cand in target.obs.columns:
            col = target.obs[split_cand]
            if col.isna().any():
                warnings.warn(
                    f"Skipping automatic donor split_key={split_cand!r} in pb.grn() because "
                    f"adata.obs[{split_cand!r}] contains missing (NaN) values.",
                    UserWarning,
                    stacklevel=2,
                )
            elif int(col.nunique()) >= 2:
                grn_split = split_cand
                grn_donor = split_cand
        if batch_key is not None and batch_key in target.obs.columns:
            bcol = target.obs[batch_key]
            if not bcol.isna().any() and int(bcol.nunique()) >= 2:
                grn_batch = batch_key
        _sc.grn(
            target,
            tf_names=tfs,
            split_key=grn_split,
            batch_key=grn_batch,
            donor_key=grn_donor,
            device=device,
            seed=seed,
            copy=False,
        )

    return target


def run_spatial(
    adata: Any | None = None,
    *,
    transcripts_path: str | Path | None = None,
    prior_col: str | None = None,
    segment_backend: str = "auto",
    n_threads: int = 1,
    spatial_key: str = "spatial",
    n_domains: int | None = None,
    run_svgs: bool = True,
    lr_pairs: list[dict | tuple] | str | None = None,
    run_embed: bool = True,
    device: str = "auto",
    operator: str = "auto",
    seed: int = 0,
    copy: bool = False,
) -> Any:
    """Run the spatial transcriptomics pipeline: optional SEPTUM segmentation -> SOLSTICE (+ MERIDIAN).

    Pass either an existing ``adata`` (with ``obsm[spatial_key]``) or ``transcripts_path`` to segment
    subcellular transcripts first with ``pb.segment()`` (SEPTUM) before running ``pb.spatial()``.
    """
    if transcripts_path is not None:
        if adata is not None:
            raise ValueError("Specify either `adata` or `transcripts_path`, not both.")
        target = _sc.segment(
            transcripts_path,
            prior_col=prior_col,
            backend=segment_backend,
            n_threads=n_threads,
        )
    elif adata is not None:
        target = schema.coerce_anndata(adata, copy=copy)
    else:
        raise ValueError("Provide either `adata` or `transcripts_path`.")
    _sc.spatial(
        target,
        spatial_key=spatial_key,
        n_domains=n_domains,
        run_svgs=run_svgs,
        lr_pairs=lr_pairs,
        device=device,
        operator=operator,
        seed=seed,
        copy=False,
    )
    if run_embed:
        _sc.embed(target, use_rep="X_solstice", device=device, seed=seed, copy=False)
    return target


def run_atac(
    adata: Any | None = None,
    *,
    frag_path: str | Path | None = None,
    barcodes: Sequence[str] | None = None,
    chrom_sizes: Dict[str, int] | None = None,
    fasta_path: str | Path | None = None,
    run_embed: bool = True,
    run_cluster: bool = True,
    device: str = "auto",
    seed: int = 0,
    copy: bool = False,
    **atac_kwargs: Any,
) -> Any:
    """Run the peak-free scATAC pipeline: INTAGLIO -> MERIDIAN -> FISSURE.

    If INTAGLIO's spectral null test returns a 0-dimensional embedding (no signal above noise),
    downstream `embed` and `cluster` are skipped gracefully with a UserWarning rather than
    crashing or fabricating clusters.
    """
    target = _sc.atac(
        adata,
        frag_path=frag_path,
        barcodes=barcodes,
        chrom_sizes=chrom_sizes,
        fasta_path=fasta_path,
        device=device,
        seed=seed,
        copy=copy,
        **atac_kwargs,
    )
    n_latent = int(target.obsm[schema.LATENT_KEY].shape[1])
    if n_latent == 0:
        if run_embed or run_cluster:
            warnings.warn(
                "INTAGLIO returned a 0-dimensional embedding (no signal above spectral null); "
                "skipping downstream embed and cluster.",
                UserWarning,
                stacklevel=2,
            )
            root = target.uns.get(schema.PROVENANCE_KEY)
            if isinstance(root, dict):
                root["null_abstention"] = True
        return target

    if run_embed:
        _sc.embed(target, device=device, seed=seed, copy=False)
    if run_cluster:
        _sc.cluster(target, device=device, copy=False)
    return target


_GENOMICS_WORKFLOW_REQUIRED: Dict[str, Tuple[str, ...]] = {
    "genome_to_tree": ("genome_fasta", "protein_db", "out_dir"),
    "fastq_to_scrna": ("fastq_paths",),
    "rna_to_tree": ("inputs", "protein_db", "out_dir"),
    "reads_to_annotated_genome": ("reads", "out_dir"),
}

_GENOMICS_WORKFLOW_OPTIONAL: Dict[str, Tuple[str, ...]] = {
    "genome_to_tree": ("device", "evalue", "max_seqs_for_tree", "threads", "fdr", "run_null_calibration"),
    "fastq_to_scrna": (
        "index_path", "fasta_path", "gtf_path", "save_index_path", "chemistry",
        "protocol_strand", "whitelist", "max_reads", "out_sam", "n_threads",
        "batch_key", "condition", "donor", "sample_key", "formula", "contrast", "de_basis",
        "tfs", "run_traj", "run_da", "run_de", "run_grn", "test_intrinsic",
        "device", "seed", "copy",
    ),
    "rna_to_tree": (
        "device", "evalue", "max_seqs_for_tree", "run_null_calibration",
        "mode", "ref_fasta", "r2_paths", "use_umi", "umi_tag", "cb_tag",
        "backend", "stranded", "threads",
    ),
    "reads_to_annotated_genome": ("reads2", "threads", "fdr"),
}


def _validate_genomics_kwargs(workflow: str, kwargs: Dict[str, Any]) -> None:
    if workflow not in _GENOMICS_WORKFLOW_REQUIRED:
        supported = ", ".join(repr(w) for w in _GENOMICS_WORKFLOW_REQUIRED)
        raise ValueError(f"Unknown genomics workflow {workflow!r}; expected one of {supported}.")
    req = _GENOMICS_WORKFLOW_REQUIRED[workflow]
    opt = _GENOMICS_WORKFLOW_OPTIONAL[workflow]
    allowed = set(req) | set(opt)
    unknown = sorted(set(kwargs) - allowed)
    missing = [k for k in req if k not in kwargs or kwargs[k] is None]
    if unknown or missing:
        parts = []
        if missing:
            parts.append(f"missing required argument(s): {', '.join(repr(k) for k in missing)}")
        if unknown:
            parts.append(f"unexpected argument(s): {', '.join(repr(k) for k in unknown)}")
        raise TypeError(
            f"run_genomics({workflow!r}) " + "; ".join(parts)
            + f". Required: {list(req)}; optional: {list(opt)}."
        )


def run_genomics(
    workflow: str,
    **kwargs: Any,
) -> Any:
    """Run a canonical multi-tool genomics or sequence-to-tree workflow.

    Supported workflows and required keyword arguments:
      - ``"genome_to_tree"`` (``genome_fasta``, ``protein_db``, ``out_dir``):
        ``SCANSION`` -> ``PARALLAX`` -> ``CLADON``.
      - ``"fastq_to_scrna"`` (``fastq_paths`` + ``index_path`` or ``fasta_path`` & ``gtf_path``):
        ``VERNIER`` -> ``run_scrna``.
      - ``"rna_to_tree"`` (``inputs``, ``protein_db``, ``out_dir``):
        ``WEFT`` -> ``PARALLAX`` -> ``CLADON``.
      - ``"reads_to_annotated_genome"`` (``reads``, ``out_dir``):
        ``Carina`` -> ``SCANSION``.
    """
    _validate_genomics_kwargs(workflow, kwargs)
    if workflow == "fastq_to_scrna":
        fastq_paths = kwargs.pop("fastq_paths")
        map_keys = (
            "index_path", "fasta_path", "gtf_path", "save_index_path",
            "chemistry", "protocol_strand", "whitelist", "max_reads", "out_sam", "n_threads",
        )
        map_kwargs = {k: kwargs.pop(k) for k in map_keys if k in kwargs}
        adata = _genomics.map(fastq_paths, **map_kwargs)
        return run_scrna(adata, **kwargs)

    if workflow == "genome_to_tree":
        genome_fasta = Path(kwargs.pop("genome_fasta"))
        protein_db = Path(kwargs.pop("protein_db"))
        out_dir = Path(kwargs.pop("out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)

        device = kwargs.pop("device", "auto")
        evalue = float(kwargs.pop("evalue", 1e-3))
        max_seqs_for_tree = int(kwargs.pop("max_seqs_for_tree", 20))
        threads = int(kwargs.pop("threads", 0))
        fdr = float(kwargs.pop("fdr", 0.05))
        run_null_calibration = bool(kwargs.pop("run_null_calibration", True))

        gff3_path = out_dir / "scansion_genes.gff3"
        prot_path = out_dir / "scansion_proteins.faa"
        tsv_path = out_dir / "parallax_hits.tsv"
        idx_dir = out_dir / "parallax_index"

        ann = _genomics.annotate(
            genome_fasta,
            output_gff3=gff3_path,
            output_proteins=prot_path,
            fdr=fdr,
            threads=threads,
        )
        hits = _genomics.search(
            prot_path,
            protein_db,
            mode="blastp",
            out_tsv=tsv_path,
            index_dir=idx_dir,
            device=device,
            evalue=evalue,
        )

        parsed_hits = [pair for h in (hits or []) if all(pair := _parse_parallax_hit(h))]
        needed_q = {hq for hq, _ in parsed_hits}
        needed_t = {ht for _, ht in parsed_hits}
        pred_seqs = _read_fasta_dict(prot_path, keep_ids=needed_q) if (needed_q and prot_path.exists()) else {}
        db_seqs = _read_fasta_dict(protein_db, keep_ids=needed_t) if needed_t else {}

        # Group matched DB homologs by predicted query protein and pick the query with the most homologs.
        hits_by_query: Dict[str, list[str]] = {}
        for hq, ht in parsed_hits:
            if hq in pred_seqs and ht in db_seqs:
                bucket = hits_by_query.setdefault(hq, [])
                if ht not in bucket:
                    bucket.append(ht)

        selected_records: list[tuple[str, str]] = []
        if hits_by_query:
            best_q = max(hits_by_query, key=lambda q: len(hits_by_query[q]))
            selected_records.append((f"query_{best_q}", pred_seqs[best_q]))
            for ht in hits_by_query[best_q]:
                if len(selected_records) >= max_seqs_for_tree:
                    break
                selected_records.append((ht, db_seqs[ht]))

        msa_res = None
        tree_res = None
        if len(selected_records) >= 3:
            msa_res, tree_res = _genomics.align_and_tree(
                selected_records,
                alphabet="protein",
                device=device,
                run_null_calibration=run_null_calibration,
            )
            msa_res.to_fasta(str(out_dir / "cladon_msa.faa"))
            (out_dir / "cladon_tree.nwk").write_text(tree_res.newick + "\n", encoding="utf-8")

        return {
            "annotation": ann,
            "proteins_fasta": prot_path,
            "hits": hits,
            "hits_tsv": tsv_path,
            "msa": msa_res,
            "tree": tree_res,
            "selected_sequences": len(selected_records),
        }

    if workflow == "rna_to_tree":
        inputs = kwargs.pop("inputs")
        protein_db = Path(kwargs.pop("protein_db"))
        out_dir = Path(kwargs.pop("out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        device = kwargs.pop("device", "auto")
        evalue = float(kwargs.pop("evalue", 1e-3))
        max_seqs_for_tree = int(kwargs.pop("max_seqs_for_tree", 20))
        run_null_calibration = bool(kwargs.pop("run_null_calibration", True))
        mode = kwargs.get("mode", "auto")

        first = inputs if isinstance(inputs, (str, Path)) else (inputs[0] if inputs else "")
        is_ref_mode = mode == "reference" or (
            mode == "auto" and str(first).lower().endswith((".bam", ".sam", ".cram"))
        )

        tx_fasta = out_dir / "weft_transcripts.fa"
        if is_ref_mode:
            if kwargs.get("ref_fasta") is None:
                raise ValueError(
                    "`rna_to_tree` with BAM/SAM inputs requires `ref_fasta` so WEFT can emit transcript sequences."
                )
            tx_gtf = out_dir / "weft_transcripts.gtf"
            asm_res = _genomics.assemble_transcriptome(
                inputs, tx_gtf, out_fasta=tx_fasta, **kwargs
            )
        else:
            asm_res = _genomics.assemble_transcriptome(inputs, tx_fasta, **kwargs)

        tsv_path = out_dir / "parallax_blastx.tsv"
        hits = _genomics.search(
            tx_fasta,
            protein_db,
            mode="blastx",
            out_tsv=tsv_path,
            index_dir=out_dir / "parallax_index",
            device=device,
            evalue=evalue,
        )
        parsed_hits = [pair for h in (hits or []) if all(pair := _parse_parallax_hit(h))]
        needed_t = {ht for _, ht in parsed_hits}
        db_seqs = _read_fasta_dict(protein_db, keep_ids=needed_t) if needed_t else {}
        # Group matched DB homologs by query transcript so unrelated gene families are never mixed.
        hits_by_query: Dict[str, list[str]] = {}
        for hq, ht in parsed_hits:
            if ht in db_seqs:
                bucket = hits_by_query.setdefault(hq, [])
                if ht not in bucket:
                    bucket.append(ht)
        matched_ids: list[str] = []
        if hits_by_query:
            best_q = max(hits_by_query, key=lambda q: len(hits_by_query[q]))
            matched_ids = hits_by_query[best_q][:max_seqs_for_tree]
        msa_res, tree_res = (None, None)
        if len(matched_ids) >= 3:
            msa_res, tree_res = _genomics.align_and_tree(
                [(tid, db_seqs[tid]) for tid in matched_ids],
                alphabet="protein",
                device=device,
                run_null_calibration=run_null_calibration,
            )
            msa_res.to_fasta(str(out_dir / "cladon_msa.faa"))
            (out_dir / "cladon_tree.nwk").write_text(tree_res.newick + "\n", encoding="utf-8")
        return {
            "assembly": asm_res,
            "transcripts_fasta": tx_fasta,
            "hits": hits,
            "hits_tsv": tsv_path,
            "msa": msa_res,
            "tree": tree_res,
            "selected_sequences": len(matched_ids),
        }

    if workflow == "reads_to_annotated_genome":
        reads = kwargs.pop("reads")
        out_dir = Path(kwargs.pop("out_dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        reads2 = kwargs.pop("reads2", None)
        threads = kwargs.pop("threads", None)
        fdr = float(kwargs.pop("fdr", 0.05))
        contigs_fa = out_dir / "carina_contigs.fa"
        asm = _genomics.assemble_genome(
            reads=reads,
            out_fasta=contigs_fa,
            reads2=reads2,
            out_gfa=out_dir / "carina_graph.gfa",
            out_stats=out_dir / "carina_stats.json",
            threads=threads,
        )
        ann = _genomics.annotate(
            contigs_fa,
            output_gff3=out_dir / "scansion_genes.gff3",
            output_proteins=out_dir / "scansion_proteins.faa",
            fdr=fdr,
            threads=int(threads or 0),
        )
        return {"assembly": asm, "annotation": ann, "contigs_fasta": contigs_fa}

