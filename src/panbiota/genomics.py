"""Genomics, sequence alignment, assembly, annotation & phylogeny wrappers."""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

from ._registry import load_backend
from . import schema


def _is_paired_fastq_spec(
    fastq_paths: Union[str, Path, Sequence[str | Path], Tuple[Sequence[str | Path], Sequence[str | Path]]]
) -> bool:
    return isinstance(fastq_paths, (list, tuple)) and len(fastq_paths) == 2


def map(
    fastq_paths: Union[str, Path, Sequence[str | Path], Tuple[Sequence[str | Path], Sequence[str | Path]]],
    *,
    index_path: str | Path | None = None,
    fasta_path: str | Path | None = None,
    gtf_path: str | Path | None = None,
    save_index_path: str | Path | None = None,
    chemistry: Any | None = None,
    protocol_strand: str = "auto",
    whitelist: set[str] | None = None,
    max_reads: int = 0,
    out_sam: str | Path | None = "",
    n_threads: int = 0,
) -> Any:
    """Map and quantify single-cell FASTQs with VERNIER, returning a canonical ambient-preserving AnnData.

    Caution: Strict per-cell EM splits exact-copy retro-pseudogene counts with parent genes;
    see https://github.com/openevidence/vernier#limitations.
    """
    import inspect

    vernier, spec, version = load_backend("map", caller="pb.map")
    t0 = time.perf_counter()

    out_sam_str = str(out_sam).strip() if out_sam is not None else ""
    if index_path is not None:
        v = vernier.Vernier.load_index(index_path, n_threads=n_threads)
        ref_desc = Path(index_path).name
    elif fasta_path is not None and gtf_path is not None:
        v = vernier.Vernier.from_reference(
            fasta_path,
            gtf_path,
            n_threads=n_threads,
            save_index_path=save_index_path,
        )
        ref_desc = f"{Path(fasta_path).name} + {Path(gtf_path).name}"
    else:
        raise ValueError("Provide either `index_path` or both `fasta_path` and `gtf_path`.")

    if out_sam_str:
        if not _is_paired_fastq_spec(fastq_paths):
            long_fn = getattr(getattr(v, "index", None), "map_and_quantify_long_native", None)
            long_params = inspect.signature(long_fn).parameters if long_fn is not None else {}
            if "out_sam" not in long_params:
                raise ValueError(
                    "`out_sam` is only supported for paired-end FASTQ inputs in the installed VERNIER "
                    "backend; single-end/long-read mode does not emit SAM files."
                )
        out_sam_path = Path(out_sam_str)
        out_sam_path.parent.mkdir(parents=True, exist_ok=True)
        out_sam_str = str(out_sam_path)

    adata = v.map_and_quantify(
        fastq_paths=fastq_paths,
        chemistry=chemistry,
        protocol_strand=protocol_strand,
        whitelist=whitelist,
        max_reads=max_reads,
        out_sam=out_sam_str,
    )
    if out_sam_str and not Path(out_sam_str).is_file():
        raise RuntimeError(
            f"VERNIER completed without writing the requested SAM file at {out_sam_str!r}. "
            "Check that inputs are paired-end FASTQs and the target path is writable."
        )

    schema.ensure_counts_layer(adata)

    outputs = [
        f"layers/{schema.COUNTS_LAYER}",
        "layers/spliced",
        "layers/unspliced",
        "layers/ambiguous",
        "uns/vernier_chemistry",
        "uns/vernier_mapping_stats",
    ]
    if out_sam_str:
        outputs.append(f"file/{Path(out_sam_str).name}")

    schema.record_step(
        adata,
        step="map",
        package=spec.dist_name,
        version=version,
        inputs={"reference": ref_desc, "protocol_strand": protocol_strand, "n_threads": n_threads},
        outputs=outputs,
        elapsed_s=time.perf_counter() - t0,
        slots_written={"counts": f"layers/{schema.COUNTS_LAYER}"},
        extra_meta={"n_obs": int(adata.n_obs), "n_vars": int(adata.n_vars)},
    )
    return adata


def assemble_genome(
    reads: str | Path,
    out_fasta: str | Path,
    *,
    reads2: str | Path | None = None,
    maternal: str | Path | None = None,
    paternal: str | Path | None = None,
    out_hap1: str | Path | None = None,
    out_hap2: str | Path | None = None,
    out_gfa: str | Path | None = None,
    out_stats: str | Path | None = None,
    threads: int | None = None,
) -> Any:
    """Assemble a haplotype-resolved genome de novo (with optional trio/duo hap-mer binning) with Carina.

    Caution: Experimental single-parent duo phasing can lose or duplicate sequence;
    see https://github.com/openevidence/carina#limitations.
    """
    carina, _, _ = load_backend("assemble_genome", caller="pb.assemble_genome")
    kwargs: Dict[str, Any] = {
        "reads": reads,
        "out_fasta": out_fasta,
        "reads2": reads2,
        "out_gfa": out_gfa,
        "out_stats": out_stats,
    }
    for k, v in (
        ("maternal", maternal),
        ("paternal", paternal),
        ("out_hap1", out_hap1),
        ("out_hap2", out_hap2),
    ):
        if v is not None:
            kwargs[k] = v
    if threads is not None:
        kwargs["threads"] = threads
    return carina.assemble(**kwargs)


def assemble_transcriptome(
    inputs: Union[str, Path, Sequence[str | Path]],
    out_path: str | Path,
    *,
    mode: str = "auto",
    ref_fasta: str | Path | None = None,
    out_fasta: str | Path | None = None,
    r2_paths: Union[str, Path, Sequence[str | Path], None] = None,
    use_umi: bool = False,
    umi_tag: str = "UB",
    cb_tag: str = "CB",
    backend: str = "auto",
    stranded: str = "auto",
    threads: int = 0,
) -> Any:
    """Assemble isoforms reference-guided (from BAM/SAM) or de novo (from FASTQ/FASTA) with WEFT.

    Caution: Hybrid multi-BAM input order can shift ~1% of calls and sharp coverage spikes can
    induce unspliced calls; see https://github.com/openevidence/weft#limitations.
    """
    weft, _, _ = load_backend("assemble_transcriptome", caller="pb.assemble_transcriptome")

    if isinstance(inputs, (str, Path)):
        first = inputs
    else:
        if len(inputs) == 0:
            raise ValueError("`inputs` must be a path or a non-empty sequence of input paths.")
        first = inputs[0]

    first_low = str(first).lower()
    if mode == "auto":
        resolved_mode = "reference" if first_low.endswith((".bam", ".sam", ".cram")) else "denovo"
    else:
        resolved_mode = mode

    if resolved_mode == "reference":
        if r2_paths is not None:
            raise ValueError("`r2_paths` is only valid in de novo mode, not reference BAM/SAM mode.")
        bam_arg = str(inputs) if isinstance(inputs, (str, Path)) else [str(p) for p in inputs]
        return weft.assemble_reference(
            bam_paths=bam_arg,
            out_gtf=str(out_path),
            ref_fasta=str(ref_fasta) if ref_fasta is not None else None,
            out_fasta=str(out_fasta) if out_fasta is not None else None,
            use_umi=use_umi,
            umi_tag=umi_tag,
            cb_tag=cb_tag,
            backend=backend,
            stranded=stranded,
            threads=threads,
        )
    if resolved_mode == "denovo":
        if ref_fasta is not None or out_fasta is not None or use_umi:
            raise ValueError(
                "`ref_fasta`, `out_fasta`, and `use_umi` are only supported in reference BAM/SAM mode; "
                "in de novo mode `out_path` is the output transcript FASTA."
            )
        r1_arg = str(inputs) if isinstance(inputs, (str, Path)) else [str(p) for p in inputs]
        r2_arg = (
            None
            if r2_paths is None
            else (str(r2_paths) if isinstance(r2_paths, (str, Path)) else [str(p) for p in r2_paths])
        )
        strand_arg = "unstranded" if stranded == "auto" else stranded
        return weft.assemble_denovo(
            r1_paths=r1_arg,
            out_fasta=str(out_path),
            r2_paths=r2_arg,
            threads=threads,
            stranded=strand_arg,
        )
    raise ValueError(f"Unknown transcriptome assembly mode {mode!r}; expected 'auto', 'reference', or 'denovo'.")


def call_variants(
    bam_path: str | Path,
    ref_path: str | Path,
    out_vcf: str | Path,
    *,
    region: str = "",
    sample_name: str = "SAMPLE",
    threads: int = 4,
    paradigm: str = "unified",
    verbose: bool = False,
) -> int:
    """Call SNPs, indels, mosaic variants, and structural variants into VCF v4.3 with CHIASM.
    """
    chiasm, _, _ = load_backend("call_variants", caller="pb.call_variants")
    return chiasm.call_variants(
        bam_path=str(bam_path),
        ref_path=str(ref_path),
        out_vcf=str(out_vcf),
        region=region,
        sample_name=sample_name,
        threads=threads,
        paradigm=paradigm,
        verbose=verbose,
    )


def annotate(
    genome_fasta: str | Path | None = None,
    *,
    sequences: Optional[Dict[str, str]] = None,
    output_gff3: str | Path | None = None,
    rna: str | Path | None = None,
    proteins: str | Path | None = None,
    output_gtf: str | Path | None = None,
    output_proteins: str | Path | None = None,
    fdr: float = 0.05,
    threads: int = 0,
    allow_partial: bool = True,
) -> Any:
    """Predict eukaryotic or prokaryotic genes from a genomic FASTA or `{contig: seq}` dict with SCANSION.

    Caution: Do not pass hard-masked (N-masked) genome FASTAs, which disable splicing and drop
    >95% of gene calls outside masked regions; see https://github.com/openevidence/scansion#known-issues-145.
    """
    scansion, _, _ = load_backend("annotate", caller="pb.annotate")
    if genome_fasta is not None:
        return scansion.annotate(
            genome_fasta=genome_fasta,
            output_gff3=output_gff3,
            rna=rna,
            proteins=proteins,
            output_gtf=output_gtf,
            output_proteins=output_proteins,
            fdr=fdr,
            threads=threads,
            allow_partial=allow_partial,
        )
    if sequences is not None:
        unsupported = [
            name
            for name, val in (
                ("output_gff3", output_gff3),
                ("output_gtf", output_gtf),
                ("output_proteins", output_proteins),
                ("rna", rna),
                ("proteins", proteins),
            )
            if val is not None
        ]
        if unsupported:
            raise ValueError(
                f"Arguments {', '.join(unsupported)} require `genome_fasta` and are not supported with in-memory `sequences`."
            )
        return scansion.predict_genes(
            sequences=sequences,
            fdr=fdr,
            threads=threads,
            allow_partial=allow_partial,
        )
    raise ValueError("Provide either `genome_fasta` or `sequences`.")


def index_proteins(
    target_fasta: str | Path,
    out_dir: str | Path,
    *,
    models: Any | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    chunk_size: int | None = None,
) -> Any:
    """Build a structure-aware PARALLAX protein target index.

    `chunk_size` is the number of proteins encoded per batch (PARALLAX `encode_chunk`); `None`
    keeps the PARALLAX default.
    """
    parallax, _, _ = load_backend("search", caller="pb.index_proteins")
    kwargs: Dict[str, Any] = {} if chunk_size is None else {"encode_chunk": chunk_size}
    return parallax.index(
        target_fasta=target_fasta,
        out_dir=out_dir,
        models=models,
        model_dir=model_dir,
        device=device,
        **kwargs,
    )


def search(
    query_fasta: str | Path,
    target: Any,
    *,
    mode: str = "blastx",
    out_tsv: str | Path | None = None,
    index_dir: str | Path | None = None,
    models: Any | None = None,
    model_dir: str | Path | None = None,
    device: str = "auto",
    evalue: float = 10.0,
    max_target_seqs: int = 500,
    use_joint_channel: bool = True,
    return_stats: bool = False,
    **kwargs: Any,
) -> Any:
    """Run structure-aware homology search (`blastx`, `blastp`, `tblastn`, `tblastx`) with PARALLAX.

    For `blastx` and `blastp`, `target` may be a `ParallaxIndex`, an index directory path, or a
    raw protein FASTA file (automatically indexed into `index_dir` or a temporary directory).
    """
    parallax, _, _ = load_backend("search", caller="pb.search")

    if mode in ("tblastn", "tblastx"):
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode={mode!r}: {', '.join(sorted(kwargs))}")
        if not use_joint_channel:
            raise TypeError(f"PARALLAX has no use_joint_channel option for mode={mode!r}")
        fn = getattr(parallax, mode)
        return fn(
            query_fasta,
            target,
            out_tsv=out_tsv,
            models=models,
            model_dir=model_dir,
            device=device,
            evalue=evalue,
            max_target_seqs=max_target_seqs,
            return_stats=return_stats,
        )

    if mode not in ("blastx", "blastp"):
        raise ValueError(f"Unknown PARALLAX search mode {mode!r}; expected blastx, blastp, tblastn, or tblastx.")

    fn = getattr(parallax, mode)
    call_kwargs = dict(
        out_tsv=out_tsv,
        models=models,
        model_dir=model_dir,
        device=device,
        evalue=evalue,
        max_target_seqs=max_target_seqs,
        use_joint_channel=use_joint_channel,
        return_stats=return_stats,
        **kwargs,
    )

    target_is_fasta = isinstance(target, (str, Path)) and Path(target).is_file()
    if target_is_fasta:
        if index_dir is not None:
            idx = parallax.index(target, index_dir, models=models, model_dir=model_dir, device=device)
            return fn(query_fasta, idx, **call_kwargs)
        with tempfile.TemporaryDirectory(prefix="panbiota_parallax_idx_") as td:
            idx = parallax.index(target, td, models=models, model_dir=model_dir, device=device)
            return fn(query_fasta, idx, **call_kwargs)

    return fn(query_fasta, target, **call_kwargs)


def align(
    records: Sequence[Tuple[str, str]] | str | Path,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    run_null_calibration: bool = True,
) -> Any:
    """Compute a structure-aware multiple sequence alignment with CLADON.

    Caution: Downstream tree topology shows column-order dependence and star-tree branch supports
    can be overconfident; see https://github.com/openevidence/cladon#known-issues.
    """
    cladon, _, _ = load_backend("align", caller="pb.align")
    rec_arg = str(records) if isinstance(records, Path) else records
    return cladon.align(
        rec_arg,
        alphabet=alphabet,
        device=device,
        run_null_calibration=run_null_calibration,
    )


def tree(
    aligned: Any,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    use_indel_model: bool = True,
    use_c20_model: bool = False,
    collapse_polytomies: bool = False,
    min_support_collapse: float = 0.5,
) -> Any:
    """Infer a maximum-likelihood phylogenetic tree with CLADON.

    Caution: Tree topology shows alignment column-order dependence and star-tree branch supports
    can be overconfident; see https://github.com/openevidence/cladon#known-issues.
    """
    cladon, _, _ = load_backend("align", caller="pb.tree")
    arg = str(aligned) if isinstance(aligned, Path) else aligned
    return cladon.infer_tree(
        arg,
        alphabet=alphabet,
        device=device,
        use_indel_model=use_indel_model,
        use_c20_model=use_c20_model,
        collapse_polytomies=collapse_polytomies,
        min_support_collapse=min_support_collapse,
    )


def align_and_tree(
    records: Sequence[Tuple[str, str]] | str | Path,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    run_null_calibration: bool = True,
    **tree_kwargs: Any,
) -> Tuple[Any, Any]:
    """Run structure-aware MSA and phylogenetic tree inference jointly with CLADON."""
    cladon, _, _ = load_backend("align", caller="pb.align_and_tree")
    rec_arg = str(records) if isinstance(records, Path) else records
    return cladon.align_and_tree(
        rec_arg,
        alphabet=alphabet,
        device=device,
        run_null_calibration=run_null_calibration,
        **tree_kwargs,
    )
