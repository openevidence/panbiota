"""Command-line interface for PANBIOTA (`panbiota doctor`, `run-scrna`, `run-spatial`, `trio-call`, `info`)."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__


def _cmd_doctor(args: argparse.Namespace) -> int:
    from ._doctor import collect_doctor_report, format_doctor_table

    report = collect_doctor_report(check_accel=not args.no_accel)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_doctor_table(report))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from .schema import read_anndata, summarize_anndata

    adata = read_anndata(args.h5ad, load_counts=False)
    summary = summarize_anndata(adata)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"AnnData: {summary['n_obs']:,} obs x {summary['n_vars']:,} vars")
        print(f"  layers: {', '.join(summary['layers']) or 'none'}")
        print(f"  obsm:   {', '.join(summary['obsm']) or 'none'}")
        print(f"  obs:    {', '.join(summary['obs']) or 'none'}")
        print(f"  DE:     {'present' if summary['has_de'] else 'none'}")
        print(f"  history ({summary['n_history_steps']} steps):")
        for idx, step in enumerate(summary["steps"], 1):
            print(f"    {idx}. {step}")
    return 0


def _cmd_run_scrna(args: argparse.Namespace) -> int:
    from .pipelines import run_scrna
    from .schema import read_anndata, write_h5ad

    adata = read_anndata(args.input)
    tfs = [t.strip() for t in args.tfs.split(",") if t.strip()] if args.tfs else None
    run_scrna(
        adata,
        batch_key=args.batch_key,
        condition=args.condition,
        donor=args.donor,
        sample_key=args.sample_key,
        formula=args.formula,
        contrast=args.contrast,
        de_basis=None if args.de_basis == 'none' else args.de_basis,
        tfs=tfs,
        run_traj=not args.no_traj,
        run_grn=args.run_grn,
        device=args.device,
        seed=args.seed,
        copy=False,
    )
    write_h5ad(adata, args.output)
    print(f"Wrote processed scRNA-seq AnnData to {args.output}")
    return 0


def _cmd_run_spatial(args: argparse.Namespace) -> int:
    from .pipelines import run_spatial
    from .schema import read_anndata, write_h5ad

    adata = read_anndata(args.input)
    run_spatial(
        adata,
        spatial_key=args.spatial_key,
        n_domains=args.n_domains,
        run_svgs=not args.no_svgs,
        run_embed=not args.no_embed,
        device=args.device,
        seed=args.seed,
        copy=False,
    )
    write_h5ad(adata, args.output)
    print(f"Wrote processed spatial AnnData to {args.output}")
    return 0


def _cmd_trio_call(args: argparse.Namespace) -> int:
    from .trio import call_trio

    res = call_trio(
        ref=args.ref,
        proband=args.proband,
        out_vcf=args.output,
        maternal=args.maternal,
        paternal=args.paternal,
        proband_name=args.proband_name,
        maternal_name=args.maternal_name,
        paternal_name=args.paternal_name,
        region=args.region,
        workdir=args.workdir,
        keep_workdir=args.keep_workdir,
        threads=args.threads,
        verbose=args.verbose,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="panbiota",
        description="PANBIOTA: unified zero-tuning computational biology ecosystem & canonical workflow CLI.",
    )
    parser.add_argument("--version", action="version", version=f"panbiota {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", help="Inspect installed backends, versions, acceleration & install hints.")
    p_doc.add_argument("--json", action="store_true", help="Emit structured JSON instead of a table.")
    p_doc.add_argument("--no-accel", action="store_true", help="Skip GPU/native acceleration probes.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_info = sub.add_parser("info", help="Inspect canonical PANBIOTA slots and provenance history in an .h5ad or .pbx file.")
    p_info.add_argument("h5ad", help="Path (or URL) to an .h5ad or .pbx file.")
    p_info.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_info.set_defaults(func=_cmd_info)

    p_sc = sub.add_parser("run-scrna", help="Run the end-to-end zero-tuning scRNA-seq pipeline on an .h5ad or .pbx file.")
    p_sc.add_argument("input", help="Input raw-count .h5ad or .pbx path (or URL).")
    p_sc.add_argument("-o", "--output", required=True, help="Output .h5ad path.")
    p_sc.add_argument("--batch-key", default=None, help="Batch column in adata.obs.")
    p_sc.add_argument("--condition", default=None, help="Condition column for DA/DE.")
    p_sc.add_argument("--donor", default=None, help="Donor/replicate column for DA/DE.")
    p_sc.add_argument("--sample-key", default=None, help="Explicit sample column for DA/DE.")
    p_sc.add_argument("--formula", default=None, help="Explicit patsy design formula.")
    p_sc.add_argument("--contrast", default=None, help="Explicit contrast column/term for DA/DE.")
    p_sc.add_argument("--de-basis", default="auto", help="Isocline DE basis (auto, within_donor_pca, X_panbiota, or none).")
    p_sc.add_argument("--tfs", default=None, help="Comma-separated TF names for Nomos GRN.")
    p_sc.add_argument("--no-traj", action="store_true", help="Skip Rheon trajectory inference.")
    p_sc.add_argument("--run-grn", action="store_true", help="Run Nomos GRN inference.")
    p_sc.add_argument("--device", default="auto", help="Compute device (auto, cpu, cuda).")
    p_sc.add_argument("--seed", type=int, default=0, help="Random seed.")
    p_sc.set_defaults(func=_cmd_run_scrna)

    p_sp = sub.add_parser("run-spatial", help="Run the end-to-end SOLSTICE spatial pipeline on an .h5ad or .pbx file.")
    p_sp.add_argument("input", help="Input spatial .h5ad or .pbx path (or URL).")
    p_sp.add_argument("-o", "--output", required=True, help="Output .h5ad path.")
    p_sp.add_argument("--spatial-key", default="spatial", help="Coordinate key in adata.obsm.")
    p_sp.add_argument("--n-domains", type=int, default=None, help="Optional domain count (default: auto).")
    p_sp.add_argument("--no-svgs", action="store_true", help="Skip spatially variable gene testing.")
    p_sp.add_argument("--no-embed", action="store_true", help="Skip MERIDIAN 2D embedding.")
    p_sp.add_argument("--device", default="auto", help="Compute device (auto, cpu, cuda).")
    p_sp.add_argument("--seed", type=int, default=0, help="Random seed.")
    p_sp.set_defaults(func=_cmd_run_spatial)

    p_tc = sub.add_parser(
        "trio-call",
        help="One-click unaligned proband/duo/trio assembly, native lift-over, and unified phased VCF calling.",
    )
    p_tc.add_argument("--ref", required=True, help="Reference genome FASTA path (.gz supported).")
    p_tc.add_argument("--proband", required=True, help="Unaligned proband reads (FASTQ/FASTA/uBAM, .gz supported).")
    p_tc.add_argument("--maternal", default=None, help="Optional unaligned maternal reads (FASTQ/FASTA/uBAM).")
    p_tc.add_argument("--paternal", default=None, help="Optional unaligned paternal reads (FASTQ/FASTA/uBAM).")
    p_tc.add_argument("-o", "--output", required=True, help="Output unified phased VCF path (.vcf or .vcf.gz).")
    p_tc.add_argument("--proband-name", default="PROBAND", help="Proband sample column name (default: PROBAND).")
    p_tc.add_argument("--maternal-name", default="MATERNAL", help="Maternal sample column name (default: MATERNAL).")
    p_tc.add_argument("--paternal-name", default="PATERNAL", help="Paternal sample column name (default: PATERNAL).")
    p_tc.add_argument("--region", default="", help="Optional genomic region filter.")
    p_tc.add_argument("--workdir", default=None, help="Optional working directory to persist intermediate haplotypes/BAMs.")
    p_tc.add_argument("--keep-workdir", action="store_true", help="Keep auto-created temporary working directory.")
    p_tc.add_argument("-t", "--threads", type=int, default=None, help="CPU thread count.")
    p_tc.add_argument("-v", "--verbose", action="store_true", help="Print detailed stage diagnostics.")
    p_tc.set_defaults(func=_cmd_trio_call)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
