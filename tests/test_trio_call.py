"""Contract and live end-to-end tests for `pb.call_trio` / `pb.trio_call` and `panbiota trio-call` CLI."""
from __future__ import annotations

import gzip
import importlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

import panbiota as pb
from panbiota import MissingBackendError
from panbiota.cli import main as cli_main
from panbiota import trio as pb_trio


def _has_live_trio_backends() -> bool:
    try:
        import importlib.metadata as md

        carina = importlib.import_module("carina")
        chiasm = importlib.import_module("chiasm")
        c_ver = pb_trio._parse_version_tuple(md.version("carina-asm"))
        ch_ver = pb_trio._parse_version_tuple(md.version("chiasm"))
    except Exception:
        return False
    asm_params = inspect.signature(getattr(carina, "assemble", lambda: None)).parameters
    return (
        {"maternal", "paternal", "out_hap1", "out_hap2"}.issubset(asm_params)
        and callable(getattr(chiasm, "align_batch_to_bam", None))
        and callable(getattr(chiasm, "call_trio_joint", None))
        and (c_ver is None or c_ver >= (0, 4, 0))
        and (ch_ver is None or ch_ver >= (1, 4, 0))
    )


def _make_fake_trio_backends():
    recorded: dict[str, list] = {"assemble": [], "align": [], "joint": []}

    def fake_assemble(
        reads,
        out_fasta,
        *,
        reads2=None,
        maternal=None,
        paternal=None,
        out_hap1=None,
        out_hap2=None,
        out_gfa=None,
        out_stats=None,
        threads=None,
    ):
        recorded["assemble"].append(
            {"reads": str(reads), "maternal": maternal, "paternal": paternal, "threads": threads}
        )
        Path(out_fasta).write_text(">ctg1\nACGTACGT\n", encoding="utf-8")
        if out_hap1 is not None:
            Path(out_hap1).write_text(">h1\nACGTACGT\n", encoding="utf-8")
        if out_hap2 is not None:
            Path(out_hap2).write_text(">h2\nACGTACGT\n", encoding="utf-8")
        return SimpleNamespace(stats={"n_contigs": 2, "n_reads": 10, "mode": "trio_binned" if (maternal or paternal) else "diploid"})

    def fake_align_batch_to_bam(ref_path, jobs, *, threads=8):
        recorded["align"].append({"ref_path": ref_path, "jobs": list(jobs), "threads": threads})
        out = []
        for _, bam_out, _, _, _ in jobs:
            Path(bam_out).write_bytes(b"FAKEBAM")
            out.append(SimpleNamespace(to_dict=lambda: {"n_mapped": 10, "n_unmapped": 0}))
        return out

    def fake_call_trio_joint(
        ref_path,
        proband_bam,
        out_vcf,
        *,
        hap1_bam="",
        hap2_bam="",
        maternal_bam="",
        paternal_bam="",
        region="",
        proband_name="PROBAND",
        maternal_name="MATERNAL",
        paternal_name="PATERNAL",
        assembly_is_trio_binned=False,
        threads=8,
        verbose=False,
    ):
        recorded["joint"].append(
            {
                "ref_path": ref_path,
                "hap1_bam": hap1_bam,
                "hap2_bam": hap2_bam,
                "proband_bam": proband_bam,
                "maternal_bam": maternal_bam,
                "paternal_bam": paternal_bam,
                "assembly_is_trio_binned": assembly_is_trio_binned,
                "region": region,
            }
        )
        Path(out_vcf).write_text("##fileformat=VCFv4.3\n", encoding="utf-8")
        Path(str(out_vcf) + ".tbi").write_bytes(b"TBI")
        has_parents = bool(maternal_bam or paternal_bam)
        return SimpleNamespace(
            n_total_calls=42,
            n_snp=38,
            n_mnv=1,
            n_indel=2,
            n_sv=1,
            n_asm_and_read=35,
            n_asm_only=4,
            n_read_only=3,
            n_paternal=18 if has_parents else 0,
            n_maternal=17 if has_parents else 0,
            n_both=5 if has_parents else 0,
            n_denovo=1 if (maternal_bam and paternal_bam) else 0,
            n_mendelian_violation=0,
            n_untransmitted=1,
        )

    fake_carina = SimpleNamespace(assemble=fake_assemble)
    fake_chiasm = SimpleNamespace(align_batch_to_bam=fake_align_batch_to_bam, call_trio_joint=fake_call_trio_joint)
    return fake_carina, fake_chiasm, recorded


def test_trio_call_alias_and_missing_backend_error(tmp_path: Path) -> None:
    assert pb.trio_call is pb.call_trio
    err = ModuleNotFoundError("No module named 'carina'", name="carina")
    with mock.patch("panbiota._registry.importlib.import_module", side_effect=err):
        with pytest.raises(MissingBackendError) as exc_info:
            pb.call_trio(ref=tmp_path / "r.fa", proband=tmp_path / "p.fq", out_vcf=tmp_path / "o.vcf.gz")
    assert "carina-asm" in str(exc_info.value)


def test_call_trio_rejects_outdated_carina_and_chiasm(tmp_path: Path) -> None:
    def old_assemble(reads, out_fasta, *, reads2=None, out_gfa=None, out_stats=None, threads=None):
        pass

    fake_carina, fake_chiasm, _ = _make_fake_trio_backends()
    old_carina = SimpleNamespace(assemble=old_assemble)

    # 1. Old CARINA 0.2.0 rejected
    def loader_old_carina(key, caller=None):
        return (old_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.2.0") if key == "assemble_genome" else (fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.6.1")

    with mock.patch("panbiota.trio.load_backend", side_effect=loader_old_carina):
        with pytest.raises(RuntimeError, match="carina-asm>=0.4.0"):
            pb.call_trio(ref=tmp_path / "r.fa", proband=tmp_path / "p.fq", out_vcf=tmp_path / "o.vcf.gz")

    # 2. Old CHIASM 1.3.0 rejected even when functions exist
    def loader_old_chiasm(key, caller=None):
        return (fake_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.4.0") if key == "assemble_genome" else (fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.3.0")

    with mock.patch("panbiota.trio.load_backend", side_effect=loader_old_chiasm):
        with pytest.raises(RuntimeError, match="chiasm>=1.6.1"):
            pb.call_trio(ref=tmp_path / "r.fa", proband=tmp_path / "p.fq", out_vcf=tmp_path / "o.vcf.gz")


def test_call_trio_input_guards_missing_empty_and_duplicate_names(tmp_path: Path) -> None:
    fake_carina, fake_chiasm, _ = _make_fake_trio_backends()

    def loader(key, caller=None):
        return (fake_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.4.0") if key == "assemble_genome" else (fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.6.1")

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">c1\nACGTACGT\n", encoding="utf-8")
    empty_prob = tmp_path / "empty.fq"
    empty_prob.write_bytes(b"")
    ok_fq = tmp_path / "ok.fq"
    ok_fq.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")
    hdr_only = tmp_path / "hdr_only.fa"
    hdr_only.write_text(">c1\n", encoding="utf-8")

    with mock.patch("panbiota.trio.load_backend", side_effect=loader):
        with pytest.raises(FileNotFoundError, match="Reference FASTA"):
            pb.call_trio(ref=tmp_path / "missing.fa", proband=ok_fq, out_vcf=tmp_path / "o.vcf.gz")
        with pytest.raises(ValueError, match="empty"):
            pb.call_trio(ref=ref_fa, proband=empty_prob, out_vcf=tmp_path / "o.vcf.gz")
        with pytest.raises(ValueError, match="distinct"):
            pb.call_trio(
                ref=ref_fa, proband=ok_fq, maternal=ok_fq,
                proband_name="SAME", maternal_name="SAME", out_vcf=tmp_path / "o.vcf.gz",
            )
        with pytest.raises(ValueError, match="0 bases"):
            pb.call_trio(ref=hdr_only, proband=ok_fq, out_vcf=tmp_path / "o.vcf.gz")


def test_call_trio_and_prepare_ref_reject_workdir_input_collisions(tmp_path: Path) -> None:
    """Inputs residing at fixed workdir scratch/output paths must be rejected before unlinking."""
    fake_carina, fake_chiasm, recorded = _make_fake_trio_backends()

    def loader(key, caller=None):
        return (
            (fake_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.4.0")
            if key == "assemble_genome"
            else (fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.6.1")
        )

    wd = tmp_path / "wd"
    wd.mkdir()
    ext_ref = tmp_path / "ext_ref.fa"
    ext_ref.write_text(">chr1\n" + "ACGT" * 20 + "\n", encoding="utf-8")
    ext_fq = tmp_path / "ext_prob.fq"
    ext_fq.write_text("@r1\nACGT\n+\nIIII\n", encoding="utf-8")

    # 1. Direct _prepare_indexed_reference collision with regular _panbiota_reference.fa
    wd_ref = wd / "_panbiota_reference.fa"
    ref_bytes = b">chrKeep\n" + b"ACGT" * 20 + b"\n"
    wd_ref.write_bytes(ref_bytes)
    with mock.patch.object(pb_trio, "_unlink_if_exists", wraps=pb_trio._unlink_if_exists) as unlink_spy:
        with pytest.raises(ValueError, match="workdir"):
            pb_trio._prepare_indexed_reference(wd_ref, wd)
    assert unlink_spy.call_count == 0
    assert wd_ref.read_bytes() == ref_bytes
    wd_ref.unlink()

    # 2. call_trio collisions on ref, proband FASTA/uBAM, and parental FASTAs inside workdir
    collision_cases = [
        ("ref", wd / "_panbiota_reference.fa", b">chrRef\nACGTACGT\n", {}),
        ("proband", wd / "proband_all.fa", b">read1\nACGTACGT\n", {}),
        ("proband", wd / "proband.bam", b"FAKEUBAM", {}),
        ("maternal", wd / "hap2_mat.fa", b">mat1\nACGTACGT\n", {}),
        ("paternal", wd / "hap1_pat.fa", b">pat1\nACGTACGT\n", {}),
    ]
    with mock.patch("panbiota.trio.load_backend", side_effect=loader):
        for role, colliding_path, payload, extra in collision_cases:
            colliding_path.write_bytes(payload)
            kwargs = {
                "ref": ext_ref,
                "proband": ext_fq,
                "out_vcf": tmp_path / "out.vcf.gz",
                "workdir": wd,
                "threads": 2,
                **extra,
            }
            kwargs[role] = colliding_path
            with mock.patch.object(pb_trio, "_unlink_if_exists", wraps=pb_trio._unlink_if_exists) as unlink_spy:
                with pytest.raises(ValueError, match="workdir"):
                    pb.call_trio(**kwargs)
            assert unlink_spy.call_count == 0, f"_unlink_if_exists ran before rejecting {role}={colliding_path.name}"
            assert colliding_path.read_bytes() == payload
            assert recorded["assemble"] == [] and recorded["align"] == []
            colliding_path.unlink()

        # Incoming symlink outside workdir targeting a regular reserved workdir file
        target_fa = wd / "proband_all.fa"
        target_payload = b">read_via_symlink\nACGTACGT\n"
        target_fa.write_bytes(target_payload)
        ext_link = tmp_path / "prob_link.fa"
        ext_link.symlink_to(target_fa)
        with mock.patch.object(pb_trio, "_unlink_if_exists", wraps=pb_trio._unlink_if_exists) as unlink_spy:
            with pytest.raises(ValueError, match="workdir"):
                pb.call_trio(ref=ext_ref, proband=ext_link, out_vcf=tmp_path / "out.vcf.gz", workdir=wd, threads=2)
        assert unlink_spy.call_count == 0
        assert target_fa.read_bytes() == target_payload
        assert recorded["assemble"] == [] and recorded["align"] == []
        ext_link.unlink()
        target_fa.unlink()

        # Outgoing symlink at a reserved BAM name inside workdir passed directly as proband must be rejected
        ext_child = tmp_path / "child.fq.gz"
        ext_child_payload = b"@r_ext\nACGTACGT\n+\nIIIIIIII\n"
        ext_child.write_bytes(ext_child_payload)
        bam_symlink = wd / "proband.bam"
        bam_symlink.symlink_to(ext_child)
        with mock.patch.object(pb_trio, "_unlink_if_exists", wraps=pb_trio._unlink_if_exists) as unlink_spy:
            with pytest.raises(ValueError, match="workdir"):
                pb.call_trio(ref=ext_ref, proband=bam_symlink, out_vcf=tmp_path / "out.vcf.gz", workdir=wd, threads=2)
        assert unlink_spy.call_count == 0
        assert ext_child.read_bytes() == ext_child_payload
        assert recorded["assemble"] == [] and recorded["align"] == []

        # Pre-existing outgoing symlink at wd/proband.bam (and .bai) when passing external proband must unlink before writing BAM
        ext_bai = tmp_path / "keep_bai"
        ext_bai.write_bytes(b"KEEPBAI")
        bai_symlink = wd / "proband.bam.bai"
        bai_symlink.symlink_to(ext_bai)
        pb.call_trio(ref=ext_ref, proband=ext_child, out_vcf=tmp_path / "out_ok.vcf.gz", workdir=wd, threads=2)
        assert ext_child.read_bytes() == ext_child_payload
        assert ext_bai.read_bytes() == b"KEEPBAI"
        assert bam_symlink.is_file() and not bam_symlink.is_symlink()
        assert not bai_symlink.exists() and not bai_symlink.is_symlink()

    # 3. Stale outgoing symlink inside workdir targeting an external read-only ref still cleans up safely
    ro_dir = tmp_path / "ro_ref"
    ro_dir.mkdir()
    ro_fa = ro_dir / "genome.fa"
    ro_payload = b">chrRO\n" + b"ACGT" * 16 + b"\n"
    ro_fa.write_bytes(ro_payload)
    try:
        os.chmod(ro_dir, 0o555)
        r1 = pb_trio._prepare_indexed_reference(ro_fa, wd)
        assert r1.is_symlink() and r1.resolve() == ro_fa.resolve()
        # Re-running with the same external read-only ref must unlink/recreate only the symlink
        r2 = pb_trio._prepare_indexed_reference(ro_fa, wd)
        assert r2.is_symlink() and r2.resolve() == ro_fa.resolve()
        assert ro_fa.read_bytes() == ro_payload
    finally:
        os.chmod(ro_dir, 0o755)


def test_prepare_indexed_reference_uneven_wrap_whitespace_and_reused_workdir(tmp_path: Path) -> None:
    """Verify uneven wrapping, stray whitespace/blank lines, and reused workdirs produce valid .fai indices."""
    wd = tmp_path / "shared_wd"
    wd.mkdir()

    seq = "ACGT" * 200
    # 1. Unevenly wrapped FASTA (alternating 80/70 lines) must be re-wrapped uniformly in workdir
    #    without dropping an invalid .fai beside the user's reference.
    uneven_fa = tmp_path / "uneven.fa"
    lines = [">chrUneven\n"]
    pos, step = 0, 80
    while pos < len(seq):
        lines.append(seq[pos : pos + step] + "\n")
        pos += step
        step = 70 if step == 80 else 80
    uneven_fa.write_text("".join(lines), encoding="utf-8")

    out_ref = pb_trio._prepare_indexed_reference(uneven_fa, wd)
    assert out_ref.parent == wd
    assert not Path(str(uneven_fa) + ".fai").exists()
    entries, is_uniform = pb_trio._scan_and_validate_fasta_for_fai(out_ref)
    assert is_uniform is True
    assert entries[0][0] == "chrUneven" and entries[0][1] == len(seq) and entries[0][3] == 80

    # 2. All four whitespace / blank-line edge forms must be detected as non-uniform, re-wrapped
    #    with exact base length (never counting spaces/tabs as bases), and never drop invalid .fai.
    chunks = [seq[i : i + 80] for i in range(0, len(seq), 80)]
    whitespace_cases = {
        "blank_after_header.fa": ">chrWs\n\n" + "\n".join(chunks) + "\n",
        "trailing_space_all.fa": ">chrWs\n" + "\n".join(c + " " for c in chunks) + "\n",
        "trailing_space_some.fa": ">chrWs\n" + "\n".join((c + " " if i % 2 == 0 else c) for i, c in enumerate(chunks)) + "\n",
        "embedded_tab.fa": ">chrWs\n" + "\n".join((c[:40] + "\t" + c[40:] if i == 1 else c) for i, c in enumerate(chunks)) + "\n",
    }
    for fname, content in whitespace_cases.items():
        fa = tmp_path / fname
        fa.write_text(content, encoding="utf-8")
        prepped = pb_trio._prepare_indexed_reference(fa, wd)
        assert prepped.parent == wd, f"{fname} should be re-wrapped in workdir"
        assert not Path(str(fa) + ".fai").exists(), f"{fname} must not leave an invalid .fai beside input"
        ent, unif = pb_trio._scan_and_validate_fasta_for_fai(prepped)
        assert unif is True
        assert ent[0][0] == "chrWs" and ent[0][1] == len(seq) and ent[0][3] == 80

    # 3. Reused workdir across two different .fa.gz references must regenerate _panbiota_reference.fa.fai
    gz1 = tmp_path / "r1.fa.gz"
    gz2 = tmp_path / "r2.fa.gz"
    with gzip.open(gz1, "wt", encoding="utf-8") as fh:
        fh.write(">contigA\n" + "AAAA" * 10 + "\n")
    with gzip.open(gz2, "wt", encoding="utf-8") as fh:
        fh.write(">contigB\n" + "CCCC" * 15 + "\n")

    p1 = pb_trio._prepare_indexed_reference(gz1, wd)
    assert Path(str(p1) + ".fai").read_text(encoding="utf-8").startswith("contigA\t40\t")
    p2 = pb_trio._prepare_indexed_reference(gz2, wd)
    assert Path(str(p2) + ".fai").read_text(encoding="utf-8").startswith("contigB\t60\t")

    # 4. Reused workdir across two read-only directories with identical basename `genome.fa`
    ro1 = tmp_path / "ro1"
    ro2 = tmp_path / "ro2"
    ro1.mkdir()
    ro2.mkdir()
    g1 = ro1 / "genome.fa"
    g2 = ro2 / "genome.fa"
    g1.write_text(">build1\n" + "ACGT" * 10 + "\n", encoding="utf-8")
    g2.write_text(">build2\n" + "TGCA" * 12 + "\n", encoding="utf-8")
    try:
        os.chmod(ro1, 0o555)
        os.chmod(ro2, 0o555)
        r1 = pb_trio._prepare_indexed_reference(g1, wd)
        assert r1.resolve() == g1.resolve()
        assert Path(str(r1) + ".fai").read_text(encoding="utf-8").startswith("build1\t40\t")
        r2 = pb_trio._prepare_indexed_reference(g2, wd)
        assert r2.resolve() == g2.resolve()
        assert Path(str(r2) + ".fai").read_text(encoding="utf-8").startswith("build2\t48\t")
    finally:
        os.chmod(ro1, 0o755)
        os.chmod(ro2, 0o755)


def test_call_trio_contract_all_modes_gz_ref_and_cli(tmp_path: Path, capsys) -> None:
    fake_carina, fake_chiasm, recorded = _make_fake_trio_backends()

    def loader(key, caller=None):
        return (fake_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.4.0") if key == "assemble_genome" else (fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.6.1")

    ref_gz = tmp_path / "ref.fa.gz"
    with gzip.open(ref_gz, "wt", encoding="utf-8") as fh:
        fh.write(">chr1\n" + "ACGT" * 20 + "\n" + "TGCA" * 10 + "\n")
    prob = tmp_path / "prob.fq.gz"
    mat = tmp_path / "mat.fq.gz"
    pat = tmp_path / "pat.fq.gz"
    for p in (prob, mat, pat):
        p.write_bytes(b"@r1\nACGT\n+\nIIII\n")

    with mock.patch("panbiota.trio.load_backend", side_effect=loader):
        r_p = pb.trio_call(ref=ref_gz, proband=prob, out_vcf=tmp_path / "p.vcf.gz", threads=2)
        assert r_p.mode == "proband_only"
        assert r_p.tbi_path is not None and r_p.tbi_path.is_file()
        assert recorded["joint"][-1]["assembly_is_trio_binned"] is False
        assert Path(recorded["joint"][-1]["ref_path"]).suffix == ".fa"

        r_dm = pb.call_trio(ref=ref_gz, proband=prob, maternal=mat, out_vcf=tmp_path / "dm.vcf.gz", threads=2)
        assert r_dm.mode == "duo_maternal"
        assert recorded["joint"][-1]["assembly_is_trio_binned"] is True

        r_dp = pb.call_trio(ref=ref_gz, proband=prob, paternal=pat, out_vcf=tmp_path / "dp.vcf.gz", threads=2)
        assert r_dp.mode == "duo_paternal"

        wd = tmp_path / "persisted_wd"
        rc = cli_main([
            "trio-call",
            "--ref", str(ref_gz),
            "--proband", str(prob),
            "--maternal", str(mat),
            "--paternal", str(pat),
            "--workdir", str(wd),
            "-t", "2",
            "-o", str(tmp_path / "trio.vcf.gz"),
        ])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["mode"] == "full_trio"
        assert payload["n_paternal"] == 18
        assert payload["n_denovo"] == 1
        assert payload["workdir"] == str(wd.resolve())
        assert (wd / "_panbiota_reference.fa.fai").is_file()


def _sim_reads(hap1: str, hap2: str, cov: int, seed: int, fq_out: Path) -> None:
    rng = random.Random(seed)
    rlen = 3000
    n_reads = max(16, int(cov * len(hap1) / rlen))
    comp = str.maketrans("ACGT", "TGCA")
    with gzip.open(fq_out, "wt", encoding="utf-8") as fh:
        for i in range(n_reads):
            h = hap1 if (i % 2 == 0) else hap2
            st = rng.randint(0, max(0, len(h) - rlen))
            s = h[st : st + rlen]
            if rng.random() < 0.5:
                s = s.translate(comp)[::-1]
            fh.write(f"@r_{seed}_{i}\n{s}\n+\n{'I' * len(s)}\n")


@pytest.mark.skipif(
    not _has_live_trio_backends(),
    reason="CARINA >= 0.4.0 and CHIASM >= 1.4.0 trio backends not installed",
)
def test_live_call_trio_proband_duo_trio_uneven_ref_and_cli(tmp_path: Path) -> None:
    """Real end-to-end CARINA >=0.4.0 + CHIASM >=1.4.0 test with asymmetric truth (28 pat vs 20 mat),
    unevenly wrapped reference FASTA, and full trio CLI."""
    rng = random.Random(7)
    bases = "ACGT"
    ref_seq = "".join(rng.choice(bases) for _ in range(30000))

    # Write unevenly wrapped reference with a blank line after header and trailing spaces to exercise re-wrapping live!
    ref_fa = tmp_path / "ref_uneven.fa"
    with ref_fa.open("w", encoding="utf-8") as fh:
        fh.write(">chrSim\n\n")
        pos, step = 0, 80
        while pos < len(ref_seq):
            fh.write(ref_seq[pos : pos + step] + (" \n" if pos == 0 else "\n"))
            pos += step
            step = 70 if step == 80 else 80

    def mut(c: str) -> str:
        return bases[(bases.index(c) + 1) % 4]

    # Asymmetric truth: 28 paternal-only SNPs (dad=0/1, mom=0/0) and 20 homozygous maternal-only SNPs (mom=1/1, dad=0/0, so maternal origin is identifiable in a maternal duo without father; catches father/mother swaps!)
    pat_a, pat_b = list(ref_seq), list(ref_seq)
    mat_a, mat_b = list(ref_seq), list(ref_seq)
    pat_positions = list(range(1500, 29500, 1000))[:28]
    pat_set = set(pat_positions)
    mat_positions = [p for p in range(1900, 29500, 1300) if p not in pat_set][:20]
    for p in pat_positions:
        pat_a[p] = mut(ref_seq[p])
    for p in mat_positions:
        mat_a[p] = mat_b[p] = mut(ref_seq[p])

    prob_fq = tmp_path / "child.fq.gz"
    mat_fq = tmp_path / "mom.fq.gz"
    pat_fq = tmp_path / "dad.fq.gz"
    _sim_reads("".join(pat_a), "".join(mat_a), 28, 101, prob_fq)
    _sim_reads("".join(mat_a), "".join(mat_b), 28, 102, mat_fq)
    _sim_reads("".join(pat_a), "".join(pat_b), 28, 103, pat_fq)

    # 1. Proband-only via Python API on unevenly wrapped ref -> exact ~48 SNPs (NEVER 20,000+ garbage!)
    r_p = pb.call_trio(ref=ref_fa, proband=prob_fq, out_vcf=tmp_path / "p.vcf.gz", threads=4)
    assert r_p.mode == "proband_only"
    assert 40 <= r_p.n_snp <= 55
    assert r_p.tbi_path is not None and r_p.tbi_path.is_file()
    assert not Path(str(ref_fa) + ".fai").exists()

    # 2. Maternal Duo via alias pb.trio_call -> asymmetric paternal > maternal preserved
    r_d = pb.trio_call(ref=ref_fa, proband=prob_fq, maternal=mat_fq, out_vcf=tmp_path / "d.vcf.gz", threads=4)
    assert r_d.mode == "duo_maternal"
    assert r_d.n_paternal >= 24 and r_d.n_maternal >= 17 and r_d.n_paternal > r_d.n_maternal

    # 3. Full Trio via CLI `panbiota trio-call`
    out_trio = tmp_path / "trio_cli.vcf.gz"
    proc = subprocess.run(
        [
            sys.executable, "-m", "panbiota.cli", "trio-call",
            "--ref", str(ref_fa),
            "--proband", str(prob_fq),
            "--maternal", str(mat_fq),
            "--paternal", str(pat_fq),
            "-t", "4",
            "-o", str(out_trio),
        ],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "full_trio"
    assert payload["n_paternal"] >= 24 and payload["n_maternal"] >= 17 and payload["n_paternal"] > payload["n_maternal"]
    assert payload["n_mendelian_violation"] == 0
    assert out_trio.is_file() and Path(str(out_trio) + ".tbi").is_file()
