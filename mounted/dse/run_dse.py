#!/usr/bin/env python3
"""Batch ScaleHLS DSE runner for statically-sized GEMM kernels.

The script generates one C++ GEMM kernel per (I, J, K) triplet, lowers it with
cgeist, runs ScaleHLS's scalehls-dse-pipeline, and translates both the selected
DSE result and exported Pareto MLIR designs to HLS C++.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

TOP_FUNC = "gemm"


@dataclass(frozen=True, order=True)
class GemmSize:
    i: int
    j: int
    k: int

    @property
    def name(self) -> str:
        return f"gemm_i{self.i}_j{self.j}_k{self.k}"


@dataclass
class CaseResult:
    case: str
    i: int
    j: int
    k: int
    status: str
    elapsed_seconds: float
    selected_hls: str = ""
    pareto_mlir_count: int = 0
    pareto_hls_count: int = 0
    error: str = ""


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    inferred_project_root = script_dir.parent.parent
    parser = argparse.ArgumentParser(
        description="Run ScaleHLS C/C++ DSE for a list of GEMM sizes."
    )
    parser.add_argument(
        "--sizes",
        type=Path,
        default=script_dir / "gemm_sizes.csv",
        help="CSV file containing I,J,K columns (default: gemm_sizes.csv).",
    )
    parser.add_argument(
        "--size",
        action="append",
        default=[],
        metavar="IxJxK",
        help="Add a GEMM size, e.g. --size 32x64x16. May be repeated.",
    )
    parser.add_argument(
        "--target-spec",
        type=Path,
        default=script_dir / "target_spec.json",
        help="ScaleHLS target/DSE JSON specification.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=inferred_project_root,
        help="ScaleHLS-HIDA repository root.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=script_dir / "results",
        help="Output root directory.",
    )
    parser.add_argument("--cgeist", default="", help="Path to cgeist.")
    parser.add_argument("--scalehls-opt", default="", help="Path to scalehls-opt.")
    parser.add_argument(
        "--scalehls-translate", default="", help="Path to scalehls-translate."
    )
    parser.add_argument(
        "--cgeist-opt-level",
        choices=["0", "1", "2", "3"],
        default="3",
        help="cgeist optimization level (default: 3).",
    )
    parser.add_argument(
        "--no-vitis-directives",
        action="store_true",
        help="Do not request Vitis-specific directives during HLS translation.",
    )
    parser.add_argument(
        "--no-pareto-hls",
        action="store_true",
        help="Keep Pareto MLIR files but do not translate each one to HLS C++.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete and regenerate an existing case directory.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failing GEMM case.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate sources and print commands without invoking ScaleHLS tools.",
    )
    return parser.parse_args()


def load_sizes(csv_path: Path, inline_sizes: Sequence[str]) -> list[GemmSize]:
    sizes: set[GemmSize] = set()

    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"{csv_path} has no header")
            normalized = {name.strip().lower(): name for name in reader.fieldnames}
            missing = {"i", "j", "k"} - normalized.keys()
            if missing:
                raise ValueError(
                    f"{csv_path} must have I,J,K columns; missing {sorted(missing)}"
                )
            for row_number, row in enumerate(reader, start=2):
                try:
                    size = GemmSize(
                        int(row[normalized["i"]]),
                        int(row[normalized["j"]]),
                        int(row[normalized["k"]]),
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid dimensions at {csv_path}:{row_number}: {row}"
                    ) from exc
                validate_size(size)
                sizes.add(size)
    elif not inline_sizes:
        raise FileNotFoundError(f"sizes file not found: {csv_path}")

    for value in inline_sizes:
        parts = value.lower().replace("×", "x").split("x")
        if len(parts) != 3:
            raise ValueError(f"invalid --size {value!r}; expected IxJxK")
        try:
            size = GemmSize(*(int(part) for part in parts))
        except ValueError as exc:
            raise ValueError(f"invalid --size {value!r}; dimensions must be integers") from exc
        validate_size(size)
        sizes.add(size)

    if not sizes:
        raise ValueError("no GEMM sizes were provided")
    return sorted(sizes)


def validate_size(size: GemmSize) -> None:
    if min(size.i, size.j, size.k) <= 0:
        raise ValueError(f"GEMM dimensions must be positive: {size}")


def find_tool(
    explicit: str,
    name: str,
    candidates: Iterable[Path],
    *,
    allow_missing: bool = False,
) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"{name} is not executable: {path}")
        return path

    from_path = shutil.which(name)
    if from_path:
        return Path(from_path).resolve()

    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    if allow_missing:
        # A dry run only needs a stable command label; no executable is invoked.
        return Path(name)

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"could not find {name} in PATH or expected build locations: {searched}"
    )


def gemm_source(size: GemmSize) -> str:
    return f'''// Generated by mounted/dse/run_dse.py
// GEMM dimensions: I={size.i}, J={size.j}, K={size.k}

extern "C" void {TOP_FUNC}(
    float A[{size.i}][{size.k}],
    float B[{size.k}][{size.j}],
    float C[{size.i}][{size.j}]) {{
  for (int i = 0; i < {size.i}; ++i) {{
    for (int j = 0; j < {size.j}; ++j) {{
      C[i][j] = 0.0f;
      for (int k = 0; k < {size.k}; ++k) {{
        C[i][j] += A[i][k] * B[k][j];
      }}
    }}
  }}
}}
'''


def command_string(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def run_command(
    cmd: Sequence[str],
    *,
    cwd: Path,
    log_path: Path,
    stdout_path: Path | None = None,
    dry_run: bool = False,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"$ {command_string(cmd)}\n"
    print(f"[{cwd.name}] {header.strip()}")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(header)
        log.flush()
        if dry_run:
            log.write("DRY RUN: command not executed\n")
            if stdout_path:
                stdout_path.parent.mkdir(parents=True, exist_ok=True)
                stdout_path.write_text("// DRY RUN placeholder\n", encoding="utf-8")
            return

        if stdout_path:
            stdout_path.parent.mkdir(parents=True, exist_ok=True)
            with stdout_path.open("w", encoding="utf-8") as stdout_file:
                process = subprocess.run(
                    [str(part) for part in cmd],
                    cwd=cwd,
                    stdout=stdout_file,
                    stderr=log,
                    text=True,
                    check=False,
                )
        else:
            process = subprocess.run(
                [str(part) for part in cmd],
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if process.returncode != 0:
            raise RuntimeError(
                f"command failed with exit code {process.returncode}; see {log_path}"
            )


def ensure_module_wrapper(source: Path, wrapped: Path) -> Path:
    text = source.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("module") or stripped.startswith("builtin.module"):
        return source
    indented = "\n".join(("  " + line) if line else "" for line in text.splitlines())
    wrapped.parent.mkdir(parents=True, exist_ok=True)
    wrapped.write_text(f"module {{\n{indented}\n}}\n", encoding="utf-8")
    return wrapped


def translate_mlir(
    mlir_file: Path,
    hls_file: Path,
    *,
    translate: Path,
    cwd: Path,
    log_file: Path,
    emit_vitis: bool,
    dry_run: bool,
) -> None:
    cmd = [str(translate), str(mlir_file), "-scalehls-emit-hlscpp"]
    if emit_vitis:
        cmd.append("-emit-vitis-directives")
    run_command(
        cmd,
        cwd=cwd,
        log_path=log_file,
        stdout_path=hls_file,
        dry_run=dry_run,
    )


def run_case(
    size: GemmSize,
    *,
    args: argparse.Namespace,
    cgeist: Path,
    scalehls_opt: Path,
    scalehls_translate: Path,
    target_spec: Path,
) -> CaseResult:
    start = time.monotonic()
    case_dir = args.results_dir / size.name
    if case_dir.exists() and args.force:
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    source_dir = case_dir / "source"
    mlir_dir = case_dir / "mlir"
    hls_dir = case_dir / "hls"
    logs_dir = case_dir / "logs"
    pareto_mlir_dir = mlir_dir / "pareto"
    pareto_wrapped_dir = mlir_dir / "pareto_wrapped"
    pareto_hls_dir = hls_dir / "pareto"
    for directory in (source_dir, mlir_dir, hls_dir, logs_dir, pareto_mlir_dir):
        directory.mkdir(parents=True, exist_ok=True)

    source = source_dir / f"{size.name}.cpp"
    cgeist_mlir = mlir_dir / "00_cgeist.mlir"
    selected_mlir = mlir_dir / "01_dse_selected.mlir"
    selected_hls = hls_dir / "gemm_selected.cpp"
    manifest = case_dir / "manifest.json"

    source.write_text(gemm_source(size), encoding="utf-8")

    cgeist_cmd = [
        str(cgeist),
        str(source),
        "-S",
        f"-O{args.cgeist_opt_level}",
        "--std=c++17",
        "--memref-fullrank",
        "--raise-scf-to-affine",
        f"--function={TOP_FUNC}",
        "-o",
        str(cgeist_mlir),
    ]
    run_command(
        cgeist_cmd,
        cwd=case_dir,
        log_path=logs_dir / "00_cgeist.log",
        dry_run=args.dry_run,
    )
    if args.dry_run and not cgeist_mlir.exists():
        cgeist_mlir.write_text("// DRY RUN placeholder\n", encoding="utf-8")
    if not cgeist_mlir.exists():
        raise RuntimeError(f"cgeist completed but did not create {cgeist_mlir}")

    pipeline_arg = (
        f"-scalehls-dse-pipeline=top-func={TOP_FUNC} "
        f"target-spec={target_spec}"
    )
    opt_cmd = [str(scalehls_opt), str(cgeist_mlir), pipeline_arg]
    run_command(
        opt_cmd,
        cwd=case_dir,
        log_path=logs_dir / "01_scalehls_dse.log",
        stdout_path=selected_mlir,
        dry_run=args.dry_run,
    )

    translate_mlir(
        selected_mlir,
        selected_hls,
        translate=scalehls_translate,
        cwd=case_dir,
        log_file=logs_dir / "02_translate_selected.log",
        emit_vitis=not args.no_vitis_directives,
        dry_run=args.dry_run,
    )

    exported_pareto = sorted(case_dir.glob(f"{TOP_FUNC}_pareto_*.mlir"))
    moved_pareto: list[Path] = []
    for old_path in exported_pareto:
        new_path = pareto_mlir_dir / old_path.name
        if new_path.exists():
            new_path.unlink()
        old_path.replace(new_path)
        moved_pareto.append(new_path)

    # The DSE pass emits CSVs in its working directory because the registered
    # pipeline exposes target-spec/top-func but not output-path/csv-path.
    csv_dir = case_dir / "csv"
    csv_dir.mkdir(exist_ok=True)
    for csv_path in sorted(case_dir.glob(f"{TOP_FUNC}*_space.csv")):
        csv_path.replace(csv_dir / csv_path.name)

    pareto_hls_count = 0
    if not args.no_pareto_hls:
        pareto_hls_dir.mkdir(parents=True, exist_ok=True)
        for index, pareto_mlir in enumerate(moved_pareto):
            wrapped = ensure_module_wrapper(
                pareto_mlir, pareto_wrapped_dir / pareto_mlir.name
            )
            hls_path = pareto_hls_dir / f"{pareto_mlir.stem}.cpp"
            try:
                translate_mlir(
                    wrapped,
                    hls_path,
                    translate=scalehls_translate,
                    cwd=case_dir,
                    log_file=logs_dir / f"pareto_translate_{index:03d}.log",
                    emit_vitis=not args.no_vitis_directives,
                    dry_run=args.dry_run,
                )
                pareto_hls_count += 1
            except RuntimeError as exc:
                # Preserve the selected result and every Pareto MLIR even when
                # one standalone Pareto function cannot be translated.
                with (logs_dir / "pareto_translation_failures.log").open(
                    "a", encoding="utf-8"
                ) as failure_log:
                    failure_log.write(f"{pareto_mlir.name}: {exc}\n")

    metadata = {
        "case": size.name,
        "dimensions": {"I": size.i, "J": size.j, "K": size.k},
        "top_function": TOP_FUNC,
        "target_spec": str(target_spec),
        "tools": {
            "cgeist": str(cgeist),
            "scalehls_opt": str(scalehls_opt),
            "scalehls_translate": str(scalehls_translate),
        },
        "commands": {
            "cgeist": command_string(cgeist_cmd),
            "dse": command_string(opt_cmd),
        },
        "outputs": {
            "cgeist_mlir": str(cgeist_mlir),
            "selected_mlir": str(selected_mlir),
            "selected_hls": str(selected_hls),
            "pareto_mlir_count": len(moved_pareto),
            "pareto_hls_count": pareto_hls_count,
        },
    }
    manifest.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    return CaseResult(
        case=size.name,
        i=size.i,
        j=size.j,
        k=size.k,
        status="dry-run" if args.dry_run else "ok",
        elapsed_seconds=round(time.monotonic() - start, 3),
        selected_hls=str(selected_hls),
        pareto_mlir_count=len(moved_pareto),
        pareto_hls_count=pareto_hls_count,
    )


def write_summary(results_dir: Path, results: Sequence[CaseResult]) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "summary.json"
    csv_path = results_dir / "summary.csv"
    json_path.write_text(
        json.dumps([asdict(result) for result in results], indent=2) + "\n",
        encoding="utf-8",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(asdict(results[0]).keys()) if results else [
            "case", "i", "j", "k", "status", "elapsed_seconds",
            "selected_hls", "pareto_mlir_count", "pareto_hls_count", "error",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))


def main() -> int:
    args = parse_args()
    args.project_root = args.project_root.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    target_spec = args.target_spec.expanduser().resolve()
    sizes_path = args.sizes.expanduser().resolve()

    try:
        sizes = load_sizes(sizes_path, args.size)
        if not target_spec.is_file():
            raise FileNotFoundError(f"target spec not found: {target_spec}")
        # Parse early to catch malformed JSON before launching expensive jobs.
        with target_spec.open(encoding="utf-8") as handle:
            json.load(handle)

        cgeist = find_tool(
            args.cgeist,
            "cgeist",
            [args.project_root / "polygeist" / "build" / "bin" / "cgeist"],
            allow_missing=args.dry_run,
        )
        scalehls_opt = find_tool(
            args.scalehls_opt,
            "scalehls-opt",
            [args.project_root / "build" / "bin" / "scalehls-opt"],
            allow_missing=args.dry_run,
        )
        scalehls_translate = find_tool(
            args.scalehls_translate,
            "scalehls-translate",
            [args.project_root / "build" / "bin" / "scalehls-translate"],
            allow_missing=args.dry_run,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"Project root : {args.project_root}")
    print(f"Target spec  : {target_spec}")
    print(f"Results      : {args.results_dir}")
    print(f"GEMM cases   : {len(sizes)}")

    results: list[CaseResult] = []
    for size in sizes:
        print(f"\n=== {size.name} ===")
        try:
            result = run_case(
                size,
                args=args,
                cgeist=cgeist,
                scalehls_opt=scalehls_opt,
                scalehls_translate=scalehls_translate,
                target_spec=target_spec,
            )
        except Exception as exc:  # Keep the remaining batch useful by default.
            result = CaseResult(
                case=size.name,
                i=size.i,
                j=size.j,
                k=size.k,
                status="failed",
                elapsed_seconds=0.0,
                error=str(exc),
            )
            print(f"FAILED: {exc}", file=sys.stderr)
            results.append(result)
            write_summary(args.results_dir, results)
            if args.stop_on_error:
                break
            continue
        results.append(result)
        write_summary(args.results_dir, results)

    failed = sum(result.status == "failed" for result in results)
    print(f"\nCompleted {len(results)} case(s); failures: {failed}")
    print(f"Summary: {args.results_dir / 'summary.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())