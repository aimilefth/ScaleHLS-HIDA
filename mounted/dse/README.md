# ScaleHLS GEMM design-space exploration

This directory batch-generates statically sized C++ GEMM kernels, lowers them
with Polygeist `cgeist`, runs ScaleHLS's `scalehls-dse-pipeline`, and emits HLS
C++ for the selected design and every exported Pareto design that can be
translated independently.

## Run

Run this inside the built ScaleHLS-HIDA environment or container:

```bash
cd mounted/dse
./run_dse.sh
```

The script searches `PATH` first, then these repository-relative locations:

```text
polygeist/build/bin/cgeist
build/bin/scalehls-opt
build/bin/scalehls-translate
```

Explicit paths can also be supplied:

```bash
./run_dse.sh \
  --cgeist /path/to/cgeist \
  --scalehls-opt /path/to/scalehls-opt \
  --scalehls-translate /path/to/scalehls-translate
```

## GEMM sizes

Edit `gemm_sizes.csv`; each row is an `I,J,K` triplet. Additional dimensions can
be supplied without editing the CSV:

```bash
./run_dse.sh --size 24x48x16 --size 128x64x32
```

The generated top function computes `C[I][J] = A[I][K] * B[K][J]` and is named
`gemm`, matching the DSE pipeline option `top-func=gemm`.

## Output layout

Each triplet gets an isolated working directory:

```text
results/gemm_iI_jJ_kK/
├── source/                  generated C++ kernel
├── mlir/
│   ├── 00_cgeist.mlir      Polygeist output
│   ├── 01_dse_selected.mlir
│   ├── pareto/             DSE-exported Pareto MLIR
│   └── pareto_wrapped/     module wrappers when needed for translation
├── hls/
│   ├── gemm_selected.cpp   HLS C++ for the selected DSE design
│   └── pareto/             HLS C++ for Pareto designs
├── csv/                     loop/function design-space CSV files
├── logs/                    one log per stage
└── manifest.json            dimensions, commands, tools, and output counts
```

A batch-level `results/summary.csv` and `results/summary.json` are updated after
every case.

## Useful options

```bash
# Validate source generation and print commands only
./run_dse.sh --dry-run

# Replace existing case directories
./run_dse.sh --force

# Keep Pareto MLIR but only translate the selected result
./run_dse.sh --no-pareto-hls

# Emit generic Vivado-style directives instead of Vitis directives
./run_dse.sh --no-vitis-directives

# Stop immediately when a case fails
./run_dse.sh --stop-on-error
```

## Pipeline used

For each generated kernel, the main stages are equivalent to:

```bash
cgeist kernel.cpp -S -O3 --std=c++17 \
  --memref-fullrank --raise-scf-to-affine --function=gemm \
  -o 00_cgeist.mlir

scalehls-opt 00_cgeist.mlir \
  '-scalehls-dse-pipeline=top-func=gemm target-spec=/abs/path/target_spec.json' \
  > 01_dse_selected.mlir

scalehls-translate 01_dse_selected.mlir \
  -scalehls-emit-hlscpp -emit-vitis-directives \
  > gemm_selected.cpp
```

The DSE pass writes its Pareto MLIR and CSV files in the per-case working
directory; the runner moves them into the organized folders shown above.