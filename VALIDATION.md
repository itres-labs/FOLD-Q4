# Validation record

Date: 2026-07-15

## Checks completed while assembling this repository

- The three patches were applied sequentially in an isolated checkout of exact `llama.cpp` commit `e920c523e3b8a0163fe498af5bf90df35ff51d25`.
- The resulting tracked file set was exactly the six expected runtime files.
- Every patch passed a reverse-application check on the patched tree.
- `fold_q4.py` passed Python bytecode compilation.
- `self-test` passed its greedy selector, map, tiny synthetic GGUF, raw tensor compaction, and patch-file checks.
- `prepare-corpora` produced eight separate deterministic files, a valid manifest, minimum requested sizes, and distinct calibration/evaluation content.
- The workflow YAML and all requested documents passed structural and text checks.

## Checks not possible in the assembly environment

- A local CMake build was not run because CMake was not installed.
- HIP sources were not compiled because ROCm and a HIP GPU were not present.
- The complete 100+ GiB pipeline was not run because the model shards and target hardware are external inputs.

The included GitHub Actions workflow applies the same patch series and performs a CPU `llama-cli` build. HIP compilation and the full experiment must be run on the target ROCm system. A successful full run records its own stronger evidence in `MANIFEST.json`, `REPORT.md`, and the command logs.
