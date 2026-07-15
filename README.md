# FOLD-Q4 for DeepSeek-V4-Flash

FOLD-Q4 makes a large Mixture-of-Experts model fit by keeping a smaller set of real experts and making the missing expert slots reuse their closest retained expert, without retraining the model.

This repository is a reproducible, guarded implementation of that idea for DeepSeek-V4-Flash GGUF files in a pinned `llama.cpp` fork. It was built around the expert-pool consolidation proposed by [ConMoE](https://arxiv.org/html/2605.29350v1), then adapted to produce a physically smaller GGUF and execute it on the ROCm/HIP backend.

## Status

The configuration is:

| Item | Tested value |
|---|---|
| Model | DeepSeek-V4-Flash |
| Original routed experts | 256 per layer |
| Retained physical experts | 192 per layer |
| MoE layers | 43 |
| Router | Unchanged; top-6 logical routing |
| Source | User-supplied full Q4 GGUF shards |
| Compact result | Four shards, approximately 110.17 GiB in the original experiment |
| Runtime | `llama.cpp` b9991, commit `e920c523e3b8a0163fe498af5bf90df35ff51d25` |
| Proven backend | HIP/ROCm on Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`) |
| Safe graph setting | `GGML_CUDA_GRAPH_DISABLE_DSV4=1` |
| Demonstrated context | 32,000 tokens, batch 2,048, micro-batch 512 |

This is working research software. It's important to note that this isn't an upstream-ready general solution. The selective DSV4 graph setting is still required on the tested machine. It leaves graph support enabled globally but rejects captured graphs containing DeepSeek-V4-specific nodes. Rejection messages are expected when graph debugging is enabled.

Also it's important to remark that the repository does **not** claim that FOLD-Q4 matches the untouched Q4 model on standard benchmarks, reduces per-token MoE compute, fixes ROCm graph replay generally or establishes a state-of-the-art compression result. `PAPER.md` states exactly what is and is not supported by the evidence.

`VALIDATION.md` records which package checks were executed before release and which require the target ROCm machine and model files.

## What the program does

`fold_q4.py run` performs the complete guarded workflow:

1. Uses an existing fork or clones the exact tested `llama.cpp` commit.
2. Applies the required runtime, duplicate-route, and selective-graph patches in order.
3. Builds the HIP backend and all required tools.
4. Measures an unfolded IQ3 reference model.
5. Collects domain-specific importance matrices from independent calibration text.
6. Selects representative experts with a joint, utility-weighted medoid objective.
7. Builds identity, semantic, and compact logical-to-physical maps.
8. Proves that the identity map is neutral before trusting the patched runtime.
9. Measures the semantic substitution on the complete IQ3 model before writing a very large Q4 output.
10. Physically copies only the selected Q4 expert slices while preserving every other tensor.
11. Benchmarks and validates the compact GGUF with final perplexity and a deterministic smoke generation.
12. Writes `REPORT.md`, `report.json`, `MANIFEST.json`, logs, hashes, and a ready-to-run `DEMO.sh`.

Every stage is resumable. The saved state is bound to the script, patch hashes, source commit, tracked runtime diff, model files, corpus files, and material settings. Results from different runtime versions cannot silently be mixed.

## What is deliberately excluded

The patch series contains only:

- `0001-dsv4-fold-runtime.patch`: logical-to-physical maps and variable physical expert counts.
- `0002-duplicate-physical-expert-ids.patch`: correct enumeration when two logical top-k routes map to the same physical expert.
- `0003-dsv4-selective-graph-workaround.patch`: selective graph rejection and diagnostics.

The experimental “force MMQ during decode” patch and the earlier fusion probes are not part of the reproduction. They were diagnostic branches, not required parts of the working result.

## Requirements

You need:

- Linux, Python 3.10 or newer, Git, CMake, a C/C++ toolchain, ROCm/HIP, and `rocminfo`.
- NumPy. The script imports GGUF support directly from the selected `llama.cpp/gguf-py` tree.
- A legally obtained DeepSeek-V4-Flash IQ3 GGUF. Its first shard is passed to `--iq3`.
- Every shard of the untouched full Q4 GGUF. A quoted glob is passed to `--q4-glob`.
- Enough storage for the IQ3 reference, full Q4 source, compact output, and build/work data. More than 400 GiB on the working volume is a sensible practical allowance for the demonstrated files.
- Enough memory for the chosen context. The tested 128 GB APU relies on unified memory and still needs room for KV cache and temporary buffers.

The program never downloads or redistributes model weights.

## Quick start

Clone this repository and your `llama.cpp` fork. The fork should be at the tested commit or descend from it.

```bash
git clone https://github.com/YOUR_ACCOUNT/llama.cpp.git /models/llama.cpp-fold
git -C /models/llama.cpp-fold checkout e920c523e3b8a0163fe498af5bf90df35ff51d25

python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Check the complete patch series without changing the fork:

```bash
python3 fold_q4.py patch-check --llama-dir /models/llama.cpp-fold
```

For an infrastructure demonstration, create deterministic calibration and evaluation files:

```bash
python3 fold_q4.py prepare-corpora --output-dir "$PWD/corpora"
```

These generated files verify that the machinery works. They are synthetic and are **not** a scientific benchmark. Replace them with independent, representative corpora before publishing quality claims.

Run or resume the complete experiment:

```bash
python3 fold_q4.py run \
  --work-dir /models/fold-q4-work/reproduction \
  --llama-dir /models/llama.cpp-fold \
  --iq3 /models/DeepSeek-V4-Flash-IQ3/DeepSeek-V4-Flash-IQ3-00001-of-00004.gguf \
  --q4-glob '/models/DeepSeek-V4-Flash-Q4/*.gguf' \
  --cal-dir "$PWD/corpora/calibration" \
  --eval-dir "$PWD/corpora/evaluation" \
  --output /models/fold-q4-work/output/DeepSeek-V4-Flash-FOLD-Q4.gguf \
  --backend hip \
  --gfx gfx1151 \
  --keep 192 \
  --no-adaptive \
  --demo-ctx 32000 \
  --demo-batch 2048 \
  --demo-ubatch 512 \
  --target-tps 8
```

The first IQ3 shard is enough because `llama.cpp` discovers its remaining shards. The Q4 glob must match all and only the source Q4 shards; the preflight stage checks the GGUF split metadata.

If this repository is placed inside the `llama.cpp` fork, omit `--llama-dir`; the current checkout is detected automatically. Already-applied patches are recognized and are not applied twice.

## Demonstration

After all gates pass:

```bash
python3 fold_q4.py demo --work-dir /models/fold-q4-work/reproduction
```

The same command is saved as:

```bash
/models/fold-q4-work/reproduction/DEMO.sh
```

By default it uses the proven settings: unified memory, selective DSV4 graph rejection, Flash Attention, 32,000-token context, `-b 2048`, `-ub 512`, and `--spec-type ngram-mod`.

To expose the result through `llama-server`:

```bash
python3 fold_q4.py serve \
  --work-dir /models/fold-q4-work/reproduction \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 32000
```

## Quality gates

The three maps have separate jobs:

| Map | Physical tensors | Purpose |
|---|---:|---|
| `fold-identity.map` | Complete IQ3, 256 experts | The map path must reproduce the unmodified model within a strict PPL tolerance. |
| `fold-semantic.map` | Complete IQ3, 256 experts | Measures only the effect of mapping 256 logical experts onto 192 representatives. |
| `fold-compact.map` | Compact Q4, 192 experts | Converts logical IDs to the physical slots stored in the new GGUF. |

The semantic gate defaults to a weighted mean PPL increase of at most 1.5% and a worst-domain increase of at most 3%. If it fails, the costly Q4 write is blocked. `--force-semantic` exists for investigation, and any result produced through it is labelled experimental.

After materialization, a second safety gate compares compact-Q4 PPL with the already-validated semantic IQ3 path. The worst-domain increase may not exceed 10% by default. This loose cross-quantization limit is meant to catch a broken copy or runtime, not to claim Q4/IQ3 parity. A failure withholds the interactive demonstration.

`llama-bench` is used only for speed. It is never accepted as evidence that generated text is correct.

## Useful commands

```bash
# Inspect progress
python3 fold_q4.py status --work-dir /models/fold-q4-work/reproduction

# Resume after an interruption
python3 fold_q4.py run [the same arguments]

# Deliberately invalidate this stage and every later stage
python3 fold_q4.py run [the same arguments] --restart-from semantic_gate

# Include source-model SHA-256 values in the final manifest (slow on hundreds of GB)
python3 fold_q4.py run [the same arguments] --hash-inputs

# Exercise the selector and raw GGUF compactor on a tiny generated model
python3 fold_q4.py self-test --llama-dir /models/llama.cpp-fold
```

Do not change material arguments while reusing a work directory. Start a new work directory for a new model, corpus, expert budget, runtime revision, or patch set.

## About `GGML_CUDA_GRAPH_DISABLE_DSV4=1`

On the tested ROCm/gfx1151 system, both the untouched IQ3 model and FOLD could generate corrupted output with HIP graph replay active. This proved that the underlying graph issue was not introduced by FOLD. The third patch adds a selective compatibility rule. With `GGML_CUDA_GRAPH_DISABLE_DSV4=1`, only graph candidates containing recognized DSV4 nodes are rejected; unrelated graphs can still be captured and replayed.

The flag is enabled by default. `--no-disable-dsv4-graphs` is an experimental diagnostic option, not part of the proven reproduction. `--graph-debug` explains every rejection and can create a very large log.

## Troubleshooting

- **Patch conflict:** run `patch-check`. A fork that moved far beyond b9991 may need a reviewed port. Do not use `--allow-unverified-commit` merely to silence a conflict.
- **`MemoryRegion::BlockAllocator::alloc failed`:** reduce context/batch values, close other GPU users, or verify that unified memory remains enabled.
- **Repeated or unrelated output:** first restore the default selective graph setting. A fast token rate does not make corrupted output valid.
- **Identity gate failure:** stop. The runtime or map path is not neutral, so semantic and compact results would be untrustworthy.
- **Semantic gate failure:** improve representative calibration data or retain more experts. Do not describe a forced result as validated.
- **Many “graph rejected” lines:** expected only with `--graph-debug`; it records the selective workaround doing its job.
- **Vulkan failure:** Vulkan is present as an experimental option in the script, but it was not the successful path on the tested APU.

## Reproducibility artifacts

The final work directory contains:

- `REPORT.md` and `report.json`: human and machine-readable outcomes.
- `MANIFEST.json`: commit, settings, corpus hashes, patch hashes, output hashes, and final PPL.
- `state.json`: resumable stage state.
- `maps/fold-plan.json`: selected experts, assignments, distortion, and per-domain remapped mass.
- `maps/*.map`: runtime maps.
- `logs/`: complete command logs.
- `DEMO.sh`: exact interactive command and environment.
- The compact GGUF shards at the requested output location.

For a publishable result, archive `MANIFEST.json`, `REPORT.md`, `fold-plan.json`, the corpus identities/hashes, hardware and ROCm versions, and standard downstream evaluations. A coherent chat transcript alone is a demonstration, not a quality benchmark.

## Research basis and credit

The central idea—retain pretrained experts as prototypes, keep the router-facing logical slots, and deterministically reassign those slots—is from:

> Yilun Yao, Jiaming Pan, Elsie Dai, Peizhuang Cong, Yaoming Li, and Tong Yang. “ConMoE: Expert-Pool Consolidation via Prototype Reassignment for MoE Compression.” arXiv:2605.29350v1, 2026.

FOLD-Q4 is an adaptation and systems realization. The exact methodological and engineering differences are documented in `PAPER.md`.

DeepSeek-V4-Flash model dimensions are taken from its [official configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json). The ROCm runtime investigation is related to [`llama.cpp` issue #25436](https://github.com/ggml-org/llama.cpp/issues/25436).

## License

The scripts and patches in this repository are released under the MIT License. Model weights, corpora, `llama.cpp`, and cited research retain their own licenses and terms.
