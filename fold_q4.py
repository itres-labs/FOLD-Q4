#!/usr/bin/env python3
"""Reproducible DeepSeek-V4-Flash FOLD-Q4 experiment for llama.cpp.

The pipeline is deliberately resumable.  It patches/builds llama.cpp, measures
the unfolded IQ3 model, collects calibration matrices, builds expert maps,
performs identity and semantic quality gates, raw-copies a compact Q4 GGUF,
benchmarks it, validates the compact artifact, writes a manifest, and creates
ready-to-run demonstration commands.

No model is downloaded automatically: the IQ3 GGUF and every Q4 shard are
large, user-owned inputs.  Scientific corpora are also user-provided; a
separate command can create synthetic corpora for infrastructure tests.  The
actual experiment is driven and resumed by one `run` command.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import glob
import hashlib
import json
import math
import os
import re
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


SCRIPT_VERSION = 2
LLAMA_COMMIT = "e920c523e3b8a0163fe498af5bf90df35ff51d25"
LLAMA_URL = "https://github.com/ggml-org/llama.cpp.git"
SCRIPT_DIR = Path(__file__).resolve().parent
PATCH_FILES = (
    "0001-dsv4-fold-runtime.patch",
    "0002-duplicate-physical-expert-ids.patch",
    "0003-dsv4-selective-graph-workaround.patch",
)
STAGES = [
    "repository", "preflight", "patch", "build", "baseline", "imatrix",
    "maps", "identity_gate", "semantic_gate", "compact", "final_bench",
    "final_validation", "report",
]

np = None
GGUFReader = GGUFWriter = GGUFValueType = gguf_dequantize = None


class PipelineError(RuntimeError):
    pass


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def human_bytes(value: int | float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(value)
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class State:
    def __init__(self, work: Path):
        self.path = work / "state.json"
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"version": SCRIPT_VERSION, "created": now(), "stages": {}, "results": {}}

    def save(self) -> None:
        self.data["updated"] = now()
        atomic_json(self.path, self.data)

    def start(self, name: str) -> None:
        self.data["stages"][name] = {"status": "running", "started": now()}
        self.save()

    def done(self, name: str, result: Any = None) -> None:
        entry = self.data["stages"].setdefault(name, {})
        entry.update({"status": "done", "finished": now()})
        if result is not None:
            self.data["results"][name] = result
        self.save()

    def fail(self, name: str, exc: BaseException) -> None:
        entry = self.data["stages"].setdefault(name, {})
        entry.update({"status": "failed", "finished": now(), "error": str(exc)})
        self.save()

    def is_done(self, name: str) -> bool:
        return self.data.get("stages", {}).get(name, {}).get("status") == "done"

    def restart_from(self, name: str) -> None:
        if name not in STAGES:
            raise PipelineError(f"unknown stage {name!r}; choose one of {', '.join(STAGES)}")
        for stage in STAGES[STAGES.index(name):]:
            self.data.get("stages", {}).pop(stage, None)
            self.data.get("results", {}).pop(stage, None)
        self.save()


@dataclass
class Config:
    work_dir: str
    llama_dir: str
    iq3: str
    q4_shards: list[str]
    cal_dir: str
    eval_dir: str
    output: str
    domains: list[str]
    backend: str
    primary_backend: str
    build_jobs: int
    gfx: str | None
    rocwmma: bool
    skip_build: bool
    keep: int
    adaptive: bool
    min_keep: int
    max_keep: int
    layers: int
    experts: int
    pin_per_domain: int
    router_weight: float
    imatrix_ctx: int
    imatrix_chunks: int
    eval_ctx: int
    eval_chunks: int
    bench_tokens: int
    bench_reps: int
    identity_tolerance_pct: float
    identity_overhead_pct: float
    mean_ppl_limit_pct: float
    worst_ppl_limit_pct: float
    final_ppl_limit_pct: float
    split_max_size_gib: float
    target_tps: float
    force_semantic: bool
    allow_unverified_commit: bool
    graph_workaround: bool
    unified_memory: bool
    disable_dsv4_graphs: bool
    graph_debug: bool
    demo_ctx: int
    demo_batch: int
    demo_ubatch: int
    demo_tokens: int
    smoke_ctx: int
    demo_prompt: str
    spec_type: str
    hash_inputs: bool

    @property
    def work(self) -> Path:
        return Path(self.work_dir)

    @property
    def llama(self) -> Path:
        return Path(self.llama_dir)


def config_fingerprint(config: Config) -> str:
    values = asdict(config)
    for key in ("build_jobs", "force_semantic"):
        values.pop(key, None)
    input_paths = [config.iq3, *config.q4_shards]
    input_paths += [str(Path(config.cal_dir) / f"{domain}.txt") for domain in config.domains]
    input_paths += [str(Path(config.eval_dir) / f"{domain}.txt") for domain in config.domains]
    stats = {}
    for name in input_paths:
        path = Path(name)
        if path.is_file():
            info = path.stat()
            stats[str(path)] = [info.st_size, info.st_mtime_ns]
        else:
            stats[str(path)] = None
    values["input_stats"] = stats
    values["implementation"] = {
        "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "patches": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in selected_patch_paths(config)
        },
        "llama_head": (
            git_output(config.llama, "rev-parse", "HEAD")
            if (config.llama / ".git").exists() else LLAMA_COMMIT
        ),
    }
    blob = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


class Runner:
    def __init__(self, config: Config, state: State):
        self.c = config
        self.s = state
        self.logs = config.work / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)

    def command(
        self,
        stage: str,
        argv: list[str | Path],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        input_text: str | None = None,
        capture: bool = False,
    ) -> str:
        args = [str(v) for v in argv]
        log_path = self.logs / f"{stage}.log"
        merged = os.environ.copy()
        if env:
            merged.update(env)
        print(f"\n[{stage}] $ {shlex.join(args)}", flush=True)
        mode = "a" if log_path.exists() else "w"
        with log_path.open(mode, encoding="utf-8") as log:
            log.write(f"\n[{now()}] $ {shlex.join(args)}\n")
            proc = subprocess.Popen(
                args,
                cwd=cwd,
                env=merged,
                stdin=subprocess.PIPE if input_text is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            if input_text is not None:
                assert proc.stdin is not None
                proc.stdin.write(input_text)
                proc.stdin.close()
            chunks: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                chunks.append(line)
                if not capture:
                    print(line, end="", flush=True)
            code = proc.wait()
        output = "".join(chunks)
        if code:
            tail = "".join(chunks[-30:])
            raise PipelineError(f"command failed ({code}); see {log_path}\n{tail}")
        return output

    def stage(self, name: str, fn: Callable[[], Any]) -> Any:
        if self.s.is_done(name):
            print(f"[{name}] already done; resume skips it")
            return self.s.data.get("results", {}).get(name)
        self.s.start(name)
        started = time.monotonic()
        try:
            result = fn()
            if isinstance(result, dict):
                result.setdefault("elapsed_seconds", round(time.monotonic() - started, 3))
            self.s.done(name, result)
            if name == "report" and isinstance(result, dict) and result.get("json"):
                atomic_json(Path(result["json"]), {
                    "verdict": result.get("verdict"), "config": asdict(self.c), "state": self.s.data,
                })
            return result
        except BaseException as exc:
            self.s.fail(name, exc)
            raise


def patch_paths(include_graph_workaround: bool = True) -> list[Path]:
    names = list(PATCH_FILES[:2])
    if include_graph_workaround:
        names.append(PATCH_FILES[2])
    paths = [SCRIPT_DIR / "patches" / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise PipelineError("required patch file(s) missing: " + ", ".join(missing))
    return paths


def selected_patch_paths(config: Config) -> list[Path]:
    return patch_paths(config.graph_workaround)


def require_program(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise PipelineError(f"required program not found in PATH: {name}")
    return found


def git_output(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def tracked_diff_sha256(repo: Path) -> str:
    payload = subprocess.check_output(["git", "-C", str(repo), "diff", "--binary", "HEAD"])
    return hashlib.sha256(payload).hexdigest()


def stage_repository(r: Runner) -> dict[str, Any]:
    c = r.c
    require_program("git")
    cloned = False
    if not c.llama.exists():
        c.llama.parent.mkdir(parents=True, exist_ok=True)
        r.command("repository", ["git", "clone", "--filter=blob:none", "--no-checkout", LLAMA_URL, c.llama])
        r.command("repository", ["git", "-C", c.llama, "checkout", "--detach", LLAMA_COMMIT])
        cloned = True
    if not (c.llama / ".git").exists():
        raise PipelineError(f"{c.llama} exists but is not a git checkout")
    head = git_output(c.llama, "rev-parse", "HEAD")
    ancestor = subprocess.run(
        ["git", "-C", str(c.llama), "merge-base", "--is-ancestor", LLAMA_COMMIT, head],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ).returncode == 0
    if head != LLAMA_COMMIT and not ancestor and not c.allow_unverified_commit:
        raise PipelineError(
            f"existing llama.cpp is at {head[:12]} and does not descend from tested commit "
            f"{LLAMA_COMMIT[:12]}. Use a compatible fork or pass --allow-unverified-commit "
            "only if you are prepared to review patch conflicts and results manually."
        )
    return {
        "path": str(c.llama), "commit": head, "tested_base": LLAMA_COMMIT,
        "tested_base_is_ancestor": ancestor, "cloned": cloned,
    }


def stage_patch(r: Runner) -> dict[str, Any]:
    applied: list[dict[str, str]] = []
    for path in selected_patch_paths(r.c):
        payload = path.read_text(encoding="utf-8")
        check = subprocess.run(
            ["git", "-C", str(r.c.llama), "apply", "--check", "-"],
            input=payload, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if check.returncode == 0:
            r.command("patch", ["git", "-C", r.c.llama, "apply", "-"], input_text=payload)
            status = "applied"
        else:
            reverse = subprocess.run(
                ["git", "-C", str(r.c.llama), "apply", "--reverse", "--check", "-"],
                input=payload, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if reverse.returncode != 0:
                raise PipelineError(
                    f"{path.name} is neither applicable nor already applied. The fork differs "
                    "from the tested tree or contains overlapping edits.\n" + check.stdout
                )
            status = "already-applied"
        applied.append({
            "file": str(path), "status": status,
            "sha256": hashlib.sha256(payload.encode()).hexdigest(),
        })
    return {"patches": applied, "tracked_diff_sha256": tracked_diff_sha256(r.c.llama)}


def detect_gfx() -> str:
    rocminfo = require_program("rocminfo")
    output = subprocess.check_output([rocminfo], text=True, errors="replace")
    names = re.findall(r"\bgfx[0-9a-f]+\b", output, flags=re.I)
    usable = [n.lower() for n in names if n.lower() not in {"gfx000"}]
    if not usable:
        raise PipelineError("rocminfo did not report a usable gfx target; pass --gfx explicitly")
    return usable[0]


def build_one(r: Runner, backend: str) -> dict[str, Any]:
    c = r.c
    build = c.work / f"build-{backend}"
    cmake = require_program("cmake")
    configure = [cmake, "-S", c.llama, "-B", build, "-DCMAKE_BUILD_TYPE=Release"]
    env: dict[str, str] = {}
    if backend == "hip":
        require_program("hipconfig")
        gfx = c.gfx or detect_gfx()
        hip_root = subprocess.check_output(["hipconfig", "-R"], text=True).strip()
        llvm_root = subprocess.check_output(["hipconfig", "-l"], text=True).strip()
        env.update({"HIP_PATH": hip_root, "HIPCXX": str(Path(llvm_root) / "clang")})
        configure += ["-DGGML_HIP=ON", f"-DGPU_TARGETS={gfx}"]
        if c.rocwmma:
            configure.append("-DGGML_HIP_ROCWMMA_FATTN=ON")
    elif backend == "vulkan":
        configure.append("-DGGML_VULKAN=ON")
    else:
        raise PipelineError(f"unsupported backend {backend}")
    r.command("build", configure, env=env)
    r.command("build", [cmake, "--build", build, "--config", "Release", "-j", c.build_jobs], env=env)
    binaries = {}
    for name in ("llama-bench", "llama-cli", "llama-imatrix", "llama-perplexity", "llama-server"):
        candidates = [build / "bin" / name, build / "bin" / "Release" / name]
        path = next((p for p in candidates if p.is_file()), None)
        if not path:
            raise PipelineError(f"build completed but {name} was not found under {build / 'bin'}")
        binaries[name] = str(path)
    return {"backend": backend, "build_dir": str(build), "binaries": binaries, "gfx": c.gfx or (detect_gfx() if backend == "hip" else None)}


def stage_build(r: Runner) -> dict[str, Any]:
    if r.c.skip_build:
        builds = {}
        for backend in requested_backends(r.c):
            build = r.c.work / f"build-{backend}" / "bin"
            binaries = {name: str(build / name) for name in ("llama-bench", "llama-cli", "llama-imatrix", "llama-perplexity", "llama-server")}
            missing = [p for p in binaries.values() if not Path(p).is_file()]
            if missing:
                raise PipelineError("--skip-build was used but binaries are missing: " + ", ".join(missing))
            builds[backend] = {"backend": backend, "build_dir": str(build.parent), "binaries": binaries}
        return {"builds": builds, "skipped": True}
    return {"builds": {backend: build_one(r, backend) for backend in requested_backends(r.c)}}


def requested_backends(c: Config) -> list[str]:
    return ["hip", "vulkan"] if c.backend == "both" else [c.backend]


def binaries(r: Runner, backend: str | None = None) -> dict[str, str]:
    backend = backend or r.c.primary_backend
    try:
        return r.s.data["results"]["build"]["builds"][backend]["binaries"]
    except KeyError as exc:
        raise PipelineError(f"no completed build for backend {backend}") from exc


def backend_env(config: Config, backend: str, fold_map: Path | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    if backend == "hip":
        if config.unified_memory:
            env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"
        if config.disable_dsv4_graphs:
            env["GGML_CUDA_GRAPH_DISABLE_DSV4"] = "1"
        if config.graph_debug:
            env["GGML_CUDA_GRAPH_DEBUG"] = "1"
    if fold_map is not None:
        env["LLAMA_DSV4_FOLD_MAP"] = str(fold_map)
    return env


def load_python_deps(llama: Path) -> None:
    global np, GGUFReader, GGUFWriter, GGUFValueType, gguf_dequantize
    if np is not None:
        return
    sys.path.insert(0, str(llama / "gguf-py"))
    try:
        import numpy as _np
        from gguf import GGUFReader as _Reader, GGUFWriter as _Writer, GGUFValueType as _ValueType
        from gguf.quants import dequantize as _dequantize
    except ImportError as exc:
        raise PipelineError(
            "Python dependency missing. Install NumPy in this interpreter (python3 -m pip install numpy); "
            "the gguf module is loaded directly from llama.cpp/gguf-py."
        ) from exc
    np, GGUFReader, GGUFWriter, GGUFValueType, gguf_dequantize = _np, _Reader, _Writer, _ValueType, _dequantize


def resolve_corpus(directory: str, domain: str) -> Path:
    path = Path(directory) / f"{domain}.txt"
    if not path.is_file() or path.stat().st_size == 0:
        raise PipelineError(f"missing or empty corpus: {path}")
    return path


def stage_preflight(r: Runner) -> dict[str, Any]:
    c = r.c
    load_python_deps(c.llama)
    iq3 = Path(c.iq3)
    if not iq3.is_file():
        raise PipelineError(f"IQ3 model not found: {iq3}")
    if not c.q4_shards:
        raise PipelineError("the quoted --q4-glob matched no files")
    missing = [p for p in c.q4_shards if not Path(p).is_file()]
    if missing:
        raise PipelineError("missing Q4 shard(s): " + ", ".join(missing))
    for domain in c.domains:
        calibration = resolve_corpus(c.cal_dir, domain)
        evaluation = resolve_corpus(c.eval_dir, domain)
        if calibration.resolve() == evaluation.resolve():
            raise PipelineError(f"calibration and evaluation must be different files for {domain}: {calibration}")
    if not (0 < c.min_keep <= c.keep <= c.max_keep <= c.experts):
        raise PipelineError("expert budget must satisfy 0 < min-keep <= keep <= max-keep <= experts")
    if not 0.0 <= c.router_weight <= 1.0:
        raise PipelineError("--router-weight must be between 0 and 1")
    if not 0 <= c.pin_per_domain <= c.keep:
        raise PipelineError("--pin-per-domain must be between 0 and --keep")
    if min(c.identity_tolerance_pct, c.identity_overhead_pct, c.mean_ppl_limit_pct,
           c.worst_ppl_limit_pct, c.final_ppl_limit_pct) < 0:
        raise PipelineError("quality-gate percentage limits cannot be negative")
    if min(c.imatrix_ctx, c.imatrix_chunks, c.eval_ctx, c.eval_chunks, c.bench_tokens, c.bench_reps) <= 0:
        raise PipelineError("context, chunk, token, and repetition values must be positive")
    if min(c.demo_ctx, c.demo_batch, c.demo_ubatch, c.demo_tokens, c.smoke_ctx) <= 0:
        raise PipelineError("demo context, batch, ubatch, and token values must be positive")
    if not c.demo_ubatch <= c.demo_batch <= c.demo_ctx:
        raise PipelineError("demo sizes must satisfy --demo-ubatch <= --demo-batch <= --demo-ctx")

    iq3_reader = GGUFReader(iq3)
    iq3_arch = iq3_reader.get_field("general.architecture")
    if iq3_arch is None or iq3_arch.contents() != "deepseek4":
        raise PipelineError(f"IQ3 input is not a deepseek4 GGUF: {iq3}")
    q4_readers = [GGUFReader(Path(path)) for path in c.q4_shards]
    q4_readers.sort(key=shard_no)
    first = q4_readers[0]
    q4_arch = first.get_field("general.architecture")
    if q4_arch is None or q4_arch.contents() != "deepseek4":
        raise PipelineError(f"Q4 input is not a deepseek4 GGUF: {c.q4_shards[0]}")
    split_count_field = first.get_field("split.count")
    split_count = int(split_count_field.contents()) if split_count_field is not None else 1
    split_numbers = [shard_no(reader) for reader in q4_readers]
    if len(q4_readers) != split_count or sorted(split_numbers) != list(range(split_count)):
        raise PipelineError(
            f"Q4 shard set is incomplete: expected split numbers 0..{split_count - 1}, got {sorted(split_numbers)}"
        )
    layer_field = first.get_field("deepseek4.block_count")
    expert_field = first.get_field("deepseek4.expert_count")
    model_layers = int(layer_field.contents()) if layer_field is not None else None
    model_experts = int(expert_field.contents()) if expert_field is not None else None
    if model_layers is not None and model_layers != c.layers:
        raise PipelineError(f"model has {model_layers} layers but --layers is {c.layers}")
    if model_experts is not None and model_experts != c.experts:
        raise PipelineError(f"model has {model_experts} experts but --experts is {c.experts}")
    sample_expert = next(
        (tensor for reader in q4_readers for tensor in reader.tensors if EXPERT_RE.match(tensor.name)), None
    )
    if sample_expert is None or sample_expert.data.shape[0] != c.experts:
        shape = None if sample_expert is None else sample_expert.data.shape
        raise PipelineError(f"Q4 routed-expert layout is unsupported; expected outer axis {c.experts}, got {shape}")
    output = Path(c.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    input_resolved = {Path(p).resolve() for p in c.q4_shards}
    if output.resolve() in input_resolved:
        raise PipelineError("output path collides with an input Q4 shard")
    q4_bytes = sum(Path(p).stat().st_size for p in c.q4_shards)
    free = shutil.disk_usage(output.parent).free
    estimated_payload = 0
    for reader in q4_readers:
        for tensor in reader.tensors:
            nbytes = int(tensor.n_bytes)
            if EXPERT_RE.match(tensor.name):
                nbytes = nbytes * c.keep // c.experts
            estimated_payload += nbytes
    required_free = int(estimated_payload * 1.03)
    if free < required_free:
        raise PipelineError(
            f"insufficient free space for compact output: need about {human_bytes(required_free)}, "
            f"have {human_bytes(free)} in {output.parent}"
        )
    return {
        "python": sys.version.split()[0], "numpy": np.__version__, "iq3_bytes": iq3.stat().st_size,
        "q4_input_bytes": q4_bytes, "output_free_bytes": free,
        "estimated_output_payload_bytes": estimated_payload, "required_free_bytes": required_free,
        "architecture": "deepseek4", "model_layers": model_layers, "model_experts": model_experts,
        "q4_split_count": split_count,
        "calibration": {d: str(resolve_corpus(c.cal_dir, d)) for d in c.domains},
        "evaluation": {d: str(resolve_corpus(c.eval_dir, d)) for d in c.domains},
    }


def parse_bench(text: str) -> dict[str, Any]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(line)
            if isinstance(value, dict) and "avg_ts" in value:
                rows.append(value)
    generation = [row for row in rows if int(row.get("n_gen", 0)) > 0 and int(row.get("n_prompt", 0)) == 0]
    if not generation:
        raise PipelineError("llama-bench produced no parseable token-generation JSON row")
    row = generation[-1]
    keep = (
        "build_commit", "cpu_info", "gpu_info", "backends", "model_filename", "model_type",
        "model_size", "model_n_params", "n_gen", "n_gpu_layers", "flash_attn", "use_mmap",
        "avg_ns", "stddev_ns", "avg_ts", "stddev_ts", "samples_ts",
    )
    return {key: row[key] for key in keep if key in row}


def run_bench(r: Runner, model: Path, backend: str, label: str, fold_map: Path | None = None) -> dict[str, Any]:
    exe = binaries(r, backend)["llama-bench"]
    command = [
        exe, "-m", model, "-p", "0", "-n", r.c.bench_tokens, "-r", r.c.bench_reps,
        "-ngl", "999", "-fa", "on", "-mmp", "0", "-o", "jsonl",
    ]
    text = r.command(label, command, env=backend_env(r.c, backend, fold_map), capture=True)
    result = parse_bench(text)
    result.update({"backend": backend, "fold_map": str(fold_map) if fold_map else None})
    print(f"[{label}] {float(result['avg_ts']):.3f} ± {float(result.get('stddev_ts', 0)):.3f} tok/s")
    return result


def stage_baseline(r: Runner) -> dict[str, Any]:
    return {
        "model": r.c.iq3,
        "benchmarks": {
            backend: run_bench(r, Path(r.c.iq3), backend, f"baseline-{backend}")
            for backend in requested_backends(r.c)
        },
    }


def stage_imatrix(r: Runner) -> dict[str, Any]:
    c = r.c
    out_dir = c.work / "imatrix"
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = binaries(r)["llama-imatrix"]
    outputs: dict[str, str] = {}
    for domain in c.domains:
        output = out_dir / f"{domain}.gguf"
        if output.is_file() and output.stat().st_size:
            try:
                read_domain(output, c.layers, c.experts)
                print(f"[imatrix-{domain}] valid existing output reused")
                outputs[domain] = str(output)
                continue
            except Exception:
                output.unlink()
        command = [
            exe, "-m", c.iq3, "-f", resolve_corpus(c.cal_dir, domain), "-o", output,
            "-c", c.imatrix_ctx, "-b", c.imatrix_ctx, "--chunks", c.imatrix_chunks,
            "--no-ppl", "-ngl", "all", "-fa", "on", "--no-mmap",
        ]
        r.command(f"imatrix-{domain}", command, env=backend_env(c, c.primary_backend))
        if not output.is_file() or output.stat().st_size == 0:
            raise PipelineError(f"llama-imatrix did not create {output}")
        outputs[domain] = str(output)
    return {"files": outputs}


DOWN_SUM_RE = re.compile(r"^blk\.(\d+)\.ffn_down_exps(?:\.weight)?\.in_sum2$")
GATE_RE = re.compile(r"^blk\.(\d+)\.ffn_gate_inp(?:\.weight)?$")


def orient_experts(a: Any, n_expert: int, name: str) -> Any:
    a = np.asarray(a, dtype=np.float32)
    a = np.squeeze(a)
    if a.ndim == 1:
        if a.size == n_expert:
            return a.reshape(n_expert, 1)
        raise PipelineError(f"{name}: cannot find expert axis in shape {a.shape}")
    axes = [i for i, size in enumerate(a.shape) if size == n_expert]
    if not axes:
        raise PipelineError(f"{name}: cannot find {n_expert}-expert axis in shape {a.shape}")
    a = np.moveaxis(a, axes[0], 0)
    return a.reshape(n_expert, -1)


def read_domain(path: Path, n_layer: int, n_expert: int) -> tuple[list[Any], Any]:
    reader = GGUFReader(path)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    signatures: list[Any | None] = [None] * n_layer
    counts = np.zeros((n_layer, n_expert), dtype=np.float64)
    for name, tensor in tensors.items():
        match = DOWN_SUM_RE.match(name)
        if not match:
            continue
        layer = int(match.group(1))
        if not 0 <= layer < n_layer:
            continue
        count_name = name.removesuffix(".in_sum2") + ".counts"
        if count_name not in tensors:
            raise PipelineError(f"{path}: missing {count_name}")
        sums = orient_experts(tensor.data, n_expert, name)
        cnt = orient_experts(tensors[count_name].data, n_expert, count_name)[:, 0].astype(np.float64)
        mean_sq = sums.astype(np.float64) / np.maximum(cnt[:, None], 1.0)
        signatures[layer] = np.log1p(np.maximum(mean_sq, 0.0)).astype(np.float32)
        counts[layer] = cnt
    missing = [index for index, signature in enumerate(signatures) if signature is None]
    if missing:
        raise PipelineError(f"{path}: no down-expert imatrix entries for layers {missing}")
    return [value for value in signatures if value is not None], counts


def read_router(shards: list[Path], n_layer: int, n_expert: int) -> list[Any]:
    routers: list[Any | None] = [None] * n_layer
    for path in shards:
        reader = GGUFReader(path)
        for tensor in reader.tensors:
            match = GATE_RE.match(tensor.name)
            if not match:
                continue
            layer = int(match.group(1))
            values = gguf_dequantize(tensor.data, tensor.tensor_type)
            routers[layer] = orient_experts(values, n_expert, tensor.name)
    missing = [index for index, value in enumerate(routers) if value is None]
    if missing:
        raise PipelineError(f"Q4 shards contain no router tensor for layers {missing}")
    return [value for value in routers if value is not None]


def cosine_distance(parts: list[Any]) -> Any:
    normalized = []
    for values in parts:
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        normalized.append(values / np.maximum(norm, 1e-12))
    values = np.concatenate(normalized, axis=1) / np.sqrt(len(normalized))
    similarity = np.clip(values @ values.T, -1.0, 1.0)
    distance = np.maximum(0.0, 1.0 - similarity)
    np.fill_diagonal(distance, 0.0)
    return distance


def medoid_sequence(distance: Any, utility: Any, keep: int, pinned: set[int]) -> tuple[list[int], Any]:
    n = distance.shape[0]
    selected = sorted(pinned)
    if len(selected) > keep:
        raise PipelineError(f"{len(selected)} pinned experts exceed keep={keep}")
    chosen = np.zeros(n, dtype=bool)
    chosen[selected] = True
    best = np.min(distance[:, selected], axis=1) if selected else np.full(n, np.inf, dtype=np.float64)
    objective = np.full(keep + 1, np.inf, dtype=np.float64)
    if selected:
        objective[len(selected)] = float(np.dot(best, utility))
    while len(selected) < keep:
        objectives = (np.minimum(best[:, None], distance) * utility[:, None]).sum(axis=0)
        objectives[chosen] = np.inf
        candidate = int(np.argmin(objectives))
        selected.append(candidate)
        chosen[candidate] = True
        best = np.minimum(best, distance[:, candidate])
        objective[len(selected)] = float(np.dot(best, utility))
    return selected, objective


def write_runtime_map(path: Path, maps: Any, n_tensor: int | Any) -> None:
    with path.open("w", encoding="ascii") as stream:
        if np.isscalar(n_tensor):
            stream.write(f"DSV4_FOLD_V1 {maps.shape[0]} {maps.shape[1]} {int(n_tensor)}\n")
        else:
            counts = np.asarray(n_tensor, dtype=np.int32)
            if counts.shape != (maps.shape[0],):
                raise PipelineError("per-layer tensor counts have the wrong shape")
            stream.write(f"DSV4_FOLD_V2 {maps.shape[0]} {maps.shape[1]}\n")
            stream.write(" ".join(str(int(value)) for value in counts) + "\n")
        for row in maps:
            stream.write(" ".join(str(int(value)) for value in row) + "\n")


def build_maps(r: Runner) -> dict[str, Any]:
    c = r.c
    load_python_deps(c.llama)
    imatrix_files = r.s.data["results"]["imatrix"]["files"]
    all_signatures, all_counts = [], []
    for domain in c.domains:
        signatures, counts = read_domain(Path(imatrix_files[domain]), c.layers, c.experts)
        all_signatures.append(signatures)
        all_counts.append(counts)
    count_cube = np.stack(all_counts, axis=0)
    routers = read_router([Path(value) for value in c.q4_shards], c.layers, c.experts)
    layer_work = []
    for layer in range(c.layers):
        domain_freq = count_cube[:, layer, :] / np.maximum(count_cube[:, layer, :].sum(axis=1, keepdims=True), 1.0)
        utility = 0.5 * domain_freq.mean(axis=0) + 0.5 * domain_freq.max(axis=0)
        utility /= max(float(utility.sum()), 1e-12)
        pinned: set[int] = set()
        if c.pin_per_domain:
            for domain_index in range(len(c.domains)):
                top = np.argsort(domain_freq[domain_index])[-c.pin_per_domain:]
                pinned.update(int(value) for value in top)
        distance = cosine_distance([all_signatures[index][layer] for index in range(len(c.domains))])
        router_distance = cosine_distance([routers[layer]])
        distance = (1.0 - c.router_weight) * distance + c.router_weight * router_distance
        sequence, objectives = medoid_sequence(distance, utility, c.max_keep if c.adaptive else c.keep, pinned)
        layer_work.append((domain_freq, utility, distance, sequence, objectives))

    keep_by_layer = np.full(c.layers, c.keep, dtype=np.int32)
    if c.adaptive:
        keep_by_layer.fill(c.min_keep)
        remaining = c.keep * c.layers - int(keep_by_layer.sum())
        while remaining:
            gains = np.full(c.layers, -np.inf, dtype=np.float64)
            for layer, work in enumerate(layer_work):
                k = int(keep_by_layer[layer])
                if k < c.max_keep:
                    gains[layer] = work[4][k] - work[4][k + 1]
            best_layer = int(np.argmax(gains))
            if not np.isfinite(gains[best_layer]):
                raise PipelineError("adaptive expert budget cannot be allocated within requested bounds")
            keep_by_layer[best_layer] += 1
            remaining -= 1

    semantic_maps = np.empty((c.layers, c.experts), dtype=np.int32)
    compact_maps = np.empty_like(semantic_maps)
    layers_json = []
    for layer, work in enumerate(layer_work):
        domain_freq, utility, distance, sequence, _ = work
        n_keep = int(keep_by_layer[layer])
        kept = sorted(sequence[:n_keep])
        nearest_slot = np.argmin(distance[:, kept], axis=1)
        representative = np.asarray(kept, dtype=np.int32)[nearest_slot]
        representative[kept] = np.asarray(kept, dtype=np.int32)
        semantic_maps[layer] = representative
        compact_maps[layer] = nearest_slot.astype(np.int32)
        compact_maps[layer, kept] = np.arange(len(kept), dtype=np.int32)
        remapped = np.ones(c.experts, dtype=bool)
        remapped[kept] = False
        cluster_sizes = np.bincount(nearest_slot, minlength=len(kept))
        layers_json.append({
            "layer": layer, "n_keep": n_keep, "kept": kept,
            "logical_to_representative": representative.tolist(),
            "logical_to_compact_slot": compact_maps[layer].tolist(),
            "weighted_distortion": float(np.dot(utility, distance[np.arange(c.experts), representative])),
            "remapped_mass_by_domain": dict(zip(c.domains, domain_freq[:, remapped].sum(axis=1).tolist())),
            "max_cluster_size": int(cluster_sizes.max()),
            "min_observations": int(count_cube[:, layer, :].sum(axis=0).min()),
        })

    out_dir = c.work / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"fold-{name}.{('json' if name == 'plan' else 'map')}" for name in ("plan", "identity", "semantic", "compact")}
    plan = {
        "version": 1,
        "method": "greedy weighted medoids over down-activation RMS signatures and router vectors",
        "router_weight": c.router_weight, "domains": c.domains, "n_layer": c.layers,
        "n_logical": c.experts, "n_keep": c.keep, "adaptive": c.adaptive,
        "n_keep_total": int(keep_by_layer.sum()), "n_keep_by_layer": keep_by_layer.tolist(),
        "layers": layers_json,
    }
    paths["plan"].write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    identity = np.tile(np.arange(c.experts, dtype=np.int32), (c.layers, 1))
    write_runtime_map(paths["identity"], identity, c.experts)
    write_runtime_map(paths["semantic"], semantic_maps, c.experts)
    write_runtime_map(paths["compact"], compact_maps, keep_by_layer if c.adaptive else c.keep)
    return {
        "paths": {key: str(value) for key, value in paths.items()},
        "keep_total": int(keep_by_layer.sum()), "keep_min": int(keep_by_layer.min()),
        "keep_max": int(keep_by_layer.max()), "mean_weighted_distortion": float(np.mean([v["weighted_distortion"] for v in layers_json])),
    }


def stage_maps(r: Runner) -> dict[str, Any]:
    return build_maps(r)


PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.eE+\-]+)")


def run_ppl(r: Runner, model: Path, corpus: Path, label: str, fold_map: Path | None = None) -> float:
    c = r.c
    exe = binaries(r)["llama-perplexity"]
    command = [
        exe, "-m", model, "-f", corpus, "-c", c.eval_ctx, "-b", c.eval_ctx,
        "--chunks", c.eval_chunks, "-ngl", "all", "-fa", "on", "--no-mmap",
    ]
    text = r.command(label, command, env=backend_env(c, c.primary_backend, fold_map), capture=True)
    matches = PPL_RE.findall(text)
    if not matches:
        raise PipelineError(f"could not parse final PPL from {r.logs / (label + '.log')}")
    value = float(matches[-1])
    print(f"[{label}] PPL {value:.6f}")
    return value


def stage_identity_gate(r: Runner) -> dict[str, Any]:
    c = r.c
    identity = Path(r.s.data["results"]["maps"]["paths"]["identity"])
    base_ppl: dict[str, float] = {}
    for domain in c.domains:
        base_ppl[domain] = run_ppl(
            r, Path(c.iq3), resolve_corpus(c.eval_dir, domain), f"ppl-base-{domain}"
        )
    identity_domain = c.domains[0]
    identity_ppl = run_ppl(
        r, Path(c.iq3), resolve_corpus(c.eval_dir, identity_domain),
        f"ppl-identity-{identity_domain}", identity,
    )
    ppl_delta = 100.0 * (identity_ppl / base_ppl[identity_domain] - 1.0)
    identity_bench = run_bench(r, Path(c.iq3), c.primary_backend, "bench-identity", identity)
    baseline = r.s.data["results"]["baseline"]["benchmarks"][c.primary_backend]
    speed_delta = 100.0 * (float(identity_bench["avg_ts"]) / float(baseline["avg_ts"]) - 1.0)
    passed = abs(ppl_delta) <= c.identity_tolerance_pct and speed_delta >= -c.identity_overhead_pct
    result = {
        "passed": passed, "domain": identity_domain, "base_ppl": base_ppl,
        "identity_ppl": identity_ppl, "ppl_delta_pct": ppl_delta,
        "identity_benchmark": identity_bench, "speed_delta_pct": speed_delta,
        "limits": {"ppl_abs_pct": c.identity_tolerance_pct, "max_slowdown_pct": c.identity_overhead_pct},
    }
    return result


def stage_semantic_gate(r: Runner) -> dict[str, Any]:
    c = r.c
    semantic = Path(r.s.data["results"]["maps"]["paths"]["semantic"])
    base = r.s.data["results"]["identity_gate"]["base_ppl"]
    folded: dict[str, float] = {}
    deltas: dict[str, float] = {}
    weights: dict[str, int] = {}
    for domain in c.domains:
        corpus = resolve_corpus(c.eval_dir, domain)
        folded[domain] = run_ppl(r, Path(c.iq3), corpus, f"ppl-semantic-{domain}", semantic)
        deltas[domain] = 100.0 * (folded[domain] / float(base[domain]) - 1.0)
        weights[domain] = corpus.stat().st_size
    total_weight = sum(weights.values())
    mean_delta = sum(deltas[d] * weights[d] for d in c.domains) / max(total_weight, 1)
    worst_domain = max(c.domains, key=lambda d: deltas[d])
    worst_delta = deltas[worst_domain]
    passed = mean_delta <= c.mean_ppl_limit_pct and worst_delta <= c.worst_ppl_limit_pct
    return {
        "passed": passed, "base_ppl": base, "folded_ppl": folded, "delta_pct": deltas,
        "weighted_mean_delta_pct": mean_delta, "worst_delta_pct": worst_delta,
        "worst_domain": worst_domain, "weights_bytes": weights,
        "limits": {"weighted_mean_pct": c.mean_ppl_limit_pct, "worst_domain_pct": c.worst_ppl_limit_pct},
        "forced": bool(not passed and c.force_semantic),
    }


EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps(?:\.weight)?$")
SKIP_METADATA = {"general.architecture", "split.no", "split.count", "split.tensors.count"}


@dataclass
class TensorSource:
    reader: Any
    tensor: Any


def field_value(field: Any) -> Any:
    return field.contents()


def shard_no(reader: Any) -> int:
    field = reader.get_field("split.no")
    return int(field.contents()) if field is not None else 0


def compact_model(r: Runner) -> dict[str, Any]:
    c = r.c
    load_python_deps(c.llama)
    plan_path = Path(r.s.data["results"]["maps"]["paths"]["plan"])
    plan_bytes = plan_path.read_bytes()
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()
    plan = json.loads(plan_bytes)
    n_layer = int(plan["n_layer"])
    n_logical = int(plan["n_logical"])
    kept_by_layer: list[list[int] | None] = [None] * n_layer
    for layer_info in plan["layers"]:
        layer = int(layer_info["layer"])
        kept = [int(value) for value in layer_info["kept"]]
        if not kept or len(set(kept)) != len(kept) or min(kept) < 0 or max(kept) >= n_logical:
            raise PipelineError(f"layer {layer}: invalid kept-expert list")
        kept_by_layer[layer] = kept
    if any(value is None for value in kept_by_layer):
        raise PipelineError("fold plan does not cover every layer")
    kept_lists = [value for value in kept_by_layer if value is not None]
    keep_by_layer = np.asarray([len(value) for value in kept_lists], dtype=np.int32)

    readers = [GGUFReader(Path(path)) for path in c.q4_shards]
    readers.sort(key=shard_no)
    first = readers[0]
    architecture = first.get_field("general.architecture").contents()
    if architecture != "deepseek4":
        raise PipelineError(f"expected deepseek4 GGUF, got {architecture!r}")
    sources: list[TensorSource] = []
    names: set[str] = set()
    for reader in readers:
        for tensor in reader.tensors:
            if tensor.name in names:
                raise PipelineError(f"duplicate tensor across Q4 shards: {tensor.name}")
            names.add(tensor.name)
            sources.append(TensorSource(reader, tensor))
    expected_total = first.get_field("split.tensors.count")
    if expected_total is not None and len(sources) != int(expected_total.contents()):
        raise PipelineError(
            f"found {len(sources)} tensors, expected {expected_total.contents()}; the Q4 shard glob is incomplete"
        )

    expert_seen = {layer: 0 for layer in range(n_layer)}
    estimated_bytes = 0
    for source in sources:
        tensor = source.tensor
        match = EXPERT_RE.match(tensor.name)
        if match:
            layer = int(match.group(1))
            if not 0 <= layer < n_layer:
                raise PipelineError(f"expert tensor has out-of-range layer: {tensor.name}")
            expert_seen[layer] += 1
            if tensor.data.shape[0] != n_logical:
                raise PipelineError(
                    f"{tensor.name}: expected outer expert axis of {n_logical}, got {tensor.data.shape}"
                )
            estimated_bytes += int(tensor.n_bytes) * int(keep_by_layer[layer]) // n_logical
        else:
            estimated_bytes += int(tensor.n_bytes)
    bad = {layer: count for layer, count in expert_seen.items() if count != 3}
    if bad:
        raise PipelineError(f"expected three routed-expert tensors per layer, got {bad}")

    output = Path(c.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free
    if free < int(estimated_bytes * 1.03):
        raise PipelineError(
            f"compact output needs about {human_bytes(estimated_bytes * 1.03)}; only {human_bytes(free)} is free"
        )
    temp_output = output.with_name(f".{output.stem}.partial{output.suffix}")
    writer = GGUFWriter(
        temp_output, architecture, endianess=first.endianess,
        split_max_size=int(c.split_max_size_gib * 2**30),
    )
    for key, field in first.fields.items():
        if key.startswith("GGUF.") or key in SKIP_METADATA:
            continue
        value = field_value(field)
        if key == "general.alignment":
            writer.add_custom_alignment(int(value))
            continue
        primary = field.types[0]
        subtype = field.types[-1] if primary == GGUFValueType.ARRAY else None
        writer.add_key_value(key, value, primary, subtype)
    writer.add_uint32("deepseek4.fold.logical_expert_count", n_logical)
    writer.add_uint32("deepseek4.fold.tensor_expert_count_total", int(keep_by_layer.sum()))
    writer.add_array("deepseek4.fold.tensor_expert_count_by_layer", keep_by_layer.tolist())
    writer.add_string("deepseek4.fold.plan_sha256", plan_sha)

    for source in sources:
        tensor = source.tensor
        match = EXPERT_RE.match(tensor.name)
        shape = list(tensor.data.shape)
        nbytes = int(tensor.n_bytes)
        if match:
            layer = int(match.group(1))
            shape[0] = int(keep_by_layer[layer])
            nbytes = nbytes * int(keep_by_layer[layer]) // n_logical
        writer.add_tensor_info(tensor.name, shape, tensor.data.dtype, nbytes, raw_dtype=tensor.tensor_type)

    temp_shards = [Path(path) for path in writer.format_shard_names(temp_output)]
    final_shards = [Path(path) for path in writer.format_shard_names(output)]
    input_paths = {Path(path).resolve() for path in c.q4_shards}
    collisions = [path for path in final_shards if path.resolve() in input_paths]
    if collisions:
        raise PipelineError(f"output would overwrite input shard(s): {collisions}")
    existing = [path for path in final_shards if path.exists()]
    recoverable = []
    if any(path.exists() for path in final_shards + temp_shards):
        for final, temporary in zip(final_shards, temp_shards):
            recoverable.append(final if final.exists() else temporary)
        complete_set = all(path.exists() for path in recoverable)
        complete_size = complete_set and sum(path.stat().st_size for path in recoverable) >= estimated_bytes
        matching = complete_size
        if matching:
            try:
                for path in recoverable:
                    check = GGUFReader(path)
                    field = check.get_field("deepseek4.fold.plan_sha256")
                    if field is None or field.contents() != plan_sha:
                        matching = False
                        break
            except Exception:
                matching = False
        if matching:
            writer.close()
            for temporary, final in zip(temp_shards, final_shards):
                if not final.exists():
                    os.replace(temporary, final)
            total_bytes = sum(path.stat().st_size for path in final_shards)
            print("[compact] recovered a fully written output after an interrupted state update")
            return {
                "shards": [str(path) for path in final_shards], "first_shard": str(final_shards[0]),
                "estimated_payload_bytes": estimated_bytes, "actual_bytes": total_bytes,
                "tensor_count": len(sources), "plan_sha256": plan_sha, "recovered": True,
            }
    if existing:
        writer.close()
        raise PipelineError(
            "refusing to overwrite an existing output that does not match this plan: "
            + ", ".join(str(path) for path in existing)
        )
    for path in temp_shards:
        if path.exists():
            path.unlink()

    print(f"[compact] {len(sources)} tensors; estimated payload {human_bytes(estimated_bytes)}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    try:
        for index, source in enumerate(sources, start=1):
            tensor = source.tensor
            match = EXPERT_RE.match(tensor.name)
            if match:
                layer = int(match.group(1))
                indices = np.asarray(kept_lists[layer], dtype=np.intp)
                data = np.ascontiguousarray(tensor.data[indices])
            else:
                data = tensor.data
            writer.write_tensor_data(data, tensor_endianess=source.reader.endianess)
            if index % 50 == 0 or index == len(sources):
                print(f"[compact] wrote {index}/{len(sources)} tensors", flush=True)
    finally:
        writer.close()
    if len(temp_shards) != len(final_shards) or any(not path.is_file() for path in temp_shards):
        raise PipelineError("GGUF writer did not produce the expected temporary shards")
    for temporary, final in zip(temp_shards, final_shards):
        os.replace(temporary, final)

    total_bytes = sum(path.stat().st_size for path in final_shards)
    return {
        "shards": [str(path) for path in final_shards], "first_shard": str(final_shards[0]),
        "estimated_payload_bytes": estimated_bytes, "actual_bytes": total_bytes,
        "tensor_count": len(sources), "plan_sha256": plan_sha, "recovered": False,
    }


def stage_compact(r: Runner) -> dict[str, Any]:
    gate = r.s.data["results"]["semantic_gate"]
    if not gate["passed"] and not r.c.force_semantic:
        raise PipelineError(
            "SEMANTIC GATE FAILED: compacting Q4 is blocked. Inspect the report, improve calibration, "
            "or explicitly rerun with --force-semantic."
        )
    return compact_model(r)


def stage_final_bench(r: Runner) -> dict[str, Any]:
    model = Path(r.s.data["results"]["compact"]["first_shard"])
    fold_map = Path(r.s.data["results"]["maps"]["paths"]["compact"])
    values = {
        backend: run_bench(r, model, backend, f"final-bench-{backend}", fold_map)
        for backend in requested_backends(r.c)
    }
    best_backend = max(values, key=lambda key: float(values[key]["avg_ts"]))
    best_tps = float(values[best_backend]["avg_ts"])
    return {
        "benchmarks": values, "best_backend": best_backend, "best_tps": best_tps,
        "target_tps": r.c.target_tps, "speed_gate_passed": best_tps >= r.c.target_tps,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def demonstration_command(r: Runner, interactive: bool) -> tuple[dict[str, str], list[str]]:
    c = r.c
    results = r.s.data["results"]
    backend = results.get("final_bench", {}).get("best_backend", c.primary_backend)
    exe = binaries(r, backend)["llama-cli"]
    model = results["compact"]["first_shard"]
    fold_map = Path(results["maps"]["paths"]["compact"])
    context = c.demo_ctx if interactive else c.smoke_ctx
    batch = c.demo_batch if interactive else min(c.demo_batch, context)
    ubatch = c.demo_ubatch if interactive else min(c.demo_ubatch, batch)
    command = [
        exe, "-m", model, "-fit", "off", "-ngl", "999", "-fa", "on", "--no-mmap",
        "-c", str(context), "-b", str(batch), "-ub", str(ubatch),
        "-n", str(c.demo_tokens), "--temp", "0.7" if interactive else "0", "--top-p", "0.9",
    ]
    if c.spec_type != "none":
        command += ["--spec-type", c.spec_type]
    if interactive:
        command += ["--jinja", "-cnv"]
    else:
        command += ["--seed", "1", "-p", c.demo_prompt]
    return backend_env(c, backend, fold_map), command


def write_demo_script(r: Runner) -> Path:
    env, command = demonstration_command(r, interactive=True)
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for key, value in sorted(env.items()):
        lines.append(f"export {key}={shlex.quote(value)}")
    lines += ["", "exec " + shlex.join(command) + ' "$@"', ""]
    path = r.c.work / "DEMO.sh"
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(0o755)
    return path


def stage_final_validation(r: Runner) -> dict[str, Any]:
    c = r.c
    results = r.s.data["results"]
    model = Path(results["compact"]["first_shard"])
    fold_map = Path(results["maps"]["paths"]["compact"])

    final_ppl: dict[str, float] = {}
    for domain in c.domains:
        final_ppl[domain] = run_ppl(
            r, model, resolve_corpus(c.eval_dir, domain), f"ppl-final-{domain}", fold_map
        )
    semantic_ppl = results["semantic_gate"]["folded_ppl"]
    final_delta_pct = {
        domain: 100.0 * (final_ppl[domain] / float(semantic_ppl[domain]) - 1.0)
        for domain in c.domains
    }
    worst_domain = max(c.domains, key=lambda domain: final_delta_pct[domain])
    quality_passed = (
        all(math.isfinite(value) and value > 0 for value in final_ppl.values())
        and final_delta_pct[worst_domain] <= c.final_ppl_limit_pct
    )

    env, command = demonstration_command(r, interactive=False)
    smoke = r.command("final-smoke", command, env=env, capture=True)
    fatal_markers = (
        "HSA_STATUS_ERROR", "illegal memory access", "GGML_ASSERT", "Segmentation fault",
        "MemoryRegion::BlockAllocator::alloc failed", "terminate called", "Aborted",
    )
    found = [marker for marker in fatal_markers if marker.lower() in smoke.lower()]
    if found:
        raise PipelineError("final smoke generation completed with fatal marker(s): " + ", ".join(found))

    demo_script = write_demo_script(r) if quality_passed else None
    output_shards = [Path(path) for path in results["compact"]["shards"]]
    artifact_paths = output_shards + [
        Path(results["maps"]["paths"][name]) for name in ("plan", "identity", "semantic", "compact")
    ]
    artifact_paths += selected_patch_paths(c) + [Path(__file__).resolve()]
    if demo_script is not None:
        artifact_paths.append(demo_script)
    artifacts = [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in artifact_paths
    ]
    inputs = []
    for path in [Path(c.iq3), *(Path(value) for value in c.q4_shards)]:
        entry: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size}
        if c.hash_inputs:
            entry["sha256"] = sha256_file(path)
        inputs.append(entry)
    corpora = []
    for split, directory in (("calibration", c.cal_dir), ("evaluation", c.eval_dir)):
        for domain in c.domains:
            path = resolve_corpus(directory, domain)
            corpora.append({
                "split": split, "domain": domain, "path": str(path),
                "bytes": path.stat().st_size, "sha256": sha256_file(path),
            })
    manifest = {
        "schema": "fold-q4-reproduction-manifest-v1",
        "generated_utc": now(),
        "llama_commit": results["repository"]["commit"],
        "tested_llama_base": LLAMA_COMMIT,
        "config": asdict(c),
        "inputs": inputs,
        "corpora": corpora,
        "artifacts": artifacts,
        "runtime_tree_diff_sha256": results["patch"]["tracked_diff_sha256"],
        "final_ppl": final_ppl,
        "final_ppl_delta_vs_semantic_pct": final_delta_pct,
        "final_ppl_worst_domain": worst_domain,
        "final_ppl_limit_pct": c.final_ppl_limit_pct,
        "final_validation_passed": quality_passed,
        "smoke_log": str(r.logs / "final-smoke.log"),
        "smoke_sha256": hashlib.sha256(smoke.encode("utf-8", errors="replace")).hexdigest(),
    }
    manifest_path = c.work / "MANIFEST.json"
    atomic_json(manifest_path, manifest)
    return {
        "passed": quality_passed, "final_ppl": final_ppl,
        "final_ppl_delta_vs_semantic_pct": final_delta_pct,
        "final_ppl_worst_domain": worst_domain, "final_ppl_limit_pct": c.final_ppl_limit_pct,
        "smoke_log": str(r.logs / "final-smoke.log"),
        "smoke_excerpt": smoke[-2000:], "demo_script": str(demo_script) if demo_script else None,
        "manifest": str(manifest_path), "artifacts_hashed": len(artifacts),
    }


def stage_report(r: Runner) -> dict[str, Any]:
    c, state = r.c, r.s.data
    results = state.get("results", {})
    identity = results.get("identity_gate", {})
    semantic = results.get("semantic_gate", {})
    compact = results.get("compact", {})
    final = results.get("final_bench", {})
    validation = results.get("final_validation", {})
    if identity and not identity.get("passed", False):
        verdict = "STOP — identity gate failed; the runtime path is not trustworthy."
    elif semantic and not semantic.get("passed", False) and not c.force_semantic:
        verdict = "STOP — semantic gate failed; Q4 compaction was intentionally blocked."
    elif validation and not validation.get("passed", False):
        verdict = "STOP — final compact-model PPL exceeded the physical-artifact safety limit."
    elif validation:
        if semantic.get("passed", False):
            verdict = "REPRODUCED — compact deployment, runtime smoke test and preliminary quality gates passed."
        else:
            verdict = "EXPERIMENTAL — deployment completed only after the semantic gate was explicitly forced."
    else:
        verdict = "INCOMPLETE — the pipeline stopped before the final benchmark."

    lines = [
        "# DeepSeek-V4-Flash FOLD-Q4 report", "", f"Generated: {now()}", "",
        f"**Verdict: {verdict}**", "", "## Inputs", "",
        f"- IQ3 validation model: `{c.iq3}`",
        f"- Q4 input: {len(c.q4_shards)} shard(s), {human_bytes(sum(Path(p).stat().st_size for p in c.q4_shards))}",
        f"- Expert budget: {c.keep}/{c.experts} average; adaptive range {c.min_keep}–{c.max_keep}" if c.adaptive else f"- Expert budget: {c.keep}/{c.experts} in every layer",
        f"- Domains: {', '.join(c.domains)}", f"- Runtime backend(s): {c.backend}", "",
        "## Gates", "",
    ]
    if identity:
        lines += [
            f"- Identity: **{'PASS' if identity.get('passed') else 'FAIL'}**; "
            f"PPL Δ {identity.get('ppl_delta_pct', float('nan')):+.4f}%; "
            f"speed Δ {identity.get('speed_delta_pct', float('nan')):+.2f}%.",
        ]
    if semantic:
        lines += [
            f"- Semantic: **{'PASS' if semantic.get('passed') else 'FAIL'}**; "
            f"weighted mean PPL Δ {semantic.get('weighted_mean_delta_pct', float('nan')):+.3f}% "
            f"(limit {c.mean_ppl_limit_pct:.3f}%); worst {semantic.get('worst_delta_pct', float('nan')):+.3f}% "
            f"in `{semantic.get('worst_domain', '?')}` (limit {c.worst_ppl_limit_pct:.3f}%).",
        ]
        lines += ["", "| Domain | Base PPL | Folded PPL | Δ |", "|---|---:|---:|---:|"]
        for domain in c.domains:
            base = semantic.get("base_ppl", {}).get(domain, float("nan"))
            folded = semantic.get("folded_ppl", {}).get(domain, float("nan"))
            delta = semantic.get("delta_pct", {}).get(domain, float("nan"))
            lines.append(f"| {domain} | {base:.4f} | {folded:.4f} | {delta:+.3f}% |")
    lines += ["", "## Speed", ""]
    baseline = results.get("baseline", {}).get("benchmarks", {})
    if baseline:
        for backend, value in baseline.items():
            lines.append(f"- IQ3 / {backend}: {float(value['avg_ts']):.3f} ± {float(value.get('stddev_ts', 0)):.3f} tok/s")
    if final:
        for backend, value in final.get("benchmarks", {}).items():
            lines.append(f"- FOLD-Q4 / {backend}: {float(value['avg_ts']):.3f} ± {float(value.get('stddev_ts', 0)):.3f} tok/s")
        lines.append(f"- Target: ≥ {c.target_tps:.2f} tok/s; **{'PASS' if final.get('speed_gate_passed') else 'FAIL'}**")
    else:
        lines.append("- Final FOLD-Q4 benchmark was not run.")
    lines += ["", "## Final compact-model validation", ""]
    if validation:
        lines.append("- Runtime smoke generation: **PASS** (completion without fatal backend/runtime markers).")
        for domain, value in validation.get("final_ppl", {}).items():
            delta = validation.get("final_ppl_delta_vs_semantic_pct", {}).get(domain, float("nan"))
            lines.append(f"- FOLD-Q4 PPL / {domain}: {float(value):.4f} ({delta:+.3f}% vs semantic IQ3)")
        lines.append(
            f"- Physical-artifact PPL safety gate: **{'PASS' if validation.get('passed') else 'FAIL'}**; "
            f"worst allowed increase {c.final_ppl_limit_pct:.3f}%."
        )
        lines += [
            f"- Human-review log: `{validation.get('smoke_log')}`",
            f"- Reproduction manifest: `{validation.get('manifest')}`",
        ]
        if validation.get("demo_script"):
            lines.append(f"- Interactive demonstration: `{validation.get('demo_script')}`")
    else:
        lines.append("- Final compact-model PPL and smoke generation were not completed.")
    lines += ["", "## Output", ""]
    if compact:
        lines += [
            f"- Compact GGUF: `{compact['first_shard']}`",
            f"- Total size: {human_bytes(compact['actual_bytes'])}",
            f"- Runtime map: `{results['maps']['paths']['compact']}`",
        ]
        if validation.get("passed", False):
            demo_env, demo_command = demonstration_command(r, interactive=True)
            env_prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in sorted(demo_env.items()))
            lines += ["", "Interactive demonstration command:", "", "```bash", f"{env_prefix} {shlex.join(demo_command)}", "```"]
        elif validation:
            lines += ["", "Interactive demonstration is withheld because final validation failed."]
    else:
        lines.append("- No Q4 output was written.")
    lines += [
        "", "## Interpretation", "",
        "The semantic gate was measured on the still-complete IQ3 tensors. This isolates expert substitution from Q4 copying and avoids spending the long write when the idea is already bad. The reported mean is weighted by evaluation-corpus bytes as a token-count approximation.",
        "",
        "The final compact-model PPL and smoke prompt prove that the artifact executes and produces finite output in the tested path. They do not replace a matched full-Q4 benchmark or human evaluation. llama-bench measures speed only and is never treated as a correctness test.",
        "",
    ]
    report_md = c.work / "REPORT.md"
    report_json = c.work / "report.json"
    report_md.write_text("\n".join(lines), encoding="utf-8")
    atomic_json(report_json, {"verdict": verdict, "config": asdict(c), "state": state})
    print(f"[report] {report_md}")
    return {"markdown": str(report_md), "json": str(report_json), "verdict": verdict}


def make_config(args: argparse.Namespace) -> Config:
    work = Path(args.work_dir).expanduser().resolve()
    if args.llama_dir:
        llama = Path(args.llama_dir).expanduser().resolve()
    elif (Path.cwd() / ".git").exists() and (Path.cwd() / "ggml").is_dir():
        llama = Path.cwd().resolve()
    else:
        llama = work / "llama.cpp"
    pattern = os.path.expanduser(args.q4_glob)
    q4_shards = sorted(str(Path(path).resolve()) for path in glob.glob(pattern))
    primary = args.primary_backend
    available = ["hip", "vulkan"] if args.backend == "both" else [args.backend]
    if primary is None:
        primary = "hip" if "hip" in available else available[0]
    if primary not in available:
        raise PipelineError(f"--primary-backend {primary} is not included by --backend {args.backend}")
    domains = [value.strip() for value in args.domains.split(",") if value.strip()]
    if not domains or len(set(domains)) != len(domains):
        raise PipelineError("--domains must be a non-empty comma-separated list without duplicates")
    output = Path(args.output).expanduser().resolve() if args.output else work / "output" / "DeepSeek-V4-Flash-FOLD-Q4.gguf"
    return Config(
        work_dir=str(work), llama_dir=str(llama), iq3=str(Path(args.iq3).expanduser().resolve()),
        q4_shards=q4_shards, cal_dir=str(Path(args.cal_dir).expanduser().resolve()),
        eval_dir=str(Path(args.eval_dir).expanduser().resolve()), output=str(output), domains=domains,
        backend=args.backend, primary_backend=primary, build_jobs=args.build_jobs, gfx=args.gfx,
        rocwmma=args.rocwmma, skip_build=args.skip_build, keep=args.keep, adaptive=args.adaptive,
        min_keep=args.min_keep, max_keep=args.max_keep, layers=args.layers, experts=args.experts,
        pin_per_domain=args.pin_per_domain, router_weight=args.router_weight,
        imatrix_ctx=args.imatrix_ctx, imatrix_chunks=args.imatrix_chunks,
        eval_ctx=args.eval_ctx, eval_chunks=args.eval_chunks, bench_tokens=args.bench_tokens,
        bench_reps=args.bench_reps, identity_tolerance_pct=args.identity_tolerance_pct,
        identity_overhead_pct=args.identity_overhead_pct, mean_ppl_limit_pct=args.mean_ppl_limit_pct,
        worst_ppl_limit_pct=args.worst_ppl_limit_pct, final_ppl_limit_pct=args.final_ppl_limit_pct,
        split_max_size_gib=args.split_max_size_gib,
        target_tps=args.target_tps, force_semantic=args.force_semantic,
        allow_unverified_commit=args.allow_unverified_commit,
        graph_workaround=args.graph_workaround, unified_memory=args.unified_memory,
        disable_dsv4_graphs=args.disable_dsv4_graphs, graph_debug=args.graph_debug,
        demo_ctx=args.demo_ctx, demo_batch=args.demo_batch, demo_ubatch=args.demo_ubatch,
        demo_tokens=args.demo_tokens, smoke_ctx=args.smoke_ctx, demo_prompt=args.demo_prompt,
        spec_type=args.spec_type, hash_inputs=args.hash_inputs,
    )


def validate_or_store_config(state: State, config: Config) -> None:
    fingerprint = config_fingerprint(config)
    old = state.data.get("config_fingerprint")
    if old is not None and old != fingerprint:
        completed = {
            name for name, entry in state.data.get("stages", {}).items() if entry.get("status") == "done"
        }
        if completed <= {"repository"}:
            state.data["stages"] = {}
            state.data["results"] = {}
        else:
            raise PipelineError(
                "an input or material setting changed after measurements began. Use a new --work-dir "
                "so stale calibration/bench results cannot be mixed into this run."
            )
    expected_diff = state.data.get("results", {}).get("patch", {}).get("tracked_diff_sha256")
    if expected_diff and (config.llama / ".git").exists():
        current_diff = tracked_diff_sha256(config.llama)
        if current_diff != expected_diff:
            raise PipelineError(
                "the tracked llama.cpp source differs from the tree used for completed measurements. "
                "Commit/revert the intentional change and start a new --work-dir; stale results will not be reused."
            )
    state.data["config"] = asdict(config)
    state.data["config_fingerprint"] = fingerprint
    state.save()


def run_pipeline(args: argparse.Namespace) -> int:
    config = make_config(args)
    config.work.mkdir(parents=True, exist_ok=True)
    lock_path = config.work / ".pipeline.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PipelineError(f"another pipeline is already using {config.work}") from exc
        state = State(config.work)
        validate_or_store_config(state, config)
        if args.restart_from:
            state.restart_from(args.restart_from)
        runner = Runner(config, state)
        actions: list[tuple[str, Callable[[], Any]]] = [
            ("repository", lambda: stage_repository(runner)),
            ("preflight", lambda: stage_preflight(runner)),
            ("patch", lambda: stage_patch(runner)),
            ("build", lambda: stage_build(runner)),
            ("baseline", lambda: stage_baseline(runner)),
            ("imatrix", lambda: stage_imatrix(runner)),
            ("maps", lambda: stage_maps(runner)),
            ("identity_gate", lambda: stage_identity_gate(runner)),
            ("semantic_gate", lambda: stage_semantic_gate(runner)),
        ]
        for name, action in actions:
            result = runner.stage(name, action)
            if args.until == name:
                print(f"Stopped as requested after stage {name}.")
                return 0
            if name == "identity_gate" and not result["passed"]:
                reason = (
                    "identity map is not neutral: "
                    f"PPL {result['ppl_delta_pct']:+.4f}%, speed {result['speed_delta_pct']:+.2f}%"
                )
                for blocked in ("semantic_gate", "compact", "final_bench", "final_validation"):
                    state.data["stages"][blocked] = {
                        "status": "blocked", "finished": now(), "error": reason,
                    }
                state.save()
                runner.stage("report", lambda: stage_report(runner))
                print("Identity gate failed: semantic folding and Q4 compaction were blocked. See REPORT.md.")
                return 4
        semantic = state.data["results"]["semantic_gate"]
        if not semantic["passed"] and not config.force_semantic:
            reason = "blocked by semantic quality gate"
            state.data["stages"]["compact"] = {"status": "blocked", "finished": now(), "error": reason}
            state.data["stages"]["final_bench"] = {"status": "blocked", "finished": now(), "error": reason}
            state.data["stages"]["final_validation"] = {"status": "blocked", "finished": now(), "error": reason}
            state.save()
            runner.stage("report", lambda: stage_report(runner))
            print("Semantic gate failed: Q4 was not written. See REPORT.md.")
            return 3
        if state.is_done("report") and not state.is_done("compact"):
            state.data["stages"].pop("report", None)
            state.data["results"].pop("report", None)
            state.save()
        for name, action in [
            ("compact", lambda: stage_compact(runner)),
            ("final_bench", lambda: stage_final_bench(runner)),
            ("final_validation", lambda: stage_final_validation(runner)),
            ("report", lambda: stage_report(runner)),
        ]:
            result = runner.stage(name, action)
            if args.until == name:
                print(f"Stopped as requested after stage {name}.")
                return 0
            if name == "final_validation" and not result["passed"]:
                runner.stage("report", lambda: stage_report(runner))
                print("Final compact-model PPL gate failed. See REPORT.md; interactive demo was withheld.")
                return 5
        return 0


def show_status(work: Path) -> int:
    state = State(work)
    if not state.path.exists():
        raise PipelineError(f"no pipeline state at {state.path}")
    print(f"Work directory: {work}")
    for stage in STAGES:
        entry = state.data.get("stages", {}).get(stage, {})
        status = entry.get("status", "pending")
        suffix = f" — {entry['error']}" if entry.get("error") else ""
        print(f"{stage:16} {status}{suffix}")
    report = state.data.get("results", {}).get("report", {}).get("markdown")
    if report:
        print(f"Report: {report}")
    return 0


def serve(args: argparse.Namespace) -> int:
    work = Path(args.work_dir).expanduser().resolve()
    state = State(work)
    results = state.data.get("results", {})
    if "compact" not in results or "maps" not in results or "build" not in results:
        raise PipelineError("the compact model/build/map is not complete in this work directory")
    backend = args.backend or results.get("final_bench", {}).get("best_backend") or state.data["config"]["primary_backend"]
    try:
        exe = results["build"]["builds"][backend]["binaries"]["llama-server"]
    except KeyError as exc:
        raise PipelineError(f"backend {backend!r} was not built") from exc
    command = [
        exe, "-m", results["compact"]["first_shard"], "-ngl", "all", "-fa", "on", "--no-mmap",
        "-c", str(args.ctx_size), "--host", args.host, "--port", str(args.port),
    ]
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra.pop(0)
    command += extra
    env = os.environ.copy()
    config = Config(**state.data["config"])
    env.update(backend_env(config, backend, Path(results["maps"]["paths"]["compact"])))
    print("$ " + shlex.join(command), flush=True)
    os.execvpe(exe, command, env)
    return 0


def demo(args: argparse.Namespace) -> int:
    work = Path(args.work_dir).expanduser().resolve()
    state = State(work)
    results = state.data.get("results", {})
    if "final_validation" not in results or not results["final_validation"].get("passed", False):
        raise PipelineError("the final compact-model validation has not passed in this work directory")
    config = Config(**state.data["config"])
    runner = Runner(config, state)
    env_delta, command = demonstration_command(runner, interactive=True)
    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra.pop(0)
    command += extra
    env = os.environ.copy()
    env.update(env_delta)
    print("$ " + " ".join(f"{key}={shlex.quote(value)}" for key, value in sorted(env_delta.items()))
          + " " + shlex.join(command), flush=True)
    os.execvpe(command[0], command, env)
    return 0


def patch_check(args: argparse.Namespace) -> int:
    """Check the ordered patch series in an isolated clone of a fork."""
    require_program("git")
    source = Path(args.llama_dir).expanduser().resolve()
    if not (source / ".git").exists():
        raise PipelineError(f"not a git checkout: {source}")
    revision = args.revision or git_output(source, "rev-parse", "HEAD")
    dirty = git_output(source, "status", "--short")
    if dirty:
        print("NOTE: uncommitted changes in the source checkout are intentionally not part of this check.")
    parent = Path(args.work_dir).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fold-q4-patch-check-", dir=parent) as temporary:
        clone = Path(temporary) / "llama.cpp"
        subprocess.run(
            ["git", "clone", "--quiet", "--shared", "--no-checkout", str(source), str(clone)],
            check=True,
        )
        subprocess.run(["git", "-C", str(clone), "checkout", "--quiet", "--detach", revision], check=True)
        head = git_output(clone, "rev-parse", "HEAD")
        ancestor = subprocess.run(
            ["git", "-C", str(clone), "merge-base", "--is-ancestor", LLAMA_COMMIT, head],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0
        if head != LLAMA_COMMIT and not ancestor and not args.allow_unverified_commit:
            raise PipelineError(
                f"revision {head[:12]} does not descend from tested base {LLAMA_COMMIT[:12]}; "
                "pass --allow-unverified-commit only after reviewing the fork"
            )
        print(f"Revision: {head} (tested base: {LLAMA_COMMIT})")
        for path in patch_paths(args.graph_workaround):
            payload = path.read_text(encoding="utf-8")
            check = subprocess.run(
                ["git", "-C", str(clone), "apply", "--check", "-"], input=payload,
                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if check.returncode == 0:
                subprocess.run(
                    ["git", "-C", str(clone), "apply", "-"], input=payload,
                    text=True, check=True,
                )
                status = "APPLIES"
            else:
                reverse = subprocess.run(
                    ["git", "-C", str(clone), "apply", "--reverse", "--check", "-"],
                    input=payload, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                if reverse.returncode != 0:
                    raise PipelineError(f"{path.name}: patch conflict\n{check.stdout}")
                status = "ALREADY APPLIED"
            print(f"{status:15} {path.name}  sha256={sha256_file(path)}")
        changed = git_output(clone, "status", "--short")
        print("Patch series check: PASS")
        if changed:
            print(changed)
    return 0


def demo_corpus_record(domain: str, split: str, index: int, rng: random.Random) -> str:
    """Return original, synthetic text for infrastructure testing only."""
    marker = "calibration" if split == "calibration" else "evaluation"
    if domain == "general":
        subjects = ["a librarian", "a bicycle mechanic", "a gardener", "a train conductor", "a nurse"]
        tasks = ["sorts a collection", "checks a schedule", "explains a process", "compares two plans"]
        subject, task = rng.choice(subjects), rng.choice(tasks)
        return (
            f"General {marker} record {index}. {subject.capitalize()} {task}. "
            "The explanation states the goal, lists the available evidence, separates facts from assumptions, "
            "and ends with one practical next step. Clear writing should remain precise without becoming formal.\n"
        )
    if domain == "code":
        a = index % 17 + 2
        b = index % 11 + 3
        name = f"combine_{marker[:3]}_{index}"
        return (
            f"# Code {marker} example {index}\n"
            f"def {name}(values: list[int]) -> int:\n"
            f"    \"\"\"Return a deterministic checksum using constants {a} and {b}.\"\"\"\n"
            f"    return sum((position + {a}) * value for position, value in enumerate(values)) % {a * b + 97}\n\n"
            f"assert isinstance({name}([{a}, {b}, {a + b}]), int)\n"
        )
    if domain == "math":
        boxes = index % 23 + 4
        each = index % 13 + 3
        removed = index % max(2, each)
        total = boxes * each - removed
        return (
            f"Mathematics {marker} problem {index}. There are {boxes} boxes with {each} counters in each box. "
            f"After {removed} counters are removed, {total} counters remain because "
            f"{boxes} × {each} − {removed} = {total}. Check the units and the arithmetic before giving the result.\n"
        )
    if domain == "spanish":
        lugares = ["biblioteca", "mercado", "taller", "estación", "huerto"]
        lugar = rng.choice(lugares)
        return (
            f"Texto español de {marker}, ejemplo {index}. En la {lugar}, una persona observa el problema, "
            "ordena los datos disponibles y distingue con cuidado los hechos de las suposiciones. "
            "Después propone una solución breve, comprueba el resultado y explica el siguiente paso con palabras sencillas.\n"
        )
    raise PipelineError(f"unsupported demo-corpus domain: {domain}")


def prepare_corpora(args: argparse.Namespace) -> int:
    root = Path(args.output_dir).expanduser().resolve()
    domains = [value.strip() for value in args.domains.split(",") if value.strip()]
    supported = {"general", "code", "math", "spanish"}
    unknown = sorted(set(domains) - supported)
    if unknown:
        raise PipelineError("synthetic corpus generator only supports: " + ", ".join(sorted(supported)))
    if args.characters < 8192:
        raise PipelineError("--characters must be at least 8192 per file")
    outputs: list[dict[str, Any]] = []
    for split_index, split in enumerate(("calibration", "evaluation")):
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        for domain_index, domain in enumerate(domains):
            path = directory / f"{domain}.txt"
            if path.exists() and not args.force:
                raise PipelineError(f"refusing to overwrite {path}; pass --force to replace demo corpora")
            rng = random.Random(args.seed + split_index * 100_000 + domain_index * 1_000)
            pieces: list[str] = []
            length = 0
            index = 1 + split_index * 1_000_000
            while length < args.characters:
                record = demo_corpus_record(domain, split, index, rng)
                pieces.append(record)
                length += len(record)
                index += 1
            path.write_text("".join(pieces), encoding="utf-8")
            outputs.append({"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema": "fold-q4-synthetic-corpora-v1", "generated_utc": now(),
        "warning": "Synthetic infrastructure corpus; not a scientific quality benchmark.",
        "seed": args.seed, "characters_minimum_per_file": args.characters, "files": outputs,
    }
    atomic_json(root / "MANIFEST.json", manifest)
    print(f"Created {len(outputs)} synthetic demo corpora under {root}")
    print("WARNING: use independent, representative corpora for publishable quality claims.")
    return 0


def self_test(args: argparse.Namespace) -> int:
    llama = Path(args.llama_dir).expanduser().resolve()
    load_python_deps(llama)
    rng = np.random.default_rng(7)
    points = rng.normal(size=(16, 12)).astype(np.float32)
    distance = cosine_distance([points])
    selected, objective = medoid_sequence(distance, np.full(16, 1 / 16), 10, {0, 1})
    assert len(selected) == 10 and np.isfinite(objective[10]) and objective[10] <= objective[2]
    selftest_root = Path(args.work_dir).expanduser().resolve()
    selftest_root.mkdir(parents=True, exist_ok=True)
    with __import__("tempfile").TemporaryDirectory(prefix="fold-q4-selftest-", dir=selftest_root) as temporary:
        root = Path(temporary)
        source = root / "source.gguf"
        writer = GGUFWriter(source, "deepseek4")
        writer.add_block_count(2)
        writer.add_tensor("token_embd.weight", rng.normal(size=(4, 4)).astype(np.float32))
        tensors = {}
        for layer in range(2):
            for kind in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{kind}_exps.weight"
                data = (np.arange(8 * 3 * 2, dtype=np.float32).reshape(8, 3, 2) + layer * 1000)
                writer.add_tensor(name, data)
                tensors[name] = data
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        maps = root / "maps"
        maps.mkdir()
        kept = [[0, 2, 4, 6], [1, 3, 5, 7]]
        plan = {
            "n_layer": 2, "n_logical": 8,
            "layers": [{"layer": layer, "kept": values} for layer, values in enumerate(kept)],
        }
        plan_path = maps / "fold-plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        output = root / "compact.gguf"
        config = Config(
            work_dir=str(root), llama_dir=str(llama), iq3=str(source), q4_shards=[str(source)],
            cal_dir=str(root), eval_dir=str(root), output=str(output), domains=["test"], backend="vulkan",
            primary_backend="vulkan", build_jobs=1, gfx=None, rocwmma=False, skip_build=True,
            keep=4, adaptive=True, min_keep=4, max_keep=4, layers=2, experts=8,
            pin_per_domain=1, router_weight=.35, imatrix_ctx=8, imatrix_chunks=1,
            eval_ctx=8, eval_chunks=1, bench_tokens=1, bench_reps=1,
            identity_tolerance_pct=.1, identity_overhead_pct=2, mean_ppl_limit_pct=1.5,
            worst_ppl_limit_pct=3, final_ppl_limit_pct=10, split_max_size_gib=1,
            target_tps=1, force_semantic=False,
            allow_unverified_commit=False, graph_workaround=True, unified_memory=False,
            disable_dsv4_graphs=False, graph_debug=False, demo_ctx=128, demo_batch=32,
            demo_ubatch=16, demo_tokens=8, smoke_ctx=64, demo_prompt="self test",
            spec_type="none", hash_inputs=False,
        )
        state = State(root)
        state.data["results"] = {"maps": {"paths": {"plan": str(plan_path)}}}
        result = compact_model(Runner(config, state))
        reader = GGUFReader(Path(result["first_shard"]))
        output_tensors = {tensor.name: tensor for tensor in reader.tensors}
        for layer in range(2):
            for kind in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{kind}_exps.weight"
                assert output_tensors[name].data.shape[0] == 4
                assert np.array_equal(output_tensors[name].data, tensors[name][kept[layer]])
    paths = patch_paths(True)
    assert len(paths) == 3 and all(path.read_text(encoding="utf-8").startswith("diff --git ") for path in paths)
    print("SELF-TEST PASS: optimizer, map payload, raw GGUF compaction, and patch files are coherent.")
    return 0


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--work-dir", default="./fold-q4-work")
    parser.add_argument("--llama-dir", help="existing checkout or destination for the pinned clone")
    parser.add_argument("--iq3", required=True, help="first IQ3 GGUF shard (llama.cpp discovers the rest)")
    parser.add_argument("--q4-glob", required=True, help="quoted glob matching every Q4 shard")
    parser.add_argument("--cal-dir", required=True, help="contains DOMAIN.txt calibration corpora")
    parser.add_argument("--eval-dir", required=True, help="contains separate DOMAIN.txt evaluation corpora")
    parser.add_argument("--output", help="base output GGUF path")
    parser.add_argument("--domains", default="general,code,math,spanish")
    parser.add_argument("--backend", choices=("hip", "vulkan", "both"), default="hip")
    parser.add_argument("--primary-backend", choices=("hip", "vulkan"))
    parser.add_argument("--build-jobs", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--gfx", help="HIP target such as gfx1151; auto-detected by default")
    parser.add_argument("--rocwmma", action="store_true", help="enable experimental rocWMMA FlashAttention")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--allow-unverified-commit", action="store_true", help="allow a fork that does not descend from the tested b9991 commit")
    parser.add_argument("--graph-workaround", action=argparse.BooleanOptionalAction, default=True, help="apply the selective DSV4 HIP-graph workaround patch")
    parser.add_argument("--unified-memory", action=argparse.BooleanOptionalAction, default=True, help="set GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 for HIP runs")
    parser.add_argument("--disable-dsv4-graphs", action=argparse.BooleanOptionalAction, default=True, help="set GGML_CUDA_GRAPH_DISABLE_DSV4=1 while leaving other graphs available")
    parser.add_argument("--graph-debug", action="store_true", help="log why CUDA/HIP graphs are rejected")
    parser.add_argument("--keep", type=int, default=192)
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=False,
                        help="allocate the same total budget unevenly across layers (experimental)")
    parser.add_argument("--min-keep", type=int, default=160)
    parser.add_argument("--max-keep", type=int, default=224)
    parser.add_argument("--layers", type=int, default=43)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--pin-per-domain", type=int, default=2)
    parser.add_argument("--router-weight", type=float, default=.35)
    parser.add_argument("--imatrix-ctx", type=int, default=512)
    parser.add_argument("--imatrix-chunks", type=int, default=8)
    parser.add_argument("--eval-ctx", type=int, default=512)
    parser.add_argument("--eval-chunks", type=int, default=4)
    parser.add_argument("--bench-tokens", type=int, default=256)
    parser.add_argument("--bench-reps", type=int, default=5)
    parser.add_argument("--identity-tolerance-pct", type=float, default=.1)
    parser.add_argument("--identity-overhead-pct", type=float, default=2.0)
    parser.add_argument("--mean-ppl-limit-pct", type=float, default=1.5)
    parser.add_argument("--worst-ppl-limit-pct", type=float, default=3.0)
    parser.add_argument("--final-ppl-limit-pct", type=float, default=10.0,
                        help="maximum worst-domain compact-Q4 PPL increase over semantic IQ3")
    parser.add_argument("--split-max-size-gib", type=float, default=32.0)
    parser.add_argument("--target-tps", type=float, default=8.0,
                        help="informational performance target; never used as a correctness gate")
    parser.add_argument("--force-semantic", action="store_true", help="allow Q4 write after a failed semantic gate")
    parser.add_argument("--demo-ctx", type=int, default=32000)
    parser.add_argument("--demo-batch", type=int, default=2048)
    parser.add_argument("--demo-ubatch", type=int, default=512)
    parser.add_argument("--demo-tokens", type=int, default=256)
    parser.add_argument("--smoke-ctx", type=int, default=512, help="smaller context for the automatic final smoke prompt")
    parser.add_argument("--demo-prompt", default="Explain expert folding in exactly two short sentences: first in English, then in Spanish.")
    parser.add_argument("--spec-type", choices=("none", "ngram", "ngram-mod"), default="ngram-mod")
    parser.add_argument("--hash-inputs", action="store_true", help="also SHA-256 the very large IQ3/Q4 source files")
    parser.add_argument("--restart-from", choices=STAGES)
    parser.add_argument("--until", choices=STAGES)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
        epilog="Corpora are CAL_DIR/<domain>.txt and EVAL_DIR/<domain>.txt; never reuse calibration text for evaluation.",
    )
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run/resume the complete guarded pipeline")
    add_run_arguments(run)
    status = commands.add_parser("status", help="show resumable stage state")
    status.add_argument("--work-dir", default="./fold-q4-work")
    patches = commands.add_parser("patch-check", help="verify the ordered patch series against a fork without modifying it")
    patches.add_argument("--llama-dir", required=True)
    patches.add_argument("--revision", help="commit to check (default: the fork's HEAD)")
    patches.add_argument("--work-dir", default="/tmp")
    patches.add_argument("--graph-workaround", action=argparse.BooleanOptionalAction, default=True)
    patches.add_argument("--allow-unverified-commit", action="store_true")
    corpora = commands.add_parser("prepare-corpora", help="create deterministic synthetic corpora for an infrastructure demo")
    corpora.add_argument("--output-dir", default="./corpora")
    corpora.add_argument("--domains", default="general,code,math,spanish")
    corpora.add_argument("--characters", type=int, default=131072, help="minimum characters per file")
    corpora.add_argument("--seed", type=int, default=42)
    corpora.add_argument("--force", action="store_true")
    server = commands.add_parser("serve", help="launch llama-server with the final model and map")
    server.add_argument("--work-dir", default="./fold-q4-work")
    server.add_argument("--backend", choices=("hip", "vulkan"))
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8080)
    server.add_argument("--ctx-size", type=int, default=32768)
    server.add_argument("extra", nargs=argparse.REMAINDER)
    demonstration = commands.add_parser("demo", help="launch the validated interactive llama-cli demonstration")
    demonstration.add_argument("--work-dir", default="./fold-q4-work")
    demonstration.add_argument("extra", nargs=argparse.REMAINDER)
    test = commands.add_parser("self-test", help="exercise optimizer/compactor on a tiny synthetic GGUF")
    test.add_argument("--llama-dir", required=True)
    test.add_argument("--work-dir", default="/tmp")
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        if args.command == "run":
            return run_pipeline(args)
        if args.command == "status":
            return show_status(Path(args.work_dir).expanduser().resolve())
        if args.command == "patch-check":
            return patch_check(args)
        if args.command == "prepare-corpora":
            return prepare_corpora(args)
        if args.command == "serve":
            return serve(args)
        if args.command == "demo":
            return demo(args)
        if args.command == "self-test":
            return self_test(args)
        raise PipelineError(f"unhandled command {args.command}")
    except KeyboardInterrupt:
        print("\nInterrupted; rerun the same command to resume.", file=sys.stderr)
        return 130
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if os.environ.get("FOLD_Q4_TRACEBACK"):
            traceback.print_exc()
        return 2
    except Exception as exc:
        print(f"UNEXPECTED ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Set FOLD_Q4_TRACEBACK=1 and resume to print the full traceback.", file=sys.stderr)
        if os.environ.get("FOLD_Q4_TRACEBACK"):
            traceback.print_exc()
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
