#!/usr/bin/env python3
"""Run one frozen N128 full-GPU proof and one hybrid proof on the same CUDA host.

From bench/leanvm on the CUDA host, after building the runner:
    CARGO_TARGET_DIR=/root/build python3 scripts/run-n128-pair.py --out work/n128-pair

Use Python 3.11 or newer. Proof order is full-gpu, then hybrid, in separate
processes with the same runner and artifacts. The output is one paired observation.
The VRAM sampler records whole-device usage once per second.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time


BENCH = Path(__file__).resolve().parent.parent
REPO = BENCH.parents[1]
THREADS = 6
SEGMENT_LIMIT = 2 << 30
BACKENDS = ("full-gpu", "hybrid")
BINARY_OPCODES = {"k_mul", "k_setup", "e_mul", "e_setup", "e_mul_k"}
CASE = "aggregate-native"
CASE_DIR = Path("v2-bench/results/preflight/inputs128")
GPU_MEMORY = [
    "nvidia-smi", "--query-gpu=timestamp,index,uuid,memory.used",
    "--format=csv,noheader,nounits",
]
GPU_INFO = [
    "nvidia-smi",
    "--query-gpu=index,uuid,name,driver_version,memory.total,pci.bus_id,power.limit,temperature.gpu",
    "--format=csv",
]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def require_equal(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label} differs from the expected value")


def source_hashes():
    files = [REPO / "Cargo.toml", REPO / "Cargo.lock", Path(__file__).resolve()]
    files += [BENCH / name for name in (
        "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "source-inputs.json",
    )]
    files += sorted((BENCH / "src").rglob("*.rs"))
    for name in ("extension", "model", "macros", "guest"):
        crate = REPO / name
        files += [crate / "Cargo.toml", *sorted((crate / "src").rglob("*.rs"))]
        if (crate / "build.rs").is_file():
            files.append(crate / "build.rs")
    files += sorted(
        path for path in (REPO / "extension/cuda").rglob("*")
        if path.is_file() and path.suffix in {".cu", ".cuh", ".h", ".hpp", ".inc"}
    )
    return {str(path.relative_to(REPO)): sha256(path) for path in files}


def frozen_inputs(binary):
    receipt_path = binary / "expected-exe.json"
    receipt = read_json(receipt_path)
    hashes = {str(receipt_path): sha256(receipt_path)}
    for name, field in (
        ("app.pk", "app_pk_sha256"), ("app.vk", "app_vk_sha256"), ("guest.vmexe", "exe_sha256"),
    ):
        path = binary / name
        hashes[str(path)] = sha256(path)
        require_equal(name, hashes[str(path)], receipt[field])

    root = BENCH / "work/source"
    manifest = read_json(BENCH / "source-inputs.json")["baseline_files"]
    cases_file = CASE_DIR / "cases.json"
    hashes[str(root / cases_file)] = sha256(root / cases_file)
    require_equal(str(cases_file), hashes[str(root / cases_file)], manifest[str(cases_file)])
    case, = (case for case in read_json(root / cases_file) if case["name"] == CASE)
    input_file = CASE_DIR / case["input"]
    input_sha = sha256(root / input_file)
    require_equal(str(input_file), input_sha, manifest[str(input_file)])
    hashes[str(root / input_file)] = input_sha
    expected = {
        "device": "cuda", "kind": "binary", "batch": 128, "case": CASE,
        "threads": THREADS, "segment_max_memory_bytes": SEGMENT_LIMIT,
        "app_security_bits": 100, "openvm_rev": receipt["openvm_rev"],
        "input_sha256": input_sha, "known_executable": receipt,
        "expected_exe_receipt_sha256": hashes[str(receipt_path)],
        "expected_public_values": case["expected_commitment"], "verified": True,
    }
    return expected, hashes


def inspect(command, env, *, required=True):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, stdin=subprocess.DEVNULL,
            env=env, cwd=BENCH, check=required, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        if required:
            raise
        return {"argv": command, "error": type(error).__name__}
    return {
        "argv": command, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr,
    }


def sample_gpu(stop, env, csv_path, log_path, errors):
    with csv_path.open("x") as samples, log_path.open("x") as log:
        samples.write("timestamp,gpu_index,gpu_uuid,memory_used_mib\n")
        samples.flush()
        while not stop.is_set():
            started = time.monotonic()
            try:
                subprocess.run(
                    GPU_MEMORY, stdout=samples, stderr=log, env=env,
                    stdin=subprocess.DEVNULL, check=True, timeout=5,
                )
            except (OSError, subprocess.SubprocessError) as error:
                errors.append(str(error))
                print(error, file=log)
                return
            stop.wait(max(0, 1 - (time.monotonic() - started)))


def gpu_memory_summary(csv_path):
    peaks = {}
    count = 0
    with csv_path.open(newline="") as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        next(rows, None)
        for row in rows:
            if len(row) != 4 or not row[3].isdigit():
                continue
            uuid, mib = row[2], int(row[3])
            peaks[uuid] = max(peaks.get(uuid, 0), mib)
            count += 1
    return {"valid_sample_rows": count, "peak_by_gpu_uuid_mib": peaks}


def run_proof(argv, out, backend, env, timeout_s):
    stop = threading.Event()
    errors = []
    csv_path = out / f"{backend}-gpu-memory.csv"
    sampler_log = out / f"{backend}-gpu-memory-stderr.log"
    log_path = out / f"{backend}.log"
    sampler = threading.Thread(
        target=sample_gpu, args=(stop, env, csv_path, sampler_log, errors),
        name="nvidia-smi sampler",
    )
    with log_path.open("x") as log:
        sampler.start()
        started = time.perf_counter_ns()
        returncode = None
        failure = None
        try:
            with subprocess.Popen(
                argv, env=env, cwd=BENCH, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT,
            ) as child:
                try:
                    child.wait(timeout=timeout_s)
                except BaseException:
                    child.kill()
                    child.wait()
                    raise
                finally:
                    returncode = child.returncode
        except (OSError, subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            failure = type(error).__name__
        finally:
            wall_ns = time.perf_counter_ns() - started
            stop.set()
            sampler.join()

    memory = gpu_memory_summary(csv_path)
    write_json(out / f"{backend}-process.json", {
        "argv": argv, "returncode": returncode, "failure": failure,
        "process_wall_ns": wall_ns, "timeout_s": timeout_s,
        "gpu_memory": {
            **memory, "argv": GPU_MEMORY, "sample_interval_s": 1,
            "csv": csv_path.name, "stderr_log": sampler_log.name, "errors": errors,
        },
    })
    if failure or returncode != 0:
        raise RuntimeError(f"{backend} proof failed ({failure or returncode}). See {log_path}")
    if errors or not memory["valid_sample_rows"]:
        raise RuntimeError(f"{backend} GPU memory sampling failed. See {sampler_log}")
    return wall_ns, memory["peak_by_gpu_uuid_mib"]


def read_run(out, backend, expected, wall_ns, peaks):
    timing = read_json(out / "timing.json")
    if timing.get("verified") is not True:
        raise ValueError(f"{backend} proof did not verify")
    for key, value in {**expected, "binary_backend": backend}.items():
        require_equal(f"{backend} {key}", timing[key], value)
    proof = out / "proof.bin"
    require_equal(f"{backend} proof SHA-256", sha256(proof), timing["proof_sha256"])
    require_equal(f"{backend} proof size", proof.stat().st_size, timing["proof_bytes"])

    proving = timing["execution_and_proving"]
    segments = proving["segments"]
    require_equal(f"{backend} segment count", len(segments), proving["segment_count"])
    sample_key = "gpu_chip_samples" if backend == "full-gpu" else "hybrid_chip_samples"
    samples = proving[sample_key]
    rows = proving["binary_opcode_rows"]
    if not samples or rows.keys() != BINARY_OPCODES or not all(count > 0 for count in rows.values()):
        raise ValueError(f"{backend} is missing binary rows or chip samples")
    size_fields = ["record_bytes", "trace_bytes"]
    if backend == "full-gpu":
        size_fields.append("reduction_mask_bytes")
    measurement = {
        "process_wall_ns": wall_ns,
        "peak_sampled_gpu_memory_by_uuid_mib": peaks,
        "proving_wall_ns": proving["proving_wall_ns"],
        "full_trace_generation_ns": sum(row["full_trace_generation_ns"] for row in segments),
        "binary_chip_wall_ns": sum(sum(row["binary_chip_wall_intervals_ns"]) for row in segments),
        "binary_chip_bytes": {field: sum(sample[field] for sample in samples) for field in size_fields},
        "proof_sha256": timing["proof_sha256"],
    }
    return measurement, rows, [row["instructions"] for row in segments]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "/root/build")).resolve()
    parser.add_argument("--runner", type=Path, default=target / "release/leanvm-benchmark")
    parser.add_argument("--binary-artifacts", type=Path, default=BENCH / "work/binary-app")
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--timeout-s", type=int, default=1800, help="per-proof timeout (default 1800)")
    args = parser.parse_args()
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")

    runner, binary, out = (path.resolve() for path in (args.runner, args.binary_artifacts, args.out))
    if not runner.is_file() or not os.access(runner, os.X_OK):
        parser.error(f"runner must be an executable file: {runner}")
    env = {**os.environ, "CARGO_TARGET_DIR": str(target), "RAYON_NUM_THREADS": str(THREADS)}
    expected, frozen_hashes = frozen_inputs(binary)
    expected["runner_sha256"] = sha256(runner)
    out.mkdir()
    argv = {
        backend: [
            str(runner), "prove", "--kind", "binary", "--device", "cuda",
            "--binary-backend", backend, "--batch", "128", "--case", CASE,
            "--pk", str(binary / "app.pk"), "--vk", str(binary / "app.vk"),
            "--exe", str(binary / "guest.vmexe"), "--expected-exe", str(binary / "expected-exe.json"),
            "--out", str(out / backend),
        ]
        for backend in BACKENDS
    }
    write_json(out / "commands.json", {"cwd": str(BENCH), "proof_order": BACKENDS, "argv": argv})
    write_json(out / "sources.json", {
        "source_sha256": source_hashes(), "frozen_sha256": frozen_hashes,
        "runner_sha256": expected["runner_sha256"],
    })
    write_json(out / "environment.json", {
        "platform": platform.uname()._asdict(), "python": platform.python_version(),
        "cpu": inspect(["lscpu"], env), "gpu": inspect(GPU_INFO, env),
        "rustc": inspect(["rustup", "run", "nightly-2026-01-18", "rustc", "-vV"], env, required=False),
        "settings": {key: env.get(key) for key in (
            "CARGO_TARGET_DIR", "CUDA_ARCH", "CUDA_VISIBLE_DEVICES", "RAYON_NUM_THREADS",
        )},
    })

    runs, rows_by_backend, instructions = {}, {}, {}
    for backend in BACKENDS:
        print(f"Running {backend} on frozen N128 {CASE}", flush=True)
        wall_ns, peaks = run_proof(argv[backend], out, backend, env, args.timeout_s)
        runs[backend], rows_by_backend[backend], instructions[backend] = read_run(
            out / backend, backend, expected, wall_ns, peaks,
        )
    require_equal("paired opcode row totals", rows_by_backend["full-gpu"], rows_by_backend["hybrid"])
    require_equal("paired segment boundaries", instructions["full-gpu"], instructions["hybrid"])
    write_json(out / "pair.json", {
        "paired_observations": 1, "proof_order": BACKENDS, "segment_max_memory_bytes": SEGMENT_LIMIT,
        "segment_count": len(instructions["full-gpu"]), "binary_opcode_rows": rows_by_backend["full-gpu"],
        "runs": runs,
    })
    print(f"Both proofs verified. Saved one paired observation in {out}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
