#!/usr/bin/env python3
"""Run matched frozen-baseline and native-binary samples on one CUDA host."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GPU_MEMORY_COMMAND = [
    "nvidia-smi", "--query-gpu=timestamp,index,uuid,memory.used",
    "--format=csv,noheader,nounits",
]
GPU_SAMPLE_INTERVAL_S = 1


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_snapshot():
    paths = [
        REPO / "Cargo.toml", HERE / "Cargo.toml", HERE / "Cargo.lock",
        HERE / "guest.Cargo.lock", HERE / "source-inputs.json", HERE / "native-field.patch",
        HERE / "materialize.py", HERE / "build-guest.sh", HERE / "run-gpu.py",
        HERE / "rust-toolchain.toml", HERE / "work/source/materialized.json",
        *sorted((HERE / "src").rglob("*.rs")),
    ]
    for name in ("model", "macros", "guest", "extension"):
        crate = REPO / name
        paths += [crate / "Cargo.toml", *sorted((crate / "src").rglob("*.rs"))]
        if (crate / "build.rs").is_file():
            paths.append(crate / "build.rs")
    return {str(path.relative_to(REPO)): hash_file(path) for path in paths}


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def gather(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return {"command": command, "returncode": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def gpu_memory_summary(path):
    peaks = {}
    sample_rows = 0
    with path.open(newline="") as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        next(rows, None)  # Header written before launching nvidia-smi.
        for row in rows:
            if len(row) != 4:
                continue
            _, _, uuid, memory = row
            try:
                mib = int(memory)
            except ValueError:
                continue
            peaks[uuid] = max(mib, peaks.get(uuid, 0))
            sample_rows += 1
    return {
        "peak_gpu_memory_mib": max(peaks.values(), default=None),
        "peak_by_gpu_uuid_mib": peaks,
        "valid_sample_rows": sample_rows,
    }


def sample_gpu_memory(samples, log, env, stop, errors):
    while True:
        started = time.monotonic()
        try:
            subprocess.run(
                GPU_MEMORY_COMMAND, stdout=samples, stderr=log, env=env,
                stdin=subprocess.DEVNULL, timeout=5, check=True,
            )
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(str(error))
            print(error, file=log)
            return
        if stop.wait(max(0, GPU_SAMPLE_INTERVAL_S - (time.monotonic() - started))):
            return


def run_sample(command, env, log_path, csv_path, sampler_log_path):
    stop = threading.Event()
    sampler_errors = []
    with csv_path.open("x") as samples, sampler_log_path.open("x") as sampler_log:
        samples.write("timestamp,gpu_index,gpu_uuid,memory_used_mib\n")
        samples.flush()
        sampler = threading.Thread(
            target=sample_gpu_memory, args=(samples, sampler_log, env, stop, sampler_errors),
            name="nvidia-smi sampler",
        )
        sampler.start()
        try:
            with log_path.open("x") as log:
                start = time.perf_counter_ns()
                with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env) as child:
                    try:
                        _, status, usage = os.wait4(child.pid, 0)
                    except BaseException:
                        child.kill()
                        raise
                    child.returncode = os.waitstatus_to_exitcode(status)
                    elapsed = time.perf_counter_ns() - start
        finally:
            stop.set()
            sampler.join()

    return {
        "argv": command,
        "returncode": child.returncode,
        "process_wall_ns": elapsed,
        "process_user_cpu_s": usage.ru_utime,
        "process_system_cpu_s": usage.ru_stime,
        "process_max_rss_bytes": usage.ru_maxrss * (1024 if sys.platform.startswith("linux") else 1),
        "resource_source": "wait4 for the proof runner",
        "gpu_memory": {
            **gpu_memory_summary(csv_path),
            "command": GPU_MEMORY_COMMAND,
            "sample_interval_s": GPU_SAMPLE_INTERVAL_S,
            "csv": csv_path.name,
            "stderr_log": sampler_log_path.name,
            "errors": sampler_errors,
        },
    }


def app_flags(kind, pk, vk, exe, receipt):
    return [
        "--kind", kind, "--pk", str(pk), "--vk", str(vk),
        "--exe", str(exe), "--expected-exe", str(receipt),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--baseline-pk", type=Path, required=True)
    parser.add_argument("--baseline-vk", type=Path, required=True)
    parser.add_argument("--baseline-exe", type=Path, required=True)
    parser.add_argument("--baseline-expected-exe", type=Path, required=True)
    parser.add_argument("--binary-artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--controls", action="store_true", help="run original direct and ECDSA once each")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    binary = args.binary_artifacts
    apps = {
        "baseline": app_flags("baseline", args.baseline_pk, args.baseline_vk, args.baseline_exe, args.baseline_expected_exe),
        "binary": app_flags("binary", binary / "app.pk", binary / "app.vk",
                            binary / "guest.vmexe", binary / "expected-exe.json"),
    }
    subprocess.run(["python3", str(HERE / "materialize.py"), "--check"], check=True)
    args.out.mkdir()
    write(args.out / "sources.json", source_snapshot())
    env = {**os.environ, "RAYON_NUM_THREADS": "6"}
    write(args.out / "environment.json", {
        "platform": platform.uname()._asdict(),
        "gpu": gather(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pci.bus_id", "--format=csv"]),
        "cpu": gather(["lscpu"]),
        "rustc": gather(["rustc", "-vV"]),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "samples_per_aggregate": args.samples,
        "historical_rtx3090_app_prove_s": 208,
    })

    def run(label, kind, batch, case):
        print(f"{label}: {kind} {case} N{batch}", flush=True)
        output = args.out / label
        command = [str(args.runner.resolve()), "prove", *apps[kind], "--device", "cuda",
                   "--batch", str(batch), "--case", case, "--out", str(output)]
        process = run_sample(
            command, env, args.out / f"{label}.log", args.out / f"{label}-gpu-memory.csv",
            args.out / f"{label}-gpu-memory-stderr.log",
        )
        write(args.out / f"{label}-process.json", process)
        if process["returncode"]:
            raise SystemExit(f"{label} failed; see {args.out / (label + '.log')}")
        timing = json.loads((output / "timing.json").read_text())
        if timing["verified"] is not True:
            raise ValueError(f"{label} did not verify")
        return timing, process

    for kind in apps:
        run(f"warmup-{kind}", kind, 1, "aggregate-native")
    totals = {kind: [] for kind in apps}
    for sample in range(1, args.samples + 1):
        # Alternate order to reduce systematic warm/cold or drift effects.
        order = ("baseline", "binary") if sample % 2 else ("binary", "baseline")
        for kind in order:
            timing, process = run(f"n128-{kind}-{sample}", kind, 128, "aggregate-native")
            proving = timing["execution_and_proving"]
            phases = ("initial_memory_upload_ns", "preflight_ns", "full_trace_generation_ns",
                      "remaining_trace_generation_ns", "stark_prove_ns")
            hybrid = ("record_conversion_ns", "cpu_tracegen_ns", "row_to_column_ns",
                      "pre_upload_wait_ns", "completed_h2d_ns", "trace_bytes")
            totals[kind].append({
                "proving_wall_ns": proving["proving_wall_ns"],
                "setup_ns": timing["prover_setup_ns"],
                "meter_ns": proving["meter_ns"],
                "process_wall_ns": process["process_wall_ns"],
                "process_user_cpu_s": process["process_user_cpu_s"],
                "process_system_cpu_s": process["process_system_cpu_s"],
                "process_max_rss_bytes": process["process_max_rss_bytes"],
                "peak_gpu_memory_mib": process["gpu_memory"]["peak_gpu_memory_mib"],
                **{phase: sum(row[phase] for row in proving["segments"]) for phase in phases},
                **{field: sum(row[field] for row in proving["hybrid_chip_samples"]) for field in hybrid},
            })
    if args.controls:
        for case in ("direct", "ecdsa"):
            run(f"n128-baseline-{case}", "baseline", 128, case)
    summary = {}
    for kind, samples in totals.items():
        medians = {}
        for field in samples[0]:
            values = [row[field] for row in samples if row[field] is not None]
            medians[field] = statistics.median(values) if values else None
        summary[kind] = {"samples": samples, "medians": medians}
    write(args.out / "aggregate-summary.json", summary)


if __name__ == "__main__":
    main()
