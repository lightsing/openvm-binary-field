#!/usr/bin/env python3
"""Validate complete CUDA benchmark receipts and write an English results report."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
from urllib.parse import quote


HERE = Path(__file__).resolve().parent
LOCAL = HERE / "results/local"
REV = "15a7ab6baed03d75050dbef2bbad4b4e98fb8dba"
BASELINE_RECEIPT_SHA256 = "2dd139810f69600c89284b7ff55eb252dd2b5a7c85363125f87b9f12219b1e50"
APP_FIELDS = ("schema", "openvm_rev", "app_exe_commit", "app_pk_sha256", "app_vk_sha256", "exe_sha256")
BINARY_OPCODES = {4096: "k_mul", 4097: "k_setup", 4100: "e_mul", 4101: "e_setup", 4102: "e_mul_k"}
CONTROL_MODES = ("direct", "ecdsa")
AGGREGATE = "aggregate-native"
PAIRS = 3
NS = 1_000_000_000
SEGMENT_PHASES = {
    "initial_memory_upload_ns": "Initial memory transfer + Merkle tree construction",
    "preflight_ns": "CPU segment preflight",
    "full_trace_generation_ns": "Full trace generation",
    "remaining_trace_generation_ns": "Remaining trace generation",
    "stark_prove_ns": "Synchronized GPU STARK proving",
}
HYBRID_PHASES = {
    "record_conversion_ns": "Binary record conversion",
    "cpu_tracegen_ns": "Binary CPU trace fill",
    "row_to_column_ns": "Binary row-to-column transpose",
    "pre_upload_wait_ns": "Binary pre-upload stream wait",
    "completed_h2d_ns": "Binary completed host-to-device upload",
}
OUTER_PHASES = {
    "artifact_and_input_load_ns": "Artifact and input load",
    "prover_setup_ns": "Prover setup",
    "cpu_verify_and_bind_ns": "CPU verification and binding",
    "proof_save_and_hash_ns": "Proof save and hash",
}


def read_json(path):
    return json.loads(path.read_text())


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"{label}: bad SHA-256")


def number(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"{label}: bad metric {value!r}")
    return value


def metrics(record, fields):
    return {key: number(record[key], key) for key in fields}


def totals(records, fields):
    return {key: sum(number(row[key], key) for row in records) for key in fields}


def summarize(rows):
    result = {}
    for key in rows[0]:
        series = [row[key] for row in rows if row[key] is not None]
        result[key] = {
            "n": len(series),
            "median": statistics.median(series) if series else None,
            "min": min(series) if series else None,
            "max": max(series) if series else None,
        }
    return result


def frozen_inputs(batch):
    receipt = read_json(LOCAL / f"preflight-n{batch}.json")
    require(receipt["all_passed"] is True and receipt["batch"] == batch, "local frozen input receipt failed")
    return {
        row["name"]: (row["input_sha256"], row["result"]["output"])
        for row in receipt["cases"] if row["result"]["status"] == "success"
    }


def check_hybrid(kind, proving, segments, label):
    hybrid = proving["hybrid_chip_samples"]
    if kind == "baseline":
        require(not hybrid and not proving["binary_opcode_rows"], f"{label}: unexpected baseline binary work")
        require(all(s["full_trace_generation_ns"] == s["remaining_trace_generation_ns"] for s in segments),
                f"{label}: unexpected baseline trace split")
        return hybrid, 0
    expected_pairs = {(index, opcode) for index in range(len(segments)) for opcode in BINARY_OPCODES}
    actual_pairs = {(row["segment_index"], row["opcode"]) for row in hybrid}
    require(actual_pairs == expected_pairs and len(hybrid) == len(expected_pairs),
            f"{label}: incomplete or duplicate hybrid segment/opcode receipts")
    rows_by_opcode = dict.fromkeys(BINARY_OPCODES.values(), 0)
    active_by_segment = [0] * len(segments)
    for row in hybrid:
        used = number(row["rows_used"], "binary rows")
        rows_by_opcode[BINARY_OPCODES[row["opcode"]]] += used
        active_by_segment[row["segment_index"]] += used > 0
    require(rows_by_opcode == proving["binary_opcode_rows"], f"{label}: backend and metered binary rows differ")
    if label.startswith("n128"):
        expected_rows = read_json(LOCAL / "binary-meter-n128.json")["execution"]["binary_opcode_rows"]
        require(rows_by_opcode == expected_rows, f"{label}: differs from frozen N128 CPU opcode counts")
    total_hybrid_wall = 0
    for segment, active in zip(segments, active_by_segment, strict=True):
        intervals = segment["binary_chip_wall_intervals_ns"]
        wall = sum(number(duration, "binary chip duration") for duration in intervals)
        require(len(intervals) == active, f"{label}: binary timing span count disagrees with backend data")
        require(wall + segment["remaining_trace_generation_ns"] == segment["full_trace_generation_ns"],
                f"{label}: trace components do not match full trace time")
        total_hybrid_wall += wall
    return hybrid, total_hybrid_wall


def gpu_peaks(root, process, label):
    gpu = process["gpu_memory"]
    peaks = gpu["peak_by_gpu_uuid_mib"]
    peak = gpu["peak_gpu_memory_mib"]
    require(gpu["sample_interval_s"] == 1 and peak == max(peaks.values(), default=None),
            f"{label}: invalid GPU peak or sample interval")
    path = root / gpu["csv"]
    if path.is_file():
        with path.open(newline="") as stream:
            rows = csv.reader(stream, skipinitialspace=True)
            require(next(rows, None) == ["timestamp", "gpu_index", "gpu_uuid", "memory_used_mib"],
                    f"{label}: invalid GPU CSV header")
            actual = {}
            count = 0
            for row in rows:
                if len(row) != 4:
                    continue
                _, _, uuid, memory = row
                try:
                    mib = int(memory)
                except ValueError:
                    continue
                actual[uuid] = max(mib, actual.get(uuid, 0))
                count += 1
        require(actual == peaks and count == gpu["valid_sample_rows"], f"{label}: GPU CSV disagrees with process receipt")
    return peak, gpu["errors"], path.is_file(), sorted(peaks)


def load_run(root, label, kind, batch, case, inputs, receipt_path, receipt):
    timing_path = root / label / "timing.json"
    process_path = root / f"{label}-process.json"
    timing = read_json(timing_path)
    process = read_json(process_path)
    require(timing["verified"] is True and process["returncode"] == 0, f"{label}: proof run did not pass")
    require((timing["kind"], timing["batch"], timing["case"], timing["device"]) == (kind, batch, case, "cuda"),
            f"{label}: run metadata mismatch")
    flags = dict(zip(process["argv"][2::2], process["argv"][3::2], strict=True))
    require(process["argv"][1] == "prove" and
            (flags["--kind"], flags["--batch"], flags["--case"], flags["--device"], Path(flags["--out"]).name)
            == (kind, str(batch), case, "cuda", label), f"{label}: process command metadata mismatch")
    require((timing["openvm_rev"], timing["threads"], timing["segment_max_memory_bytes"], timing["app_security_bits"])
            == (REV, 6, 2 << 30, 100), f"{label}: OpenVM revision or proving configuration mismatch")
    input_sha, public_values = inputs[case]
    require(timing["input_sha256"] == input_sha and
            timing["expected_public_values"] == timing["actual_public_values"] == public_values,
            f"{label}: frozen input or public values mismatch")
    require(all(timing["known_executable"][key] == receipt[key] for key in APP_FIELDS) and
            timing["expected_exe_receipt_sha256"] == sha_file(receipt_path),
            f"{label}: known app key or executable commitment mismatch")

    for field in ("proof_sha256", "runner_sha256"):
        check_hash(timing[field], f"{label} {field}")
    require(type(timing["proof_bytes"]) is int and timing["proof_bytes"] > 0, f"{label}: invalid proof size")
    proof_path = timing_path.with_name("proof.bin")
    if proof_path.is_file():
        require(proof_path.stat().st_size == timing["proof_bytes"] and sha_file(proof_path) == timing["proof_sha256"],
                f"{label}: proof file size or hash mismatch")

    proving = timing["execution_and_proving"]
    segments = proving["segments"]
    require(len(segments) == proving["segment_count"] > 0 and
            all(s["segment"] == i and s["instructions"] > 0 for i, s in enumerate(segments)),
            f"{label}: invalid proof segment metadata")
    hybrid, binary_wall = check_hybrid(kind, proving, segments, label)
    peak, sampler_errors, csv_checked, gpu_uuids = gpu_peaks(root, process, label)
    data = {
        **metrics(timing, OUTER_PHASES),
        **metrics(proving, ("reset_ns", "meter_ns", "user_public_values_merkle_proof_ns", "proving_wall_ns")),
        **totals(segments, SEGMENT_PHASES),
        **totals(hybrid, (*HYBRID_PHASES, "trace_bytes")),
        **metrics(process, ("process_wall_ns", "process_user_cpu_s", "process_system_cpu_s", "process_max_rss_bytes")),
        "binary_chip_wall_ns": binary_wall,
        "binary_selected_substages_ns": sum(sum(row[key] for key in (
            "record_conversion_ns", "cpu_tracegen_ns", "row_to_column_ns", "completed_h2d_ns",
        )) for row in hybrid),
        "segment_count": proving["segment_count"],
        "rt_instructions": sum(s["instructions"] for s in segments),
        "proof_bytes": timing["proof_bytes"],
        "peak_gpu_memory_mib": peak,
    }
    if batch == 128 and case == AGGREGATE:
        meter = read_json(LOCAL / f"{kind}-meter-n128.json")["execution"]
        require(data["rt_instructions"] == meter["metered_instructions"],
                f"{label}: runtime instruction total differs from local N128 meter")
    data["avg_segment_stark_ns"] = data["stark_prove_ns"] / data["segment_count"]
    data["avg_segment_initial_memory_ns"] = data["initial_memory_upload_ns"] / data["segment_count"]
    stage_total = sum(data[key] for key in (
        "reset_ns", "meter_ns", "initial_memory_upload_ns", "preflight_ns",
        "full_trace_generation_ns", "stark_prove_ns", "user_public_values_merkle_proof_ns",
    ))
    data["unattributed_proving_wall_ns"] = data["proving_wall_ns"] - stage_total
    require(data["unattributed_proving_wall_ns"] >= 0, f"{label}: sum of exclusive phases exceeds prove wall")
    require(sum(data[key] for key in OUTER_PHASES) + data["proving_wall_ns"]
            <= timing["runner_wall_through_proof_save_ns"] <= data["process_wall_ns"],
            f"{label}: inconsistent runner or subprocess wall time")
    return {
        "label": label, "kind": kind, "batch": batch, "case": case, "metrics": data,
        "verified": True, "input_sha256": input_sha, "actual_public_values": public_values,
        "expected_exe_receipt_sha256": timing["expected_exe_receipt_sha256"],
        "app_exe_commit": receipt["app_exe_commit"], "app_pk_sha256": receipt["app_pk_sha256"],
        "app_vk_sha256": receipt["app_vk_sha256"], "exe_sha256": receipt["exe_sha256"],
        "runner_sha256": timing["runner_sha256"], "proof_sha256": timing["proof_sha256"],
        "timing_sha256": sha_file(timing_path), "process_receipt_sha256": sha_file(process_path),
        "proof_file_hash_checked": proof_path.is_file(), "gpu_csv_checked": csv_checked,
        "gpu_uuids": gpu_uuids, "sampler_errors": sampler_errors,
        "binary_opcode_rows": proving["binary_opcode_rows"], "hybrid_samples": len(hybrid),
    }


def load_native(path, public_values, expected_proof_hash):
    record = read_json(path)
    require((record["n"], record["threads"], record["security_bits"], record["log_inv_rate"], record["commitment"])
            == (128, 6, 125, 1, public_values), "native host settings or public commitment mismatch")
    rows = record["records"]
    require(len(rows) == 6 and all(row["index"] == i and row["warmup"] is (i == 0) for i, row in enumerate(rows)),
            "expected exactly one native warmup and five timed samples")
    proof_files = set()
    for row in rows:
        require(row["native_verified"] is True and row["adapter_verified"] is True and
                row["unique_claims"] == 128 and row["proof_sha256"] == expected_proof_hash and row["proof_bytes"] > 0,
                f"native sample {row['index']} differs from the frozen inner proof")
        proof = path.parent / row["proof_path"]
        if proof.is_file() and proof not in proof_files:
            require(proof.stat().st_size == row["proof_bytes"] and sha_file(proof) == expected_proof_hash,
                    "native proof file disagrees with its receipt")
            proof_files.add(proof)
    require(len({row["proof_bytes"] for row in rows}) == 1, "native proof sizes differ")
    phases = ("aggregate_s", "serialize_s", "native_verify_s")
    samples = [
        {**metrics(row, phases), "aggregate_and_serialize_s": row["aggregate_s"] + row["serialize_s"]}
        for row in rows[1:]
    ]
    return {
        "warmup": metrics(rows[0], phases), "samples": samples, "stats": summarize(samples),
        "cold_setup_s": number(record["cold_setup_s"], "cold native setup"),
        "proof_sha256": expected_proof_hash, "proof_bytes": rows[0]["proof_bytes"],
        "proof_file_hash_checked": bool(proof_files),
    }


def load_historical(path, inputs):
    rows = read_json(path)["outer"]
    by_mode = {row["mode"]: row for row in rows}
    require(len(rows) == len(by_mode) == 3 and set(by_mode) == {AGGREGATE, *CONTROL_MODES},
            "unexpected historical modes")
    for mode, row in by_mode.items():
        input_sha, output = inputs[mode]
        require(row["samples"] == 1 and row["input"]["sha256"] == input_sha and
                row["binding"]["expected_public_values"] == output and
                all(row["binding"][key] is True for key in ("verified", "exe_bound", "public_values_bound")),
                f"historical {mode} has a different input or unverified binding")
    return {mode: number(row["app_prove_s"], "historical app_prove_s") for mode, row in by_mode.items()}


def link(out, file, label):
    return f"[{label}]({quote(os.path.relpath(file.resolve(), out.resolve()))})"


def duration(ns):
    seconds = ns / NS
    return f"{seconds:,.6f}" if 0 < seconds < 0.001 else f"{seconds:,.3f}"


def sample_summary(stats, fmt=duration):
    if stats["n"] == 0:
        return "Unavailable"
    median = fmt(stats["median"])
    if stats["n"] == 1:
        return median
    return f"{median} [{fmt(stats['min'])}–{fmt(stats['max'])}]"


def integers(value):
    return f"{value:,.0f}"


def markdown_table(headers, rows, text_columns=1):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * text_columns + ["---:"] * (len(headers) - text_columns)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def render_report(args, report):
    stats = report["aggregate_stats"]
    base, binary = (stats[kind] for kind in ("baseline", "binary"))
    ratio = report["proving_wall_ratios"]
    native = report["native"]
    serial = report["serial"]
    gpu_root = args.gpu_results
    def renderer(file, label):
        return link(args.out, file, label)

    gpu, cpu = report["hardware"]["gpu"], report["hardware"]["cpu"]
    driver = report["hardware"]["driver_version"]
    container = report["hardware"]["container_image"]
    image_details = f"The container image was `{container}`. " if container else ""
    cuda_image_link = renderer(gpu_root.parent / "cuda-container.json", "CUDA container") + " · " if container else ""
    cpu_cells = report["cpu_metered_cells"]
    cpu_cell_reduction = 1 - cpu_cells["binary"] / cpu_cells["baseline"]
    groups = [base, binary, *(report["control_stats"][case] for case in CONTROL_MODES)]
    summary_fields = {
        "proving_wall_ns": ("App proving wall, s", duration),
        "process_wall_ns": ("Process wall including verification and save, s", duration),
        "cpu_verify_and_bind_ns": ("CPU verification and binding, s", duration),
        "segment_count": ("Segments", integers),
        "rt_instructions": ("Executed VM instructions", integers),
        "proof_bytes": ("App proof, bytes", integers),
        "peak_gpu_memory_mib": ("Peak sampled VRAM, MiB", integers),
        "process_max_rss_bytes": ("Peak process RSS, MiB", lambda n: f"{n / (1 << 20):,.1f}"),
        "process_user_cpu_s": ("Process user CPU, s", lambda n: f"{n:,.3f}"),
        "process_system_cpu_s": ("Process system CPU, s", lambda n: f"{n:,.3f}"),
    }
    phase_fields = {
        "reset_ns": "VM reset",
        "meter_ns": "Whole-guest metering",
        **SEGMENT_PHASES,
        "user_public_values_merkle_proof_ns": "Final public-values Merkle proof",
        "unattributed_proving_wall_ns": "Other App proving wall",
        **OUTER_PHASES,
    }
    extra_phases = {
        "binary_chip_wall_ns": "Binary-chip elapsed intervals",
        **HYBRID_PHASES,
        "binary_selected_substages_ns": "Conversion + CPU fill + transpose + completed H2D",
    }
    phase_savings = report["median_exclusive_phase_savings_ns"]
    leading = sorted(phase_savings, key=phase_savings.get, reverse=True)[:2]
    memory_source = (
        f"https://github.com/openvm-org/openvm/blob/{REV}/"
        "crates/vm/src/system/cuda/memory.rs#L77-L108"
    )
    lines = [
        "# LeanVM N128 binary-field proving on an RTX 3090",
        "",
        f"Over three N128 pairs, median App proving wall fell from **{duration(base['proving_wall_ns']['median'])} s** "
        f"to **{duration(binary['proving_wall_ns']['median'])} s**, a **{ratio['ratio_of_medians']:.2f}×** speedup "
        f"and **{100 * ratio['reduction_fraction']:.1f}%** reduction. Every measured proof and both warmups passed "
        "verification against the known App key, executable commitment, and expected public values.",
        "",
        f"Adding same-host inner generation and serialization gives **{serial['Binary aggregate']['total_s']:.3f} s** "
        f"for serial aggregate proving, **{serial['Binary aggregate']['vs_direct']:.2f}×** the "
        f"**{serial['Direct leanSPHINCS']['outer_s']:.3f} s** direct leanSPHINCS control.",
        "",
        f"All fresh outer runs used one host with an {gpu}, an {cpu}, and NVIDIA driver `{driver}`. "
        f"{image_details}The CUDA host runner was built with Rust `nightly-2026-01-18`. "
        "Both arms used the same runner, six threads, a 2 GiB segmentation threshold, and 100-bit App parameters. "
        f"OpenVM was pinned to `{REV}`. "
        + cuda_image_link + renderer(gpu_root / "environment.json", "Hardware and environment") + " · "
        + renderer(gpu_root / "sources.json", "Runner source receipt"),
        "",
        "The N128 workload authenticates 128 distinct, already-signed 32-byte prehashed messages using eight "
        "rotating `TESTONLY` keys per signature scheme. The ECDSA control recovers the signer through Alloy "
        "and compares the recovered address with the expected sender. Both aggregate variants use the same "
        "frozen N128 proof input and native Keccak-f path. The binary guest uses native K × K, E × E, and E × K. "
        "Squaring and fixed-operand Scaled multiplication run in software.",
        "",
        "## Fresh outer measurements",
        "",
        "Each aggregate column gives the median [min–max] across three alternating pairs. Direct leanSPHINCS "
        "and ECDSA each have one measured control on the original executable. The N1 warmups are listed in "
        "the run receipts and excluded from these summaries.",
        "",
        f"The local CPU meter counted {cpu_cells['baseline']:,} trace cells for the frozen aggregate and "
        f"{cpu_cells['binary']:,} for the binary guest, a {cpu_cell_reduction:.2%} reduction. "
        "Those counts follow the CPU cost model. GPU traces use their own padding and segment layout. "
        + renderer(HERE / "LOCAL-RESULTS.md", "CPU metering and correctness results"),
        "",
        *markdown_table(
            ["Metric", "Frozen aggregate", "Binary aggregate", "Direct leanSPHINCS", "ECDSA"],
            [[label, *(sample_summary(group[key], fmt) for group in groups)] for key, (label, fmt) in summary_fields.items()],
        ),
        "",
        f"The median within-pair App proving speedup was {ratio['paired']['median']:.2f}× "
        f"[{ratio['paired']['min']:.2f}–{ratio['paired']['max']:.2f}×]. App proving wall covers VM reset, "
        "execution metering, all continuation segment processing, and construction of the final public-values "
        "Merkle proof. Process wall also includes artifact loading, setup, CPU verification and binding, and saving "
        "the proof. VRAM is the whole-card peak sampled at 1 s intervals. CUDA activity can peak between samples.",
        "",
        "## App proving phases",
        "",
        "Times below are seconds. Each metric is summed within a run before computing median and range. "
        "Summing the independently computed medians of disjoint App proving phases can differ from the median "
        "App proving wall. Artifact loading, prover setup, verification, and proof saving have separate process timings. "
        f"The largest median phase savings were in **{phase_fields[leading[0]]}** "
        f"({duration(phase_savings[leading[0]])} s) and **{phase_fields[leading[1]]}** "
        f"({duration(phase_savings[leading[1]])} s).",
        "",
        *markdown_table(
            ["Phase", "Frozen aggregate", "Binary aggregate", "Direct leanSPHINCS", "ECDSA"],
            [[label, *(sample_summary(group[key]) for group in groups)] for key, label in phase_fields.items()],
        ),
        "",
        f"The raw key `initial_memory_upload_ns` charges both initial memory transfer and GPU Merkle "
        f"tree construction. The barrier waits for both operations. [Pinned OpenVM source]({memory_source})",
        "",
        "Synchronized GPU STARK proving is the host wall interval for `engine.prove` and its completion barrier. "
        "Initial-memory Merkle work and other trace generation have separate intervals. Remaining trace generation "
        "subtracts the synchronized binary-chip spans from full trace generation and includes other chips, "
        "framework overhead, and synchronization. In each run, full trace generation is the sum of remaining trace "
        "generation and binary-chip elapsed intervals. The binary subtimings below are inside those intervals.",
        "",
        f"The median segment count fell from {base['segment_count']['median']:,} to "
        f"{binary['segment_count']['median']:,}. The median run-level mean STARK time per segment was "
        f"{duration(base['avg_segment_stark_ns']['median'])} s on the frozen aggregate and "
        f"{duration(binary['avg_segment_stark_ns']['median'])} s on the binary aggregate. The equivalent "
        f"initialization means were {duration(base['avg_segment_initial_memory_ns']['median'])} s and "
        f"{duration(binary['avg_segment_initial_memory_ns']['median'])} s per segment.",
        "",
        *markdown_table(
            ["Binary chip timing", "Binary aggregate, s"],
            [[label, sample_summary(binary[key])] for key, label in extra_phases.items()],
        ),
        "",
        "Completed H2D includes allocation, staging, and waiting for completion on the shared stream. "
        "It measures the binary trace upload path separately from initial VM memory transfer. "
        "The named binary substeps are scope measurements inside the elapsed binary-chip intervals.",
        "",
        "## Same-host inner generation and serial sequencer cost",
        "",
        f"The native host generated and verified the same frozen {native['proof_bytes']:,}-byte LeanVM inner proof "
        "with 125-bit parameters using six threads. One warmup preceded five measured samples. "
        + renderer(args.native_host, "Native host receipts"),
        "",
        *markdown_table(
            ["Native inner stage", "Seconds"],
            [[label, sample_summary(native["stats"][key], lambda n: f"{n:,.6f}")]
             for key, label in (
                ("aggregate_s", "Aggregate proof generation"),
                ("serialize_s", "Proof serialization"),
                ("aggregate_and_serialize_s", "Generation + serialization per sample"),
                ("native_verify_s", "Native verification"),
             )] + [["Cold setup, one observation", f"{native['cold_setup_s']:,.6f}"]],
        ),
        "",
        "The serial model adds the median inner generation and serialization sum to the median outer App proving wall. "
        "Direct leanSPHINCS and ECDSA prove without a LeanVM inner proof. Cold setup, native verification, "
        "outer setup and verification, and proof saving are outside this serial model.",
        "",
        *markdown_table(["Fresh N128 path", "Inner, s", "Outer, s", "Serial total, s", "Relative to direct"],
            [[name, f"{row['inner_s']:.3f}", f"{row['outer_s']:.3f}", f"{row['total_s']:.3f}", f"{row['vs_direct']:.2f}×"]
            for name, row in serial.items()]),
        "",
        "## Historical RTX 3090 context",
        "",
        "On the earlier Xeon host, original App proving took "
        f"{report['historical_app_prove_s'][AGGREGATE]:g} s for native-Keccak-f aggregate, "
        f"{report['historical_app_prove_s']['direct']:g} s for direct leanSPHINCS, and "
        f"{report['historical_app_prove_s']['ecdsa']:g} s for ECDSA. These are single historical internal App timings "
        "from a different host and runner. The speedup above uses only the fresh matched pairs. "
        "The historical CLI wall timed proving and proof output with verification separate. "
        + renderer(args.historical_gpu, "Historical measurements"),
        "",
        "## Verification and run receipts",
        "",
        f"The analysis matched each receipt against its pre-frozen executable commitment and key hashes, the "
        "original input digest and public output, and the common runner hash. "
        f"The aggregate and direct cases returned `{report['aggregate_public_values']}`. "
        "The ECDSA control matched its own frozen output. The analysis checked per-segment phase "
        "accounting and binary rows. The timing receipts record SDK proof verification and carry the saved "
        "proof size and SHA-256 for all runs. [Analysis data](analysis.json)",
        "",
    ]
    remote = report["remote_verification"]
    if remote:
        lines.extend([
            f"A post-run host check rehashed all {remote['proofs_rehashed']} outer proofs and "
            f"{remote['source_files_rehashed']} measured source files. All {remote['fresh_inner_inputs_bound']} "
            "freshly generated inner inputs matched the decoded frozen N128 input. "
            + renderer(args.remote_verification, "Remote verification receipt"),
            "",
        ])
    if report["proof_files_checked"]:
        lines.extend([f"Rehashed {report['proof_files_checked']} available outer proof files against their receipts.", ""])
    if args.archive_receipt:
        archive_links = [renderer(args.archive_receipt, "Archive size and SHA-256 receipt")]
        if args.local_archive:
            archive_links.append(renderer(args.local_archive, "Local results archive"))
        lines.extend([
            "The separate archive contains the full proofs and input archives. The local archive path is a "
            "workspace artifact under the ignored `target/` directory. " + " · ".join(archive_links),
            "",
        ])
    if report["closeout"]:
        closeout = report["closeout"]
        lines.extend([
            f"The local download check rehashed all {closeout['outer_proofs_rehashed']} outer proofs, verified "
            f"{closeout['fresh_inner_proofs_and_inputs_verified']} fresh inner proof and input bindings, and "
            f"matched {closeout['measured_source_files_matched']} measured source files. "
            + renderer(args.download_verification, "Local download verification"),
            "",
        ])
        if cleanup := closeout.get("cleanup"):
            lines.extend([
                f"Vast confirmed instance `{cleanup['task_instance_id']}` absent at "
                f"`{cleanup['confirmed_absent_utc']}` after teardown. The account had no remaining instances "
                "at that check. " + renderer(args.cleanup_receipt, "Rental cleanup receipt"),
                "",
            ])
        if cost := closeout.get("cost"):
            lines.extend([
                "## Rental cost",
                "",
                f"Observed account credit decreased by **${cost['observed_credit_decrease_usd']:.6f}** between "
                "the pre-rental and post-cleanup readings. The final invoice was pending.",
                "",
                f"The elapsed-rate estimate was **${cost['elapsed_quote_estimate_usd']:.6f}** across "
                f"all {cost['rentals']} rentals, including two unsuccessful startup attempts and the "
                f"**${cost['completed_elapsed_quote_estimate_usd']:.6f}** estimate for the successful rental. "
                "The estimate uses elapsed time and hourly quotes including disk, before transfer charges or billing adjustments. "
                + renderer(args.cost_receipt, "Cost and estimate receipt"),
                "",
                "## Per-run receipts and backend logs",
                "",
            ])
    for row in report["runs"]:
        label = row["label"]
        lines.append(f"- {label} · " + renderer(gpu_root / label / "timing.json", "Timing and proof") +
                     " · " + renderer(gpu_root / f"{label}-process.json", "Process and GPU memory"))
    for path in args.backend_log:
        lines.append("- " + renderer(path, path.name))
    return "\n".join(lines) + "\n"


def check_launcher_summary(path, measured):
    if not path.is_file():
        return False
    original = read_json(path)
    require(set(original) == {"baseline", "binary"}, "unexpected launcher summary groups")
    for kind, group in original.items():
        rows = group["samples"]
        require(len(rows) == PAIRS, f"{kind}: launcher summary sample count mismatch")
        for i, summary in enumerate(rows, 1):
            raw = measured[f"n128-{kind}-{i}"]
            require(all(raw["prover_setup_ns" if key == "setup_ns" else key] == value
                        for key, value in summary.items()),
                    f"{kind} {i}: launcher summary disagrees with raw receipts")
        for key, median in group["medians"].items():
            available = [row[key] for row in rows if row[key] is not None]
            require(median == (statistics.median(available) if available else None),
                    f"{kind}: launcher median mismatch for {key}")
    return True


def check_proof_receipts(proof_records, runs):
    proof_checks = {row["run"]: row for row in proof_records}
    require(len(proof_records) == len(proof_checks) == len(runs) and
            set(proof_checks) == {row["label"] for row in runs},
            "proof rehash records do not match the complete run")
    for run in runs:
        check = proof_checks[run["label"]]
        require(check["verified"] is True and
                check["proof_sha256"] == run["proof_sha256"] and
                check["proof_bytes"] == run["metrics"]["proof_bytes"] and
                check["timing_sha256"] == run["timing_sha256"] and
                check["expected_public_values"] == run["actual_public_values"],
                f"{run['label']}: proof rehash disagrees with the copied receipt")
    return len(proof_checks)


def check_remote_verification(path, runs, native, source_count):
    if path is None:
        return None
    receipt = read_json(path)
    proof_count = check_proof_receipts(receipt["gpu_proofs"], runs)
    fresh = receipt["fresh_inner_records"]
    require(len(fresh) == 6 and all(r["index"] == i and r["warmup"] is (i == 0) and
            r["input_equal_as_json"] is True and r["proof_sha256"] == native["proof_sha256"]
            for i, r in enumerate(fresh)), "remote fresh inner input binding failed")
    for row in fresh:
        check_hash(row["native_input_sha256"], "fresh inner input")
    require(receipt["source_files_verified"] == source_count, "remote source rehash count mismatch")
    return {
        "proofs_rehashed": proof_count, "source_files_rehashed": source_count,
        "fresh_inner_inputs_bound": len(fresh), "receipt_sha256": sha_file(path),
        "checked_utc": receipt["checked_utc"],
    }


def check_closeout(args, runs, native, source_count):
    if args.download_verification is None:
        require(args.cleanup_receipt is None and args.local_archive is None and args.cost_receipt is None,
                "cleanup or local archive link requires download verification")
        return None
    require(args.archive_receipt is not None, "download verification requires the published archive receipt")
    downloaded = read_json(args.download_verification)
    published = read_json(args.archive_receipt)
    archive = downloaded["archive"]
    require(all(archive[key] == published[key] for key in ("archive", "bytes", "sha256")),
            "download archive does not match the published receipt")
    if args.local_archive:
        require(args.local_archive.name == archive["archive"] and args.local_archive.stat().st_size == archive["bytes"],
                "local archive name or size disagrees with the verified download")
    count = check_proof_receipts(downloaded["gpu_proofs_verified"], runs)
    require(downloaded["measured_source_files_match_local"] == source_count and
            downloaded["fresh_inner_proofs_and_inputs_verified"] == len(native["samples"]) + 1,
            "download verification coverage disagrees with the measured source or inner receipts")
    closeout = {
        "archive": archive, "download_verified_utc": downloaded["verified_utc"],
        "outer_proofs_rehashed": count,
        "measured_source_files_matched": source_count,
        "fresh_inner_proofs_and_inputs_verified": downloaded["fresh_inner_proofs_and_inputs_verified"],
        "download_verification_sha256": sha_file(args.download_verification),
    }
    if args.cleanup_receipt:
        cleanup = read_json(args.cleanup_receipt)
        require(cleanup["destroyed"] is True and cleanup["remaining_instance_ids"] == [] and
                cleanup["download_verification"] == args.download_verification.name and
                cleanup["confirmed_absent_utc"] > downloaded["verified_utc"],
                "rental cleanup receipt does not confirm post-download teardown")
        closeout["cleanup"] = cleanup
        closeout["cleanup_receipt_sha256"] = sha_file(args.cleanup_receipt)
    if args.cost_receipt:
        require("cleanup" in closeout, "cost receipt requires rental cleanup evidence")
        cost = read_json(args.cost_receipt)
        require(cost["all_task_instances_destroyed"] is True and cost["remaining_instance_ids"] == [],
                "cost receipt does not confirm all task rentals were removed")
        rentals = cost["instances"]
        completed = [row for row in rentals if row["result"] == "completed"]
        require(len({row["instance_id"] for row in rentals}) == len(rentals) == 3 and len(completed) == 1 and
                completed[0]["instance_id"] == cleanup["task_instance_id"] and
                completed[0]["confirmed_absent_utc"] == cleanup["confirmed_absent_utc"],
                "cost receipt does not match the benchmark rental cleanup")
        for row in rentals:
            estimate = number(row["elapsed_seconds"], "elapsed rental seconds") * \
                number(row["quoted_hourly_usd_including_disk"], "quoted rental rate") / 3600
            require(math.isclose(estimate, row["elapsed_time_quote_estimate_usd"], abs_tol=1e-12),
                    "rental elapsed-rate estimate mismatch")
        estimated_total = sum(row["elapsed_time_quote_estimate_usd"] for row in rentals)
        require(math.isclose(estimated_total, cost["elapsed_time_quote_estimate_usd"], abs_tol=1e-12),
                "cost receipt total disagrees with the rental estimates")
        closeout["cost"] = {
            "observed_credit_decrease_usd": number(cost["observed_account_credit_decrease_usd"], "observed credit change"),
            "elapsed_quote_estimate_usd": estimated_total,
            "completed_elapsed_quote_estimate_usd": completed[0]["elapsed_time_quote_estimate_usd"],
            "rentals": len(rentals),
            "observation_utc": cost["credit_observation_utc"],
            "receipt_sha256": sha_file(args.cost_receipt),
        }
    return closeout


def analyze(args):
    gpu = args.gpu_results
    n1, n128 = frozen_inputs(1), frozen_inputs(128)
    receipts = {"baseline": args.baseline_receipt, "binary": args.binary_receipt}
    require(sha_file(receipts["baseline"]) == BASELINE_RECEIPT_SHA256, "wrong frozen baseline executable receipt")
    known = {kind: read_json(path) for kind, path in receipts.items()}
    specs = [(f"warmup-{kind}", kind, 1, AGGREGATE) for kind in receipts]
    for pair in range(1, PAIRS + 1):
        order = ("baseline", "binary") if pair % 2 else ("binary", "baseline")
        specs.extend((f"n128-{kind}-{pair}", kind, 128, AGGREGATE) for kind in order)
    specs.extend((f"n128-baseline-{case}", "baseline", 128, case) for case in CONTROL_MODES)
    missing = [str(p) for label, _, _, _ in specs for p in (
        gpu / label / "timing.json", gpu / f"{label}-process.json",
    ) if not p.is_file()]
    require(not missing, "incomplete CUDA run. Missing receipts:\n" + "\n".join(missing))

    environment = read_json(gpu / "environment.json")
    require(environment["samples_per_aggregate"] == PAIRS, "unexpected GPU sample count")
    gpu_hardware = next(csv.DictReader(environment["gpu"]["stdout"].splitlines(), skipinitialspace=True))
    cuda_container_path = gpu.parent / "cuda-container.json"
    container = read_json(cuda_container_path)["container_image"] if cuda_container_path.is_file() else None
    cpu_hardware = next(line.split(":", 1)[1].strip() for line in environment["cpu"]["stdout"].splitlines()
                        if line.startswith("Model name:"))
    runs = [
        load_run(gpu, label, kind, batch, case, n1 if batch == 1 else n128, receipts[kind], known[kind])
        for label, kind, batch, case in specs
    ]
    require(len({row["runner_sha256"] for row in runs}) == 1, "GPU samples used different runners")
    require(len({uuid for row in runs for uuid in row["gpu_uuids"]}) <= 1,
            "GPU samples reported more than one physical GPU")
    measured = {row["label"]: row["metrics"] for row in runs if row["batch"] == 128}
    launcher_checked = check_launcher_summary(gpu / "aggregate-summary.json", measured)
    aggregate = {
        kind: summarize([measured[f"n128-{kind}-{i}"] for i in range(1, PAIRS + 1)])
        for kind in receipts
    }
    controls = {mode: summarize([measured[f"n128-baseline-{mode}"]]) for mode in CONTROL_MODES}
    paired = [
        {"speedup": measured[f"n128-baseline-{i}"]["proving_wall_ns"] / measured[f"n128-binary-{i}"]["proving_wall_ns"]}
        for i in range(1, PAIRS + 1)
    ]
    proof_hash = read_json(HERE / "source-inputs.json")["baseline_files"]["v2-bench/fixtures/aggregate128.proof"]
    native = load_native(args.native_host, n128[AGGREGATE][1], proof_hash)
    historical = load_historical(args.historical_gpu, n128)
    base, binary = (aggregate[kind]["proving_wall_ns"]["median"] for kind in receipts)
    inner_s = native["stats"]["aggregate_and_serialize_s"]["median"]
    direct_s, ecdsa_s = (controls[case]["proving_wall_ns"]["median"] / NS for case in CONTROL_MODES)
    serial = {}
    for name, inner, outer in (
        ("Frozen aggregate", inner_s, base / NS), ("Binary aggregate", inner_s, binary / NS),
        ("Direct leanSPHINCS", 0, direct_s), ("ECDSA", 0, ecdsa_s),
    ):
        serial[name] = {"inner_s": inner, "outer_s": outer, "total_s": inner + outer, "vs_direct": (inner + outer) / direct_s}
    exclusive = (
        "reset_ns", "meter_ns", "initial_memory_upload_ns", "preflight_ns", "full_trace_generation_ns",
        "stark_prove_ns", "user_public_values_merkle_proof_ns",
    )
    source_count = len(read_json(gpu / "sources.json"))
    return {
        "openvm_rev": REV, "hardware": {
            "gpu": gpu_hardware["name"], "cpu": cpu_hardware,
            "driver_version": gpu_hardware["driver_version"], "container_image": container,
            "host_toolchain": "nightly-2026-01-18",
        },
        "cpu_metered_cells": {
            kind: read_json(LOCAL / f"{kind}-meter-n128.json")["execution"]["metered_cells"]
            for kind in receipts
        },
        "runner_sha256": runs[0]["runner_sha256"], "runs": runs,
        "aggregate_public_values": n128[AGGREGATE][1],
        "native": native, "historical_app_prove_s": historical, "serial": serial,
        "aggregate_stats": aggregate, "control_stats": controls,
        "median_exclusive_phase_savings_ns": {
            key: aggregate["baseline"][key]["median"] - aggregate["binary"][key]["median"]
            for key in exclusive
        },
        "proving_wall_ratios": {
            "ratio_of_medians": base / binary, "reduction_fraction": 1 - binary / base,
            "individual_pairs": paired, "paired": summarize(paired)["speedup"],
        },
        "proof_files_checked": sum(row["proof_file_hash_checked"] for row in runs),
        "gpu_csv_files_checked": sum(row["gpu_csv_checked"] for row in runs),
        "launcher_summary_checked": launcher_checked,
        "remote_verification": check_remote_verification(
            args.remote_verification, runs, native, source_count,
        ),
        "closeout": check_closeout(args, runs, native, source_count),
        "evidence_sha256": {
            "environment": sha_file(gpu / "environment.json"), "runner_sources": sha_file(gpu / "sources.json"),
            "native_host": sha_file(args.native_host), "historical_gpu": sha_file(args.historical_gpu),
        },
        "backend_logs": [
            {"path": os.path.relpath(log.resolve(), args.out.resolve()), "sha256": sha_file(log)}
            for log in args.backend_log
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-results", type=Path, required=True)
    parser.add_argument("--native-host", type=Path, required=True)
    parser.add_argument("--baseline-receipt", type=Path, required=True)
    parser.add_argument("--binary-receipt", type=Path, default=LOCAL / "binary-expected-exe.json")
    parser.add_argument("--historical-gpu", type=Path, required=True)
    parser.add_argument("--backend-log", type=Path, action="append", default=[])
    parser.add_argument("--remote-verification", type=Path)
    parser.add_argument("--archive-receipt", type=Path)
    parser.add_argument("--download-verification", type=Path)
    parser.add_argument("--cleanup-receipt", type=Path)
    parser.add_argument("--cost-receipt", type=Path)
    parser.add_argument("--local-archive", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="report directory with unused result filenames")
    args = parser.parse_args()
    try:
        analysis = analyze(args)
        report = render_report(args, analysis)
        args.out.mkdir(exist_ok=True)
        output = {args.out / "analysis.json": json.dumps(analysis, indent=2) + "\n",
                  args.out / "REPORT.md": report}
        require(not any(path.exists() for path in output), "report output already exists")
        for path, content in output.items():
            with path.open("x") as stream:
                stream.write(content)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
