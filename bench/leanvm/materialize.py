#!/usr/bin/env python3
"""Verify and copy the pinned LeanVM sources and the original benchmark inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
SOURCE = WORK / "source"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def destination(path):
    return f"v2-bench/{path}" if path.startswith("vendor/lean-sphincs/") else path


def verify(base, files):
    for name, expected in files.items():
        actual = sha(base / name)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}")


def materialize(baseline, manifest):
    if SOURCE.exists():
        raise FileExistsError(f"{SOURCE} already exists")
    if WORK.resolve() != WORK or SOURCE.resolve() != SOURCE:
        raise ValueError("work directory must be inside this benchmark checkout")
    verify(baseline, manifest["baseline_files"])
    WORK.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK, prefix="materialize-") as tmp:
        stage = Path(tmp) / "source"
        for name, expected in manifest["baseline_files"].items():
            out = stage / destination(name)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(baseline / name, out)
            verify(out.parent, {out.name: expected})
        subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(HERE / "native-field.patch")],
            cwd=stage,
            check=True,
        )
        # The guest workspace is always exactly five parents below the extension repo.
        lock = HERE / "guest.Cargo.lock"
        shutil.copyfile(lock, stage / "v2-bench/Cargo.lock")
        write_receipt(stage, manifest)
        stage.rename(SOURCE)


def metadata(manifest):
    return {
        "baseline_rev": manifest["baseline_rev"],
        "openvm_rev": manifest["openvm_rev"],
        "native_field_patch_sha256": sha(HERE / "native-field.patch"),
        "guest_lock_sha256": sha(HERE / "guest.Cargo.lock"),
    }


def expected_files(manifest):
    return {
        **{destination(name): digest for name, digest in manifest["baseline_files"].items()},
        **manifest["patched_files"],
        "v2-bench/Cargo.lock": sha(HERE / "guest.Cargo.lock"),
    }


def write_receipt(stage, manifest):
    receipt = metadata(manifest)
    receipt["files"] = expected_files(manifest)
    verify(stage, receipt["files"])
    (stage / "materialized.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", type=Path, help="read-only original repository path")
    mode.add_argument("--check", action="store_true", help="verify the materialized source")
    mode.add_argument("--list-baseline-files", action="store_true", help="print the archive input paths")
    args = parser.parse_args()
    manifest = json.loads((HERE / "source-inputs.json").read_text())
    if args.list_baseline_files:
        print("\n".join(manifest["baseline_files"]))
        return
    if args.check:
        receipt = json.loads((SOURCE / "materialized.json").read_text())
        for name, expected in metadata(manifest).items():
            if receipt[name] != expected:
                raise ValueError(f"stale materialization metadata for {name}")
        files = expected_files(manifest)
        if receipt["files"] != files:
            raise ValueError("materialized source receipt differs from the pinned manifest")
        verify(SOURCE, files)
    else:
        materialize(args.baseline.resolve(strict=True), manifest)
    print(f"Verified {len(manifest['baseline_files'])} baseline source and input files")


if __name__ == "__main__":
    main()
