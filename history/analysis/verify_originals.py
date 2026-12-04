"""Verify the ten source files, nested archives, and their published checksums."""
import argparse
import hashlib
import io
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = ROOT / "originals"
META = ROOT / "preservation"
V2 = "Benchmark_v2_Experiment_Results.zip"
V3 = "Benchmark_v3_Reproducibility.zip"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def open_original(name, directory=ORIGINALS):
    path = directory / name
    if name == V2 and not path.exists():
        with ZipFile(directory / V3) as parent:
            data = parent.read("baselines/" + V2)
        # Historical analyses seek inside the inner ZIP.
        with io.BytesIO(data) as stream:
            yield stream
    else:
        with path.open("rb") as stream:
            yield stream


def export_originals(directory, names):
    checks = {row["name"]: row["sha256"] for row in json.loads((META / "source_sha256.json").read_bytes())}
    if not names or set(names) - checks.keys():
        raise ValueError("Specify one or more filenames from preservation/source_sha256.json")
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        for name in dict.fromkeys(names):
            target = directory / name
            if target.exists():
                if sha256(target.read_bytes()) != checks[name]:
                    raise ValueError(f"Existing export differs: {name}")
                continue
            with open_original(name) as source:
                data = source.read()
            if sha256(data) != checks[name]:
                raise ValueError(f"Source changed: {name}")
            (Path(scratch) / name).write_bytes(data)
        for staged in Path(scratch).iterdir():
            staged.replace(directory / staged.name)


def inspect_archive(data, path, results):
    with ZipFile(io.BytesIO(data)) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"CRC failure in {path}/{bad}")
        files = [info.filename for info in archive.infolist() if not info.is_dir()]
        if len(files) != len(set(files)):
            raise ValueError(f"Duplicate archive members in {path}")
        checked = 0
        if "SHA256SUMS" in files:
            for line in archive.read("SHA256SUMS").decode().splitlines():
                checksum, name = line.split(maxsplit=1)
                if sha256(archive.read(name)) != checksum:
                    raise ValueError(f"SHA-256 mismatch in {path}/{name}")
                checked += 1
        results.append(dict(archive=path, members=len(files), published_hashes_checked=checked))
        for name in files:
            if name.endswith(".zip"):
                inspect_archive(archive.read(name), f"{path}!{name}", results)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--from-dir", type=Path, help="Copy exact originals on first creation")
    mode.add_argument("--export-to", type=Path, help="Write verified standalone copies to a directory")
    parser.add_argument("names", nargs="*", help="Source filenames to export")
    args = parser.parse_args()
    if args.export_to:
        export_originals(args.export_to, args.names)
        return
    if args.names:
        parser.error("Source filenames require --export-to")
    versions = json.loads((META / "source_versions.json").read_text())
    ORIGINALS.mkdir(exist_ok=True)
    if args.from_dir:
        for row in versions:
            source = args.from_dir / row["name"]
            target = ORIGINALS / row["name"]
            if source.is_file() and not target.exists():
                shutil.copyfile(source, target)
    records, checks = [], []
    for row in sorted(versions, key=lambda r: r["name"]):
        target = ORIGINALS / row["name"]
        with open_original(target.name) as stream:
            data = stream.read()
        if len(data) != row["size_bytes"]:
            raise ValueError(f"Source changed: {target.name}")
        if args.from_dir:
            with open_original(target.name, args.from_dir) as source:
                if source.read() != data:
                    raise ValueError(f"Source changed: {target.name}")
        records.append({"name": target.name, "sha256": sha256(data), "bytes": len(data)})
        if target.suffix == ".zip":
            inspect_archive(data, target.name, checks)
    if len(records) != 10:
        raise ValueError("Expected ten recorded source files")
    for name, obj in [("source_sha256.json", records), ("archive_checks.json", checks)]:
        dest = META / name
        serialization = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
        if dest.exists() and dest.read_text() != serialization:
            raise ValueError(f"Frozen manifest mismatch: {name}")
        if not dest.exists():
            if not args.from_dir:
                raise ValueError(f"Missing manifest: {name}")
            dest.write_text(serialization)
    print(f"Verified {len(records)} original files, {len(checks)} archive occurrences and "
          f"{sum(c['published_hashes_checked'] for c in checks)} embedded SHA-256 entries.")


if __name__ == "__main__":
    main()
