"""Verify the ten source files, nested archives, and their published checksums."""
import argparse
import hashlib
import io
import json
import shutil
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ORIGINALS = ROOT / "originals"
META = ROOT / "preservation"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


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
    parser.add_argument("--from-dir", type=Path, help="Copy exact originals on first creation")
    args = parser.parse_args()
    versions = json.loads((META / "source_versions.json").read_text())
    ORIGINALS.mkdir(exist_ok=True)
    records, checks = [], []
    for row in sorted(versions, key=lambda r: r["name"]):
        target = ORIGINALS / row["name"]
        if args.from_dir and not target.exists():
            shutil.copyfile(args.from_dir / row["name"], target)
        data = target.read_bytes()
        if len(data) != row["size_bytes"] or (args.from_dir and data != (args.from_dir / row["name"]).read_bytes()):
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
