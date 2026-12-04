import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmark_v4_cpu"))
sys.path.insert(0, str(REPO / "history/analysis"))
import reproduce
from verify_originals import META, V2, export_originals, open_original


class ReplayLayoutTests(unittest.TestCase):
    def test_core_stages_only_offline_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = reproduce.setup(Path(tmp))
            self.assertEqual({p.name for p in (work / "vendor").iterdir()}, {"v2", "v3"})
            self.assertTrue((work / "integrity4.py").is_file())
            self.assertFalse((work / "agents_cpu.py").exists())
            self.assertFalse((work / "inputs").exists())
            self.assertFalse((work.parent / "baseline_inputs").exists())

    def test_full_seeds_only_inputs_in_the_distribution_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "checkout"
            code = base / reproduce.ROOT.name
            (code / "freeze").mkdir(parents=True)
            shutil.copy2(reproduce.ROOT / "freeze/Benchmark_v4_Preregistration.json", code / "freeze")
            for script in reproduce.ROOT.glob("*.py"):
                shutil.copy2(script, code)
            for name in ("v2", "v3", "native", "retailbench"):
                (code / "vendor" / name).mkdir(parents=True)
            (code / "inputs/retail").mkdir(parents=True)
            (code / "inputs/retail/tasks.json").write_text("stale local download")
            seed = code / "inputs/models.json"
            seed.write_bytes(b"[]")
            checksum = hashlib.sha256(seed.read_bytes()).hexdigest()
            (base / "SHA256SUMS").write_text(f"{checksum}  {code.name}/inputs/models.json\n")
            with patch.object(reproduce, "ROOT", code):
                work = reproduce.setup(Path(tmp) / "run", full=True)
            self.assertFalse((work / "inputs/retail/tasks.json").exists())
            self.assertEqual((work / "inputs/models.json").read_bytes(), seed.read_bytes())
            self.assertEqual({p.name for p in (work.parent / "baseline_inputs").iterdir()},
                             set(reproduce.BASELINE_ARCHIVES))

    def test_nested_and_standalone_v2_match_the_recorded_source(self):
        records = json.loads((META / "source_sha256.json").read_bytes())
        expected = next(r["sha256"] for r in records if r["name"] == V2)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            export_originals(target, [V2])
            export_originals(target, [V2])
            with open_original(V2, target) as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), expected)
            (target / V2).write_bytes(b"different contents")
            with self.assertRaisesRegex(ValueError, "Existing export differs"):
                export_originals(target, [V2])
            self.assertEqual((target / V2).read_bytes(), b"different contents")
