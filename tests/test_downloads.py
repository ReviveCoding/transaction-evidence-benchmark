import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark_v4_cpu"))
import prepare_public


class DownloadTests(unittest.TestCase):
    def test_sha256_download_streams_once_and_a_warm_cache_needs_no_network(self):
        payload = b"abc" * 500000
        expected = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            with patch.object(prepare_public, "urlopen", return_value=io.BytesIO(payload)), \
                    patch.object(prepare_public, "file_checksum", side_effect=AssertionError("reread download")):
                prepare_public.fetch("https://example.org/model", path, expected)
            with patch.object(prepare_public, "urlopen", side_effect=AssertionError("cache miss")):
                self.assertEqual(prepare_public.fetch("https://example.org/model", path, expected), path)
            self.assertEqual(path.read_bytes(), payload)

    def test_failed_retries_leave_no_partial_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input"
            with patch.object(prepare_public, "urlopen", side_effect=lambda *a, **kw: io.BytesIO(b"bad")), \
                    patch.object(prepare_public.time, "sleep"), self.assertRaises(ValueError):
                prepare_public.fetch("https://example.org/input", path, hashlib.sha256(b"correct").hexdigest())
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_previous_run_supplies_independent_verified_copies(self):
        payload = b"abc\x00"
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path(tmp) / "old"
            root = Path(tmp) / "new/benchmark_v4_cpu"
            for relative, expected, git_blob in (
                ("benchmark_v4_runtime/model", hashlib.sha256(payload).hexdigest(), False),
                ("benchmark_v4_cpu/inputs/webshop/task", hashlib.sha1(b"blob 4\x00" + payload).hexdigest(), True),
            ):
                source = previous / relative
                source.parent.mkdir(parents=True)
                source.write_bytes(payload)
                dest = root.parent / relative
                with patch.object(prepare_public, "ROOT", root), patch.dict(os.environ, TEB_REUSE_INPUTS=str(previous)), \
                        patch.object(prepare_public, "urlopen", side_effect=AssertionError("network request")):
                    prepare_public.fetch("https://example.org/file", dest, expected, git_blob)
                source.write_bytes(b"overwritten after replay")
                self.assertEqual(dest.read_bytes(), payload)

    def test_unverified_missing_and_damaged_inputs_are_fetched(self):
        payload = b"pinned input"
        checksum = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            previous = Path(tmp) / "old"
            root = Path(tmp) / "new/benchmark_v4_cpu"
            for name, old, expected in (("missing", None, checksum), ("damaged", b"wrong", checksum),
                                        ("unchecked", b"untrusted", None)):
                source = previous / "benchmark_v4_runtime" / name
                if old is not None:
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_bytes(old)
                dest = root.parent / "benchmark_v4_runtime" / name
                with patch.object(prepare_public, "ROOT", root), patch.dict(os.environ, TEB_REUSE_INPUTS=str(previous)), \
                        patch.object(prepare_public, "urlopen", return_value=io.BytesIO(payload)) as network:
                    prepare_public.fetch("https://example.org/file", dest, expected)
                network.assert_called_once()
                self.assertEqual(dest.read_bytes(), payload)
                if old is not None:
                    self.assertEqual(source.read_bytes(), old)

    def test_retail_checksums_match_the_published_inputs(self):
        raw = json.loads((prepare_public.ROOT / "results/runtime_and_provenance.json").read_bytes())["raw_input_sha256"]
        self.assertEqual(prepare_public.RETAIL_SHA256,
                         {Path(name).name: digest for name, digest in raw.items() if name.startswith("inputs/retail/")})

    def test_git_blob_digest_includes_binary_size(self):
        payload = b"ab\x00c"
        expected = hashlib.sha1(b"blob 4\x00" + payload).hexdigest()
        with tempfile.TemporaryDirectory() as folder, patch.object(prepare_public, "urlopen", return_value=io.BytesIO(payload)):
            path = Path(folder) / "input"
            prepare_public.fetch("https://example.org/input", path, expected, git_blob=True)
            self.assertEqual(path.read_bytes(), payload)
