import hashlib
import io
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

    def test_git_blob_digest_includes_binary_size(self):
        payload = b"ab\x00c"
        expected = hashlib.sha1(b"blob 4\x00" + payload).hexdigest()
        with tempfile.TemporaryDirectory() as folder, patch.object(prepare_public, "urlopen", return_value=io.BytesIO(payload)):
            path = Path(folder) / "input"
            prepare_public.fetch("https://example.org/input", path, expected, git_blob=True)
            self.assertEqual(path.read_bytes(), payload)
