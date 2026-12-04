import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_agents import compare


class AgentComparisonTests(unittest.TestCase):
    def test_reordered_tasks_and_branch_specific_calls(self):
        def record(task, decision, calls):
            return dict(id=task, runs={"action": decision}, inferences=[
                dict(hash=key, messages=[key], options=["yes", "no"], letter=value) for key, value in calls
            ])

        original = [record("a", 1, [("shared", "A"), ("first-only", "B")]), record("b", 0, [("shared", "A")])]
        replay = [record("b", 0, [("shared", "A")]), record("a", 0, [("shared", "B"), ("second-only", "B")])]
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first", Path(folder) / "second"
            for path, rows in ((first, original), (second, replay)):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(compare(first, second), dict(tasks=2, changed_task_runs=1,
                             shared_same=1, shared_changed=1, archived_only=1, fresh_only=1))
            replay[1]["inferences"][0]["messages"] = ["different input"]
            second.write_text("".join(json.dumps(r) + "\n" for r in replay))
            with self.assertRaisesRegex(ValueError, "Different inputs"):
                compare(first, second)
