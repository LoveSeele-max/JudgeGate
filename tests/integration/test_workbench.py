import os
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from judgegate.metrics.evaluation import binary_metrics, compare_predictions
from judgegate.metrics.runs import complete_dev_runs, run_costs


WORKSPACE = Path(os.environ.get("JUDGEGATE_WORKSPACE", "~/projects/JudgeGate-day0")).expanduser()


@unittest.skipUnless((WORKSPACE / "db" / "judgegate.sqlite").is_file(), "real Dev workspace is unavailable")
class RealDevWorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_root = WORKSPACE / "datasets" / "subjects2k" / "week1"
        uri = f"{(WORKSPACE / 'db' / 'judgegate.sqlite').as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            cls.runs = complete_dev_runs(db, cls.data_root)
        cls.by_arm = {
            (run["snapshot"]["arm"], "strict" if "same specific subject" in run["snapshot"]["prompt"] else "base"): run
            for run in cls.runs
        }

    def test_four_complete_real_dev_runs_match_expected_scores_and_ledgers(self):
        self.assertEqual(len(self.runs), 4)
        v1 = self.by_arm[("v1_direct", "base")]
        v3 = self.by_arm[("v3_crop_only", "base")]
        v4 = self.by_arm[("v4_crop_metric", "base")]
        strict = self.by_arm[("v3_crop_only", "strict")]

        scores = [binary_metrics(run["rows"]) for run in (v1, v3, v4, strict)]
        self.assertEqual([score["accuracy"] for score in scores], [0.5, 0.6, 0.5, 0.5])
        self.assertEqual([score["scored"] for score in scores], [20, 20, 20, 20])
        self.assertEqual([score["fp"] for score in scores], [8, 6, 8, 4])
        self.assertEqual([score["fn"] for score in scores], [2, 2, 2, 6])

        v1_to_v3 = compare_predictions(v1["rows"], v3["rows"])["counts"]
        self.assertEqual((v1_to_v3["rescued_miss"], v1_to_v3["new_miss"], v1_to_v3["net_gain"]), (3, 1, 2))
        v3_to_v4 = compare_predictions(v3["rows"], v4["rows"])["counts"]
        self.assertEqual((v3_to_v4["rescued_miss"], v3_to_v4["new_miss"], v3_to_v4["net_gain"]), (0, 2, -2))
        v3_to_strict = compare_predictions(v3["rows"], strict["rows"])["counts"]
        self.assertEqual((v3_to_strict["rescued_miss"], v3_to_strict["new_false_reject"], v3_to_strict["net_gain"]), (2, 4, -2))

        costs = [run_costs(run["rows"]) for run in (v1, v3, v4, strict)]
        self.assertEqual([cost["requests"] for cost in costs], [18, 18, 18, 20])
        self.assertEqual([cost["judge_cache_hits"] for cost in costs], [2, 2, 2, 0])
        self.assertEqual([cost["tokens"] for cost in costs], [11453, 16172, 17027, 19340])

    def test_streamlit_app_loads_four_runs_and_comparison_controls(self):
        app_path = Path(__file__).resolve().parents[2] / "apps" / "workbench.py"
        database_stat_before = (WORKSPACE / "db" / "judgegate.sqlite").stat()
        with patch.dict(os.environ, {"JUDGEGATE_WORKSPACE": str(WORKSPACE)}):
            app = AppTest.from_file(str(app_path), default_timeout=30).run()
        database_stat_after = (WORKSPACE / "db" / "judgegate.sqlite").stat()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.tabs), 4)
        self.assertEqual(len(app.dataframe), 5)
        self.assertEqual((database_stat_after.st_size, database_stat_after.st_mtime_ns), (database_stat_before.st_size, database_stat_before.st_mtime_ns))
        baseline_picker = next(item for item in app.selectbox if item.label == "回归基线")
        candidate_picker = next(item for item in app.selectbox if item.label == "候选版本")
        self.assertEqual(len(baseline_picker.options), 4)
        self.assertEqual(len(candidate_picker.options), 4)
        self.assertEqual(sum(type(item).__name__ == "Image" for item in descendants(app.tabs[2])), 8)

        baseline_picker.set_value(self.by_arm[("v1_direct", "base")]["run_id"])
        candidate_picker.set_value(self.by_arm[("v3_crop_only", "base")]["run_id"])
        app.run()
        self.assertEqual(len(app.exception), 0)
        displayed_metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(displayed_metrics["救回总数"], "3")
        self.assertEqual(displayed_metrics["改坏总数"], "1")
        self.assertEqual(displayed_metrics["净收益"], "2")


def descendants(element):
    yield element
    children = getattr(element, "children", None)
    if isinstance(children, dict):
        children = children.values()
    if children:
        for child in children:
            yield from descendants(child)


if __name__ == "__main__":
    unittest.main()
