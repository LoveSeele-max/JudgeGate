import json
import tempfile
import unittest
from pathlib import Path

from judgegate.metrics.evaluation import (
    align_predictions,
    binary_metrics,
    compare_predictions,
    load_external_labels,
)


class EvaluationTests(unittest.TestCase):
    def test_aligns_by_id_and_retains_missing_label_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            labels_path = Path(directory) / "labels.jsonl"
            labels_path.write_text(
                json.dumps({"sample_id": "b", "binary_label": 0, "human_votes": [1, 0], "num_human_votes": 2}) + "\n",
                encoding="utf-8",
            )
            labels = load_external_labels(labels_path)
        rows = align_predictions({"a": {"prediction": 1}, "b": {"prediction": 0}}, labels)
        self.assertEqual(rows[0]["missing_reason"], "missing_external_label")
        self.assertEqual(rows[1]["label"], 0)
        self.assertEqual(rows[1]["human_votes"], [1, 0])

    def test_regression_ledger_matches_protocol_boundaries(self):
        old = [
            row("a", 0, 1), row("b", 1, 1), row("c", 0, 1),
            row("d", 1, 1), row("e", 0, None),
        ]
        new = [
            row("a", 0, 0), row("b", 1, 0), row("c", 0, 1),
            row("d", 1, 1, degraded=True), row("e", 0, 0),
        ]
        report = compare_predictions(old, new)
        self.assertEqual(report["counts"]["comparable"], 4)
        self.assertEqual(report["counts"]["rescued_miss"], 1)
        self.assertEqual(report["counts"]["new_false_reject"], 1)
        self.assertEqual(report["counts"]["shared_error"], 1)
        self.assertEqual(report["counts"]["shared_correct"], 1)
        self.assertEqual(report["counts"]["net_gain"], 0)
        self.assertEqual(report["counts"]["strict_new_success"], 2)
        self.assertEqual(report["counts"]["old_error"], 1)

    def test_binary_metrics_handles_empty_and_one_class_inputs(self):
        empty = binary_metrics([])
        self.assertIsNone(empty["accuracy"])
        one_class = binary_metrics([row("a", 0, 0), row("b", 0, 1)])
        self.assertEqual((one_class["tn"], one_class["fp"]), (1, 1))
        self.assertEqual(one_class["recall"], 0)
        self.assertEqual(one_class["fail_recall"], 0.5)

    def test_duplicate_labels_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.jsonl"
            line = json.dumps({"sample_id": "same", "binary_label": 1}) + "\n"
            path.write_text(line + line, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate sample ID"):
                load_external_labels(path)

    def test_prediction_id_duplicates_and_label_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate sample IDs"):
            compare_predictions([row("a", 1, 1), row("a", 1, 0)], [])
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            compare_predictions([row("a", 1, 1)], [row("a", 0, 1)])


def row(sample_id, label, prediction, degraded=False):
    return {"sample_id": sample_id, "label": label, "prediction": prediction, "status": "ERROR" if prediction is None else "PASS", "degraded": degraded}


if __name__ == "__main__":
    unittest.main()
