import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from judgegate.demo import load_export


def demo_row(sample_id, label, prediction, evidence, request_count=1):
    status = "PASS" if prediction else "FAIL"
    return {
        "sample_id": sample_id, "status": status, "prediction": int(prediction),
        "evidence": evidence, "actual_arm": "v1_direct", "degraded": False,
        "cache_hit": False, "request_count": request_count, "label": label,
        "human_votes": [label], "num_human_votes": 1, "human_agreement": float(label),
        "missing_reason": None,
        "request": {
            "model": "fixture-model", "prompt": "Compare subjects", "images": [],
            "parameters": {"temperature": 0}, "actual_arm": "v1_direct", "tools": {},
        },
        "result": {"sample_id": sample_id, "status": status, "judgment": {
            "identity_preserved": bool(prediction), "evidence": evidence,
        }, "attempts": [{"elapsed_seconds": 0.01, "usage": {"total_tokens": 10}}]},
    }


class DemoWorkbenchTests(unittest.TestCase):
    @staticmethod
    def _select(elements, label):
        return next(item for item in elements if item.label == label)

    def test_custom_run_ids_render_without_workspace_or_model(self):
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory) / "demo.json"
            rows_old = [demo_row("custom_a", 1, True, "same subject"), demo_row("custom_b", 0, True, "similar object")]
            rows_new = [demo_row("custom_a", 1, True, "same subject"), demo_row("custom_b", 0, False, "different details")]
            export.write_text(json.dumps({
                "schema_version": 1, "mode": "historical_replay_demo",
                "source": {"dataset_revision": "fixture", "image_distribution": "excluded"},
                "runs": [
                    {"run_id": "custom-old-run", "split": "dev", "finished_at": "2026-01-01T00:00:00+00:00",
                     "snapshot": {"split": "dev", "arm": "v1_direct", "model": "fixture-model", "sample_ids": ["custom_a", "custom_b"]}, "rows": rows_old},
                    {"run_id": "custom-new-run", "split": "dev", "finished_at": "2026-01-01T00:01:00+00:00",
                     "snapshot": {"split": "dev", "arm": "v3_crop_only", "model": "fixture-model", "sample_ids": ["custom_a", "custom_b"]}, "rows": rows_new},
                ],
            }), encoding="utf-8")
            with patch.dict(os.environ, {"JUDGEGATE_DEMO": str(export)}, clear=False), \
                    patch("judgegate.storage.repository.open_database", side_effect=AssertionError("demo opened a database")):
                app = AppTest.from_file(str(Path(__file__).parents[2] / "apps/workbench.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("历史实验回放 / DEMO" in item.value for item in app.info))
            self.assertTrue(any("custom-old-run" in str(item.value) for item in app.dataframe))
            self.assertTrue(any("custom_b" in str(item.value) for item in app.dataframe))
            self.assertFalse(any(button.label in {"提交 Dev 重跑", "重试失败样本"} for button in app.button))

    def test_demo_loader_rejects_private_request_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({
                "schema_version": 1, "mode": "historical_replay_demo", "runs": [{
                    "run_id": "run", "split": "dev", "rows": [{
                        "sample_id": "a", "status": "PASS", "request": {"prompt": "/home/user/private"},
                    }],
                }],
            }))
            with self.assertRaisesRegex(ValueError, "private"):
                load_export(path)

    def test_real_demo_defaults_reset_filters_and_split_state(self):
        root = Path(__file__).resolve().parents[2]
        export = root / "demo" / "judgegate_demo.json"
        with patch.dict(os.environ, {"JUDGEGATE_DEMO": str(export), "JUDGEGATE_DEMO_EXPORT": ""}, clear=False):
            app = AppTest.from_file(str(root / "apps/workbench.py"), default_timeout=30).run()
            self.assertEqual(self._select(app.sidebar.selectbox, "回归基线").value, "20261213T075107Z_e38b51f8b14d_v1_direct")
            self.assertEqual(self._select(app.sidebar.selectbox, "候选版本").value, "20261213T075150Z_8a8b655e47ce_v3_crop_only")
            self.assertEqual((app.metric[0].value, app.metric[1].value, app.metric[2].value), ("3", "1", "2"))
            self.assertEqual(app.dataframe[2].value.shape[0], 20)
            self.assertIn("基础 Prompt 相同", app.code[0].value)

            self._select(app.sidebar.selectbox, "回归基线").set_value("20261213T075150Z_8a8b655e47ce_v3_crop_only")
            self._select(app.sidebar.selectbox, "候选版本").set_value("20261213T075323Z_3a15fd0d1a88_v4_crop_metric").run()
            self.assertEqual(app.dataframe[2].value.shape[0], 20)
            self.assertEqual((app.metric[0].value, app.metric[1].value, app.metric[2].value), ("0", "2", "-2"))

            self._select(app.sidebar.selectbox, "候选版本").set_value("20261213T094431Z_27cfd6b2a4af_v3_crop_only").run()
            self.assertEqual(app.dataframe[2].value.shape[0], 20)
            self.assertEqual((app.metric[0].value, app.metric[1].value, app.metric[2].value), ("2", "4", "-2"))
            self.assertIn("--- 20261213T075150Z_8a8b655e47ce_v3_crop_only", app.code[0].value)
            filter_box = next(item for item in app.multiselect if item.label == "误判与回归筛选")
            self.assertIn("新增误拦", filter_box.options)
            filter_box.set_value(["new_false_reject"]).run()
            self.assertEqual(app.dataframe[2].value.shape[0], 4)

            split_box = self._select(app.sidebar.selectbox, "数据划分")
            split_box.set_value("Frozen Test").run()
            self.assertEqual(app.dataframe[2].value.shape[0], 10)
            self.assertEqual(len(next(item for item in app.multiselect if item.label == "误判与回归筛选").value), 2)
