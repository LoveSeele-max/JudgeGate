# Frozen Test 回归报告

| 指标 | 20261214T091230Z_1749a73a792f_v3_crop_only | 20261214T091324Z_edebc00c73a0_v4_crop_metric |
|---|---:|---:|
| 版本 | v3_crop_only · Qwen/Qwen3.8-27B-FP8 · identity_v1 | v4_crop_metric · Qwen/Qwen3.8-27B-FP8 · identity_v1 |
| Prompt | "Does the Test image preserve the identity of the main subject in Reference? Use visible subject details. Return JSON with a boolean \"identity_preserved\" and a short nonempty text field \"evidence\"." | "Does the Test image preserve the identity of the main subject in Reference? Use visible subject details. Return JSON with a boolean \"identity_preserved\" and a short nonempty text field \"evidence\"." |
| 样本数 / 可评分 | 10 / 10 | 10 / 10 |
| Accuracy | 0.900 | 0.900 |
| Precision / PASS Recall / FAIL Recall / F1 | 0.667 / 1.000 / 0.875 / 0.800 | 0.667 / 1.000 / 0.875 / 0.800 |
| TP / TN / FP / FN | 2 / 7 / 1 / 0 | 2 / 7 / 1 / 0 |
| 标签正 / 负 | 2 / 8 | 2 / 8 |
| 未评分 / ERROR / 降级 | 0 / 0 / 0 | 0 / 0 / 0 |

## 回归账本

可比较 10 条，救回总数 0，改坏总数 0，共同错误 1，共同正确 9，净收益 0，新版严格成功 9/10。

纠正漏放 0，纠正误拦 0，新增误拦 0，新增漏放 0。

单边无有效输出 0 条，样本 ID 无。

| sample_id | 标签 | 肯定票 / 总票 | 旧预测 | 新预测 | 分类 | 未计分原因 |
|---|---:|---:|---:|---:|---|---|
| subjects2k_001686 | 1 | 6/7 | PASS | PASS | shared_correct | — |
| subjects2k_001780 | 1 | 5/5 | PASS | PASS | shared_correct | — |
| subjects2k_001831 | 0 | 1/7 | FAIL | FAIL | shared_correct | — |
| subjects2k_001889 | 0 | 0/3 | FAIL | FAIL | shared_correct | — |
| subjects2k_001941 | 0 | 0/3 | FAIL | FAIL | shared_correct | — |
| subjects2k_002018 | 0 | 0/5 | FAIL | FAIL | shared_correct | — |
| subjects2k_002130 | 0 | 0/3 | FAIL | FAIL | shared_correct | — |
| subjects2k_002164 | 0 | 0/5 | FAIL | FAIL | shared_correct | — |
| subjects2k_002219 | 0 | 1/7 | FAIL | FAIL | shared_correct | — |
| subjects2k_002239 | 0 | 0/4 | PASS | PASS | shared_error | — |
