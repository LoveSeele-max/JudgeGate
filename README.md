# JudgeGate

JudgeGate 计划用 Subjects2k 公开图对评测主体身份判断，并在工作台中回放证据、比较两次运行的误判。

- [总计划](PLAN.md)记录三周目标和交付内容。
- [Day 0 计划](plans/WEEK0_DAY0.md)记录如何用第一对公开图片验证服务器。
- [Day 0 报告](docs/DAY0_REPORT.md)记录真实视觉请求和标签对齐结果。[服务器说明](docs/SERVER_SETUP.md)提供复现命令。
- [目录结构说明](docs/目录结构.md)记录服务器文件布局和 Python 项目结构。

Python 源码放在 `src/judgegate/`，执行入口放在 `scripts/`。实验配置与提示词分别放在 `configs/` 和 `prompts/`，测试放在 `tests/`，探索笔记放在 `notebooks/`。

开发沿用已有 `.venv`。本机外部工作区为 `~/projects/JudgeGate-day0/`，存放图像、索引和实验产物。可通过 `.env.example` 中的 `JUDGEGATE_WORKSPACE` 配置工作区路径。模型继续使用现有 Hugging Face 缓存。
