# 本地数据目录

将课程的 `train.csv`、`test.csv`、`users.csv`、`items.csv`、`sample_submission.csv` 放在这里，运行 `python scripts/run_team_pipeline.py`。脚本优先读本目录，若没有 `train.csv` 则尝试项目旁边的 `group_task1_rating_course/`；也可以显式传入 `--data-dir`。

CSV 数据被 `.gitignore` 排除，发布仓库时仅保留本说明。原始 CSV 应保持不变，不要为不同模型分别打乱、重编号或切分。
