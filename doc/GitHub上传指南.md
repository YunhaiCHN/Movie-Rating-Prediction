# GitHub 上传指南

本仓库根目录已经按干净的 GitHub 工程结构整理完毕，原始数据 `data/*.csv`、缓存 `cache/`、临时文件与 `outputs/submission.csv` 均已通过 `.gitignore` 排除。

## 方式一：通过 Git 命令上传（推荐）

在仓库根目录执行以下命令，将仓库地址替换为你的 GitHub 仓库地址：

```powershell
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Complete movie rating prediction pipeline (val RMSE 0.8317)"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

执行 `git status --short` 时应看到：`src/`、`scripts/`、`tests/`、`doc/`、`data/README.md`、`outputs/.gitkeep`、`README.md`、`requirements*.txt`、`.gitignore` 和 `.gitattributes`；**不应**出现 `data/*.csv`、`outputs/submission.csv`、`cache/` 或 `__pycache__/`。

## 方式二：通过 GitHub 网页上传

在 GitHub 新建仓库后上传根目录内的代码、文档、图表与配置目录（注意网页上传可能会跳过 `.gitignore` 和 `.gitattributes` 等隐藏文件，建议手动确认已上传），不要上传 `data/*.csv`、`cache/` 和 `outputs/submission.csv`。

## 本地复现与提交提示

- 本地 Kaggle 提交文件位于 `outputs/submission.csv`（200,016 行，已通过完整性校验）。
- 克隆仓库后只需将课程 5 份原始 CSV 放入 `data/` 即可按 `README.md` 步骤完整复现。
