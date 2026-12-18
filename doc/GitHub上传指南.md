# GitHub 上传指南

仓库根目录应当是 `team_project/`，不要上传它的父目录。可直接使用同级的 `team_project_github.zip` 解压后的目录，它只含代码、文档、测试和汇总结果。

## 本地使用

1. 安装 `requirements.txt`，将课程五份 CSV 放进 `data/`。
2. 运行 `python -m unittest discover -s tests -v` 检查公共接口。
3. 运行 `python scripts/run_team_pipeline.py`，生成验证结果、运行日志和 `outputs/submission.csv`。
4. 在报告中引用 `doc/实验结果.md` 及 `doc/results/` 汇总，并填写真实组员姓名、学号与答辩安排。

## 通过网页上传

在自己的 GitHub 账户新建仓库，将干净压缩包解压后的文件上传到仓库根目录。网页上传可能跳过点文件，请确认 `.gitignore` 和 `.gitattributes` 也进入仓库。原始课程数据和 `outputs/submission.csv` 保留在本地。

## 通过 Git 命令上传

在项目目录执行以下命令。若目录已有 `.git`，省略 `git init`。将下方仓库地址替换为自己的地址；本项目尚未创建远程仓库或推送。

```powershell
git init -b main
git add .
git status --short
git diff --cached --stat
git commit -m "Complete rating prediction course pipeline"
git remote add origin https://github.com/YOUR_ACCOUNT/YOUR_REPOSITORY.git
git push -u origin main
```

`git status` 中应有 `src/`、`scripts/`、`tests/`、`doc/`、README 和依赖文件；不应有课程 CSV、评分预测明细、提交文件、虚拟环境或 Python 缓存。代码和文档中的路径默认相对项目目录，不依赖本机的桌面绝对路径。没有自动添加开源许可证，是否开放授权由小组自行决定。

## 提交前的人工事项

`doc/团队分工表.md` 使用 A/B/C 作为角色代号，请替换为真实成员姓名与学号，并确认答辩安排。`submission.csv` 可供课程平台提交；本工具没有代为上传 GitHub 或 Kaggle。
