# 机器学习课程团队作业一：电影评分预测

本仓库实现偏置基线、基于残差的物品 KNN、截断 SVD 矩阵分解、用户/电影属性 Ridge 和训练内校准的加权融合。项目使用课程提供的 CSV；原始数据和生成结果均由 `.gitignore` 排除。

## 目录结构

```text
team_project/
├── doc/                         # 团队协作与分工
├── data/                        # 数据放置说明（原始 CSV 不上传）
├── outputs/                     # 本地生成的预测、指标和提交文件（忽略）
├── scripts/
│   ├── run_bias_baseline.py     # A：单独运行偏置基线
│   └── run_team_pipeline.py     # 统一验证、融合、诊断和测试集预测
├── src/
│   ├── data.py                  # 读数、共享切分、提交对齐
│   ├── metrics.py               # RMSE、用户历史/电影已见分组
│   └── models/                  # bias、item KNN、矩阵分解、属性 Ridge
├── tests/                       # 接口、冷启动、融合和提交对齐检查
├── A_HANDOFF.md
├── requirements.txt
└── README.md
```

## 环境与数据

本机已验证 Python 3.7.8、NumPy 1.21.6、pandas 1.3.5、SciPy 1.7.3、scikit-learn 1.0.2，完整版本记录见 `requirements-tested.txt`。新环境可使用 Python 3.10+ 与 `requirements.txt`，不同库版本可能产生小量数值差异。安装依赖：

```powershell
python -m pip install -r requirements.txt
```

将课程的 `train.csv`、`test.csv`、`users.csv`、`items.csv` 和 `sample_submission.csv` 放进 `data/`。脚本也兼容当前机器项目旁边的 `group_task1_rating_course/`。若放在其他位置，运行脚本时传入 `--data-dir "D:\\course_data"`。

## 一键运行

```powershell
python scripts/run_team_pipeline.py
```

快速只跑随机验证、融合和误差诊断，不拟合全量数据生成提交文件：

```powershell
python scripts/run_team_pipeline.py --skip-submission
```

结果写入 `outputs/`，主要文件为 `validation_rmse.csv`（单模型和融合对比）、`validation_ablation.csv`（逐个去掉基模型后重新拟合权重）、`validation_blend_weights.csv`、`validation_error_by_group.csv`、`validation_error_by_day.csv`、`time_validation_rmse.csv`、各模型验证预测和 `submission.csv`。`run.log`、`timings.csv` 和 `pipeline_summary.json` 记录运行过程、耗时、环境、超参数和输入 SHA-256。提交文件列为 `id,rating`，顺序按课程 `sample_submission.csv` 对齐且预测限制在 `[1,5]`。

`--skip-time` 可跳过额外时间压力测试；完整课程实验应使用不带跳过参数的默认命令。运行接口检查：

```powershell
python -m unittest discover -s tests -v
```

## 统一评估口径

主验证使用评分分层的随机 80/20 切分，seed=42。融合权重由主切分训练部分再留出的 12% 校准集拟合（评分分层，seed=2026），然后各基础模型在完整主训练分区上重新拟合，因此不会用主验证标签调权，且各模型使用相同训练量。权重非负且总和为 1，基础预测先裁剪到 `[1,5]`。全量训练和测试预测使用主验证流程中冻结的权重。

所有模型预测均遵循 `fit(train_ratings, users, items) -> self` 与 `predict(query, users, items) -> np.ndarray`，其中 `query` 含 `id,user_id,item_id,day`，不得将 `id` 作为特征。`day<=365` 训练、`day>365` 验证的结果是单独时间压力测试，不与随机验证混报；该测试重新在早期训练部分内部校准权重，晚期标签不会用于调权。两种验证的假设不同，随机分数不能代表严格时间外推性能。

详细方法、局限、实验数字和分工见 [方法与接口](doc/方法与接口.md)、[实验结果](doc/实验结果.md)、[团队分工表](doc/团队分工表.md)；其中 SVD 对缺失残差补零，是便于 CPU 复现的低秩近似，不等同于仅对已观测评分优化的 FunkSVD/ALS。

2026-12-18 本地完整运行：随机主验证加权融合 RMSE **0.871175**；时间压力加权融合 **0.914903**，该切分的等权平均为 **0.907292**。时间压力结果提示外推局限。生成 `submission.csv` 共 200,016 行；没有隐藏测试标签，不报告测试 RMSE。

完整运行后可独立审计所有预测和权重，并生成图表、刷新汇总与干净压缩包：

```powershell
python scripts/audit_results.py
python -m pip install -r requirements-report.txt
python scripts/plot_results.py
python scripts/prepare_github.py
```

默认 ZIP 生成在项目父目录 `team_project_github.zip`，不打包原始数据、逐行预测和缓存。图表使用 matplotlib，本机图表版本为 3.5.3。原始输出在 `outputs/`，发布用的汇总副本在 `doc/results/`。

## GitHub 上传

只从 `team_project/` 初始化或上传仓库，详细命令见 `doc/GitHub上传指南.md`。课程数据目录及 `outputs/` 的生成文件、模型缓存均已加入忽略规则。汇总结果和运行日志的发布副本在 `doc/results/`，保留复现证据而不包含原始样本或预测明细。代码已在本地准备，尚未向 GitHub 或 Kaggle 发布。
