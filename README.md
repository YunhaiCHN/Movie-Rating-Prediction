# 机器学习课程团队作业一：电影评分预测

本项目实现了完整的电影评分预测与集成学习流水线，包含 9 类基础学习器（向量化偏置基线、时间/会话偏置、改进版物品 KNN+、用户 KNN+、闭式 EASE^R 自编码器、缺失补零截断 SVD、观测项加权正则化 WR-ALS、向量化增强属性 Ridge、纯内容冷启动 Ridge）以及 4 种融合/堆叠策略（等权平均、单纯形约束线性融合、Ridge 线性堆叠、上下文感知 `HistGradientBoostingRegressor` 残差堆叠）。原始数据与生成预测均由 `.gitignore` 排除。

## 相比初版的关键发现与改进

1. **修正验证切分以对齐真实测试集分布**：数据分析发现 `test.csv` 对全部 6,040 个用户均严格取按天排序后的最后约 20% 评分（`min(test.day) >= max(train.day)` 覆盖 6,040/6,040 用户；其中 71.8% 与用户最后训练日同日，28.2% 晚于最后训练日）。因此新增 **`user_temporal`**（按用户最后 20% 时间留出，训练内最后 15% 校准）作为主验证集，同时保留初版随机 80/20 (`validation`) 与全局时间压力测试 (`time_validation`, `day > 365`) 以便公平对比。
2. **修复 `ItemKNNModel` 缺失分母收缩并剔除负相关噪声**：增加 `beta=0.15` 置信度收缩与 `positive_only=True`，在 `user_temporal` 上将单模型 RMSE 从 `0.9011` 降至 **`0.8615`**（**-0.0396**）；在 `time_validation` 上从 `0.9766` 降至 **`0.9030`**（**-0.0736**）。
3. **补全经典推荐模型矩阵**：
   - 向量化 `BiasModel`（速度提升约 10–20 倍）。
   - 新增 `TemporalBiasModel`（捕获用户同日会话残差相关性 `r=0.221` 与重访日期回落偏移）。
   - 新增 `UserKNNModel`（用户协同过滤视角）。
   - 新增闭式 `EASEModel`（Steck 2019，残差空间岭回归物品自编码器，训练内无泄漏自动校准缩放系数 `gain`）。
   - 新增真正仅优化已观测评分的 `WRALSModel`（Zhou et al. 2008），弥补截断 SVD 缺失补零的局限。
   - 向量化并增强 `AttributeRidgeModel`（加入 `gender×genre`、`age_group×genre` 交互与年代特征），同时拆分纯内容 `content_ridge` 用于冷启动诊断。
4. **突破单纯形约束，实现残差堆叠与上下文 GBDT 堆叠**：
   - 线性 `ridge_stack` 允许负权重以抵消多个残差模型重复计入的 `bias`，在 `user_temporal` 上从单纯形融合 `0.855825` 骤降至 **`0.845543`**（**-0.0103**）。
   - 上下文感知 `gbdt_stack`（在 `blend` 残差上结合用户历史数、物品热度、是否冷启动、时间间隔、`same_day` 标记、KNN 权重和等特征训练 `HistGradientBoostingRegressor`）进一步降至 **`0.843462`**，并在 7 个日期分桶上全面优于单纯形融合与 Ridge 堆叠。

## 最新实验结果（2026-12-21）

| 模型 / 融合 | 主验证 `user_temporal` | 随机 80/20 `validation` | 时间外推 `time_validation` |
|---|---:|---:|---:|
| 初版最佳融合（基线参考） | — | 0.871175 | 0.914903 |
| 偏置基线 `bias` | 0.908071 | 0.909199 | 0.923144 |
| 时间/会话偏置 `temporal_bias` | 0.904527 | 0.913901 | 0.923226 |
| 物品近邻 `item_knn`（改进版） | **0.861515** | **0.860600** | 0.903034 |
| 用户近邻 `user_knn` | 0.879394 | 0.878001 | 0.909363 |
| 闭式自编码 `ease` | 0.866014 | 0.864536 | 0.905063 |
| 截断 SVD `matrix_factorization` | 0.890201 | 0.890464 | 0.913364 |
| 观测项加权 ALS `wr_als` | 0.861864 | 0.862353 | **0.895091** |
| 属性岭回归 `attribute_ridge` | 0.910660 | 0.911896 | 0.917238 |
| 纯内容岭回归 `content_ridge` | 1.071098 | 1.073818 | 1.051605 |
| 等权平均 `equal_average` | 0.880146 | 0.880625 | 0.901750 |
| 单纯形融合 `blend` | 0.855825 | 0.855134 | 0.893499 |
| 岭回归堆叠 `ridge_stack` | 0.845543 | 0.846392 | **0.888809** |
| **上下文 GBDT 堆叠 `gbdt_stack`** | **0.843462** | **0.844349** | 0.891485 |

最终按主验证 `user_temporal` 自动选择 `gbdt_stack` 全量重训并生成 `outputs/submission.csv`（200,016 行，范围 `[1, 5]`，无缺失或无穷值），并通过 `scripts/audit_results.py` 独立审计。详细分析见 [实验结果](doc/实验结果.md) 与 [方法与接口](doc/方法与接口.md)。

## 目录结构

```text
Movie-Rating-Prediction/
├── doc/                         # 实验结果、方法说明、分工表、图表与汇总副本
├── data/                        # 数据放置说明（原始 CSV 不上传）
├── outputs/                     # 本地生成的预测、指标和提交文件（忽略）
├── scripts/
│   ├── run_bias_baseline.py     # A：单独运行偏置基线
│   ├── run_team_pipeline.py     # 三切分统一验证、堆叠、消融与测试集预测
│   ├── audit_results.py         # 独立审计：防泄漏、RMSE 复算、提交对齐
│   ├── plot_results.py          # 生成对比图、消融图、会话对比图
│   └── prepare_github.py        # 整理发布汇总与源码压缩包
├── src/
│   ├── data.py                  # 读数、三套共享切分、提交对齐
│   ├── metrics.py               # RMSE、用户历史/电影已见分组诊断
│   ├── stacking.py              # 单纯形融合、Ridge 堆叠、上下文特征与 GBDT 堆叠
│   └── models/                  # 9 类基础学习器实现
├── tests/                       # 接口、冷启动、时间切分、堆叠特征与提交对齐单测
├── A_HANDOFF.md
├── requirements.txt
└── README.md
```

## 快速运行

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_team_pipeline.py
python scripts/audit_results.py
python -m pip install -r requirements-report.txt
python scripts/plot_results.py
```

可选参数：`--skip-random`、`--skip-time`、`--skip-submission`、`--data-dir`。本机已验证环境：Python 3.10.6、NumPy 1.26.4、pandas 2.3.0、SciPy 1.15.3、scikit-learn 1.5.1；初版兼容记录见 `requirements-tested.txt`。

## 协作与上传

`doc/团队分工表.md` 使用 A/B/C 作为角色代号，提交课程材料前请替换为真实姓名和学号。GitHub 上传方法见 [GitHub 上传指南](doc/GitHub上传指南.md)。
