# 机器学习课程团队作业一：电影评分预测

本项目实现了完整的电影评分预测与集成学习流水线，包含 **8 类异构基础学习器**（覆盖偏置基线、Slope One、UserKNN、ItemKNN、闭式隐式增强 EASE^R、加权正则化矩阵分解 WR-ALS、纯表格时序 GBDT、单一深度推荐模型 Meta-SVD++）以及多种无偏融合策略（等权平均、NNLS 非负加权、Ridge 线性堆叠、上下文感知 Level-2 GBDT 堆叠及混合堆叠）。原始数据、预测缓存与提交文件均由 `.gitignore` 排除。

## 核心数据发现与建模策略

1. **按用户 80/20 严格时间划分对齐真实测试集**：探索性分析发现 `test.csv` 对全部 6,040 名用户均取按 `day` 排序后的最后约 20% 评分（`test_min_day >= train_max_day` 覆盖 6,040/6,040 用户，测试条数与 `round(0.2 * total)` 100% 一致；含 39 部 / 54 条冷启动电影）。因此在 `train.csv` 内复刻同样划分构建验证集（`inner_train=640,166`, `inner_val=160,027`，含 40 部 / 45 条冷启动电影），并在 `inner_val` 上以 `user_id` 分组执行 **5 折 `GroupKFold`** 评估全部融合与消融实验。
2. **显式/隐式与多范式互补**：
   - **Bias Baseline**：交替正则化 `μ + b_u + b_i` + 题材/年份 Ridge 内容先验，提升冷启动与低频电影鲁棒性。
   - **Weighted Slope One**：残差空间稀疏偏差矩阵协同过滤。
   - **UserKNN / ItemKNN**：偏置残差空间收缩余弦相似度，ItemKNN 采用全范数余弦 + 幂次加权正向 Top-35 近邻。
   - **EASE^R (Implicit)**：联合残差与二值隐式历史 `[R, wB]` 闭式求解（`2×2` Schur 补双零对角约束）+ 稀疏衰减重标定与活跃度幂次缩放。
   - **WR-ALS (MF)**：仅优化已观测评分的加权正则化交替最小二乘（`rank=24`, `reg_f0=1.5`, 5 种子均值），禁用 BLAS 线程争抢实现 33× 加速。
   - **GBDT (`HistGradientBoostingRegressor`)**：纯表格特征（零 CF 输入），融合用户/电影属性、18 类多热题材、`day_gap`、用户近期残差漂移与 5 折 OOF 交叉统计。
   - **Meta-SVD++ (Neural, 唯一深度模型)**：PyTorch 用户批处理 `EmbeddingBag` 实现 SVD++ 隐式反馈 + 元数据投影与残差 MLP，采用显式 Koren L2 目标与短程余弦退火（5 种子均值）。
3. **残差放大堆叠与上下文感知融合**：
   - `Ridge` 线性堆叠允许负权重（给 `Bias Baseline` 分配 **`-0.5005`**），自动抵消冗余基线并将多模型残差信号放大约 `1.5×`，同时用截距 `-0.1574` 校准时间漂移（OOF RMSE **`0.833377`**）。
   - 上下文感知 Level-2 GBDT 进一步引入 `p_m - p_bias`、模型分歧度、活跃度、冷启动标记与 `day_gap` 时序特征，混合融合达到 **`0.831748`**（较最佳单模型再降 **`-0.014232`**）。

## 最新实验结果（验证集）

| 模型 / 融合方法 | Val RMSE | Val MAE | 说明 |
| --- | ---: | ---: | --- |
| Global Mean | 1.110067 | — | 全局均值基线 |
| Bias Baseline | 0.907497 | 0.715921 | 正则偏置 + 类型/年份 Ridge 先验 |
| Weighted Slope One | 0.900945 | 0.709906 | 稀疏残差偏差矩阵 CF |
| UserKNN | 0.874156 | 0.682346 | 显著性加权正向 Top-40 近邻 |
| GBDT (HistGBM) | 0.872746 | 0.685619 | 纯表格属性/时序/5 折 OOF 统计 |
| EASE^R (Implicit) | 0.869892 | 0.678482 | 闭式隐式增强线性自编码器 |
| WR-ALS (MF) | 0.857993 | 0.674892 | 加权正则化 ALS（5 种子均值） |
| ItemKNN | 0.855102 | 0.666597 | 残差全范数余弦正向 Top-35 近邻 |
| Meta-SVD++ (Neural) | 0.845979 | 0.664915 | PyTorch 显式 L2 SVD++（唯一深度模型，5 种子） |
| Equal Average | 0.857302 | 0.674278 | 8 模型等权平均 |
| NNLS Weighted Avg | 0.839758 | 0.659329 | 非负单纯形加权平均 |
| Ridge Linear Stack | 0.833377 | 0.652007 | 5 折 User-GroupKFold（`α=1.0`） |
| Context-Aware GBDT Stack | 0.832088 | 0.652100 | 含 `p_m - p_bias` 与上下文特征 |
| **Hybrid Ridge + GBDT Stack (`a=0.70`)** | **0.831748** | **0.651629** | **最终提交策略（较最佳单模型 -0.014232）** |

全量 800,193 条训练数据重训后已生成并校验 `outputs/submission.csv`（200,016 行，范围 `[1.0, 5.0]`，0 NaN，均值 `3.44462`）。详细消融实验、冷启动分析与图表见 [实验结果](doc/实验结果.md)。

## 目录结构

```text
Movie-Rating-Prediction/
├── doc/                         # 实验报告、分析图表、汇总 CSV/JSON 与日志
│   ├── figures/                 # 6 张分析图表
│   ├── results/                 # 指标汇总与运行日志
│   ├── 实验结果.md
│   └── GitHub上传指南.md
├── data/                        # 数据放置说明（原始 CSV 不上传）
├── outputs/                     # 本地生成的最终 submission.csv 与运行日志（忽略）
├── cache/                       # 本地预测缓存（忽略）
├── scripts/
│   ├── eda.py                   # 基础探索性分析
│   ├── eda_temporal.py          # 按用户时间划分与漂移分析
│   ├── run_ensemble_and_eval.py # 5 折用户级 GroupKFold 融合、消融、误差分析与绘图
│   ├── run_full_and_submit.py   # 全量重训 8 类模型并生成/校验 outputs/submission.csv
│   └── verify_submission.py     # 提交文件完整性、冷启动与分布检查
├── src/
│   ├── utils.py                 # 读数、时间切分、偏置/内容先验、指标与日志工具
│   └── models/                  # 8 类基学习器实现与调优脚本
├── tests/
│   └── test_contracts.py        # 切分规则、指标、冷启动与接口单元测试
├── requirements.txt
├── requirements-report.txt
├── requirements-tested.txt
├── .gitignore
├── .gitattributes
└── README.md
```

## 快速运行

```powershell
python -m pip install -r requirements-report.txt
python -m unittest discover -s tests -v

# 1. 探索性数据分析（可选）
python scripts/eda.py
python scripts/eda_temporal.py

# 2. 训练与验证各基础模型（生成 cache/*_val.npy 与 *_meta.json）
python src/models/bias.py
python src/models/slope_one.py
python src/models/user_knn.py
python src/models/item_knn_v2.py
python src/models/ease.py
python src/models/als_mf_v2.py
python src/models/gbdt.py
python src/models/svdpp_v3.py

# 3. 融合、消融、分层误差分析与绘图
python scripts/run_ensemble_and_eval.py

# 4. 全量重训并生成/校验 outputs/submission.csv
python scripts/run_full_and_submit.py
python scripts/verify_submission.py
```

本机已验证环境：`Python 3.10.6`、`NumPy 1.26.4`、`pandas 2.3.0`、`SciPy 1.15.3`、`scikit-learn 1.5.1`、`PyTorch 2.14.1+cpu`、`matplotlib 3.10.0`（完整冻结清单见 `requirements-tested.txt`）。

## 上传到 GitHub

请参照 [GitHub 上传指南](doc/GitHub上传指南.md)。原始课程 CSV、`cache/` 与 `outputs/submission.csv` 均已在 `.gitignore` 中排除，不会误传。
