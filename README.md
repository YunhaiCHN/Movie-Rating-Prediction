# 机器学习课程团队作业一：电影评分预测

本项目实现了完整的电影评分预测与集成学习流水线，包含 **8 类异构基础学习器**（偏置基线、Slope One、UserKNN、时间衰减 ItemKNN、双重密度缩放隐式增强 EASE^R、时间加权低秩多秩 WR-ALS、同日会话与漂移增强 GBDT、单一深度推荐模型 Meta-SVD++）以及多种无偏融合策略（等权平均、NNLS 非负加权、Ridge 线性堆叠、上下文感知 Level-2 GBDT 堆叠与混合堆叠）。原始数据、预测缓存与提交文件均由 `.gitignore` 排除。

## 核心发现与两轮迭代成果

1. **按用户 80/20 严格时间划分对齐真实测试集**：`test.csv` 对全部 6,040 名用户均取按 `day` 排序后的最后约 20% 评分（`test_min_day >= train_max_day` 覆盖 6,040/6,040 用户，测试条数与 `round(0.2 * total)` 100% 一致；含 39 部 / 54 条冷启动电影）。在 `train.csv` 内复刻同样划分构建验证集（`inner_train=640,166`, `inner_val=160,027`，含 40 部 / 45 条冷启动电影），并在 `inner_val` 上以 `user_id` 分组执行 **5 折 `GroupKFold`** 无偏评估全部融合与消融实验。
2. **第二轮重点升级（全部 5 个主力模型创新低）**：
   - **`EASE^R v4`（`-0.006034`）**：扩大 `lam=5000` 并加入用户/电影双重密度幂次缩放（`n_u^{-0.40} n_i^{-0.45}`）精准补偿零填充衰减，由 `0.869892` 降至 **`0.863858`**（较初版 `0.886967` 累计降 **`-0.0231`**）。
   - **`GBDT v2`（`-0.002901`）**：加入同日会话残差均值（`same_day_res_mean`）、电影近期趋势（`i_last25/i_drift`）、职业/性别×题材交叉统计与双树集成，零协同特征突破 0.870，由 `0.872746` 降至 **`0.869845`**。
   - **`WR-ALS v4`（`-0.002692`）**：引入时间衰减加权（`tau=500`）并聚焦最优低秩 `rank=12+16+20`（4 种子×3 秩共 12 模型），由 `0.857993` 降至 **`0.855301`**。
   - **`ItemKNN v3`（`-0.002435`）**：扩搜 `top_k=85`、`denom_shrink=0.12` + 1D 解析最优 `alpha=1.751`，加入指数时间衰减近邻加权（`rec_tau=250`），由 `0.855102` 降至 **`0.852667`**。
   - **`Meta-SVD++`（`-0.001166`，唯一深度模型）**：隐向量扩至 `k=128`（`lr=0.003`, `lam_f=0.055`, 7 种子均值），由 `0.845979` 降至 **`0.844813`**。
3. **残差放大与上下文感知堆叠**：
   - `Ridge` 允许负权重（`Bias Baseline` 权重 **`-0.4068`**，截距 `-0.1556`），抵消冗余基线并放大协同残差信号（OOF RMSE **`0.832518`**）。
   - 上下文感知 Level-2 GBDT 进一步引入 `p_m - p_bias`、模型分歧度、活跃度、冷启动标记与 `day_gap`，混合融合降至 **`0.831182`**（较最佳单模型再降 **`-0.013630`**）。

## 最新实验结果（验证集，v1 vs v2）

| 模型 / 融合方法 | v1 Val RMSE | **v2 Val RMSE** | v2 Val MAE | v2 提升 |
| --- | ---: | ---: | ---: | ---: |
| Global Mean | 1.110067 | 1.110067 | — | — |
| Bias Baseline | 0.907497 | 0.907497 | 0.715921 | — |
| Weighted Slope One | 0.900945 | 0.900945 | 0.709906 | — |
| UserKNN | 0.874156 | 0.874156 | 0.682346 | — |
| **GBDT (HistGBM)** | 0.872746 | **0.869845** | 0.683557 | **-0.002901** |
| **EASE^R (Implicit)** | 0.869892 | **0.863858** | 0.672092 | **-0.006034** |
| **WR-ALS (MF)** | 0.857993 | **0.855301** | 0.672129 | **-0.002692** |
| **ItemKNN** | 0.855102 | **0.852667** | 0.663062 | **-0.002435** |
| **Meta-SVD++ (Neural, 唯一深度模型)** | 0.845979 | **0.844813** | 0.664133 | **-0.001166** |
| Equal Average | 0.857302 | **0.854502** | 0.671725 | -0.002800 |
| NNLS Weighted Avg | 0.839758 | **0.837710** | 0.657136 | -0.002048 |
| Ridge Linear Stack (`α=1.0`) | 0.833377 | **0.832518** | 0.651246 | -0.000859 |
| Context-Aware GBDT Stack | 0.832088 | **0.831697** | 0.651885 | -0.000391 |
| **Hybrid Ridge + GBDT Stack (`a=0.60`)** | 0.831748 | **0.831182** | **0.651121** | **-0.000566** |

全量 800,193 条训练数据重训后已生成并校验 `outputs/submission.csv`（200,016 行，范围 `[1.0, 5.0]`，0 NaN，均值 `3.44798`、标准差 `0.75508`；与 v1 提交相关系数 `0.9976`）。详细消融实验、冷启动分析与图表见 [实验结果](doc/实验结果.md)。

## 目录结构

```text
Movie-Rating-Prediction/
├── doc/                         # 实验报告、分析图表、汇总 CSV/JSON 与日志
│   ├── figures/                 # 6 张最新 v2 分析图表
│   ├── results/                 # 最新指标汇总与全部运行日志
│   ├── 实验结果.md
│   └── GitHub上传指南.md
├── data/                        # 数据放置说明（原始 CSV 不上传）
├── outputs/                     # 本地生成的最终 submission.csv（忽略）
├── cache/                       # 本地预测缓存（忽略）
├── scripts/                     # EDA、融合评估、全量重训与提交校验脚本
├── src/
│   ├── utils.py                 # 读数、时间切分、偏置/内容先验、指标与日志工具
│   └── models/                  # 8 类基学习器及迭代调优脚本（v1–v4）
├── tests/test_contracts.py      # 切分规则、指标、冷启动与接口单元测试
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

# 1. 训练与验证各基础模型（生成最新 v2 最佳 cache）
python src/models/bias.py
python src/models/slope_one.py
python src/models/user_knn.py
python src/models/item_knn_v3.py
python src/models/ease_v4.py
python src/models/als_mf_v4.py
python src/models/gbdt_v2.py
python src/models/svdpp_ablation.py

# 2. 融合、消融、分层误差分析与绘图
python scripts/run_ensemble_and_eval.py

# 3. 全量重训并生成/校验 outputs/submission.csv
python scripts/run_full_and_submit.py
python scripts/verify_submission.py
```

本机已验证环境：`Python 3.10.6`、`NumPy 1.26.4`、`pandas 2.3.0`、`SciPy 1.15.3`、`scikit-learn 1.5.1`、`PyTorch 2.14.1+cpu`、`matplotlib 3.10.0`。
