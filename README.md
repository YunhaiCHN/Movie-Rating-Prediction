# 机器学习课程团队作业一：电影评分预测

本项目实现了完整的电影评分预测与集成学习流水线，包含 **9 类异构基础学习器**（偏置基线、Slope One、UserKNN、时间衰减 ItemKNN、双重密度缩放隐式增强 EASE^R、时间加权低秩多秩 WR-ALS、同日会话与漂移增强 GBDT、Koren 2008 观测项全秩线性邻域 BellKor、以及单一深度推荐模型 Meta-SVD++）与 **3 元混合堆叠融合**（Ridge 线性堆叠 + 近邻置信度感知双树 GBDT 残差堆叠 + 离散期望值分类头 `P(r=1..5)`）。原始数据、缓存与提交文件均由 `.gitignore` 排除。

## 三轮迭代成果总览（按用户 80/20 时间验证集，5 折 User-GroupKFold）

| 模型 / 融合方法 | v1 RMSE | v2 RMSE | **v3 RMSE** | v3 MAE | 累计提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Global Mean | 1.110067 | 1.110067 | 1.110067 | — | — |
| Bias Baseline | 0.907497 | 0.907497 | 0.907497 | 0.715921 | — |
| Weighted Slope One | 0.900945 | 0.900945 | 0.900945 | 0.709906 | — |
| UserKNN | 0.874156 | 0.874156 | 0.874156 | 0.682346 | — |
| GBDT (HistGBM) | 0.872746 | 0.869845 | **0.869845** | 0.683557 | **-0.002901** |
| **BellKor (Obs-Linear, 新增)** | — | — | **0.866934** | 0.681532 | LOO **`+0.00136`** |
| EASE^R (Implicit) | 0.869892 | 0.863858 | **0.863858** | 0.672092 | **-0.006034** |
| WR-ALS (Multi-Rank) | 0.857993 | 0.855301 | **0.855301** | 0.672129 | **-0.002692** |
| ItemKNN (Recency) | 0.855102 | 0.852667 | **0.852667** | 0.663062 | **-0.002435** |
| **Meta-SVD++ (Neural, 唯一深度模型)** | 0.845979 | 0.844813 | **0.842491** | 0.662096 | **-0.003488** |
| Equal Average | 0.857302 | 0.854502 | **0.853505** | 0.671067 | -0.003797 |
| NNLS Weighted Avg | 0.839758 | 0.837710 | **0.835905** | 0.655763 | -0.003853 |
| Ridge Linear Stack (`α=0.1`) | 0.833377 | 0.832518 | **0.830152** | 0.649218 | -0.003225 |
| Expected-Value Clf Stack (`P(r=1..5)`) | — | — | **0.829837** | 0.649274 | 突破 0.830 |
| Conf-Aware Dual GBDT Stack | 0.832088 | 0.831697 | **0.828326** | 0.648842 | -0.003762 |
| **Hybrid3 (`0.21 / 0.52 / 0.27`)** | 0.831748 | 0.831182 | **0.827724** | **0.648169** | **`-0.004024`** |

## v3 关键突破点

1. **Koren (2008) `BellKor` 观测项全秩线性邻域模型**：纯粹线性模型（零隐藏层、零激活函数），仅在已观测评分上用精确零对角约束直接学习物品权重 `W` 与隐式权重 `C`（`lam_wc=1.5e-6`）。虽单模型为 `0.866934`，但在 Ridge 堆叠中获得 **`+0.3424`** 权重、LOO 贡献高达 **`+0.001360`**（位居前三大支柱！），并与 `EASE^R` 形成强互补。
2. **`Meta-SVD++ v5`（精确 LOO + 轻量时间漂移 + `k=192`）**：修复了 v4 的梯度裁剪 bug，验证了精确 Leave-One-Out 隐式历史 `N(u)\{i}` + 轻量时间漂移正则（`lam_t=5.0`）+ `k=192`（7 种子均值），单模型降至 **`0.842491`**。
3. **`ItemKNN` 近邻置信度元特征 + 离散期望值分类头**：为 Level-2 堆叠引入 `max_sim`、`top5_sim`、`sum_w`、`nbr_res_std`、`n_pos` 及同日近邻残差 `same_day_res`，同时训练 5 分类概率期望 `∑ k·P(r=k)`，将融合从 `0.831182` 大幅压至 **`0.827724`**（重度用户 `500+` 达 **`0.78851`**，同日会话区间达 **`0.82617`**）。
4. **全量重训与平滑校准**：`outputs/submission.csv`（200,016 行，范围 **`[1.01689, 4.98163]`**，**0 条触发硬裁剪**，均值 `3.44216`、标准差 `0.75613`），三元融合头均值一致在 `3.4413 ~ 3.4443`。

详细消融实验、冷启动分析与图表见 [实验结果](doc/实验结果.md)。

## 快速运行

```powershell
python -m pip install -r requirements-report.txt
python -m unittest discover -s tests -v

# 1. 训练与验证全部 9 类基模型与置信度特征
python src/models/bias.py
python src/models/slope_one.py
python src/models/user_knn.py
python src/models/item_knn_v3.py
python src/models/ease_v4.py
python src/models/als_mf_v4.py
python src/models/gbdt_v2.py
python src/models/bellkor.py
python src/models/svdpp_v5.py
python src/models/item_knn_conf.py

# 2. v3 融合、消融、误差分析与绘图
python scripts/run_ensemble_v3.py

# 3. 全量重训并生成/校验 outputs/submission.csv
python scripts/run_full_and_submit_v3.py
python scripts/verify_submission.py
```

本机已验证环境：`Python 3.10.6`、`NumPy 1.26.4`、`pandas 2.3.0`、`SciPy 1.15.3`、`scikit-learn 1.5.1`、`PyTorch 2.14.1+cpu`、`matplotlib 3.10.0`。
