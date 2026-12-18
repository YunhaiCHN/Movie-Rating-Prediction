# A 部分交接

## 已完成

- `src/data.py`：统一加载课程数据、检查列和 ID、生成共享验证集、构造预测查询、按样例顺序生成提交文件。
- `src/metrics.py`：统一 RMSE，以及按用户训练历史数量和电影是否见过分组的误差统计。
- `src/models/bias.py`：正则化全局均值 + 用户偏置 + 电影偏置模型，按交替最小二乘更新用户和电影偏置。
- `scripts/run_bias_baseline.py`：一条命令运行随机验证基线和时间外推压力测试。

## 当前实际数据诊断

- 训练集 800,193 条，测试集 200,016 条；6,040 个用户，训练电影 3,667 部、测试电影 3,535 部。
- 测试集没有训练中未出现的用户；有 54 部电影未在训练评分中出现，属性模型可为其提供回退预测。
- 评分均值为 3.6172，评分类别计数：1 分 42,310，2 分 81,962，3 分 205,202，4 分 280,962，5 分 189,757。
- `day > 365` 占训练集 3.10%，占测试集 17.14%。这说明随机验证分数未必完全代表测试集表现，所以项目保留随机主验证，并额外提供时间外推压力测试。

## 验证口径与基线

- 主验证：按评分 1—5 分层，固定 `random_state=42`，训练集 80% / 验证集 20%。验证 ID 在 `outputs/shared_validation_ids.csv`，所有成员必须复用。
- 时间压力测试：`day <= 365` 用于训练，`day > 365` 用于验证。验证 ID 在 `outputs/shared_time_validation_ids.csv`。此分数只与同一时间切分下其他模型比较，不与随机主验证分数混用。
- 偏置基线：`rating ≈ global_mean + user_bias + item_bias`，用户和电影偏置正则系数均为 10，交替更新 10 轮；预测统一裁剪到 `[1, 5]` 后计算 RMSE。
- 当前基线：随机主验证 RMSE **0.91006**；时间压力测试 RMSE **0.92276**。

## 给 B、C 的接口约定

```python
fit(train_ratings, users, items) -> self
predict(query, users, items) -> numpy.ndarray
```

`query` 列为 `id,user_id,item_id,day`，输出长度和行序必须完全相同。模型不得使用 `id`。验证预测保存为 `id,pred_rating`，按 ID 合并而非依赖 CSV 行序；融合和最终提交均由统一流程裁剪、对齐并检查。

运行：

```powershell
python scripts/run_bias_baseline.py
```
