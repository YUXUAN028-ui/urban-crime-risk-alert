# 城市犯罪风险预警 MVP - 实现记录

日期：2026-07-04

项目目录：

`/Users/tiancaizaici/Documents/Codex/2026-07-04/bd-mentor-2/work/crime_alert_mvp`

## 1. 已完成内容

已经完成一个可跑通的“城市犯罪风险预警与社会因素解释系统”MVP：

1. 从 Chicago 官方开放数据 API 拉取事件级犯罪记录。
2. 接入 Chicago community area 级社会经济指标。
3. 将犯罪事件聚合成 `community_area × 日期 × 3小时时段` 的建模表。
4. 构造时间周期、历史 lag、rolling 统计、区域近期风险、社会经济背景、节假日和天气特征。
5. 训练并评估：
   - 历史 baseline：上周同区域同时间段、rolling mean。
   - 犯罪数量预测模型：HistGradientBoosting Poisson 回归。
   - 高风险时段分类模型：HistGradientBoosting 分类。
   - Top 犯罪类型分类模型：RandomForest 多分类。
6. 生成模型评估结果和 permutation importance。
7. 完成 Streamlit Dashboard 优化版，并安装 dashboard 运行依赖。
8. Dashboard 支持当前 Chicago 时间预测、真实社区名、风险排行榜、区域风险地图、地区画像和模型解释。

## 2. 当前数据规模

- 犯罪数据时间范围：2024-01-01 到 2025-12-31
- 原始犯罪记录：493,456 条
- 社会经济指标：78 个 Chicago community area
- 天气数据：5,848 行，覆盖 731 天 × 8 个 3 小时时段
- 建模表：450,296 行
- 粒度：`community_area × event_date × 3-hour time_bucket`

这个版本已经从小样本 MVP 升级为可以写进简历的两年数据版本。后续如果继续增强，优先考虑 H3/grid、POI 和更稳定的官方边界。

## 3. 当前模型结果

时间切分：

- split date：2025-08-07
- 训练集：359,744 行
- 测试集：90,552 行

### 犯罪数量预测

| 方法 | MAE | RMSE |
|---|---:|---:|
| baseline: lag7 | 0.9919 | 1.5417 |
| baseline: rolling28 | 0.7966 | 1.1220 |
| HistGradientBoosting Poisson | 0.7830 | 1.0964 |

解释：

- 模型优于 rolling baseline，说明除了简单历史均值外，时间周期、区域近期水平、社会经济变量、节假日和天气仍能提供增量信号。
- 这个结果是可信的，因为使用的是按时间切分的未来测试集，不是随机切分。
- 但提升幅度不夸张，面试中要诚实表达：犯罪数量预测本身噪声大，第一阶段更适合把重点放在“高风险窗口识别”。

### 高风险时段识别

- high-risk threshold：`crime_count >= 2`
- Average Precision：0.6532
- Precision：0.6804
- Recall：0.4481
- F1：0.5403
- Top 10% predicted high-risk windows 捕获实际犯罪事件比例：30.64%

解释：

- 对预警系统来说，高风险识别比单纯 count regression 更贴近业务价值。
- `top 10% capture` 可以解释成：如果警方或用户只关注模型预测风险最高的少量区域-时段，可以覆盖多少真实犯罪事件。
- 这个指标比 accuracy 更合理，因为大部分区域-时段都是低风险窗口，accuracy 容易被类别不均衡误导。

### Top 犯罪类型预测

- 类别：ASSAULT、BATTERY、BURGLARY、CRIMINAL DAMAGE、CRIMINAL TRESPASS、DECEPTIVE PRACTICE、MOTOR VEHICLE THEFT、OTHER OFFENSE、ROBBERY、THEFT
- Accuracy：0.1871
- Macro F1：0.1531

解释：

- 单一 Top 犯罪类型硬分类目前较弱，因为不同犯罪类型在同一空间时间单元内混杂，且样本仍然不够长。
- 简历和面试中不建议把它包装成强模型；更合理的说法是：“系统输出风险最高的犯罪类型分布，用于提示用户重点关注 theft / battery / assault 等风险，而不是声称能精确预测单一类型。”

## 4. 当前特征重要性

Permutation importance 前几项：

1. `rolling_28_mean`
2. `area_recent_7_mean`
3. `day_of_week`
4. `bucket_sin`
5. `time_bucket`
6. `bucket_cos`
7. `pct_dependent_age`
8. `rolling_7_mean`
9. `pct_households_below_poverty`
10. `temperature_2m_mean`
11. `is_us_federal_holiday`

解释：

- 历史 rolling 和区域近期犯罪水平是最强信号，说明“近期同一区域是否活跃”对风险预警很关键。
- 3 小时时段的周期编码有贡献，说明犯罪风险存在日内节律。
- 天气和节假日已经进入重要性列表，但不是主导因素；这适合解释为外部环境带来的补充信号。

## 5. 当前模型选择说明

第一版选择 sklearn 模型，而不是一开始上深度学习或强化学习：

- HistGradientBoostingRegressor 支持 Poisson loss，适合非负计数预测。
- HistGradientBoostingClassifier 对表格特征表现稳定，训练快，依赖少。
- RandomForestClassifier 用于犯罪类型 baseline，便于观察类别预测是否有信号。
- 传统 ML 更适合当前样本量和表格特征，也更容易在面试中解释清楚。

原计划尝试 XGBoost，但本机缺少 `libomp.dylib`，所以 MVP 改用 sklearn 自带模型。这个取舍是合理的：先把数据、目标、验证方式和产品闭环跑通，再考虑模型升级。

## 6. 当前文件

核心代码：

- `src/fetch_data.py`：下载 Chicago 犯罪数据。
- `src/fetch_crime_years.py`：按月下载并缓存 2024-2025 Chicago 犯罪数据。
- `src/fetch_socioeconomic.py`：下载 Chicago 社会经济指标。
- `src/fetch_weather.py`：下载 Open-Meteo 小时天气并聚合到 3 小时时段。
- `src/build_features.py`：构建区域-时段特征表。
- `src/train_models.py`：训练 baseline 和机器学习模型。
- `app/streamlit_app.py`：Dashboard 优化版，包含当前预警、空间地图、地区画像、模型解释四个视图。

核心输出：

- `data/raw/chicago_crimes.csv`
- `data/raw/crime_monthly/chicago_crimes_YYYY_MM.csv`
- `data/raw/chicago_socioeconomic.csv`
- `data/raw/chicago_weather_hourly.csv`
- `data/processed/crime_area_time_features.csv`
- `reports/metrics.json`
- `reports/feature_importance.csv`
- `models/count_regressor.joblib`
- `models/high_risk_classifier.joblib`
- `models/crime_type_classifier.joblib`

## 7. 下一步建议

### Step 1：升级空间粒度

当前使用 community area 是为了先稳定 join 社会经济指标。下一版可以用 H3 或规则网格提升空间精度，再把社会经济变量作为区域背景映射到网格。

### Step 2：加入 POI / 交通 / 商业区特征

天气和节假日已经加入，下一步更值得补 POI、地铁站、学校、商业区、夜生活区域等空间语义特征。

### Step 3：优化犯罪类型输出

把单一类型分类改成 Top 3 概率分布，例如：

- 当前区域 18:00-21:00 风险较高。
- 主要风险类型：THEFT 34%、BATTERY 22%、MOTOR VEHICLE THEFT 15%。

这比硬预测一个类型更符合真实预警产品。

### Step 4：替换精确边界

当前 Dashboard 的空间地图使用犯罪事件经纬度生成社区样本足迹轮廓，不是官方行政边界。下一版建议接入稳定的 community area boundary GeoJSON，或直接使用 H3 网格，让空间单元更精确。

### Step 5：简历版本

可写成：

> 基于 49.3 万条 Chicago 事件级犯罪开放数据构建城市犯罪风险预警与解释分析系统，将犯罪记录聚合为 community area × 3 小时时段样本，融合历史 lag、rolling、时间周期、社区社会经济、节假日与天气特征，训练 Poisson Gradient Boosting 回归与高风险分类模型；在时间切分测试集上 Count MAE 达 0.783，高风险模型 Average Precision 达 0.653，Top 10% 高风险窗口捕获 30.6% 实际事件，并通过 permutation importance 识别历史 rolling、区域近期风险、日内时段、天气和节假日等主要信号。
