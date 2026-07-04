# 2024-2025 数据与外部特征升级记录

日期：2026-07-04

## 升级结论

已经把项目从 2024 年 1-3 月小样本 MVP 升级为 2024-2025 两年数据版本，并加入节假日与天气外部特征。

当前 dashboard 地址：

`http://127.0.0.1:8501`

## 数据升级

### 犯罪主数据

- 数据源：Chicago Crimes - 2001 to Present
- 当前范围：2024-01-01 到 2025-12-31
- 原始犯罪记录：493,456 条
- 社区数量：77 个 Chicago community areas
- 犯罪类型：31 类

为了避免大区间 API 查询中断后丢失进度，我新增了月度分批下载脚本：

- `src/fetch_crime_years.py`

它会按月份下载并缓存：

- `data/raw/crime_monthly/chicago_crimes_YYYY_MM.csv`

最后合并为：

- `data/raw/chicago_crimes.csv`

### 外部特征

新增天气数据：

- 数据源：Open-Meteo Historical Weather API
- 范围：2024-01-01 到 2025-12-31
- 粒度：3 小时时段
- 行数：5,848 行，即 731 天 × 8 个时段

新增天气字段：

- `temperature_2m_mean`
- `precipitation_sum`
- `wind_speed_10m_mean`

新增节假日字段：

- `is_us_federal_holiday`
- `is_day_before_holiday`
- `is_day_after_holiday`

## 特征表升级

当前建模表：

- 文件：`data/processed/crime_area_time_features.csv`
- 行数：450,296
- 列数：31
- 粒度：`community_area × event_date × 3-hour time_bucket`
- 时间范围：2024-01-01 到 2025-12-31

## 新模型结果

时间切分：

- split date：2025-08-07
- 训练集：359,744 行
- 测试集：90,552 行

### Count Prediction

| 方法 | MAE | RMSE |
|---|---:|---:|
| lag7 baseline | 0.9919 | 1.5417 |
| rolling28 baseline | 0.7966 | 1.1220 |
| Poisson Gradient Boosting | 0.7830 | 1.0964 |

解释：

- 扩数据后，Count MAE 从旧版约 0.817 降到 0.783。
- 模型继续优于 rolling baseline，说明外部特征和更长历史窗口带来了稳定增益。

### High-Risk Prediction

- threshold：`crime_count >= 2`
- Average Precision：0.6532
- Precision：0.6804
- Recall：0.4481
- F1：0.5403
- Top 10% predicted windows incident capture：30.64%

解释：

- 高风险 AP 从旧版约 0.648 升到 0.653。
- Top 10% 高风险窗口捕获率从 28.99% 升到 30.64%。
- 这部分是最适合写进简历和面试重点讲的，因为它对应真实预警业务。

### Crime-Type Prediction

- Accuracy：0.1871
- Macro F1：0.1531

解释：

- 犯罪类型硬分类仍然较弱。
- 简历和面试里不要把它讲成精确分类模型。
- 更合理的产品定位是 Top-3 crime-type risk alert。

## 特征重要性变化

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

- 历史 rolling 和近期区域风险仍然是最核心信号。
- 天气和节假日进入了重要性列表，但不是主导因素。
- 这个结果符合业务直觉：犯罪风险有明显历史惯性，同时也受时间、天气、节假日和社区背景影响。

## Dashboard 更新

Dashboard 已经使用新模型和新特征，并保持全英文界面。

特别修复：

- 当前时间是 2026 年时，dashboard 不再直接拿 2025-12-31 的天气。
- 当前预测会用历史同月份、同 3 小时时段的天气中位数作为估计。
- 节假日特征会按目标日期实时计算。

## 新简历写法

英文版：

> Built an urban crime risk alert system using 493K Chicago event-level crime records from 2024-2025, aggregating incidents into community-area × 3-hour windows and engineering temporal, lag, rolling, socioeconomic, holiday, and weather features. Trained Poisson Gradient Boosting and high-risk classification models with time-based validation; achieved Count MAE of 0.783 and high-risk Average Precision of 0.653, with the top 10% predicted risk windows capturing 30.6% of incidents. Developed an English Streamlit dashboard for current risk alerts, spatial risk mapping, community profiling, Top-3 crime-type alerts, and model explainability.

中文版解释：

> 基于 49.3 万条 Chicago 事件级犯罪数据构建城市犯罪风险预警系统，将犯罪记录聚合为社区 × 3 小时时段样本，融合历史 lag、rolling、时间周期、社会经济、节假日与天气特征；使用 Poisson Gradient Boosting 与高风险分类模型进行时间切分验证，Count MAE 达 0.783，高风险 Average Precision 达 0.653，Top 10% 高风险窗口捕获 30.6% 实际事件，并开发英文 Streamlit dashboard 展示当前预警、空间风险地图、地区画像、Top-3 犯罪类型提示和模型解释。

## 下一步是否还要换模型

暂时不建议马上换深度学习。

更合理的下一步：

1. 把空间单元从 community area 升级为 H3/grid。
2. 加入 POI、地铁站、商业区、学校等空间语义特征。
3. 把 crime-type 预测正式改成 Top-K 概率分布任务。
4. 再比较 LightGBM / XGBoost / CatBoost。

原因：

- 当前最有效的信号还是历史 rolling 和区域近期风险。
- 深度学习需要更细空间网格、更长序列和更多外部变量才更有意义。
- 面试中讲“先 baseline，再加外部特征，再考虑模型复杂度”更专业。
