# 城市犯罪风险预警与社会因素解释系统 - 项目介绍与面试讲法

日期：2026-07-04

## 1. 项目一句话介绍

我把原来偏可视化和描述统计的英国犯罪分析项目，升级成一个城市犯罪风险预警系统：基于事件级犯罪记录，按区域和 3 小时时段预测未来犯罪风险，并结合社会经济指标解释不同区域的长期风险背景。

更适合简历的名称：

**城市犯罪风险预警与社会因素解释系统**

英文可写：

**Spatio-Temporal Crime Risk Alert and Explainable Urban Analytics System**

## 2. 为什么要换数据源

原来的 UK Police 数据更适合做月度趋势和地图可视化，但它公开字段里常见的是 `month` 粒度，缺少精确发生时间。这会限制你的理想功能：

- 预测某个区域当天哪个时间段风险最高。
- 根据当前本地时间提示用户周围最可能发生的犯罪类型。
- 做小时级或 3 小时级预警。

所以这版换成 Chicago Crimes 开放数据，因为它有事件级时间戳、犯罪类型、经纬度、community area、district 等字段，更适合做“时空预测”。

## 3. 产品视角怎么讲

这个项目不是单纯预测一个数字，而是服务一个预警场景：

- 对公众：提示当前区域在当前时段的主要风险类型，例如 theft、battery、motor vehicle theft。
- 对警方或城市治理部门：识别未来高风险区域-时段，辅助巡逻资源分配。
- 对分析人员：解释风险和区域近期犯罪水平、日内时间段、社会经济背景之间的关系。

核心产品输出可以是：

- 当前区域风险分数。
- 是否高风险窗口。
- 主要犯罪类型分布。
- 近 7 天/28 天趋势。
- 风险驱动因素解释。

## 4. 技术方案总览

### 数据层

数据来源：

- Chicago Crimes - 2001 to Present
- Chicago Community Area Socioeconomic Indicators

当前 MVP 数据：

- 2024-01-01 到 2024-06-30
- 60,000 条犯罪记录
- 78 个 community area 社会经济指标

建模粒度：

`community_area × event_date × 3-hour time_bucket`

选择 3 小时粒度的原因：

- 比日粒度更接近预警场景。
- 比小时粒度更稳，避免样本过稀。
- 方便对应现实中的巡逻班次和用户提示，例如 00-03、03-06、18-21。

### 特征工程

时间特征：

- day_of_week
- month
- is_weekend
- time_bucket
- bucket_sin / bucket_cos
- month_sin / month_cos

历史风险特征：

- 上一次同区域同时间段犯罪数：`count_lag_1`
- 上周同区域同时间段犯罪数：`count_lag_7`
- 近 7 次均值：`rolling_7_mean`
- 近 28 次均值和波动：`rolling_28_mean`、`rolling_28_std`
- 区域近 7 天整体风险：`area_recent_7_mean`

社会经济特征：

- poverty rate
- unemployment
- education
- per capita income
- crowded housing
- dependent age ratio
- hardship index

注意讲法：

这些社会经济变量是区域级背景特征，用于解释长期空间差异，不做个人画像，也不声称贫困会导致犯罪。

### 模型层

当前用了三个任务：

1. 犯罪数量预测：预测某区域某 3 小时时段的犯罪事件数。
2. 高风险窗口识别：判断 `crime_count >= 2` 的区域-时段。
3. 犯罪类型提示：预测该窗口最主要的犯罪类型。

当前模型：

- Count regression：HistGradientBoostingRegressor with Poisson loss
- High-risk classification：HistGradientBoostingClassifier
- Crime type classification：RandomForestClassifier

为什么这样选：

- 犯罪数量是非负计数，Poisson loss 比普通平方误差更贴近目标。
- 表格特征 + 中等数据量下，梯度提升树通常比复杂深度模型更稳。
- 传统 ML 可解释性更好，适合简历和面试讲清楚。
- 第一版先建立强 baseline，避免为了“高级模型”牺牲可信度。

## 5. 当前实验结果怎么讲

时间切分：

- 训练集：44,352 行
- 测试集：11,704 行
- split date：2024-03-13

犯罪数量预测：

- lag7 baseline MAE：1.0209
- rolling28 baseline MAE：0.8260
- Poisson Gradient Boosting MAE：0.8171

讲法：

模型相对 rolling baseline 有小幅提升，说明时间周期、区域近期风险和社区背景能带来增量信息；但犯罪数量本身噪声大，所以我更关注预警业务中的高风险识别效果。

高风险识别：

- Average Precision：0.6479
- Precision：0.6536
- Recall：0.4849
- F1：0.5568
- Top 10% 高风险窗口捕获 28.99% 实际犯罪事件

讲法：

高风险识别更贴近预警产品，因为真实场景下资源有限，用户或警方更关心“应该优先看哪里、什么时候”。我用 Average Precision 和 top 10% capture，而不是只看 accuracy，是因为低风险窗口很多，accuracy 会虚高。

犯罪类型预测：

- Accuracy：0.2075
- Macro F1：0.1734

讲法：

这个任务目前较弱，我不会包装成精确类型预测。更合理的产品形态是输出 Top 3 犯罪类型概率分布，用于提示用户重点关注的风险类型。

## 6. 简历可以怎么写

版本 A，偏技术：

> 基于 Chicago 事件级犯罪开放数据构建城市犯罪风险预警系统，将犯罪记录聚合为 community area × 3 小时时段样本，融合历史 lag、rolling、时间周期与社区社会经济特征，训练 Poisson Gradient Boosting 回归与高风险分类模型；在时间切分测试集上，犯罪数量预测 MAE 优于 rolling baseline，高风险模型 Average Precision 达 0.648，并通过 permutation importance 识别区域近期犯罪水平、日内时段和社会经济背景为主要风险信号。

版本 B，偏业务分析：

> 设计城市犯罪风险预警分析框架，围绕“区域-时段-犯罪类型”构建指标体系和预测任务，识别高风险窗口并分析其与历史犯罪趋势、日内时段和社区社会经济背景的关联，为城市治理和巡逻资源分配提供数据洞察。

版本 C，适合 DS/DA/BA 混合岗位：

> 将城市犯罪数据从描述性可视化升级为风险预警模型，完成数据获取、特征工程、时间切分验证、baseline 对比、模型解释和 dashboard 原型；输出高风险区域-时段识别结果及关键影响因素，兼顾业务预警价值与机器学习建模可解释性。

## 7. 面试高频问题与回答

### Q1：为什么不用原来的英国数据？

因为原数据更适合月度趋势和地图展示，但我的目标是时空预警，需要更细粒度时间戳。Chicago Crimes 数据包含事件级 date、location、primary_type、community_area，更适合构建区域-时间段预测样本。

### Q2：为什么用 3 小时时段，不用 1 小时？

1 小时粒度会让很多区域-时间样本变成 0，数据太稀疏；日粒度又太粗，不适合预警。3 小时是在业务可用性和统计稳定性之间的折中。

### Q3：怎么避免数据泄露？

我用了时间切分，只用较早日期训练，在未来日期测试。历史 lag 和 rolling 特征也只基于当前时间点以前的数据，避免把未来犯罪数泄露进特征。

### Q4：为什么一定要 baseline？

犯罪风险有很强历史惯性。如果模型只是学到“最近高的地方继续高”，那它必须至少打败 rolling mean 或 lag7 baseline，才说明机器学习模型有增量价值。

### Q5：为什么不用深度学习？

当前数据是结构化表格数据，样本量也还在 MVP 阶段。梯度提升树训练快、稳定、可解释性更强，更适合作为第一版。后续如果扩展到多年数据和更细网格，可以考虑 Temporal Fusion Transformer、Graph Neural Network 或 ConvLSTM。

### Q6：为什么不用强化学习？

强化学习适合做行动策略优化，例如“如何分配警力巡逻”。我当前项目的核心是风险预测和解释，还没有真实环境反馈和行动收益函数，所以监督学习更合适。未来可以把预测结果作为 RL 的状态输入，进一步做资源调度。

### Q7：社会经济变量会不会有伦理风险？

会，所以我限定它们只作为 community area 级长期背景解释，不做个人画像，也不把相关性解释为因果。模型输出的是区域风险，不是个体风险。

### Q8：为什么高风险模型不主要看 accuracy？

因为大部分区域-时间窗口都是低风险，模型全预测低风险也可能 accuracy 很高。预警系统更关注 precision、recall、Average Precision，以及 top risk windows 捕获多少真实事件。

### Q9：这个项目和 DS/DA/BA 岗位有什么关系？

它同时覆盖三层能力：

- DA：数据清洗、指标设计、趋势分析、可视化。
- DS：特征工程、时间切分、机器学习建模、模型评估。
- BA：把模型结果转化成预警场景、资源分配洞察和业务解释。

### Q10：如果继续优化，你会做什么？

我会先扩展到 2-3 年数据，然后加入天气、节假日和 POI；空间上从 community area 升级到 H3 网格；模型上把类型预测改成 Top 3 概率分布，并增加模型校准和 SHAP 解释；产品上完善 dashboard，让用户按当前时间和位置查询风险。

## 8. 你需要补的知识

优先级最高：

1. 时间切分和数据泄露：你要能解释为什么不能随机切分。
2. baseline 思维：lag7、rolling mean 为什么重要。
3. 分类不均衡指标：Precision、Recall、F1、Average Precision。
4. Poisson 回归/Poisson loss：为什么适合计数预测。
5. 特征工程：lag、rolling、周期编码、社会经济 join。
6. 模型解释：permutation importance 怎么理解。

第二优先级：

1. H3/grid 空间划分。
2. SHAP。
3. 天气/节假日外部特征。
4. Top-K 分类和概率校准。
5. 城市计算/Urban Analytics 的基本概念。

暂时不需要硬背：

- 复杂深度学习公式。
- 强化学习算法细节。
- 大规模实时流处理架构。

如果面试官追问，可以说：“当前 MVP 先验证风险预测闭环，后续生产化会考虑实时流数据、模型监控和资源调度优化。”
