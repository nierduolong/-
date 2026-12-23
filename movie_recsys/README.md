# movie_recsys —— MovieLens-100K 个性化电影推荐系统

课程实验项目：热门基线 + Item-based 协同过滤 + 可解释推荐演示 + 召回—排序两阶段进阶。
实验报告见 `report.md`（含全部结果数字与代码审阅修订记录）。

**环境**：Python 3.10 + `pip install -r requirements.txt`；数据集 `ml-100k` 置于本项目同级目录
（`../ml-100k/ml-100k/`，路径可在 `src/config.py` 调整）。

**复现顺序**（依次运行，前者产物被后者依赖）：

```
py -3.10 src/run_pipeline.py     # 清洗/切分/网格调参/测试评估
py -3.10 src/demo.py --demo      # 可解释推荐演示（读 best_params.json + train.csv）
py -3.10 src/advanced_rank.py    # 进阶：召回-LR 重排两阶段
py -3.10 src/robustness.py       # 多时间切点 + 人群冷启动兜底实验
```

## 模块与数据流

```
config.py ──常量/路径──→ 被所有模块引用
data_utils.py ──加载/清洗(规则1~5)/切分──→ run_pipeline.py ──训练+调参+评估──→ demo.py
models.py ──三个推荐模型类──↗              │                            advanced_rank.py
evaluate.py ──评估函数──────────────────────↘                            robustness.py
```

### 1. src/config.py —— 全局配置
集中实验协议常量，保证所有脚本用同一套标准（结果可比较、可复现的基础）：
切分比例 0.70/0.10/0.20；相关定义 REL_THRESHOLD=4；热门候选最低评分人数 POP_MIN_RATINGS=20；
TOP_N=5。N_USERS/N_ITEMS 仅作“ID 当数组下标”的统计表补位，**模型矩阵形状已从数据推断，
不再硬编码**（同名去重后目录为 1664 部）。

### 2. src/data_utils.py —— 数据加载、清洗、时间切分（第 3 天）
- `load_all()`：统一入口 = 规则 1~4 清洗 + **规则 5 片目同名归并**，所有脚本都必须走它，
  保证训练/评估/演示见到同一套规范 ID。
- 清洗规则：①评分 1~5；②时间戳在采集窗口内（防“2097 年时钟错误”类异常）；
  ③重复 (user,item) 保留最早；④外键校验（ID 必须在 u.user/u.item，代码真实执行并打印剔除数）；
  ⑤`dedupe_items()` 把 u.item 的 18 对同名条目按全量评分数归并到“正身”——
  不修的话系统会把用户刚看过的电影换个 ID 再推一遍，且重复条目间伪高相似度污染整个邻居结构。
- `time_split()`：按全局时间先后（非随机！）70%/10%/20%，assert 校验三段边界不重叠，
  从机制上保证模型看不到未来。产物 `outputs/train/valid/test.csv`。
- 直接运行本文件可自测清洗与切分统计。

### 3. src/models.py —— 推荐模型（第 4~5 天核心）
- `PopularityRecommender`：仅用训练集统计好评热度（≥4 分的次数，n≥20 入榜），并列按
  （好评数→总数→均分）确定次序，可复现。
- `ItemCFRecommender`：调整余弦相似度（按用户均值中心化、共同评分者 < min_overlap 置 0）+
  top_k 邻居稀疏化；排序模式 `pos_sum`（正反馈加权和）/ `predict`（加权平均预测分，
  除法已用 errstate 兜住，不再刷告警）；并列分用热门度打散。性能：`pos_S` 在 `set_top_k`
  缓存、中心化矩阵 `C` 在 fit 缓存，不再每用户重建。
- `RecSystem`：CF 优先，冷启动/无候选 → 热门兜底，候选不足 → CF+热门补齐；返回 source 标记
  用于失效案例统计。
- 防泄漏约定：一切模型只允许 `fit(train)`。

### 4. src/evaluate.py —— 离线评估
- `evaluate()`：对“有 ≥1 相关样本”的用户算 Precision@5（命中/5，标准 P@K 定义，短列表会被
  惩罚而非高估）、Recall@5（命中/该用户相关数）、逐用户明细；
- `coverage(recs, n_items)`：目录覆盖率，**分母必须由调用方传入去重后的真实目录大小**；
- `popularity_rec_fn()`：把热门模型包成同接口 rec_fn，两方法在同一用户集/过滤规则下公平比较。

### 5. src/run_pipeline.py —— 主流程（一键复现所有结果）
数据 → 热门基线 → 验证集 40 组网格（rank_mode×top_k×min_overlap，目标 F1@5，
`bind_history` 已提到 k 循环外）→ 测试集对比 + 冷启动单独报告 → 覆盖率/来源统计。
关键约束：调参只看验证集，测试集只在最后打一次分。
最优参数结果：**pos_sum / k=10 / ov=50**（去重前是 k=5/ov=20——伪近邻消失后配置右移）。

### 6. src/demo.py —— 可解释推荐演示（第 6 天 + 验收）
每条推荐返回 电影名称+得分+依据（“《肖申克》你打 4 分，相似度 0.50”）+ 最强偏好类别。
`--demo` 覆盖四场景：用户 71 / 重度影迷 405 / 新用户 9999（热门兜底）/ 失效案例（用户 80：
去重后其邻居无一产生有效候选，干净地退回纯热门兜底——修复前这里正是“把看过的片换个 ID 重推”的露馅现场）。
片目归并的正身判定基于全量评分计数，与主流程一致。

### 7. src/advanced_rank.py —— 进阶：召回—排序两阶段
CF 前 40 ∪ 热门前 40 召回 → 8 特征 LR 重排（特征全部来自训练统计+用户画像）。
负样本假设重点声明：只取验证集实际评过分的候选（≥4 正 / ≤3 负），未评分绝不当负样本；
LR 分 = “观看后会给高分的估计概率”，不是点击率。
已补 5 折 CV（ROC-AUC 0.621±0.076）：364 样本上系数只能看方向，不能做强解读。
去重修复后结论有变：**LR 重排 P@5 不再占优（0.1218→0.1011），仅 R@5 +18%**——
原报告的“P@5 +24%”相当程度来自重复片目伪信号，详见 report.md §5 更正。

### 8. src/robustness.py —— 稳健性与冷启动增强实验
- 多时间切点（60/70/80%）复验基线 vs CF：三个切点基线 P@5 均 ≥ CF，“基线赢”不是单切分噪声；
- u.user 人群兜底实验（性别×职业均分榜 vs 全局热门榜，203 名冷用户）：
  人群信号 P@5 0.128 明显跑输全局热门 0.327，诚实记录该负结果。

## outputs/ 产物一览

| 文件 | 由谁生成 | 内容 |
|---|---|---|
| train/valid/test.csv | run_pipeline | 清洗归并后的时间切分（69785/9969/19939 条） |
| grid_valid.csv | run_pipeline | 40 组网格搜索指标 |
| best_params.json | run_pipeline | 最优超参数（demo/进阶/稳健性脚本依赖） |
| test_results.csv | run_pipeline | 测试集方法对比 |
| test_detail_cf.csv | run_pipeline | CF 逐用户命中明细 |
| coverage.json | run_pipeline | 覆盖率与兜底来源统计（分母 1664） |
| robustness.csv / coldstart_demo.csv | robustness | 多切点对比 / 人群兜底对比 |
| run_log.txt / demo_output.txt / advanced_log.txt / robustness_log.txt | 各脚本日志 | 运行留痕（UTF-8） |

一句话总结：2 是数据地基（含去重修复），3 是算法核心，4 是裁判，5 是总指挥，6 是给人看的界面，
7 是加分项，8 是回应审阅意见的稳健性补实验——按上面的复现顺序运行即可复现报告全部数字。
