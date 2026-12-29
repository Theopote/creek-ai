# O2 残差归因可辨识性定义与判别性干预设计（增量 44，2026-12-29）

有界段 4/15。规格 9.7 将 O2 列为开放问题：判别性干预能否在
有限预算内区分五类残差来源（感知错误/潜变量缺失/因果边错误/
规则变更/传感器漂移），未证明。此前
`modules.StructuralPlasticity.diagnose` 后验为写死启发式
（missing_variable 恒 0.4、结论恒 missing_variable），不构成
归因证据。本文件给出可执行定义，代码在
`tanjie/residual_attribution.py`，stated case 在
`tests/test_increment44.py`。O2 由此从「未定义」推进到
「已定义、设计可机检」，**不关闭**。

## 定义：四门全过才 identified

一次归因结论成立，当且仅当四门全过；任一不过结论恒
`undecided`，不许挑后验最高者冒充结论：

| 门 | 判据（事前写死） | 失败含义 |
|---|---|---|
| 分离门 | 五类来源两两之间，电池中至少一探针的预期签名分布总变差 ≥0.50 | 该来源对原理上不可辨，样本再多无用 |
| 样本+预算门 | 每探针实际执行 ≥4 次；总探针 ≤24 次、总代价 ≤100 | 证据不足或超有限预算 |
| 后验门 | 均匀先验签名似然后验最高者 ≥0.80 且领先第二名 ≥0.30 | 来源间未拉开 |
| 嵌套零模型门 | 最高来源平均对数似然相对「无来源」零模型（每探针结果均匀）改善 ≥0.10 nats/条 | 签名模型整体失配，只赢其他来源不采信（M6b/M6c 纪律） |

阈值（0.50 / 4 / 24 / 100 / 0.80 / 0.30 / 0.10、似然地板
0.02）事前写死在代码 `THRESHOLDS`，是先验线非校准线，未用
任何试点/正式数据拟合（不计调参账，累计仍 24/50；依数据
改动须记账留痕）。正式实验若引用本判定，阈值须先进协议
附录冻结。

## 判别探针电池（只用现有动作集）

| 探针 | 动作形态 | 单次代价 | 结果类别（预注册原值） |
|---|---|---|---|
| repeat_observe | observe 同一物体重复观测，不干预 | 1 | vanishing / stable / drifting / step_change |
| same_action_repeat | push 同类物体同方向重复 | 5 | consistent / object_specific / time_varying |
| proxy_variation | adjust_mass 改质量档 / lift 移走邻居后重复原动作 | 6 | tracks_proxy / unchanged / tracks_neighbor_edge |
| cross_object_transfer | 同一动作换物体与换时段各重复 | 5 | follows_object / follows_rule_context / follows_sensor_channel |

最小电池 4 探针 × 4 次 = 16 次、代价 68，在预算内。
预期签名 `SIGNATURES` 为定性机制推导的事前假设：感知错误是
单次读数噪声（重复观测消失、不跟物体）；潜变量缺失使残差
稳定、随潜变量代理走、跟物体走；边错误使残差随邻居/边结构
走、跟规则 context 走；规则变更是时点阶跃（观测 step_change、
同动作随时间变）；传感器漂移是单调漂移（观测 drifting、跟
传感器通道不跟物体）。十对来源的最大签名分离 TV 均 ≥0.65
（机检 `design_battery()`），分离门在设计层成立。

外部依据取舍：主动学习/实验设计的判别性探针选择（选能最大
分离候选假设的干预）采纳为电池设计原则，但本处电池事前
固定、不做自适应序贯选择（自适应选择会引入选择偏差与预算
口径问题，留待故障注入后评估）；嵌套零模型与失配警告承
ntps-proto M6b/M6c（见 docs/inspiration-ntps.md），零模型取
结果均匀分布这一嵌套更简单模型，不声称套用其数值。

## 审计结论与诚实边界

- `audit_current_diagnose()`：现行 diagnose 无任何探针记录，
  按本定义恒 `undecided`、结论不许作判定依据。启发式后验与
  失配警告照旧，结构提交仍只认沙盒留出验证；本增量不改变
  任何预测/提交路径，diagnose 未接入探针执行。
- 签名分布未经校准：`identified` 只表示在预注册签名模型内
  四门全过，后验是模型相对量、不得作频率解释。合成 stated
  case（五类模态签名各 identified、样本不足/混合证据/超预算
  各 undecided、未预注册探针/类别大声抛错）只验判定机制。
- O2 关闭标准（未满足）：故障注入验证——在 env 中逐类注入
  五类来源（噪声观测/隐藏变量/错边/规则变更/漂移通道），
  实测签名分布与归因准确率、校准后验，并证明预算内可辨；
  或实测签名分离不足、如实记不可辨并降级归因声称。有界段
  顺序上排在 S10 处置之后、正式判定准备之前评估是否来得及，
  来不及则以「已定义未验证」状态进正式判定报告明示，
  不冒充关闭。

## 增量 45：判定顺序与判别干预要求事前写死（Mlin 审查并入）

`DECISION_ORDER` 九步写死：登记残差来源（只认 intervention
触发，S10 诊断先行）→ 执行前冻结来源/签名/阈值 → 按电池
固定序（repeat_observe → same_action_repeat →
proxy_variation → cross_object_transfer）完整执行、不边跑
边看后验提前停 → 四门按序判定（分离 → 样本/预算 → 嵌套
零模型 → 后验/边际，reasons 按门序）→ 全过才 identified
→ 归因本身永不直接提交结构（提交另走干预证据沙盒）。
判别干预要求 `DISCRIMINATING_INTERVENTION_REQUIREMENTS`
机检：每条记录须带非空 context、记录序列须按电池序分块，
缺 context 或乱序恒 undecided。改顺序/要求属改定义、留痕，
依数据改动计调参。O2 仍未关闭（故障注入未做）。
