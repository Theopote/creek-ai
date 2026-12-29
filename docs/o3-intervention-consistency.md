# O3 干预一致性测试定义（增量 38，2026-12-27）

规格 9.4 硬条件：每个因果变量必须有明确 do 操作接口与可观测
干预结果；潜状态到因果变量的映射须通过干预一致性测试，通不过
的变量不许进入 SCM 参与 do-演算。规格 9.7 将其列为开放问题
O3（如何定义与通过，未定）。本文件给出可执行定义，代码在
`tanjie/intervention_consistency.py`，stated case 在
`tests/test_increment38.py`。O3 由此从「未定义」推进到「已定义、
已审计、未接入门控」，**不关闭**。

## 定义：三个子测试

对候选变量 X，收集实际执行的干预记录（do 值、干预后实测 X 值、
context 标识、结果变量、声明的非后代实测值），逐项判定：

| 子测试 | 判据 | 失败含义 |
|---|---|---|
| 可操纵性 manipulability | ≥2 个 do 值各实际执行 ≥8 次；实测值 == do 值的比例 ≥0.95 | 无 do 接口，或 do 不能可靠设定 X |
| 映射不变性 invariance | 同一 do 值下结果分布跨 context（每 context ≥4 样本）的最大总变差 ≤0.20 | 潜变量划分/测量通道随 context 漂移 |
| 模块性 modularity | 每个声明的非后代分布跨 do 值的最大总变差 ≤0.20 | 胖手干预：效应不可归因于 X 本身 |

判定纪律：任一 fail → 总判定 fail；无 fail 但有
insufficient_evidence（样本/context/非后代声明不足）→ 总判定
insufficient_evidence，证据不足永不通过；三项全 pass 才 pass。
不合成总分，报告逐项给出计数、实测值与阈值。

阈值（8 / 0.95 / 4 / 0.20 / 0.20）事前写死在代码
`THRESHOLDS`，是代码层约定，未用任何试点或正式数据拟合
（不计调参账；若日后依数据改动，须记账并走协议冻结）。正式
实验若引用本测试判定，阈值须先进协议附录冻结。

## 外部依据与取舍

- Pearl《Causality》的模块性/自治性：干预只替换目标变量的
  结构方程、其余机制不变——对应模块性子测试与「无 do 接口
  不得称 do」的纪律。采纳为定义骨架。
- Peters、Bühlmann、Meinshausen 的不变性原则（不变因果预测）：
  真因果机制在不同干预/context 下保持不变——对应不变性子
  测试，但本处用总变差距离做有限样本操作化，不做其假设检验
  机器（样本量与多重性纪律留待正式冻结时定）。
- 因果表征学习（Schölkopf 等）的干预一致性/可辨识性讨论：
  潜变量须由干预效应锚定才可辨识——对应「推断量
  （hidden 后验分格）无 do 接口即不通过」。其可辨识性定理
  假设（充分干预、机制独立性）本环境不满足，不声称套用。

## 对当前 SCM 的审计结论（结构事实，非冒烟数值）

`audit_current_scm_variables()` 对照 env 动作集
（observe/wait/push/lift/drop/toggle）：

- color / shape / mass / hidden_posterior_bin：**无 do 接口，
  结构性 fail**。没有任何动作能设定颜色/形状/质量，后验分格
  是推断量。现有 SCM「干预预测」实为条件预测
  P(y | 属性, 动作)，不是 P(y | do(属性))——文档与代码注释
  此后应按此口径表述，不得以 do 语言冒充。
- held / position：有 do 接口（lift/drop、push/drop，受阻挡与
  占用约束），但未进 SCM 条件集、无送测记录，判定
  insufficient_evidence。它们是首批可真正送测的候选变量。

## 诚实边界与下一步

- 本增量只定义 + 审计，**未把门控接进预测/留档路径**：现有
  条件预测照常运行，只是其因果语言被本审计降级标注。接入门控
  （报告进 runner 留档、变量注册表带 verdict）为下一增量候选。
- 合成 stated case 只证明判定机制按设计运行（干净变量 pass、
  不可靠 do / context 漂移 / 胖手各 fail、证据不足不通过），
  不证明任何真实变量能通过。
- O2（残差归因可辨识性）仍未定义，是 O 系列下一项；其判别性
  干预设计可复用本文件的记录格式。

## 增量 39：门控接留档（2026-12-28）

采纳 Mlin 增量 38 审核：下一增量先门控接留档再 O2；阈值
标注先验线非校准线；分格粒度预写死防变相调参。落地：
`gate_archive()` 随 runner 每次运行工件输出
（`o3_gate_archive`），含阈值（`prior_not_calibrated`）、
粒度（context=回合标识、outcome/非后代/do 值均原值不合并
不分箱；改粒度=改定义须留痕计调参）、变量审计、
`do_claims_allowed`（仅三子测试全 pass 者，当前为空）与
`prediction_claim=conditional_not_do`。`check_do_claim`
机检 do 声称，未通过者拒绝并点名 verdict 与原因。
边界：只接留档与声称机检，未改预测路径、未送测
held/position，O3 未关闭；无新跑、无新调参（24/50）。

## 增量 40：报告绑定来源记录（2026-12-29）

Mlin 增量 39 审核点名假绿面属实：`gate_archive(extra_reports=
[{"variable": "color", "verdict": "pass"}])` 曾实测把 color
放进 `do_claims_allowed`——自报 verdict 即放行依据。修复：
`evaluate()` 报告携带序列化来源记录（`records`，值按
[类型名, 原值] 编码防 1 与 "1" 撞摘要）与 `records_digest`
（SHA-256）；`gate_archive` 逐份校验——缺记录
（missing_source_records）、摘要不符
（records_digest_mismatch）、记录 target 与 variable 不符
（record_target_mismatch）、自报 verdict 与从记录重算不一致
（verdict_mismatch）者进 `rejected_reports` 具名拒绝，
`check_do_claim` 拒绝理由点名送审被拒；`submitted_reports`
存重算报告而非自报原件；同一变量多份被接受报告须全部
pass 才放行，防挑一份 pass 送审。

诚实边界：摘要只证明「报告与所附记录一致、verdict 由这些
记录重算得出」，**不证明记录来自真实环境运行**——合成记录
照样能自洽通过。记录来源真实性靠 runner 工件链与
held/position 真实送测增量（记录须由运行产生并随工件
留档），在此之前 do_claims_allowed 为空的现状不变、O3
未关闭。无新跑、无新调参（24/50）。

## 增量 42：held/position 真实送测（2026-12-29，有界段 2/15）

协议事前写死于 `runner.O3_PROBE_PROTOCOL`
（`o3-held-position-probe-v1`，哈希 2aad1546…）：种子为已登记
试点种子 0/1/2/3，context=回合标识 episode-{seed} 不合并；
每回合每 do 值 4 次、共每 do 值 16 条记录。outcome 用环境
真值位移（env.objects 前后快照），不用内部估计；非后代
预注册 target_color/shape/mass（env 动作与 R1–R7 只移动
物体/切换 held/排延迟，无路径改写属性）。记录由
`runner.run_o3_held_position_probe` 在 env.step 同步产生，
provenance 绑定回合审计日志步号与真值快照，工件带整体
摘要（d7745845…）；`verify_o3_probe_artifact` 独立复核，
篡改记录/快照/审计/自报 verdict 任一处具名不一致。

送测形态：held do(True)=lift、do(False)=drop 回原格 A；
position 以 A 为原点，do((1,0))=lift 后 drop 东邻格 B、
do((0,0))=drop 回 A。目标资格（初始状态判定）：A/B 整列
上方无物体、A/B drop 稳定、B 与 A 同左右半区、R4 不因
held 切换边沿触发；按 id 升序首个合格者，无合格回合具名
排除不换种子。声称范围限于满足资格的目标，不外推被压/
被支撑等情形。四回合目标依次 id 2/2/4/1，规则集照常生效
（含 R4/R3 的 episode-0），每回合 24 次干预、动作零失败。

结果：held 与 position 三子测试全 pass（compliance 1.0、
不变性/模块性 worst TV 0.0），probe 工件
`do_claims_allowed=['held','position']`；color/shape/mass/
hidden 后验仍无 do 接口、do 声称照常拒绝。普通运行留档
不并入送测报告时 do_claims_allowed 仍为空，不冒充已送测。

留痕：初版协议试跑暴露两处设计缺陷——position 用绝对格
作 do 值跨回合不可比（每值只出现于一个 context，不变性
结构性 insufficient）；目标上方间隙物体经 R3 间隙闭合
落入原格致 drop 失败（held compliance 0.875）。修正为
相对偏移 do 值 + 整列上方无物体资格后冻结协议正式送测；
未改阈值、未换种子、未计调参（累计仍 24/50）。边界：
outcome 为 do 操作本身的真值位移，证明的是 held/position
do 接口的设定可靠性/映射稳定/非后代不变，不证明下游
效应（如 probe push 位移）跨规则 context 不变，更不证明
SCM 条件变量可 do；O3 未关闭。下一项：至少一个条件变量
真 do 接口过三子测，或明确做不到并降级声称（有界计划
第 2 节第 2 项）。

## 增量 43：mass 真 do 接口送测（2026-12-29，有界段 3/15）

有界计划第 2 节第 2 项落地：至少一个条件变量获得真 do
接口并过三子测。mass 经新动作 `adjust_mass` 加减负重获得
接口——只改目标质量档（1–3，非法档位具名拒绝、状态不变、
按非法动作扣 1），不触 color/shape/hidden/位置/held；规则
引擎随后按新质量结算：R4 区域总质量边沿判定用新档，
push/lift 代价按新档计（构造 stated case 钉住 R4 跨阈值
触发/解除/再触发与代价读数）。智能体动作选择未接入此
动作，预测路径未改写为 do 演算。

协议事前写死于 `runner.O3_MASS_PROBE_PROTOCOL`
（`o3-mass-probe-v1`，哈希 fda727aa…）：种子为已登记试点
种子 0/1/2/3，context=回合标识 episode-{seed} 不合并；
do 值 {3,1} 交替，每回合每 do 值 4 次、共每 do 值 16 条。
trial 序列 adjust_mass(do) → lift → drop 回原格；outcome
用环境真值——do 后 lift 的审计代价（3+新质量，代价引擎按
新质量结算的读数），observed 为 adjust 后真值质量档；非
后代预注册 target_color/shape/held/position（adjust 后
真值快照）。目标资格（初始状态判定）：原格整列上方无物体、
drop 稳定、任一 R4 在目标质量取最大值 3 时区域总质量仍
< theta（probe 内 R4 边沿不可达，position 非后代声明在此
资格范围内成立）；声称范围限于满足资格的目标，不外推 R4
边沿/被压等情形。送测记录绑 runner 工件链字段补述：每条
provenance 带 `runner_chain`（artifact 名、protocol_id/
protocol_hash、episode_seed、initial_state_hash、audit_steps
清单、单条 record_digest），与审计日志步号、真值快照一并
由 `verify_o3_mass_probe_artifact` 独立复核，篡改任一处
具名不一致（增量 42 工件同理绑审计步/快照/初始哈希，
字段形态以本节为准）。

结果：mass 三子测试全 pass（compliance 1.0、不变性/模块性
worst TV 0.0），probe 工件 `do_claims_allowed=['mass']`，
工件摘要 1d75f3fe…；color/shape/hidden 后验仍无 do 接口、
do 声称照常拒绝。普通运行留档不并入送测报告时
do_claims_allowed 仍为空，不冒充已送测。env.py 变更使
freeze-manifest environment 哈希重登记（d9dcec71…），协议/
v1.4 附录/正式种子不变，清单核验通过。未改阈值、未换
种子、未计调参（累计仍 24/50）。

边界：outcome 为代价引擎对新质量的真值读数，证明 mass
do 接口的设定可靠性/映射稳定/非后代不变（资格范围内），
不证明下游位移效应（如 R4 边沿移动、push 位移）跨规则
context 不变，更不证明 color/shape/hidden 可 do；O3
未关闭。有界计划第 2 节两项（held/position 送测、条件
变量真 do）至此完成，下一项 O2 残差归因定义。

## 增量 44：工件链绑定补述（Mlin 审查并入，2026-12-29）

审查指出绑定补述必须补：run_id+种子+回合标识、重放/跨回合
借记录是否已关，补不上标注未关。核查属实：held/position
provenance 此前无 runner_chain，两 probe 均无 run_id，
verify 不查 record context 与所在回合、审计步重用、报告
记录与 provenance 记录集合一致性。增量 44 补齐：每条记录
带 runner_chain（artifact、protocol_id/protocol_hash、
run_id、episode_seed、episode_id、initial_state_hash、
audit_steps、record_digest），工件顶层带 run_id 与
binding_status；verify 逐条核对链字段与所在回合/工件一致，
同一审计步被多条记录重用（工件内重放）、记录借到另一回合
（跨回合借记录）、报告与 provenance 记录集合不一致，均具名
拒绝——stated case 证明篡改后重算 artifact_digest 仍被点名。
协议哈希随 runner_chain_fields 变更：held 95ea7ae8…、
mass 7472ebac…（旧 fda727aa… 作废）；artifact_digest 含
run_id、逐运行不同，旧工件摘要 1d75f3fe… 口径作废留痕。

未关（如实标注）：run_id 为每次运行随机生成，但无外部运行
登记表/签名密钥，整份工件重放冒充新运行、或照抄全部字段
重算所有哈希的伪造，verify 无法区分；
binding_status.cross_run_replay_registry=
not_implemented_unclosed。绑定只证明工件内一致，不证明
来源真实性；关闭须外部登记（run_id 预登记或工件哈希链式
留档），有界段内不假装解决。下一项 S10 观察维处置。

## 增量 45：整份重放登记关闭（Mlin 审查并入，2026-12-29）

`submit_probe_artifact` 提交时先独立复核、再把 run_id +
artifact_digest 登记进 append-only 哈希链登记表
（`tanjie/run_registry.py`，默认 `~/.creek-ai/run-registry.jsonl`，
`CREEK_AI_RUN_REGISTRY` 可改，文件锁串行化）。同一 run_id
或同一 digest 重复提交具名拒绝——整份照抄、换 run_id 重放、
冒用 run_id 均过不了；登记表链断/篡改大声拒绝续写；坏工件
不登记不占 run_id。`verify_*` 保持纯复核可重复核验。
边界：无签名密钥，伪造抢先首次登记、登记表整体删除/替换
仍未关；登记证明首次提交唯一性、不证明来源真实性。
binding_status 相应更新，O3 未关闭。
