# 金标准场景集 CHANGELOG

期望变更纪律见 docs/golden-spec.md §5：每次改期望追加一条，含日期、场景 id、断言旧值->新值、原因分类（env_bug_fix/protocol_revision/expectation_error/assertion_design）、依据与新期望文件 SHA-256。

## golden-v1（2026-12-23）
- 首版 70 场景（A42/B12/C8/D8）建立，期望按规则语义推导。
- manifest_sha256: 10f63fa659f5497437fd1f5aaa216567966cb15ed52ea914dfb981e7c62808fc

## golden-v1.1（2026-12-23）env_bug_fix
- A-R3-05：object_at(1) [5,8]->[5,9]、event_fired R3 0->1、ground 1->2。原因 env_bug_fix：唯一支撑被 push 移走后上层悬空不落，环境改为按动作前支撑快照结算失去支撑者倒塌至地面（协议 §1.2 支撑者可移、R3 下落至支撑或地面）。
  新期望 SHA-256: b2dc2b6c736bab95b3866984820180ba7581917548c0d2c8ae3ae1a2aae9fbcc
- A-R3-06：object_at(1) [6,8]->[5,8]、object_at(2) [5,8]->[5,7]、event_fired R3 1->0、ledger action 3->1，新增 feedback_error_present=object_pressed。原因 env_bug_fix：被压物体（上方压载且下方被支撑）现行可推与协议 §1.2 被压者不可推冲突，环境改为 push 非法扣 1、状态不变；底层支撑者仍可移。
  新期望 SHA-256: 4017bc5ba658cac8b3d88343b42f148c5455400468e88f373910b50e45796eb0
- manifest_sha256: 0446ef14bca2f055608f1cf9b9242321d7b27fb481f428ef7cb7968b0a9db2ad
