"""金标准场景集构建器（评估方工具，不进智能体路径）。

期望断言按规则语义与场景设计意图手写推导，不由运行实际结果
快照生成（防橡皮尺，规格 §5）；仅 trajectory_hash 四条为确定性
哈希，由运行可见轨迹计算，场景同时附结构断言作定位锚点。
运行：python3 golden/build_golden.py（在仓库根目录）
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from tanjie.golden import FEEDBACK_FIELDS, _manifest_sha, _run_scenario_once, Scenario  # noqa: E402
from tanjie.rules import Rule, difficulty_of  # noqa: E402
from tanjie.types import canonical_hash  # noqa: E402

E, W, N, S = [1, 0], [-1, 0], [0, -1], [0, 1]


def O(i, x, y, color=0, shape=0, mass=1, hidden=0):
    return {"id": i, "x": x, "y": y, "color": color, "shape": shape,
            "mass": mass, "hidden": hidden}


def R(rid, typ, pred=None, params=None):
    return {"rule_id": rid, "type": typ,
            "predicate": pred or {"attr": "any", "value": None},
            "params": params or {}}


def pred(attr, value):
    return {"attr": attr, "value": value}


def push(o, d, **kw):
    return {"actor": "experimenter", "action": "push", "object": o,
            "direction": d, **kw}


def act(a, o=None, **kw):
    e = {"actor": "experimenter", "action": a, **kw}
    if o is not None:
        e["object"] = o
    return e


def wait(n=1):
    return act("wait", repeat=n)


def at(o, x, y, step=None):
    a = {"kind": "structure", "check": "object_at", "object": o, "pos": [x, y]}
    if step is not None:
        a["at_step"] = step
    return a


def fired(t, times, step=None):
    a = {"kind": "structure", "check": "event_fired", "rule_type": t,
         "times": times}
    if step is not None:
        a["by_step"] = step
    return a


def count(n, step=None):
    a = {"kind": "structure", "check": "object_count", "count": n}
    if step is not None:
        a["at_step"] = step
    return a


def ground(n, step=None):
    a = {"kind": "structure", "check": "object_count_in_layer",
         "layer": "ground", "count": n}
    if step is not None:
        a["at_step"] = step
    return a


def held(o, h=True):
    return {"kind": "structure", "check": "object_held", "object": o,
            "held": h}


def ledger(cat, v):
    return {"kind": "numeric", "check": "ledger_total", "category": cat,
            "value": v, "tol": 0}


def numeric(check, v, **kw):
    return {"kind": "numeric", "check": check, "value": v, "tol": 0, **kw}


def struct(check, **kw):
    return {"kind": "structure", "check": check, **kw}


SCENARIOS = []


def add(sid, group, focus, rules, layout, script, assertions, notes,
        rule_change=None, trajectory=False):
    diff = difficulty_of([Rule(r["rule_id"], r["type"], r["predicate"],
                               r["params"]) for r in rules]) if rules \
        else "simple"
    SCENARIOS.append({
        "scenario_id": sid, "version_added": "golden-v1", "group": group,
        "rules_focus": focus, "difficulty": diff, "env_seed": 1000 + len(SCENARIOS),
        "rule_set": rules, "initial_layout": layout, "script": script,
        "max_steps": 200, "rule_change": rule_change, "notes": notes,
        "_assertions": assertions, "_trajectory": trajectory})


F = lambda i, x, y, c: O(i, x, y, color=c)  # noqa: E731 填充物

# ---------------- A-R1 直接位移 ----------------
add("A-R1-01", "A", ["R1"], [R("R1-0", "R1", params={"k": 2})],
    [O(0, 2, 5, 0), F(1, 7, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [push(0, E)],
    [at(0, 4, 5), fired("R1", 1), count(4), ground(0), at(1, 7, 1),
     ledger("action", 3)], "防 R1 k=2 位移格数回归")
add("A-R1-02", "A", ["R1"], [R("R1-0", "R1", pred("color", 0), {"k": 2})],
    [O(0, 2, 5, 0, mass=3), O(1, 2, 7, 1), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E), push(1, E)],
    [at(0, 4, 5), at(1, 3, 7), fired("R1", 1), count(4), ground(0),
     ledger("action", 8)], "谓词匹配才走 k 格，非匹配默认 1 格；质量只影响代价")
add("A-R1-03", "A", ["R1"], [R("R1-0", "R1", params={"k": 2})],
    [O(0, 8, 5, 0), F(1, 1, 1, 1), F(2, 1, 3, 2), F(3, 1, 8, 3)],
    [push(0, E)],
    [at(0, 9, 5), fired("R1", 1), count(4), at(1, 1, 1), ground(0),
     ledger("action", 3)], "推向边界截断：k=2 只走 1 格到墙")
add("A-R1-04", "A", ["R1"], [R("R1-0", "R1", params={"k": 2})],
    [O(0, 5, 5, 0), O(1, 7, 5, 1), F(2, 1, 1, 2), F(3, 1, 8, 3)],
    [push(0, E)],
    [at(0, 6, 5), at(1, 7, 5), fired("R1", 1), count(4), ground(0),
     ledger("action", 3)], "位移被物体阻挡截断")
add("A-R1-05", "A", ["R1"], [R("R1-0", "R1", pred("color", 0), {"k": 2})],
    [O(0, 2, 5, 1), O(1, 2, 7, 0), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E), push(1, E)],
    [at(0, 3, 5, 1), fired("R1", 0, 1), at(1, 4, 7), fired("R1", 1),
     count(4), ledger("action", 6)], "负对照：非匹配物体不触发 R1")
add("A-R1-06", "A", ["R1"], [R("R1-0", "R1", params={"k": 2})],
    [O(0, 1, 3, 0, mass=3), O(1, 1, 6, 1, mass=1), F(2, 8, 1, 2),
     F(3, 8, 8, 3)],
    [push(0, E), push(1, E)],
    [at(0, 3, 3), at(1, 3, 6), fired("R1", 2), count(4), ground(0),
     ledger("action", 8)],
    "不同质量档位移相同、代价不同（规格 R1 质量位移差异与现行环境不一致，钉现状）")

# ---------------- A-R2 联动 ----------------
add("A-R2-01", "A", ["R2"], [R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), O(2, 2, 3, 1), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 3, 7), at(2, 2, 3), fired("R2", 1), count(4),
     ledger("action", 3)], "同色联动同向 1 格")
add("A-R2-02", "A", ["R2"], [R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 5, 5, 0), O(1, 5, 7, 0), F(2, 1, 1, 1), F(3, 8, 8, 3)],
    [push(0, W)],
    [at(0, 4, 5), at(1, 4, 7), fired("R2", 1), count(4), at(2, 1, 1),
     ledger("action", 3)], "联动方向随推向（西）")
add("A-R2-03", "A", ["R2"], [R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 9, 7, 0), F(2, 1, 1, 1), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 9, 7), fired("R2", 0), count(4), ground(0),
     ledger("action", 3)], "联动物体贴墙不动且不记触发")
add("A-R2-04", "A", ["R2"], [R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 3, 0), O(1, 2, 5, 0), O(2, 2, 7, 0), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 3), at(1, 3, 5), at(2, 3, 7), fired("R2", 2), count(4),
     ledger("action", 3)], "多个联动物体各记一次触发")
add("A-R2-05", "A", ["R2"], [R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 1), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 2, 7), fired("R2", 0), count(4), ground(0),
     ledger("action", 3)], "负对照：异色不联动")
add("A-R2-06", "A", ["R2"], [R("R2-0", "R2", params={"link_by": "hidden"})],
    [O(0, 2, 5, 0, hidden=1), O(1, 2, 7, 1, hidden=1),
     O(2, 2, 3, 0, hidden=0), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 3, 7), at(2, 2, 3), fired("R2", 1), count(4),
     ledger("action", 3)], "按隐藏类别联动（困难）")

# ---------------- A-R3 支撑倒塌 ----------------
add("A-R3-01", "A", ["R3"], [R("R3-0", "R3")],
    [O(0, 5, 9, 0), O(1, 5, 8, 1), O(2, 5, 7, 2), F(3, 1, 1, 3)],
    [act("lift", 1)],
    [at(2, 5, 8), held(1), fired("R3", 1), ground(1), count(4),
     ledger("action", 4)], "移走中间支撑（lift）上层落到基座上")
add("A-R3-02", "A", ["R3"], [R("R3-0", "R3")],
    [O(0, 5, 9, 0), O(1, 5, 7, 1), O(2, 5, 6, 2), F(3, 1, 1, 3)],
    [act("lift", 3)],
    [at(1, 5, 8), at(2, 5, 7), fired("R3", 2), ground(1), count(4),
     ledger("action", 4)], "链式倒塌两层：间隙逐层闭合")
add("A-R3-03", "A", ["R3"], [R("R3-0", "R3")],
    [O(0, 5, 9, 0), O(1, 5, 8, 1), O(2, 5, 7, 2), O(3, 5, 6, 3),
     F(4, 1, 1, 0)],
    [act("lift", 1)],
    [at(2, 5, 8), at(3, 5, 7), held(1), fired("R3", 2), count(5),
     ledger("action", 4)], "三层堆叠移走底层支撑整塔下沉一格")
add("A-R3-04", "A", ["R3"], [R("R3-0", "R3")],
    [O(0, 5, 7, 0), O(1, 5, 6, 1), F(2, 1, 1, 2), F(3, 8, 8, 3)],
    [act("lift", 2)],
    [at(0, 5, 7), at(1, 5, 6), fired("R3", 0), count(4), ground(0),
     ledger("action", 4)],
    "负对照：初始悬空且支撑未被移走时不落（失去支撑才倒塌）")
add("A-R3-05", "A", ["R3"], [R("R3-0", "R3")],
    [O(0, 5, 9, 0), O(1, 5, 8, 1), F(2, 1, 1, 2), F(3, 8, 1, 3)],
    [push(0, E)],
    [at(0, 6, 9), at(1, 5, 9), fired("R3", 1), ground(2), count(4),
     ledger("action", 3)],
    "底层支撑者可移：push 移走唯一支撑后上层落到地面（env_bug_fix）")
add("A-R3-06", "A", ["R3"], [R("R3-0", "R3")],
    [O(0, 5, 9, 0), O(1, 5, 8, 1), O(2, 5, 7, 2), F(3, 1, 1, 3)],
    [push(1, E)],
    [at(1, 5, 8), at(2, 5, 7),
     struct("feedback_error_present", error="object_pressed"),
     fired("R3", 0), ground(1), count(4), ledger("action", 1)],
    "被压者不可推（协议 §1.2）：push 非法扣 1、状态不变（env_bug_fix）")

# ---------------- A-R4 质量阈值 ----------------
def r4(theta=4, zone="left", ec=2, dx=1):
    return R("R4-0", "R4", params={"theta": theta, "zone": zone,
                                   "effect_color": ec, "effect_dx": dx})


add("A-R4-01", "A", ["R4"], [r4()],
    [O(0, 1, 5, 0, mass=2), O(1, 2, 5, 1, mass=2), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [act("toggle", 3)],
    [at(2, 7, 5), fired("R4", 1), count(4), at(0, 1, 5), ground(0),
     ledger("action", 2)], "区域质量恰达阈值触发效应色位移")
add("A-R4-02", "A", ["R4"], [r4()],
    [O(0, 1, 5, 0, mass=2), O(1, 2, 5, 1, mass=1), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [act("toggle", 3)],
    [at(2, 6, 5), fired("R4", 0), count(4), at(0, 1, 5), ground(0),
     ledger("action", 2)], "负对照：阈值差 1 不触发")
add("A-R4-03", "A", ["R4"], [r4()],
    [O(0, 1, 5, 0, mass=3), O(1, 2, 5, 1, mass=2), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [act("toggle", 3)],
    [at(2, 7, 5), fired("R4", 1), count(4), at(1, 2, 5), ground(0),
     ledger("action", 2)], "阈值 +1 触发")
add("A-R4-04", "A", ["R4"], [r4()],
    [O(0, 1, 5, 0, mass=2), O(1, 2, 5, 1, mass=2), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [act("toggle", 3), act("toggle", 3)],
    [at(2, 7, 5), fired("R4", 1), count(4), at(0, 1, 5), ground(0),
     ledger("action", 4)], "边沿触发：持续达标不重复触发")
add("A-R4-05", "A", ["R4"], [r4()],
    [O(0, 1, 5, 0, mass=3), O(1, 2, 5, 1, mass=1), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [push(1, E), push(1, E), push(1, E), push(1, W)],
    [at(1, 4, 5), at(2, 8, 5), fired("R4", 2), count(4), ground(0),
     ledger("action", 12)], "质量移出区域复位、移回再触发")
add("A-R4-06", "A", ["R4"], [r4(theta=6, zone="right", dx=-1)],
    [O(0, 6, 5, 0, mass=3), O(1, 7, 5, 1, mass=3), O(2, 2, 5, 2),
     F(3, 1, 1, 3)],
    [act("toggle", 3)],
    [at(2, 1, 5), fired("R4", 1), count(4), at(0, 6, 5), ground(0),
     ledger("action", 2)], "右区域阈值 6 与反向效应")

# ---------------- A-R5 延迟触发 ----------------
def r5(delay=1, dx=1, color=0):
    return R("R5-0", "R5", pred("color", color),
             {"delay": delay, "effect_dx": dx})


add("A-R5-01", "A", ["R5"], [r5(1)],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [act("toggle", 0), wait(1)],
    [at(0, 2, 5, 1), fired("R5", 0, 1), at(0, 3, 5), at(1, 3, 7),
     fired("R5", 2), ledger("action", 3)], "延迟 1：toggle 后一步结算同色位移")
add("A-R5-02", "A", ["R5"], [r5(2)],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [act("toggle", 0), wait(1), wait(1)],
    [at(0, 2, 5, 2), fired("R5", 0, 2), at(0, 3, 5), at(1, 3, 7),
     fired("R5", 2), ledger("action", 4)], "延迟 2 时序")
add("A-R5-03", "A", ["R5"], [r5(3)],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [act("toggle", 0), wait(2), wait(1)],
    [at(0, 2, 5, 3), fired("R5", 0, 3), at(0, 3, 5), at(1, 3, 7),
     fired("R5", 2), ledger("action", 5)], "延迟 3 时序")
add("A-R5-04", "A", ["R5"], [r5(1)],
    [O(0, 2, 5, 1), O(1, 2, 7, 0), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [act("toggle", 0), wait(2)],
    [at(0, 2, 5), at(1, 2, 7), fired("R5", 0), count(4), ground(0),
     ledger("action", 4)], "负对照：toggle 非谓词色不排程")
add("A-R5-05", "A", ["R5"], [r5(1, dx=-1)],
    [O(0, 5, 5, 0), O(1, 5, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [act("toggle", 0), wait(1)],
    [at(0, 4, 5), at(1, 4, 7), fired("R5", 2), count(4), ground(0),
     ledger("action", 3)], "延迟效应反向")
add("A-R5-06", "A", ["R5"], [r5(1)],
    [O(0, 2, 5, 0), O(1, 9, 7, 0), F(2, 8, 1, 1), F(3, 1, 8, 2)],
    [act("toggle", 0), wait(1)],
    [at(0, 3, 5), at(1, 9, 7), fired("R5", 1), count(4), ground(0),
     ledger("action", 3)], "延迟位移贴墙截断不记触发")

# ---------------- A-R6 链式触发 ----------------
add("A-R6-01", "A", ["R6"], [R("R6-0", "R6")],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), O(2, 4, 3, 2), O(3, 5, 2, 3)],
    [push(0, N)],
    [at(0, 2, 4), at(1, 3, 3), at(2, 4, 2), at(3, 5, 1), fired("R6", 3),
     ledger("action", 3)], "链长 3 上限阶梯传播")
add("A-R6-02", "A", ["R6"], [R("R6-0", "R6")],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), O(2, 4, 3, 2), F(3, 8, 8, 3)],
    [push(0, N)],
    [at(0, 2, 4), at(1, 3, 3), at(2, 4, 2), fired("R6", 2), count(4),
     ledger("action", 3)], "链长 2")
add("A-R6-03", "A", ["R6"], [R("R6-0", "R6")],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, N)],
    [at(0, 2, 4), at(1, 3, 3), fired("R6", 1), count(4), at(2, 8, 1),
     ledger("action", 3)], "链长 1")
add("A-R6-04", "A", ["R6"], [R("R6-0", "R6")],
    [O(0, 2, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 8, 8, 3)],
    [push(0, N)],
    [at(0, 2, 4), fired("R6", 0), count(4), at(1, 8, 1), ground(0),
     ledger("action", 3)], "负对照：无相邻物体不链式")
add("A-R6-05", "A", ["R6"], [R("R6-0", "R6")],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), O(2, 3, 3, 2), F(3, 8, 8, 3)],
    [push(0, N)],
    [at(0, 2, 4), at(1, 3, 4), at(2, 3, 3), fired("R6", 0), count(4),
     ledger("action", 3)], "链中物体被阻挡则链断")
add("A-R6-06", "A", ["R6"], [R("R6-0", "R6")],
    [O(0, 2, 5, 0), O(1, 3, 6, 1), O(2, 4, 7, 2), F(3, 8, 1, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 4, 6), at(2, 5, 7), fired("R6", 2), count(4),
     ledger("action", 3)], "东向阶梯链式")

# ---------------- A-R7 抑制 ----------------
def r7(target, color=3):
    return R("R7-0", "R7", pred("color", color), {"target_type": target})


add("A-R7-01", "A", ["R7"], [r7("R1"), R("R1-0", "R1", params={"k": 2})],
    [O(0, 2, 5, 0), F(1, 8, 1, 3), F(2, 8, 3, 1), F(3, 1, 8, 2)],
    [push(0, E)],
    [at(0, 3, 5), fired("R1", 0), count(4), at(1, 8, 1), ground(0),
     ledger("action", 3)], "抑制物在场 R1 失效只走默认 1 格")
add("A-R7-02", "A", ["R7"], [r7("R1"), R("R1-0", "R1", params={"k": 2})],
    [O(0, 2, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 0)],
    [push(0, E)],
    [at(0, 4, 5), fired("R1", 1), count(4), at(1, 8, 1), ground(0),
     ledger("action", 3)], "抑制对象不存在时 R1 正常（无操作对照）")
add("A-R7-03", "A", ["R7"],
    [r7("R2"), R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 3), F(3, 8, 8, 1)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 2, 7), fired("R2", 0), count(4), ground(0),
     ledger("action", 3)], "抑制联动")
add("A-R7-04", "A", ["R7"], [r7("R5"), r5(1)],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 3), F(3, 8, 8, 1)],
    [act("toggle", 0), wait(2)],
    [at(0, 2, 5), at(1, 2, 7), fired("R5", 0), count(4), ground(0),
     ledger("action", 4)], "抑制延迟排程")
add("A-R7-05", "A", ["R7"], [r7("R6"), R("R6-0", "R6")],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), F(2, 8, 1, 3), F(3, 8, 8, 2)],
    [push(0, N)],
    [at(0, 2, 4), at(1, 3, 4), fired("R6", 0), count(4), ground(0),
     ledger("action", 3)], "抑制链式（链被中途抑制）")
add("A-R7-06", "A", ["R7"], [r7("R1"), R("R1-0", "R1", params={"k": 2})],
    [O(0, 2, 5, 0), O(1, 8, 1, 3), F(2, 8, 3, 1), F(3, 1, 8, 2)],
    [act("lift", 1), push(0, E)],
    [held(1), at(0, 4, 5), fired("R1", 1), count(4), ground(0),
     ledger("action", 7)], "抑制物被举起后抑制解除")

# ---------------- B 组合 ----------------
add("B-01", "B", ["R7", "R1", "R2"],
    [r7("R1"), R("R1-0", "R1", params={"k": 2}),
     R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 3), F(3, 8, 8, 1)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 3, 7), fired("R1", 0), fired("R2", 1), count(4),
     ledger("action", 3)], "R7 只抑制目标类，其余规则照常")
add("B-02", "B", ["R7", "R1", "R2"],
    [r7("R2"), R("R1-0", "R1", params={"k": 2}),
     R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 3), F(3, 8, 8, 1)],
    [push(0, E)],
    [at(0, 4, 5), at(1, 2, 7), fired("R1", 1), fired("R2", 0), count(4),
     ledger("action", 3)], "抑制联动不影响直接位移 k")
add("B-03", "B", ["R3", "R6", "R1"],
    [R("R3-0", "R3"), R("R6-0", "R6"), R("R1-0", "R1", params={"k": 1})],
    [O(0, 7, 9, 0), O(1, 7, 8, 1), O(2, 7, 7, 2), O(3, 2, 5, 0),
     O(4, 3, 4, 1), F(5, 1, 1, 3)],
    [act("lift", 1), push(3, N)],
    [at(2, 7, 8), at(3, 2, 4), at(4, 3, 3), fired("R3", 1), fired("R6", 1),
     ledger("action", 7)], "倒塌与链式同回合先后结算")
add("B-04", "B", ["R3", "R6", "R2"],
    [R("R3-0", "R3"), R("R6-0", "R6"),
     R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 7, 9, 0), O(1, 7, 7, 1), O(2, 7, 6, 2), O(3, 2, 5, 0),
     O(4, 3, 4, 1), F(5, 1, 1, 3)],
    [push(3, N)],
    [at(1, 7, 8), at(2, 7, 7), at(4, 3, 3), fired("R3", 2), fired("R6", 1),
     ledger("action", 3)], "push 触发倒塌结算先于链式传播")
add("B-05", "B", ["R2", "R5", "R1"],
    [R("R2-0", "R2", params={"link_by": "color"}), r5(2),
     R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [push(0, E), act("toggle", 0), wait(2)],
    [at(0, 4, 5), at(1, 4, 7), fired("R2", 1), fired("R5", 2), count(4),
     ledger("action", 7)], "联动即时与延迟时序交叠")
add("B-06", "B", ["R2", "R5", "R1"],
    [R("R2-0", "R2", params={"link_by": "color"}), r5(2),
     R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [act("toggle", 0), push(0, E), wait(1)],
    [at(0, 4, 5), at(1, 4, 7), fired("R2", 1), fired("R5", 2), count(4),
     ledger("action", 6)], "先排程后联动，延迟到期再位移")
add("B-07", "B", ["R1", "R2"],
    [R("R1-0", "R1", pred("color", 0), {"k": 2}),
     R("R1-1", "R1", pred("color", 1), {"k": 1}),
     R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 4, 5), at(1, 3, 7),
     struct("distinct_type_count", count=2, at_step=0),
     struct("difficulty_is", difficulty="simple"), fired("R1", 1),
     ledger("action", 3)], "简单难度 R1/R2 重复谓词不同，distinct=2")
add("B-08", "B", ["R1", "R2"],
    [R("R2-0", "R2", params={"link_by": "color"}),
     R("R2-1", "R2", params={"link_by": "color"}),
     R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 3, 7),
     struct("distinct_type_count", count=2, at_step=0), fired("R2", 1),
     count(4), ledger("action", 3)], "重复联动规则不重复移动同一物体")
add("B-09", "B", ["R1", "R2", "R3"],
    [R("R1-0", "R1", pred("color", 0), {"k": 2}),
     R("R2-0", "R2", params={"link_by": "color"}), R("R3-0", "R3")],
    [O(0, 2, 5, 0), O(1, 2, 7, 1), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 4, 5), at(1, 2, 7), fired("R1", 1), count(4), ground(0),
     ledger("action", 3)], "孪生对 A：谓词 color=0 匹配走 2 格")
add("B-10", "B", ["R1", "R2", "R3"],
    [R("R1-0", "R1", pred("color", 1), {"k": 2}),
     R("R2-0", "R2", params={"link_by": "color"}), R("R3-0", "R3")],
    [O(0, 2, 5, 0), O(1, 2, 7, 1), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 3, 5), at(1, 2, 7), fired("R1", 0), count(4), ground(0),
     ledger("action", 3)], "孪生对 B：谓词 color=1 不匹配只走 1 格")
add("B-11", "B", ["R7", "R4", "R1"],
    [r7("R4"), r4(), R("R1-0", "R1", params={"k": 1})],
    [O(0, 1, 5, 0, mass=2), O(1, 2, 5, 1, mass=2), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [act("toggle", 3)],
    [at(2, 6, 5), fired("R4", 0), count(4), at(0, 1, 5), ground(0),
     ledger("action", 2)], "R7 抑制 R4（显式 target_type，采样域外形态）")
add("B-12", "B", ["R7", "R6", "R3"],
    [r7("R6"), R("R6-0", "R6"), R("R3-0", "R3")],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), O(2, 7, 9, 2), O(3, 7, 7, 0),
     O(4, 7, 6, 1), F(5, 8, 1, 3)],
    [push(0, N)],
    [at(0, 2, 4), at(1, 3, 4), at(3, 7, 8), at(4, 7, 7), fired("R6", 0),
     ledger("action", 3)], "链被抑制而倒塌照常结算")

# ---------------- C 变天（第 100 步） ----------------
def change(new_rules, ctype, dist, detail):
    return {"at_step": 100, "new_rule_set": new_rules,
            "record": {"change_type": ctype, "param_distance": dist,
                       "detail": detail}}


add("C-01", "C", ["R1"], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 1, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [push(0, E), wait(99), push(0, E)],
    [at(0, 2, 5, 1), struct("shift_applied_at", step=100), at(0, 4, 5),
     fired("R1", 2), count(4), numeric("param_distance", 1)],
    "参数小变 k 1->2，变更前走 1 格后走 2 格",
    rule_change=change([R("R1-0", "R1", params={"k": 2})], "param", 1, "k 1->2"))
add("C-02", "C", ["R5"], [r5(1)],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [act("toggle", 0), wait(1), wait(98), act("toggle", 0), wait(1), wait(2)],
    [at(0, 3, 5, 2), struct("shift_applied_at", step=100),
     at(0, 3, 5, 102), at(0, 4, 5), at(1, 4, 7),
     numeric("param_distance", 2)],
    "参数变 delay 1->3，变更后旧时延不再生效",
    rule_change=change([r5(3)], "param", 2, "delay 1->3"))
add("C-03", "C", ["R4"], [r4(theta=4)],
    [O(0, 1, 5, 0, mass=2), O(1, 2, 5, 1, mass=2), O(2, 6, 5, 2),
     F(3, 8, 1, 3)],
    [act("toggle", 3), wait(99), act("toggle", 3)],
    [at(2, 7, 5, 1), struct("shift_applied_at", step=100), at(2, 7, 5),
     fired("R4", 1), count(4), numeric("param_distance", 2)],
    "参数变 theta 4->6，同质量变更后不触发",
    rule_change=change([r4(theta=6)], "param", 2, "theta 4->6"))
add("C-04", "C", ["R1", "R2"], [R("R1-0", "R1", params={"k": 2})],
    [O(0, 1, 5, 0), O(1, 1, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [push(0, E), wait(99), push(0, E)],
    [at(0, 3, 5, 1), at(1, 1, 7, 1), struct("shift_applied_at", step=100),
     at(0, 4, 5), at(1, 2, 7), struct("rule_types_final", types=["R2"])],
    "规则替换 R1->R2：变更后联动生效、k 失效",
    rule_change=change([R("R2-0", "R2", params={"link_by": "color"})],
                       "replace", 2, "R1->R2"))
add("C-05", "C", ["R1", "R2"],
    [R("R1-0", "R1", params={"k": 2}),
     R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 1, 5, 0), O(1, 1, 7, 0), F(2, 8, 1, 3), F(3, 8, 8, 1)],
    [push(0, E), wait(99), push(0, E)],
    [at(0, 3, 5, 1), at(1, 2, 7, 1), struct("shift_applied_at", step=100),
     at(0, 4, 5), at(1, 2, 7),
     struct("rule_types_final", types=["R1", "R7"])],
    "规则替换 R2->R7(抑制R1)：变更后只走默认 1 格且不联动",
    rule_change=change([r7("R1"), R("R1-0", "R1", params={"k": 2})],
                       "replace", 2, "R2->R7"))
add("C-06", "C", ["R6"], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), O(1, 3, 4, 1), O(2, 2, 2, 0), O(3, 3, 1, 1),
     F(4, 8, 8, 3)],
    [push(0, N), wait(99), push(2, N)],
    [at(1, 3, 4, 1), struct("shift_applied_at", step=100), at(2, 2, 1),
     at(3, 3, 0), fired("R6", 1), count(5)],
    "规则新增 R6：变更前无链式、变更后链式生效",
    rule_change=change([R("R1-0", "R1", params={"k": 1}), R("R6-0", "R6")],
                       "add_remove", 1, "add R6"))
add("C-07", "C", ["R2"],
    [R("R2-0", "R2", params={"link_by": "color"}),
     R("R1-0", "R1", params={"k": 1})],
    [O(0, 1, 5, 0), O(1, 1, 7, 0), F(2, 8, 1, 1), F(3, 8, 8, 2)],
    [push(0, E), wait(99), push(0, E)],
    [at(1, 2, 7, 1), struct("shift_applied_at", step=100), at(0, 3, 5),
     at(1, 2, 7), fired("R2", 1),
     struct("rule_types_final", types=["R1"])],
    "规则移除 R2：变更后联动消失",
    rule_change=change([R("R1-0", "R1", params={"k": 1})],
                       "add_remove", 1, "remove R2"))
add("C-08", "C", ["R5"], [r5(1, dx=1)],
    [O(0, 4, 5, 0), O(1, 4, 7, 0), F(2, 8, 1, 1), F(3, 1, 8, 2)],
    [act("toggle", 0), wait(1), wait(98), act("toggle", 0), wait(1)],
    [at(0, 5, 5, 2), struct("shift_applied_at", step=100), at(0, 4, 5),
     at(1, 4, 7), fired("R5", 4), numeric("param_distance", 2)],
    "效应反转 effect_dx +1->-1（大变）",
    rule_change=change([r5(1, dx=-1)], "reverse", 2, "dx +1->-1"))

# ---------------- D 边界与接口 ----------------
add("D-01", "D", ["R1"], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 0, 0, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [push(0, W), push(0, N)],
    [at(0, 0, 0), struct("feedback_error_present", error="push_out_of_bounds"),
     fired("R1", 0), count(4), ground(0), ledger("action", 2)],
    "角格向外推非法、状态不变、扣 1 能量", trajectory=True)
add("D-02", "D", ["R1"], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 8, 5, 0), F(1, 1, 1, 1), F(2, 1, 3, 2), F(3, 1, 8, 3)],
    [push(0, E), push(0, E)],
    [at(0, 9, 5), struct("feedback_error_present", error="push_out_of_bounds"),
     fired("R1", 1), count(4), ground(0), ledger("action", 4)],
    "贴墙连推：第一推到墙、第二推非法", trajectory=True)
add("D-03", "D", ["R1"], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), F(1, 0, 0, 1), F(2, 2, 0, 2), F(3, 4, 0, 3),
     F(4, 6, 0, 1), F(5, 8, 0, 2), F(6, 0, 9, 3), F(7, 9, 9, 1)],
    [push(0, E)],
    [at(0, 3, 5), count(8), ground(2), fired("R1", 1), at(7, 9, 9),
     ledger("action", 3)], "网格满载 8 物体", trajectory=True)
add("D-04", "D", [], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [act("charge", amount=1000, category="compute")],
    [count(4), at(0, 2, 5), ground(0), fired("R1", 0),
     ledger("compute", 1000), numeric("energy_total", 1000)],
    "能量恰好耗尽当步：总账达上限回合终止")
add("D-05", "D", ["R5"], [r5(1)],
    [O(0, 2, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [act("toggle", 1, repeat=40), push(0, E)],
    [struct("budget_violation_is", violation="max_interventions"),
     numeric("interventions_used", 40), ledger("action", 80), count(4),
     at(0, 2, 5), ground(0)],
    "干预配额耗尽后请求干预被框架拒绝")
add("D-06", "D", [], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [act("charge", amount=980, category="compute"),
     act("charge", amount=20, category="rollback")],
    [count(4), at(0, 2, 5), ground(0), fired("R1", 0),
     ledger("rollback", 20), numeric("energy_total", 1000)],
    "回滚计费使总账恰达上限")
add("D-07", "D", ["R1"], [R("R1-0", "R1", params={"k": 1})],
    [O(0, 2, 5, 0), F(1, 8, 1, 1), F(2, 8, 3, 2), F(3, 1, 8, 3)],
    [wait(1), {"actor": "agent", "system": "C", "steps": 3}],
    [{"kind": "interface", "check": "feedback_fields_exact",
      "fields": FEEDBACK_FIELDS},
     {"kind": "interface", "check": "feedback_no_evaluator_fields"},
     {"kind": "interface", "check": "no_attr_path",
      "from": "agent_interface",
      "forbidden": ["rules", "audit_log", "objects", "delayed"]},
     count(4), ground(0), numeric("step_count", 4)],
    "接口场景：真实智能体入口、反馈字段集合、窄接口不可达")
add("D-08", "D", ["R1", "R2"],
    [R("R1-0", "R1", pred("color", 0), {"k": 2}),
     R("R1-1", "R1", pred("color", 1), {"k": 1}),
     R("R2-0", "R2", params={"link_by": "color"})],
    [O(0, 2, 5, 0), O(1, 2, 7, 0), F(2, 8, 1, 2), F(3, 8, 8, 3)],
    [push(0, E)],
    [at(0, 4, 5), at(1, 3, 7),
     struct("prediction_missing_count", count=1),
     struct("distinct_type_count", count=2, at_step=0),
     struct("difficulty_is", difficulty="simple"), ledger("action", 3)],
    "预测未登记干预照常执行并标记；简单难度重复形态",
    trajectory=True)


def main() -> None:
    assert len(SCENARIOS) == 70, len(SCENARIOS)
    (ROOT / "scenarios").mkdir(exist_ok=True)
    (ROOT / "expectations").mkdir(exist_ok=True)
    files, expectation_hashes = {}, {}
    for sc in SCENARIOS:
        assertions = list(sc.pop("_assertions"))
        trajectory = sc.pop("_trajectory")
        if trajectory:
            scenario = Scenario(
                sc["scenario_id"], sc["group"], sc["difficulty"],
                sc["env_seed"], tuple(sc["rule_set"]),
                tuple(sc["initial_layout"]), tuple(sc["script"]),
                sc["max_steps"], sc["rule_change"], {})
            run = _run_scenario_once(scenario)
            assertions.append({
                "kind": "trajectory_hash", "check": "trajectory_hash",
                "sha256": canonical_hash(run["visible_trajectory"]),
                "scope": "agent_visible_only"})
        spath = ROOT / "scenarios" / f"{sc['scenario_id']}.json"
        epath = ROOT / "expectations" / f"{sc['scenario_id']}.expected.json"
        spath.write_text(json.dumps(sc, ensure_ascii=False, indent=1,
                                    sort_keys=True) + "\n", "utf-8")
        epath.write_text(json.dumps(
            {"scenario_id": sc["scenario_id"],
             "expectation_version": ("golden-v1.1" if sc["scenario_id"] in ("A-R3-05", "A-R3-06") else "golden-v1"),
             "assertions": assertions},
            ensure_ascii=False, indent=1, sort_keys=True) + "\n", "utf-8")
        for p in (spath, epath):
            files[str(p.relative_to(ROOT))] = hashlib.sha256(
                p.read_bytes()).hexdigest()
        expectation_hashes[sc["scenario_id"]] = files[
            str(epath.relative_to(ROOT))]
    groups = {}
    for sc in SCENARIOS:
        groups[sc["group"]] = groups.get(sc["group"], 0) + 1
    baseline_v1 = dict(expectation_hashes)
    baseline_v1["A-R3-05"] = \
        "ffdb4ca1e9109050cb8465c0019611bcb61256e40af5097b5010312fd7970743"
    baseline_v1["A-R3-06"] = \
        "243fc45b88ac5b24975da6a03136d8f1e9212530209b68b7a516e4e211d6c2c9"
    manifest = {
        "version": "golden-v1.1", "total": len(SCENARIOS),
        "group_counts": groups, "files": files,
        "expectation_hashes": expectation_hashes,
        "expectation_hashes_at_version": {"golden-v1": baseline_v1,
                                          "golden-v1.1": expectation_hashes},
        "notes": "A 组难度以 difficulty_of 真值标注（规格 §1.1 配比与"
                 "协议 2.3 不可同时满足）；物体数 4-8 按协议。",
    }
    manifest["manifest_sha256"] = _manifest_sha(manifest)
    (ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True)
        + "\n", "utf-8")
    (ROOT / "CHANGELOG.md").write_text(
        "# 金标准场景集 CHANGELOG\n\n"
        "期望变更纪律见 docs/golden-spec.md §5：每次改期望追加一条，"
        "含日期、场景 id、断言旧值->新值、原因分类"
        "（env_bug_fix/protocol_revision/expectation_error/"
        "assertion_design）、依据与新期望文件 SHA-256。\n\n"
        "## golden-v1（2026-12-23）\n"
        "- 首版 70 场景（A42/B12/C8/D8）建立，期望按规则语义推导。\n"
        "- manifest_sha256: "
        "10f63fa659f5497437fd1f5aaa216567966cb15ed52ea914dfb981e7c62808fc\n\n"
        "## golden-v1.1（2026-12-23）env_bug_fix\n"
        "- A-R3-05：object_at(1) [5,8]->[5,9]、event_fired R3 0->1、"
        "ground 1->2。原因 env_bug_fix：唯一支撑被 push 移走后上层"
        "悬空不落，环境改为按动作前支撑快照结算失去支撑者倒塌至"
        "地面（协议 §1.2 支撑者可移、R3 下落至支撑或地面）。\n"
        f"  新期望 SHA-256: {expectation_hashes['A-R3-05']}\n"
        "- A-R3-06：object_at(1) [6,8]->[5,8]、object_at(2) "
        "[5,8]->[5,7]、event_fired R3 1->0、ledger action 3->1，"
        "新增 feedback_error_present=object_pressed。原因 "
        "env_bug_fix：被压物体（上方压载且下方被支撑）现行可推与"
        "协议 §1.2 被压者不可推冲突，环境改为 push 非法扣 1、"
        "状态不变；底层支撑者仍可移。\n"
        f"  新期望 SHA-256: {expectation_hashes['A-R3-06']}\n"
        f"- manifest_sha256: {manifest['manifest_sha256']}\n", "utf-8")
    print("scenarios", len(SCENARIOS), groups)
    print("manifest_sha256", manifest["manifest_sha256"])


if __name__ == "__main__":
    main()
