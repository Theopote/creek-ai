"""规则家族 R1-R7（协议第 2 节）与规则集采样、难度分级、变天变更。

R8 封存规则形式不在本模块实现，见 sealed.py 的独立保管方接口（协议 10.1）。
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Optional

RULE_TYPES = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")
# 冲突优先级（协议 2.2）：R7>R3>R6>R2>R1；R4/R5 为事件型，排在 R6 之后、R2 之前结算
PRIORITY = {"R7": 0, "R3": 1, "R6": 2, "R4": 3, "R5": 4, "R2": 5, "R1": 6}
CHAIN_LIMIT = 3  # R6 链长上限（协议 2.1）


@dataclass
class Rule:
    """规则 = (type, trigger_condition, effect, params)（协议 2.1）。

    predicate: {"attr": "color"|"shape"|"hidden"|"any", "value": int|None}
    params 按类型：
      R1: {k}
      R2: {link_by: "color"|"hidden"}
      R3: {}（支撑倒塌开关型）
      R4: {theta, zone: "left"|"right", effect_color, effect_dx}
      R5: {delay, effect_dx}
      R6: {}（链式传播开关型）
      R7: {target_type}
    """

    rule_id: str
    type: str
    predicate: dict = field(default_factory=lambda: {"attr": "any", "value": None})
    params: dict = field(default_factory=dict)

    def references_hidden(self) -> bool:
        return self.predicate.get("attr") == "hidden" or self.params.get("link_by") == "hidden"

    def matches(self, obj) -> bool:
        attr = self.predicate.get("attr", "any")
        if attr == "any":
            return True
        return getattr(obj, attr) == self.predicate.get("value")

    def to_dict(self) -> dict:
        return asdict(self)


def _sample_predicate(rng: random.Random, allow_hidden: bool) -> dict:
    attrs = ["any", "color", "shape"] + (["hidden"] if allow_hidden else [])
    attr = rng.choice(attrs)
    if attr == "any":
        return {"attr": "any", "value": None}
    domain = {"color": 4, "shape": 3, "hidden": 2}[attr]
    return {"attr": attr, "value": rng.randrange(domain)}


def sample_rule(rng: random.Random, rule_type: str, idx: int, allow_hidden: bool = True) -> Rule:
    """在参数定义域内均匀采样一条规则（协议 2.2）。"""
    rid = f"{rule_type}-{idx}"
    if rule_type == "R1":
        return Rule(rid, "R1", _sample_predicate(rng, allow_hidden), {"k": rng.choice([1, 2])})
    if rule_type == "R2":
        link_by = rng.choice(["color", "hidden"] if allow_hidden else ["color"])
        return Rule(rid, "R2", {"attr": "any", "value": None}, {"link_by": link_by})
    if rule_type == "R3":
        return Rule(rid, "R3")
    if rule_type == "R4":
        return Rule(
            rid, "R4",
            _sample_predicate(rng, allow_hidden),
            {"theta": rng.choice([4, 5, 6]), "zone": rng.choice(["left", "right"]),
             "effect_color": rng.randrange(4), "effect_dx": rng.choice([-1, 1])},
        )
    if rule_type == "R5":
        return Rule(rid, "R5", _sample_predicate(rng, allow_hidden),
                    {"delay": rng.choice([1, 2, 3]), "effect_dx": rng.choice([-1, 1])})
    if rule_type == "R6":
        return Rule(rid, "R6")
    if rule_type == "R7":
        # 抑制：指定类别物体在场时 target_type 规则失效
        pred = _sample_predicate(rng, allow_hidden)
        if pred["attr"] == "any":
            pred = {"attr": "color", "value": rng.randrange(4)}
        return Rule(rid, "R7", pred,
                    {"target_type": rng.choice(["R1", "R2", "R4", "R5", "R6"])})
    raise ValueError(f"未知规则类型 {rule_type}（R8 为封存形式，不在此实现）")


def difficulty_of(rule_set: list[Rule]) -> str:
    """难度分级（协议 2.3）。"""
    types = {r.type for r in rule_set}
    if types & {"R6", "R7"} or any(r.references_hidden() for r in rule_set):
        return "hard"
    if types & {"R3", "R4", "R5"}:
        return "medium"
    return "simple"


def rule_type_diversity(rule_set: list[Rule]) -> dict:
    """规则类型多样性协变量（协议 v1.1 2.3，评估方字段）。

    定义：以回合实际规则集的类型构成计算——
    - rule_types：排序后的实际类型集合；
    - type_counts：各类型规则条数；
    - distinct_type_count：类型集合大小（协议 2.3 的协变量本体，
      简单难度 1-2、其余 3；变天增删后可为 2-4）；
    - shannon_entropy_bits：类型比例的 Shannon 熵 H=-Σ p·log2(p)，
      三类型各一条时 H=log2(3)≈1.585，R1/R1/R2 时 H≈0.918；
    - effective_type_count：2^H，等效等频类型数（三类型=3，
      R1/R1/R2≈1.89），便于跨难度直观比较；
    - diversity_index：distinct_type_count / rule_count，∈(0,1]。
    空规则集各量为 0（不应发生，仅防除零）。
    """
    counts = Counter(r.type for r in rule_set)
    n = sum(counts.values())
    if n == 0:
        return {"rule_types": [], "type_counts": {}, "rule_count": 0,
                "distinct_type_count": 0, "shannon_entropy_bits": 0.0,
                "effective_type_count": 0.0, "diversity_index": 0.0}
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return {
        "rule_types": sorted(counts),
        "type_counts": dict(sorted(counts.items())),
        "rule_count": n,
        "distinct_type_count": len(counts),
        "shannon_entropy_bits": entropy,
        "effective_type_count": 2.0 ** entropy,
        "diversity_index": len(counts) / n,
    }


def sample_rule_set(rng: random.Random, difficulty: str) -> list[Rule]:
    """采样 3 条规则的规则集。

    冲突 1 裁决（协议 v1.1 2.2/2.3 已冻结）：简单难度仅 R1/R2、
    允许类型重复但谓词不同，跨难度比较报告规则类型多样性协变量
    （rule_type_diversity）；中等/困难严格类型不重复。
    """
    if difficulty == "simple":
        types = ["R1", "R2", rng.choice(["R1", "R2"])]
        rng.shuffle(types)
        rules = [sample_rule(rng, t, i, allow_hidden=False) for i, t in enumerate(types)]
        # 保证不引用隐藏类别
        for r in rules:
            if r.type == "R2":
                r.params["link_by"] = "color"
        return rules
    if difficulty == "medium":
        mid = rng.choice(["R3", "R4", "R5"])
        rest = rng.sample(["R1", "R2", "R3", "R4", "R5"], 3)
        if mid not in rest:
            rest[0] = mid
        return [sample_rule(rng, t, i, allow_hidden=False) for i, t in enumerate(rest)]
    if difficulty == "hard":
        types = rng.sample(list(RULE_TYPES), 3)
        if not (set(types) & {"R6", "R7"}):
            types[0] = rng.choice(["R6", "R7"])
        rules = [sample_rule(rng, t, i, allow_hidden=True) for i, t in enumerate(types)]
        if difficulty_of(rules) != "hard":  # 兜底：强制一条引用隐藏类别
            for r in rules:
                if r.type == "R2":
                    r.params["link_by"] = "hidden"
                    break
            else:
                rules[0].predicate = {"attr": "hidden", "value": rng.randrange(2)}
        return rules
    raise ValueError(f"未知难度 {difficulty}")


# 难度配比（协议 2.3）：观察/干预关 4:4:2，迁移/变天关 2:4:4
DIFFICULTY_WEIGHTS = {
    "observe": (0.4, 0.4, 0.2),
    "intervene": (0.4, 0.4, 0.2),
    "transfer": (0.2, 0.4, 0.4),
    "shift": (0.2, 0.4, 0.4),
}


def sample_difficulty(rng: random.Random, stage: str) -> str:
    w = DIFFICULTY_WEIGHTS[stage]
    return rng.choices(["simple", "medium", "hard"], weights=w)[0]


def combo_key(rule_set: list[Rule]) -> str:
    return "+".join(sorted(r.type for r in rule_set))


def is_visible_combo(rule_set: list[Rule]) -> bool:
    """可见集/封存集划分（协议 2.4）：组合哈希 60% 可见、40% 封存。

    开发期只允许使用可见集；封存集内容与抽取由独立保管方持有（sealed.py）。
    """
    digest = hashlib.sha256(combo_key(rule_set).encode()).hexdigest()
    return int(digest[:8], 16) % 100 < 60


def sample_visible_rule_set(rng: random.Random, difficulty: str, max_tries: int = 200) -> list[Rule]:
    """开发期采样：只接受可见集组合（协议 2.4、10.1）。"""
    for _ in range(max_tries):
        rs = sample_rule_set(rng, difficulty)
        if is_visible_combo(rs):
            return rs
    # 极端情况下回退到最后一次采样并标注；正常分布下不应发生
    return rs


@dataclass
class RuleChange:
    """变天变更记录（协议 2.5、10.4：幅度只按参数距离定义）。"""

    change_type: str  # param / add_remove / reverse
    detail: str
    param_distance: float


def apply_rule_change(rng: random.Random, rule_set: list[Rule]) -> tuple[list[Rule], RuleChange]:
    """变天变更：改参数 0.4 / 增删一条 0.3 / 反转效应 0.3（协议 2.5）。"""
    new_set = copy.deepcopy(rule_set)
    roll = rng.random()
    if roll < 0.4:
        candidates = [r for r in new_set if r.type in ("R1", "R4", "R5")]
        if not candidates:
            candidates = new_set
        target = rng.choice(candidates)
        old = copy.deepcopy(target.params)
        if target.type == "R1":
            target.params["k"] = 2 if target.params["k"] == 1 else 1
        elif target.type == "R4":
            target.params["theta"] = rng.choice([t for t in (4, 5, 6) if t != target.params["theta"]])
        elif target.type == "R5":
            target.params["delay"] = rng.choice([d for d in (1, 2, 3) if d != target.params["delay"]])
        else:
            target.predicate = _sample_predicate(rng, allow_hidden=True)
        dist = 1.0
        return new_set, RuleChange("param", f"{target.rule_id} {old}->{target.params}", dist)
    if roll < 0.7:
        if rng.random() < 0.5 and len(new_set) > 1:
            removed = new_set.pop(rng.randrange(len(new_set)))
            return new_set, RuleChange("add_remove", f"remove {removed.rule_id}", 1.0)
        existing = {r.type for r in new_set}
        choices = [t for t in RULE_TYPES if t not in existing] or list(RULE_TYPES)
        added = sample_rule(rng, rng.choice(choices), len(new_set), allow_hidden=True)
        new_set.append(added)
        return new_set, RuleChange("add_remove", f"add {added.rule_id}", 1.0)
    # 反转效应方向
    candidates = [r for r in new_set if "effect_dx" in r.params or r.type == "R1"]
    if candidates:
        target = rng.choice(candidates)
        if "effect_dx" in target.params:
            target.params["effect_dx"] = -target.params["effect_dx"]
        else:
            target.params["k"] = -target.params["k"]  # R1 反向位移
        return new_set, RuleChange("reverse", f"reverse {target.rule_id}", 2.0)
    target = rng.choice(new_set)
    target.predicate = _sample_predicate(rng, allow_hidden=True)
    return new_set, RuleChange("reverse", f"reverse-predicate {target.rule_id}", 1.0)
