"""最小实验环境（协议第 1、2、4 节）。

10x10 网格、4-8 物体、观测噪声 p=0.05、动作代价表、预算计数器框架层强制、
预测登记不可改（含哈希）、审计记录、变天变更调度。
"""
from __future__ import annotations

import copy
import hashlib
import random
import time
import weakref
from dataclasses import dataclass
from typing import Optional

from .rules import (
    CHAIN_LIMIT, PRIORITY, Rule, apply_rule_change, difficulty_of,
    sample_difficulty, sample_visible_rule_set,
)
from .types import (
    Action, AuditRecord, InteroceptiveState, ObjectView, Observation,
    PredictionDistribution, StepFeedback, canonical_hash,
)

GRID = 10
NOISE_P = 0.05
MAX_STEPS = 200
MAX_INTERVENTIONS = 40
ENERGY_BUDGET = 1000.0
WALL_CLOCK_LIMIT_S = 60.0
# 能量总账分类（审查修复第 4 条）：总账 = 动作 + 计算 + 回滚 + 巩固，
# 四类全部参与回合内预算强制。计算折算常数见 costs.py（约定常数，
# 非物理测量；协议修订时须整表进冻结文本）。
ENERGY_CATEGORIES = ("action", "compute", "rollback", "consolidation")


@dataclass
class WorldObject:
    id: int
    x: int
    y: int
    color: int
    shape: int
    mass: int
    hidden: int  # 隐藏类别，不可见（协议 1.1）
    held: bool = False


def action_cost(action: Action, obj: Optional[WorldObject]) -> float:
    """动作代价表（协议 1.2）。"""
    if action.type in ("observe", "wait", "drop"):
        return 1.0
    if action.type == "push":
        return 2.0 + (obj.mass if obj else 1)
    if action.type == "lift":
        return 3.0 + (obj.mass if obj else 1)
    if action.type == "toggle":
        return 2.0
    if action.type == "adjust_mass":
        # 加减负重（增量 43）：基础价 2 + 质量档变化量；非法档
        # 位在 _execute 拒绝并按非法动作扣 1（step 统一处理）。
        if obj is not None and isinstance(action.mass_value, int) \
                and not isinstance(action.mass_value, bool) \
                and 1 <= action.mass_value <= 3:
            return 2.0 + abs(action.mass_value - obj.mass)
        return 1.0
    return 1.0


class BudgetExceeded(Exception):
    """预算计数器强制终止（协议第 4 节）。"""


class GridWorldEnv:
    """协议环境。reset(seed, rule_set_id) / step(action) / register_prediction。"""

    def __init__(self, stage: str = "intervene", difficulty: Optional[str] = None,
                 permutation: Optional[dict] = None, shift: bool = False,
                 scheduled_change_step: Optional[int] = None,
                 scheduled_rule_set: Optional[list] = None,
                 scheduled_change_record: Optional[dict] = None):
        # 确定性变天注入（金标准 C 组，评估方资产）：步数到达时整表
        # 替换规则集并记 shift_record；正式实验不用此通道（随机变天）。
        self.scheduled_change_step = scheduled_change_step
        self.scheduled_rule_set = scheduled_rule_set
        self.scheduled_change_record = scheduled_change_record or {}
        self.stage = stage
        self.difficulty = difficulty
        # 评估方字段：本回合实际难度（多样性协变量分层用，协议 2.3），
        # 不进 Observation/StepFeedback，智能体窄接口不可达。
        self.episode_difficulty: Optional[str] = None
        self.permutation = permutation or {}  # 迁移关颜色/形状映射置换（协议第 5 节）
        self.shift_enabled = shift
        self.objects: list[WorldObject] = []
        self.rules: list[Rule] = []
        self.delayed: list[dict] = []  # 延迟触发队列（隐藏状态）
        self.step_count = 0
        self.energy_used = 0.0
        self.energy_ledger: dict[str, float] = {c: 0.0 for c in ENERGY_CATEGORIES}
        self.interventions_used = 0
        self.done = False
        self.audit_log: list[AuditRecord] = []
        self.predictions: dict[str, dict] = {}
        self._pending_prediction_id: Optional[str] = None
        self._rng = random.Random(0)
        self._env_seed = 0
        self._start_time = 0.0
        self._shift_step: Optional[int] = None
        self.shift_record: Optional[dict] = None
        self._r4_active: set[str] = set()
        self.rule_set_id = ""

    @staticmethod
    def _derive_seed(seed: int, *parts) -> int:
        """环境内部子流种子派生（审查修复 1）：setup/noise/shift-change 分流，
        噪声按步索引派生，与智能体动作序列解耦——同一步同噪声。"""
        text = ":".join([str(seed)] + [str(p) for p in parts])
        return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16)

    @property
    def shift_scheduled_step(self) -> Optional[int]:
        """评估方字段：变天预定时点（未启用为 None），不进智能体可见反馈。"""
        return self._shift_step

    # ---------- 重置 ----------
    def reset(self, seed: int, rule_set_id: str = "",
              rule_set: Optional[list[Rule]] = None,
              objects: Optional[list[WorldObject]] = None) -> Observation:
        self._env_seed = seed
        self._rng = random.Random(self._derive_seed(seed, "setup"))
        self.rule_set_id = rule_set_id or f"seed-{seed}"
        if rule_set is not None:
            self.rules = copy.deepcopy(rule_set)
            self.episode_difficulty = difficulty_of(self.rules)
        else:
            diff = self.difficulty or sample_difficulty(self._rng, self.stage)
            self.rules = sample_visible_rule_set(self._rng, diff)
            self.episode_difficulty = diff
        self.objects = copy.deepcopy(objects) if objects is not None else self._sample_objects()
        self.delayed = []
        self.step_count = 0
        self.energy_used = 0.0
        self.energy_ledger = {c: 0.0 for c in ENERGY_CATEGORIES}
        self.interventions_used = 0
        self.done = False
        self.audit_log = []
        self.predictions = {}
        self._pending_prediction_id = None
        self._r4_active = set()
        self.shift_record = None
        self._shift_step = None
        if self.shift_enabled:
            # 变天时点在回合步数 40%-60%（协议 2.5），以 200 步上限为基准
            self._shift_step = int(self._rng.uniform(0.4, 0.6) * MAX_STEPS)
        self._start_time = time.monotonic()
        return self._observe()

    def _sample_objects(self) -> list[WorldObject]:
        rng = self._rng
        n = rng.randint(4, 8)
        cells = [(x, y) for x in range(GRID) for y in range(GRID)]
        rng.shuffle(cells)
        objs = []
        for i in range(n):
            x, y = cells[i]
            # 约 1/4 物体叠放在已有物体上方，产生支撑关系（协议 1.1）
            if objs and rng.random() < 0.25:
                base = rng.choice(objs)
                if base.y > 0 and not any(o.x == base.x and o.y == base.y - 1 for o in objs):
                    x, y = base.x, base.y - 1
            objs.append(WorldObject(
                id=i, x=x, y=y,
                color=rng.randrange(4), shape=rng.randrange(3),
                mass=rng.randint(1, 3), hidden=rng.randrange(2),
            ))
        return objs

    # ---------- 观测 ----------
    def _observe(self) -> Observation:
        # 噪声按 (环境种子, 步数) 派生：同题同一步噪声一致，
        # 不受各系统动作序列/规则结算消耗随机数的影响（审查修复 1）。
        rng = random.Random(self._derive_seed(self._env_seed, "noise",
                                               self.step_count))
        views = []
        for o in self.objects:
            color, shape = o.color, o.shape
            if self.permutation:
                color = self.permutation.get("color", {}).get(color, color)
                shape = self.permutation.get("shape", {}).get(shape, shape)
            if rng.random() < NOISE_P:
                color = rng.choice([c for c in range(4) if c != color])
            if rng.random() < NOISE_P:
                shape = rng.choice([s for s in range(3) if s != shape])
            views.append(ObjectView(o.id, o.x, o.y, color, shape, o.mass, o.held))
        energy_remaining = ENERGY_BUDGET - self.energy_used
        return Observation(
            timestamp=self.step_count, objects=views,
            energy_remaining=energy_remaining, step=self.step_count,
            interoceptive=InteroceptiveState(
                timestamp=self.step_count, energy_remaining=energy_remaining,
                energy_budget=ENERGY_BUDGET),
        )

    # ---------- 预测登记 ----------
    def register_prediction(self, intervention: Action,
                            dist: PredictionDistribution) -> str:
        """干预前登记预测，登记后不可改，含哈希（协议 1.4、11.3）。

        无修改接口；存储深拷贝并以哈希校验完整性。
        """
        dist.normalized()
        payload = {"action": intervention.to_dict(), "dist": dist.to_dict(),
                   "step": self.step_count}
        pid = canonical_hash(payload)[:16]
        if pid in self.predictions:
            pid = pid + f"-{len(self.predictions)}"
        self.predictions[pid] = {"payload": copy.deepcopy(payload),
                                  "hash": canonical_hash(payload)}
        self._pending_prediction_id = pid
        return pid

    def verify_prediction(self, prediction_id: str) -> bool:
        rec = self.predictions.get(prediction_id)
        return bool(rec) and canonical_hash(rec["payload"]) == rec["hash"]

    def _charge_ledger(self, amount: float, category: str) -> None:
        if category not in ENERGY_CATEGORIES:
            raise ValueError(f"未知能量分类 {category!r}")
        if amount < 0:
            raise ValueError("能量计费不得为负")
        self.energy_ledger[category] += amount
        self.energy_used = sum(self.energy_ledger.values())

    def charge_energy(self, amount: float, category: str = "compute") -> StepFeedback:
        """步外能量计费（计算/回滚/巩固），参与回合内预算强制（审查修复第 4 条）。

        超限与动作超限同等处理：不计费、回合终止、审计记 budget_violation，
        返回智能体可见反馈。amount 为按 costs.py 约定常数折算的能量。
        """
        if amount <= 0:
            return StepFeedback(step=self.step_count, cost=0.0, done=self.done,
                                timestamp=self.step_count)
        if self.done or self.energy_used + amount > ENERGY_BUDGET:
            violation = "energy_budget"
            self.done = True
            audit = AuditRecord(self.step_count, {"type": f"charge:{category}"},
                                0.0, budget_violation=violation,
                                error=f"budget_exceeded:{violation}",
                                timestamp=self.step_count)
            audit.cost_breakdown = {category: amount}
            self.audit_log.append(audit)
            return audit.agent_view(done=True)
        self._charge_ledger(amount, category)
        if self.energy_used >= ENERGY_BUDGET:
            self.done = True
        return StepFeedback(step=self.step_count, cost=amount, done=self.done,
                            timestamp=self.step_count)

    def charge_compute(self, energy: float) -> StepFeedback:
        """计算能耗计费（能量单位，折算常数见 costs.py）。"""
        return self.charge_energy(energy, "compute")

    # ---------- 内部工具 ----------
    def _obj(self, obj_id: Optional[int]) -> Optional[WorldObject]:
        for o in self.objects:
            if o.id == obj_id:
                return o
        return None

    def _occupied(self, x: int, y: int, ignore_id: Optional[int] = None) -> bool:
        return any(o.x == x and o.y == y and not o.held and o.id != ignore_id
                   for o in self.objects)

    def _suppressed_types(self) -> set[str]:
        """R7 抑制：指定类别物体在场时目标规则失效（优先级最高）。"""
        suppressed = set()
        for r in self.rules:
            if r.type == "R7" and any(r.matches(o) and not o.held for o in self.objects):
                suppressed.add(r.params.get("target_type"))
        return suppressed

    def _active_rules(self, rule_type: str) -> list[Rule]:
        if rule_type in self._suppressed_types():
            return []
        return [r for r in self.rules if r.type == rule_type]

    def _try_move(self, obj: WorldObject, dx: int, dy: int) -> bool:
        nx, ny = obj.x + dx, obj.y + dy
        if not (0 <= nx < GRID and 0 <= ny < GRID):
            return False
        if self._occupied(nx, ny, ignore_id=obj.id):
            return False
        obj.x, obj.y = nx, ny
        return True

    def _supporters(self) -> dict[int, Optional[int]]:
        """每物体正下方支撑者 id（同列 y+1、未被拿起），无则 None。"""
        out: dict[int, Optional[int]] = {}
        for o in self.objects:
            sup = None
            if not o.held:
                for q in self.objects:
                    if q.id != o.id and not q.held and q.x == o.x \
                            and q.y == o.y + 1:
                        sup = q.id
                        break
            out[o.id] = sup
        return out

    def _collapse(self, firings: list[str],
                  before_supporters: Optional[dict] = None) -> None:
        """R3 支撑倒塌：失去支撑的物体下落至支撑或地面，可连锁。

        结算两类：本步失去支撑者，及同列下方有支撑物但留有间隙者
        （间隙闭合，A-R3-02/B-04/B-12）；初始悬空且同列下方无物
        者不落（A-R3-04 负对照）。旧实现要求同列下方仍有
        物体才下落，唯一支撑被 push 移走后上层悬空不落（A-R3-05
        偏差），现按动作前支撑快照判定失去支撑。
        """
        if not self._active_rules("R3"):
            return
        if before_supporters is None:
            affected = {o.id for o in self.objects if not o.held
                        and o.y < GRID - 1
                        and not self._occupied(o.x, o.y + 1, ignore_id=o.id)
                        and any(q.x == o.x and q.y > o.y and not q.held
                               for q in self.objects)}
        else:
            affected = set()
            for o in self.objects:
                if o.held or o.y >= GRID - 1:
                    continue
                sup_id = before_supporters.get(o.id)
                if sup_id is not None:
                    sup = self._obj(sup_id)
                    if sup is None or sup.held or sup.x != o.x \
                            or sup.y != o.y + 1:
                        affected.add(o.id)
                elif not self._occupied(o.x, o.y + 1, ignore_id=o.id) \
                        and any(q.x == o.x and q.y > o.y and not q.held
                                for q in self.objects):
                    affected.add(o.id)  # 间隙闭合：下方有支撑物未紧贴
            # 上方支撑链随失去支撑者一并倒塌（链式）
            grew = True
            while grew:
                grew = False
                for o in self.objects:
                    if o.id not in affected and not o.held \
                            and before_supporters.get(o.id) in affected:
                        affected.add(o.id)
                        grew = True
        moved = True
        guard = 0
        while moved and guard < 100:
            moved = False
            guard += 1
            for o in sorted(self.objects, key=lambda v: -v.y):
                if o.id not in affected or o.held or o.y >= GRID - 1:
                    continue
                if not self._occupied(o.x, o.y + 1, ignore_id=o.id):
                    o.y += 1
                    moved = True
                    firings.append("R3")

    def _chain_propagate(self, moved_ids: set[int], dx: int, dy: int,
                         firings: list[str], audit_flags: dict) -> None:
        """R6 链式触发：移动物体带动相邻物体同向移动，链长上限 3，超限截断并记录。"""
        if not self._active_rules("R6"):
            return
        frontier = set(moved_ids)
        depth = 0
        while frontier:
            depth += 1
            if depth > CHAIN_LIMIT:
                audit_flags["truncated_chain"] = True
                break
            next_frontier: set[int] = set()
            for oid in frontier:
                src = self._obj(oid)
                if src is None:
                    continue
                for o in self.objects:
                    if o.id in moved_ids or o.held:
                        continue
                    if abs(o.x - src.x) + abs(o.y - src.y) == 1:
                        if self._try_move(o, dx, dy):
                            moved_ids.add(o.id)
                            next_frontier.add(o.id)
                            firings.append("R6")
            frontier = next_frontier

    def _settle_delayed(self, firings: list[str]) -> None:
        due = [d for d in self.delayed if d["due_step"] < self.step_count]
        self.delayed = [d for d in self.delayed if d["due_step"] >= self.step_count]
        for d in due:
            for o in self.objects:
                if not o.held and o.color == d["color"]:
                    if self._try_move(o, d["effect_dx"], 0):
                        firings.append("R5")

    def _check_r4(self, firings: list[str]) -> None:
        """R4 质量阈值：区域总质量 ≥θ 边沿触发开关效应。"""
        for r in self._active_rules("R4"):
            zone = r.params["zone"]
            total = sum(o.mass for o in self.objects if not o.held
                        and ((o.x < GRID // 2) if zone == "left" else (o.x >= GRID // 2)))
            active = total >= r.params["theta"]
            if active and r.rule_id not in self._r4_active:
                self._r4_active.add(r.rule_id)
                for o in self.objects:
                    if not o.held and o.color == r.params["effect_color"]:
                        if self._try_move(o, r.params["effect_dx"], 0):
                            firings.append("R4")
            elif not active:
                self._r4_active.discard(r.rule_id)

    # ---------- 主步进 ----------
    def step(self, action: Action, compute_energy: float = 0.0
             ) -> tuple[Observation, float, bool, StepFeedback]:
        """返回 (观测, 动作代价, done, 智能体可见反馈)。

        评估方审计（含规则触发）只写入 self.audit_log，不随返回值
        交给智能体（审查修复 3）。compute_energy 为本步规划计算的
        折算能量（costs.py 约定常数），与动作代价一并参与预算强制
        并记入总账 compute 分类（审查修复第 4 条）。
        """
        if compute_energy < 0:
            raise ValueError("compute_energy 不得为负")
        if self.done:
            audit = AuditRecord(self.step_count, action.to_dict(), 0.0,
                                error="episode_done", timestamp=self.step_count)
            return self._observe(), 0.0, True, audit.agent_view(done=True)
        obj = self._obj(action.obj_id) if action.obj_id is not None else None
        cost = action_cost(action, obj)
        audit = AuditRecord(self.step_count, action.to_dict(), cost,
                            timestamp=self.step_count)
        # 预算强制（协议第 4 节）：步数/干预/能量/墙钟
        violation = None
        if self.step_count >= MAX_STEPS:
            violation = "max_steps"
        elif action.is_intervention() and self.interventions_used >= MAX_INTERVENTIONS:
            violation = "max_interventions"
        elif self.energy_used + cost + compute_energy > ENERGY_BUDGET:
            violation = "energy_budget"
        elif time.monotonic() - self._start_time > WALL_CLOCK_LIMIT_S:
            violation = "wall_clock"
        if violation:
            self.done = True
            audit.cost = 0.0
            audit.budget_violation = violation
            audit.error = f"budget_exceeded:{violation}"
            self.audit_log.append(audit)
            return self._observe(), 0.0, True, audit.agent_view(done=True)

        # 预测登记检查（协议 11.3：未登记记最差，干预照常执行计费）
        if action.is_intervention():
            if self._pending_prediction_id is None:
                audit.prediction_missing = True
            else:
                audit.prediction_id = self._pending_prediction_id
                self._pending_prediction_id = None
            self.interventions_used += 1

        firings: list[str] = []
        flags: dict = {}
        error = self._execute(action, obj, firings, flags)
        if error:
            # 非法动作扣 1 能量、状态不变（协议 1.2）
            cost = 1.0
            audit.cost = cost
            audit.error = error
        audit.rule_firings = firings
        audit.truncated_chain = bool(flags.get("truncated_chain"))
        audit.cost_breakdown = {"action": cost, "compute": compute_energy}
        self._charge_ledger(cost, "action")
        if compute_energy:
            self._charge_ledger(compute_energy, "compute")
        self.step_count += 1
        self._settle_delayed(firings)
        audit.rule_firings = firings
        # 确定性变天注入（金标准）：步数到达即替换，不提前不滞后
        if self.scheduled_change_step is not None \
                and self.step_count >= self.scheduled_change_step \
                and self.shift_record is None:
            if self.scheduled_rule_set is not None:
                self.rules = copy.deepcopy(self.scheduled_rule_set)
            self.shift_record = {
                "step": self.step_count,
                "change_type": self.scheduled_change_record.get(
                    "change_type", "scheduled"),
                "detail": self.scheduled_change_record.get("detail", ""),
                "param_distance": self.scheduled_change_record.get(
                    "param_distance", 0.0)}
        # 变天变更（协议 2.5）：时点到达时变更规则，不通知智能体
        if self._shift_step is not None and self.step_count >= self._shift_step \
                and self.shift_record is None:
            self.rules, change = apply_rule_change(
                random.Random(self._derive_seed(self._env_seed, "shift-change")),
                self.rules)
            self.shift_record = {"step": self.step_count,
                                 "change_type": change.change_type,
                                 "detail": change.detail,
                                 "param_distance": change.param_distance}
        if self.step_count >= MAX_STEPS or self.energy_used >= ENERGY_BUDGET:
            self.done = True
        self.audit_log.append(audit)
        return self._observe(), cost, self.done, audit.agent_view(done=self.done)

    def _execute(self, action: Action, obj: Optional[WorldObject],
                 firings: list[str], flags: dict) -> Optional[str]:
        """执行动作与规则结算。返回错误码或 None。结算顺序按优先级 R7>R3>R6>R4/R5>R2>R1。"""
        if action.type in ("observe", "wait"):
            return None
        if obj is None:
            return "no_such_object"
        if action.type == "push":
            return self._push(action, obj, firings, flags)
        if action.type == "lift":
            if obj.held:
                return "already_held"
            # 支撑者可 lift 移走，触发 R3 倒塌（协议 1.2）
            before = self._supporters()
            obj.held = True
            self._collapse(firings, before)
            self._check_r4(firings)
            return None
        if action.type == "drop":
            if not obj.held:
                return "not_held"
            if action.cell is None:
                return "missing_cell"
            cx, cy = action.cell
            if not (0 <= cx < GRID and 0 <= cy < GRID) or self._occupied(cx, cy):
                return "cell_occupied"
            before = self._supporters()
            obj.x, obj.y, obj.held = cx, cy, False
            self._collapse(firings, before)
            self._check_r4(firings)
            return None
        if action.type == "toggle":
            if obj.held:
                return "object_held"
            for r in self._active_rules("R5"):
                if r.matches(obj):
                    self.delayed.append({
                        "due_step": self.step_count + r.params["delay"],
                        "color": obj.color,
                        "effect_dx": r.params["effect_dx"],
                    })
                    firings.append("R5-scheduled")
            self._check_r4(firings)
            return None
        if action.type == "adjust_mass":
            # mass 真 do 接口（增量 43）：加减负重只改质量档
            # （1–3），不触 color/shape/hidden/位置/held；随后
            # 规则引擎按新质量结算——R4 区域总质量边沿判定用
            # 新档（push/lift 代价亦按新档计，见 action_cost）。
            # held 物体亦可加减负重，R4 区域总质量只计未 held
            # 物体，放下后按新档参与结算。
            if action.mass_value is None:
                return "missing_mass_value"
            if isinstance(action.mass_value, bool) \
                    or not isinstance(action.mass_value, int) \
                    or not 1 <= action.mass_value <= 3:
                return "invalid_mass_value"
            obj.mass = action.mass_value
            self._check_r4(firings)
            return None
        return "unknown_action"

    def _push(self, action: Action, obj: WorldObject,
              firings: list[str], flags: dict) -> Optional[str]:
        if obj.held:
            return "object_held"
        if action.direction is None:
            return "missing_direction"
        dx, dy = action.direction
        if abs(dx) + abs(dy) != 1:
            return "invalid_direction"
        # 被压者不可推（协议 1.2）：上方有压载且自身被下方支撑
        # 夹住时 push 非法（扣 1、状态不变）；底层支撑者（下方无
        # 支撑物，如贴地基座）可移，移走触发 R3 倒塌（A-R3-05/06）。
        load_above = self._occupied(obj.x, obj.y - 1, ignore_id=obj.id) \
            if obj.y > 0 else False
        supported_below = self._occupied(obj.x, obj.y + 1,
                                         ignore_id=obj.id) \
            if obj.y < GRID - 1 else False
        if load_above and supported_below:
            return "object_pressed"
        before = self._supporters()
        nx, ny = obj.x + dx, obj.y + dy
        if not (0 <= nx < GRID and 0 <= ny < GRID):
            return "push_out_of_bounds"
        if self._occupied(nx, ny, ignore_id=obj.id):
            return "cell_occupied"
        # R1 直接位移：匹配规则决定移动格数 k（可为负，反转效应）
        k = 1
        for r in self._active_rules("R1"):
            if r.matches(obj):
                k = r.params["k"]
                firings.append("R1")
                break
        moved_ids: set[int] = set()
        steps = abs(k)
        step_dx, step_dy = dx * (1 if k >= 0 else -1), dy * (1 if k >= 0 else -1)
        for _ in range(steps):
            if self._try_move(obj, step_dx, step_dy):
                moved_ids.add(obj.id)
            else:
                break
        if not moved_ids:
            return None  # 被阻挡：代价照付，无位移
        # R3 支撑倒塌（支撑物离开后）
        self._collapse(firings, before)
        # R6 链式触发
        self._chain_propagate(moved_ids, dx, dy, firings, flags)
        # R2 联动：同色/同隐藏类别同步同向移动 1 格
        for r in self._active_rules("R2"):
            link_by = r.params.get("link_by", "color")
            for o in self.objects:
                if o.id == obj.id or o.held or o.id in moved_ids:
                    continue
                if getattr(o, link_by) == getattr(obj, link_by):
                    if self._try_move(o, dx, dy):
                        moved_ids.add(o.id)
                        firings.append("R2")
        self._check_r4(firings)
        return None


# ---------- 智能体窄接口（审查修复 A：接口收窄） ----------
# 智能体只拿到 AgentInterface，不再直接持有 GridWorldEnv：
# 规则集/审计日志/隐藏类别/延迟队列在结构上不可达。实现方式：
# 接口对象本身 __slots__=()、无 __dict__、不存任何环境引用；
# 委托函数存放在模块级 WeakKeyDictionary 注册表中，无法经接口对象的
# 属性链到达环境对象（约定变结构，而非靠智能体自觉不读）。
_INTERFACE_REGISTRY: "weakref.WeakKeyDictionary[AgentInterface, dict]" = \
    weakref.WeakKeyDictionary()


class AgentInterface:
    """智能体可见的窄接口：登记预测、步进、能量计费、预算/内感受读取。

    不暴露 reset（评估方职责）、规则集、审计日志、隐藏状态。
    charge_energy 是预算会计通道：计算/回滚/巩固能量经此进总账并
    参与回合内强制，不返回任何环境内部信息。
    """

    __slots__ = ("__weakref__",)

    def _delegate(self) -> dict:
        try:
            return _INTERFACE_REGISTRY[self]
        except KeyError:
            raise RuntimeError("AgentInterface 未绑定环境（须经 make_agent_interface 创建）")

    def register_prediction(self, intervention: Action,
                            dist: PredictionDistribution) -> str:
        return self._delegate()["register_prediction"](intervention, dist)

    def step(self, action: Action, compute_energy: float = 0.0
             ) -> tuple[Observation, float, bool, StepFeedback]:
        return self._delegate()["step"](action, compute_energy)

    def charge_energy(self, amount: float, category: str = "compute") -> StepFeedback:
        return self._delegate()["charge_energy"](amount, category)

    @property
    def interventions_used(self) -> int:
        """预算状态读取（内感受类信息，协议允许）。"""
        return self._delegate()["interventions_used"]()

    @property
    def energy_remaining(self) -> float:
        return self._delegate()["energy_remaining"]()

    @property
    def step_count(self) -> int:
        return self._delegate()["step_count"]()

    @property
    def done(self) -> bool:
        return self._delegate()["done"]()

    def __repr__(self) -> str:
        return "<AgentInterface: register_prediction/step/charge_energy>"


def make_agent_interface(env: GridWorldEnv) -> AgentInterface:
    """评估方/运行器侧：为环境创建智能体窄接口。智能体不得调用本函数。"""
    interface = AgentInterface()
    _INTERFACE_REGISTRY[interface] = {
        "register_prediction": env.register_prediction,
        "step": env.step,
        "charge_energy": env.charge_energy,
        "interventions_used": lambda: env.interventions_used,
        "energy_remaining": lambda: ENERGY_BUDGET - env.energy_used,
        "step_count": lambda: env.step_count,
        "done": lambda: env.done,
    }
    return interface
