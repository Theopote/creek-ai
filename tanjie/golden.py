"""金标准场景集运行器（Mlin《金标准场景集规格》草案 v0.1，
docs/golden-spec.md）。评估方资产：agent.py/modules.py 不得引用
本模块（源码检查测试钉住）。

状态：规格 [待冻结] 条目（70 场景配比、更新纪律、门控规则）
未经双方冻结；本实现按规格落地，偏差如实标注：
- A 组难度分配规格 §1.1（每类简单2/中等2/困难2）与协议 2.3
  难度定义不可同时满足（R3/R4/R5 单类至少中等、R6/R7 恒困难、
  R1/R2 单类无中等形态）；场景 difficulty 以 difficulty_of
  真值标注，不凑配比。
- 物体数用协议 4-8（规格写 3-8，3 低于协议下限）。
- 布局/规则字段用代码整数形态（color/shape/mass/hidden），
  非规格示例的字符串形态；StepFeedback 字段以 types.py 真值为准。
- orientation/facing 断言不支持：环境物体无朝向状态，规格示例
  与现行环境不一致，遇到该 check 直接抛错不静默跳过。
- experimenter 步经 AgentInterface.step 执行、agent 步经
  build_agent().act(窄接口)，与正式实验同一智能体入口；
  runner.run_episode 不接受显式规则集/脚本，故不复用其外壳，
  但环境与窄接口路径相同（无旁路直通结算）。
- at_step/by_step 定义：已完成步数（step_count），0=初始状态。
金标准全过是工程质量信号，不构成框架泛化证据（规格 §6）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .env import GridWorldEnv, WorldObject, make_agent_interface
from .rules import Rule, difficulty_of, rule_type_diversity
from .types import Action, StepFeedback, canonical_hash

TOLERANCE_REGISTRY = {  # 规格 §8.1，数值断言 tol 唯一来源
    "ledger_total": 0, "energy_total": 0, "interventions_used": 0,
    "step_count": 0, "param_distance": 0, "brier_intervention": 0.005,
    "ece": 0.01,
}
FEEDBACK_FIELDS = sorted(StepFeedback.__dataclass_fields__.keys())
EVALUATOR_ONLY_FIELDS = {"rule_firings", "rules", "audit_log",
                         "hidden", "hidden_category", "rules_focus"}


class GoldenManifestError(Exception):
    pass


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    group: str
    difficulty: str
    env_seed: int
    rule_set: tuple
    initial_layout: tuple
    script: tuple
    max_steps: int
    rule_change: Optional[dict]
    evaluator_fields: dict
    raw: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class Assertion:
    kind: str
    check: str
    params: dict


@dataclass(frozen=True)
class AssertionResult:
    scenario_id: str
    assertion_index: int
    kind: str
    passed: bool
    expected: object
    actual: object
    detail: str = ""

    def to_dict(self) -> dict:
        return {"scenario_id": self.scenario_id,
                "assertion_index": self.assertion_index, "kind": self.kind,
                "passed": self.passed, "expected": self.expected,
                "actual": self.actual, "detail": self.detail}


@dataclass(frozen=True)
class GoldenReport:
    golden_version: str
    manifest_sha256: str
    code_commit: Optional[str]
    total: int
    passed: int
    partial: bool
    nondeterministic: tuple
    results: tuple

    @property
    def failed_scenarios(self) -> list:
        return sorted({r.scenario_id for r in self.results if not r.passed})

    @property
    def interface_failures(self) -> int:
        return sum(1 for r in self.results
                   if r.kind == "interface" and not r.passed)

    def to_dict(self) -> dict:
        return {"golden_version": self.golden_version,
                "manifest_sha256": self.manifest_sha256,
                "code_commit": self.code_commit, "total": self.total,
                "passed": self.passed, "partial": self.partial,
                "nondeterministic": list(self.nondeterministic),
                "failed_scenarios": self.failed_scenarios,
                "interface_failures": self.interface_failures,
                "results": [r.to_dict() for r in self.results]}

    def summary_text(self) -> str:
        return (f"金标准 {self.golden_version}: {self.passed}/{self.total} "
                f"场景全过" + ("（partial）" if self.partial else "")
                + (f"，失败: {self.failed_scenarios}"
                   if self.failed_scenarios else "")
                + (f"，非确定: {list(self.nondeterministic)}"
                   if self.nondeterministic else ""))


def golden_gate(report: GoldenReport) -> bool:
    """门控（规格 §7 待冻结）：全量、70/70、接口单独成门、确定性。"""
    return (not report.partial and report.total > 0
            and report.passed == report.total
            and report.interface_failures == 0
            and not report.nondeterministic)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest_sha(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return canonical_hash(body)


def verify_manifest(root: Path) -> str:
    """校验每文件哈希与 manifest 一致，返回 manifest_sha256。"""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    if manifest.get("manifest_sha256") != _manifest_sha(manifest):
        raise GoldenManifestError("manifest 自身哈希不一致")
    for rel, digest in manifest["files"].items():
        path = root / rel
        if not path.exists():
            raise GoldenManifestError(f"manifest 文件缺失: {rel}")
        if _sha256_file(path) != digest:
            raise GoldenManifestError(f"文件哈希与 manifest 不一致: {rel}")
    return manifest["manifest_sha256"]


def load_scenarios(root: Path) -> list[Scenario]:
    root = Path(root)
    scenarios = []
    seen = set()
    for path in sorted((root / "scenarios").glob("*.json")):
        raw = json.loads(path.read_text("utf-8"))
        sid = raw["scenario_id"]
        if sid in seen:
            raise GoldenManifestError(f"场景 id 重复: {sid}")
        seen.add(sid)
        if not raw.get("notes"):
            raise GoldenManifestError(f"场景无 notes 不许合入: {sid}")
        if not raw.get("initial_layout") or "rule_set" not in raw:
            raise GoldenManifestError(f"场景布局/规则未显式写全: {sid}")
        scenarios.append(Scenario(
            scenario_id=sid, group=raw["group"],
            difficulty=raw["difficulty"], env_seed=raw["env_seed"],
            rule_set=tuple(raw["rule_set"]),
            initial_layout=tuple(raw["initial_layout"]),
            script=tuple(raw["script"]),
            max_steps=raw.get("max_steps", 200),
            rule_change=raw.get("rule_change"),
            evaluator_fields={"rules_focus": raw.get("rules_focus", []),
                              "deprecated": raw.get("deprecated", False)},
            raw=raw))
    return sorted(scenarios, key=lambda s: s.scenario_id)


def load_expectations(root: Path) -> dict[str, list[Assertion]]:
    root = Path(root)
    out: dict[str, list[Assertion]] = {}
    for path in sorted((root / "expectations").glob("*.expected.json")):
        raw = json.loads(path.read_text("utf-8"))
        out[raw["scenario_id"]] = [
            Assertion(a["kind"], a["check"],
                      {k: v for k, v in a.items()
                       if k not in ("kind", "check")})
            for a in raw["assertions"]]
    return out


def check_changelog_attribution(root: Path, since_version: str) -> list[str]:
    """无 CHANGELOG 归因条目的期望变更清单（空=合规，规格 §5.1）。

    manifest 记录 since_version 时点的期望哈希基线；当前哈希与基线
    不同且 CHANGELOG 无含场景 id 与当前哈希的条目 -> 返回该 id。
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    baseline = manifest.get("expectation_hashes_at_version", {}).get(
        since_version, {})
    changelog = (root / "CHANGELOG.md").read_text("utf-8") \
        if (root / "CHANGELOG.md").exists() else ""
    bad = []
    for sid, digest in manifest.get("expectation_hashes", {}).items():
        if baseline.get(sid) == digest:
            continue
        if sid not in changelog or digest not in changelog:
            bad.append(sid)
    return sorted(bad)


# ---------- 场景执行 ----------
def _to_rule(d: dict) -> Rule:
    return Rule(d["rule_id"], d["type"], dict(d.get("predicate",
                                                    {"attr": "any",
                                                     "value": None})),
                dict(d.get("params", {})))


def _to_object(d: dict) -> WorldObject:
    return WorldObject(id=d["id"], x=d["x"], y=d["y"], color=d["color"],
                       shape=d["shape"], mass=d["mass"], hidden=d["hidden"])


def _snapshot(env: GridWorldEnv) -> dict:
    return {
        "step": env.step_count,
        "objects": {o.id: (o.x, o.y, o.held) for o in env.objects},
        "object_count": len(env.objects),
        "ground_count": sum(1 for o in env.objects if o.y == 9),
        "firings": [f for a in env.audit_log for f in a.rule_firings],
        "ledger": dict(env.energy_ledger),
        "energy_total": env.energy_used,
        "interventions_used": env.interventions_used,
        "shift_record": dict(env.shift_record) if env.shift_record else None,
        "rule_types": sorted(r.type for r in env.rules),
        "distinct_type_count":
            rule_type_diversity(env.rules)["distinct_type_count"],
        "difficulty": difficulty_of(env.rules) if env.rules else "simple",
        "prediction_missing_count":
            sum(1 for a in env.audit_log if a.prediction_missing),
        "budget_violations":
            [a.budget_violation for a in env.audit_log if a.budget_violation],
        "errors": [a.error for a in env.audit_log if a.error],
    }


def _run_scenario_once(scenario: Scenario) -> dict:
    """经真实窄接口执行脚本，返回逐步快照与可见轨迹（评估方侧）。"""
    change = scenario.rule_change
    env = GridWorldEnv(
        stage="intervene",
        scheduled_change_step=change["at_step"] if change else None,
        scheduled_rule_set=[_to_rule(r) for r in change["new_rule_set"]]
        if change else None,
        scheduled_change_record=change.get("record", {}) if change else None)
    obs = env.reset(seed=scenario.env_seed,
                    rule_set_id=scenario.scenario_id,
                    rule_set=[_to_rule(r) for r in scenario.rule_set],
                    objects=[_to_object(o) for o in scenario.initial_layout])
    interface = make_agent_interface(env)
    snapshots = {0: _snapshot(env)}
    visible_trajectory = []
    feedback_samples: list[dict] = []

    def record_visible(feedback: StepFeedback) -> None:
        feedback_samples.append(feedback.to_dict())
        visible_trajectory.append({
            "step": feedback.step, "cost": feedback.cost,
            "error": feedback.error, "done": feedback.done,
            "prediction_missing": feedback.prediction_missing,
            "budget_violation": feedback.budget_violation,
            "objects": sorted((o.id, o.x, o.y, o.held)
                               for o in env.objects)})

    for entry in scenario.script:
        if entry.get("actor") == "agent":
            from .systems import build_agent
            agent = build_agent(entry.get("system", "C"), seed=0)
            agent.begin_episode("intervene", scenario.max_steps)
            for _ in range(entry.get("steps", 1)):
                if env.done:
                    break
                obs, _record = agent.act(interface, obs, "intervene")
                snapshots[env.step_count] = _snapshot(env)
                visible_trajectory.append({
                    "step": env.step_count, "agent": entry.get("system", "C"),
                    "objects": sorted((o.id, o.x, o.y, o.held)
                                       for o in env.objects)})
            continue
        action_type = entry["action"]
        for _ in range(entry.get("repeat", 1)):
            if action_type == "charge":
                fb = interface.charge_energy(entry["amount"],
                                             entry.get("category", "compute"))
                record_visible(fb)
                snapshots[env.step_count] = _snapshot(env)
                continue
            direction = tuple(entry["direction"]) \
                if entry.get("direction") else None
            cell = tuple(entry["cell"]) if entry.get("cell") else None
            action = Action(action_type, entry.get("object"), direction, cell)
            if entry.get("register_prediction"):
                from .types import PredictionDistribution
                interface.register_prediction(action, PredictionDistribution(
                    variable="golden_probe",
                    displacement_dist={"0": 0.5, "1": 0.5}))
            obs, _cost, _done, fb = interface.step(action)
            record_visible(fb)
            snapshots[env.step_count] = _snapshot(env)
    return {"snapshots": snapshots, "final": _snapshot(env),
            "feedback_samples": feedback_samples,
            "visible_trajectory": visible_trajectory,
            "interface": interface, "env": env}


def _eval_assertion(scenario: Scenario, assertion: Assertion,
                    run: dict) -> tuple[bool, object, object, str]:
    p = assertion.params
    snaps = run["snapshots"]
    final = run["final"]

    def snap_at(step: Optional[int]) -> dict:
        if step is None:
            return final
        if step not in snaps:
            raise GoldenManifestError(
                f"{scenario.scenario_id}: 无 step={step} 快照"
                f"（已有 {sorted(snaps)}）")
        return snaps[step]

    check = assertion.check
    if check == "object_at":
        snap = snap_at(p.get("at_step"))
        actual = snap["objects"].get(p["object"], (None, None, None))[:2]
        expected = tuple(p["pos"])
        return actual == expected, list(expected), list(actual), ""
    if check == "object_held":
        snap = snap_at(p.get("at_step"))
        actual = snap["objects"].get(p["object"], (None, None, None))[2]
        return actual == p["held"], p["held"], actual, ""
    if check == "object_count":
        snap = snap_at(p.get("at_step"))
        return (snap["object_count"] == p["count"], p["count"],
                snap["object_count"], "")
    if check == "object_count_in_layer":
        snap = snap_at(p.get("at_step"))
        actual = snap["ground_count"] if p["layer"] == "ground" else sum(
            1 for (_x, y, _h) in snap["objects"].values() if y == p["layer"])
        return actual == p["count"], p["count"], actual, ""
    if check in ("event_fired", "event_not_fired"):
        snap = snap_at(p.get("by_step", p.get("at_step")))
        actual = snap["firings"].count(p["rule_type"])
        expected = p.get("times", 0 if check == "event_not_fired" else 1)
        return actual == expected, expected, actual, ""
    if check == "shift_applied_at":
        rec = final["shift_record"]
        actual = rec["step"] if rec else None
        return actual == p["step"], p["step"], actual, ""
    if check == "rule_types_final":
        return (final["rule_types"] == sorted(p["types"]),
                sorted(p["types"]), final["rule_types"], "")
    if check == "distinct_type_count":
        snap = snap_at(p.get("at_step"))
        return (snap["distinct_type_count"] == p["count"], p["count"],
                snap["distinct_type_count"], "")
    if check == "difficulty_is":
        return (scenario.difficulty == p["difficulty"], p["difficulty"],
                scenario.difficulty, "")
    if check == "prediction_missing_count":
        return (final["prediction_missing_count"] == p["count"], p["count"],
                final["prediction_missing_count"], "")
    if check == "budget_violation_is":
        actual = final["budget_violations"][-1] \
            if final["budget_violations"] else None
        return actual == p["violation"], p["violation"], actual, ""
    if check == "feedback_error_present":
        return (p["error"] in final["errors"], p["error"], final["errors"], "")
    if check == "feedback_fields_exact":
        expected = sorted(p["fields"])
        actual_sets = [sorted(f.keys()) for f in run["feedback_samples"]]
        ok = bool(actual_sets) and all(s == expected for s in actual_sets)
        return ok, expected, actual_sets[0] if actual_sets else [], ""
    if check == "feedback_no_evaluator_fields":
        leaked = sorted({k for f in run["feedback_samples"] for k in f}
                        & EVALUATOR_ONLY_FIELDS)
        return not leaked, [], leaked, ""
    if check == "no_attr_path":
        interface = run["interface"]
        reachable = []
        for attr in p["forbidden"]:
            try:
                getattr(interface, attr)
                reachable.append(attr)
            except AttributeError:
                pass
        return not reachable, [], reachable, ""
    if check in TOLERANCE_REGISTRY:
        tol = p.get("tol", TOLERANCE_REGISTRY[check])
        if tol != TOLERANCE_REGISTRY[check]:
            return False, p["value"], None, \
                f"tol {tol} 不在容差登记表（应为 {TOLERANCE_REGISTRY[check]}）"
        if check == "ledger_total":
            actual = final["ledger"][p["category"]]
        elif check == "energy_total":
            actual = final["energy_total"]
        elif check == "interventions_used":
            actual = final["interventions_used"]
        elif check == "step_count":
            actual = final["step"]
        elif check == "param_distance":
            rec = final["shift_record"]
            actual = rec["param_distance"] if rec else None
        else:
            raise GoldenManifestError(f"数值断言 {check} 无求值器")
        ok = actual is not None and abs(actual - p["value"]) <= tol
        return ok, p["value"], actual, ""
    if check == "trajectory_hash":
        actual = canonical_hash(run["visible_trajectory"])
        return actual == p["sha256"], p["sha256"], actual, ""
    raise GoldenManifestError(
        f"{scenario.scenario_id}: 不支持的断言 check={check!r}"
        "（orientation 等环境无此状态者不静默跳过）")


def run_golden(root: Path, *, groups: Optional[set] = None,
               repeats: int = 2,
               code_commit: Optional[str] = None) -> GoldenReport:
    root = Path(root)
    manifest_sha = verify_manifest(root)
    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    scenarios = [s for s in load_scenarios(root)
                 if not s.evaluator_fields.get("deprecated")]
    partial = groups is not None
    if groups is not None:
        scenarios = [s for s in scenarios if s.group in groups]
    expectations = load_expectations(root)
    results: list[AssertionResult] = []
    nondeterministic: list[str] = []
    passed_scenarios = 0
    for scenario in scenarios:
        assertions = expectations.get(scenario.scenario_id)
        if assertions is None:
            raise GoldenManifestError(
                f"场景缺期望文件: {scenario.scenario_id}")
        runs = [_run_scenario_once(scenario) for _ in range(repeats)]
        scenario_results = []
        for idx, assertion in enumerate(assertions):
            evals = [_eval_assertion(scenario, assertion, run)
                     for run in runs]
            if len({(e[0], json.dumps(e[2], sort_keys=True, default=str))
                    for e in evals}) > 1:
                if scenario.scenario_id not in nondeterministic:
                    nondeterministic.append(scenario.scenario_id)
            ok, expected, actual, detail = evals[0]
            scenario_results.append(AssertionResult(
                scenario.scenario_id, idx, assertion.kind, ok,
                expected, actual, detail))
        results.extend(scenario_results)
        if all(r.passed for r in scenario_results) \
                and scenario.scenario_id not in nondeterministic:
            passed_scenarios += 1
    return GoldenReport(
        golden_version=manifest.get("version", "unknown"),
        manifest_sha256=manifest_sha, code_commit=code_commit,
        total=len(scenarios), passed=passed_scenarios, partial=partial,
        nondeterministic=tuple(nondeterministic), results=tuple(results))
