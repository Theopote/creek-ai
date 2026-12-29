"""增量 46：结构可塑预判定小规模消融（有界段 6/15）。

口径事前写死（Mlin 设计建议，2026-12-29；改种子/回合数/判读线
= 改定义，须留痕计调参；本增量无新调参，累计仍 24/50）：

- 配对两臂 C vs F：配置差异只有结构开关
  （structural_plasticity + frozen_topology 同一开关两面，
  其余字段逐项相同，tests/test_increment46.py 钉住）。
- 试点种子 0–7（0–3 为已登记试点种子，4–7 本增量新登记为
  试点种子、永不进正式集；与正式种子、门 4 种子 101–108
  不相交），每关 5 回合、每回合 200 步，在内部试点上限内
  （主种子 ≤8、每关回合 ≤20、每回合步 ≤200，strategy §4）。
- 配对差 diff = F_brier − C_brier（同种子同关同回合序同题
  配对；正值 = 结构可塑有益）。变天关只配对两臂均实际暴露
  的回合，配对数如实报，不静默补齐。
- 判读（预判定信号，非正式判定）：每关看配对差中位数与
  同向种子数（种子内配对差中位数 >0 的种子数）。中位数 >0
  且 ≥6/8 种子同向 = 该关方向成立；中位数为零/负或种子
  散乱（<6/8）= 无方向信号。主终点为干预/迁移两关，两关
  均方向成立才记「预判定方向成立」，任一关无方向信号即记
  「预判定无方向信号」；变天关只作次级报告不进主判读。
  观察关 S10 降级绕过（增量 45）：只报降级字段，不进判读，
  不记 S10 已关闭。
- 本消融不替代正式判定消融（有界计划 §3 模块贡献 d≥0.35
  只认正式判定），信号无论正负都不改默认、不改判据。
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from tanjie.runner import run_experiment

SEEDS = tuple(range(8))
EPISODES_PER_STAGE = 5
MAX_STEPS = 200
PRIMARY_STAGES = ("intervene", "transfer")
REPORT_STAGES = ("intervene", "transfer", "shift")
SAME_DIRECTION_MIN = 6


def paired_diffs(c_result: dict, f_result: dict, stage: str) -> list[float]:
    """同题配对差 F−C；变天关只取两臂均暴露回合。"""
    diffs = []
    for c_ep, f_ep in zip(c_result["stage_results"][stage],
                          f_result["stage_results"][stage]):
        if c_ep["seed"] != f_ep["seed"]:
            raise ValueError(f"{stage} 配对种子不一致")
        if stage == "shift" and not (c_ep["shift_exposed"]
                                     and f_ep["shift_exposed"]):
            continue
        if c_ep["brier"] == c_ep["brier"] and f_ep["brier"] == f_ep["brier"]:
            diffs.append(f_ep["brier"] - c_ep["brier"])
    return diffs


def judge_stage(diffs_by_seed: list[list[float]]) -> dict:
    """预写判读：中位数 >0 且 ≥6/8 种子内中位数 >0 才方向成立。"""
    all_diffs = [d for g in diffs_by_seed for d in g]
    seed_medians = [statistics.median(g) if g else float("nan")
                    for g in diffs_by_seed]
    same = sum(1 for m in seed_medians if m == m and m > 0)
    median = statistics.median(all_diffs) if all_diffs else float("nan")
    return {
        "n_pairs": len(all_diffs),
        "median_diff": median,
        "mean_diff": (statistics.fmean(all_diffs)
                      if all_diffs else float("nan")),
        "wins": sum(1 for d in all_diffs if d > 0),
        "seed_medians": seed_medians,
        "same_direction_seeds": same,
        "direction_established": bool(
            median == median and median > 0
            and same >= SAME_DIRECTION_MIN),
    }


def main(out_dir: str = "artifacts/structure-ablation-2026-12-29") -> dict:
    started = time.time()
    arms: dict[str, dict[int, dict]] = {"C": {}, "F": {}}
    for system in ("C", "F"):
        for seed in SEEDS:
            arms[system][seed] = run_experiment(
                system, master_seed=seed,
                episodes_per_stage=EPISODES_PER_STAGE,
                max_steps=MAX_STEPS)
            print(f"{system} seed{seed} done "
                  f"{time.time() - started:.0f}s", flush=True)
    stages = {}
    for stage in REPORT_STAGES:
        by_seed = [paired_diffs(arms["C"][s], arms["F"][s], stage)
                   for s in SEEDS]
        stages[stage] = {**judge_stage(by_seed),
                         "diffs_by_seed": by_seed}
    primary_ok = all(stages[s]["direction_established"]
                     for s in PRIMARY_STAGES)
    summary = {
        "increment": 46,
        "bounded_segment": "6/15",
        "protocol": {
            "arms": "C vs F (only structural switch differs)",
            "seeds": list(SEEDS),
            "episodes_per_stage": EPISODES_PER_STAGE,
            "max_steps": MAX_STEPS,
            "diff": "F_brier - C_brier, positive = structure helps",
            "rule": "median>0 and >=6/8 seed medians>0 per primary "
                    "stage (intervene, transfer); shift secondary; "
                    "observe S10 downgraded, excluded",
        },
        "stages": stages,
        "prejudgment_direction_established": primary_ok,
        "structural_commits_C": {
            stage: sum(arms["C"][s]["summary"][stage]
                       ["structural_commits_total"] for s in SEEDS)
            for stage in REPORT_STAGES},
        "structural_triggers_C": {
            stage: sum(arms["C"][s]["summary"][stage]
                       ["structural_triggers_total"] for s in SEEDS)
            for stage in REPORT_STAGES},
        "arm_brier_median": {
            system: {stage: statistics.median([
                arms[system][s]["summary"][stage]["brier_median"]
                for s in SEEDS]) for stage in REPORT_STAGES}
            for system in ("C", "F")},
        "s10": "downgraded_bypass_not_closed",
        "wall_seconds": time.time() - started,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("stages", "prejudgment_direction_established",
                       "structural_commits_C", "arm_brier_median",
                       "wall_seconds")},
                     ensure_ascii=False, indent=2, default=str))
    return summary


if __name__ == "__main__":
    main()
