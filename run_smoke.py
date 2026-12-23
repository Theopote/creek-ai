"""冒烟实验入口：八系统小规模跑通（简单难度量级、少回合）。

用法：python3 run_smoke.py [--episodes 2] [--steps 200] [--seed 0]
默认步数与协议上限 200 一致，使变天关变更时点（80-120 步）可达（审查修复 2）。
正式规模（四关各 30 回合、5 主种子）不在冒烟范围内。
"""
from __future__ import annotations

import argparse
import json

from tanjie.runner import run_experiment, write_artifacts
from tanjie.systems import SYSTEMS


def main() -> None:
    parser = argparse.ArgumentParser(description="探界冒烟实验")
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain-samples", type=int, default=5,
                        help="B-vis 冒烟预训练样本数（协议正式规模 10000）")
    parser.add_argument("--out", default="artifacts")
    args = parser.parse_args()
    for system in SYSTEMS:
        result = run_experiment(system, master_seed=args.seed,
                                episodes_per_stage=args.episodes,
                                max_steps=args.steps,
                                pretrain_samples=args.pretrain_samples)
        path = write_artifacts(result, args.out)
        print(f"[{system}] {SYSTEMS[system].description}")
        for stage, s in result["summary"].items():
            print(f"  {stage}: episodes={s['episodes']} "
                  f"brier_median={s['brier_median']:.4f} "
                  f"energy={s['energy_total']:.1f} "
                  f"interventions={s['interventions_total']}"
                  + (f" shift_exposure={s['shift_exposure_rate']:.2f}"
                     if stage == "shift" else ""))
        if result["pretrain_report"]:
            print(f"  pretrain: {json.dumps(result['pretrain_report'])}")
        print(f"  artifacts: {path}")


if __name__ == "__main__":
    main()
