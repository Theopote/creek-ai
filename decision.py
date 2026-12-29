#!/usr/bin/env python3
"""探界判定脚本（协议 v1.3 第 7 节 + BF01 冲突矩阵，独立入口）。

协议 v1.3 于 2026-12-24 经 WL 本人批准冻结（608 行，
SHA-256 6b0e205bcc175bedbf7117fc731ed3441d156157d6767fcbae966cbf6ed7565b），
取代 v1.2 为现行冻结版；冻结文本文件仍为 docs/protocol-v1.3-draft.md
（文件名含 draft 为历史命名，文本一字未改以保哈希）。v1.4 附录
已于增量 35 定夺冻结（681 行，SHA-256 b6e18b4c…），增量 36 起
其哈希与正式种子登记进 freeze-manifest.json 并由核验钉住；
R8/封存集独立保管方仍未关闭，正式仿真仍不得开跑。

读 runner 归档 JSON（run-<system>-seed<master>.json，可传目录或
文件列表），输出六维判定 JSON。判定口径：
- 六维：干预预测 / 探索效率 / 迁移 / 变天适应 / 校准与弃权 /
  总能耗（协议第 6 节主要终点为干预预测与迁移）。
- 每维 C 对较好基线（B-vis 与 G 中种子均值较好者；A 为下限参照
  不参与胜负，协议 10.5/第 7 节口径）做分层模型配对分析
  （stats.hierarchical_paired_analysis，回合差按 master seed 分组），
  d 与 Holm 校正 p 判明显赢（d>=0.5 且 p<0.05）/不输（d>-0.2）/
  输；框架成立需六维每维不输且至少两维明显赢。
- 证伪线：干预预测与迁移两主要终点 TOST（冻结界 0.0525）x
  BF01（Cauchy 主先验 0.707，三档敏感性）六行冲突矩阵
  （bf01.joint_verdict）；conflict_flag 暂停自动结论；或
  C 的 ECE>0.15 持续两关。禁用 p>0.05 作不成立证据。
- 消融：D/E/F 对 C 对应指标劣化 d>=0.35 且 p<0.05 判贡献成立。
- 缺失维度（如归档无探索效率留出集分数）明示 not_available，
  不静默跳过、不判成立；种子数 <12 时 BF01 不计算并标注，
  证伪仅依据 TOST 与 ECE。
- sd_ref 逐指标：仅 Brier 类分数有冻结参照 SD 0.15；其余指标
  不做 TOST/BF01 标准化，冻结时须逐指标写明（协议 v1.3）。

冻结哈希清单：--write-manifest 生成 freeze-manifest.json
（协议/环境/指标/判定脚本/金标准 manifest 等 SHA-256）；
--verify-manifest 核验，任一不一致退出码 2 并列明。

用法：
  python3 decision.py artifacts/ [--out verdict.json]
  python3 decision.py --write-manifest
  python3 decision.py --verify-manifest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tanjie import bf01 as bf01_mod  # noqa: E402
from tanjie import metrics, stats  # noqa: E402
from tanjie.costs import compute_cost_config_hash  # noqa: E402

PROTOCOL_VERSION = "tanjie-minimal-experiment-protocol-v1.3"
BASELINES = ("B-vis", "G")          # A 下限参照，不参与胜负
ABLATIONS = {"D": "intervention_prediction", "E": "exploration_efficiency",
             "F": "intervention_prediction"}
# 六维定义：(stage, episode 字段, 越低越好, 过滤)
DIMENSIONS = {
    "intervention_prediction": ("intervene", "brier", True, None),
    "exploration_efficiency": (None, "exploration_efficiency", False, None),
    "transfer": ("transfer", "brier", True, None),
    "shift_adaptation": ("shift", "brier", True, "shift_exposed"),
    "calibration": ("intervene", "ece", True, None),
    "energy": (None, "energy_used", True, None),
}
PRIMARY = ("intervention_prediction", "transfer")
APPENDIX_VERSION = "tanjie-protocol-v1.4-appendix"
APPENDIX_FROZEN_SHA256 = (
    "b6e18b4ce584b16ea0418c7d33062ad7f5a9ca6033b48bbe62336896f26dea33")
# 试点种子永不进正式集（增量 26/29-31 登记）：0/1/2/3 与门 4 的
# 101-108。正式种子由冻结附录哈希确定性派生（增量 36），派生式
# 写死在 derive_formal_seeds，事后换种子即清单核验失败。
PILOT_SEEDS_EXCLUDED = (0, 1, 2, 3, *range(101, 109))
FORMAL_SEED_COUNT = 12
MANIFEST_FILES = {
    "protocol": "docs/protocol-v1.3-draft.md",
    "protocol_v1_4_appendix": "docs/protocol-v1.4-appendix-draft.md",
    "environment": "tanjie/env.py",
    "rules": "tanjie/rules.py",
    "metrics": "tanjie/metrics.py",
    "stats": "tanjie/stats.py",
    "bf01": "tanjie/bf01.py",
    "decision_script": "decision.py",
    "golden_manifest": "golden/manifest.json",
    "costs": "tanjie/costs.py",
}


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def load_archives(paths: list[Path]) -> dict[str, dict[int, dict]]:
    """归档 -> {system: {master_seed: run_dict}}。重复/坏文件抛错。"""
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files.extend(sorted(p.glob("run-*.json")))
        else:
            files.append(p)
    if not files:
        raise ValueError("无归档文件（目录下须有 run-*.json）")
    out: dict[str, dict[int, dict]] = {}
    for f in files:
        if not f.exists():
            raise ValueError(f"归档文件不存在：{f}")
        run = json.loads(f.read_text(encoding="utf-8"))
        system, seed = run.get("system"), run.get("master_seed")
        if system is None or seed is None or "stage_results" not in run:
            raise ValueError(f"{f}: 不是 runner 归档（缺 system/"
                             "master_seed/stage_results）")
        if seed in out.setdefault(system, {}):
            raise ValueError(f"{f}: system={system} seed={seed} 重复归档")
        out[system][seed] = run
    return out


def _episode_values(run: dict, dim: str) -> list[float]:
    stage, field, _lower, filt = DIMENSIONS[dim]
    stages = [stage] if stage else list(run["stage_results"])
    vals = []
    for st in stages:
        for ep in run["stage_results"].get(st, []):
            if filt and not ep.get(filt):
                continue
            v = ep.get(field)
            if _finite(v):
                vals.append(float(v))
    return vals


def _paired_diffs(archives, dim, target, baseline):
    """回合配对差（正=C 更好）按 master seed 分组 + 种子层级均值。

    同题配对按 (stage, episode 序号) 对齐；一方缺失的回合不配对
    并计数报告，不静默丢弃（协议 11.3 上游处理，判定层留痕）。
    """
    stage, field, lower, filt = DIMENSIONS[dim]
    sign = -1.0 if lower else 1.0
    stages = [stage] if stage else sorted(
        set(archives[target][next(iter(archives[target]))]["stage_results"])
        & set(archives[baseline][next(iter(archives[baseline]))]
              ["stage_results"]))
    diffs_by_seed, seed_means_t, seed_means_b = [], [], []
    unpaired = 0
    for seed in sorted(set(archives[target]) & set(archives[baseline])):
        diffs, tv, bv = [], [], []
        for st in stages:
            te = archives[target][seed]["stage_results"].get(st, [])
            be = archives[baseline][seed]["stage_results"].get(st, [])
            for i in range(max(len(te), len(be))):
                t = te[i].get(field) if i < len(te) else None
                b = be[i].get(field) if i < len(be) else None
                if filt and i < len(te) and not te[i].get(filt):
                    continue
                if _finite(t) and _finite(b):
                    diffs.append((float(t) - float(b)) * sign)
                    tv.append(float(t)); bv.append(float(b))
                elif _finite(t) or _finite(b):
                    unpaired += 1
        if diffs:
            diffs_by_seed.append(diffs)
            seed_means_t.append(statistics.mean(tv))
            seed_means_b.append(statistics.mean(bv))
    return diffs_by_seed, seed_means_t, seed_means_b, unpaired


def _dimension_verdict(archives, dim) -> dict:
    if "C" not in archives:
        return {"status": "not_available", "reason": "无 C 系统归档"}
    c_vals = [v for run in archives["C"].values()
              for v in _episode_values(run, dim)]
    if not c_vals:
        return {"status": "not_available",
                "reason": f"归档无 {dim} 指标值（如探索效率留出集分数"
                          "未留档），不静默跳过"}
    lower = DIMENSIONS[dim][2]
    candidates = []
    for base in BASELINES:
        if base not in archives:
            continue
        vals = [v for run in archives[base].values()
                for v in _episode_values(run, dim)]
        if vals:
            candidates.append((statistics.mean(vals), base))
    if not candidates:
        return {"status": "not_available",
                "reason": f"基线 {BASELINES} 无 {dim} 归档"}
    candidates.sort(reverse=not lower)
    baseline = candidates[0][1]
    diffs, seed_t, seed_b, unpaired = _paired_diffs(
        archives, dim, "C", baseline)
    if len(diffs) < 2:
        return {"status": "not_available", "baseline": baseline,
                "reason": f"配对种子数 {len(diffs)} <2，分层模型不可辨识"}
    flat = [x for g in diffs for x in g]
    if statistics.pstdev(flat) == 0.0:
        # 退化：配对差恒定（同题被破坏或分数恒定的 bug 信号，
        # BF01 规格 §7），不崩溃、明示 degenerate 并按恒定值判定
        mean_d = flat[0]
        analysis = {"effect_d": (math.copysign(float("inf"), mean_d)
                                 if mean_d else 0.0),
                    "p_value": 0.0 if mean_d else 1.0,
                    "estimate": mean_d, "se": 0.0, "icc": 0.0,
                    "ci_t": (mean_d, mean_d), "ci_bootstrap": None}
        return {"status": "ok", "baseline": baseline, "degenerate": True,
                "n_seeds": len(diffs), "unpaired_episodes": unpaired,
                "c_seed_means": seed_t, "baseline_seed_means": seed_b,
                "effect_d": analysis["effect_d"],
                "p_value": analysis["p_value"],
                "estimate": mean_d, "se": 0.0, "icc": 0.0,
                "ci_t": [mean_d, mean_d], "ci_bootstrap": None}
    analysis = stats.hierarchical_paired_analysis(
        diffs, bootstrap_resamples=2000)
    return {"status": "ok", "baseline": baseline,
            "n_seeds": len(diffs), "unpaired_episodes": unpaired,
            "c_seed_means": seed_t, "baseline_seed_means": seed_b,
            "effect_d": analysis["effect_d"], "p_value": analysis["p_value"],
            "estimate": analysis["estimate"], "se": analysis["se"],
            "icc": analysis["icc"], "ci_t": list(analysis["ci_t"]),
            "ci_bootstrap": (list(analysis["ci_bootstrap"])
                             if analysis["ci_bootstrap"] else None)}


def _falsification(archives, dims: dict) -> dict:
    """主要终点 TOST x BF01 冲突矩阵 + ECE 两关（协议第 7 节）。"""
    details, conflict = {}, False
    falsify_side = True
    for dim in PRIMARY:
        d = dims[dim]
        if d["status"] != "ok":
            details[dim] = {"status": "not_available"}
            falsify_side = False
            continue
        # TOST 吃原始尺度种子均值差（基线-C，正=C 更好），界冻结 0.0525
        res = metrics.tost_equivalence(d["baseline_seed_means"],
                                       d["c_seed_means"])
        deltas = [(b - c) / bf01_mod.SD_REF_BRIER
                  for b, c in zip(d["baseline_seed_means"],
                                  d["c_seed_means"])]
        bf_res = bf01_mod.bayes_factor_01(
            bf01_mod.summary_from_seed_deltas(deltas, metric=dim))
        if bf_res.status == "ok":
            verdict = bf01_mod.joint_verdict(res["equivalent"], bf_res.bf01)
        else:  # 种子不足/退化：矩阵不消费，TOST 照常（规格 §7）
            verdict = ("equivalent_tost_only" if res["equivalent"]
                       else "inconclusive")
        details[dim] = {
            "tost_equivalent": res["equivalent"], "p_tost": res["p_tost"],
            "tost_raw_bound": res["bound"],
            "sd_ref": bf01_mod.SD_REF_BRIER,
            "bf01": bf_res.bf01 if bf_res.status == "ok" else None,
            "bf01_status": bf_res.status,
            "bf01_sensitivity": [list(s) for s in bf_res.sensitivity],
            "prior_sensitive": bf_res.prior_sensitive,
            "rope_bf": bf_res.rope_bf,
            "joint_verdict": verdict,
            "joint_verdict_text": bf01_mod.JOINT_VERDICT_TEMPLATES[verdict],
        }
        conflict = conflict or verdict == "conflict_flag"
        falsify_side = falsify_side and verdict in (
            "equivalent_confirmed", "equivalent_tost_only",
            "null_supported_not_equivalent")
    ece_by_stage = {}
    for st in ("observe", "intervene", "transfer", "shift"):
        vals = [ep["ece"] for run in archives.get("C", {}).values()
                for ep in run["stage_results"].get(st, [])
                if _finite(ep.get("ece"))]
        ece_by_stage[st] = statistics.mean(vals) if vals else None
    ece_bad = sum(1 for v in ece_by_stage.values()
                  if v is not None and v > 0.15) >= 2
    return {"falsified": bool((falsify_side and not conflict) or ece_bad),
            "conflict_flag": conflict,
            "ece_by_stage_c": ece_by_stage,
            "ece_over_threshold_two_stages": ece_bad,
            "details": details,
            "note": "conflict_flag 时自动结论暂停、人工裁决；"
                    "BF01 先验 Cauchy(0,0.707) 口径（v1.3 已冻结）"}


def _ablations(archives) -> dict:
    out = {}
    for system, dim in ABLATIONS.items():
        if system not in archives or "C" not in archives:
            out[system] = {"status": "not_available", "dimension": dim}
            continue
        diffs, _t, _b, unpaired = _paired_diffs(archives, dim, "C", system)
        if len(diffs) < 2:
            out[system] = {"status": "not_available", "dimension": dim,
                           "reason": "配对种子数 <2"}
            continue
        flat = [x for g in diffs for x in g]
        if statistics.pstdev(flat) == 0.0:
            a = {"effect_d": (math.copysign(float("inf"), flat[0])
                              if flat[0] else 0.0),
                 "p_value": 0.0 if flat[0] else 1.0}
        else:
            a = stats.hierarchical_paired_analysis(
                diffs, bootstrap_resamples=0)
        out[system] = {"status": "ok", "dimension": dim,
                       "degradation_d": a["effect_d"],
                       "p_value": a["p_value"],
                       "contribution_established": bool(
                           a["effect_d"] >= 0.35 and a["p_value"] < 0.05),
                       "unpaired_episodes": unpaired}
    return out


def _observation_dimension(archives: dict) -> dict:
    """观察维降级报告（增量 45，S10 定夺 (b)+(i)）。

    观察维不在六维 DIMENSIONS 内、永不进成立/证伪判定：只测
    先验/预训练存量（观察期世界静止、探针真值不回流，结构性
    零信息），原始量并列报告但 learning_evidence=False。正式
    判定报告引用观察 F1/探针时必须带此口径，不许用干预关
    成绩掩盖、也不许把观察数刷成学习证据。
    """
    per_system = {}
    for system, runs in sorted(archives.items()):
        f1s, probes = [], []
        for run in runs.values():
            for ep in run["stage_results"].get("observe", []):
                score = ep.get("rule_statement_score") or {}
                if _finite(score.get("f1")):
                    f1s.append(float(score["f1"]))
                if _finite(ep.get("probe_brier")):
                    probes.append(float(ep["probe_brier"]))
        per_system[system] = {
            "episodes": len(f1s),
            "rule_statement_f1_mean":
                statistics.mean(f1s) if f1s else None,
            "probe_brier_mean":
                statistics.mean(probes) if probes else None,
        }
    return {
        "s10_status": "downgraded_label_only",
        "learning_evidence": False,
        "scope": "prior_or_pretrain_stock_only",
        "in_six_dimension_verdict": False,
        "diagnosis_first":
            "observation_residuals_registered_not_submitted",
        "per_system": per_system,
        "note": "观察维原始量只作存量呈现，不进成立/证伪判定，"
                "不得表述为持续学习证据（增量 35 定夺、45 机检）",
    }


def decide(archives: dict) -> dict:
    dims = {dim: _dimension_verdict(archives, dim) for dim in DIMENSIONS}
    ok = [d for d in dims if dims[d]["status"] == "ok"]
    adjusted = metrics.holm_correction([dims[d]["p_value"] for d in ok])
    for d, p in zip(ok, adjusted):
        dims[d]["p_holm"] = p
    labels = {}
    for dim, d in dims.items():
        if d["status"] != "ok":
            labels[dim] = "not_available"
        elif d["effect_d"] >= 0.5 and d["p_holm"] < 0.05:
            labels[dim] = "clear_win"
        elif d["effect_d"] > -0.2:
            labels[dim] = "not_losing"
        else:
            labels[dim] = "losing"
    established = (all(v not in ("losing", "not_available")
                       for v in labels.values())
                   and sum(v == "clear_win" for v in labels.values()) >= 2)
    falsification = _falsification(archives, dims)
    if falsification["conflict_flag"]:
        conclusion = "paused_conflict"
    elif falsification["falsified"]:
        conclusion = "falsified"
    elif established:
        conclusion = "established"
    else:
        conclusion = "inconclusive"
    return {"protocol_version": PROTOCOL_VERSION,
            "systems": sorted(archives),
            "seeds_per_system": {s: sorted(v) for s, v in archives.items()},
            "dimensions": dims, "labels": labels,
            "framework_established": established,
            "falsification": falsification,
            "ablations": _ablations(archives),
            "observation_dimension": _observation_dimension(archives),
            "conclusion": conclusion,
            "conclusion_note": "六维每维不输且至少两维明显赢才成立；"
                               "缺失维度不判成立；冒烟归档判定不构成证据"}


def derive_formal_seeds(appendix_sha256: str = APPENDIX_FROZEN_SHA256,
                        count: int = FORMAL_SEED_COUNT) -> list[int]:
    """正式种子确定性派生（增量 36 冻结登记）。

    seed_i = 100000 + (SHA256("creek-ai/formal-seeds/v1:"
    "<附录冻结哈希>:<i>") 前 4 字节大端) mod 900000，i 自 0 起，
    重复或落入试点排除集则 i 继续递增跳过。种子绑冻结文本：
    附录改一字哈希即变、种子集随之失效，须重新冻结登记，
    不能在见过试点结果后挑种子。派生不构成任何结果证据。
    """
    seeds: list[int] = []
    i = 0
    while len(seeds) < count:
        digest = hashlib.sha256(
            f"creek-ai/formal-seeds/v1:{appendix_sha256}:{i}"
            .encode("utf-8")).digest()
        seed = 100000 + int.from_bytes(digest[:4], "big") % 900000
        if seed not in seeds and seed not in PILOT_SEEDS_EXCLUDED:
            seeds.append(seed)
        i += 1
    return seeds


def build_freeze_manifest(root: Path = ROOT) -> dict:
    files = {}
    for name, rel in MANIFEST_FILES.items():
        p = root / rel
        files[name] = {"path": rel,
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()
                       if p.exists() else None}
    # 重写清单不得静默抹掉独立保管方已登记的封存组合哈希：
    # 既有清单有值则原样保留（增量 36 防呆，此前重写即清零）。
    sealed = None
    existing = root / "freeze-manifest.json"
    if existing.exists():
        try:
            sealed = json.loads(
                existing.read_text(encoding="utf-8")).get(
                    "sealed_combo_hash")
        except (ValueError, OSError):
            sealed = None
    return {"protocol_version": PROTOCOL_VERSION,
            "appendix_version": APPENDIX_VERSION,
            "generated_by": "decision.py --write-manifest",
            "files": files,
            "compute_cost_config_hash": compute_cost_config_hash(),
            "formal_seeds": {
                "count": FORMAL_SEED_COUNT,
                "seeds": derive_formal_seeds(),
                "derivation": "100000 + SHA256('creek-ai/formal-seeds/"
                              "v1:<v1.4附录冻结哈希>:<i>')[:4]大端 "
                              "mod 900000，i 自 0 起跳过重复/试点种子"
                              "（decision.derive_formal_seeds，增量36）",
                "appendix_sha256": APPENDIX_FROZEN_SHA256,
                "pilot_seeds_excluded": list(PILOT_SEEDS_EXCLUDED),
                "frozen_increment": 36,
                "note": "正式种子已冻结登记；正式仿真仍待 R8/封存集"
                        "独立保管方登记组合哈希后才可开跑，规模由 "
                        "Navi/Muse 定夺、不需 WL 确认"},
            "sealed_combo_hash": sealed,
            "sealed_note": "封存集组合哈希待独立保管方（协议第 12 节"
                           "剩余前置），未登记前正式仿真不得开跑"}


def verify_freeze_manifest(root: Path = ROOT) -> list[str]:
    path = root / "freeze-manifest.json"
    if not path.exists():
        return ["freeze-manifest.json 不存在"]
    recorded = json.loads(path.read_text(encoding="utf-8"))
    current = build_freeze_manifest(root)
    problems = []
    # 双向比对：清单缺项（如旧清单无 v1.4 附录）或多项都点名，
    # 不得只查清单里有的条目而静默放过缺登记（增量 36）。
    recorded_files = recorded.get("files", {})
    for name in sorted(set(current["files"]) - set(recorded_files)):
        problems.append(f"{name}: 清单缺登记（当前应为 "
                        f"{current['files'][name]['path']}）")
    for name in sorted(set(recorded_files) - set(current["files"])):
        problems.append(f"{name}: 清单多出未知登记")
    for name, entry in recorded_files.items():
        if name not in current["files"]:
            continue
        now = current["files"][name].get("sha256")
        if entry.get("path") != current["files"][name]["path"]:
            problems.append(f"{name}: 清单路径 {entry.get('path')} != "
                            f"当前 {current['files'][name]['path']}")
        if entry.get("sha256") != now:
            problems.append(f"{name} ({entry.get('path')}): 清单 "
                            f"{entry.get('sha256')} != 当前 {now}")
    appendix_now = current["files"]["protocol_v1_4_appendix"]["sha256"]
    if appendix_now != APPENDIX_FROZEN_SHA256:
        problems.append("protocol_v1_4_appendix 当前哈希 != 增量35"
                        f"冻结哈希 {APPENDIX_FROZEN_SHA256}")
    if recorded.get("protocol_version") != PROTOCOL_VERSION:
        problems.append("protocol_version 不一致")
    if recorded.get("appendix_version") != APPENDIX_VERSION:
        problems.append("appendix_version 缺登记或不一致")
    if recorded.get("formal_seeds") != current["formal_seeds"]:
        problems.append("formal_seeds 缺登记或与冻结派生不一致"
                        "（换种子须重新冻结登记并留痕）")
    if recorded.get("compute_cost_config_hash") != \
            current["compute_cost_config_hash"]:
        problems.append("compute_cost_config_hash 不一致")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="探界判定脚本（协议第 7 节）")
    ap.add_argument("archives", nargs="*", help="归档目录或 run-*.json 文件")
    ap.add_argument("--out", help="判定 JSON 输出路径（默认 stdout）")
    ap.add_argument("--write-manifest", action="store_true",
                    help="生成 freeze-manifest.json")
    ap.add_argument("--verify-manifest", action="store_true",
                    help="核验 freeze-manifest.json")
    args = ap.parse_args(argv)
    if args.write_manifest:
        manifest = build_freeze_manifest()
        (ROOT / "freeze-manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    if args.verify_manifest:
        problems = verify_freeze_manifest()
        if problems:
            print("冻结清单核验失败：\n" + "\n".join(problems),
                  file=sys.stderr)
            return 2
        print("冻结清单核验通过")
        return 0
    if not args.archives:
        ap.error("须给归档目录/文件，或 --write-manifest/--verify-manifest")
    verdict = decide(load_archives([Path(a) for a in args.archives]))
    text = json.dumps(verdict, ensure_ascii=False, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
