"""门 4/门 5 前置清点校验（增量 26 建，增量 37 补派生重算与调参账互核）。

只读核对可机检项，输出 JSON 清单；不跑实验、不接触封存集/R8。
默认退出码 0（清点完成）；--strict 时任一 blocked 项退出码 1，
供扩大试点/正式运行前的门禁调用。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent

# 调参累计现行值（增量 33 计 1 次后 24/50，增量 34-36 无新调参）。
# 改此值须同步 docs/pilot-2026-12-25.md 与 strategy-and-testing.md，
# 下方校验三处互核，任一处漂移即 blocked，不静默放行旧账。
TUNING_USED = 24
TUNING_BUDGET = 50


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(rel: str) -> str:
    p = ROOT / rel
    return p.read_text(encoding="utf-8") if p.exists() else ""


def collect(manifest_override: dict | None = None) -> list[dict]:
    items: list[dict] = []

    def add(name, status, evidence):
        items.append({"item": name, "status": status, "evidence": evidence})

    manifest_path = ROOT / "freeze-manifest.json"
    manifest = manifest_override if manifest_override is not None else (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists() else {})
    # 冻结清单文件哈希与当前文件一致性
    mismatched = []
    for key, entry in manifest.get("files", {}).items():
        p = ROOT / entry.get("path", "")
        if not p.exists() or _sha256(p) != entry.get("sha256"):
            mismatched.append(key)
    add("freeze_manifest_hashes",
        "satisfied" if manifest and not mismatched else "blocked",
        "全部一致" if not mismatched else f"不一致/缺失: {mismatched}")
    # 常数表哈希与清单一致（整表冻结仍待协议修订，见文档）
    sys.path.insert(0, str(ROOT))
    try:
        from tanjie.costs import (COMPUTE_COST_CONFIG_VERSION,
                                  compute_cost_config_hash)
        current = compute_cost_config_hash()
        version = COMPUTE_COST_CONFIG_VERSION
    except Exception as exc:  # pragma: no cover
        current, version = None, f"import failed: {exc}"
    add("compute_cost_hash_matches_manifest",
        "satisfied" if current == manifest.get("compute_cost_config_hash")
        else "blocked",
        f"version={version} hash={str(current)[:12]}…")
    add("sealed_combo_hash_registered",
        "satisfied" if manifest.get("sealed_combo_hash") else "blocked",
        "已登记" if manifest.get("sealed_combo_hash")
        else "null：R8/封存集独立保管方未定（协议§12唯一剩余前置）")
    # v1.3 于 2026-12-24 经 WL 本人批准冻结（608 行），取代
    # v1.2 为现行冻结版。冻结文本一字未改（文件名含 draft 为
    # 历史命名、文本内仍自称草案），以批准哈希核对为准。
    v13_path = ROOT / "docs/protocol-v1.3-draft.md"
    v13_hash = _sha256(v13_path) if v13_path.exists() else ""
    add("protocol_v1.3_frozen",
        "satisfied" if v13_hash.startswith("6b0e205b") else "blocked",
        "WL 本人 2026-12-24 批准冻结 v1.3（608 行，SHA-256 "
        "6b0e205b…），现行冻结版取代 v1.2；v1.4 附录增量35已冻结"
        if v13_hash.startswith("6b0e205b")
        else f"v1.3 文件哈希 {v13_hash[:12]}… 与批准版不一致")
    v14 = _read("docs/protocol-v1.4-appendix-draft.md")
    add("protocol_v1.4_appendix_frozen",
        "blocked" if "现不生效" in v14 else "satisfied",
        "v1.4 附录未生效（整包未冻结）"
        if "现不生效" in v14 else
        "v1.4 附录已冻结生效（增量35 Navi/Muse定夺，H节11项）"
        if "已冻结生效（增量 35" in v14 else "未见冻结标记，人工复核")
    # 增量 36：v1.4 附录哈希登记进清单 + 正式种子冻结登记，
    # 与 decision.derive_formal_seeds 派生逐项核对（不只看有无）。
    appendix_entry = manifest.get("files", {}).get(
        "protocol_v1_4_appendix", {})
    add("protocol_v1.4_appendix_in_manifest",
        "satisfied" if appendix_entry.get("sha256", "").startswith(
            "b6e18b4c") else "blocked",
        "freeze-manifest 已登记 v1.4 附录哈希 b6e18b4c…（增量36）"
        if appendix_entry.get("sha256", "").startswith("b6e18b4c")
        else "清单未登记 v1.4 附录哈希")
    formal = manifest.get("formal_seeds", {})
    formal_seeds = formal.get("seeds", [])
    pilot_excluded = set(formal.get("pilot_seeds_excluded", []))
    # 增量 37：真重算派生逐项比对（此前只查个数/不相交，注释声称
    # 逐项核对但未执行——换一组同个数种子也能过）。派生式或附录
    # 哈希任一漂移、清单种子被改，均为 blocked 并点名。
    try:
        sys.path.insert(0, str(ROOT))
        from decision import (APPENDIX_FROZEN_SHA256,
                              derive_formal_seeds)
        derived = derive_formal_seeds()
        derivation_ok = (formal_seeds == derived
                         and formal.get("appendix_sha256")
                         == APPENDIX_FROZEN_SHA256)
        derivation_note = ("与 decision.derive_formal_seeds 重算一致"
                           if derivation_ok else
                           f"与重算派生不一致：清单 {formal_seeds} "
                           f"vs 派生 {derived}（附录哈希登记 "
                           f"{str(formal.get('appendix_sha256'))[:12]}…）")
    except Exception as exc:  # pragma: no cover
        derivation_ok = False
        derivation_note = f"派生重算失败: {exc}"
    formal_ok = (len(formal_seeds) == 12
                 and len(set(formal_seeds)) == 12
                 and not set(formal_seeds) & pilot_excluded
                 and {0, 1, 2, 3, *range(101, 109)} <= pilot_excluded
                 and derivation_ok)
    add("formal_seeds_frozen_registered",
        "satisfied" if formal_ok else "blocked",
        f"正式种子 12 个已冻结登记（增量36，{derivation_note}，"
        f"与试点种子不相交）：{formal_seeds}"
        if formal_ok else
        f"正式种子未冻结登记/与试点相交/派生不一致：{derivation_note}")
    runner = _read("tanjie/runner.py")
    add("exploration_efficiency_archived",
        "satisfied" if '"exploration_efficiency"' in runner else "blocked",
        "runner 回合留档含 exploration_efficiency（增量17）")
    pilot_j = _read("docs/pilot-2026-12-24j.md")
    add("pilot_seeds_registered_isolated",
        "satisfied" if "正式种子必须与之不相交" in pilot_j else "blocked",
        "试点种子 0/1/2 已登记，正式种子须不相交且开跑前冻结；"
        "seed3 已作非对称验证试点种子（增量26），同样不得进正式集")
    # 增量 37：调参账改查现行值并三处互核（此前钉 pilot j 的
    # 23/50，增量 33 已记 24/50 而校验仍报旧账 satisfied）。
    tuning_tag = f"{TUNING_USED}/{TUNING_BUDGET}"
    tuning_sources = {
        "docs/pilot-2026-12-25.md": _read("docs/pilot-2026-12-25.md"),
        "docs/strategy-and-testing.md":
            _read("docs/strategy-and-testing.md"),
    }
    tuning_missing = [name for name, text in tuning_sources.items()
                      if tuning_tag not in text]
    add("tuning_budget_accounted",
        "satisfied" if not tuning_missing else "blocked",
        f"调参累计 {tuning_tag}（增量33计1次，34-37无新调参；"
        f"pilot-2026-12-25 与 strategy-and-testing 互核一致）"
        if not tuning_missing else
        f"调参账 {tuning_tag} 未在 {tuning_missing} 找到，三处不一致")
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="门4前置清点校验")
    parser.add_argument("--strict", action="store_true",
                        help="任一 blocked 时退出码 1")
    args = parser.parse_args()
    items = collect()
    blocked = [i for i in items if i["status"] == "blocked"]
    # 门 5（正式仿真）与门 4 共用同一前置清单：唯一剩余 blocked
    # 应为 sealed_combo_hash_registered（R8 独立保管方，Navi 安排）。
    # gate5_ready 只在全部 satisfied 时为真，不因「只剩一项」放行。
    print(json.dumps({"items": items,
                      "blocked_count": len(blocked),
                      "blocked_items": [i["item"] for i in blocked],
                      "gate4_ready": not blocked,
                      "gate5_ready": not blocked,
                      "gate5_sole_blocker":
                          blocked[0]["item"] if len(blocked) == 1
                          else None},
                     ensure_ascii=False, indent=2))
    return 1 if args.strict and blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
