"""run_id 全局唯一登记表（增量 45，Mlin 审查并入）。

关闭整份工件重放：probe 工件提交（submit）时把 run_id 与
artifact_digest 登记进 append-only 登记表；同一 run_id 或同一
artifact_digest 再次提交一律具名拒绝——整份照抄重放、换
run_id 重放同一工件、换工件冒用已登记 run_id，三者都过不了。

登记表为 JSONL 哈希链：每条 entry 带 prev_entry_hash 与
entry_hash（对条目内容规范哈希），登记前先整表验链，链断/
条目损坏大声抛错、不静默续写。登记在文件锁内完成
（fcntl.flock，POSIX），并发提交串行化，先登记者胜。

诚实边界：登记表证明「首次提交唯一性」，不证明来源真实性
——无签名密钥，伪造工件抢先首次登记仍可入表；登记表文件
本身被整体删除/替换后旧工件可重新登记。故 authenticity 仍为
registry_uniqueness_only_no_secret，正式判定引用工件须同时
核登记表链与登记时点。默认路径 ~/.creek-ai/run-registry.jsonl，
环境变量 CREEK_AI_RUN_REGISTRY 可改（测试用临时表）。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from .types import canonical_hash

try:
    import fcntl
except ImportError:  # 非 POSIX 平台无 flock：退化为无锁（明示）
    fcntl = None


class DuplicateSubmissionError(ValueError):
    """重复提交（run_id 或 artifact_digest 已登记）具名拒绝。"""


class RegistryCorruptError(ValueError):
    """登记表哈希链断裂/条目损坏，大声失败不续写。"""


def default_registry_path() -> Path:
    env = os.environ.get("CREEK_AI_RUN_REGISTRY")
    if env:
        return Path(env)
    return Path.home() / ".creek-ai" / "run-registry.jsonl"


def _entry_hash(entry: dict) -> str:
    return canonical_hash({k: v for k, v in entry.items()
                           if k != "entry_hash"})


def read_registry(path: Optional[Path] = None) -> list[dict]:
    """读登记表并整表验哈希链；不存在返回空表。"""
    path = Path(path) if path is not None else default_registry_path()
    if not path.exists():
        return []
    entries = []
    prev = None
    for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError as exc:
            raise RegistryCorruptError(
                f"登记表第 {lineno} 行不是 JSON: {exc}") from exc
        if entry.get("prev_entry_hash") != prev:
            raise RegistryCorruptError(
                f"登记表第 {lineno} 行 prev_entry_hash 与前条不符，"
                "哈希链断裂")
        if entry.get("entry_hash") != _entry_hash(entry):
            raise RegistryCorruptError(
                f"登记表第 {lineno} 行 entry_hash 不符，条目被篡改")
        prev = entry["entry_hash"]
        entries.append(entry)
    return entries


def register_submission(run_id: str, artifact_name: str,
                        artifact_digest: str,
                        protocol_hash: Optional[str] = None,
                        registry_path: Optional[Path] = None) -> dict:
    """登记一次工件提交；重复 run_id/digest 具名拒绝。

    返回登记条目（含链哈希）。run_id/artifact_digest 为空大声
    抛错。登记与验链在同一文件锁内完成，防并发双登记。
    """
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id 缺失，不登记")
    if not isinstance(artifact_digest, str) or not artifact_digest:
        raise ValueError("artifact_digest 缺失，不登记")
    path = (Path(registry_path) if registry_path is not None
            else default_registry_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            entries = []
            prev = None
            for lineno, line in enumerate(fh.read().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError as exc:
                    raise RegistryCorruptError(
                        f"登记表第 {lineno} 行不是 JSON: {exc}") from exc
                if entry.get("prev_entry_hash") != prev or \
                        entry.get("entry_hash") != _entry_hash(entry):
                    raise RegistryCorruptError(
                        f"登记表第 {lineno} 行哈希链断裂，拒绝续写")
                prev = entry["entry_hash"]
                entries.append(entry)
            for entry in entries:
                if entry.get("run_id") == run_id:
                    raise DuplicateSubmissionError(
                        f"run_id 已登记，重复提交拒绝: {run_id}")
                if entry.get("artifact_digest") == artifact_digest:
                    raise DuplicateSubmissionError(
                        "artifact_digest 已登记（整份重放），"
                        f"重复提交拒绝: {artifact_digest}")
            new_entry = {
                "seq": len(entries),
                "run_id": run_id,
                "artifact": artifact_name,
                "artifact_digest": artifact_digest,
                "protocol_hash": protocol_hash,
                "prev_entry_hash": prev,
            }
            new_entry["entry_hash"] = _entry_hash(new_entry)
            fh.seek(0, os.SEEK_END)
            fh.write(json.dumps(new_entry, ensure_ascii=False,
                                sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            return new_entry
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
