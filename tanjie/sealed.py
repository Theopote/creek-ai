"""封存集与 R8 规则形式的独立保管方接口（协议 10.1、11.4）。

纪律：本模块只定义接口与哈希承诺格式，不实现 R8 内容，
不持有、不访问任何封存集数据。实现者只拿环境接口，
拿不到生成器代码与参数分布细节。
"""
from __future__ import annotations

import hashlib
from typing import Protocol


class SealedCustodian(Protocol):
    """独立保管方接口。实现由非实现者一方提供（协议 11.4 角色分离）。

    TODO: R8 保管方由谁担任待拍板（协议 10.6）。
    """

    def commitment_hash(self) -> str:
        """封存集组合的 SHA-256 承诺哈希（协议 2.4、11.1）。"""
        ...

    def draw_exam_rule_set(self, exam_seed: int):
        """考试时在封存集内抽取规则集；抽取过程与种子考试后公开。"""
        ...

    def reveal_after_exam(self) -> dict:
        """考试后公开封存内容以核对承诺哈希（协议第 8 节）。"""
        ...


class SealedAccessForbidden(RuntimeError):
    """开发期访问封存集判定违规（协议 2.4）。"""


def commitment_hash_of(payload: bytes) -> str:
    """哈希承诺格式工具：对冻结物计算 SHA-256（协议 11.1）。"""
    return hashlib.sha256(payload).hexdigest()


def forbidden_custodian() -> SealedCustodian:
    """占位保管方：任何访问直接抛错，防止开发期误触封存集。"""

    class _Forbidden:
        def commitment_hash(self) -> str:
            raise SealedAccessForbidden("封存集由独立保管方持有，开发期禁止访问")

        def draw_exam_rule_set(self, exam_seed: int):
            raise SealedAccessForbidden("封存集由独立保管方持有，开发期禁止访问")

        def reveal_after_exam(self) -> dict:
            raise SealedAccessForbidden("封存集由独立保管方持有，开发期禁止访问")

    return _Forbidden()  # type: ignore[return-value]
