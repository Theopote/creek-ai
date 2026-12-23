"""Creek（探界）`creek-ai` 品牌别名包。

原名《探界》(Tanjie)，2026-12-23 改名 Creek（探界），仓库/包限定名
creek-ai——every civilization begins by a creek / 每个新文明都从水边
开始。内部实现包仍为 `tanjie`（原名保留追溯）；本包与之等价：

    import creek_ai          # 等价 import tanjie
    import creek_ai.env      # 与 tanjie.env 为同一模块对象

子模块在 sys.modules 中登记为同一对象，避免两份模块状态并存；
现有 `import tanjie...` 代码不受影响。
"""
import importlib as _importlib
import sys as _sys

import tanjie as _tanjie
from tanjie import *  # noqa: F401,F403  (re-export tanjie.__all__)
from tanjie import __all__, __version__  # noqa: F401

# 品牌别名：新名类名指向同一类，不另建子类以免 isinstance 分裂。
CreekAgent = _tanjie.TanjieAgent

_SUBMODULES = ("agent", "bf01", "costs", "env", "golden", "metrics",
               "modules", "rules", "runner", "sealed", "stats",
               "systems", "types")
for _name in _SUBMODULES:
    _mod = _importlib.import_module(f"tanjie.{_name}")
    _sys.modules[f"creek_ai.{_name}"] = _mod
    globals()[_name] = _mod
del _name, _mod

__all__ = list(__all__) + ["CreekAgent"]
