"""Qt 前置导入约定（必读）。

本模块把 torch/lmfit/matplotlib 等重型科学栈一次性装入 ``sys.modules``。
历史背景：torch 会 patch ``inspect.getfile``，与 shiboken6(PySide6) 的导入
钩子在 six.moves（经 pandas/dateutil）上冲突，因此过去强制"科学栈先于 Qt"。

如今 ``autoxps._compat.harden_six`` 已在根上修掉该冲突（six 合成导入器补
``_path``），**Qt 与科学栈的导入顺序不再受约束**；本模块继续存在的意义：
（1）测试与 CLI 入口的确定性预载（一次性 import，失败早暴露）；
（2）matplotlib 后端锁定 Agg——GUI 谱图用 pyqtgraph，matplotlib 仅服务
报告导出，显式锁死避免其后端探测随导入顺序漂移。

入口（``__main__``）如今先显示开场画面再加载本模块，改善体感启动速度。
"""
from __future__ import annotations

from autoxps._compat import harden_six

harden_six()  # 先于下面任何重型导入（PySide6 可能已被 rthook 预先装入）

import matplotlib

matplotlib.use("Agg")  # 报告导出专用；先于 pyplot 可能的任何导入

import autoxps.ml  # noqa: F401,E402  # torch（经模型导入链）
import autoxps.fit.refine  # noqa: F401,E402  # lmfit → pandas → six
import autoxps.report.xlsx  # noqa: F401,E402  # matplotlib → dateutil → six.moves
