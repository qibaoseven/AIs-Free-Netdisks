"""C 加速模块（_fastclone.c）的加载/首次自动编译入口。

放在 game/ 根目录下（top-level 模块），engine / skl / ai 都能 `import fastbuild`，
不会形成循环导入。
"""
from __future__ import annotations

import subprocess
import sysconfig
from pathlib import Path

_CACHE = None
_TRIED = False


def load():
    """返回已编译好的 _fastclone 扩展模块；没有就现场用 gcc 编一次；失败返回 None（调用方回退纯 Python）。"""
    global _CACHE, _TRIED
    if _TRIED:
        return _CACHE
    _TRIED = True
    try:
        import importlib
        import _fastclone as m
        _CACHE = m
        return m
    except ImportError:
        pass
    try:
        src = Path(__file__).with_name("_fastclone.c")
        if not src.exists():
            return None
        out = src.with_name("_fastclone" + (sysconfig.get_config_var("EXT_SUFFIX") or ".so"))
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-I", sysconfig.get_paths()["include"],
                        "-o", str(out), str(src)], check=True, timeout=240, capture_output=True)
        importlib.invalidate_caches()
        import _fastclone as m
        _CACHE = m
        return m
    except Exception:
        return None
