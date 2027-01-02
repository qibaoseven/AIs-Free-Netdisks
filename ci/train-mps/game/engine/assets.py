"""资产加载：characters.json / effects.json / skills.json / data/build/*.skl"""

from __future__ import annotations

import json
from pathlib import Path

from skl import binary

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BUILD_DIR = DATA_DIR / "build"


class Assets:
    def __init__(self, data_dir: str | Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.build_dir = self.data_dir / "build"

        self.characters: dict[str, dict] = json.loads(
            (self.data_dir / "characters.json").read_text(encoding="utf-8"))
        self.char_keys: list[str] = list(self.characters.keys())

        eff_raw = json.loads((self.data_dir / "effects.json").read_text(encoding="utf-8"))
        self.effects: dict[int, dict] = {int(v["id"]): v for v in eff_raw.values()}
        self.effect_by_key: dict[str, dict] = {v["key"]: v for v in eff_raw.values()}

        skills_path = self.data_dir / "skills.json"
        self.skills: dict = json.loads(skills_path.read_text(encoding="utf-8")) if skills_path.exists() else {}
        self.standard: dict = self.skills.get("standard", {})
        self.kits: dict[str, dict] = self.skills.get("characters", {})

        self.programs: dict[str, dict[str, list[int]]] = {}
        if self.build_dir.exists():
            for f in sorted(self.build_dir.glob("*.skl")):
                self.programs[f.stem] = binary.load_program(f)

    # ------------------------------------------------------------------
    def char(self, key: str) -> dict:
        return self.characters[key]

    def kit(self, key: str) -> dict:
        return self.kits.get(key, {})

    def effect_id(self, key: str) -> int:
        return int(self.effect_by_key[key]["id"])

    def effect_meta_by_id(self, eid: int) -> dict:
        return self.effects[eid]

    def effect_meta_by_key(self, key: str) -> dict:
        return self.effect_by_key[key]

    def skill_def(self, char_key: str, skill_name: str) -> dict | None:
        """查找角色的技能定义（含 standard 默认回退）。"""
        kit = self.kit(char_key)
        s = kit.get("skills", {}).get(skill_name)
        if s is not None:
            return s
        if skill_name in self.standard:
            return self.standard[skill_name]
        return None

    def impl_code(self, impl: str) -> tuple[list[int], str] | None:
        """解析 'unit:func' → (words, func)。找不到返回 None。"""
        if not impl or ":" not in impl:
            return None
        unit, func = impl.split(":", 1)
        prog = self.programs.get(unit)
        if not prog or func not in prog:
            return None
        return prog[func], func

    def has_impl(self, impl: str) -> bool:
        return self.impl_code(impl) is not None


_ASSETS: Assets | None = None


def get_assets(reload: bool = False) -> Assets:
    global _ASSETS
    if _ASSETS is None or reload:
        _ASSETS = Assets()
    return _ASSETS


# ---------------------------------------------------------------------------
# C 加速：Assets.kit 换成 C 实现（_fastclone.c）；不可用则保留 Python 版
# ---------------------------------------------------------------------------
_kit_py = Assets.kit
try:
    import fastbuild as _fb
    _fc = _fb.load()
except Exception:
    _fc = None
if _fc is not None:
    if hasattr(_fc, "am_kit"):
        if not issubclass(Assets, _fc.AssetsMixin):
            Assets.__bases__ = (_fc.AssetsMixin,)
        Assets.kit = _fc.am_kit
    if hasattr(_fc, "am_impl_code"):
        Assets.impl_code = _fc.am_impl_code
    else:
        _kit_c = _fc.kit

        def _kit(self, key):
            return _kit_c(self, key)

        Assets.kit = _kit
