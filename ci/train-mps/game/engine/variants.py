"""规则变体（一局开始时的「世界设定」）。

standard : 原版。起手 10 张、初始战绩点 3、白板 4★ 在牌堆里 3 份、赌命基础概率 20%。
poverty  : 「贫穷开局」。目标：开局大家都很穷、没什么能打伤害的——
  · 起手只有 5 张牌（手牌就是血，起手少 = 一回合打不死人）
  · 初始战绩点 0（第一回合只能打普攻，攒 1 点才有战绩可放）
  · 手牌上限 14（牌堆不会堆成 20 张的水库）
  · 牌堆以白板 4★ 为主：白板 4★ 8 份、5★ 1 份（5★ 占比 35% → 29%），
    摸到「能放战绩的牌」的概率明显下降
  · 每队开局自带 2 点护盾（自创建起 2 回合到期），开局互殴先磨盾
  · 赌命基础概率 20% → 14%，k 系数 3% → 2%，开局更难凭空打掉血
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    id: str
    name: str
    desc: str
    start_hand: int = 10
    init_sp: int = 3
    hand_limit: int = 20
    blank4_weight: int = 3      # 白板（无主动技能的 4★）在牌堆里的份数
    s5_weight: int = 1          # 5★ 在牌堆里的份数
    gamble_base: float = 0.20   # 赌命基础概率
    gamble_k_coef: float = 0.03  # 每点 k 的加成
    opening_shield: int = 0     # 开局护盾
    opening_shield_turns: int = 2
    max_teams: int = 12         # 最多几队（含玩家）


VARIANTS: dict[str, Variant] = {
    "standard": Variant(
        id="standard", name="原版", desc="起手 10 张 / 初始战绩点 3 / 白板 4★×3 / 赌命 20%+3%·k",
    ),
    "poverty": Variant(
        id="poverty", name="贫穷开局",
        desc="起手 5 张 / 初始战绩点 0 / 手牌上限 14 / 白板 4★×10 / 开局 2 点护盾 / 赌命 14%+2%·k",
        start_hand=5, init_sp=0, hand_limit=14,
        blank4_weight=10, s5_weight=1,   # 原作者：四星数量翻 10 倍（白板 4★×10）
        gamble_base=0.14, gamble_k_coef=0.02,
        opening_shield=2, opening_shield_turns=2,
    ),
}

_ALIASES = {
    "std": "standard", "原版": "standard", "标准": "standard",
    "poor": "poverty", "穷": "poverty", "贫穷": "poverty", "贫穷开局": "poverty",
}


def variant_ids() -> list[str]:
    return list(VARIANTS)


def get_variant(name: str | None) -> Variant:
    """按 id / 别名取变体；None 视为 standard。"""
    if not name:
        return VARIANTS["standard"]
    key = str(name).strip().lower()
    key = _ALIASES.get(key, _ALIASES.get(str(name).strip(), key))
    if key not in VARIANTS:
        raise KeyError(f"未知变体：{name}（可选：{', '.join(VARIANTS)}）")
    return VARIANTS[key]
