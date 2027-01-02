"""游戏核心数据模型：角色牌（Card）、效果实例（Effect）、队伍（Team）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skl import isa

# 初代 honkai.py 的属性 / 命途速度表（沿用）
TYPE_SPEED = {
    "雷": 7,
    "冰": 6,
    "火": 5,
    "风": 4,
    "物理": 3,
    "虚数": 2,
    "量子": 1,
}
PATH_BONUS = {
    "记忆": 8,
    "毁灭": 7,
    "虚无": 6,
    "巡猎": 5,
    "智识": 4,
    "同谐": 3,
    "存护": 2,
    "丰饶": 1,
    "欢愉": 6,
    "终焉": 7,
}


def calc_speed(elem: str, path: str) -> int:
    return TYPE_SPEED.get(elem, 1) + PATH_BONUS.get(path, 0)


@dataclass
class Card:
    uid: int
    key: str
    name: str
    elem: str
    path: str
    stars: int
    energy: float = 0.0
    mem: list = field(default_factory=lambda: [0] * isa.MEM_SIZE)
    basic_used: int = 0
    skill_used: int = 0
    extra_basic: int = 0          # 本回合额外的普攻机会（希儿 / 火花等）
    extra_basic_bonus: int = 0    # 额外普攻的增伤%
    cooldowns: dict = field(default_factory=dict)
    action_count: int = 0         # 本回合该角色已行动次数
    alive: bool = True            # 卡本身是否还在游戏里

    def speed(self) -> int:
        return calc_speed(self.elem, self.path)

    def label(self) -> str:
        return f"{self.name}"

    def brief(self) -> str:
        return f"{self.name}({self.elem}/{self.path}{self.stars}★ 能量{self.energy:.0f}%)"


@dataclass
class Effect:
    eid: int
    key: str
    data: int
    duration: int                 # 0 = 永久；>0 = 剩余己方回合数
    source_uid: int = -1          # 来源卡牌 uid
    source_team: int = -1         # 来源队伍 tid
    av_left: float | None = None  # 行动值计时（完全燃烧 / 缭乱）
    extra: dict = field(default_factory=dict)

    def copy(self) -> "Effect":
        return Effect(self.eid, self.key, self.data, self.duration,
                      self.source_uid, self.source_team, self.av_left, dict(self.extra))


@dataclass
class Shield:
    amount: int
    source_uid: int
    turns_left: int = 2   # 自创建起 2 回合时限（按拥有者自己的回合结算，见 Game.end_turn）


@dataclass
class Team:
    tid: int
    name: str
    is_player: bool
    hand: list = field(default_factory=list)
    shields: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    av: float = 0.0
    sp: int = 3
    hand_limit: int = 20
    extra_turns: int = 0
    alive: bool = True
    turn_skills: int = 0
    turn_basics: int = 0
    turn_damage: int = 0
    stolen_this_turn: list = field(default_factory=list)   # [(target_tid, count)]
    limbo: list = field(default_factory=list)              # FUGUE_OUT 暂存
    limbo_return: list = field(default_factory=list)
    no_discard: bool = False
    used_auto_skill: set = field(default_factory=set)
    aura_applied: set = field(default_factory=set)
    duel: dict | None = None
    extra_turn_flag: bool = False
    turn_index: int = 0
    strange_energy: int = 0      # 赛季 S-1「赌命」：奇异能量
    gamble_k: float = 0.0        # 赛季 S-1「赌命」：k 值

    # ---------------- 基础属性 ----------------
    def hand_speed(self) -> int:
        return max((c.speed() for c in self.hand), default=0)

    def speed(self) -> int:
        s = self.hand_speed()
        if self.has_effect("BURN_FULL"):
            s = int(s * 1.5)
        if self.has_effect("AHHA_TIME"):
            s = int(s * 1.3)
        return max(s, 1)

    def action_value(self) -> float:
        return 1000.0 / self.speed()

    def shield_total(self) -> int:
        return sum(s.amount for s in self.shields)

    def card_by_uid(self, uid: int) -> Card | None:
        for c in self.hand:
            if c.uid == uid:
                return c
        return None

    # ---------------- 效果查询 ----------------
    def effects_of(self, key: str | None = None, eid: int | None = None) -> list[Effect]:
        out = []
        for e in self.effects:
            if key is not None and e.key != key:
                continue
            if eid is not None and e.eid != eid:
                continue
            out.append(e)
        return out

    def has_effect(self, key: str) -> bool:
        return any(e.key == key for e in self.effects)

    def effect_sum(self, *keys: str) -> int:
        keyset = set(keys)
        return sum(e.data for e in self.effects if e.key in keyset)

    def effect_count(self, key: str) -> int:
        return sum(1 for e in self.effects if e.key == key)

    def remove_effect(self, eff: Effect) -> None:
        if eff in self.effects:
            self.effects.remove(eff)

    def clear_effects(self, key: str) -> None:
        self.effects = [e for e in self.effects if e.key != key]

# ---------------------------------------------------------------------------
# C 加速：把 Team 的几个高频效果查询换成 C 实现（_fastclone.c），不可用则保留 Python 版
# ---------------------------------------------------------------------------
try:
    import fastbuild as _fastbuild
    _FC = _fastbuild.load()
except Exception:
    _FC = None
if _FC is not None:
    _he, _ec, _es, _eo = _FC.team_has_effect, _FC.team_effect_count, _FC.team_effect_sum, _FC.team_effects_of

    def _has_effect(self, key, _f=_he):
        return _f(self, key)

    def _effect_count(self, key, _f=_ec):
        return _f(self, key)

    def _effect_sum(self, *keys, _f=_es):
        return _f(self, *keys)

    def _effects_of(self, key=None, eid=None, _f=_eo):
        return _f(self, key, eid)

    if hasattr(_FC, "m_has_effect"):
        # C 方法描述符直接挂类（无 Python 包装层）：先让 Team 继承 C 的 FastMixin
        if not issubclass(Team, _FC.TeamMixin):
            Team.__bases__ = (_FC.TeamMixin,)
        Team.has_effect = _FC.m_has_effect
        Team.effect_count = _FC.m_effect_count
        Team.effect_sum = _FC.m_effect_sum
        Team.effects_of = _FC.m_effects_of
    else:
        Team.has_effect = _has_effect
        Team.effect_count = _effect_count
        Team.effect_sum = _effect_sum
        Team.effects_of = _effects_of

    # ---- Team / Card 速度与护盾的 C 方法 ----
    if hasattr(_FC, "set_speed_tables"):
        _FC.set_speed_tables(TYPE_SPEED, PATH_BONUS)
    if hasattr(_FC, "m_ft_hand_speed"):
        _hand_speed_py = Team.hand_speed
        _speed_py = Team.speed
        _action_value_py = Team.action_value
        _shield_total_py = Team.shield_total
        Team.hand_speed = _FC.m_ft_hand_speed
        Team.speed = _FC.m_ft_speed
        Team.action_value = _FC.m_ft_action_value
        Team.shield_total = _FC.m_ft_shield_total
    if hasattr(_FC, "cm_speed"):
        _card_speed_py = Card.speed
        if not issubclass(Card, _FC.CardMixin):
            Card.__bases__ = (_FC.CardMixin,)
        Card.speed = _FC.cm_speed

    _card_eq_orig = Card.__eq__
    _ceq = _FC.card_eq
    if hasattr(_FC, "set_card_type"):
        _FC.set_card_type(Card)

    def _card_eq(self, other, _f=_ceq):
        return _f(self, other)

    Card.__eq__ = _card_eq
