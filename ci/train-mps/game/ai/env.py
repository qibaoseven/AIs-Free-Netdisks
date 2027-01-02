"""AI 基础设施：候选动作枚举、执行、状态克隆与快速评估。

所有 AI（baseline 和神经网络）都通过同一套 Action 抽象与引擎交互：
- enumerate_actions(game, team) 给出当前可执行的原子动作列表（含目标与参数分配）
- execute_action(game, team, action, ui=None) 真正施加到引擎
- clone_game(game) 深拷贝局面，供前瞻搜索使用
"""
from __future__ import annotations

import copy
import itertools
import random
from dataclasses import dataclass
from typing import Any

from engine.engine import Game
from engine.ui import BaseUI, SilentUI


# ----------------------------------------------------------------------
# Action
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Action:
    kind: str                 # "basic" | "skill" | "ult"
    card_uid: int
    skill_name: str = ""      # kind == "skill" 时的技能名（skill / enhanced_skill）
    targets: tuple = ()       # tuple[int] team tid
    args: tuple = ()          # 传给 do_skill / do_ult 的完整 args
    label: str = ""
    use_energy: int = 0       # S-1「赌命」：本次行动手动投入几个奇异能量


# ----------------------------------------------------------------------
# 决策用 UI：替 AI 回答引擎内部的 ask/ask_cards/ask_targets
# ----------------------------------------------------------------------
class PolicyUI(BaseUI):
    """包装原 UI：say 原样转发，选择类问题由策略决定。"""

    def __init__(self, base: BaseUI, rng: random.Random, mode: str = "smart", team_tid: int = -1):
        self.base = base
        self.rng = rng
        self.mode = mode          # "random" | "smart"
        self.team_tid = team_tid

    def say(self, text: str = "") -> None:
        self.base.say(text)

    def ask(self, options, prompt="请选择", allow_cancel=False):
        if not options:
            return None
        if self.mode == "random":
            return self.rng.randrange(len(options))
        return 0

    def ask_targets(self, names, count, prompt="选择目标"):
        if not names:
            return []
        if self.mode == "random":
            idx = list(range(len(names)))
            self.rng.shuffle(idx)
            return idx[:min(count, len(names))]
        # smart：按名字对应顺序选（调用方已通过 targets 参数指定；这里只做兜底）
        return list(range(min(count, len(names))))

    def ask_cards(self, labels, count, prompt="选择手牌"):
        if not labels or count <= 0:
            return []
        count = min(count, len(labels))
        if self.mode == "random":
            idx = list(range(len(labels)))
            self.rng.shuffle(idx)
            return idx[:count]
        # smart：优先弃「价值最低」的牌 —— labels 形如 "名称(属性/命途★ 能量X%)"
        def val(lbl: str):
            stars = 5 if "5★" in lbl else (4 if "4★" in lbl else 3)
            energy = 0
            if "能量" in lbl:
                try:
                    energy = float(lbl.split("能量")[1].split("%")[0])
                except Exception:
                    energy = 0
            return (stars, energy)
        order = sorted(range(len(labels)), key=lambda i: val(labels[i]))
        return order[:count]


class _NullUI(BaseUI):
    pass


# ----------------------------------------------------------------------
# 克隆
# ----------------------------------------------------------------------
def _load_fastclone():
    try:
        import fastbuild as _fb
        return _fb.load()
    except Exception:
        return None


_FC = _load_fastclone()
if _FC is not None and hasattr(_FC, "set_action_type"):
    _FC.set_action_type(Action)

if _FC is not None and hasattr(_FC, "list_contains"):
    _contains = _FC.list_contains
else:
    def _contains(seq, obj):
        return obj in seq


def _clone_game_fast(game: Game) -> Game:
    """C 版深拷贝（语义与 _clone_game_py 完全一致，实测快 10 倍以上）。"""
    from engine.models import Card, Effect, Shield, Team

    ng = _FC.clone(game, Card, Team, Shield, Effect)
    rng2 = random.Random()
    rng2.setstate(game.rng.getstate())
    ng.rng = rng2
    ng.ui = PolicyUI(SilentUI(rng2), rng2, mode="smart")
    return ng


def clone_game(game: Game) -> Game:
    """快速拷贝局面（共享 assets；复制队伍/手牌/牌堆/效果/护盾/RNG 状态），供前瞻模拟。"""
    if _FC is not None:
        return _clone_game_fast(game)
    return _clone_game_py(game)


def _clone_game_py(game: Game) -> Game:
    """纯 Python 版深拷贝（C 扩展不可用时的后备）。"""
    from engine.models import Card, Effect, Shield, Team

    ng = Game.__new__(Game)
    ng.__dict__.update(game.__dict__)
    card_map: dict[int, Card] = {}
    team_map: dict[int, Team] = {}

    def ccard(c: Card) -> Card:
        if c.uid in card_map:
            return card_map[c.uid]
        nc = Card(uid=c.uid, key=c.key, name=c.name, elem=c.elem, path=c.path, stars=c.stars,
                  energy=c.energy, mem=list(c.mem), basic_used=c.basic_used, skill_used=c.skill_used,
                  extra_basic=c.extra_basic, extra_basic_bonus=c.extra_basic_bonus,
                  cooldowns=dict(c.cooldowns), action_count=c.action_count, alive=c.alive)
        card_map[c.uid] = nc
        return nc

    for t in game.teams:
        nt = Team(tid=t.tid, name=t.name, is_player=t.is_player,
                  hand=[ccard(c) for c in t.hand],
                  shields=[Shield(s.amount, s.source_uid, s.turns_left) for s in t.shields],
                  effects=[e.copy() for e in t.effects],
                  av=t.av, sp=t.sp, hand_limit=t.hand_limit, extra_turns=t.extra_turns, alive=t.alive,
                  turn_skills=t.turn_skills, turn_basics=t.turn_basics, turn_damage=t.turn_damage,
                  stolen_this_turn=list(t.stolen_this_turn),
                  limbo=[ccard(c) for c in t.limbo],
                  limbo_return=[ccard(c) for c in t.limbo_return],
                  no_discard=t.no_discard, used_auto_skill=set(t.used_auto_skill),
                  aura_applied=set(t.aura_applied), duel=dict(t.duel) if t.duel else None,
                  extra_turn_flag=t.extra_turn_flag, turn_index=t.turn_index,
                  strange_energy=t.strange_energy, gamble_k=t.gamble_k)
        team_map[t.tid] = nt
    ng.teams = [team_map[t.tid] for t in game.teams]
    ng.deck = [ccard(c) for c in game.deck]
    ng.discard_pile = [ccard(c) for c in game.discard_pile]
    ng.current_team = team_map.get(game.current_team.tid) if game.current_team is not None else None
    ng._extra_ready = [team_map[t.tid] for t in game._extra_ready]
    ng.winner = team_map.get(game.winner.tid) if game.winner is not None else None
    ng.duel = dict(game.duel) if game.duel else None
    ng.controllers = {}
    ng.turn_hooks = {}
    ng.human_tids = set()
    ng.log = []
    rng2 = random.Random()
    rng2.setstate(game.rng.getstate())
    ng.rng = rng2
    ng.ui = PolicyUI(SilentUI(rng2), rng2, mode="smart")
    return ng


# ----------------------------------------------------------------------
# 目标组合
# ----------------------------------------------------------------------
def _enemy_pool(game: Game, team) -> list:
    enemies = game.alive_enemies(team)
    taunt = game.taunt_source(team)
    if taunt is not None:
        enemies = [taunt]
    return enemies


def target_combos(game: Game, team, needs: int, include_self: bool = False) -> list[tuple]:
    enemies = _enemy_pool(game, team)
    if include_self:
        enemies = [team] + enemies
    if needs <= 0:
        return [()]
    if not enemies:
        return []
    k = min(needs, len(enemies))
    if k == len(enemies):
        # 全选；多目标时按手牌数从多到少排（T1 给最需要集火的目标），并补充少量排列
        base = tuple(sorted(range(len(enemies)), key=lambda i: -len(enemies[i].hand)))
        out = {tuple(enemies[i].tid for i in base)}
        if k >= 2:
            for perm in itertools.islice(itertools.permutations(range(len(enemies))), 6):
                out.add(tuple(enemies[i].tid for i in perm))
        return list(out)
    # 部分选择：组合（升序）以及前几种排列
    idxs = list(range(len(enemies)))
    out = []
    seen = set()
    for combo in itertools.permutations(idxs, k):
        key = tuple(enemies[i].tid for i in combo)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
        if len(out) >= 12:
            break
    return out


# ----------------------------------------------------------------------
# args 生成（choices + alloc）
# ----------------------------------------------------------------------
def _choices_variants(sd: dict) -> list[tuple]:
    arg_defs = sd.get("args") or []
    if not arg_defs:
        return [()]
    lists = []
    for a in arg_defs:
        ch = a.get("choices")
        if ch:
            lists.append([int(c) for c in ch])
        else:
            lo = int(a.get("min", 0))
            hi = int(a.get("max", lo))
            lists.append(list(range(lo, hi + 1)))
    out = []
    for combo in itertools.product(*lists):
        out.append(tuple(int(v) for v in combo))
    return out or [()]


def _alloc_variants(game: Game, team, card, sd: dict, targets: list, base_args: tuple) -> list[tuple]:
    alloc = sd.get("alloc")
    if not alloc:
        return [base_args]
    total = game._alloc_total(alloc, team, card, list(base_args))
    slots = int(alloc.get("slots", 3))
    k = max(0, min(slots, len(targets)))
    if total <= 0:
        return [base_args + (0,) * slots]
    variants: list[tuple[int, ...]] = []

    def add(v):
        v = tuple(v) + (0,) * (slots - len(v))
        if v not in variants:
            variants.append(v)

    if k == 0:
        add((total,))
        return [base_args + v for v in variants]
    # 1) 全给 T1
    add([total] + [0] * (k - 1))
    # 2) 尽量均分
    even = [total // k + (1 if i < total % k else 0) for i in range(k)]
    add(even)
    if k >= 2:
        # 3) 一半给 T1，其余均分
        half = total // 2
        rest = total - half
        add([half] + [rest // (k - 1) + (1 if i < rest % (k - 1) else 0) for i in range(k - 1)])
        # 4) 按目标手牌数加权（手牌越多分摊越多）
        hands = [max(1, len(t.hand)) for t in targets[:k]]
        s = sum(hands)
        w = [total * h // s for h in hands]
        w[0] += total - sum(w)
        add(w)
    return [base_args + v for v in variants]


def action_args_variants(game: Game, team, card, sd: dict, targets: list) -> list[tuple]:
    out = []
    for base in _choices_variants(sd):
        for v in _alloc_variants(game, team, card, sd, targets, base):
            if v not in out:
                out.append(v)
    return out


# ----------------------------------------------------------------------
# 候选动作枚举
# ----------------------------------------------------------------------
def energy_options(team) -> list[int]:
    """S-1「赌命」：本次行动可手动投入的奇异能量数（行动本身先 +1，所以上限 = 持有 + 1）。"""
    mx = int(team.strange_energy) + 1
    if mx <= 12:
        return list(range(0, mx + 1))
    return [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, mx]


def enumerate_actions(game: Game, team, include_enhanced=True) -> list[Action]:
    if not team.alive or game.game_over:
        return []
    out: list[Action] = []
    eopts = energy_options(team) if getattr(game, "season_mechanic", None) == "赌命" else [0]

    def with_energy(base_kwargs: dict, base_label: str):
        for u in eopts:
            kw = dict(base_kwargs)
            kw["use_energy"] = u
            kw["label"] = base_label if u == 0 else f"{base_label} 用奇能{u}"
            yield Action(**kw)
    for card in list(team.hand):
        if not _contains(team.hand, card):
            continue
        # 普攻
        bsd = game.basic_option(team, card)
        if bsd is not None:
            needs = int(bsd.get("needs", 1))
            for combo in target_combos(game, team, needs):
                out.extend(with_energy(dict(kind="basic", card_uid=card.uid, targets=combo),
                                       f"{card.name} 普攻→{combo}"))
        # 战绩
        for sname, sd in game.skill_options(team, card):
            if not include_enhanced and sd.get("kind") == "enhanced_skill":
                continue
            needs = int(sd.get("needs", 1 if sd.get("kind") == "skill" else 0))
            combos = target_combos(game, team, needs, include_self=bool(sd.get("target_self")))
            if needs > 0 and not combos:
                continue
            if needs <= 0:
                combos = [()]
            for combo in combos:
                tgts = [game.team_by_tid(t) for t in combo]
                for args in action_args_variants(game, team, card, sd, tgts):
                    out.extend(with_energy(dict(kind="skill", card_uid=card.uid, skill_name=sname,
                                                targets=combo, args=args),
                                           f"{card.name} {sd.get('name', sname)}→{combo} args={args}"))
        # 刻律德菈被动：军工=6 时重放一次本回合已用过的战绩
        if team.effect_sum("JUNGONG") >= 6 and card.skill_used > 0:
            for sname, sd in game.skill_options(team, card, recast=True):
                needs = int(sd.get("needs", 1 if sd.get("kind") == "skill" else 0))
                combos = target_combos(game, team, needs, include_self=bool(sd.get("target_self")))
                if needs > 0 and not combos:
                    continue
                if needs <= 0:
                    combos = [()]
                for combo in combos:
                    tgts = [game.team_by_tid(t) for t in combo]
                    for args in action_args_variants(game, team, card, sd, tgts):
                        out.extend(with_energy(dict(kind="recast", card_uid=card.uid, skill_name=sname,
                                                    targets=combo, args=args),
                                               f"军工重放 {card.name} {sd.get('name', sname)}→{combo}"))
        # 终结技
        if game.ult_ready(team, card):
            sd = game.assets.kit(card.key).get("skills", {}).get("ult")
            if sd:
                needs = int(sd.get("needs", 0))
                combos = target_combos(game, team, needs)
                if needs > 0 and not combos:
                    combos = []
                elif needs <= 0:
                    combos = [()]
                for combo in combos:
                    tgts = [game.team_by_tid(t) for t in combo]
                    for args in action_args_variants(game, team, card, sd, tgts):
                        out.extend(with_energy(dict(kind="ult", card_uid=card.uid, targets=combo,
                                                    args=args),
                                               f"{card.name} 终结技→{combo} args={args}"))
    return out


def execute_action(game: Game, team, act: Action) -> bool:
    card = None
    for c in team.hand:
        if c.uid == act.card_uid:
            card = c
            break
    if card is None:
        return False
    targets = [game.team_by_tid(t) for t in act.targets]
    targets = [t for t in targets if t is not None]
    ue = int(getattr(act, "use_energy", 0) or 0)
    if act.kind == "basic":
        return game.do_basic(team, card, targets=targets if targets else None, use_energy=ue)
    if act.kind == "skill":
        return game.do_skill(team, card, act.skill_name, targets=targets if targets else None,
                             args=list(act.args) if act.args else None, use_energy=ue)
    if act.kind == "recast":
        return game.do_skill(team, card, act.skill_name, targets=targets if targets else None,
                             args=list(act.args) if act.args else None, use_energy=ue, recast=True)
    if act.kind == "ult":
        return game.do_ult(team, card, targets=targets if targets else None,
                           args=list(act.args) if act.args else None, use_energy=ue)
    return False


# ----------------------------------------------------------------------
# 局面评估（站在 me 视角，越大越好）
# ----------------------------------------------------------------------
def _hand_quality(game: Game, team) -> float:
    """手牌质量：有过牌/换牌时，把白板换成「有技能的牌 / 5★」才是真赚（找大哥）。20 张封顶。"""
    vals = []
    for c in team.hand:
        kit = game.assets.kit(c.key)
        v = 0.9
        if kit.get("skills"):
            v += 0.5
        if c.stars >= 5:
            v += 0.3
        vals.append(v)
    vals.sort(reverse=True)
    if len(vals) <= 20:
        return sum(vals)
    return sum(vals[:20]) + sum(vals[20:]) * 0.1


def evaluate(game: Game, me_tid: int) -> float:
    me = game.team_by_tid(me_tid)
    if me is None:
        return -1e9
    if not me.alive:
        return -1e6
    others = [t for t in game.teams if t is not me]
    alive_others = [t for t in others if t.alive]
    if not alive_others:
        return 1e6
    score = 0.0
    # 战术①「手牌上限 20 是隐形天花板」+ 按质量计价：白板 0.9 / 有技能 +0.5 / 5★ +0.3
    # → 换牌（摸新牌、超限弃旧牌）把白板换走、摸到有技能的大牌，评估上直接是赚的
    score += _hand_quality(game, me)
    # 战术②「护盾自创建起 2 回合过期」：盾是消耗品不是资产，价值略降
    score += me.shield_total() * 0.5
    # 战术③「战绩点是回合内额度不是库存」：普攻 +1、上限 5、0 点也能出强化战绩/终结技 → 别为攒点不出牌
    score += me.sp * 0.6
    # 战术⑦「攒资源开大」：能量进度按比例计价 + 已就绪的终结技额外加分（大招就是大哥）
    for c in me.hand:
        cap = game.energy_cap(c)
        if cap and cap > 0:
            score += min(1.0, max(0.0, float(c.energy) / float(cap))) * 1.6
        if game.ult_ready(me, c):
            score += 3.0
    # 战术④「奇能是大坑」：k 命中后只留 10%、没中留 30%，攒不起来 → k 给很小的分；
    # 奇异能量留作补刀（0.04/点），只在一次投入能翻出命中/能补刀时才值得投
    score += min(me.gamble_k, 200.0) * 0.05 + min(me.strange_energy, 50) * 0.04
    # 我的增益 / 资源层数
    for e in me.effects:
        k = e.key
        if k in ("DMG_UP", "RM_UP", "HUOHUO_UP", "LUOCHA_UP", "HERTA_UP", "BASIC_UP"):
            score += min(e.data, 300) * 0.035   # 战术⑤「增伤/易伤是乘区」：先铺再放大招，乘区更值钱
        elif k in ("BURN_FULL", "AHHA_TIME"):
            score += 6.0
        elif k == "FORM":
            score += 8.0 + 2.0 * e.data
        elif k == "EXTRA_TURN_UP":
            score += 5.0
        elif k == "DUEL":
            score += 4.0
        elif k in ("SHIELD", "SUNDAY_READY"):
            score += 3.0
        elif k == "HAND_CUT":
            score -= 3.0 * e.data
        elif k == "TAUNT":
            score -= 0.5
        elif k == "SPARK":                      # 白厄 火种：每层 +10% 增伤；12 层 = 白厄终结技（全体大伤害）
            score += min(e.data, 30) * 0.30
        elif k == "WISDOM":                     # 大黑塔 智识：1 层 = 一次强化战绩（5+3+0 / 2+1+0 / 0+3+0）
            score += min(e.data, 5) * 2.0
        elif k == "LAW":                        # 刻律德菈 律法：16 层 = 终结技，每层 +10% 增伤
            score += min(e.data, 40) * 0.12
        elif k == "BUTTERFLY":                  # 遐蝶 蝶影：终结技每层全体 2+0+0
            score += min(e.data, 5) * 0.8
        elif k == "AFTERFLARE":                 # 末光：每层 +10% 伤害
            score += min(e.data, 30) * 0.1
        elif k == "FERVOR":                     # 砂金•波戏 激情：3 层 = 强化欢愉战绩
            score += min(e.data, 10) * 0.4
        elif k == "YAO_JOY":                    # 爻光 欢愉资源
            score += min(e.data, 10) * 0.4
        elif k in ("CARNIVAL", "CARNIVAL_PLUS"):
            score += 3.0
        elif k in ("EXTRA_BASIC", "BEAUTY"):
            score += 2.0
        elif k == "HEARTHLORN":
            score += min(e.data, 60) * 0.02
        elif k in ("GEM_ENERGY", "INTEREST", "VIBES", "ELLEN_PTS", "FRAGMENT", "OATH", "SWORD_HEART", "PATRON"):
            score += min(e.data, 40) * 0.08
    # 各敌方
    for t in alive_others:
        score -= (len(t.hand) * 1.15 + t.shield_total() * 0.45 + t.sp * 0.3 + 2.5)
        # 战术⑥「集火残血是最短路径」：谁的牌先见底谁先死 → 残血梯度加分
        if len(t.hand) <= 1:
            score += 3.5
        elif len(t.hand) <= 2:
            score += 2.0
        elif len(t.hand) <= 4:
            score += 0.7
        for e in t.effects:
            if e.key in ("VULN", "HYS_VULN", "FINALITY", "PEARL_MARK"):
                score += min(e.data, 200) * 0.012
            elif e.key == "BASIC_VULN":
                score += min(e.data, 100) * 0.008
            elif e.key == "HAPPY_T":
                score += min(e.data, 3) * 0.5
            elif e.key in ("KAFKA_DOT", "OMEN", "LOCK5", "HAND_CUT"):
                score += 1.5
            elif e.key == "BURN_FULL":
                score -= 3.0
    return score


def game_result_for_team(game: Game, tid: int) -> float:
    """终局回报：胜 1，负 0；平局/超时按剩余手牌比例给部分分。"""
    if game.winner is not None:
        return 1.0 if game.winner.tid == tid else 0.0
    me = game.team_by_tid(tid)
    if me is None or not me.alive:
        return 0.0
    alive = [t for t in game.teams if t.alive]
    if len(alive) <= 1:
        return 1.0
    return 0.0


# ----------------------------------------------------------------------
# C 加速：evaluate() 换成 C 实现（_fastclone.c）；不可用则保留 Python 版
# ----------------------------------------------------------------------
evaluate_py = evaluate
if _FC is not None and hasattr(_FC, "evaluate"):
    _eval_c = _FC.evaluate

    def evaluate(game: Game, me_tid: int) -> float:
        return _eval_c(game, me_tid)


# ----------------------------------------------------------------------
# C 加速：枚举积木（target_combos / _choices_variants / _alloc_variants /
# action_args_variants / energy_options）换成 C 实现，enumerate_actions 仍用 Python 循环调用它们
# ----------------------------------------------------------------------
target_combos_py = target_combos
_choices_variants_py = _choices_variants
_alloc_variants_py = _alloc_variants
action_args_variants_py = action_args_variants
energy_options_py = energy_options
if _FC is not None:
    _tc, _cv, _av, _aav, _eo = (_FC.target_combos, _FC.choices_variants, _FC.alloc_variants,
                                _FC.action_args_variants, _FC.energy_options)

    def target_combos(game, team, needs, include_self=False, _f=_tc):
        return _f(game, team, needs, bool(include_self))

    def _choices_variants(sd, _f=_cv):
        return _f(sd)

    def _alloc_variants(game, team, card, sd, targets, base_args, _f=_av):
        return _f(game, team, card, sd, targets, base_args)

    def action_args_variants(game, team, card, sd, targets, _f=_aav):
        return _f(game, team, card, sd, targets)

    def energy_options(team, _f=_eo):
        return _f(team)

# ----------------------------------------------------------------------
# C 加速：enumerate_actions 主体换成 C 实现（_fastclone.c），保留 Python 原版 _enumerate_actions_py
# ----------------------------------------------------------------------
_enumerate_actions_py = enumerate_actions
_en_act_c = _FC.enumerate_actions if (_FC is not None and hasattr(_FC, "enumerate_actions")) else None


def enumerate_actions(game: Game, team, include_enhanced=True, with_labels=True) -> list[Action]:
    """with_labels=False 时跳过 UI 标签拼接（自博弈/AI 不用 label，省字符串开销）。"""
    if _en_act_c is not None:
        return _en_act_c(game, team, bool(include_enhanced), bool(with_labels))
    return _enumerate_actions_py(game, team, include_enhanced)
