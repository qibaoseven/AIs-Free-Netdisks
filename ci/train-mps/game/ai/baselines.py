"""四版基准 AI：random（混乱）/ weak（弱）/ greedy（贪心）/ strong（强）。"""
from __future__ import annotations

import random

from engine.engine import Game

from .env import (Action, PolicyUI, clone_game, enumerate_actions, evaluate,
                  execute_action, target_combos)

KIND_W = {"basic": 1.0, "skill": 2.3, "ult": 3.6}


class BaseAgent:
    name = "base"
    ui_mode = "smart"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.hook = None   # 训练/数据收集用：每次决策后回调 hook(game, team, actions, act, acted)

    # 子类实现：从候选动作里选一个，或返回 None 结束回合
    def choose(self, game: Game, team, actions: list[Action], acted: int) -> Action | None:
        raise NotImplementedError

    def play(self, game: Game, team) -> None:
        base_ui = game.ui
        game.ui = PolicyUI(base_ui, self.rng, mode=self.ui_mode, team_tid=team.tid)
        try:
            guard = 0
            acted = 0
            while team.alive and not game.game_over and guard < 100:
                guard += 1
                actions = enumerate_actions(game, team)
                if not actions:
                    break
                act = self.choose(game, team, actions, acted)
                if self.hook is not None:
                    self.hook(game, team, actions, act, acted)
                if act is None:
                    break
                if not execute_action(game, team, act):
                    break
                acted += 1
        finally:
            game.ui = base_ui

    def __call__(self, game: Game, team) -> None:
        self.play(game, team)


def static_score(game: Game, team, act: Action) -> float:
    """不看模拟的粗评分，用于候选剪枝、greedy 排序。
    融进三人桌复盘的经验：集火残血 / 战绩点是回合内额度 / 手牌 20 上限 / 奇能别乱投。"""
    s = KIND_W.get(act.kind, 1.0)
    if act.targets:
        hands = []
        for tid in act.targets:
            t = game.team_by_tid(tid)
            if t is not None and t.alive:
                hands.append(len(t.hand) - t.shield_total() * 0.5)
        if hands:
            mh = min(hands)
            s += 0.9 * max(0.0, 6.0 - mh) / 6.0      # 集火最薄的
            if mh <= 2:
                s += 0.5                             # 补刀优先
    if act.kind == "skill" and act.skill_name == "enhanced_skill":
        s += 0.4
    # 战术「战绩点是回合内额度不是库存」：0 点时先普攻（+1 点，白嫖输出）
    if act.kind == "basic" and team.sp <= 0:
        s += 0.35
    # 战术「手牌上限 20 是隐形天花板」：已经 20 张 → 非普攻动作（摸/偷/抽）溢出，小降权
    if len(team.hand) >= team.hand_limit and act.kind != "basic":
        s -= 0.25
    # 战术「奇能是大坑」：默认不投（能量留着补刀）；只有目标手牌 ≤3（这一下能补刀/击杀）才鼓励多投
    ue = int(getattr(act, "use_energy", 0) or 0)
    if ue:
        low_tgt = 99
        for tid in act.targets:
            tt = game.team_by_tid(tid)
            if tt is not None and tt.alive:
                low_tgt = min(low_tgt, len(tt.hand))
        s += 0.12 * ue if low_tgt <= 3 else -0.05 * ue
    return s


# ---------------------------------------------------------------------------
# C 加速：static_score 换成 C 实现（_fastclone.c），不可用则保留 Python 版
# ---------------------------------------------------------------------------
_static_score_py = static_score
try:
    import fastbuild as _fb_base
    _FC_B = _fb_base.load()
except Exception:
    _FC_B = None
if _FC_B is not None and hasattr(_FC_B, "static_score"):
    static_score = _FC_B.static_score


def prune(game: Game, team, actions: list[Action], k: int) -> list[Action]:
    """静态评分剪枝。S-1「赌命」后同一动作有多个 use_energy 变体：
    先按基础动作（kind/card/skill/targets/args）分组，各组按静态评分排序后轮转取，
    保证不会因为变体太多把其它动作挤掉。"""
    if len(actions) <= k:
        return actions
    groups: dict = {}
    for a in actions:
        gkey = (a.kind, a.card_uid, a.skill_name, tuple(a.targets), tuple(a.args))
        groups.setdefault(gkey, []).append(a)
    for g in groups.values():
        mx = max(getattr(a, "use_energy", 0) for a in g)
        # 组内顺序：不投（0）→ 全投（mx）→ 其余从小到大。默认不乱投，但保留“全投”给模拟去发现补刀/翻盘。
        g.sort(key=lambda a: (0 if getattr(a, "use_energy", 0) == 0 else
                              (1 if getattr(a, "use_energy", 0) == mx else 2),
                              getattr(a, "use_energy", 0), a.label))
    order = sorted(groups.values(), key=lambda g: (-static_score(game, team, g[0]), g[0].label))
    out = []
    idx = 0
    while len(out) < k:
        added = False
        for g in order:
            if idx < len(g):
                out.append(g[idx])
                added = True
                if len(out) >= k:
                    break
        if not added:
            break
        idx += 1
    return out


# ----------------------------------------------------------------------
class RandomAI(BaseAgent):
    """混乱：几乎不出牌，出了也完全随机——乱选动作、乱选目标、乱弃牌、乱投奇异能量。"""
    name = "random"
    ui_mode = "random"

    def __init__(self, seed: int | None = None, pass_first: float = 0.99, pass_after: float = 0.99):
        super().__init__(seed)
        self.pass_first = pass_first     # 回合开始直接发呆（结束回合）的概率
        self.pass_after = pass_after     # 出过 1 张之后继续发呆的概率

    def choose(self, game, team, actions, acted):
        if acted > 0 and self.rng.random() < self.pass_after:
            return None
        if self.rng.random() < self.pass_first:
            return None
        act = self.rng.choice(actions)
        # 随机换一个目标（有时不打最优目标）
        if act.targets and self.rng.random() < 0.5:
            enemies = game.alive_enemies(team)
            if enemies:
                t = self.rng.choice(enemies)
                act = Action(act.kind, act.card_uid, act.skill_name, (t.tid,), act.args, act.label,
                             use_energy=getattr(act, "use_energy", 0))
        return act


class WeakAI(BaseAgent):
    """弱（新手）：只会按键式普攻——每回合 80% 概率直接发呆结束，剩下 20% 也只会普攻一张；
    不碰战绩、不放终结技、不投奇异能量。"""
    name = "weak"
    ui_mode = "random"

    def __init__(self, seed: int | None = None, skip: float = 0.84):
        super().__init__(seed)
        self.skip = skip

    def choose(self, game, team, actions, acted):
        if acted > 0:
            return None
        if self.rng.random() < self.skip:
            return None
        basics = [a for a in actions if a.kind == "basic"]
        if basics:
            return self.rng.choice(basics)
        return None


class GreedyAI(BaseAgent):
    """贪心（普通玩家）：每回合 50% 概率直接过；出牌时把能用的牌全打出去，
    每一步只看静态分（大 > 战绩 > 普攻，集火手牌最少的敌人），不模拟、不投奇异能量。"""
    name = "greedy"
    ui_mode = "smart"

    def __init__(self, seed: int | None = None, top_k: int = 14, depth2_k: int = 0, skip: float = 0.52):
        super().__init__(seed)
        self.top_k = top_k          # 兼容旧签名
        self.depth2_k = depth2_k
        self.skip = skip

    def choose(self, game, team, actions, acted):
        if acted == 0 and self.rng.random() < self.skip:
            return None
        pool = [a for a in actions if not getattr(a, "use_energy", 0)]
        if not pool:
            pool = actions
        best = max(pool, key=lambda a: static_score(game, team, a))
        return best


class StrongAI:
    """强（大师级）：本回合 beam search + 真实模拟对手整个回合（见 ai/master.py 的 MasterAI）。"""
    def __new__(cls, seed: int | None = None, **kw):
        from .master import MasterAI
        kw.setdefault("opp_model", "strong")
        kw.setdefault("blind", True)      # 公平陪练：不偷看对手手牌/牌堆/真实骰子
        for k, v in (("width", 32), ("beam", 8), ("depth", 5), ("rescore", 12)):
            kw.setdefault(k, v)
        ag = MasterAI(seed=seed, **kw)
        ag.name = "strong"
        return ag


AGENTS = {
    "random": RandomAI,
    "weak": WeakAI,
    "greedy": GreedyAI,
    "strong": StrongAI,
}


def make_agent(name: str, seed: int | None = None) -> BaseAgent:
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name!r}; choose from {list(AGENTS)}")
    return AGENTS[name](seed=seed)

if _FC_B is not None and hasattr(_FC_B, "greedy_pick"):
    _greedy_pick_c = _FC_B.greedy_pick
    _greedy_choose_py = GreedyAI.choose

    def _greedy_choose(self, game, team, actions, acted, _f=_greedy_pick_c):
        return _f(game, team, actions, acted, self.rng, self.skip)

    GreedyAI.choose = _greedy_choose
