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
    """完全混乱：均匀随机挑动作，经常提前结束回合。"""
    name = "random"
    ui_mode = "random"

    def choose(self, game, team, actions, acted):
        if acted > 0 and self.rng.random() < 0.28:
            return None
        if self.rng.random() < 0.06:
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
    """弱：会打完全部普攻，偶尔用一次战绩/终结技；目标随机，不做规划。"""
    name = "weak"
    ui_mode = "random"

    def choose(self, game, team, actions, acted):
        r = self.rng.random()
        ults = [a for a in actions if a.kind == "ult"]
        skills = [a for a in actions if a.kind == "skill"]
        basics = [a for a in actions if a.kind == "basic"]
        if ults and r < 0.18:
            return self.rng.choice(ults)
        if skills and r < 0.22 and acted < 2:
            return self.rng.choice(skills)
        if basics:
            return self.rng.choice(basics)
        if skills and self.rng.random() < 0.5:
            return self.rng.choice(skills)
        if ults:
            return self.rng.choice(ults)
        return None


class GreedyAI(BaseAgent):
    """贪心：1 步前瞻（克隆局面模拟每个候选动作，选评估值最高的），可配置预算。"""
    name = "greedy"
    ui_mode = "smart"

    def __init__(self, seed: int | None = None, top_k: int = 14, depth2_k: int = 0):
        super().__init__(seed)
        self.top_k = top_k
        self.depth2_k = depth2_k

    def _clone_apply(self, game: Game, team, act: Action):
        ng = clone_game(game)
        nt = ng.team_by_tid(team.tid)
        ok = execute_action(ng, nt, act)
        return ng, nt, ok

    def choose(self, game, team, actions, acted):
        tid = team.tid
        base_val = evaluate(game, tid)
        cands = prune(game, team, actions, self.top_k)
        best = None
        best_val = base_val + 1e-6
        scored = []
        for act in cands:
            ng, nt, ok = self._clone_apply(game, team, act)
            if not ok:
                continue
            v = evaluate(ng, tid)
            if v > best_val:
                best_val, best = v, act
            if self.depth2_k:
                scored.append((v, act, ng))
        if self.depth2_k and scored:
            scored.sort(key=lambda x: -x[0])
            overall_best_val = base_val + 1e-6
            overall_best = None
            for v1, act, ng in scored[: min(4, len(scored))]:
                if not ng.team_by_tid(tid).alive:
                    continue
                nxt = enumerate_actions(ng, ng.team_by_tid(tid))
                if not nxt:
                    if v1 > overall_best_val:
                        overall_best_val, overall_best = v1, act
                    continue
                best2 = v1
                for a2 in prune(ng, ng.team_by_tid(tid), nxt, self.depth2_k):
                    ng2 = clone_game(ng)
                    nt2 = ng2.team_by_tid(tid)
                    if not execute_action(ng2, nt2, a2):
                        continue
                    v2 = evaluate(ng2, tid)
                    if v2 > best2:
                        best2 = v2
                if best2 > overall_best_val:
                    overall_best_val, overall_best = best2, act
            if overall_best is not None:
                best = overall_best
        return best


class StrongAI(GreedyAI):
    """强：2 步前瞻 + 更宽候选 + 击杀优先（评估里已含击杀大分）。"""
    name = "strong"

    def __init__(self, seed: int | None = None):
        super().__init__(seed, top_k=18, depth2_k=6)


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