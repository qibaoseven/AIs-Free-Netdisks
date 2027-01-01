"""RolloutAI —— 用「一整局确定性推演」当评估函数的 AI。

引擎的 rng 状态在 clone_game 里被完整拷贝 → 给定双方策略，从当前局面打到终局是**确定的**。
所以对每个候选动作 a：clone → 执行 a → 用策略（我=贪婪 1 步，对手=StrongAI 式 2 步）推演到终局，
得到确定性的胜/负（+1/−1），选胜率最高的动作；平手时用 evaluate 破平。
"""
from __future__ import annotations

from .baselines import BaseAgent, prune
from .env import Action, clone_game, enumerate_actions, evaluate, execute_action
from .master import WIN, _strong_play, _greedy_play


class RolloutAI(BaseAgent):
    name = "rollout"
    ui_mode = "smart"

    def __init__(self, seed: int | None = None, k: int = 18, rollout_my_k: int = 10,
                 rollout_top: int = 6, max_turns: int = 200, opp_model: str = "strong",
                 opp_k: int = 18, my_model: str = "greedy"):
        super().__init__(seed)
        self.k = k
        self.rollout_my_k = rollout_my_k
        self.rollout_top = rollout_top
        self.max_turns = max_turns
        self.opp_model = opp_model
        self.opp_k = opp_k
        self.my_model = my_model

    @staticmethod
    def _terminal(g, tid):
        if g.game_over:
            return 1.0 if (g.winner is not None and g.winner.tid == tid) else -1.0
        me = g.team_by_tid(tid)
        if me is None or not me.alive:
            return -1.0
        if not any(t.alive for t in g.teams if t.tid != tid):
            return 1.0
        return None

    def _rollout(self, g, tid: int) -> float:
        """从「我的回合中」的某个状态 g 推演到终局：我=贪婪 1 步，对手=StrongAI 式 2 步。返回 +1/-1。"""
        ng = clone_game(g)
        me = ng.team_by_tid(tid)
        if me is None or not me.alive:
            return -1.0
        # 先把我的回合打完（推演里我的策略：greedy 1 步 / strong 2 步）
        if self.my_model == "strong":
            _strong_play(ng, me, k=self.rollout_my_k)
        else:
            _greedy_play(ng, me, k=self.rollout_my_k)
        if ng.game_over:
            return 1.0 if (ng.winner is not None and ng.winner.tid == tid) else -1.0
        if not me.alive:
            return -1.0
        ng.end_turn(me, is_extra=False)
        if ng.game_over:
            return 1.0 if (ng.winner is not None and ng.winner.tid == tid) else -1.0

        def ctl(game, team):
            if team.tid == tid:
                if self.my_model == "strong":
                    _strong_play(game, team, k=self.rollout_my_k)
                else:
                    _greedy_play(game, team, k=self.rollout_my_k)
            elif self.opp_model == "strong":
                _strong_play(game, team, k=self.opp_k)
            else:
                _greedy_play(game, team, k=self.opp_k)

        ng.controllers = {t.tid: ctl for t in ng.teams}
        turns = 0
        while not ng.game_over and turns < self.max_turns:
            team, is_extra = ng._next_actor()
            if not team.alive:
                continue
            turns += 1
            ng.take_turn(team, is_extra=is_extra)
        if ng.game_over and ng.winner is not None:
            return 1.0 if ng.winner.tid == tid else -1.0
        return evaluate(ng, tid) / 100.0

    def choose(self, game, team, actions: list[Action], acted: int) -> Action | None:
        tid = team.tid
        if self._terminal(game, tid) is not None:
            return None
        cands = prune(game, team, actions, self.k)
        scored = []
        for a in cands:
            ng = clone_game(game)
            nt = ng.team_by_tid(tid)
            if not execute_action(ng, nt, a):
                continue
            t = self._terminal(ng, tid)
            if t is not None:
                if t > 0:
                    return a
                continue
            scored.append((evaluate(ng, tid), a, ng))
        if not scored:
            return None
        scored.sort(key=lambda x: -x[0])
        base_val = evaluate(game, tid)
        best_key = None
        best = None
        for v, a, ng in scored[: self.rollout_top]:
            r = self._rollout(ng, tid)
            key = (r, v)
            if best_key is None or key > best_key:
                best_key, best = key, a
        r_stop = self._rollout(game, tid)
        if best_key is not None and (r_stop, base_val) > best_key:
            return None
        return best
