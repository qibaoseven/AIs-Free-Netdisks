"""MasterAI —— 比 strong 更深、且会「把对手整个回合模拟一遍」的搜索型 AI。

strong（2 步前瞻）的短板：
  1. 只算自己本回合的连续出招，从不模拟「我停手之后对手能怎么打我」→ 经常把手牌打到 1-2 张就把自己送死；
  2. 深度浅（1 步 18 候选 + 4×6 二步），看不到「先垫乘区/先攒能量、再放大招」的组合；
  3. 最终打分 = evaluate(我)，是单方视角，不扣对手的下一手收益。

MasterAI 的做法：
  1. 本回合内 beam search（最多 depth 次出招 + 随时 STOP），叶子快速分 = evaluate(我)；
  2. 对 top 候选叶子，用**真实引擎流程**模拟对手的整个回合：
     clone → end_turn(我) → _next_actor() → take_turn(对手, 控制器=贪心策略) → 回到我；
     若对手在这一回合里把我打死 → −∞；否则取 evaluate(我)。
     这样「我停手后对手能不能点球 / 对手会不会先铺增伤再爆」都会被算进去；
  3. 选「对手模拟后价值最高」的序列的第一步。

只用纯搜索 + evaluate，确定性（不使用 rng），可复现。
"""
from __future__ import annotations

import random

from .baselines import BaseAgent, prune
from dataclasses import replace

from .env import (Action, clone_game, energy_options, enumerate_actions, evaluate,
                  execute_action)

WIN = 1e6


def _greedy_play(game, team, k: int = 16, max_actions: int = 10):
    """在被模拟的回合里，替某个座位按「1 步贪婪 + evaluate」把整回合打完。"""
    acted = 0
    while team.alive and not game.game_over and acted < max_actions:
        acts = enumerate_actions(game, team)
        if not acts:
            break
        base = evaluate(game, team.tid)
        best = None
        best_v = base + 1e-9
        for a in prune(game, team, acts, k):
            ng = clone_game(game)
            nt = ng.team_by_tid(team.tid)
            if not execute_action(ng, nt, a):
                continue
            v = evaluate(ng, team.tid)
            if v > best_v:
                best_v, best = v, a
        if best is None:
            break
        if not execute_action(game, team, best):
            break
        acted += 1


def _strong_play(game, team, k: int = 18, k2: int = 6, top: int = 4, max_actions: int = 10):
    """在被模拟的回合里，替某个座位按 StrongAI 的「2 步前瞻」把整回合打完（对手模型）。"""
    acted = 0
    tid = team.tid
    while team.alive and not game.game_over and acted < max_actions:
        acts = enumerate_actions(game, team)
        if not acts:
            break
        base_val = evaluate(game, tid)
        scored = []
        best = None
        best_val = base_val + 1e-6
        for a in prune(game, team, acts, k):
            ng = clone_game(game)
            nt = ng.team_by_tid(tid)
            if not execute_action(ng, nt, a):
                continue
            v = evaluate(ng, tid)
            if v > best_val:
                best_val, best = v, a
            scored.append((v, a, ng))
        if k2 and scored:
            scored.sort(key=lambda x: -x[0])
            overall_val = base_val + 1e-6
            overall_best = None
            for v1, a, ng in scored[:top]:
                if not ng.team_by_tid(tid).alive:
                    continue
                nxt = enumerate_actions(ng, ng.team_by_tid(tid))
                if not nxt:
                    if v1 > overall_val:
                        overall_val, overall_best = v1, a
                    continue
                best2 = v1
                for a2 in prune(ng, ng.team_by_tid(tid), nxt, k2):
                    ng2 = clone_game(ng)
                    nt2 = ng2.team_by_tid(tid)
                    if not execute_action(ng2, nt2, a2):
                        continue
                    v2 = evaluate(ng2, tid)
                    if v2 > best2:
                        best2 = v2
                if best2 > overall_val:
                    overall_val, overall_best = best2, a
            if overall_best is not None:
                best = overall_best
        if best is None:
            break
        if not execute_action(game, team, best):
            break
        acted += 1


class MasterAI(BaseAgent):
    name = "master"
    ui_mode = "smart"

    def __init__(self, seed: int | None = None, width: int = 24, beam: int = 6, depth: int = 4,
                 rescore: int = 8, opp_k: int = 16, opp_turns: int = 2,
                 threat_k: int = 10, threat_w: float = 0.7, reply_mode: str = "turn",
                 opp_model: str = "greedy", energy_sweep: bool = True, sweep_top: int = 8,
                 blind: bool = False, blind_samples: int = 2):
        super().__init__(seed)
        self.width = width            # 每层候选动作数（静态剪枝后）
        self.beam = beam              # 每层保留推进的序列数
        self.depth = depth            # 本回合最多连续计划几次出招
        self.rescore = rescore        # 用「对手回合模拟」重打分的候选数
        self.opp_k = opp_k            # 模拟对手回合时的候选数
        self.opp_turns = opp_turns    # 最多模拟对手几个回合（对手有额外回合时会连动）
        self.threat_k = threat_k
        self.threat_w = threat_w
        self.reply_mode = reply_mode  # "turn" = 真实模拟对手回合；"threat" = 只算对手 1 步
        self.opp_model = opp_model    # 对手回合模型："greedy"（1 步）/ "strong"（2 步）
        self.energy_sweep = energy_sweep  # 根节点对 top 动作枚举全部奇异能量投入量（知命+赌命）
        self.sweep_top = sweep_top
        # blind=True：公平模式（强陪练用）——不偷看隐藏信息：
        #   · 不读对手手牌内容（只知道张数），不读真实牌堆顺序，不读真实 rng 状态；
        #   · 每次克隆搜索时，把「未知池 = 所有对手手牌 + 牌堆」按公开张数重新洗牌采样，
        #     再在这个采样世界上做搜索与对手回合模拟。公开信息（自己手牌、弃牌堆、场上效果/护盾/行动值）照常用。
        self.blind = blind
        self.blind_samples = blind_samples
        self._blind_ctr = 0

    # ------------------------------------------------------------------
    def _blind_clone(self, st, tid: int):
        """公平模式的克隆：保留公开信息，把隐藏信息（对手手牌 + 牌堆）按公开张数重新随机采样。"""
        ng = clone_game(st)
        me = ng.team_by_tid(tid)
        hidden = list(ng.deck)
        counts = []
        for t in ng.teams:
            if t is me:
                continue
            counts.append((t, len(t.hand)))
            hidden.extend(t.hand)
            t.hand = []
        self._blind_ctr += 1
        r = random.Random((int(ng.turn_serial) + 1) * 100003 + self._blind_ctr * 7919
                          + len(me.hand) * 31 + int(ng.av_clock * 16))
        r.shuffle(hidden)
        for t, n in counts:
            t.hand = hidden[:n]
            hidden = hidden[n:]
        ng.deck = hidden
        ng.rng = r          # 模拟里的随机结果也用采样 rng，不蹭真实 rng 的骰子
        return ng

    def _clone(self, st, tid: int):
        return self._blind_clone(st, tid) if self.blind else clone_game(st)

    @staticmethod
    def _terminal(g, tid: int):
        if g.game_over:
            return WIN if (g.winner is not None and g.winner.tid == tid) else -WIN
        me = g.team_by_tid(tid)
        if me is None or not me.alive:
            return -WIN
        if not any(t.alive for t in g.teams if t.tid != tid):
            return WIN
        return None

    # ------------------------------------------------------------------
    # 对手反手威胁（旧版：只算对手 1 步最大收益）
    # ------------------------------------------------------------------
    def _threat(self, g, tid: int, k: int | None = None) -> float:
        k = self.threat_k if k is None else k
        worst = 0.0
        for opp in g.teams:
            if opp.tid == tid or not opp.alive:
                continue
            acts = enumerate_actions(g, opp)
            if not acts:
                continue
            base = evaluate(g, opp.tid)
            for a in prune(g, opp, acts, k):
                ng = self._clone(g, tid)
                nt = ng.team_by_tid(opp.tid)
                if not execute_action(ng, nt, a):
                    continue
                t = self._terminal(ng, tid)
                if t is not None:
                    if t < 0:
                        return WIN
                    continue
                v = evaluate(ng, opp.tid) - base
                if v > worst:
                    worst = v
        return worst

    # ------------------------------------------------------------------
    # 真实模拟：我停手 → 对手整个回合（可能连动）→ 回到我
    # ------------------------------------------------------------------
    def _reply_one(self, ng, tid: int) -> float:
        me = ng.team_by_tid(tid)
        if me is None or not me.alive:
            return -WIN
        ng.end_turn(me, is_extra=False)      # 我的回合结束（超限弃牌 / 效果 tick / 护盾倒计时 / 行动条）
        t = self._terminal(ng, tid)
        if t is not None:
            return t
        for _ in range(max(1, self.opp_turns)):
            nxt, is_extra = ng._next_actor()
            if nxt.tid == tid:
                break                       # 又轮到我 → 结束模拟
            if self.opp_model == "strong":
                ng.controllers = {nxt.tid: lambda gm, tm: _strong_play(gm, tm, k=self.opp_k)}
            else:
                ng.controllers = {nxt.tid: lambda gm, tm: _greedy_play(gm, tm, k=self.opp_k)}
            ng.take_turn(nxt, is_extra=is_extra)
            t = self._terminal(ng, tid)
            if t is not None:
                return t
        return evaluate(ng, tid)

    def _reply_value(self, g, tid: int) -> float:
        if self.blind and self.blind_samples > 1:
            vals = [self._reply_one(self._clone(g, tid), tid) for _ in range(self.blind_samples)]
            return sum(vals) / len(vals)
        return self._reply_one(self._clone(g, tid), tid)

    # ------------------------------------------------------------------
    def _leaf_value(self, g, tid: int) -> float:
        t = self._terminal(g, tid)
        if t is not None:
            return t
        if self.reply_mode == "turn":
            return self._reply_value(g, tid)
        return evaluate(g, tid) - self.threat_w * self._threat(g, tid)

    # ------------------------------------------------------------------
    # 知命 + 赌命：同一个动作，u=0 掷骰没过，但投入足够奇异能量就能把它「买成」命中
    #（clone 里 rng 状态一致 → 能直接看到每个 u 的判定结果）→ 对 top 动作枚举全部 u
    # ------------------------------------------------------------------
    def _energy_sweep(self, g, tid: int, base_acts: list[Action], top: int = 8):
        team = g.team_by_tid(tid)
        scored = []
        for a in base_acts:
            ng = self._clone(g, tid)
            nt = ng.team_by_tid(tid)
            if not execute_action(ng, nt, a):
                continue
            t = self._terminal(ng, tid)
            scored.append((t if t is not None else evaluate(ng, tid), a, ng, t))
        scored.sort(key=lambda x: -x[0])
        out = []
        uopts = energy_options(team)
        for v0, a0, ng0, t0 in scored[:top]:
            if t0 is not None:
                out.append((v0, a0, ng0))
                continue
            best = (v0, a0, ng0)
            for u in uopts:
                if u == a0.use_energy:
                    continue
                a = replace(a0, use_energy=u)
                ng = self._clone(g, tid)
                nt = ng.team_by_tid(tid)
                if not execute_action(ng, nt, a):
                    continue
                t = self._terminal(ng, tid)
                v = t if t is not None else evaluate(ng, tid)
                if v > best[0]:
                    best = (v, a, ng)
            out.append(best)
        return out

    def choose(self, game, team, actions: list[Action], acted: int) -> Action | None:
        tid = team.tid
        if self._terminal(game, tid) is not None:
            return None
        frontier = [(evaluate(game, tid), [], game)]
        finals = [(evaluate(game, tid), [], game)]   # 随时可以停手（STOP）
        terminal_best = None
        for _step in range(self.depth):
            nxt = []
            for _score, seq, st in frontier:
                st_team = st.team_by_tid(tid)
                acts = enumerate_actions(st, st_team)
                if not acts:
                    continue
                cands = prune(st, st_team, acts, self.width)
                if self.energy_sweep and len(seq) == 0:
                    # 根节点：对 top 动作把全部「投入奇异能量」变体都试一遍（含 0）
                    expanded = self._energy_sweep(st, tid, [a for a in cands if a.use_energy == 0] or cands,
                                                  top=self.sweep_top)
                    for v, a, ng in expanded:
                        t = self._terminal(ng, tid)
                        if t is not None:
                            if t > 0 and (terminal_best is None or t > terminal_best[0]):
                                terminal_best = (t, seq + [a], ng)
                            continue
                        nxt.append((v, seq + [a], ng))
                    continue
                for a in cands:
                    ng = self._clone(st, tid)
                    nt = ng.team_by_tid(tid)
                    if not execute_action(ng, nt, a):
                        continue
                    t = self._terminal(ng, tid)
                    if t is not None:
                        if t > 0 and (terminal_best is None or t > terminal_best[0]):
                            terminal_best = (t, seq + [a], ng)
                        continue
                    nxt.append((evaluate(ng, tid), seq + [a], ng))
            if not nxt:
                break
            nxt.sort(key=lambda x: -x[0])
            frontier = nxt[: self.beam]
            finals.extend(frontier)
        if terminal_best is not None:
            return terminal_best[1][0]     # 有能直接赢的序列 → 立即赢
        finals.sort(key=lambda x: -x[0])
        seen = set()
        uniq = []
        for score, seq, st in finals:
            key = tuple((a.kind, a.card_uid, a.skill_name, a.targets, a.args, a.use_energy) for a in seq)
            if key in seen:
                continue
            seen.add(key)
            uniq.append((score, seq, st))
        best_val = None
        best_seq = []
        for score, seq, st in uniq[: self.rescore]:
            v = self._leaf_value(st, tid)
            if best_val is None or v > best_val:
                best_val, best_seq = v, seq
        if not best_seq:
            return None
        return best_seq[0]