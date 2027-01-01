"""强档 AI（OracleAI）——「情报」+「推理」两段合一。

设计（对应用户的方案）：
  ① 情报模块（种子 + 历史记录 → 全知snapshot）：
     整局牌局由 seed 决定随机流，`engine.Game(seed=...)` 起手摸牌 / 牌堆顺序 / 赌命判定都可由 seed 复现；
     在对局中给一个动作历史，用同一个 seed 重放即可还原每家手牌与牌堆顺序。
     `replay_state(seed, ...)` 给出种子快照；`omniscient_view(game)` 给出当前局面的全知视角
     （所有队伍手牌、牌堆顺序、rng 状态）。
  ② 推理模块（拿到全知手牌后做决策）：
     以 1 号弱模型（ActionScorerV2 ckpt，nc 10M 参数）作为价值网络，叠加在 MasterAI 的
     「本回合 beam search + 真实模拟对手整回合」搜索上；因为 clone_game 会连同 rng 状态与
     隐藏信息一起复制，搜索里对每个分支都能看到真实随机结果（赌命/抽牌），即「全知推演」。
  两段合并 => OracleAI。
"""
from __future__ import annotations

import random
from typing import Any

from .poverty_ai import PovertyAI


# ----------------------------------------------------------------------
# ① 情报模块：从种子 + 历史还原全知状态
# ----------------------------------------------------------------------
def seed_snapshot(seed: int, variant: str = "poverty"):
    """只给一个种子 → 复现这局的 Assets / 牌堆顺序 / 各家起手手牌（纯引擎复现）。"""
    from engine.assets import get_assets
    from engine.engine import Game

    g = Game(assets=get_assets(), seed=seed, variant=variant)
    return omniscient_view(g)


def omniscient_view(game) -> dict[str, Any]:
    """当前局面的全知视角：各家手牌（含对手）、牌堆顶到底的顺序、rng 状态。"""
    return {
        "hands": {t.tid: [c.name for c in t.hand] for t in game.teams},
        "deck": [c.name for c in getattr(game, "deck", [])],
        "discard": [c.name for c in getattr(game, "discard_pile", [])],
        "rng_state": game.rng.getstate()[1][:3] if hasattr(game, "rng") else None,
    }


def replay_state(seed: int, actions: list[dict], variant: str = "poverty"):
    """种子 + 动作历史 → 重放并返回最终局面的全知视角（顺序执行动作）。"""
    from engine.assets import get_assets
    from engine.engine import Game
    from .env import execute_action

    g = Game(assets=get_assets(), seed=seed, variant=variant)
    # 历史重放：每条记录 {"tid": int, "action": Action}
    for rec in actions:
        team = g.team_by_tid(rec["tid"])
        if team is None or not team.alive:
            continue
        execute_action(g, team, rec["action"])
    return omniscient_view(g)


# ----------------------------------------------------------------------
# ② 推理模块 + 合并
# ----------------------------------------------------------------------
class OracleAI(PovertyAI):
    """全知情 + 搜索 + 1 号神经网络价值：强档 AI。

    - model_path：1 号模型 ckpt（弱档模型，被合并进来当价值网络）
    - 搜索比 MasterAI 更宽更深，且对手回合用 strong 模型模拟（全知推演）
    """

    name = "oracle"

    def __init__(self, seed: int | None = None, model_path: str | None = None,
                 nn_w: float = 1.0, nn_scale: float = 40.0, **kw):
        kw.setdefault("width", 32)
        kw.setdefault("beam", 8)
        kw.setdefault("depth", 4)
        kw.setdefault("rescore", 12)
        kw.setdefault("opp_k", 20)
        kw.setdefault("opp_turns", 2)
        kw.setdefault("opp_model", "strong")
        kw.setdefault("energy_sweep", True)
        kw.setdefault("sweep_top", 10)
        super().__init__(seed=seed, model_path=model_path, nn_w=nn_w, nn_scale=nn_scale, **kw)
        self.name = "oracle"

    # 全知检查：对手手牌/牌堆顺序在行动时可见（仅用于调试/演示，决策搜索本来就 clone 了整个局面）
    def known_hidden(self, game):
        return omniscient_view(game)
