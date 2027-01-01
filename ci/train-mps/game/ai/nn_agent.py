"""神经网络 AI：用 ActionScorer（v1）/ ActionScorerV2（v2）给每个候选动作（含 STOP）打分，取最高分。"""
from __future__ import annotations

import numpy as np
import torch

from engine.engine import Game

from .baselines import BaseAgent
from .env import Action
from .features import FeatureSpec, collate_actions
from .model import ActionScorer, ActionScorerV2


class NNAgent(BaseAgent):
    name = "nn"
    ui_mode = "smart"

    def __init__(self, model: ActionScorer | ActionScorerV2, spec: FeatureSpec, seed: int | None = None):
        super().__init__(seed)
        self.model = model
        self.model.eval()
        self.spec = spec
        self.is_v2 = getattr(model, "arch", 1) == 2

    def _state_emb(self, game: Game, team):
        if self.is_v2:
            f = self.spec.encode_full(game, team.tid)
            with torch.no_grad():
                return self.model.encode_state(
                    torch.from_numpy(f["state"]).unsqueeze(0),
                    torch.from_numpy(f["hand_ids"]).long().unsqueeze(0),
                    torch.from_numpy(f["hand_feats"]).unsqueeze(0))[0]
        return torch.from_numpy(self.spec.encode_state(game, team.tid))

    def act_batch(self, game: Game, team, actions: list[Action]):
        """返回 (scores np, acts list, a, c)。"""
        a, c, acts = collate_actions(self.spec, game, team, actions)
        emb = self._state_emb(game, team)
        with torch.no_grad():
            scores = self.model.score_candidates(
                emb, torch.from_numpy(a), torch.from_numpy(c)).numpy()
        return scores, acts, a, c

    def choose(self, game: Game, team, actions: list[Action], acted: int) -> Action | None:
        scores, acts, _, _ = self.act_batch(game, team, actions)
        idx = int(np.argmax(scores))
        return acts[idx]