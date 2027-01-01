"""对局调度：用给定控制器列表开一局 2–12 人游戏。"""
from __future__ import annotations

import random
from typing import Callable

from engine.assets import get_assets
from engine.engine import Game
from engine.ui import SilentUI


def run_game(controllers: list[Callable], seed: int, max_turns: int = 1500,
             names: list[str] | None = None, variant: str = "standard",
             max_turns_per_player: int | None = None) -> Game:
    rng = random.Random(seed)
    ui = SilentUI(rng)
    if max_turns_per_player:
        max_turns = max(max_turns, max_turns_per_player * max(1, len(controllers)))
    game = Game(assets=get_assets(), ui=ui, rng=rng, enemy_count=len(controllers) - 1,
                human_tids=[], variant=variant)
    for i, c in enumerate(controllers):
        game.teams[i].name = names[i] if names else f"P{i + 1}"
        game.teams[i].is_player = False
        game.controllers[game.teams[i].tid] = c
    game.play(max_turns=max_turns)
    return game
