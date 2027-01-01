"""数据收集：2–6 人混乱对局（strong / greedy / weak / random 混战）+ 自我博弈对局。"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np

from engine.assets import get_assets
from engine.engine import Game
from engine.ui import SilentUI

from .arena import run_game
from .baselines import AGENTS, BaseAgent, make_agent
from .features import FeatureSpec
from .nn_agent import NNAgent

DATA_DIR = Path(__file__).resolve().parent / "data"

# 代理类型权重：强/贪心示范质量高，弱/随机提供负样本
BASELINE_WEIGHTS = {"strong": 3.0, "greedy": 2.0, "weak": 0.6, "random": 0.15}
AGENT_CODE = {"strong": 0, "greedy": 1, "weak": 2, "random": 3, "nn": 4, "self": 5}


def _sample_team_types(rng: random.Random, n_teams: int) -> list[str]:
    names = ["strong", "greedy", "weak", "random"]
    probs = [0.32, 0.30, 0.20, 0.18]
    types = rng.choices(names, weights=probs, k=n_teams)
    if "strong" not in types and "greedy" not in types:
        types[rng.randrange(n_teams)] = rng.choice(["strong", "greedy"])
    return types


def _make_hook(spec: FeatureSpec, tid: int, code: int, weight: float, buf: list, rng: random.Random):
    def hook(game: Game, team, actions, act, acted):
        st = spec.encode_state(game, team.tid)
        hids, hfeats = spec.encode_hand(game, team)
        va, vc = spec.action_vec(game, team, act)
        cand = list(actions) + [None]
        others = [c for c in cand if c is not act] if act is not None else list(actions)
        rng.shuffle(others)
        negs = np.zeros((spec.neg_k, spec.act_dim), dtype=np.float32)
        negc = np.zeros((spec.neg_k,), dtype=np.int64)
        for i, o in enumerate(others[:spec.neg_k]):
            negs[i], negc[i] = spec.action_vec(game, team, o)
        buf.append({
            "state": st.astype(np.float16), "act": va.astype(np.float16), "char": np.int64(vc),
            "hand_ids": hids.astype(np.int16), "hand_feats": hfeats.astype(np.float16),
            "negs": negs.astype(np.float16), "negc": negc,
            "weight": np.float32(weight), "tid": np.int64(tid), "code": np.int64(code),
        })
    return hook


def _finalize(buf: list, game: Game) -> None:
    winner_tid = game.winner.tid if game.winner is not None else -1
    for rec in buf:
        rec["value"] = np.float32(1.0 if rec["tid"] == winner_tid else 0.0)


def _save_chunk(buf: list, out_dir: Path, prefix: str) -> str | None:
    if not buf:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = f"{prefix}_{int(time.time() * 1000)}_{os.getpid()}"
    path = out_dir / f"{ts}.npz"
    keys = list(buf[0].keys())
    arrays = {k: np.stack([r[k] for r in buf]) for k in keys}
    np.savez(path, **arrays)
    return str(path)


def collect_baseline_games(n_games: int, spec: FeatureSpec, seed0: int = 0,
                           out_dir: Path | None = None, teams_range=(2, 6),
                           log_every: int = 0, variant: str = "standard",
                           prefix: str = "bc") -> tuple[list[str], dict]:
    """跑 n_games 局 baseline 混战并记录所有决策。"""
    out_dir = Path(out_dir) if out_dir else (DATA_DIR / "chunks")
    rng = random.Random(seed0)
    paths: list[str] = []
    buf: list = []
    stats = {"decisions": 0, "games": 0, "turns": 0}
    t0 = time.time()
    for gi in range(n_games):
        n_teams = rng.randint(teams_range[0], teams_range[1])
        types = _sample_team_types(rng, n_teams)
        agents: list[BaseAgent] = [make_agent(t, seed=rng.randrange(1 << 30)) for t in types]
        game_buf: list = []
        for i, (ag, tp) in enumerate(zip(agents, types)):
            ag.hook = _make_hook(spec, i, AGENT_CODE[tp], BASELINE_WEIGHTS[tp], game_buf, rng)
        seed = seed0 * 100000 + gi
        game = run_game(agents, seed=seed, variant=variant, max_turns_per_player=200)
        _finalize(game_buf, game)
        buf.extend(game_buf)
        stats["decisions"] += len(game_buf)
        stats["games"] += 1
        if len(buf) >= 4000:
            p = _save_chunk(buf, out_dir, prefix)
            if p:
                paths.append(p)
            buf = []
        if log_every and (gi + 1) % log_every == 0:
            print(f"  [collect bc] {gi + 1}/{n_games} games, {stats['decisions']} decisions, "
                  f"{time.time() - t0:.1f}s", flush=True)
    p = _save_chunk(buf, out_dir, prefix)
    if p:
        paths.append(p)
    stats["seconds"] = round(time.time() - t0, 2)
    return paths, stats


def collect_selfplay_games(model, spec: FeatureSpec, n_games: int, seed0: int = 0,
                           out_dir: Path | None = None, teams_range=(2, 4),
                           opponents=("random", "weak"), include_self: bool = True,
                           eps: float = 0.04, log_every: int = 0) -> tuple[list[str], dict]:
    """当前模型自我博弈 / 与 baseline 对战的数据（按胜负加权，只学获胜路线）。"""
    out_dir = Path(out_dir) if out_dir else (DATA_DIR / "chunks")
    rng = random.Random(seed0)
    paths: list[str] = []
    buf: list = []
    stats = {"decisions": 0, "games": 0, "wins": 0, "drawn": 0}
    t0 = time.time()
    for gi in range(n_games):
        n_teams = rng.randint(teams_range[0], teams_range[1])
        my_seat = rng.randrange(n_teams)
        types: list[str] = []
        for i in range(n_teams):
            if i == my_seat:
                types.append("nn")
            elif include_self and rng.random() < 0.3:
                types.append("nn")
            else:
                types.append(rng.choice(list(opponents)))
        agents: list[BaseAgent] = []
        for i, tp in enumerate(types):
            if tp == "nn":
                agents.append(NNAgent(model, spec, seed=rng.randrange(1 << 30)))
            else:
                agents.append(make_agent(tp, seed=rng.randrange(1 << 30)))
        game_buf: list = []
        for i, (ag, tp) in enumerate(zip(agents, types)):
            if tp == "nn":
                ag.hook = _make_hook(spec, i, AGENT_CODE["nn"], 1.0, game_buf, rng)
        seed = seed0 * 100000 + gi
        game = run_game(agents, seed=seed)
        winner = game.winner.tid if game.winner is not None else -1
        if winner >= 0 and types[winner] == "nn":
            stats["wins"] += 1
        if game.winner is None:
            stats["drawn"] += 1
        # 胜负加权：赢 = 1.0，输 = 0.08（保留少量负样本）
        for rec in game_buf:
            w = 1.0 if rec["tid"] == winner else 0.08
            rec["weight"] = np.float32(w)
        _finalize(game_buf, game)
        buf.extend(game_buf)
        stats["decisions"] += len(game_buf)
        stats["games"] += 1
        if len(buf) >= 3000:
            p = _save_chunk(buf, out_dir, "sp")
            if p:
                paths.append(p)
            buf = []
        if log_every and (gi + 1) % log_every == 0:
            print(f"  [collect selfplay] {gi + 1}/{n_games} games, wins {stats['wins']}/{stats['games']}, "
                  f"{stats['decisions']} decisions, {time.time() - t0:.1f}s", flush=True)
    p = _save_chunk(buf, out_dir, "sp")
    if p:
        paths.append(p)
    stats["seconds"] = round(time.time() - t0, 2)
    return paths, stats