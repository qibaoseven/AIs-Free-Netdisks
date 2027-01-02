"""纯引擎加速比基准：脚本化“玩家”直接调用 Game/Team/Card API 出牌，不使用 AI 搜索/评估。

用法：
  python3 bench_pure_engine.py --suite all --games 100
  python3 bench_pure_engine.py --suite skill --games 100 --mode both
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _make_ctrl(policy: str, tid_policy: str = "all"):
    """脚本化玩家：只调用引擎自身 API（ult_ready/skill_options/recast_options/basic_option/do_*），不碰 ai.*。"""
    def ctrl(game, team):
        if not team.alive or game.game_over:
            return
        # 每个队伍可以按策略表决定本回合打法
        if tid_policy == "even_odd":
            pol = "skill" if (team.tid % 2 == 0) else "basic"
        elif tid_policy == "alternate":
            pol = "skill" if (team.turn_index % 2 == 0) else "basic"
        else:
            pol = policy
        guard = 0
        while guard < 40 and team.alive and not game.game_over:
            guard += 1
            hand = team.hand
            if not hand:
                break
            start = (team.turn_index * 7 + team.tid * 5 + guard * 3) % len(hand)
            order = [hand[(start + i) % len(hand)] for i in range(len(hand))]
            acted = False
            if pol != "basic":
                # 终结技优先
                for c in order:
                    if game.ult_ready(team, c):
                        if game.do_ult(team, c):
                            acted = True
                            break
                if acted:
                    continue
                # 刻律德菈重放战绩
                ro = game.recast_options(team)
                if ro:
                    c, sname, _sd = ro[0]
                    if game.do_skill(team, c, sname, recast=True):
                        continue
                # 战绩（含强化战绩）
                for c in order:
                    opts = game.skill_options(team, c)
                    if opts:
                        sname, _sd = opts[0]
                        if game.do_skill(team, c, sname):
                            acted = True
                            break
                if acted:
                    continue
            # 普攻
            for c in order:
                if game.basic_option(team, c) is not None:
                    if game.do_basic(team, c):
                        acted = True
                        break
            if not acted:
                break
    return ctrl


def _make_game(seed: int, variant: str, teams: int, controllers: list):
    from engine.assets import get_assets
    from engine.engine import Game
    from engine.ui import SilentUI

    rng = random.Random(seed)
    ui = SilentUI(rng)
    g = Game(assets=get_assets(), ui=ui, rng=rng, enemy_count=teams - 1,
             human_tids=[], variant=variant)
    for i, c in enumerate(controllers):
        g.teams[i].name = f"P{i + 1}"
        g.teams[i].is_player = False
        g.controllers[g.teams[i].tid] = c
    return g


def _digest(games):
    """完整状态摘要，用来校验两种模式输出一致。"""
    parts = []
    for g in games:
        row = [g.uid_counter, [(c.uid, c.key) for c in g.deck],
               [(c.uid, c.key) for c in g.discard_pile],
               g.winner.tid if g.winner else -1, g.game_over, g.turn_serial,
               g.rng.getstate(), repr(g.duel)]
        for t in g.teams:
            row.append([t.tid, t.alive, len(t.hand), len(t.shields), len(t.effects),
                        t.av, t.sp, t.turn_index, t.turn_damage, t.turn_basics,
                        t.turn_skills, t.extra_turns, t.alive])
            row.append([(c.uid, c.key, round(float(c.energy), 6), c.basic_used,
                         c.skill_used, c.extra_basic, c.action_count)
                        for c in t.hand])
            row.append([(e.key, e.data, e.duration) for e in t.effects])
            row.append([(s.amount, s.turns_left) for s in t.shields])
        parts.append(row)
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def run_suite(mode: str, suite: str, games: int):
    # 必须在导入 engine 之前决定是否禁用 C
    if mode == "py":
        import fastbuild
        fastbuild._TRIED = True
        fastbuild._CACHE = None

    import engine.engine as em
    is_c = hasattr(em, "_play_py")
    if mode == "fast" and not is_c:
        raise RuntimeError("C 扩展未激活")
    if mode == "py" and is_c:
        raise RuntimeError("纯 Python 模式下 C 仍然生效")

    # 预热：加载资源、首次调用缓存，不计时
    from engine.assets import get_assets
    get_assets()
    if suite == "init":
        _warm = _make_game(99999, "standard", 4, [])
        del _warm
        t0 = time.perf_counter()
        gs = []
        for s in range(games):
            gs.append(_make_game(1000 + s, "standard", 4, []))
        dt = time.perf_counter() - t0
        h = _digest(gs)
        return {"mode": mode, "suite": suite, "n": games, "sec": round(dt, 4),
                "us": round(dt / games * 1e6, 1), "hash": h}

    if suite == "basic":
        variant, teams, num = "standard", 4, 150
        mk = lambda s: [_make_ctrl("basic") for _ in range(4)]
    elif suite == "skill":
        variant, teams, num = "standard", 4, 100
        mk = lambda s: [_make_ctrl("skill") for _ in range(4)]
    elif suite == "mix":
        variant, teams, num = "standard", 4, 100
        mk = lambda s: [_make_ctrl("mix", "alternate") for _ in range(4)]
    elif suite == "skill6":
        variant, teams, num = "standard", 6, 80
        mk = lambda s: [_make_ctrl("skill", "even_odd") for _ in range(6)]
    elif suite == "poverty":
        variant, teams, num = "poverty", 4, 100
        mk = lambda s: [_make_ctrl("skill", "alternate") for _ in range(4)]
    else:
        raise ValueError(suite)

    # 预热一局（不计时）
    gw = _make_game(99999, variant, teams, mk(99999))
    gw.play(max_turns=num)
    del gw
    t0 = time.perf_counter()
    gs = []
    for s in range(games):
        # 用独立、固定的外部种子；脚本玩家的手牌旋转只依赖回合/队伍/guard，不依赖 Python hash。
        cs = mk(s)
        g = _make_game(2000 + s, variant, teams, cs)
        g.play(max_turns=num)
        gs.append(g)
    dt = time.perf_counter() - t0
    return {"mode": mode, "suite": suite, "n": games, "sec": round(dt, 4),
            "ms": round(dt / games * 1000, 2), "hash": _digest(gs)}


SUITE_TITLES = {
    "init": "Game 初始化（建牌堆/起手/护盾）",
    "basic": "脚本玩家·只普攻（4人·标准）",
    "skill": "脚本玩家·终结技+战绩+普攻（4人·标准）",
    "mix": "脚本玩家·每回合切换普攻/技能（4人·标准）",
    "skill6": "脚本玩家·6人混战（终结技+战绩+普攻）",
    "poverty": "脚本玩家·赌命模式（4人·交替普攻/技能）",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fast", "py", "both"], default="both")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--games", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    suites = ["basic", "skill", "mix", "skill6", "poverty"] if args.suite == "all" else [args.suite]
    if args.mode in ("fast", "py"):
        res = run_suite(args.mode, args.suite, args.games or 50)
        print(json.dumps(res, ensure_ascii=False))
        return

    for suite in suites:
        n = args.games or {"init": 300, "basic": 150, "skill": 100, "mix": 100,
                           "skill6": 80, "poverty": 100}.get(suite, 100)
        rows = {}
        for mode in ("fast", "py"):
            out = subprocess.check_output(
                [sys.executable, os.path.abspath(__file__), "--mode", mode,
                 "--suite", suite, "--games", str(n), "--json"],
                text=True, cwd=os.path.dirname(HERE))
            rows[mode] = json.loads(out.strip().splitlines()[-1])
        f, p = rows["fast"], rows["py"]
        if f["hash"] != p["hash"]:
            raise SystemExit(f"对拍失败 {suite}: fast={f['hash']} py={p['hash']}")
        ratio = p["sec"] / f["sec"]
        unit = "us/局" if "us" in f else "ms/局"
        fv = f.get("us", f.get("ms"))
        pv = p.get("us", p.get("ms"))
        print(f"{SUITE_TITLES.get(suite, suite)}  n={n}")
        print(f"  O3 C: {f['sec']:.3f}s  ({fv:.1f} {unit}) | 纯 Python: {p['sec']:.3f}s ({pv:.1f} {unit}) | 加速 {ratio:.2f}×  hash {f['hash']} ✓")


if __name__ == "__main__":
    main()
