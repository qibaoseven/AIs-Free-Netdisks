#!/usr/bin/env python3
"""强陪练（strong 基准）之间的对局统计：不同人数局的结束速度分布。

对局设置（贫穷变体 poverty，全部座位都是 strong 基准）：
  2 人局 × 500、3 人局 × 250、4 人局 × 200、6 人局 × 100、10 人局 × 100

统计每一档人数：
  - 一回合全秒：某一队在自己的一次行动（回合）里把其他所有队伍全部打死、直接结束比赛
  - 第 1 轮结束 / 第 2 轮结束 / 第 3 轮结束 … 的局数分布
    （轮次 = 一局结束时各队 turn_index 的最大值：轮=所有人都行动过一遍）
  - 平均/中位/最大 轮次、平均总行动数、用时等
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAME_DIR = HERE / "game"
sys.path.insert(0, str(GAME_DIR))

DEFAULT_GAMES = "2:500,3:250,4:200,6:100,10:100"


def play_one(args):
    """返回 dict：{players, rounds, turns, wipe_one_turn, winner_tid, seconds, ok}"""
    players, seed = args
    from engine.assets import get_assets
    from engine.engine import Game
    from engine.ui import SilentUI
    from ai.baselines import make_agent

    t0 = time.time()
    rng = random.Random(seed)
    ui = SilentUI(rng)
    max_turns = max(3000, 400 * players)
    try:
        g = Game(assets=get_assets(), ui=ui, rng=rng, enemy_count=players - 1,
                 human_tids=[], variant="poverty")
        for i in range(players):
            ag = make_agent("strong", seed * 5 + i + 1)
            tid = g.teams[i].tid
            g.controllers[tid] = ag
        turns = 0
        wipe_one_turn = False
        while not g.game_over and turns < max_turns:
            team, is_extra = g._next_actor()
            if not team.alive:
                continue
            alive_before = sum(1 for t in g.teams if t.alive)
            turns += 1
            g.take_turn(team, is_extra=is_extra)
            alive_after = sum(1 for t in g.teams if t.alive)
            if (not is_extra and g.game_over and alive_before > 1 and alive_after == 1
                    and g.winner is not None and g.winner.tid == team.tid):
                wipe_one_turn = True
        rounds = max((t.turn_index for t in g.teams), default=0)
        return {"players": players, "rounds": rounds, "turns": turns,
                "wipe_one_turn": bool(wipe_one_turn),
                "winner_tid": None if g.winner is None else g.winner.tid,
                "timeout": not g.game_over, "seconds": round(time.time() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"players": players, "error": repr(e), "seconds": round(time.time() - t0, 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=DEFAULT_GAMES, help='"2:500,3:250,4:200,6:100,10:100"')
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=300000)
    ap.add_argument("--out", default="sparring-out")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for tok in args.games.split(","):
        p, n = tok.split(":")
        plan.append((int(p), int(n)))

    tasks = []
    for players, n in plan:
        for i in range(n):
            tasks.append((players, args.seed_base + players * 100000 + i))
    print(f"总对局 {len(tasks)}：{plan}  workers={args.workers}", flush=True)

    results = {p: [] for p, _ in plan}
    errors = 0
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(play_one, tasks, chunksize=1):
            results[r["players"]].append(r)
            if "error" in r:
                errors += 1
            done += 1
            if done % 25 == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} 局  {done/el:.2f} 局/s  已用 {el:.0f}s", flush=True)

    lines = [f"强陪练（strong 基准）对局统计 · 贫穷变体 poverty · 全部座位 strong · 用时 {time.time()-t0:.0f}s"]
    summary = {}
    for players, n in plan:
        rs = [r for r in results[players] if "error" not in r]
        errs = [r for r in results[players] if "error" in r]
        total = len(rs)
        rounds_list = [r["rounds"] for r in rs]
        turns_list = [r["turns"] for r in rs]
        wipes = sum(1 for r in rs if r["wipe_one_turn"])
        timeouts = sum(1 for r in rs if r["timeout"])
        hist: dict[int, int] = {}
        for rd in rounds_list:
            hist[rd] = hist.get(rd, 0) + 1
        lines.append("")
        lines.append(f"===== {players} 人局：{total} 局（错误 {len(errs)}，超时平局 {timeouts}） =====")
        lines.append(f"  一回合全秒（某队单次行动清场）: {wipes} 局 ({wipes/total*100:.2f}%)" if total else "  无有效对局")
        if total:
            lines.append(f"  轮次: 平均 {statistics.mean(rounds_list):.2f}  中位 {statistics.median(rounds_list)}  "
                         f"最大 {max(rounds_list)} | 总行动数: 平均 {statistics.mean(turns_list):.1f}  "
                         f"中位 {statistics.median(turns_list)}  最大 {max(turns_list)}")
            lines.append("  按轮次结束分布（第 N 轮结束：局数 / 占比）：")
            cum = 0
            for rd in sorted(hist):
                cum += hist[rd]
                lines.append(f"    第 {rd:2d} 轮: {hist[rd]:4d} 局  {hist[rd]/total*100:5.1f}%   累计 {cum/total*100:5.1f}%")
            # 集中展示前几轮之一回合全秒的分轮统计
            lines.append(f"  一回合全秒所在轮次: " + ", ".join(
                f"第{rd}轮×{sum(1 for r in rs if r['wipe_one_turn'] and r['rounds'] == rd)}"
                for rd in sorted({r['rounds'] for r in rs if r['wipe_one_turn']})) or "  无")
        summary[str(players)] = {
            "games": total, "errors": len(errs), "timeouts": timeouts,
            "wipe_one_turn": wipes, "wipe_rate": round(wipes / total * 100, 2) if total else 0,
            "rounds_mean": round(statistics.mean(rounds_list), 2) if total else None,
            "rounds_median": statistics.median(rounds_list) if total else None,
            "rounds_max": max(rounds_list) if total else None,
            "rounds_hist": {str(k): v for k, v in sorted(hist.items())},
            "turns_mean": round(statistics.mean(turns_list), 1) if total else None,
            "avg_seconds": round(statistics.mean([r["seconds"] for r in rs]), 2) if total else None,
        }

    raw = [r for p, _ in plan for r in results[p] if "error" not in r]
    text = "\n".join(lines)
    (out / "sparring-report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "sparring-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "sparring-raw.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
