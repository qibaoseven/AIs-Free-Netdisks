#!/usr/bin/env python3
"""评测强档 AI（OracleAI = 情报(种子/历史→全知) + 1号模型价值 + 全知搜索）对四版基准和若干 ckpt 的胜率。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "game"))

from eval_roundrobin import _make, _init_worker  # noqa: E402

_CACHE = {}


def _oracle(spec: str, seed: int):
    """spec = oracle:<ckpt_path>"""
    from ai.registry import make_agent_from_spec
    return make_agent_from_spec(spec, seed=seed)


def _play(task):
    i, oracle_spec, opp_spec, seed, swap = task
    from ai.arena import run_game

    s1 = seed * 3 + 1
    s2 = seed * 3 + 2
    if not swap:
        a = _oracle(oracle_spec, s1)
        b = _make(opp_spec, s2)
        side = 0
    else:
        a = _make(opp_spec, s1)
        b = _oracle(oracle_spec, s2)
        side = 1
    g = run_game([a, b], seed=seed, max_turns=3000, variant="poverty", max_turns_per_player=400)
    if g.winner is None:
        return (i, -1)
    return (i, 0 if getattr(g.winner, "tid", None) == side else 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-ckpt", required=True, help="1号模型 ckpt（合并进强档 AI 的价值网络）")
    ap.add_argument("--opponents", default="random,weak,greedy,strong")
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="oracle-out")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    oracle_spec = f"oracle:{args.oracle_ckpt}"
    opps = []
    for tok in [x.strip() for x in args.opponents.split(",") if x.strip()]:
        if tok.startswith("step:"):
            step = int(tok.split(":")[1])
            f = Path(args.ckpt_dir) / f"ckpt_step_{step:06d}.pt"
            opps.append((f"step_{step:05d}", f"nn:{f}"))
        else:
            opps.append((tok, tok))

    tasks = []
    for i, (_, spec) in enumerate(opps):
        for t in range(args.games):
            tasks.append((i, oracle_spec, spec, 500000 + i * 10000 + t, t % 2 == 1))
    t0 = time.time()
    wins = [0] * len(opps)
    draws = [0] * len(opps)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for i, res in ex.map(_play, tasks, chunksize=1):
            done += 1
            if res == 0:
                wins[i] += 1
            elif res == -1:
                draws[i] += 1
            if done % 8 == 0 or done == len(tasks):
                el = time.time() - t0
                print(f"  {done}/{len(tasks)} 局  {done/el:.2f} 局/s  已用 {el:.0f}s", flush=True)

    lines = [f"强档 AI（OracleAI = 情报全知 + 1号模型 {Path(args.oracle_ckpt).name} 价值 + 全知搜索）  每对手 {args.games} 局（先后手轮换）",
             f"用时 {time.time()-t0:.0f}s", ""]
    results = []
    for i, (name, _) in enumerate(opps):
        n = args.games
        wr = (wins[i] + 0.5 * draws[i]) / n * 100
        se = (wr / 100 * (1 - wr / 100) / n) ** 0.5 * 100
        line = f"强AI vs {name:10s}  胜 {wins[i]:2d}/{n}  胜率 {wr:5.1f}% (±{se:.1f})  平 {draws[i]}"
        lines.append(line)
        results.append({"opponent": name, "wins": wins[i], "draws": draws[i], "games": n, "winrate": round(wr, 1)})
        print(line, flush=True)
    (out / "oracle-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "oracle-results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
