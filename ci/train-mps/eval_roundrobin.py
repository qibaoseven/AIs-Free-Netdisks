#!/usr/bin/env python3
"""全配对 Round Robin：所有 ckpt（step 500..10000）+ 四版基准（random/weak/greedy/strong）。

每一对都互相打 --games 局（偶数局 A 坐 0 号位，奇数局 B 坐 0 号位，先后手轮换），
贫穷变体 1v1，固定种子（每对独立且可复现）。输出：
  - roundrobin-report.txt  排名 + 每个 ckpt 对四版基准的胜率
  - roundrobin-matrix.csv  完整对局矩阵（行=我方，列=对手，值=我方胜率%）
  - roundrobin.json        原始统计
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAME_DIR = HERE / "game"
sys.path.insert(0, str(GAME_DIR))

BASELINES = ["random", "weak", "greedy", "strong"]
_CACHE: dict = {}


def _init_worker():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _make(spec_str: str, seed: int, device: str = "cpu"):
    from ai.registry import make_agent_from_spec

    if not spec_str.startswith("nn:"):
        return make_agent_from_spec(spec_str, seed=seed)
    import torch
    from ai.model import ActionScorerV2
    from ai.features import FeatureSpec
    from ai.nn_agent import NNAgent
    from engine.assets import get_assets

    path = spec_str[3:]
    key = (path, str(device))
    if key not in _CACHE:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        cfg.pop("arch", None)
        model = ActionScorerV2(**cfg)
        model.load_state_dict(ck["state_dict"])
        model.to(device)
        model.eval()
        spec = FeatureSpec(get_assets(), max_teams=int(cfg.get("n_teams", 6)))
        _CACHE[key] = (model, spec)
    model, spec = _CACHE[key]
    ag = NNAgent(model, spec, seed=seed)
    ag.name = "nn"
    return ag


def _play(task):
    """一局：返回 (pair_idx, winner_side)  winner_side: 0=选手A胜, 1=选手B胜, -1=平"""
    pair_idx, spec_a, spec_b, seed, swap, device = task
    from ai.arena import run_game

    s1 = seed * 3 + 1
    s2 = seed * 3 + 2
    if not swap:
        a = _make(spec_a, s1, device)
        b = _make(spec_b, s2, device)
        side_a = 0
    else:
        a = _make(spec_b, s1, device)
        b = _make(spec_a, s2, device)
        side_a = 1
    g = run_game([a, b], seed=seed, max_turns=3000, variant="poverty", max_turns_per_player=400)
    if g.winner is None:
        return (pair_idx, -1)
    w = getattr(g.winner, "tid", None)
    return (pair_idx, 0 if w == side_a else 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--steps", default="all")
    ap.add_argument("--games", type=int, default=20, help="每对局数（先后手各一半）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="ci-out")
    ap.add_argument("--baselines", default="random,weak,greedy,strong")
    ap.add_argument("--device", default="cpu", help="神经网络放到哪个设备：cpu/cuda:0/cuda:1；cuda 时建议 --workers 1")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    files = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    if args.steps != "all":
        want = {int(x) for x in args.steps.split(",") if x.strip()}
        files = [f for f in files if int(f.stem.split("_")[-1]) in want]
    participants = []   # (name, spec)
    for f in files:
        step = int(f.stem.split("_")[-1])
        participants.append((f"step_{step:05d}", f"nn:{f}"))
    for b in [x.strip() for x in args.baselines.split(",") if x.strip()]:
        participants.append((b, b))
    names = [n for n, _ in participants]
    m = len(participants)
    print(f"参赛者 {m}: {names}", flush=True)

    pairs = []
    tasks = []
    G = args.games
    pair_idx = 0
    for i in range(m):
        for j in range(i + 1, m):
            base_seed = 900000 + pair_idx * 10000
            for t in range(G):
                tasks.append((pair_idx, participants[i][1], participants[j][1], base_seed + t, (t % 2 == 1), args.device))
            pairs.append((i, j))
            pair_idx += 1
    total = len(tasks)
    print(f"共 {len(pairs)} 对 × {G} 局 = {total} 局，workers={args.workers}", flush=True)

    wins = [[0] * m for _ in range(m)]
    games = [[0] * m for _ in range(m)]
    draws = [[0] * m for _ in range(m)]
    t0 = time.time()
    done = 0
    last_print = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        for pidx, res in ex.map(_play, tasks, chunksize=1):
            i, j = pairs[pidx]
            games[i][j] += 1
            games[j][i] += 1
            if res == 0:
                wins[i][j] += 1
            elif res == 1:
                wins[j][i] += 1
            else:
                draws[i][j] += 1
                draws[j][i] += 1
            done += 1
            if time.time() - last_print > 60 or done == total:
                el = time.time() - t0
                print(f"  {done}/{total} 局  {done/el:.1f} 局/s  已用 {el:.0f}s  预计剩 {el/done*(total-done):.0f}s", flush=True)
                last_print = time.time()

    def wr(i, j):
        n = games[i][j]
        return (wins[i][j] + 0.5 * draws[i][j]) / n * 100 if n else 0.0

    # 排名：所有对局总胜率
    ranking = []
    for i in range(m):
        tot_g = sum(games[i])
        tot_w = sum(wins[i]) + 0.5 * sum(draws[i])
        ranking.append((i, tot_w / tot_g * 100 if tot_g else 0, sum(wins[i]), sum(draws[i]), tot_g))
    ranking.sort(key=lambda x: -x[1])

    # 写 CSV 矩阵
    with open(out / "roundrobin-matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["我方\\对手"] + names)
        for i in range(m):
            w.writerow([names[i]] + [f"{wr(i, j):.1f}" if i != j else "-" for j in range(m)])

    lines = [f"全配对 Round Robin  {m} 位参赛者（{len(files)} 个 ckpt + 基准：{args.baselines}），每对 {G} 局（先后手轮换）",
             f"总用局数 {total}，用时 {time.time()-t0:.0f}s", "", "== 总排名（全部对手合计胜率） =="]
    for rk, (i, r, w_, d_, g_) in enumerate(ranking, 1):
        lines.append(f"{rk:2d}. {names[i]:12s}  总胜率 {r:5.1f}%  胜 {w_:3d} 平 {d_} / {g_} 局")
    lines.append("")
    lines.append("== 各选手对四版基准的胜率（%） ==")
    b_idx = {b: names.index(b) for b in BASELINES if b in names}
    lines.append("选手          " + "  ".join(f"{b:>8s}" for b in b_idx))
    for i in range(m):
        if names[i] in BASELINES:
            continue
        lines.append(f"{names[i]:12s}  " + "  ".join(f"{wr(i, j):7.1f}%" for j in b_idx.values()))
    lines.append("")
    lines.append("== ckpt 之间互相胜率（行 vs 列，%）见 roundrobin-matrix.csv ==")
    (out / "roundrobin-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    data = {"names": names, "games": G, "matrix_winrate": [[round(wr(i, j), 1) for j in range(m)] for i in range(m)],
            "wins": wins, "draws": draws, "games_matrix": games,
            "ranking": [{"name": names[i], "winrate": round(r, 1)} for i, r, *_ in ranking]}
    (out / "roundrobin.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
