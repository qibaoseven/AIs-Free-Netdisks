#!/usr/bin/env python3
"""对训练产出的 ckpt（ci-output-train 分支里的 ckpt_step_XXXXXX.pt）做「贫穷变体 1v1 对 strong」基准测试。

用法：
  python3 eval_ckpts.py --ckpt-dir /path/to/ckpts --steps 500,1000,1500,2000 --games 100 --workers 4 \
      --out eval-out
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAME_DIR = HERE / "game"
sys.path.insert(0, str(GAME_DIR))

_CACHE = {}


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


def _one(args):
    i, spec_me, opp, variant, device = args
    from ai.arena import run_game

    seed = 70000 + i
    if i % 2 == 0:
        a = _make(spec_me, seed * 3 + 1, device)
        b = _make(opp, seed * 3 + 2, device)
        me = 0
    else:
        a = _make(opp, seed * 3 + 1, device)
        b = _make(spec_me, seed * 3 + 2, device)
        me = 1
    g = run_game([a, b], seed=seed, max_turns=3000, variant=variant, max_turns_per_player=400)
    won = g.winner is not None and getattr(g.winner, "tid", None) == me
    return (bool(won), g.winner is None, int(getattr(g, "turn_index", 0) or 0))


def eval_spec(spec_me: str, opp: str, games: int, workers: int, variant: str = "poverty", device: str = "cpu"):
    jobs = [(i, spec_me, opp, variant, device) for i in range(games)]
    if workers <= 1:
        res = [_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_one, jobs, chunksize=max(1, games // (workers * 4))))
    wins = sum(1 for w, _, _ in res if w)
    draws = sum(1 for _, d, _ in res if d)
    n = len(res)
    return {
        "games": n,
        "wins": wins,
        "losses": n - wins - draws,
        "draws": draws,
        "winrate": round(wins / n * 100, 1) if n else 0.0,
        "winrate_se": round((wins / n * (1 - wins / n) / n) ** 0.5 * 100, 1) if n else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--steps", default="all", help="逗号分隔的步数；all=目录里所有 ckpt")
    ap.add_argument("--opp", default="strong")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="eval-out")
    ap.add_argument("--device", default="cpu", help="神经网络放到哪个设备：cpu/cuda:0/cuda:1；cuda 时建议 --workers 1")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    files = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    if args.steps != "all":
        want = {int(x) for x in args.steps.split(",") if x.strip()}
        files = [f for f in files if int(f.stem.split("_")[-1]) in want]
    lines = []
    results = []
    t0 = time.time()
    lines.append(f"评测对手={args.opp}  每档 {args.games} 局（先后手轮换，贫穷变体 1v1）")
    print(lines[-1], flush=True)
    for f in files:
        t1 = time.time()
        r = eval_spec(f"nn:{f}", args.opp, args.games, args.workers, device=args.device)
        r["step"] = int(f.stem.split("_")[-1])
        r["ckpt"] = f.name
        r["seconds"] = round(time.time() - t1, 1)
        results.append(r)
        line = (f"step {r['step']:6d}  {r['wins']:3d}/{r['games']}  胜率 {r['winrate']:5.1f}% "
                f"(±{r['winrate_se']:.1f})  平 {r['draws']}  用时 {r['seconds']}s")
        lines.append(line)
        print(line, flush=True)
    lines.append(f"总用时 {time.time() - t0:.0f}s")
    (out / "eval-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "eval-results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] 报告在 {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
