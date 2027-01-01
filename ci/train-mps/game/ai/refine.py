"""阶梯通过后的强化循环（时间充裕时继续变强）：自博弈采集 → 微调 → 小规模快速评估，只保留更优的权重。

用法：python3 -m ai.refine --model ai/checkpoints/ladder/attempt01_FINAL.pt --rounds 8
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch

from engine.assets import get_assets

from .collect import collect_selfplay_games
from .features import FeatureSpec
from .ladder import STAGES, eval_model, mix_datasets
from .model import load_model
from .train import load_dataset, train_epochs

# 快速评估套件：(阶段 index in STAGES, 局数, 权重)
QUICK_SUITE = [(5, 150, 0.35), (3, 150, 0.15), (2, 150, 0.25), (6, 120, 0.25)]


def quick_eval(model, spec, seed0: int, mult: int = 1) -> tuple[float, dict]:
    out = {}
    score = 0.0
    for idx, n, w in QUICK_SUITE:
        st = STAGES[idx]
        er = eval_model(model, spec, st, n * mult, seed0=seed0 + idx * 37)
        out[st.name] = {"wins": er["wins"], "games": er["games"], "winrate": round(er["winrate"], 4)}
        score += w * er["winrate"]
    return score, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai/checkpoints/ladder/attempt01_FINAL.pt")
    ap.add_argument("--work-dir", default="ai/checkpoints/refine")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--selfplay-games", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--replay", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=424242)
    ap.add_argument("--val-seed", type=int, default=100_000)
    ap.add_argument("--val-mult", type=int, default=1, help="验证套件局数倍率（150/120 × mult）")
    ap.add_argument("--fixed-val", action="store_true", help="每轮用同一套验证种子（更公平地比较迭代）")
    ap.add_argument("--bc-dir", default=None, help="BC 回放数据目录（默认取模型同级 bc_data/，找不到则用 ladder/bc_data）")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    spec = FeatureSpec(get_assets())
    model, meta = load_model(args.model)
    shutil.copy(args.model, work / "start.pt")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    log_path = work / "refine_log.jsonl"

    def logj(rec):
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    bc_dir = Path(args.bc_dir) if args.bc_dir else (Path(args.model).resolve().parent / "bc_data")
    bc_paths = sorted(str(p) for p in bc_dir.glob("*.npz"))
    if not bc_paths:
        bc_paths = sorted(str(p) for p in Path("ai/checkpoints/ladder/bc_data").glob("*.npz"))
    bc_data = load_dataset(bc_paths)
    if getattr(model, "arch", 1) == 2 and "hand_ids" not in bc_data:
        raise SystemExit(f"v2 模型需要带手牌特征的 BC 数据，但 {bc_dir} 里的是 v1 旧数据；请用 --bc-dir 指向 ladder_v2/bc_data")
    print(f"[refine] 起始模型 {args.model}；BC 回放池 {bc_data['state'].shape[0]} 条", flush=True)

    t0 = time.time()
    score0, ev0 = quick_eval(model, spec, seed0=args.val_seed, mult=args.val_mult)
    best_score = score0
    print(f"[refine] 初始快评 score={score0:.4f} {ev0} ({time.time() - t0:.1f}s)", flush=True)
    logj({"round": 0, "score": round(score0, 4), "eval": ev0, "kept": True})

    for rnd in range(1, args.rounds + 1):
        tr = time.time()
        # 1) 自博弈/对抗采集（强×2、贪心、弱、随机 混合，2–6 人，含自己复制体）
        sp_paths, sp_stats = collect_selfplay_games(
            model, spec, args.selfplay_games, seed0=args.seed + rnd * 1000, out_dir=work / "sp_data",
            teams_range=(2, 6), opponents=("strong", "strong", "greedy", "weak", "random"),
            include_self=True)
        sp_data = load_dataset(sp_paths)
        mixed = mix_datasets(sp_data, bc_data, args.replay, seed=args.seed + rnd)
        fres = train_epochs(model, mixed, epochs=args.epochs, batch=256, lr=args.lr, value_w=0.3,
                            seed=args.seed + rnd, log=None)
        # 2) 快速评估（每轮换新种子）
        val_seed = args.val_seed if args.fixed_val else args.val_seed + rnd * 10_000
        score, ev = quick_eval(model, spec, seed0=val_seed, mult=args.val_mult)
        kept = score > best_score
        if kept:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.save(str(work / "best.pt"), meta={"round": rnd, "score": score})
            best_name = "nn_v2_best.pt" if getattr(model, "arch", 1) == 2 else "nn_best.pt"
            model.save(str(work.parent / best_name), meta={"round": rnd, "score": score, "source": args.model})
        else:
            model.load_state_dict(best_state)
        print(f"[refine] 第{rnd}轮：sp {sp_stats['games']}局 胜{sp_stats['wins']} ce={fres['loss_ce']:.3f} "
              f"score={score:.4f} {'✅ 保留' if kept else '❌ 回退'} best={best_score:.4f} "
              f"{ {k: v['winrate'] for k, v in ev.items()} } ({time.time() - tr:.1f}s)", flush=True)
        logj({"round": rnd, "sp_games": sp_stats["games"], "sp_wins": sp_stats["wins"],
              "loss_ce": round(fres["loss_ce"], 4), "score": round(score, 4), "best": round(best_score, 4),
              "kept": kept, "eval": ev})
    print(f"[refine] 结束：best score={best_score:.4f}，总耗时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()