"""基准测试：用 500 局/项评估一个或多个模型（或基准 AI）在 8 个阶梯配置上的胜率。

用法：python3 -m ai.benchmark --models ai/checkpoints/nn_best.pt ai/checkpoints/ladder/attempt01_FINAL.pt --games 500 --out ai/checkpoints/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from engine.assets import get_assets

from .features import FeatureSpec
from .ladder import STAGES, eval_model
from .model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--seed", type=int, default=777000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu", help="神经网络放到哪个设备：cpu/cuda:0/cuda:1/mps")
    args = ap.parse_args()
    spec = FeatureSpec(get_assets())
    result = {"games_per_stage": args.games, "models": {}}
    for mi, path in enumerate(args.models):
        name = Path(path).stem
        if not Path(path).exists():
            print(f"跳过不存在：{path}")
            continue
        model, meta = load_model(path, device=args.device)
        row = {}
        t0 = time.time()
        print(f"\n=== {name}（{path}，参数 {model.n_params():,}，meta={meta}） ===")
        for si, st in enumerate(STAGES):
            er = eval_model(model, spec, st, args.games, seed0=args.seed + mi * 100000 + si * 1000)
            row[st.name] = {"label": st.label, "wins": er["wins"], "games": er["games"],
                            "winrate": round(er["winrate"], 4), "gate": st.gate,
                            "passed": er["winrate"] > st.gate}
            print(f"  {st.label}: {er['wins']}/{er['games']} = {er['winrate']:.1%} （门槛 >{st.gate:.0%}）{er['seconds']}s", flush=True)
        result["models"][name] = {"path": path, "params": model.n_params(), "stages": row, "seconds": round(time.time() - t0, 1)}
        print(f"  总耗时 {time.time() - t0:.1f}s")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        old = {}
        if Path(args.out).exists():
            try:
                old = json.loads(Path(args.out).read_text(encoding="utf-8")).get("models", {})
            except Exception:
                old = {}
        old.update(result["models"])
        result["models"] = old
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()