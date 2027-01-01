#!/usr/bin/env python3
"""汇总 strong_sparring.py 各 shard 的 sparring-raw.json，输出总报告。"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="artifacts")
    ap.add_argument("--out", default="ci-out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.dir).rglob("sparring-raw.json"))
    if not files:
        print("没有找到 sparring-raw.json")
        return 1
    by_players: dict[int, list[dict]] = {}
    for f in files:
        for r in json.loads(f.read_text(encoding="utf-8")):
            by_players.setdefault(int(r["players"]), []).append(r)
    lines = [f"强陪练（strong 基准）对局统计 · 贫穷变体 · 全座 strong · 合并 {len(files)} 个分片", ""]
    summary = {}
    for p in sorted(by_players):
        rs = by_players[p]
        n = len(rs)
        rounds = [r["rounds"] for r in rs]
        turns = [r["turns"] for r in rs]
        wipes = [r for r in rs if r["wipe_one_turn"]]
        timeouts = [r for r in rs if r["timeout"]]
        hist: dict[int, int] = {}
        for x in rounds:
            hist[x] = hist.get(x, 0) + 1
        lines.append(f"===== {p} 人局：{n} 局（超时/未分胜负 {len(timeouts)} 局） =====")
        lines.append(f"  一回合全秒（某队在自己一次行动内清场）: {len(wipes)} 局 ({len(wipes)/n*100:.2f}%)")
        lines.append(f"  结束轮次: 平均 {statistics.mean(rounds):.2f}  中位 {statistics.median(rounds):g}  最大 {max(rounds)}"
                     f" | 总行动数: 平均 {statistics.mean(turns):.1f}  中位 {statistics.median(turns):g}  最大 {max(turns)}"
                     f" | 单局平均耗时 {statistics.mean([r['seconds'] for r in rs]):.1f}s")
        lines.append("  结束轮次分布（第 N 轮结束：局数 / 占比 / 累计）：")
        cum = 0
        for rd in sorted(hist):
            cum += hist[rd]
            lines.append(f"    第 {rd:4d} 轮: {hist[rd]:4d} 局  {hist[rd]/n*100:5.1f}%   累计 {cum/n*100:5.1f}%")
        lines.append("")
        summary[str(p)] = {
            "games": n, "timeouts": len(timeouts),
            "wipe_one_turn": len(wipes), "wipe_rate": round(len(wipes) / n * 100, 2),
            "rounds_mean": round(statistics.mean(rounds), 2), "rounds_median": statistics.median(rounds),
            "rounds_max": max(rounds), "turns_mean": round(statistics.mean(turns), 1),
            "turns_median": statistics.median(turns),
            "rounds_hist": {str(k): v for k, v in sorted(hist.items())},
        }
    text = "\n".join(lines)
    (out / "sparring-report.txt").write_text(text + "\n", encoding="utf-8")
    (out / "sparring-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
