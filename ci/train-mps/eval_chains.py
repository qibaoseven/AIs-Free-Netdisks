#!/usr/bin/env python3
"""两条链的对局：
  1) 相邻 ckpt：500 vs 1000, 1000 vs 1500, ..., 9500 vs 10000
  2) 每个 ckpt vs strong：500 vs strong, 1000 vs strong, ..., 10000 vs strong

默认每对 256 局，先后手轮换。外层是 supervisor：每一对单独起一个短进程，
写完该对结果后再跑下一对；超时会杀掉整个进程组并重试，避免长时间 GPU 进程卡死。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STEPS = list(range(500, 10001, 500))


def load_er():
    import eval_roundrobin as er
    return er


def build_pairs(ckpt_dir: Path, baselines: str):
    names = [x.strip() for x in baselines.split(",") if x.strip()]
    if "strong" not in names:
        names.append("strong")
    ckpt = {s: ckpt_dir / f"ckpt_step_{s:06d}.pt" for s in STEPS}
    missing = [str(p) for p in ckpt.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing checkpoints: " + ", ".join(missing[:3]))
    pairs = []
    idx = 0
    for a, b in zip(STEPS, STEPS[1:]):
        pairs.append({"idx": idx, "chain": "adjacent", "a": f"step_{a:05d}", "b": f"step_{b:05d}",
                      "spec_a": f"nn:{ckpt[a]}", "spec_b": f"nn:{ckpt[b]}",
                      "pair": f"step_{a:05d}_vs_step_{b:05d}"})
        idx += 1
    for a in STEPS:
        pairs.append({"idx": idx, "chain": "vs_strong", "a": f"step_{a:05d}", "b": "strong",
                      "spec_a": f"nn:{ckpt[a]}", "spec_b": "strong",
                      "pair": f"step_{a:05d}_vs_strong"})
        idx += 1
    return pairs


def run_one(args):
    er = load_er()
    out = Path(args.out)
    pair_path = out / "pairs" / (args.pair + ".json")
    pair_path.parent.mkdir(parents=True, exist_ok=True)
    if pair_path.exists():
        print(f"[skip] {args.pair} exists: {pair_path}", flush=True)
        return 0
    G = args.games
    tasks = [(0, args.spec_a, args.spec_b, 900000 + args.pair_idx * 10000 + t, (t % 2 == 1), args.device)
             for t in range(G)]
    wins_a = wins_b = draws = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=er._init_worker) as ex:
        for k, (_, res) in enumerate(ex.map(er._play, tasks, chunksize=1), 1):
            if res == 0:
                wins_a += 1
            elif res == 1:
                wins_b += 1
            else:
                draws += 1
            if k == 1 or k % 32 == 0 or k == G:
                el = time.time() - t0
                print(f"[{args.pair}] {k}/{G}  A={wins_a} B={wins_b} D={draws}  {k/el:.2f} 局/s  {el:.0f}s", flush=True)
    result = {
        "pair": args.pair, "chain": args.chain, "a": args.a, "b": args.b,
        "games": G, "wins_a": wins_a, "wins_b": wins_b, "draws": draws,
        "winrate_a": round((wins_a + 0.5 * draws) / G * 100, 2) if G else 0.0,
        "winrate_b": round((wins_b + 0.5 * draws) / G * 100, 2) if G else 0.0,
        "workers": args.workers, "device": args.device, "seconds": round(time.time() - t0, 1),
    }
    pair_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {args.pair}: A={wins_a} B={wins_b} D={draws} A胜率={result['winrate_a']}% ({result['seconds']}s)", flush=True)
    return 0


def write_report(out: Path, pairs):
    rows = []
    for p in pairs:
        f = out / "pairs" / (p["pair"] + ".json")
        if f.exists():
            rows.append(json.loads(f.read_text(encoding="utf-8")))
    if not rows:
        return
    rows.sort(key=lambda r: (0 if r["chain"] == "adjacent" else 1, r["a"]))
    with open(out / "chains-results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chain", "a", "b", "games", "a_wins", "b_wins", "draws", "a_winrate_pct"])
        for r in rows:
            w.writerow([r["chain"], r["a"], r["b"], r["games"], r["wins_a"], r["wins_b"], r["draws"], r["winrate_a"]])
    lines = ["两条链结果（每对 %d 局，先后手轮换）" % rows[0]["games"], ""]
    for chain, title in [("adjacent", "== 相邻 ckpt =="), ("vs_strong", "== 每个 ckpt vs strong ==")]:
        lines.append(title)
        for r in rows:
            if r["chain"] != chain:
                continue
            lines.append(f"{r['a']:12s} vs {r['b']:12s}  {r['winrate_a']:5.1f}%  ({r['wins_a']}胜 {r['draws']}平 {r['wins_b']}负 / {r['games']}局)")
        lines.append("")
    (out / "chains-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "chains-results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def supervisor(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = build_pairs(Path(args.ckpt_dir), args.baselines)
    log_path = out / "chains-log.txt"
    with open(log_path, "w", encoding="utf-8") as log:
        def emit(s):
            print(s, flush=True); log.write(s + "\n"); log.flush()
        emit(f"pairs={len(pairs)} games_each={args.games} workers={args.workers} device={args.device}")
        for p in pairs:
            if (out / "pairs" / (p["pair"] + ".json")).exists():
                emit(f"[skip] {p['pair']}")
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "--run-one",
                   "--ckpt-dir", args.ckpt_dir,
                   "--pair", p["pair"], "--chain", p["chain"], "--a", p["a"], "--b", p["b"],
                   "--spec-a", p["spec_a"], "--spec-b", p["spec_b"], "--pair-idx", str(p["idx"]),
                   "--games", str(args.games), "--workers", str(args.workers),
                   "--device", args.device, "--out", str(out)]
            emit(f"[start] {p['pair']} ({p['a']} vs {p['b']})")
            ok = False
            for attempt, (dev, workers, timeout) in enumerate([
                (args.device, args.workers, args.pair_timeout),
                (args.device, 1, args.pair_timeout),
                ("cpu", min(4, args.workers), args.pair_timeout * 2),
            ], 1):
                attempt_cmd = cmd[:]
                attempt_cmd[attempt_cmd.index("--workers") + 1] = str(workers)
                attempt_cmd[attempt_cmd.index("--device") + 1] = dev
                with open(out / f"{p['pair']}.log", "a", encoding="utf-8") as lf:
                    lf.write(f"\n=== attempt {attempt}: device={dev} workers={workers} timeout={timeout}s ===\n")
                    proc = subprocess.Popen(attempt_cmd, stdout=lf, stderr=subprocess.STDOUT, text=True,
                                            bufsize=1, start_new_session=True)
                    try:
                        rc = proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        emit(f"[timeout] {p['pair']} attempt {attempt}; killing")
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
                        rc = -9
                if rc == 0 and (out / "pairs" / (p["pair"] + ".json")).exists():
                    r = json.loads((out / "pairs" / (p["pair"] + ".json")).read_text(encoding="utf-8"))
                    emit(f"[done] {p['pair']}  A胜率={r['winrate_a']}%  ({r['wins_a']}-{r['draws']}-{r['wins_b']})")
                    ok = True
                    break
                emit(f"[retry] {p['pair']} attempt {attempt} rc={rc}")
            if not ok:
                emit(f"[FAILED] {p['pair']} -- stopping supervisor")
                write_report(out, pairs)
                return 1
            write_report(out, pairs)
        write_report(out, pairs)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--baselines", default="strong")
    ap.add_argument("--pair-timeout", type=int, default=600)
    ap.add_argument("--run-one", action="store_true")
    ap.add_argument("--pair", default="")
    ap.add_argument("--chain", default="")
    ap.add_argument("--a", default="")
    ap.add_argument("--b", default="")
    ap.add_argument("--spec-a", default="")
    ap.add_argument("--spec-b", default="")
    ap.add_argument("--pair-idx", type=int, default=0)
    args = ap.parse_args()
    args.ckpt_dir = str(Path(args.ckpt_dir))
    if args.run_one:
        return run_one(args)
    return supervisor(args)


if __name__ == "__main__":
    raise SystemExit(main())
