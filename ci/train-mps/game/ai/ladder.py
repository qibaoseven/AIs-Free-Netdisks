"""阶梯评估循环：500 局一评；对 random 胜率 ≤30% 判废号抛弃重来；过 random 打弱；
过 40% 弱后进入「自己 + random + 弱 + 自己复制体」多人博弈，以此类推升级到 greedy / strong / 5–6 人混战。

用法：python3 -m ai.ladder --eval-games 500 --bc-games 800
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from engine.assets import get_assets

from .arena import run_game
from .collect import collect_baseline_games, collect_selfplay_games
from .features import FeatureSpec
from .model import ActionScorer, ActionScorerV2, load_model
from .nn_agent import NNAgent
from .train import load_dataset, train_epochs


@dataclass
class Stage:
    name: str
    label: str
    opponents: list[str]
    self_copies: int
    gate: float
    n_teams: int = field(init=False)

    def __post_init__(self):
        self.n_teams = 1 + len(self.opponents) + self.self_copies


STAGES = [
    Stage("S1_vs_random", "1v1 对 random", ["random"], 0, 0.30),
    Stage("S2_vs_weak", "1v1 对弱", ["weak"], 0, 0.40),
    Stage("S3_4p_random_weak_self", "4人：自己+random+弱+自己复制体", ["random", "weak"], 1, 0.35),
    Stage("S4_vs_greedy", "1v1 对 greedy", ["greedy"], 0, 0.30),
    Stage("S5_4p_greedy_mix", "4人：自己+random+弱+greedy", ["random", "weak", "greedy"], 0, 0.35),
    Stage("S6_vs_strong", "1v1 对强", ["strong"], 0, 0.25),
    Stage("S7_5p_strong_mix", "5人：自己+random+弱+greedy+强", ["random", "weak", "greedy", "strong"], 0, 0.28),
    Stage("S8_6p_chaos", "6人：自己+random+弱+greedy+强+自己复制体", ["random", "weak", "greedy", "strong"], 1, 0.20),
]


def eval_model(model: ActionScorer, spec: FeatureSpec, stage: Stage, n_games: int,
               seed0: int, max_turns: int = 1500, log_every: int = 0) -> dict:
    wins = 0
    draws = 0
    t0 = time.time()
    for gi in range(n_games):
        n = stage.n_teams
        seat = gi % n
        controllers = []
        opp_i = 0
        self_i = 0
        for s in range(n):
            if s == seat:
                controllers.append(NNAgent(model, spec, seed=seed0 * 7 + gi * 31 + 1))
            elif opp_i < len(stage.opponents):
                from .baselines import make_agent
                controllers.append(make_agent(stage.opponents[opp_i], seed=seed0 * 5 + gi * 17 + s + 3))
                opp_i += 1
            else:
                controllers.append(NNAgent(model, spec, seed=seed0 * 11 + gi * 13 + s + 5))
                self_i += 1
        game = run_game(controllers, seed=seed0 * 100003 + gi, max_turns=max_turns)
        if game.winner is None:
            draws += 1
        elif game.winner.tid == seat:
            wins += 1
        if log_every and (gi + 1) % log_every == 0:
            print(f"      eval {gi + 1}/{n_games}: {wins} wins ({wins / (gi + 1):.1%}), {time.time() - t0:.1f}s", flush=True)
    return {"wins": wins, "draws": draws, "games": n_games, "winrate": wins / max(1, n_games),
            "seconds": round(time.time() - t0, 1)}


def mix_datasets(new: dict, bc: dict, replay_n: int, seed: int) -> dict:
    if not bc or replay_n <= 0:
        return new
    n_bc = bc["state"].shape[0]
    g = torch.Generator().manual_seed(seed)
    take = min(n_bc, replay_n)
    idx = torch.randperm(n_bc, generator=g)[:take]
    out = {}
    for k in ("state", "act", "char", "negs", "negc", "weight", "value", "hand_ids", "hand_feats"):
        if k in new and k in bc:
            out[k] = torch.cat([new[k], bc[k][idx]], dim=0)
    return out


class LadderRun:
    def __init__(self, work_dir: Path, eval_games: int = 500, bc_games: int = 800,
                 max_attempts: int = 30, max_rounds_per_stage: int = 16,
                 bc_epochs: int = 3, ft_epochs: int = 1, ft_lr: float = 4e-4,
                 selfplay_games: int = 60, replay_n: int = 3000, hidden: int = 384,
                 seed: int = 20261227, quiet: bool = False,
                 arch: int = 1, d: int = 256, layers: int = 5, bc_lr: float = 1e-3):
        self.work = Path(work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.eval_games = eval_games
        self.bc_games = bc_games
        self.max_attempts = max_attempts
        self.max_rounds_per_stage = max_rounds_per_stage
        self.bc_epochs = bc_epochs
        self.ft_epochs = ft_epochs
        self.ft_lr = ft_lr
        self.selfplay_games = selfplay_games
        self.replay_n = replay_n
        self.hidden = hidden
        self.arch = arch
        self.bc_lr = bc_lr
        self.d = d
        self.layers = layers
        self.seed = seed
        self.quiet = quiet
        self.spec: FeatureSpec = FeatureSpec(get_assets())
        self.log_path = self.work / "ladder.jsonl"
        self.log_txt = self.work / "ladder.log"
        self.eval_counter = 0
        self.summary: dict = {"attempts": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._bc_data: dict | None = None
        self._log_fh = None

    # ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        if not self.quiet:
            print(msg, flush=True)
        with open(self.log_txt, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def record(self, rec: dict) -> None:
        rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def ensure_bc_data(self) -> dict:
        if self._bc_data is not None:
            return self._bc_data
        bc_dir = self.work / "bc_data"
        paths = sorted(glob.glob(str(bc_dir / "*.npz")))
        if not paths:
            self.log(f"[数据] 采集 baseline 混乱对局 {self.bc_games} 局（strong/greedy/weak/random 混战，2–6 人）…")
            paths, stats = collect_baseline_games(self.bc_games, self.spec, seed0=777,
                                                  out_dir=bc_dir, teams_range=(2, 6),
                                                  log_every=max(1, self.bc_games // 4))
            self.log(f"[数据] 完成：{stats}")
        else:
            self.log(f"[数据] 复用已有 baseline 数据 {len(paths)} 个分片")
        self._bc_data = load_dataset(paths)
        self.log(f"[数据] 样本数 {self._bc_data['state'].shape[0]}")
        return self._bc_data

    # ------------------------------------------------------------------
    def run(self) -> dict:
        bc_data = self.ensure_bc_data()
        t_start = time.time()
        final_ok = False
        for attempt in range(1, self.max_attempts + 1):
            attempt_seed = self.seed + attempt * 101
            torch.manual_seed(attempt_seed)
            if self.arch == 2:
                model = ActionScorerV2(self.spec.state_dim, self.spec.act_dim, self.spec.n_chars,
                                       d=self.d, layers=self.layers, hidden=self.hidden)
            else:
                model = ActionScorer(self.spec.state_dim, self.spec.act_dim, self.spec.n_chars, hidden=self.hidden)
            np.random.seed(attempt_seed % (2 ** 31))
            a_rec = {"attempt": attempt, "seed": attempt_seed, "params": model.n_params(),
                     "stages_passed": [], "evals": [], "status": "training"}
            self.log(f"\n===== 第 {attempt} 号 候选（seed={attempt_seed}，参数 {model.n_params():,}） =====")
            t0 = time.time()
            res = train_epochs(model, bc_data, epochs=self.bc_epochs, batch=256, lr=self.bc_lr,
                               value_w=0.5, seed=attempt_seed, log=(None if self.quiet else (lambda s: print(s, flush=True))))
            self.log(f"[BC] 示范学习：ce={res['loss_ce']:.3f} v={res['loss_v']:.3f} top1={res['acc']:.3f} ({res['seconds']}s)")
            a_rec["bc"] = res
            model.save(str(self.work / f"attempt{attempt:02d}_bc.pt"), meta={"attempt": attempt, "stage": "bc"})

            stage_idx = 0
            round_i = 0
            attempt_dead = False
            best_ckpt = self.work / f"attempt{attempt:02d}_bc.pt"
            while stage_idx < len(STAGES) and not attempt_dead:
                st = STAGES[stage_idx]
                self.eval_counter += 1
                seed0 = 900_000 + self.eval_counter * 1000 + attempt * 7
                er = eval_model(model, self.spec, st, self.eval_games, seed0=seed0)
                passed = er["winrate"] > st.gate
                self.log(f"[评估] 第{attempt}号 · {st.label}（门槛 >{st.gate:.0%}）：{er['wins']}/{er['games']} = {er['winrate']:.1%}"
                         f"  {'✅ 通过' if passed else '❌ 未过'}  ({er['seconds']}s)")
                ev = {"attempt": attempt, "stage": st.name, "round": round_i, "wins": er["wins"], "games": er["games"],
                      "winrate": round(er["winrate"], 4), "gate": st.gate, "passed": passed, "seconds": er["seconds"]}
                a_rec["evals"].append(ev)
                self.record({"type": "eval", **ev})
                if passed:
                    a_rec["stages_passed"].append(st.name)
                    best_ckpt = self.work / f"attempt{attempt:02d}_passed_{st.name}.pt"
                    model.save(str(best_ckpt), meta={"attempt": attempt, "stage": st.name, "winrate": er["winrate"]})
                    stage_idx += 1
                    round_i = 0
                    continue
                if stage_idx == 0:
                    self.log(f"[判定] 对 random 胜率 {er['winrate']:.1%} ≤ 30% —— 这号废了，抛弃重来！")
                    a_rec["status"] = "discarded_at_random"
                    attempt_dead = True
                    break
                round_i += 1
                if round_i > self.max_rounds_per_stage:
                    self.log(f"[判定] 第 {self.max_rounds_per_stage} 轮仍未过 {st.name} —— 放弃此号，重开新号")
                    a_rec["status"] = "discarded_after_max_rounds"
                    attempt_dead = True
                    break
                # 继续 500：自博弈/对抗采集新数据 → 微调 → 再评估
                self.log(f"[训练] 未过线，继续第 {round_i} 轮：自博弈采集 {self.selfplay_games} 局并微调…")
                sp_seed = 500_000 + attempt * 1000 + stage_idx * 100 + round_i
                sp_paths, sp_stats = collect_selfplay_games(
                    model, self.spec, self.selfplay_games, seed0=sp_seed, out_dir=self.work / "sp_data",
                    teams_range=(2, min(6, st.n_teams)),
                    opponents=tuple(st.opponents), include_self=(st.self_copies > 0),
                    log_every=0)
                sp_data = load_dataset(sp_paths)
                mixed = mix_datasets(sp_data, bc_data, self.replay_n, seed=attempt_seed + round_i)
                fres = train_epochs(model, mixed, epochs=self.ft_epochs, batch=256, lr=self.ft_lr,
                                    value_w=0.3, seed=attempt_seed + round_i)
                self.log(f"[训练] 本轮 selfplay：{sp_stats['games']} 局，胜 {sp_stats['wins']}；微调 ce={fres['loss_ce']:.3f} "
                         f"top1={fres['acc']:.3f}；总样本 {mixed['state'].shape[0]}（{fres['seconds']}s）")
                self.record({"type": "train", "attempt": attempt, "stage": st.name, "round": round_i,
                             "sp_games": sp_stats["games"], "sp_wins": sp_stats["wins"],
                             "loss_ce": round(fres["loss_ce"], 4), "top1": round(fres["acc"], 4)})
            if not attempt_dead:
                a_rec["status"] = "all_stages_passed"
                a_rec["reached_final"] = True
                final_ok = True
                final_path = self.work / f"attempt{attempt:02d}_FINAL.pt"
                model.save(str(final_path), meta={"attempt": attempt, "stage": "FINAL"})
                self.log(f"[完成] 第 {attempt} 号通过全部 {len(STAGES)} 个阶梯！最终模型：{final_path.name}")
            a_rec["seconds"] = round(time.time() - t0, 1)
            self.summary["attempts"].append(a_rec)
            self.record({"type": "attempt_end", "attempt": attempt, "status": a_rec["status"],
                         "stages_passed": len(a_rec["stages_passed"]), "seconds": a_rec["seconds"]})
            self._save_summary()
            if final_ok:
                break
        self.summary["seconds"] = round(time.time() - t_start, 1)
        self.summary["eval_games"] = self.eval_games
        self.summary["stages"] = [{"name": s.name, "label": s.label, "gate": s.gate, "n_teams": s.n_teams} for s in STAGES]
        self._save_summary()
        return self.summary

    def _save_summary(self):
        with open(self.work / "ladder_report.json", "w", encoding="utf-8") as f:
            json.dump(self.summary, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="ai/checkpoints/ladder")
    ap.add_argument("--eval-games", type=int, default=500)
    ap.add_argument("--bc-games", type=int, default=800)
    ap.add_argument("--max-attempts", type=int, default=30)
    ap.add_argument("--max-rounds", type=int, default=16)
    ap.add_argument("--bc-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=1)
    ap.add_argument("--ft-lr", type=float, default=4e-4)
    ap.add_argument("--selfplay-games", type=int, default=60)
    ap.add_argument("--replay", type=int, default=3000)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--bc-lr", type=float, default=1e-3)
    ap.add_argument("--arch", type=int, default=1, choices=[1, 2], help="1=v1 扁平 MLP，2=v2 Transformer（约 4.8M 参数）")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()
    run = LadderRun(Path(args.work_dir), eval_games=args.eval_games, bc_games=args.bc_games,
                    max_attempts=args.max_attempts, max_rounds_per_stage=args.max_rounds,
                    bc_epochs=args.bc_epochs, ft_epochs=args.ft_epochs, ft_lr=args.ft_lr,
                    selfplay_games=args.selfplay_games, replay_n=args.replay, hidden=args.hidden, seed=args.seed,
                    arch=args.arch, d=args.d, layers=args.layers, bc_lr=args.bc_lr)
    run.run()
    print("阶梯运行结束，报告：", Path(args.work_dir) / "ladder_report.json")


if __name__ == "__main__":
    main()