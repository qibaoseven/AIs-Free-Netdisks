#!/usr/bin/env python3
"""星穹牌局 · 贫穷变体 自博弈（Self-Play）强化学习 —— PyTorch + Apple MPS。

思路（承接 BC）：
  1. 初始权重 = 之前 10k 步 BC（行为克隆）训出来的 ActionScorerV2（ci-output-train 的 ckpt）。
  2. 自博弈采样：每局 2–4 人（贫穷变体 poverty），每个座位都是 Learner（同一套权重），
     按温度 softmax 采样 + ε 随机探索走子；同时记录每一步的决策（状态 1148 维、手牌 20×12、
     候选动作 [K,22]+角色索引、所选下标、座位号）。
  3. 策略梯度（REINFORCE + 价值基线）：
       终局赢家座位 return=1，其余=0；adv = return − V(s)（stop-grad）
       L_pi = −E[ log π(a|s) · adv ]， L_v = E[(V(s) − return)^2]， −ent_coef · H(π)
     每次更新再叠一份 BC 锚定损失（--bc-coef），防止自博弈跑偏、保住底子。
     超时平局（没分出胜负）的局直接丢弃，不产生梯度。
  4. 评估：定期用贪心策略 1v1 打基准（默认 strong、greedy），记录胜率。
  5. 进度：每 --ckpt-every 局存一个 float16 ckpt（ckpt_step_XXXXXX.pt，XXXXXX=累计自博弈局数），
     连同 progress.json / selfplay.log 推送到 GitHub 分支（--upload-branch）。

用法（本地小跑验证）：
    python3 ci/train-mps/selfplay_mps.py --init ckpt.pt --bc-data ci/train-mps/data \\
        --out /tmp/sp_out --minutes 1 --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
GAME_DIR = HERE / "game"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GAME_DIR))

from model import ActionScorerV2  # noqa: E402
from train_mps import Uploader  # noqa: E402

BC_KEYS = ("state", "act", "char", "negs", "negc", "weight", "value", "hand_ids", "hand_feats")
OPPONENTS = ("random", "weak", "greedy", "strong")
BASE_PROBS = [2.0, 2.0, 3.0, 3.0]


# ----------------------------------------------------------------------
# BC 数据（防跑偏锚定）
# ----------------------------------------------------------------------
def load_bc_data(data_dir: Path, device: str) -> dict | None:
    files = sorted(Path(data_dir).glob("*.npz"))
    if not files:
        print(f"[bc] 没有找到 npz：{data_dir}", flush=True)
        return None
    acc: dict[str, list] = {k: [] for k in BC_KEYS}
    for p in files:
        with np.load(p) as z:
            for k in BC_KEYS:
                acc[k].append(z[k])
    d = {}
    for k in BC_KEYS:
        t = torch.from_numpy(np.concatenate(acc[k]))
        if k in ("char", "negc", "hand_ids"):
            t = t.long()
        else:
            t = t.float()
        d[k] = t.to(device)
    return d


# ----------------------------------------------------------------------
# 自博弈控制器：打分 + 温度采样/ε 探索 + 记录决策
# ----------------------------------------------------------------------
class SamplingAgent:
    name = "sp"
    ui_mode = "smart"

    def __init__(self, model, spec, rng: random.Random, device: str,
                 eps: float = 0.0, temperature: float = 0.0,
                 seat: int = 0, records: list | None = None):
        self.model = model
        self.spec = spec
        self.rng = rng
        self.device = device
        self.eps = eps
        self.temperature = temperature
        self.seat = seat
        self.records = records

    def _scores(self, game, team, actions):
        from ai.features import collate_actions
        f = self.spec.encode_full(game, team.tid)
        a_np, c_np, acts = collate_actions(self.spec, game, team, actions)
        with torch.no_grad():
            st = torch.from_numpy(f["state"]).float().unsqueeze(0).to(self.device)
            hi = torch.from_numpy(f["hand_ids"]).long().unsqueeze(0).to(self.device)
            hf = torch.from_numpy(f["hand_feats"]).float().unsqueeze(0).to(self.device)
            emb = self.model.encode_state(st, hi, hf)[0]
            sc = self.model.score_candidates(
                emb,
                torch.from_numpy(a_np).float().to(self.device),
                torch.from_numpy(c_np).long().to(self.device),
            )
            sc_list = sc.float().cpu().numpy()
        return sc_list, a_np, c_np, acts, f

    def _decide(self, game, team, actions):
        sc, a_np, c_np, acts, f = self._scores(game, team, actions)
        k = len(acts)
        if self.eps > 0.0 and self.rng.random() < self.eps:
            idx = self.rng.randrange(k)
        elif self.temperature and self.temperature > 0.0:
            hi = float(max(sc))
            p = [math.exp((float(v) - hi) / self.temperature) for v in sc]
            idx = self.rng.choices(range(k), weights=p)[0]
        else:
            idx = int(np.argmax(sc))
        if self.records is not None:
            self.records.append({
                "state": f["state"], "hand_ids": f["hand_ids"], "hand_feats": f["hand_feats"],
                "act": a_np, "char": c_np, "chosen": int(idx), "seat": int(self.seat),
            })
        return acts[idx]

    def play(self, game, team) -> None:
        from ai.env import PolicyUI, enumerate_actions, execute_action
        base_ui = game.ui
        game.ui = PolicyUI(base_ui, self.rng, mode=self.ui_mode, team_tid=team.tid)
        try:
            guard = 0
            while team.alive and not game.game_over and guard < 100:
                guard += 1
                actions = enumerate_actions(game, team)
                if not actions:
                    break
                act = self._decide(game, team, actions)
                if act is None:
                    break
                if not execute_action(game, team, act):
                    break
        finally:
            game.ui = base_ui

    def __call__(self, game, team) -> None:
        self.play(game, team)


# ----------------------------------------------------------------------
# RL batch
# ----------------------------------------------------------------------
def build_rl_batch(records: list[dict], device: str, act_dim: int = 22) -> dict:
    kmax = max(r["act"].shape[0] for r in records)
    n = len(records)
    act = np.zeros((n, kmax, act_dim), dtype=np.float32)
    char = np.zeros((n, kmax), dtype=np.int64)
    mask = np.zeros((n, kmax), dtype=np.float32)
    for i, r in enumerate(records):
        k = r["act"].shape[0]
        act[i, :k] = r["act"]
        char[i, :k] = r["char"]
        mask[i, :k] = 1.0
    return {
        "state": torch.from_numpy(np.stack([r["state"] for r in records])).float().to(device),
        "hand_ids": torch.from_numpy(np.stack([r["hand_ids"] for r in records])).long().to(device),
        "hand_feats": torch.from_numpy(np.stack([r["hand_feats"] for r in records])).float().to(device),
        "act": torch.from_numpy(act).to(device),
        "char": torch.from_numpy(char).to(device),
        "mask": torch.from_numpy(mask).to(device),
        "chosen": torch.tensor([r["chosen"] for r in records], dtype=torch.long, device=device),
        "ret": torch.tensor([r["ret"] for r in records], dtype=torch.float32, device=device),
    }


# ----------------------------------------------------------------------
# 训练器
# ----------------------------------------------------------------------
class SelfPlayTrainer:
    def __init__(self, args, device: str):
        from ai.features import FeatureSpec
        from engine.assets import get_assets

        self.args = args
        self.device = device
        self.spec = FeatureSpec(get_assets(), max_teams=args.n_teams)

        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        cfg = dict(ck["cfg"])
        cfg.pop("arch", None)
        self.cfg = cfg
        self.model = ActionScorerV2(**cfg).to(device)
        sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
        self.model.load_state_dict(sd, strict=True)
        self.model.train()

        self.opt = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.bc = load_bc_data(Path(args.bc_data), device) if args.bc_coef > 0 else None
        self.bc_n = int(self.bc["state"].shape[0]) if self.bc is not None else 0
        self.gen = torch.Generator().manual_seed(args.seed + 7)

    # ---------------- 自博弈一局 ----------------
    def selfplay_game(self, rng: random.Random, seed: int):
        from ai.arena import run_game
        from ai.baselines import make_agent

        args = self.args
        nt = rng.randint(args.tmin, args.tmax)
        records: list[dict] = []
        is_learner = [rng.random() < args.self_prob for _ in range(nt)]
        if not any(is_learner):
            is_learner[rng.randrange(nt)] = True
        controllers = []
        for seat in range(nt):
            if is_learner[seat]:
                controllers.append(SamplingAgent(
                    self.model, self.spec, random.Random(rng.randrange(1 << 30)), self.device,
                    eps=args.eps, temperature=args.temp, seat=seat, records=records))
            else:
                tp = rng.choices(list(OPPONENTS), weights=BASE_PROBS)[0]
                controllers.append(make_agent(tp, seed=rng.randrange(1 << 30)))
        max_turns = max(300, args.turns_per_player * nt)
        game = run_game(controllers, seed=seed, variant="poverty", max_turns=max_turns)
        winner = game.winner.tid if game.winner is not None else -1
        if winner < 0:
            return [], 0, False, True
        for rec in records:
            rec["ret"] = 1.0 if rec["seat"] == winner else 0.0
        n_learner = sum(1 for x in is_learner if x)
        return records, n_learner, (winner in [i for i, x in enumerate(is_learner) if x]), False

    # ---------------- 损失 ----------------
    def _rl_loss(self, b: dict):
        emb = self.model.encode_state(b["state"], b["hand_ids"], b["hand_feats"])   # [N,d]
        v = self.model.value(emb)                                                    # [N]
        n, k = b["mask"].shape
        e = emb[:, None, :].expand(n, k, -1).reshape(n * k, -1)
        scores = self.model.score(e, b["act"].reshape(n * k, -1), b["char"].reshape(n * k)).reshape(n, k)
        valid = b["mask"] > 0.5
        scores = scores.masked_fill(~valid, -1e9)
        logp = F.log_softmax(scores, dim=1)
        chosen_lp = logp.gather(1, b["chosen"][:, None])[:, 0]
        # 价值头是 logit（BC 用 BCEWithLogits 训的，数值在 ±40 量级）→ 基线取 sigmoid(v) 胜率
        p_win = torch.sigmoid(v)
        adv = (b["ret"] - p_win).detach()
        pi_loss = -(chosen_lp * adv).mean()
        v_loss = F.binary_cross_entropy_with_logits(v, b["ret"])
        probs = logp.exp()
        ent = -(torch.where(valid, probs * logp, torch.zeros_like(logp))).sum(dim=1).mean()
        loss = pi_loss + self.args.value_coef * v_loss - self.args.ent_coef * ent
        return loss, float(pi_loss.detach()), float(v_loss.detach()), float(ent.detach())

    def _bc_loss(self, idx):
        bc = self.bc
        st = bc["state"][idx]
        a = bc["act"][idx]
        c = bc["char"][idx]
        negs = bc["negs"][idx]
        negc = bc["negc"][idx]
        b, m, _ = negs.shape
        act_all = torch.cat([a.unsqueeze(1), negs], dim=1)
        char_all = torch.cat([c.unsqueeze(1), negc], dim=1)
        emb = self.model.encode_state(st, bc["hand_ids"][idx], bc["hand_feats"][idx])
        emb_rep = emb.unsqueeze(1).expand(b, m + 1, -1).reshape(b * (m + 1), -1)
        scores = self.model.score(emb_rep, act_all.reshape(b * (m + 1), -1), char_all.reshape(-1)).reshape(b, m + 1)
        w = bc["weight"][idx]
        y = bc["value"][idx]
        logp = F.log_softmax(scores, dim=1)
        loss_ce = -(logp[:, 0] * w).sum() / w.sum().clamp(min=1e-6)
        v = self.model.value(emb)
        loss_v = F.binary_cross_entropy_with_logits(v, y, weight=w)
        loss = loss_ce + 0.5 * loss_v
        acc = float((scores.argmax(dim=1) == 0).float().mean().detach())
        return loss, float(loss_ce.detach()), acc

    def _mps_free(self):
        if self.device == "mps":
            try:
                torch.mps.synchronize()
                torch.mps.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def update(self, records: list[dict]) -> dict:
        """分块（--update-chunk 条/块）做梯度累积：每块独立 pad 到自己的 Kmax，
        避免 4 人局 K 很大（可达 300）× 一大批决策时 MPS 显存爆掉。"""
        self.model.train()
        chunk = max(1, int(self.args.update_chunk))
        chunks = [records[i:i + chunk] for i in range(0, len(records), chunk)]
        n_total = len(records)
        self.opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "pi": 0.0, "v": 0.0, "ent": 0.0}
        for sub in chunks:
            batch = build_rl_batch(sub, self.device)
            loss, pi_l, v_l, ent = self._rl_loss(batch)
            w = len(sub) / n_total
            (loss * w).backward()
            acc["loss"] += float(loss.detach()) * w
            acc["pi"] += pi_l * w
            acc["v"] += v_l * w
            acc["ent"] += ent * w
            del batch, loss
        ce = bacc = None
        if self.bc is not None and self.args.bc_coef > 0:
            idx = torch.randint(0, self.bc_n, (min(self.args.bc_batch, self.bc_n),), generator=self.gen).to(self.device)
            l_bc, ce, bacc = self._bc_loss(idx)
            (self.args.bc_coef * l_bc).backward()
            acc["loss"] += float(l_bc.detach()) * self.args.bc_coef
            del l_bc
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
        self.opt.step()
        self._mps_free()
        return {"loss": acc["loss"], "pi": acc["pi"], "v": acc["v"], "ent": acc["ent"],
                "bc_ce": ce, "bc_acc": bacc, "n": n_total}

    # ---------------- 评估：贪心 1v1 打基准 ----------------
    def evaluate(self, seed0: int, games_per_opp: int) -> dict:
        from ai.arena import run_game
        from ai.baselines import make_agent

        was_training = self.model.training
        self.model.eval()
        rng = random.Random(seed0)
        res = {}
        for oi, opp in enumerate(self.args.eval_opponents):
            wins = 0
            for g in range(games_per_opp):
                seat = g % 2
                me = SamplingAgent(self.model, self.spec, rng, self.device, 0.0, 0.0, seat)
                other = make_agent(opp, seed=rng.randrange(1 << 30))
                controllers = [me, other] if seat == 0 else [other, me]
                game = run_game(controllers, seed=seed0 * 100000 + oi * 1000 + g,
                                variant="poverty", max_turns=400)
                if game.winner is not None and game.winner.tid == seat:
                    wins += 1
            res[opp] = wins / max(1, games_per_opp)
        res["score"] = float(np.mean([res[o] for o in self.args.eval_opponents])) if self.args.eval_opponents else 0.0
        self.model.train(was_training)
        self._mps_free()
        return res

    def save(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to("cpu", torch.float16) for k, v in self.model.state_dict().items()}
        torch.save({"cfg": dict(self.cfg, arch=2), "state_dict": sd, "fp16": True, "meta": meta}, path)


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="贫穷变体 自博弈 RL（PyTorch / MPS）")
    ap.add_argument("--init", required=True, help="BC 初始 ckpt（ActionScorerV2，arch=2）")
    ap.add_argument("--bc-data", default=str(HERE / "data"), help="BC 锚定 npz 目录")
    ap.add_argument("--out", default="selfplay-out")
    ap.add_argument("--minutes", type=float, default=60.0, help="时间预算（分钟）")
    ap.add_argument("--max-games", type=int, default=0, help="局数上限（0=只看时间）")
    ap.add_argument("--teams", default="2-4", help="每局人数范围，如 2-4")
    ap.add_argument("--self-prob", type=float, default=1.0, help="每个座位坐 Learner 的概率（1=纯自博弈）")
    ap.add_argument("--eps", type=float, default=0.05, help="探索：ε 均匀随机概率")
    ap.add_argument("--temp", type=float, default=1.0, help="探索：softmax 采样温度（0=贪心）")
    ap.add_argument("--turns-per-player", type=int, default=80, help="每局回合上限倍数（max_turns = max(300, 该值×人数)）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--bc-coef", type=float, default=0.2, help="BC 锚定损失系数（0=关闭）")
    ap.add_argument("--bc-batch", type=int, default=128)
    ap.add_argument("--update-every", type=int, default=1, help="每 N 局更新一次")
    ap.add_argument("--update-chunk", type=int, default=32, help="每次更新分块大小（控显存）")
    ap.add_argument("--replay-games", type=int, default=40)
    ap.add_argument("--replay-sample", type=int, default=128, help="每次更新从旧局再抽多少条决策")
    ap.add_argument("--eval-opponents", default="strong,greedy")
    ap.add_argument("--eval-every", type=int, default=150, help="每 N 局评估一次")
    ap.add_argument("--eval-games", type=int, default=4, help="每个基准打几局（先后手轮换）")
    ap.add_argument("--ckpt-every", type=int, default=150, help="每 N 局存 ckpt 并上传")
    ap.add_argument("--n-teams", type=int, default=12)
    ap.add_argument("--upload-branch", default="")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)

    t = [int(x) for x in str(args.teams).split("-")]
    args.tmin, args.tmax = (min(t), max(t)) if len(t) == 2 else (t[0], t[0])
    args.eval_opponents = [x.strip() for x in args.eval_opponents.split(",") if x.strip()]

    out = Path(args.out).resolve()
    (out / "ckpts").mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
        if device == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("MPS 不可用")
    print(f"[自博弈] torch {torch.__version__}  device={device}  mps_available={torch.backends.mps.is_available()}", flush=True)

    log_path = out / "selfplay.log"
    log_f = open(log_path, "a", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    trainer = SelfPlayTrainer(args, device)
    n_params = trainer.model.n_params()
    log(f"[模型] ActionScorerV2 {trainer.cfg}  参数 {n_params:,}  init={args.init}")
    log(f"[设置] 时间预算 {args.minutes} 分钟  人数 {args.tmin}-{args.tmax}  self_prob={args.self_prob}  "
        f"eps={args.eps}  temp={args.temp}  lr={args.lr}  bc_coef={args.bc_coef}  "
        f"bc样本={trainer.bc_n}  update_every={args.update_every}  ckpt_every={args.ckpt_every}")

    uploader = Uploader(out, args.upload_branch)
    progress = {
        "status": "running", "device": device, "torch": torch.__version__, "params": n_params,
        "cfg": trainer.cfg, "init": args.init, "minutes_budget": args.minutes,
        "teams": f"{args.tmin}-{args.tmax}", "self_prob": args.self_prob,
        "lr": args.lr, "bc_coef": args.bc_coef, "ckpt_every": args.ckpt_every,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "games": 0, "decisions": 0, "timeouts": 0, "elapsed_sec": 0.0, "games_per_min": 0.0,
        "selfplay_winrate": None, "loss": None, "eval": None, "best_strong": None,
    }
    (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

    rng = random.Random(args.seed)
    replay: deque[list[dict]] = deque(maxlen=max(1, args.replay_games))
    t0 = time.time()
    gi = 0
    total_dec = 0
    n_timeouts = 0
    win_w = win_g = 0
    loss_ema = None
    best_strong = -1.0
    last_eval = None

    while True:
        el_min = (time.time() - t0) / 60.0
        if args.minutes and el_min >= args.minutes:
            log(f"[stop] 时间预算 {args.minutes} 分钟到（已打 {gi} 局）")
            break
        if args.max_games and gi >= args.max_games:
            break
        gi += 1
        records, n_learner, learner_won, timeout = trainer.selfplay_game(rng, seed=args.seed * 1000003 + gi)
        if timeout:
            n_timeouts += 1
        if records:
            replay.append(records)
            total_dec += len(records)
            win_g += 1
            win_w += 1 if learner_won else 0

        if gi % max(1, args.update_every) == 0 and replay:
            batch_recs = [r for g in list(replay)[-args.update_every:] for r in g]
            older = list(replay)[:-args.update_every]
            if older and args.replay_sample > 0:
                pool = [r for g in older for r in g]
                k = min(args.replay_sample, len(pool))
                batch_recs = batch_recs + rng.sample(pool, k)
            if batch_recs:
                st = trainer.update(batch_recs)
                loss_ema = st["loss"] if loss_ema is None else 0.98 * loss_ema + 0.02 * st["loss"]

        # ---- 评估 ----
        if args.eval_every and gi % args.eval_every == 0 and args.eval_opponents and args.eval_games > 0:
            ev = trainer.evaluate(seed0=args.seed + 1000 + gi, games_per_opp=args.eval_games)
            last_eval = ev
            log(f"[eval] 第 {gi} 局后（{el_min:.1f}min）  " +
                " ".join(f"{o}={ev[o]:.0%}" for o in args.eval_opponents) +
                f"  score={ev['score']:.3f}  loss={loss_ema}")
            if ev.get("strong", 0.0) > best_strong:
                best_strong = ev.get("strong", 0.0)
                trainer.save(out / "ckpts" / "selfplay_best.pt",
                             {"games": gi, "eval": ev, "params": n_params, "init": args.init})
            # 评估也顺带把进度推上去
            progress.update({"games": gi, "elapsed_sec": round(time.time() - t0, 1),
                             "eval": {k: round(v, 4) for k, v in ev.items()}})
            (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
            if uploader.enabled:
                uploader.push(f"selfplay: eval@{gi} games  " + " ".join(f"{o}={ev[o]:.0%}" for o in args.eval_opponents))

        # ---- 存 ckpt / 进度 / 上传 ----
        if args.ckpt_every and gi % args.ckpt_every == 0:
            el = time.time() - t0
            progress.update({
                "games": gi, "decisions": total_dec, "timeouts": n_timeouts,
                "elapsed_sec": round(el, 1), "games_per_min": round(gi / (el / 60.0), 2),
                "selfplay_winrate": round(win_w / max(1, win_g), 4),
                "loss": round(loss_ema, 4) if loss_ema is not None else None,
                "eval": ({k: round(v, 4) for k, v in last_eval.items()} if last_eval else None),
                "best_strong": round(best_strong, 4) if best_strong >= 0 else None,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            ckpt_path = out / "ckpts" / f"ckpt_step_{gi:06d}.pt"
            trainer.save(ckpt_path, dict(progress, fp16=True))
            (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
            mb = ckpt_path.stat().st_size / 1e6
            log(f"[ckpt] 第 {gi} 局 → {ckpt_path.name}（{mb:.1f} MB, fp16）  {progress['games_per_min']} 局/min  "
                f"已用 {el:.0f}s  loss={progress['loss']}")
            if uploader.enabled:
                uploader.push(f"selfplay: {gi} games  loss={progress['loss']}  "
                              f"eval={last_eval}  {progress['games_per_min']} games/min")

        if gi % 10 == 0 or gi == 1:
            el = time.time() - t0
            log(f"[game {gi}] {el / max(1, gi):.2f}s/局  自博弈胜率={win_w / max(1, win_g):.0%}  "
                f"决策/局≈{total_dec / max(1, gi):.1f}  超时={n_timeouts}  loss={loss_ema}  "
                f"已用 {el / 60:.1f}min")

    # ---- 收尾 ----
    el = time.time() - t0
    if args.eval_games > 0 and args.eval_opponents and gi > 0:
        ev = trainer.evaluate(seed0=args.seed + 99999, games_per_opp=args.eval_games)
        last_eval = ev
        log(f"[eval-final] 第 {gi} 局后  " + " ".join(f"{o}={ev[o]:.0%}" for o in args.eval_opponents) +
            f"  score={ev['score']:.3f}")
        if ev.get("strong", 0.0) > best_strong:
            best_strong = ev.get("strong", 0.0)
            trainer.save(out / "ckpts" / "selfplay_best.pt", {"games": gi, "eval": ev, "params": n_params, "init": args.init})
    progress.update({
        "status": "done", "games": gi, "decisions": total_dec, "timeouts": n_timeouts,
        "elapsed_sec": round(el, 1), "games_per_min": round(gi / max(el / 60.0, 1e-9), 2),
        "selfplay_winrate": round(win_w / max(1, win_g), 4),
        "loss": round(loss_ema, 4) if loss_ema is not None else None,
        "eval": ({k: round(v, 4) for k, v in last_eval.items()} if last_eval else None),
        "best_strong": round(best_strong, 4) if best_strong >= 0 else None,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    trainer.save(out / "ckpts" / f"ckpt_step_{gi:06d}.pt", dict(progress, fp16=True))
    (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[完成] 共 {gi} 局（超时 {n_timeouts}），{total_dec} 条决策，用时 {el / 60:.1f} 分钟，"
        f"{progress['games_per_min']} 局/min  最终 eval={last_eval}")
    if uploader.enabled:
        uploader.push(f"selfplay: DONE {gi} games  {el / 60:.1f} min  eval={last_eval}")
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
