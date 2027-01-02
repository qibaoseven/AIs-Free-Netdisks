#!/usr/bin/env python3
"""星穹牌局 ·「普通 AI（神经网络 nn）」自博弈（Self-Play）强化学习 —— PyTorch + Apple MPS。

- 从一开始自训练（--init fresh）：随机初始化 ActionScorerV2，纯自博弈 RL，无 BC 锚定、无旧权重。
- 公平盲模式：特征一律用 FeatureSpec(blind=True)——只看自己的手牌 + 公开信息（各家手牌张数/护盾/
  行动值/效果/存活），看不到对手手牌内容、牌堆顺序和真实骰子。
- 按步数训练（--steps N）：1 步 = 1 次 optimizer.step（batch = --batch 条决策），步数到就停；
  --minutes 只是可选的保险上限（默认 0 = 不限时间）。
- 产物：--out 目录 ckpts/ckpt_step_XXXXXX.pt（每 --ckpt-every 步一个，外加 selfplay_best.pt），
  progress.json / selfplay.log，随 --upload-branch 推到 GitHub 分支。
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue as queue_mod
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
from batch_infer import BatchInferenceClient, batch_infer_server_main  # noqa: E402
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
                 seat: int = 0, records: list | None = None,
                 infer_client: BatchInferenceClient | None = None):
        self.model = model
        self.spec = spec
        self.rng = rng
        self.device = device
        self.eps = eps
        self.temperature = temperature
        self.seat = seat
        self.records = records
        self.infer_client = infer_client

    def _scores(self, game, team, actions):
        from ai.features import collate_actions
        f = self.spec.encode_full(game, team.tid)
        a_np, c_np, acts = collate_actions(self.spec, game, team, actions)
        if self.infer_client is not None:
            # GPU 批量采样模式：自己不碰模型/显卡，把打分请求发给采样卡上的集中推理服务
            sc_list = self.infer_client.score(f["state"], f["hand_ids"], f["hand_feats"], a_np, c_np)
            return sc_list, a_np, c_np, acts, f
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
                actions = enumerate_actions(game, team, with_labels=False)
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



def _selfplay_one(model, spec, args, rng: random.Random, seed: int, device: str = "cpu",
                 infer_client: BatchInferenceClient | None = None):
    """打一局自博弈。model 在哪台设备上都行；infer_client 非空时打分走采样卡上的集中批量推理服务。"""
    from ai.arena import run_game
    from ai.baselines import make_agent

    nt = rng.randint(args.tmin, args.tmax)
    records: list[dict] = []
    is_learner = [rng.random() < args.self_prob for _ in range(nt)]
    if not any(is_learner):
        is_learner[rng.randrange(nt)] = True
    controllers = []
    for seat in range(nt):
        if is_learner[seat]:
            controllers.append(SamplingAgent(
                model, spec, random.Random(rng.randrange(1 << 30)), device,
                eps=args.eps, temperature=args.temp, seat=seat, records=records,
                infer_client=infer_client))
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


def _worker_main(wid: int, args, q, req_q, reply_q, stop_ev):
    """采样 worker：只跑 CPU 引擎 + 特征提取，神经网络打分全部发到采样卡上的集中推理服务。

    它不再自己加载模型，也不碰 CUDA；同一台机器上多个 worker 的请求会在服务端拼成
    一个 batch 一次性在 GPU 上做前向，所以采样卡利用率随并发局数一起上去。
    """
    torch.set_num_threads(1)
    from ai.features import FeatureSpec
    from engine.assets import get_assets

    spec = FeatureSpec(get_assets(), max_teams=args.n_teams, blind=True)
    client = BatchInferenceClient(wid, req_q, reply_q, timeout=120.0)
    rng = random.Random(args.seed * 17 + wid * 7919 + 12345)
    i = 0
    err_n = 0
    while not stop_ev.is_set():
        i += 1
        try:
            recs, nl, won, to = _selfplay_one(
                None, spec, args, rng, args.seed * 1000003 + wid * 500009 + i,
                device="batch", infer_client=client)
            err_n = 0
        except Exception as e:  # noqa: BLE001  服务端偶发错误时不要直接把整局采样进程弄死
            err_n += 1
            print(f"[worker {wid}] 采样异常（连续第 {err_n} 次），重试：{type(e).__name__}: {e}", flush=True)
            if err_n >= 10:
                raise
            time.sleep(0.2)
            continue
        while not stop_ev.is_set():
            try:
                q.put((recs, nl, won, to), timeout=2.0)
                break
            except queue_mod.Full:
                continue
    return


# ----------------------------------------------------------------------
# 训练器
# ----------------------------------------------------------------------
class SelfPlayTrainer:
    def __init__(self, args, device: str):
        from ai.features import FeatureSpec
        from engine.assets import get_assets

        self.args = args
        self.device = device
        # 公平：普通 AI 也只看得见公开信息（blind=True），训练/推理同一套特征
        self.spec = FeatureSpec(get_assets(), max_teams=args.n_teams, blind=True)

        fresh = str(args.init).strip().lower() in ("", "fresh", "none", "random", "scratch")
        if fresh:
            cfg = dict(state_dim=self.spec.state_dim, act_dim=self.spec.act_dim, n_chars=self.spec.n_chars,
                       d=args.d, layers=args.layers, hidden=args.hidden, heads=args.heads, n_teams=args.n_teams)
            self.cfg = cfg
            self.model = ActionScorerV2(**cfg).to(device)   # 随机初始化，从头自训练
        else:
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
        return _selfplay_one(self.model, self.spec, self.args, rng, seed, device=self.device)

    # ---------------- 损失 ----------------
    def _rl_loss(self, b: dict):
        emb = self.model.encode_state(b["state"], b["hand_ids"], b["hand_feats"])   # [N,d]
        v = self.model.value(emb)                                                    # [N]
        n, k = b["mask"].shape
        e = emb[:, None, :].expand(n, k, -1).reshape(n * k, -1)
        scores = self.model.score(e, b["act"].reshape(n * k, -1), b["char"].reshape(n * k)).reshape(n, k)
        # 数值防爆：logits 截断到 ±30、chosen 的 log 概率下界 -20、value logit 截断到 ±15。
        # （不加的话无 BC 锚定时 logp 会一路发散到 -1e6，loss 变成 ±几十万，最后把 MPS 跑挂）
        scores = torch.nan_to_num(scores, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30.0, 30.0)
        valid = b["mask"] > 0.5
        scores = scores.masked_fill(~valid, -1e9)
        logp = F.log_softmax(scores, dim=1)
        chosen_lp = logp.gather(1, b["chosen"][:, None])[:, 0].clamp(min=-20.0)
        v = torch.nan_to_num(v, nan=0.0, posinf=15.0, neginf=-15.0).clamp(-15.0, 15.0)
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

    def _mps_free(self, clear_cache: bool = False):
        # MPS 每步清缓存是历史行为；CUDA 上每步 synchronize/empty_cache 会严重拖慢训练吞吐，
        # 只在真的需要（NaN 跳过 / 评估结束）时清一次缓存。
        if self.device == "mps":
            try:
                torch.mps.synchronize()
                torch.mps.empty_cache()
            except Exception:  # noqa: BLE001
                pass
        elif str(self.device).startswith("cuda") and clear_cache:
            try:
                torch.cuda.empty_cache()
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
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
        gn = float(gnorm)
        if not (gn == gn) or gn in (float("inf"), float("-inf")):
            # 出现 NaN/Inf 梯度：丢弃这一步，不更新参数，防止把权重烧坏
            self.opt.zero_grad(set_to_none=True)
            self._mps_free(clear_cache=True)
            return {"loss": acc["loss"], "pi": acc["pi"], "v": acc["v"], "ent": acc["ent"],
                    "bc_ce": ce, "bc_acc": bacc, "n": n_total, "skipped": True}
        self.opt.step()
        self._mps_free()
        return {"loss": acc["loss"], "pi": acc["pi"], "v": acc["v"], "ent": acc["ent"],
                "bc_ce": ce, "bc_acc": bacc, "n": n_total, "skipped": False}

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
        self._mps_free(clear_cache=True)
        return res

    def save(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to("cpu", torch.float16) for k, v in self.model.state_dict().items()}
        torch.save({"cfg": dict(self.cfg, arch=2), "state_dict": sd, "fp16": True, "meta": meta}, path)


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="贫穷变体 自博弈 RL（PyTorch / MPS）· 从头自训练 · 按步数")
    ap.add_argument("--init", default="fresh", help="初始权重：fresh=随机初始化从头自训练；也可以给某个 ckpt 路径续训")
    ap.add_argument("--bc-data", default=str(HERE / "data"), help="BC 锚定 npz 目录（bc-coef=0 时不用）")
    ap.add_argument("--out", default="selfplay-out")
    ap.add_argument("--steps", type=int, default=10000, help="总共训练多少步（1 步 = 1 次 optimizer.step），到步数就停")
    ap.add_argument("--step-offset", type=int, default=0, help="续训：已经训练过的步数（从 ckpt 接着数，步数目标仍按总步数算）")
    ap.add_argument("--batch", type=int, default=64, help="每步用多少条决策（超出的局内决策拆成多步）")
    ap.add_argument("--minutes", type=float, default=0.0, help="保险用时间上限（分钟）；0 = 不限时间，只按步数停")
    ap.add_argument("--max-games", type=int, default=0, help="局数上限（0=不限）")
    ap.add_argument("--teams", default="2-4", help="每局人数范围，如 2-4")
    ap.add_argument("--self-prob", type=float, default=1.0, help="每个座位坐 Learner 的概率（1=纯自博弈）")
    ap.add_argument("--eps", type=float, default=0.05, help="探索：ε 均匀随机概率")
    ap.add_argument("--temp", type=float, default=1.0, help="探索：softmax 采样温度（0=贪心）")
    ap.add_argument("--turns-per-player", type=int, default=80, help="每局回合上限倍数（max_turns = max(300, 该值×人数)）")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--bc-coef", type=float, default=0.0, help="BC 锚定损失系数（默认 0 = 不锚定任何旧数据/旧权重）")
    ap.add_argument("--bc-batch", type=int, default=128)
    ap.add_argument("--update-chunk", type=int, default=32, help="一次 optimizer.step 内部梯度累积的每块条数（控显存）")
    ap.add_argument("--replay-games", type=int, default=40)
    ap.add_argument("--replay-sample", type=int, default=64, help="每次更新从旧局再抽多少条决策")
    ap.add_argument("--eval-opponents", default="strong,greedy")
    ap.add_argument("--eval-every", type=int, default=1000, help="每多少步评估一次")
    ap.add_argument("--eval-games", type=int, default=4, help="每个基准打几局（先后手轮换）")
    ap.add_argument("--ckpt-every", type=int, default=500, help="每多少步存 ckpt 并上传")
    ap.add_argument("--log-every", type=int, default=100, help="每多少步打一条日志")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--n-teams", type=int, default=12)
    ap.add_argument("--workers", type=int, default=-1,
                    help="采样子进程数（-1=自动：双 CUDA 时取 min(12, 2×CPU核数)，否则 0；"
                         "0=单进程原地采样；Kaggle 双 T4 建议 8~16）")
    ap.add_argument("--sample-device", default="auto", help="采样卡：auto/cpu/cuda:0/cuda:1…；双卡 auto=采样卡 cuda:0、训练卡 cuda:1")
    ap.add_argument("--infer-batch", type=int, default=64, help="采样卡集中推理服务的最大 batch（并发请求数）")
    ap.add_argument("--infer-timeout-ms", type=float, default=1.5, help="采样卡攒 batch 的最长等待时间（毫秒）")
    ap.add_argument("--queue-size", type=int, default=128, help="采样进程 → 训练进程的已完成对局队列上限")
    ap.add_argument("--sync-every", type=int, default=100, help="每多少步把最新权重从训练卡同步到采样卡上的推理服务")
    ap.add_argument("--upload-branch", default="")
    ap.add_argument("--device", default="auto", help="训练设备：auto/cpu/mps/cuda/cuda:0/cuda:1")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)

    t = [int(x) for x in str(args.teams).split("-")]
    args.tmin, args.tmax = (min(t), max(t)) if len(t) == 2 else (t[0], t[0])
    args.eval_opponents = [x.strip() for x in args.eval_opponents.split(",") if x.strip()]

    out = Path(args.out).resolve()
    (out / "ckpts").mkdir(parents=True, exist_ok=True)

    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(torch.backends.mps.is_available())
    n_gpu = torch.cuda.device_count() if has_cuda else 0
    cpu_n = os.cpu_count() or 2

    # 只要双卡可用，默认就启用「GPU0 集中批量采样 + GPU1 训练」流水线，不再需要手动开 workers
    if args.workers < 0:
        args.workers = max(2, min(12, 2 * cpu_n)) if (has_cuda and n_gpu >= 2) else 0

    if args.device == "auto":
        device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    else:
        device = str(args.device)
        if device.startswith("cuda") and not has_cuda:
            raise SystemExit("CUDA 不可用")
        if device == "mps" and not has_mps:
            raise SystemExit("MPS 不可用")
        if not (device.startswith("cuda") or device in ("mps", "cpu")):
            raise SystemExit(f"不认识的设备：{device}")

    if str(device).startswith("cuda"):
        if ":" not in device:
            device = "cuda:0"
        didx = torch.device(device).index or 0
        if didx >= n_gpu:
            raise SystemExit(f"训练卡 {device} 不存在（可见 CUDA 卡数={n_gpu}）")

    # ---- 双卡分工：一张卡专门采样（集中批量推理），另一张卡专门训练 ----
    sample_device = "cpu"
    if args.workers > 0:
        if args.sample_device and args.sample_device != "auto":
            sample_device = str(args.sample_device)
            if sample_device.startswith("cuda"):
                if ":" not in sample_device:
                    sample_device = "cuda:0"
                sidx0 = torch.device(sample_device).index or 0
                if not has_cuda or sidx0 >= n_gpu:
                    raise SystemExit(f"采样卡 {sample_device} 不存在（可见 CUDA 卡数={n_gpu}）")
        elif str(device).startswith("cuda"):
            tidx = torch.device(device).index or 0
            if n_gpu >= 2:
                if args.device == "auto":
                    # 双 T4 默认：0 号卡采样，1 号卡训练
                    device = "cuda:1"
                    sample_device = "cuda:0"
                else:
                    sidx = 0 if tidx != 0 else 1
                    sample_device = f"cuda:{sidx}"
            else:
                sample_device = f"cuda:{tidx}"
    if str(device).startswith("cuda"):
        torch.cuda.set_device(int(torch.device(device).index or 0))

    print(f"[自博弈] torch {torch.__version__}  训练卡={device}  "
          f"采样={sample_device if args.workers else '同训练卡(单进程)'}  "
          f"cuda_available={has_cuda}  n_gpu={n_gpu}  cpu={cpu_n}  workers={args.workers}  "
          f"mps_available={has_mps}", flush=True)

    log_path = out / "selfplay.log"
    log_f = open(log_path, "a", encoding="utf-8")

    def log(msg: str):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    trainer = SelfPlayTrainer(args, device)
    n_params = trainer.model.n_params()
    log(f"[模型] ActionScorerV2 {trainer.cfg}  参数 {n_params:,}  init={args.init}")
    log(f"[设置] 步数目标 {args.steps} 步（起始 {args.step_offset}）  batch={args.batch}  保险时间上限={args.minutes or '不限'}min  "
        f"人数 {args.tmin}-{args.tmax}  self_prob={args.self_prob}  eps={args.eps}  temp={args.temp}  "
        f"lr={args.lr}  bc_coef={args.bc_coef}  bc样本={trainer.bc_n}  ckpt_every={args.ckpt_every}步  "
        f"workers={args.workers}  盲模式=ON")
    if args.workers > 0:
        log(f"[流水线] 采样卡={sample_device}（集中批量推理：最大 batch={args.infer_batch}，攒批 {args.infer_timeout_ms}ms）  "
            f"训练卡={device}  对局队列上限={args.queue_size}  权重每 {args.sync_every} 步同步")

    uploader = Uploader(out, args.upload_branch)
    progress = {
        "status": "running", "device": device, "torch": torch.__version__, "params": n_params,
        "cfg": trainer.cfg, "init": args.init, "blind": True, "steps_target": args.steps, "steps": int(args.step_offset or 0),
        "batch": args.batch, "minutes_budget": args.minutes or None,
        "teams": f"{args.tmin}-{args.tmax}", "self_prob": args.self_prob, "workers": args.workers,
        "sample_device": sample_device if args.workers else device,
        "infer_batch": args.infer_batch, "infer_timeout_ms": args.infer_timeout_ms,
        "queue_size": args.queue_size,
        "lr": args.lr, "bc_coef": args.bc_coef, "ckpt_every": args.ckpt_every,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "games": 0, "decisions": 0, "timeouts": 0, "elapsed_sec": 0.0, "games_per_min": 0.0,
        "steps_per_min": 0.0, "selfplay_winrate": None, "loss": None, "eval": None, "best_score": None,
    }
    (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

    rng = random.Random(args.seed)
    replay: deque[list[dict]] = deque(maxlen=max(1, args.replay_games))
    t0 = time.time()
    gi = 0
    steps = int(args.step_offset or 0)
    total_dec = 0
    n_timeouts = 0
    win_w = win_g = 0
    loss_ema = None
    best_score = -1.0
    last_eval = None
    stats = None

    def infer_stats() -> dict | None:
        if stats is None:
            return None
        b = float(stats[0]); reqs = float(stats[1]); cands = float(stats[2])
        ms = float(stats[3]); rel = float(stats[4]); maxb = float(stats[5])
        return {
            "batches": int(b), "requests": int(reqs), "candidates": int(cands),
            "avg_batch": round(reqs / b, 2) if b > 0 else 0.0,
            "max_batch": int(maxb),
            "avg_candidates_per_req": round(cands / reqs, 1) if reqs > 0 else 0.0,
            "avg_batch_ms": round(ms / b, 3) if b > 0 else 0.0,
            "reloads": int(rel),
        }

    def eval_and_save(tag: str, eval_seed: int):
        nonlocal last_eval, best_score
        if not (args.eval_opponents and args.eval_games > 0):
            return
        ev = trainer.evaluate(seed0=eval_seed, games_per_opp=args.eval_games)
        last_eval = ev
        el = time.time() - t0
        log(f"[eval] {tag}（{el / 60:.1f}min）  " +
            " ".join(f"{o}={ev[o]:.0%}" for o in args.eval_opponents) +
            f"  score={ev['score']:.3f}  loss={loss_ema}")
        if ev["score"] >= best_score:
            best_score = ev["score"]
            trainer.save(out / "ckpts" / "selfplay_best.pt",
                         {"steps": steps, "games": gi, "eval": ev, "params": n_params, "init": args.init})
        progress.update({"games": gi, "steps": steps, "elapsed_sec": round(time.time() - t0, 1),
                         "eval": {k: round(v, 4) for k, v in ev.items()},
                         "best_score": round(best_score, 4)})
        (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        if uploader.enabled:
            uploader.push(f"selfplay: eval@{steps} steps  " + " ".join(f"{o}={ev[o]:.0%}" for o in args.eval_opponents))

    def save_ckpt(tag: str = ""):
        el = time.time() - t0
        progress.update({
            "games": gi, "steps": steps, "decisions": total_dec, "timeouts": n_timeouts,
            "elapsed_sec": round(el, 1), "games_per_min": round(gi / max(el / 60.0, 1e-9), 2),
            "steps_per_min": round(steps / max(el / 60.0, 1e-9), 2),
            "selfplay_winrate": round(win_w / max(1, win_g), 4),
            "loss": round(loss_ema, 4) if loss_ema is not None else None,
            "eval": ({k: round(v, 4) for k, v in last_eval.items()} if last_eval else None),
            "best_score": round(best_score, 4) if best_score >= 0 else None,
            "infer": infer_stats(),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        ckpt_path = out / "ckpts" / f"ckpt_step_{steps:06d}.pt"
        trainer.save(ckpt_path, dict(progress, fp16=True))
        (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        mb = ckpt_path.stat().st_size / 1e6
        log(f"[ckpt] {steps}/{args.steps} 步 → {ckpt_path.name}（{mb:.1f} MB, fp16）  "
            f"{progress['steps_per_min']} 步/min  已用 {el:.0f}s  loss={progress['loss']} {tag}")
        if uploader.enabled:
            uploader.push(f"selfplay: {steps}/{args.steps} steps  loss={progress['loss']}  "
                          f"eval={last_eval}  {progress['steps_per_min']} steps/min")

    def budget_left() -> bool:
        if args.steps and steps >= args.steps:
            return False
        if args.minutes and (time.time() - t0) / 60.0 >= args.minutes:
            log(f"[stop] 保险时间上限 {args.minutes} 分钟到（已打 {gi} 局，{steps}/{args.steps} 步）")
            return False
        if args.max_games and gi >= args.max_games:
            return False
        return True

    # ---- 双卡流水线：采样卡上一个集中批量推理服务 + N 个 CPU 采样 worker；训练卡上主进程更新 ----
    procs, q, ver, stop_ev, wpath = [], None, None, None, None
    req_q, reply_qs, server_proc = None, [], None
    if args.workers and args.workers > 0:
        ctx = mp.get_context("spawn")
        q = ctx.Queue(maxsize=max(1, int(args.queue_size)))
        req_q = ctx.Queue()                     # 请求：worker → 采样卡推理服务
        reply_qs = [ctx.Queue() for _ in range(args.workers)]  # 每 worker 一条独立回复队列
        ver = ctx.Value("i", 1)
        stop_ev = ctx.Event()
        stats = ctx.Array("d", [0.0] * 6, lock=False)
        wpath = str(out / "weights_sync.pt")
        # 先写一份初始权重，采样卡上的服务进程启动后会先加载它，再等 worker 请求
        torch.save({k: v.detach().cpu().float() for k, v in trainer.model.state_dict().items()}, wpath)
        server_proc = ctx.Process(
            target=batch_infer_server_main,
            args=(trainer.cfg, sample_device, req_q, reply_qs, ver, wpath, stop_ev,
                  int(args.infer_batch), float(args.infer_timeout_ms), stats, 200),
            daemon=True)
        server_proc.start()
        wargs = argparse.Namespace(**vars(args))
        for w in range(args.workers):
            proc = ctx.Process(
                target=_worker_main,
                args=(w, wargs, q, req_q, reply_qs[w], stop_ev),
                daemon=True)
            proc.start()
            procs.append(proc)
        time.sleep(0.2)
        if server_proc.exitcode is not None:
            stop_ev.set()
            for p in procs:
                p.terminate()
            raise SystemExit(f"采样卡批量推理服务启动失败（exitcode={server_proc.exitcode}）")
        log(f"[并行] {args.workers} 个 CPU 采样 worker + 采样卡 {sample_device} 上的集中批量推理服务"
            f"（最大 batch={args.infer_batch}，攒批 {args.infer_timeout_ms}ms）+ 训练进程在 {device}")

    last_sync = steps
    try:
        while budget_left():
            if q is not None:
                item = None
                while budget_left():
                    try:
                        item = q.get(timeout=5.0)
                        break
                    except queue_mod.Empty:
                        if all(not p.is_alive() for p in procs):
                            log("[并行] 所有采样进程已退出")
                            break
                        if server_proc is not None and not server_proc.is_alive():
                            log(f"[并行] 采样卡推理服务意外退出（exitcode={server_proc.exitcode}）")
                            break
                if item is None:
                    break
                records, n_learner, learner_won, timeout = item
                gi += 1
            else:
                gi += 1
                records, n_learner, learner_won, timeout = trainer.selfplay_game(rng, seed=args.seed * 1000003 + gi)
            if timeout:
                n_timeouts += 1
            if not records:
                continue
            total_dec += len(records)
            win_g += 1
            win_w += 1 if learner_won else 0

            # 这一步的训练样本 = 本局决策 + 从旧局回放池抽 --replay-sample 条，打乱后按 --batch 拆成若干步
            batch_recs = list(records)
            older = [r for g in replay for r in g]
            if older and args.replay_sample > 0:
                k = min(args.replay_sample, len(older))
                batch_recs += rng.sample(older, k)
            replay.append(records)
            rng.shuffle(batch_recs)

            for off in range(0, len(batch_recs), max(1, args.batch)):
                if not budget_left():
                    break
                st = trainer.update(batch_recs[off:off + args.batch])
                steps += 1
                if not st.get("skipped"):
                    loss_ema = st["loss"] if loss_ema is None else 0.98 * loss_ema + 0.02 * st["loss"]
                if args.log_every and steps % args.log_every == 0:
                    el = time.time() - t0
                    ist = infer_stats()
                    extra = (f"  采样卡批均={ist['avg_batch']:.1f} 最大={ist['max_batch']} "
                             f"前向均={ist['avg_batch_ms']:.2f}ms") if ist else ""
                    log(f"[step {steps}/{args.steps}] {steps / max(el / 60.0, 1e-9):.1f} 步/min  已打 {gi} 局  "
                        f"决策/局≈{total_dec / max(1, gi):.1f}  超时={n_timeouts}  loss={loss_ema}  "
                        f"已用 {el / 60:.1f}min{extra}")
                if args.eval_every and steps % args.eval_every == 0:
                    eval_and_save(f"{steps} 步后", args.seed + 1000 + steps)
                if args.ckpt_every and steps % args.ckpt_every == 0:
                    save_ckpt()

                if procs and args.sync_every and steps - last_sync >= args.sync_every:
                    tmp = wpath + ".tmp"
                    torch.save({k: v.detach().cpu().float() for k, v in trainer.model.state_dict().items()}, tmp)
                    os.replace(tmp, wpath)
                    ver.value += 1
                    last_sync = steps
    finally:
        if procs or server_proc is not None:
            if stop_ev is not None:
                stop_ev.set()
            for proc in procs:
                proc.join(timeout=20)
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
            # worker 都退出后再告诉采样卡推理服务收尾，避免还有等待回复的 worker 挂死
            if req_q is not None:
                try:
                    req_q.put(None, timeout=3.0)
                except Exception:  # noqa: BLE001
                    try:
                        req_q.put_nowait(None)
                    except Exception:  # noqa: BLE001
                        pass
            if server_proc is not None:
                server_proc.join(timeout=10)
                if server_proc.is_alive():
                    server_proc.terminate()

    # ---- 收尾 ----
    el = time.time() - t0
    if steps > 0:
        eval_and_save("最终评估", args.seed + 99999)
    progress.update({
        "status": "done", "games": gi, "steps": steps, "decisions": total_dec, "timeouts": n_timeouts,
        "elapsed_sec": round(el, 1), "games_per_min": round(gi / max(el / 60.0, 1e-9), 2),
        "steps_per_min": round(steps / max(el / 60.0, 1e-9), 2),
        "selfplay_winrate": round(win_w / max(1, win_g), 4),
        "loss": round(loss_ema, 4) if loss_ema is not None else None,
        "eval": ({k: round(v, 4) for k, v in last_eval.items()} if last_eval else None),
        "best_score": round(best_score, 4) if best_score >= 0 else None,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    trainer.save(out / "ckpts" / f"ckpt_step_{steps:06d}.pt", dict(progress, fp16=True))
    (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[完成] 共 {steps}/{args.steps} 步、{gi} 局（超时 {n_timeouts}），{total_dec} 条决策，"
        f"用时 {el / 60:.1f} 分钟，{progress['steps_per_min']} 步/min  最终 eval={last_eval}")
    if uploader.enabled:
        uploader.push(f"selfplay: DONE {steps}/{args.steps} steps  {el / 60:.1f} min  eval={last_eval}")
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
