"""MLX 自博弈训练脚本（Apple Silicon / M4；纯 MLX，不需要 PyTorch）。

在 Mac 上只需要：
    pip install mlx
（纯 MLX + 标准库，**不需要 numpy**；特征化在 `ai/mlx_features.py` 里用 MLX 数组重写，权重存取用 mx.savez / mx.load。）
（项目里已随附由 `ai/mlx_convert.py` 从 `nn_v2_best.pt` 转好的起始权重 `ai/checkpoints/nn_v2_best_mlx.npz`）

它在做什么（单进程边打边学）：
  1. **自博弈采样**（2–6 人，一人一队）：每个座位以 --self-prob 的概率坐“Learner”（当前模型 + 探索：
     温度采样 + ε 均匀随机），其余座位按权重从 强/贪心/弱/随机 基准里抽（默认 strong:greedy:weak:random = 3:3:2:2）。
     所有 Learner 共享同一套权重（参数共享），记录它们的每次决策：状态 578 维、手牌 20×12、候选动作 [K,22]+角色索引、所选下标、座位号。
  2. **策略梯度（REINFORCE + 价值基线）**：终局后 Learner 座位赢=1 输=0，
       adv = 回报 − V(s)（基线 stop-grad）
       L_pi = −E[ log π(a|s) · adv ]，  L_v = E[(V(s) − 回报)²]，  −ent_coef · H(π)
     每次更新可再叠一份**示范锚定 BC 损失**（--bc-dir，默认自动找 ladder_v2 的 bc_data/bc_more 分片）：
     5 选 1（所选 + 4 个负样本）交叉熵，防止自博弈早期跑偏。
  3. **评估**：每 --eval-every 局用贪心策略（无探索）与 random/weak/greedy/strong 各打若干局 1v1（先后手轮换），
     记 winrate 与综合分 score、hard 分；按 hard 分（greedy 与 strong 的均值）保存 best.npz，同时存 latest.npz，
     日志追加到 <work-dir>/log.jsonl。
  4. **时间预算**：--minutes 到点自动收尾（例如睡前挂机：--minutes 480）。

常用命令（项目根目录下运行）：
    python3 -m ai.mlx_selfplay --games 2000 --eval-every 100 --eval-games 40
    python3 -m ai.mlx_selfplay --minutes 480 --work-dir ai/checkpoints/mlx_selfplay
    python3 -m ai.mlx_selfplay --fresh --games 500            # 从随机初始化开始练
    python3 -m ai.mlx_selfplay --no-bc --games 2000           # 纯自博弈，不挂 BC 锚定
    # 练完回 PyTorch 栈用（CLI/TUI 的 --ai nn:路径）：
    python3 -m ai.mlx_convert --to-torch ai/checkpoints/mlx_selfplay/best.npz -o ai/checkpoints/nn_mlx_best.pt
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

if __package__ in (None, ""):           # 允许 `python3 ai/mlx_selfplay.py` 直接跑
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx              # noqa: E402
import mlx.nn as nn                # noqa: E402
import mlx.optimizers as optim     # noqa: E402
from mlx.utils import tree_flatten, tree_map   # noqa: E402

from ai.arena import run_game                                   # noqa: E402
from ai.baselines import make_agent                             # noqa: E402
from ai.env import PolicyUI, enumerate_actions, execute_action  # noqa: E402
from ai.mlx_features import MLXFeatureSpec, collate_actions_mlx  # noqa: E402
from ai.mlx_model import MLXActionScorerV2, build_model         # noqa: E402
from engine.assets import get_assets                           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE_WEIGHTS = {"strong": 3.0, "greedy": 3.0, "weak": 2.0, "random": 2.0}
BASE_PROBS = [BASE_WEIGHTS[k] for k in ("strong", "greedy", "weak", "random")]
OPPONENTS = ("random", "weak", "greedy", "strong")
DEFAULT_BC_DIRS = ("ai/checkpoints/ladder_v2/bc_data", "ai/checkpoints/ladder_v2/bc_more")


# ----------------------------------------------------------------------
# 神经网络控制器：用 MLX 模型给候选动作打分，可按温度采样 / ε 随机探索，并记录决策
# ----------------------------------------------------------------------
class MLXAgent:
    name = "mlx"
    ui_mode = "smart"

    def __init__(self, model: MLXActionScorerV2, spec: MLXFeatureSpec, rng: random.Random,
                 eps: float = 0.0, temperature: float = 0.0, seat: int | None = None,
                 records: list | None = None):
        self.model = model
        self.spec = spec
        self.rng = rng
        self.eps = eps
        self.temperature = temperature
        self.seat = seat
        self.records = records

    def scores(self, game, team, actions):
        """返回 (scores: python list[float], acts, a mx[K,22], c mx[K], f dict)。"""
        f = self.spec.encode_full(game, team.tid)
        a, c, acts = collate_actions_mlx(self.spec, game, team, actions)
        emb = self.model.encode_state(f["state"][None], f["hand_ids"][None], f["hand_feats"][None])[0]
        sc = self.model.score_candidates(emb, a, c)
        sc_list = [float(v) for v in sc.tolist()]
        return sc_list, acts, a, c, f

    def _decide(self, game, team, actions):
        sc, acts, a, c, f = self.scores(game, team, actions)
        k = len(acts)
        if self.eps > 0.0 and self.rng.random() < self.eps:
            idx = self.rng.randrange(k)
        elif self.temperature and self.temperature > 0.0:
            hi = max(sc)
            p = [math.exp((v - hi) / self.temperature) for v in sc]
            idx = self.rng.choices(range(k), weights=p)[0]
        else:
            idx = max(range(k), key=sc.__getitem__)
        rec = None
        if self.records is not None:
            rec = {"state": f["state"], "hand_ids": f["hand_ids"], "hand_feats": f["hand_feats"],
                   "act": a, "char": c, "chosen": idx, "seat": self.seat}
        return acts[idx], rec

    def play(self, game, team) -> None:
        base_ui = game.ui
        game.ui = PolicyUI(base_ui, self.rng, mode=self.ui_mode, team_tid=team.tid)
        try:
            guard = 0
            while team.alive and not game.game_over and guard < 100:
                guard += 1
                actions = enumerate_actions(game, team)
                if not actions:
                    break
                act, rec = self._decide(game, team, actions)
                if rec is not None:
                    self.records.append(rec)
                if act is None:
                    break
                if not execute_action(game, team, act):
                    break
        finally:
            game.ui = base_ui

    def __call__(self, game, team) -> None:
        self.play(game, team)


# ----------------------------------------------------------------------
# 示范锚定 BC 数据（复用 ladder_v2 的 npz 分片，格式见 ai/collect.py）
# ----------------------------------------------------------------------
class BCReplay:
    KEYS = ("state", "act", "char", "hand_ids", "hand_feats", "negs", "negc", "weight", "value")

    def __init__(self, dirs: list[str], batch: int = 512, seed: int = 0):
        files: list[Path] = []
        for d in dirs:
            p = Path(d)
            if p.is_dir():
                files.extend(sorted(p.glob("*.npz")))
        if not files:
            raise FileNotFoundError(f"BC 分片不存在: {dirs}")
        parts = {k: [] for k in self.KEYS}
        for fp in files:
            z = mx.load(str(fp))                      # mx.load 直接读 npz，不需要 numpy
            for k in self.KEYS:
                if k in z:
                    parts[k].append(z[k])
        self.data = {k: mx.concatenate(v, axis=0) for k, v in parts.items()}
        mx.eval(*self.data.values())
        self.n = int(self.data["state"].shape[0])
        self.batch = batch
        self.rng = random.Random(seed)
        self.files = [str(f) for f in files]

    def sample(self) -> dict:
        b = min(self.batch, self.n)
        idx = mx.array([self.rng.randrange(self.n) for _ in range(b)], dtype=mx.int32)
        d = self.data
        act = mx.concatenate([d["act"][idx][:, None, :], d["negs"][idx]], axis=1).astype(mx.float32)
        char = mx.concatenate([d["char"][idx][:, None], d["negc"][idx]], axis=1).astype(mx.int32)
        return dict(state=d["state"][idx].astype(mx.float32),
                    hand_ids=d["hand_ids"][idx].astype(mx.int32),
                    hand_feats=d["hand_feats"][idx].astype(mx.float32),
                    act=act, char=char,
                    weight=d["weight"][idx].astype(mx.float32),
                    value=d["value"][idx].astype(mx.float32))


def build_rl_batch(records: list[dict], act_dim: int = 22) -> dict:
    """把一局/几局的决策记录整理成定长张量（候选数 K 按批次内最大值补零 + mask）。纯 MLX 实现。"""
    kmax = max(r["act"].shape[0] for r in records)
    acts, chars, masks = [], [], []
    chosen, ret = [], []
    for r in records:
        a, c = r["act"], r["char"]
        k = a.shape[0]
        pad = kmax - k
        if pad > 0:
            a = mx.concatenate([a, mx.zeros((pad, act_dim), dtype=mx.float32)], axis=0)
            c = mx.concatenate([c, mx.zeros((pad,), dtype=mx.int32)], axis=0)
            m = mx.concatenate([mx.ones((k,), dtype=mx.float32), mx.zeros((pad,), dtype=mx.float32)], axis=0)
        else:
            m = mx.ones((k,), dtype=mx.float32)
        acts.append(a)
        chars.append(c)
        masks.append(m)
        chosen.append(r["chosen"])
        ret.append(r["ret"])
    return dict(state=mx.stack([r["state"] for r in records]),
                hand_ids=mx.stack([r["hand_ids"] for r in records]),
                hand_feats=mx.stack([r["hand_feats"] for r in records]),
                act=mx.stack(acts), char=mx.stack(chars), mask=mx.stack(masks),
                chosen=mx.array(chosen, dtype=mx.int32),
                ret=mx.array(ret, dtype=mx.float32))


# ----------------------------------------------------------------------
# 训练器
# ----------------------------------------------------------------------
class SelfPlayTrainer:
    def __init__(self, args):
        self.args = args
        self.spec = MLXFeatureSpec(get_assets())
        self.model = build_model()
        self.model.load_npz(args.init) if args.init else None
        self.opt = optim.Adam(learning_rate=args.lr, bias_correction=True)
        self.bc = BCReplay(args.bc_dirs, batch=args.bc_batch, seed=args.seed + 7) if args.bc_dirs else None

    # ---- 采样一局自博弈 ----
    def selfplay_game(self, rng: random.Random, seed: int) -> tuple[list[dict], int, bool]:
        args = self.args
        n_teams = rng.randint(args.teams[0], args.teams[1])
        records: list[dict] = []
        is_learner = [rng.random() < args.self_prob for _ in range(n_teams)]
        if not any(is_learner):
            is_learner[rng.randrange(n_teams)] = True
        controllers = []
        for seat in range(n_teams):
            if is_learner[seat]:
                controllers.append(MLXAgent(self.model, self.spec, random.Random(rng.randrange(1 << 30)),
                                            eps=args.eps, temperature=args.temp, seat=seat, records=records))
            else:
                tp = rng.choices(["strong", "greedy", "weak", "random"], weights=BASE_PROBS)[0]
                controllers.append(make_agent(tp, seed=rng.randrange(1 << 30)))
        game = run_game(controllers, seed=seed)
        winner = game.winner.tid if game.winner is not None else -1
        for rec in records:
            rec["ret"] = 1.0 if rec["seat"] == winner else 0.0
        return records, sum(is_learner), (winner in [i for i, x in enumerate(is_learner) if x])

    # ---- 损失（RL + 可选 BC 锚定） ----
    def _rl_loss(self, model, batch):
        emb = model.encode_state(batch["state"], batch["hand_ids"], batch["hand_feats"])   # [N,d]
        v = model.value(emb)                                                                # [N]
        n, k = batch["mask"].shape
        e = mx.broadcast_to(emb[:, None, :], (n, k, model.d)).reshape(n * k, model.d)
        scores = model.score(e, batch["act"].reshape(n * k, -1), batch["char"].reshape(n * k)).reshape(n, k)
        valid = batch["mask"] > 0.5
        scores = mx.where(valid, scores, mx.array(-1e9, dtype=scores.dtype))
        logp = scores - mx.logsumexp(scores, axis=1, keepdims=True)                        # [N,k]
        chosen_lp = mx.take_along_axis(logp, batch["chosen"][:, None], axis=1)[:, 0]       # [N]
        adv = mx.stop_gradient(batch["ret"] - v)
        pi_loss = -mx.mean(chosen_lp * adv)
        v_loss = mx.mean((v - batch["ret"]) ** 2)
        probs = mx.softmax(scores, axis=1)
        entropy = -mx.sum(mx.where(valid, probs * logp, mx.zeros_like(logp)), axis=1)
        return pi_loss + self.args.value_coef * v_loss - self.args.ent_coef * mx.mean(entropy)

    def _bc_loss(self, model, bc):
        emb = model.encode_state(bc["state"], bc["hand_ids"], bc["hand_feats"])
        n = emb.shape[0]
        k = bc["act"].shape[1]
        e = mx.broadcast_to(emb[:, None, :], (n, k, model.d)).reshape(n * k, model.d)
        scores = model.score(e, bc["act"].reshape(n * k, -1), bc["char"].reshape(n * k)).reshape(n, k)
        logp = scores - mx.logsumexp(scores, axis=1, keepdims=True)
        ce = -logp[:, 0]
        v = model.value(emb)
        w = bc["weight"]
        return mx.sum(w * (ce + 0.5 * (v - bc["value"]) ** 2)) / (mx.sum(w) + 1e-6)

    def _loss_fn(self, model, batch, bc):
        loss = self._rl_loss(model, batch)
        if bc is not None:
            loss = loss + self.args.bc_coef * self._bc_loss(model, bc)
        return loss

    def update(self, batch: dict) -> float:
        bc = self.bc.sample() if self.bc is not None else None
        loss, grads = nn.value_and_grad(self.model, self._loss_fn)(self.model, batch, bc)
        # 全局梯度范数裁剪 1.0
        total = None
        for _, g in tree_flatten(grads):
            s = mx.sum(g * g)
            total = s if total is None else total + s
        scale = mx.minimum(1.0, 1.0 / (mx.sqrt(total) + 1e-6))
        grads = tree_map(lambda g: g * scale, grads)
        self.opt.update(self.model, grads)
        mx.eval(self.model.parameters(), self.opt.state)
        return float(loss)

    # ---- 评估（贪心 1v1，先手/后手轮换） ----
    def evaluate(self, seed0: int, games_per_opp: int) -> dict:
        rng = random.Random(seed0)
        res = {}
        for oi, opp in enumerate(OPPONENTS):
            wins = 0
            for g in range(games_per_opp):
                seat = g % 2
                me = MLXAgent(self.model, self.spec, rng, eps=0.0, temperature=0.0, seat=seat)
                other = make_agent(opp, seed=rng.randrange(1 << 30))
                controllers = [me, other] if seat == 0 else [other, me]
                game = run_game(controllers, seed=seed0 * 100000 + oi * 1000 + g)
                if game.winner is not None and game.winner.tid == seat:
                    wins += 1
            res[opp] = wins / max(1, games_per_opp)
        res["score"] = sum(res[o] for o in OPPONENTS) / len(OPPONENTS)
        res["hard"] = (res["greedy"] + res["strong"]) / 2.0
        return res

    def save(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        n = self.model.save_npz(str(path))
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"  [save] {path}（{n:,} 参数）", flush=True)


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MLX 自博弈训练（Apple Silicon / M4）")
    ap.add_argument("--work-dir", default="ai/checkpoints/mlx_selfplay")
    ap.add_argument("--init", default=None, help="起始权重 npz（默认：ai/checkpoints/nn_v2_best_mlx.npz 若存在）")
    ap.add_argument("--fresh", action="store_true", help="随机初始化（忽略已有权重）")
    ap.add_argument("--games", type=int, default=2000, help="自博弈局数（--minutes 优先）")
    ap.add_argument("--minutes", type=float, default=0.0, help="时间预算（分钟），0=不限")
    ap.add_argument("--teams", default="2-6", help="每局人数范围，如 2-6")
    ap.add_argument("--self-prob", type=float, default=0.7, help="每个座位坐 Learner 的概率")
    ap.add_argument("--eps", type=float, default=0.06, help="Learner 探索：ε 均匀随机概率")
    ap.add_argument("--temp", type=float, default=1.0, help="Learner 探索：softmax 采样温度（0=贪心）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--update-every", type=int, default=1, help="每 N 局更新一次")
    ap.add_argument("--replay-games", type=int, default=20, help="最近多少局留在回放池")
    ap.add_argument("--replay-sample", type=int, default=128, help="每次更新从回放池旧局里再抽多少条决策")
    ap.add_argument("--bc-dirs", nargs="*", default=None, help="BC 锚定分片目录（默认自动找 ladder_v2 的 bc_data/bc_more）")
    ap.add_argument("--no-bc", action="store_true", help="关闭 BC 锚定")
    ap.add_argument("--bc-coef", type=float, default=0.15)
    ap.add_argument("--bc-batch", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-games", type=int, default=40, help="每次评估总对局数（四家平分）")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args(argv)

    teams = [int(x) for x in str(args.teams).split("-")]
    args.teams = (min(teams), max(teams)) if len(teams) == 2 else (teams[0], teams[0])

    if args.fresh:
        args.init = None
    elif args.init is None:
        cand = ROOT / "ai/checkpoints/nn_v2_best_mlx.npz"
        args.init = str(cand) if cand.exists() else None
    if args.init and not Path(args.init).exists():
        raise FileNotFoundError(args.init)

    if args.no_bc:
        args.bc_dirs = []
    elif args.bc_dirs is None:
        args.bc_dirs = [str(ROOT / d) for d in DEFAULT_BC_DIRS if (ROOT / d).is_dir()]

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    trainer = SelfPlayTrainer(args)
    n_params = trainer.model.n_params()
    print(f"[mlx] device={mx.default_device()} params={n_params:,} init={args.init or 'random'} "
          f"bc={'on(' + str(trainer.bc.n if trainer.bc else 0) + ')' if trainer.bc else 'off'}",
          flush=True)

    rng = random.Random(args.seed)
    log_path = work / "log.jsonl"
    replay: deque[list[dict]] = deque(maxlen=max(1, args.replay_games))
    window_wins, window_games = 0, 0
    best_hard = -1.0
    t0 = time.time()
    loss_ema = None
    last_eval = None
    total_decisions = 0

    def evaluate_and_log(gi: int, reason: str = "eval"):
        nonlocal best_hard, last_eval
        per = max(1, args.eval_games // len(OPPONENTS))
        ev = trainer.evaluate(seed0=args.seed + 1000 + gi, games_per_opp=per)
        last_eval = ev
        entry = {"game": gi, "minutes": round((time.time() - t0) / 60, 2), "params": n_params,
                 "loss_ema": None if loss_ema is None else round(loss_ema, 4),
                 "selfplay_winrate": round(window_wins / max(1, window_games), 4),
                 "eval": {k: round(v, 4) for k, v in ev.items()}}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"[eval #{gi}] {reason}  1v1 winrate: " +
              " ".join(f"{k}={ev[k]:.0%}" for k in OPPONENTS) +
              f"  | score={ev['score']:.3f} hard={ev['hard']:.3f}  loss={entry['loss_ema']}", flush=True)
        meta = {"game": gi, "params": n_params, "eval": ev, "init": args.init}
        trainer.save(work / "latest.npz", meta)
        if ev["hard"] > best_hard:
            best_hard = ev["hard"]
            trainer.save(work / "best.npz", dict(meta, best=True))

    gi = 0
    try:
        while gi < args.games:
            if args.minutes and (time.time() - t0) / 60 >= args.minutes:
                print(f"[stop] 时间预算 {args.minutes} 分钟到，收尾保存", flush=True)
                break
            gi += 1
            records, n_learner, learner_won = trainer.selfplay_game(rng, seed=args.seed * 1000003 + gi)
            if records:
                replay.append(records)
                total_decisions += len(records)
                window_games += 1
                window_wins += 1 if learner_won else 0
            if gi % max(1, args.update_every) == 0 and replay:
                batch_recs = list(replay[-1]) if args.update_every == 1 else \
                    [r for g in list(replay)[-args.update_every:] for r in g]
                older = [g for g in list(replay)[:-args.update_every]]
                if older and args.replay_sample > 0:
                    pool = [r for g in older for r in g]
                    k = min(args.replay_sample, len(pool))
                    batch_recs = batch_recs + rng.sample(pool, k)
                if batch_recs:
                    loss = trainer.update(build_rl_batch(batch_recs))
                    loss_ema = loss if loss_ema is None else 0.98 * loss_ema + 0.02 * loss
            if args.eval_every and gi % args.eval_every == 0:
                evaluate_and_log(gi)
                window_wins, window_games = 0, 0
            if args.save_every and gi % args.save_every == 0:
                trainer.save(work / "latest.npz", {"game": gi, "params": n_params, "eval": last_eval})
            if gi % 10 == 0 or gi == 1:
                el = time.time() - t0
                wr = window_wins / max(1, window_games)
                eta = (el / gi) * (args.games - gi) / 60
                print(f"[game {gi}/{args.games}] {el / max(1, gi):.2f}s/局  自博弈胜率={wr:.0%}  "
                      f"决策/局≈{total_decisions / gi:.1f}  loss_ema={loss_ema if loss_ema is None else round(loss_ema, 4)}  "
                      f"eta={eta:.0f}min", flush=True)
    except KeyboardInterrupt:
        print("[stop] 手动中断（Ctrl-C），保存当前权重", flush=True)

    if gi > 0:
        evaluate_and_log(gi, reason="final")
    trainer.save(work / "final.npz", {"game": gi, "params": n_params, "eval": last_eval,
                                       "minutes": round((time.time() - t0) / 60, 2)})
    print(f"[done] 共 {gi} 局，{total_decisions} 条 Learner 决策，用时 {(time.time() - t0) / 60:.1f} 分钟；"
          f"best hard={best_hard:.3f}；权重在 {work}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())