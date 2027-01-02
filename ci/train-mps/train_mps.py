#!/usr/bin/env python3
"""星穹牌局 ·「贫穷变体」10M 参数魔鬼训练脚本 —— PyTorch + Apple MPS（macOS-15 GitHub Actions runner）。

- 数据：ci/train-mps/data/*.npz（贫穷变体 13,012 条决策示范；state_dim=1148, n_teams=12）
- 模型：ActionScorerV2（d=384, layers=5, hidden=512, heads=8, n_teams=12 → 9,977,090 参数 ≈ 10M）
- 训练：与 ai/train.py::train_epochs 相同的 BC 损失（5 选 1 交叉熵 + 0.5×价值 BCE），AdamW + 梯度裁剪，
        但改为「按步数」训练：随机采样 batch，共 --steps 步（默认 10000）。
- 进度：每 --ckpt-every 步（默认 500）保存 float16 权重 ckpt 到 --out/ckpts/ckpt_step_XXXXXX.pt，
        并把 ckpts/ + progress.json + train.log 提交推送到 GitHub 分支（--upload-branch），
        这样在 GitHub 上每 500 步就能看到一个新的 ckpt 和当前速度。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import ActionScorerV2  # noqa: E402


# ----------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------
KEYS = ("state", "act", "char", "negs", "negc", "weight", "value", "hand_ids", "hand_feats")


def load_data(data_dir: Path, device: str) -> dict:
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"没有数据文件: {data_dir}")
    acc: dict[str, list] = {k: [] for k in KEYS}
    for p in files:
        with np.load(p) as z:
            for k in KEYS:
                acc[k].append(z[k])
    cat = {k: np.concatenate(v) for k, v in acc.items()}
    d = {
        "state": torch.from_numpy(cat["state"]).float(),
        "act": torch.from_numpy(cat["act"]).float(),
        "char": torch.from_numpy(cat["char"]).long(),
        "negs": torch.from_numpy(cat["negs"]).float(),
        "negc": torch.from_numpy(cat["negc"]).long(),
        "weight": torch.from_numpy(cat["weight"]).float(),
        "value": torch.from_numpy(cat["value"]).float(),
        "hand_ids": torch.from_numpy(cat["hand_ids"]).long(),
        "hand_feats": torch.from_numpy(cat["hand_feats"]).float(),
    }
    return {k: v.to(device) for k, v in d.items()}


# ----------------------------------------------------------------------
# 训练一步
# ----------------------------------------------------------------------
def train_step(model, opt, d, idx, value_w: float, grad_clip: float):
    st = d["state"][idx]
    a = d["act"][idx]
    c = d["char"][idx]
    negs = d["negs"][idx]
    negc = d["negc"][idx]
    b, m, _ = negs.shape
    act_all = torch.cat([a.unsqueeze(1), negs], dim=1)        # [B,1+M,A]
    char_all = torch.cat([c.unsqueeze(1), negc], dim=1)       # [B,1+M]

    emb = model.encode_state(st, d["hand_ids"][idx], d["hand_feats"][idx])   # [B,d]
    emb_rep = emb.unsqueeze(1).expand(b, m + 1, -1).reshape(b * (m + 1), -1)
    scores = model.score(emb_rep, act_all.reshape(b * (m + 1), -1), char_all.reshape(-1))
    scores = scores.reshape(b, m + 1)

    w = d["weight"][idx]
    y = d["value"][idx]
    logp = torch.log_softmax(scores, dim=1)
    loss_ce = -(logp[:, 0] * w).sum() / w.sum().clamp(min=1e-6)
    v = model.value(emb)
    loss_v = F.binary_cross_entropy_with_logits(v, y, weight=w)
    loss = loss_ce + value_w * loss_v

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    acc = (scores.argmax(dim=1) == 0).float().mean()
    return float(loss_ce.detach()), float(loss_v.detach()), float(acc.detach())


# ----------------------------------------------------------------------
# 上传（把 --out 目录里的 ckpt / progress.json / train.log 推到 GitHub 分支）
# ----------------------------------------------------------------------
class Uploader:
    def __init__(self, out_dir: Path, branch: str, enabled: bool = True):
        self.out_dir = out_dir
        self.branch = branch
        self.enabled = enabled and bool(branch)
        self.ok = True
        self.last_error = ""
        if not self.enabled:
            return
        repo = os.environ.get("GITHUB_REPO", "")
        token = os.environ.get("GH_TOKEN", "") or os.environ.get("GITHUB_TOKEN", "")
        if not repo or not token:
            print("[upload] 未设置 GITHUB_REPO / GH_TOKEN，跳过上传", flush=True)
            self.enabled = False
            return
        self.remote = f"https://x-access-token:{token}@github.com/{repo}.git"
        self._git(["init", "-q"])
        self._git(["config", "user.name", "ci-bot"])
        self._git(["config", "user.email", "ci-bot@users.noreply.github.com"])
        self._git(["remote", "add", "origin", self.remote])
        head = subprocess.run(["git", "ls-remote", "--heads", "origin", branch], cwd=str(out_dir),
                              capture_output=True, text=True, timeout=60)
        if head.returncode == 0 and head.stdout.strip():
            self._git(["fetch", "-q", "origin", branch], timeout=120)
            self._git(["checkout", "-q", "-f", "-B", branch, "FETCH_HEAD"])
            print(f"[upload] 已接上已有分支 {branch}", flush=True)
        else:
            self._git(["checkout", "-q", "--orphan", branch])
            self._git(["reset", "-q"])   # 清空暂存（保留工作区文件）
            print(f"[upload] 新建孤儿分支 {branch}", flush=True)

    def _git(self, args: list[str], timeout: int = 300):
        r = subprocess.run(["git", *args], cwd=str(self.out_dir), capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            # 不把带 token 的 URL 打出来
            err = (r.stderr or "").replace(self.__dict__.get("remote", ""), "<remote>")
            raise RuntimeError(f"git {' '.join(args[:2])} failed: {err[-500:]}")
        return r

    def push(self, msg: str) -> bool:
        if not self.enabled:
            return False
        try:
            self._git(["add", "-A"])
            r = subprocess.run(["git", "commit", "-q", "-m", msg], cwd=str(self.out_dir),
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0 and "nothing to commit" not in (r.stdout + r.stderr):
                # 可能是首次空提交问题，忽略「无改动」
                pass
            for attempt in range(1, 5):
                try:
                    self._git(["push", "-q", "origin", f"HEAD:refs/heads/{self.branch}"], timeout=600)
                    print(f"[upload] 推送成功（{msg}）", flush=True)
                    self.ok = True
                    return True
                except Exception as e:  # noqa: BLE001
                    self.last_error = str(e)[-300:]
                    print(f"[upload] 第 {attempt} 次推送失败：{self.last_error}", flush=True)
                    # 远端有新提交 → 拉下来 rebase 后重试
                    try:
                        self._git(["fetch", "-q", "origin", self.branch], timeout=120)
                        self._git(["rebase", "FETCH_HEAD"], timeout=120)
                    except Exception as e2:  # noqa: BLE001
                        print(f"[upload] rebase 失败：{str(e2)[-200:]}", flush=True)
                        try:
                            self._git(["rebase", "--abort"])
                        except Exception:  # noqa: BLE001
                            pass
                    time.sleep(3 * attempt)
        except Exception as e:  # noqa: BLE001
            self.last_error = str(e)[-300:]
            print(f"[upload] 失败：{self.last_error}", flush=True)
            self.ok = False
        return False


# ----------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default="train-out")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--value-w", type=float, default=0.5)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--n-teams", type=int, default=12)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--upload-branch", default="")
    ap.add_argument("--device", default="auto", help="auto/cpu/mps/cuda/cuda:0/cuda:1（CUDA 可用于双 T4 的第二张卡做 BC 训练）")
    ap.add_argument("--stop-after", type=int, default=0, help="调试用：只跑到指定步数就停")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    (out / "ckpts").mkdir(parents=True, exist_ok=True)

    # ---- 设备 ----
    has_cuda = bool(torch.cuda.is_available())
    if args.device == "auto":
        if has_cuda:
            device = "cuda:0"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = str(args.device)
        if device.startswith("cuda"):
            if not has_cuda:
                raise SystemExit("CUDA 不可用")
            if ":" not in device:
                device = "cuda:0"
            if (torch.device(device).index or 0) >= torch.cuda.device_count():
                raise SystemExit(f"训练卡 {device} 不存在（可见 CUDA 卡数={torch.cuda.device_count()}）")
        elif device == "mps":
            if not torch.backends.mps.is_available():
                raise SystemExit("MPS 不可用")
        elif device != "cpu":
            raise SystemExit(f"不认识的设备：{device}")
    if str(device).startswith("cuda"):
        torch.cuda.set_device(int(torch.device(device).index or 0))
    print(f"[训练] torch {torch.__version__}  device={device}  cuda_available={has_cuda} "
          f"n_gpu={torch.cuda.device_count() if has_cuda else 0}  "
          f"mps_built={torch.backends.mps.is_built()} mps_available={torch.backends.mps.is_available()}", flush=True)

    log_path = out / "train.log"
    log_f = open(log_path, "a")

    def log(msg: str):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    # ---- 数据 ----
    d = load_data(Path(args.data), device)
    n = int(d["state"].shape[0])
    state_dim = int(d["state"].shape[1])
    act_dim = int(d["act"].shape[1])
    n_chars = int(max(d["char"].max().item(), d["negc"].max().item(),
                      d["hand_ids"].max().item())) + 1
    n_chars = max(n_chars, 100)
    log(f"[数据] 样本 {n}  state_dim={state_dim}  act_dim={act_dim}  n_chars={n_chars}")

    # ---- 模型 ----
    torch.manual_seed(args.seed)
    cfg = dict(state_dim=state_dim, act_dim=act_dim, n_chars=n_chars, d=args.d,
               layers=args.layers, hidden=args.hidden, heads=args.heads, n_teams=args.n_teams)
    save_cfg = dict(cfg, arch=2)
    model = ActionScorerV2(**cfg).to(device)
    n_params = model.n_params()
    log(f"[模型] ActionScorerV2 {cfg}  参数 {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr * args.min_lr_ratio)

    if device == "mps":
        # 先编译/预热一次，避免第一步的编译时间干扰速度统计
        warm_idx = torch.arange(min(args.batch, n), device=device)
        train_step(model, opt, d, warm_idx, args.value_w, args.grad_clip)
        torch.mps.synchronize()
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            pass
        # 重置优化器状态，预热不计入训练
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps, eta_min=args.lr * args.min_lr_ratio)

    uploader = Uploader(out, args.upload_branch)
    progress = {
        "status": "running", "device": device, "torch": torch.__version__,
        "params": n_params, "samples": n, "cfg": cfg,
        "steps_target": args.steps, "batch": args.batch, "lr": args.lr,
        "ckpt_every": args.ckpt_every, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "step": 0, "elapsed_sec": 0.0, "step_per_sec": 0.0,
        "loss_ce": None, "loss_v": None, "top1": None,
    }
    (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2))

    gen = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    total_steps = args.steps if not args.stop_after else min(args.steps, args.stop_after)

    t_start = time.time()
    t_window = time.time()
    win_steps = 0
    ema = {"ce": None, "v": None, "acc": None}
    model.train()
    log(f"[训练] 开始：{total_steps} 步，batch={args.batch}，每 {args.ckpt_every} 步存 ckpt 并上传")

    for step in range(1, total_steps + 1):
        idx = torch.randint(0, n, (args.batch,), generator=gen).to(device)
        ce, lv, acc = train_step(model, opt, d, idx, args.value_w, args.grad_clip)
        sched.step()
        if device == "mps":
            torch.mps.synchronize()
        elif str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
        for k, val in (("ce", ce), ("v", lv), ("acc", acc)):
            ema[k] = val if ema[k] is None else 0.98 * ema[k] + 0.02 * val
        win_steps += 1

        if step % args.log_every == 0 or step == total_steps:
            elapsed = time.time() - t_start
            log(f"step {step:6d}/{total_steps}  ce {ema['ce']:.4f}  v {ema['v']:.4f}  top1 {ema['acc']:.3f}  "
                f"lr {sched.get_last_lr()[0]:.2e}  elapsed {elapsed:.1f}s  {step / elapsed:.2f} step/s")

        if step % args.ckpt_every == 0 or step == total_steps:
            elapsed = time.time() - t_start
            progress.update({
                "step": step, "elapsed_sec": round(elapsed, 1),
                "step_per_sec": round(step / elapsed, 3),
                "loss_ce": round(ema["ce"], 5) if ema["ce"] is not None else None,
                "loss_v": round(ema["v"], 5) if ema["v"] is not None else None,
                "top1": round(ema["acc"], 4) if ema["acc"] is not None else None,
                "lr": sched.get_last_lr()[0],
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            meta = dict(progress, fp16=True)
            ckpt_path = out / "ckpts" / f"ckpt_step_{step:06d}.pt"
            sd = {k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()}
            torch.save({"cfg": save_cfg, "state_dict": sd, "fp16": True, "meta": meta}, ckpt_path)
            (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2))
            mb = ckpt_path.stat().st_size / 1e6
            log(f"[ckpt] step {step} → {ckpt_path.name} ({mb:.1f} MB, fp16)  "
                f"{progress['step_per_sec']} step/s  已用 {elapsed:.1f}s")
            if uploader.enabled:
                uploader.push(f"train mps: step {step}/{total_steps}  ce={progress['loss_ce']}  "
                              f"{progress['step_per_sec']} step/s")
            t_window = time.time()
            win_steps = 0

    elapsed = time.time() - t_start
    progress.update({
        "status": "done", "step": total_steps, "elapsed_sec": round(elapsed, 1),
        "step_per_sec": round(total_steps / elapsed, 3),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    (out / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2))
    log(f"[完成] {total_steps} 步，共 {elapsed:.1f}s，平均 {total_steps / elapsed:.2f} step/s")
    if uploader.enabled:
        uploader.push(f"train mps: DONE {total_steps}/{total_steps}  {progress['step_per_sec']} step/s")
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
