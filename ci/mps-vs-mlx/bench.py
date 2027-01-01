#!/usr/bin/env python3
"""MPS (PyTorch) vs MLX (Apple Silicon GPU) 训练速度对比。

两边跑同一个 4.79M 参数 ActionScorerV2（真实结构：手牌 Transformer + 5 层队伍 Transformer + 打分/价值头），
同一批 numpy 生成的合成数据（B=256, K=8），同样的 REINFORCE + value 损失 + Adam + 梯度裁剪，
测 warmup 后的 step/s。
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

B, K, STEPS, WARMUP = 256, 8, 30, 3


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    state = rng.standard_normal((B, 578), dtype=np.float32)
    hand_ids = rng.integers(0, 100, (B, 20)).astype(np.int32)
    hand_feats = rng.standard_normal((B, 20, 12), dtype=np.float32)
    valid = (rng.random((B, 20)) > 0.3).astype(np.float32)
    valid[:, 0] = 1.0
    hand_feats[:, :, 0] = valid
    act = rng.standard_normal((B, K, 22), dtype=np.float32)
    ch = rng.integers(0, 100, (B, K)).astype(np.int32)
    chosen = rng.integers(0, K, (B,)).astype(np.int32)
    ret = (rng.random((B,)) > 0.5).astype(np.float32)
    return dict(state=state, hand_ids=hand_ids, hand_feats=hand_feats, act=act, ch=ch, chosen=chosen, ret=ret)


def bench_torch(dev, data):
    import torch
    from torch_model import ActionScorerV2

    torch.manual_seed(0)
    model = ActionScorerV2().to(dev)
    n_params = model.n_params()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    t = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in data.items()}
    d = model.cfg["d"]

    def sync():
        if dev == "mps":
            torch.mps.synchronize()

    def step():
        opt.zero_grad()
        e = model.encode_state(t["state"], t["hand_ids"], t["hand_feats"])
        s = e.unsqueeze(1).expand(B, K, d).reshape(B * K, d)
        scores = model.score(s, t["act"].reshape(B * K, 22), t["ch"].reshape(B * K)).reshape(B, K)
        v = model.value(e)
        logp = torch.log_softmax(scores, dim=-1)
        lp = logp.gather(1, t["chosen"][:, None])[:, 0]
        adv = (t["ret"] - v).detach()
        loss = -(lp * adv).mean() + ((v - t["ret"]) ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss

    for _ in range(WARMUP):
        step()
    sync()
    t0 = time.time()
    for _ in range(STEPS):
        loss = step()
    sync()
    dt = time.time() - t0
    print(f"[torch/{dev}] params={n_params} steps={STEPS} sec={dt:.3f} step/s={STEPS / dt:.2f} loss={float(loss):.4f}", flush=True)
    return STEPS / dt


def bench_mlx(which, data):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_model import MLXActionScorerV2

    dev = mx.gpu if which == "gpu" else mx.cpu
    try:
        mx.set_default_device(dev)
    except Exception as e:
        print(f"[mlx/{which}] set_default_device failed: {e!r}", flush=True)
    mx.random.seed(0)
    model = MLXActionScorerV2()
    mx.eval(model.parameters())
    n_params = model.n_params()
    opt = optim.Adam(learning_rate=1e-4)
    t = {k: mx.array(np.ascontiguousarray(v)) for k, v in data.items()}
    mx.eval(t)
    d = model.d

    def loss_fn(model, t):
        e = model.encode_state(t["state"], t["hand_ids"], t["hand_feats"])
        s = mx.broadcast_to(e[:, None, :], (B, K, d)).reshape(B * K, d)
        scores = model.score(s, mx.reshape(t["act"], (B * K, 22)), mx.reshape(t["ch"], (B * K,))).reshape(B, K)
        v = model.value(e)
        logp = nn.log_softmax(scores, axis=-1)
        lp = mx.take_along_axis(logp, t["chosen"][:, None], axis=1)[:, 0]
        adv = mx.stop_gradient(t["ret"] - v)
        return -mx.mean(lp * adv) + mx.mean((v - t["ret"]) ** 2)

    grad_fn = nn.value_and_grad(model, loss_fn)

    def step():
        loss, grads = grad_fn(model, t)
        sq = None
        for _, g in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(grads):
            s = mx.sum(g * g)
            sq = s if sq is None else sq + s
        scale = mx.minimum(1.0, 1.0 / (mx.sqrt(sq) + 1e-6))
        from mlx.utils import tree_map
        grads = tree_map(lambda g: g * scale, grads)
        opt.update(model, grads)
        mx.eval(loss, model.parameters(), opt.state)
        return loss

    for _ in range(WARMUP):
        step()
    t0 = time.time()
    for _ in range(STEPS):
        loss = step()
    dt = time.time() - t0
    print(f"[mlx/{which}] device={mx.default_device()} params={n_params} steps={STEPS} sec={dt:.3f} step/s={STEPS / dt:.2f} loss={float(loss):.4f}", flush=True)
    return STEPS / dt


def main():
    print(f"numpy {np.__version__}  B={B} K={K} steps={STEPS} warmup={WARMUP}", flush=True)
    data = make_data(0)
    speeds = {}
    for dev in ("cpu", "mps"):
        try:
            speeds[f"torch/{dev}"] = bench_torch(dev, data)
        except Exception as e:
            print(f"[torch/{dev}] FAILED: {e!r}", flush=True)
    for which in ("gpu", "cpu"):
        try:
            speeds[f"mlx/{which}"] = bench_mlx(which, data)
        except Exception as e:
            print(f"[mlx/{which}] FAILED: {e!r}", flush=True)
    print("---- summary (step/s) ----", flush=True)
    for k, v in speeds.items():
        print(f"{k:12s} {v:8.2f}", flush=True)
    if "torch/mps" in speeds and "mlx/gpu" in speeds:
        print(f"mlx/gpu vs torch/mps: {speeds['mlx/gpu'] / speeds['torch/mps']:.2f}x", flush=True)


if __name__ == "__main__":
    main()
