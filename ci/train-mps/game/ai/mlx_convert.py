"""PyTorch ↔ MLX 权重转换（仅 v2 `ActionScorerV2`）。

MLX 版模型定义在 `ai/mlx_model.py`（`MLXActionScorerV2`），参数名与这里写出的 npz 键名一一对应。

用法:
  # PyTorch checkpoint (.pt) → MLX 权重 (.npz)，并做数值一致性校验
  python3 -m ai.mlx_convert ai/checkpoints/nn_v2_best.pt -o ai/checkpoints/nn_v2_best_mlx.npz --verify

  # MLX 自博弈练出来的权重 (.npz) → PyTorch checkpoint (.pt)，给 CLI/TUI 的 `--ai nn:路径` 用
  python3 -m ai.mlx_convert --to-torch ai/checkpoints/mlx_selfplay/best.npz -o ai/checkpoints/nn_mlx_best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

V2_DEFAULTS = dict(state_dim=578, act_dim=22, n_chars=100, emb_dim=64, hand_slots=20, hand_feat=12,
                   hand_d=128, d=256, layers=5, heads=8, act_d=128, hidden=512, n_teams=6, global_dim=8)


# ----------------------------------------------------------------------
# 键名映射：torch state_dict ⇄ MLX 参数树（见 ai/mlx_model.py）
# ----------------------------------------------------------------------
def _conv_attn_t2m(get, out, src: str, dst: str) -> None:
    for k in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
        out[f"{dst}.{k}"] = get(f"{src}.{k}")
    w = get(f"{src}.self_attn.in_proj_weight")         # [3d, d]
    b = get(f"{src}.self_attn.in_proj_bias")           # [3d]
    d = w.shape[1]
    for i, nm in enumerate(("q", "k", "v")):
        out[f"{dst}.{nm}.weight"] = np.ascontiguousarray(w[i * d:(i + 1) * d])
        out[f"{dst}.{nm}.bias"] = np.ascontiguousarray(b[i * d:(i + 1) * d])
    out[f"{dst}.o.weight"] = get(f"{src}.self_attn.out_proj.weight")
    out[f"{dst}.o.bias"] = get(f"{src}.self_attn.out_proj.bias")
    out[f"{dst}.ff1.weight"] = get(f"{src}.linear1.weight")
    out[f"{dst}.ff1.bias"] = get(f"{src}.linear1.bias")
    out[f"{dst}.ff2.weight"] = get(f"{src}.linear2.weight")
    out[f"{dst}.ff2.bias"] = get(f"{src}.linear2.bias")


def _conv_attn_m2t(w, out, src: str, dst: str) -> None:
    for k in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
        out[f"{dst}.{k}"] = w[f"{src}.{k}"]
    d = w[f"{src}.q.weight"].shape[0]
    out[f"{dst}.self_attn.in_proj_weight"] = np.concatenate(
        [w[f"{src}.{nm}.weight"] for nm in ("q", "k", "v")], axis=0)
    out[f"{dst}.self_attn.in_proj_bias"] = np.concatenate(
        [w[f"{src}.{nm}.bias"] for nm in ("q", "k", "v")], axis=0)
    out[f"{dst}.self_attn.out_proj.weight"] = w[f"{src}.o.weight"]
    out[f"{dst}.self_attn.out_proj.bias"] = w[f"{src}.o.bias"]
    out[f"{dst}.linear1.weight"] = w[f"{src}.ff1.weight"]
    out[f"{dst}.linear1.bias"] = w[f"{src}.ff1.bias"]
    out[f"{dst}.linear2.weight"] = w[f"{src}.ff2.weight"]
    out[f"{dst}.linear2.bias"] = w[f"{src}.ff2.bias"]


def torch_to_mlx_state(sd: dict, cfg: dict) -> dict[str, np.ndarray]:
    """torch ActionScorerV2.state_dict() → {mlx_key: float32 ndarray}。"""
    if str(cfg.get("arch", 1)) not in ("2", "v2"):
        raise ValueError("只支持 v2 (ActionScorerV2) checkpoint，v1 是扁平 MLP 不在转换范围")

    def get(k: str) -> np.ndarray:
        v = sd[k]
        if hasattr(v, "detach"):
            v = v.detach().cpu().numpy()
        return np.ascontiguousarray(v, dtype=np.float32)

    out: dict[str, np.ndarray] = {}
    out["emb.weight"] = get("emb.weight")
    for nm in ("card_in", "team_in", "own_fuse", "global_in", "act_in", "act_fuse", "act_mlp"):
        out[f"{nm}.weight"] = get(f"{nm}.weight")
        out[f"{nm}.bias"] = get(f"{nm}.bias")
    _conv_attn_t2m(get, out, "hand_layer", "hand_attn")
    out["hand_query.weight"] = np.ascontiguousarray(get("hand_query").reshape(1, -1))
    out["cls.weight"] = np.ascontiguousarray(get("cls").reshape(1, -1))
    for i in range(int(cfg["layers"])):
        _conv_attn_t2m(get, out, f"layers.{i}", f"layers.{i}")
    for src, dst in (("value_head.0", "value_fc1"), ("value_head.2", "value_fc2"),
                     ("head.0", "head_fc1"), ("head.2", "head_fc2"), ("head.4", "head_fc3")):
        out[f"{dst}.weight"] = get(f"{src}.weight")
        out[f"{dst}.bias"] = get(f"{src}.bias")
    return out


def mlx_to_torch_state(w: dict[str, np.ndarray]) -> tuple[dict, dict[str, np.ndarray]]:
    """{mlx_key: ndarray} → (cfg, torch_state_dict 的 numpy 版)。cfg 从权重形状反推（v2）。"""
    cfg = dict(V2_DEFAULTS)
    cfg["n_chars"], cfg["emb_dim"] = (int(x) for x in w["emb.weight"].shape)
    cfg["d"] = int(w["cls.weight"].shape[1])
    cfg["hidden"] = int(w["head_fc1.weight"].shape[0])
    cfg["act_d"] = int(w["act_in.weight"].shape[0])
    cfg["hand_d"] = int(w["hand_query.weight"].shape[1])
    cfg["layers"] = len({k.split(".")[1] for k in w if k.startswith("layers.")})
    out: dict[str, np.ndarray] = {}
    out["emb.weight"] = w["emb.weight"]
    for nm in ("card_in", "team_in", "own_fuse", "global_in", "act_in", "act_fuse", "act_mlp"):
        out[f"{nm}.weight"] = w[f"{nm}.weight"]
        out[f"{nm}.bias"] = w[f"{nm}.bias"]
    _conv_attn_m2t(w, out, "hand_attn", "hand_layer")
    out["hand_query"] = np.ascontiguousarray(w["hand_query.weight"].reshape(-1))
    out["cls"] = np.ascontiguousarray(w["cls.weight"].reshape(-1))
    for i in range(cfg["layers"]):
        _conv_attn_m2t(w, out, f"layers.{i}", f"layers.{i}")
    for src, dst in (("value_fc1", "value_head.0"), ("value_fc2", "value_head.2"),
                     ("head_fc1", "head.0"), ("head_fc2", "head.2"), ("head_fc3", "head.4")):
        out[f"{dst}.weight"] = w[f"{src}.weight"]
        out[f"{dst}.bias"] = w[f"{src}.bias"]
    return cfg, out


# ----------------------------------------------------------------------
# numpy 参考前向（逐行对应 ai/mlx_model.py 的 MLXActionScorerV2，用于数值校验）
# ----------------------------------------------------------------------
def _np_silu(x):
    return x / (1.0 + np.exp(-x))


def _np_gelu(x):
    from math import erf, sqrt
    v = np.vectorize(erf)(x / sqrt(2.0))
    return 0.5 * x * (1.0 + v)


def _np_ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def _np_attn(x, pad, w, p, heads):
    b, l, d = x.shape
    hd = d // heads

    def lin(inp, nm):
        return inp @ w[f"{p}.{nm}.weight"].T + w[f"{p}.{nm}.bias"]

    h = _np_ln(x, w[f"{p}.norm1.weight"], w[f"{p}.norm1.bias"])
    q = lin(h, "q").reshape(b, l, heads, hd).transpose(0, 2, 1, 3)
    k = lin(h, "k").reshape(b, l, heads, hd).transpose(0, 2, 1, 3)
    v = lin(h, "v").reshape(b, l, heads, hd).transpose(0, 2, 1, 3)
    att = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(np.float32(hd))
    if pad is not None:
        att = np.where(pad[:, None, None, :], np.float32(-1e9), att)
    att = att - att.max(-1, keepdims=True)
    e = np.exp(att)
    att = e / e.sum(-1, keepdims=True)
    out = (att @ v).transpose(0, 2, 1, 3).reshape(b, l, d)
    x = x + (out @ w[f"{p}.o.weight"].T + w[f"{p}.o.bias"])
    h2 = _np_ln(x, w[f"{p}.norm2.weight"], w[f"{p}.norm2.bias"])
    x = x + (_np_gelu(h2 @ w[f"{p}.ff1.weight"].T + w[f"{p}.ff1.bias"]) @ w[f"{p}.ff2.weight"].T
             + w[f"{p}.ff2.bias"])
    return x


def numpy_forward(w: dict, state, hand_ids, hand_feats, act, ch):
    """与 MLXActionScorerV2 相同的前向：返回 (state_emb, scores, value)。B 条样本共用同一批候选 act/ch。"""
    cfg = dict(V2_DEFAULTS)
    cfg["d"] = w["cls.weight"].shape[1]
    n_teams, global_dim = cfg["n_teams"], cfg["global_dim"]
    team_dim = (cfg["state_dim"] - global_dim) // n_teams
    d = cfg["d"]
    b = state.shape[0]
    teams = state[:, : n_teams * team_dim].reshape(b, n_teams, team_dim)
    glob = state[:, n_teams * team_dim: n_teams * team_dim + global_dim]
    valid = hand_feats[:, :, 0] > 0.5
    h = np.concatenate([w["emb.weight"][hand_ids], hand_feats], axis=-1)
    h = h @ w["card_in.weight"].T + w["card_in.bias"]
    pad = (~valid) & valid.any(axis=1, keepdims=True)
    h = _np_attn(h, pad, w, "hand_attn", 4)
    h = h * valid[..., None]
    att = (h * w["hand_query.weight"][0]).sum(-1)
    att = np.where(valid, att, np.float32(-1e9))
    e = np.exp(att - att.max(-1, keepdims=True))
    wgt = e / e.sum(-1, keepdims=True) * valid
    hand_sum = (h * wgt[..., None]).sum(1)
    tt = teams @ w["team_in.weight"].T + w["team_in.bias"]
    own = (np.concatenate([tt[:, 0], hand_sum], axis=-1) @ w["own_fuse.weight"].T + w["own_fuse.bias"])[:, None, :]
    tt = np.concatenate([own, tt[:, 1:]], axis=1)
    g = (glob @ w["global_in.weight"].T + w["global_in.bias"])[:, None, :]
    cls = np.broadcast_to(w["cls.weight"][None], (b, 1, d))
    seq = np.concatenate([cls, g, tt], axis=1)
    for i in range(cfg["layers"]):
        seq = _np_attn(seq, None, w, f"layers.{i}", cfg["heads"])
    emb = seq[:, 0]
    # 动作打分：act/ch 按行对应（[B*K, A] 与 [B*K]，与 torch 的 repeat_interleave 顺序一致）
    k = act.shape[0] // b
    emb_rep = np.repeat(emb, k, axis=0)
    a = _np_silu(act @ w["act_in.weight"].T + w["act_in.bias"])
    x = _np_silu(np.concatenate([a, w["emb.weight"][ch]], axis=-1) @ w["act_fuse.weight"].T + w["act_fuse.bias"])
    x = _np_silu(x @ w["act_mlp.weight"].T + w["act_mlp.bias"])
    hh = _np_silu(np.concatenate([emb_rep, x], axis=-1) @ w["head_fc1.weight"].T + w["head_fc1.bias"])
    hh = _np_silu(hh @ w["head_fc2.weight"].T + w["head_fc2.bias"])
    scores = (hh @ w["head_fc3.weight"].T + w["head_fc3.bias"])[:, 0]
    vv = _np_silu(emb @ w["value_fc1.weight"].T + w["value_fc1.bias"])
    value = (vv @ w["value_fc2.weight"].T + w["value_fc2.bias"])[:, 0]
    return emb, scores.reshape(b, k), value


# ----------------------------------------------------------------------
def _verify(mlx_weights: dict, pt_path: str) -> dict:
    import torch
    from ai.model import ActionScorerV2

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["cfg"])
    arch = cfg.pop("arch", 1)
    cfg["arch"] = arch
    model = ActionScorerV2(**{k: v for k, v in cfg.items() if k != "arch"})
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rng = np.random.default_rng(0)
    b, k = 3, 5
    state = rng.normal(0, 1, (b, 578)).astype(np.float32)
    hand_ids = rng.integers(0, cfg["n_chars"], (b, 20)).astype(np.int64)
    hand_feats = rng.uniform(0, 1, (b, 20, 12)).astype(np.float32)
    hand_feats[:, :, 0] = (rng.uniform(0, 1, (b, 20)) > 0.4).astype(np.float32)
    hand_feats[1, :, 0] = 0.0                                # 测试“手牌全空”分支
    hand_feats[2, :, 0] = 0.0
    hand_feats[2, 3, 0] = 1.0                                # 只有 1 张牌
    act = rng.normal(0, 1, (b, k, cfg["act_dim"])).astype(np.float32)
    ch = rng.integers(0, cfg["n_chars"], (b, k)).astype(np.int64)

    with torch.no_grad():
        emb_t = model.encode_state(torch.from_numpy(state), torch.from_numpy(hand_ids), torch.from_numpy(hand_feats))
        sc_t = model.score(emb_t.repeat_interleave(k, dim=0), torch.from_numpy(act.reshape(b * k, -1)),
                           torch.from_numpy(ch.reshape(b * k))).reshape(b, k).numpy()
        v_t = model.value(emb_t).numpy()
    emb_n, sc_n, v_n = numpy_forward(mlx_weights, state, hand_ids, hand_feats,
                                     act.reshape(b * k, -1), ch.reshape(b * k))
    res = {"emb_max_abs": float(np.abs(emb_t.numpy() - emb_n).max()),
           "score_max_abs": float(np.abs(sc_t - sc_n).max()),
           "value_max_abs": float(np.abs(v_t - v_n).max())}
    if max(res.values()) > 1e-3:
        raise AssertionError(f"权重转换数值不一致: {res}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PyTorch ⇄ MLX 权重转换（v2 模型）")
    ap.add_argument("src", help="源文件：.pt（默认）或 .npz（--to-torch）")
    ap.add_argument("-o", "--out", required=True, help="输出文件：.npz（默认）或 .pt（--to-torch）")
    ap.add_argument("--to-torch", action="store_true", help="MLX .npz → PyTorch .pt")
    ap.add_argument("--verify", action="store_true", help="（torch→mlx）用 numpy 参考前向比对数值一致性")
    args = ap.parse_args(argv)

    if args.to_torch:
        import torch
        from ai.model import ActionScorerV2

        w = {k: np.asarray(v, dtype=np.float32) for k, v in np.load(args.src).items()}
        cfg, sd = mlx_to_torch_state(w)
        model = ActionScorerV2(**cfg)
        model.load_state_dict({k: torch.from_numpy(v) for k, v in sd.items()})
        meta = {"source": f"mlx:{Path(args.src).name}", "arch": 2}
        torch.save({"cfg": dict(cfg, arch=2), "state_dict": model.state_dict(), "meta": meta}, args.out)
        print(f"[mlx_convert] {args.src} → {args.out}  （cfg: layers={cfg['layers']} d={cfg['d']} n_chars={cfg['n_chars']}）")
        return 0

    import torch

    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["cfg"])
    w = torch_to_mlx_state(ckpt["state_dict"], cfg)
    np.savez(args.out, **w)   # 纯 float32 数组，MLX 侧 mx.load() 直接读
    total = sum(int(v.size) for v in w.values())
    print(f"[mlx_convert] {args.src} → {args.out}  （{len(w)} 个张量，{total:,} 参数，float32）")
    if args.verify:
        res = _verify(w, args.src)
        print("[mlx_convert] 数值校验通过（numpy 参考前向 vs PyTorch）:", json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())