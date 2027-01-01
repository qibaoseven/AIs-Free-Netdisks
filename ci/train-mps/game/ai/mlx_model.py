"""MLX 版 v2 网络（`MLXActionScorerV2`），与 `ai/model.py` 的 PyTorch `ActionScorerV2` 结构逐层对应。

- 手牌逐张：角色 Embedding + 12 维卡牌特征 → 线性到 128 → 自注意力 1 层（4 头、FFN 256、Pre-LN、GELU）
  → 注意力池化（学到的 query 向量）→ 128 维手牌摘要；
- 队伍 token：6 队 × 95 维 + 全局 8 维 + CLS → 5 层 Transformer（d=256、8 头、FFN 1024）；
- 动作：22 维 + 角色 Embedding → 128 维；打分头 [256+128] → 512 → 512 → 1；价值头 256 → 256 → 1。
- 参数名与 `ai/mlx_convert.py` 写出的 npz 键名一一对应，可直接 load_weights。
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

V2_DEFAULTS = dict(state_dim=578, act_dim=22, n_chars=100, emb_dim=64, hand_slots=20, hand_feat=12,
                   hand_d=128, d=256, layers=5, heads=8, act_d=128, hidden=512, n_teams=6, global_dim=8)


class AttnBlock(nn.Module):
    """Pre-LN Transformer 编码层（自注意力 + GELU FFN），对应 torch 的 TransformerEncoderLayer(norm_first=True)。"""

    def __init__(self, d: int, heads: int, ffn: int):
        super().__init__()
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.norm1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ffn)
        self.ff2 = nn.Linear(ffn, d)

    def __call__(self, x: mx.array, pad: mx.array | None = None) -> mx.array:
        """x [B,L,D]；pad [B,L] bool（True = 被屏蔽的位置）。"""
        b, l, d = x.shape
        h = self.norm1(x)
        q = self.q(h).reshape(b, l, self.heads, self.hd).transpose(0, 2, 1, 3)
        k = self.k(h).reshape(b, l, self.heads, self.hd).transpose(0, 2, 1, 3)
        v = self.v(h).reshape(b, l, self.heads, self.hd).transpose(0, 2, 1, 3)
        att = (q @ k.transpose(0, 1, 3, 2)) / mx.sqrt(mx.array(self.hd, dtype=x.dtype))
        if pad is not None:
            att = mx.where(pad[:, None, None, :], mx.array(-1e9, dtype=att.dtype), att)
        att = mx.softmax(att, axis=-1)
        out = (att @ v).transpose(0, 2, 1, 3).reshape(b, l, d)
        x = x + self.o(out)
        x = x + self.ff2(nn.gelu(self.ff1(self.norm2(x))))
        return x


class MLXActionScorerV2(nn.Module):
    def __init__(self, state_dim: int = 578, act_dim: int = 22, n_chars: int = 100, emb_dim: int = 64,
                 hand_slots: int = 20, hand_feat: int = 12, hand_d: int = 128, d: int = 256, layers: int = 5,
                 heads: int = 8, act_d: int = 128, hidden: int = 512, n_teams: int = 6, global_dim: int = 8):
        super().__init__()
        self.cfg = dict(state_dim=state_dim, act_dim=act_dim, n_chars=n_chars, emb_dim=emb_dim,
                        hand_slots=hand_slots, hand_feat=hand_feat, hand_d=hand_d, d=d, layers=layers,
                        heads=heads, act_d=act_d, hidden=hidden, n_teams=n_teams, global_dim=global_dim)
        self.team_dim = (state_dim - global_dim) // n_teams
        self.n_teams = n_teams
        self.global_dim = global_dim
        self.hand_slots = hand_slots
        self.d = d
        # —— 手牌逐张编码 ——
        self.emb = nn.Embedding(n_chars, emb_dim)
        self.card_in = nn.Linear(emb_dim + hand_feat, hand_d)
        self.hand_attn = AttnBlock(hand_d, 4, 2 * hand_d)
        self.hand_query = nn.Linear(hand_d, 1, bias=False)   # 学到的池化 query（torch 里是 [hand_d] 参数）
        # —— 队伍 token ——
        self.team_in = nn.Linear(self.team_dim, d)
        self.own_fuse = nn.Linear(d + hand_d, d)
        self.global_in = nn.Linear(global_dim, d)
        self.cls = nn.Embedding(1, d)                        # CLS token（torch 里是 [d] 参数）
        self.layers = [AttnBlock(d, heads, 4 * d) for _ in range(layers)]
        # —— 头 ——
        self.value_fc1 = nn.Linear(d, d)
        self.value_fc2 = nn.Linear(d, 1)
        self.act_in = nn.Linear(act_dim, act_d)
        self.act_fuse = nn.Linear(act_d + emb_dim, act_d)
        self.act_mlp = nn.Linear(act_d, act_d)
        self.head_fc1 = nn.Linear(d + act_d, hidden)
        self.head_fc2 = nn.Linear(hidden, hidden)
        self.head_fc3 = nn.Linear(hidden, 1)

    # ------------------------------------------------------------------
    def encode_state(self, state: mx.array, hand_ids: mx.array, hand_feats: mx.array) -> mx.array:
        """state [B,578] float32, hand_ids [B,20] int32, hand_feats [B,20,12] float32 → [B,d]。"""
        b = state.shape[0]
        teams = state[:, : self.n_teams * self.team_dim].reshape(b, self.n_teams, self.team_dim)
        glob = state[:, self.n_teams * self.team_dim: self.n_teams * self.team_dim + self.global_dim]
        valid = hand_feats[:, :, 0] > 0.5
        h = mx.concatenate([self.emb(hand_ids), hand_feats], axis=-1)
        h = self.card_in(h)
        pad = mx.logical_and(mx.logical_not(valid), mx.any(valid, axis=1, keepdims=True))
        h = self.hand_attn(h, pad=pad)
        h = h * mx.expand_dims(valid, axis=-1)
        att = (h * self.hand_query.weight[0]).sum(axis=-1)
        att = mx.where(valid, att, mx.array(-1e9, dtype=att.dtype))
        w = mx.softmax(att, axis=-1) * valid
        hand_sum = (h * mx.expand_dims(w, axis=-1)).sum(axis=1)
        tt = self.team_in(teams)
        own = mx.expand_dims(self.own_fuse(mx.concatenate([tt[:, 0], hand_sum], axis=-1)), axis=1)
        tt = mx.concatenate([own, tt[:, 1:]], axis=1)
        g = mx.expand_dims(self.global_in(glob), axis=1)
        cls = mx.broadcast_to(self.cls.weight[None, :, :], (b, 1, self.d))
        seq = mx.concatenate([cls, g, tt], axis=1)
        for layer in self.layers:
            seq = layer(seq)
        return seq[:, 0]

    def encode_act(self, act: mx.array, ch: mx.array) -> mx.array:
        a = nn.silu(self.act_in(act))
        x = nn.silu(self.act_fuse(mx.concatenate([a, self.emb(ch)], axis=-1)))
        return nn.silu(self.act_mlp(x))

    def score(self, state_emb: mx.array, act: mx.array, ch: mx.array) -> mx.array:
        """[B,d], [B,A], [B] → [B]"""
        x = mx.concatenate([state_emb, self.encode_act(act, ch)], axis=-1)
        h = nn.silu(self.head_fc1(x))
        h = nn.silu(self.head_fc2(h))
        return self.head_fc3(h)[:, 0]

    def score_candidates(self, state_emb: mx.array, act: mx.array, ch: mx.array) -> mx.array:
        """[d], [K,A], [K] → [K]"""
        k = act.shape[0]
        s = mx.broadcast_to(state_emb[None, :], (k, self.d))
        return self.score(s, act, ch)

    def value(self, state_emb: mx.array) -> mx.array:
        return self.value_fc2(nn.silu(self.value_fc1(state_emb)))[:, 0]

    # ------------------------------------------------------------------
    def n_params(self) -> int:
        return sum(int(v.size) for _, v in tree_flatten(self.parameters()))

    def save_npz(self, path: str) -> int:
        """参数存成纯 float32 的 npz（纯 MLX：mx.savez；键名与参数树一致），供 mlx_selfplay / mlx_convert 换用。"""
        params = {k: v.astype(mx.float32) for k, v in tree_flatten(self.parameters())}
        mx.savez(str(path), **params)
        return sum(int(v.size) for v in params.values())

    def load_npz(self, path: str) -> None:
        d = mx.load(str(path))
        weights = []
        for k, v in d.items():
            if not isinstance(k, str) or k.startswith("__"):
                continue
            if not hasattr(v, "dtype") or v.dtype not in (mx.float32, mx.float16, mx.bfloat16):
                continue     # 跳过元数据等非浮点条目
            weights.append((k, v.astype(mx.float32) if v.dtype != mx.float32 else v))
        self.load_weights(weights)


def build_model(cfg: dict | None = None) -> MLXActionScorerV2:
    cfg = dict(V2_DEFAULTS if cfg is None else cfg)
    cfg.pop("arch", None)
    return MLXActionScorerV2(**{k: v for k, v in cfg.items() if k in V2_DEFAULTS})