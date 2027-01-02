"""神经网络模型（PyTorch，纯 CPU）。

- ActionScorer    v1（历史版本，498,114 参数）：把状态 578 维直接拼进 MLP 打分，只看到手牌“统计量”。
- ActionScorerV2  v2（默认，约 4.8M 参数）：
    * 手牌逐张编码：角色 Embedding + 12 维卡牌特征 → 手牌 token → 自注意力 1 层 → 注意力池化；
    * 队伍 token：6 个队伍槽（95 维：13 统计 + 82 效果）+ 全局 8 维 + CLS，5 层 Transformer（d=256, 8 头）；
    * 动作编码：动作 22 维 + 角色 Embedding → 128 维；
    * 打分器：[状态 256 + 动作 128] → 512 → 512 → 1；价值头 256 → 256 → 1。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActionScorer(nn.Module):
    """v1：扁平 MLP。"""
    arch = 1

    def __init__(self, state_dim: int, act_dim: int, n_chars: int, emb_dim: int = 16, hidden: int = 384):
        super().__init__()
        self.cfg = dict(state_dim=state_dim, act_dim=act_dim, n_chars=n_chars, emb_dim=emb_dim, hidden=hidden)
        self.emb = nn.Embedding(n_chars, emb_dim)
        in_dim = state_dim + act_dim + emb_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(state_dim, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def score(self, state: torch.Tensor, act: torch.Tensor, ch: torch.Tensor) -> torch.Tensor:
        """v1：state [B,S], act [B,A], ch [B] → [B]"""
        x = torch.cat([state, act, self.emb(ch)], dim=-1)
        return self.trunk(x).squeeze(-1)

    def score_candidates(self, state: torch.Tensor, act: torch.Tensor, ch: torch.Tensor) -> torch.Tensor:
        k = act.shape[0]
        s = state.unsqueeze(0).expand(k, -1)
        return self.score(s, act, ch)

    def value(self, state: torch.Tensor) -> torch.Tensor:
        return self.value_head(state).squeeze(-1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str, meta: dict | None = None) -> None:
        torch.save({"cfg": self.cfg, "state_dict": self.state_dict(), "meta": meta or {}}, path)


class ActionScorerV2(nn.Module):
    """v2：手牌逐张 Transformer + 队伍 token Transformer，容量以 4–5M 参数为目标。"""
    arch = 2

    def __init__(self, state_dim: int = 578, act_dim: int = 22, n_chars: int = 100,
                 emb_dim: int = 64, hand_slots: int = 20, hand_feat: int = 12,
                 hand_d: int = 128, d: int = 256, layers: int = 5, heads: int = 8,
                 act_d: int = 128, hidden: int = 512, n_teams: int = 6, global_dim: int = 8):
        super().__init__()
        team_dim = (state_dim - global_dim) // n_teams
        self.cfg = dict(state_dim=state_dim, act_dim=act_dim, n_chars=n_chars, emb_dim=emb_dim,
                        hand_slots=hand_slots, hand_feat=hand_feat, hand_d=hand_d, d=d, layers=layers,
                        heads=heads, act_d=act_d, hidden=hidden, n_teams=n_teams, global_dim=global_dim)
        self.team_dim = team_dim
        self.n_teams = n_teams
        self.global_dim = global_dim
        self.hand_slots = hand_slots
        self.emb = nn.Embedding(n_chars, emb_dim)

        # —— 手牌逐张编码 ——
        self.card_in = nn.Linear(emb_dim + hand_feat, hand_d)
        self.hand_layer = nn.TransformerEncoderLayer(
            hand_d, nhead=4, dim_feedforward=2 * hand_d, dropout=0.0,
            batch_first=True, norm_first=True, activation="gelu")
        self.hand_query = nn.Parameter(torch.randn(hand_d) * 0.02)

        # —— 队伍 token ——
        self.team_in = nn.Linear(team_dim, d)
        self.own_fuse = nn.Linear(d + hand_d, d)
        self.global_in = nn.Linear(global_dim, d)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, nhead=heads, dim_feedforward=4 * d, dropout=0.0,
                                       batch_first=True, norm_first=True, activation="gelu")
            for _ in range(layers)])

        # —— 头 ——
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.act_in = nn.Linear(act_dim, act_d)
        self.act_fuse = nn.Linear(act_d + emb_dim, act_d)
        self.act_mlp = nn.Linear(act_d, act_d)
        self.head = nn.Sequential(
            nn.Linear(d + act_d, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    # ------------------------------------------------------------------
    def encode_state(self, state: torch.Tensor, hand_ids: torch.Tensor, hand_feats: torch.Tensor) -> torch.Tensor:
        """state [B,578], hand_ids [B,20], hand_feats [B,20,12] → state_emb [B,d]"""
        b = state.shape[0]
        teams = state[:, : self.n_teams * self.team_dim].reshape(b, self.n_teams, self.team_dim)
        glob = state[:, self.n_teams * self.team_dim: self.n_teams * self.team_dim + self.global_dim]
        valid = hand_feats[:, :, 0] > 0.5                                   # [B,20]
        h = torch.cat([self.emb(hand_ids), hand_feats], dim=-1)             # [B,20,emb+12]
        h = self.card_in(h)                                                  # [B,20,hand_d]
        pad = ~valid
        has_any = valid.any(dim=1, keepdim=True)
        h = self.hand_layer(h, src_key_padding_mask=(pad & has_any))        # 全 pad 行不屏蔽，避免 NaN
        h = h * valid.unsqueeze(-1)
        att = (h * self.hand_query).sum(-1)                                  # [B,20]
        att = att.masked_fill(~valid, -1e9)
        w = torch.softmax(att, dim=-1) * valid                               # [B,20]
        hand_sum = (h * w.unsqueeze(-1)).sum(dim=1)                          # [B,hand_d]

        tt = self.team_in(teams)                                             # [B,6,d]
        own = self.own_fuse(torch.cat([tt[:, 0], hand_sum], dim=-1)).unsqueeze(1)
        tt = torch.cat([own, tt[:, 1:]], dim=1)
        g = self.global_in(glob).unsqueeze(1)
        cls = self.cls.view(1, 1, -1).expand(b, 1, -1)
        seq = torch.cat([cls, g, tt], dim=1)                                 # [B,8,d]
        for layer in self.layers:
            seq = layer(seq)
        return seq[:, 0]

    def encode_act(self, act: torch.Tensor, ch: torch.Tensor) -> torch.Tensor:
        a = F.silu(self.act_in(act))
        x = F.silu(self.act_fuse(torch.cat([a, self.emb(ch)], dim=-1)))
        return F.silu(self.act_mlp(x))

    def score(self, state_emb: torch.Tensor, act: torch.Tensor, ch: torch.Tensor) -> torch.Tensor:
        """state_emb [B,d], act [B,A], ch [B] → [B]"""
        x = torch.cat([state_emb, self.encode_act(act, ch)], dim=-1)
        return self.head(x).squeeze(-1)

    def score_candidates(self, state_emb: torch.Tensor, act: torch.Tensor, ch: torch.Tensor) -> torch.Tensor:
        """state_emb [d], act [K,A], ch [K] → [K]"""
        k = act.shape[0]
        s = state_emb.unsqueeze(0).expand(k, -1)
        return self.score(s, act, ch)

    def value(self, state_emb: torch.Tensor) -> torch.Tensor:
        return self.value_head(state_emb).squeeze(-1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: str, meta: dict | None = None) -> None:
        torch.save({"cfg": dict(self.cfg, arch=2), "state_dict": self.state_dict(), "meta": meta or {}}, path)


def load_model(path: str, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """按 checkpoint 的 cfg.arch 自动选择 v1 / v2 模型类，并放到指定设备（cpu/cuda:0/...）。"""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["cfg"])
    arch = cfg.pop("arch", 1)
    cls = ActionScorerV2 if str(arch) in ("2", "v2") else ActionScorer
    model = cls(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt.get("meta", {})