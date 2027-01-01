"""PovertyAI（穷AI）—— 贫穷变体专用：Master 式搜索 + 神经网络价值/策略混合。

做法：
  1. 搜索框架沿用 MasterAI（本回合 beam + 真实模拟对手整回合 + 知命赌命能量扫描）；
  2. 叶子评估 = 手写 evaluate（对手回合模拟后） + nn_w × (神经网络价值头 − 0.5) × 40；
     神经网络价值来自 ai/checkpoints/poverty_v2.pt（贫穷变体 2–12 人局 13k 决策 BC 训练）。
  3. 没有模型文件时退化为纯 MasterAI。

用法：make_agent_from_spec("poverty") → PovertyAI（见 ai/registry.py）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .master import WIN, MasterAI

AI_ROOT = Path(__file__).resolve().parent
CKPT = AI_ROOT / "checkpoints" / "poverty_v2.pt"


def _load(model_path: str | None = None):
    from .registry import load_nn
    return load_nn(str(model_path or CKPT))


class PovertyAI(MasterAI):
    name = "poverty"

    def __init__(self, seed: int | None = None, model_path: str | None = None,
                 nn_w: float = 1.0, nn_scale: float = 40.0, **kw):
        kw.setdefault("opp_model", "strong")
        super().__init__(seed=seed, **kw)
        self.nn_w = nn_w
        self.nn_scale = nn_scale
        self._nn = None
        try:
            p = Path(model_path) if model_path else CKPT
            if p.exists():
                self._nn = _load(str(p))
        except Exception:
            self._nn = None

    # ------------------------------------------------------------------
    def _nn_value(self, g, tid: int) -> float | None:
        if self._nn is None:
            return None
        model, spec = self._nn
        try:
            f = spec.encode_full(g, tid)
            with torch.no_grad():
                emb = model.encode_state(
                    torch.from_numpy(f["state"]).unsqueeze(0),
                    torch.from_numpy(f["hand_ids"]).long().unsqueeze(0),
                    torch.from_numpy(f["hand_feats"]).unsqueeze(0))
                return float(model.value(emb)[0])
        except Exception:
            return None

    def _leaf_value(self, g, tid: int) -> float:
        base = super()._leaf_value(g, tid)
        if self.nn_w <= 0 or abs(base) >= WIN / 2:
            return base
        v = self._nn_value(g, tid)
        if v is None:
            return base
        return base + self.nn_w * self.nn_scale * (v - 0.5)