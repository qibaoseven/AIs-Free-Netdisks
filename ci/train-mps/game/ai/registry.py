"""AI 工厂：把字符串规格解析为控制器。供 CLI / TUI / arena 使用。

规格示例：
  random | weak | greedy | strong        —— 四版基准 AI
  nn                                      —— 自动加载默认模型（nn_v2_best.pt > ladder_v2/*FINAL.pt > nn_best.pt > ladder/*FINAL.pt）
  nn:ai/checkpoints/ladder/attempt01_FINAL.pt   —— 指定模型路径
"""
from __future__ import annotations

import glob
from pathlib import Path

from engine.assets import get_assets

from .baselines import AGENTS, make_agent

AI_ROOT = Path(__file__).resolve().parent
NN_NAMES = ("nn", "neural", "ai", "真ai", "神经")
_MODEL_CACHE: dict[str, object] = {}


def default_nn_path() -> str:
    patterns = [
        str(AI_ROOT / "checkpoints" / "nn_v2_best.pt"),
        str(AI_ROOT / "checkpoints" / "ladder_v2" / "*FINAL.pt"),
        str(AI_ROOT / "checkpoints" / "nn_best.pt"),
        str(AI_ROOT / "checkpoints" / "ladder" / "*FINAL.pt"),
        str(AI_ROOT / "checkpoints" / "*.pt"),
        str(AI_ROOT / "checkpoints" / "ladder" / "attempt*_*.pt"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat), key=lambda p: (Path(p).stat().st_mtime, p))
        if hits:
            return hits[-1]
    raise FileNotFoundError("没有找到训练好的神经网络模型，请先运行：python3 -m ai.ladder")


def load_nn(path: str | None = None, device: str = "cpu"):
    """加载并缓存 (model, spec)；device 可传 cpu/cuda:0/mps/...。"""
    from .features import FeatureSpec
    from .model import load_model

    p = path or default_nn_path()
    key = (p, str(device))
    if key not in _MODEL_CACHE:
        model, meta = load_model(p, device=device)
        n_teams = int(getattr(model, "n_teams", 6) or 6)
        _MODEL_CACHE[key] = (model, FeatureSpec(get_assets(), max_teams=n_teams, blind=True))  # 普通 AI 也只看得见公开信息
    return _MODEL_CACHE[key]


def make_agent_from_spec(spec_str: str, seed: int | None = None, device: str = "cpu"):
    s = (spec_str or "").strip()
    if s in AGENTS:
        return make_agent(s, seed)
    low = s.lower()
    if low in NN_NAMES or low.startswith("nn:") or low.startswith("nn="):
        from .nn_agent import NNAgent
        path = None
        if ":" in s:
            path = s.split(":", 1)[1].strip() or None
        elif "=" in s:
            path = s.split("=", 1)[1].strip() or None
        model, spec = load_nn(path, device=device)
        ag = NNAgent(model, spec, seed=seed)
        ag.name = "nn"
        return ag
    if low in ("oracle", "神谕", "强ai", "强档ai", "强档", "cheat") or low.startswith("oracle:") or low.startswith("神谕:"):
        # 神谕/强档 AI = 纯程序：情报(种子+历史 → 全知) + 用对手真实程序预测 + 全路径推演（不含神经网络）
        #   oracle            → 自动识别对手的真实 agent（识别不到用 strong 兜底）
        #   oracle:greedy     → 强制假设对手是 greedy
        from .oracle_ai import OracleAI
        path = s.split(":", 1)[1].strip() if ":" in s else None
        ag = OracleAI(seed=seed, opp_model=path or None)
        ag.name = "神谕"
        return ag
    if low in ("poverty", "穷ai", "穷", "贫穷ai"):
        # 贫穷变体专用：PovertyAI = Master 式搜索 + 神经网络(poverty_v2.pt)价值混合
        from .poverty_ai import PovertyAI
        ag = PovertyAI(seed=seed)
        ag.name = "穷AI"
        return ag
    if low in ("poverty_nn", "穷nn", "纯nn"):
        # 纯神经网络（BC 行为克隆版，弱小，留作对照）
        from .nn_agent import NNAgent
        ckpt = AI_ROOT / "checkpoints" / "poverty_v2.pt"
        model, spec = load_nn(str(ckpt) if ckpt.exists() else None, device=device)
        ag = NNAgent(model, spec, seed=seed)
        ag.name = "穷NN"
        return ag
    if low in ("master", "大师", "strong+", "master+"):
        from .master import MasterAI
        ag = MasterAI(seed=seed)
        ag.name = "master"
        return ag
    if low in ("rollout", "推演"):
        from .rollout_ai import RolloutAI
        ag = RolloutAI(seed=seed)
        ag.name = "rollout"
        return ag
    raise ValueError(f"未知 AI 规格：{spec_str!r}（可选：random / weak / greedy / strong / master / rollout / nn[:模型路径]）")


def ai_label(spec_str: str) -> str:
    s = spec_str.strip()
    if s in AGENTS:
        return {"random": "混乱", "weak": "弱", "greedy": "贪心", "strong": "强"}[s]
    low = s.lower()
    if low in NN_NAMES or low.startswith("nn:") or low.startswith("nn="):
        return "神经网络"
    if low in ("poverty", "穷ai", "穷", "贫穷ai"):
        return "穷AI"
    if low in ("poverty_nn", "穷nn", "纯nn"):
        return "穷NN"
    if low in ("master", "大师", "strong+", "master+"):
        return "大师"
    if low in ("rollout", "推演"):
        return "推演"
    return s