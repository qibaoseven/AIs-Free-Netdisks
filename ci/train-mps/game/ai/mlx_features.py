"""MLX 版特征化（纯 Python + MLX，**不依赖 numpy**）。

与 `ai/features.py` 的 `FeatureSpec` 逐字段一致：
  - 状态 578 维 = 6 个队伍槽 × 95（13 标量 + 82 效果层数）+ 8 维全局；
  - 动作 22 维 + 角色索引（0 = 未知/STOP）；
  - 手牌 20 槽 × 12 维（0 号槽为占位）。
只是内部用 Python list 组装、输出直接是 `mx.array`，给 `ai/mlx_selfplay.py` 用。
"""
from __future__ import annotations

import mlx.core as mx

MAX_TEAMS = 6
MAX_HAND = 20
HAND_SLOTS = 20
HAND_FEAT = 12


class MLXFeatureSpec:
    def __init__(self, assets):
        self.assets = assets
        self.char_keys: list[str] = list(assets.char_keys)
        self.char_index = {k: i + 1 for i, k in enumerate(self.char_keys)}   # 0 = 未知/STOP
        self.n_chars = len(self.char_keys) + 1
        self.effect_keys: list[str] = [assets.effects[eid]["key"] for eid in sorted(assets.effects)]
        self.effect_index = {k: i for i, k in enumerate(self.effect_keys)}
        self.n_effects = len(self.effect_keys)
        self.team_dim = 13 + self.n_effects
        self.global_dim = 8
        self.state_dim = MAX_TEAMS * self.team_dim + self.global_dim
        self.act_dim = 22
        self.neg_k = 4

    # ------------------------------------------------------------------
    def team_slot(self, game, team, is_me: bool) -> list[float]:
        v = [0.0] * self.team_dim
        kit_skills = 0
        ults_ready = 0
        max_energy = 0.0
        energy_sum = 0.0
        n5 = 0
        for c in team.hand:
            cap = max(1.0, float(game.energy_cap(c)))
            max_energy = max(max_energy, c.energy / cap)
            energy_sum += c.energy / cap
            if c.stars >= 5:
                n5 += 1
            kit = self.assets.kit(c.key)
            if kit.get("skills") and not (team.has_effect("LOCK5") and c.stars >= 5):
                kit_skills += 1
            if game.ult_ready(team, c):
                ults_ready += 1
        v[0] = 1.0
        v[1] = 1.0 if is_me else 0.0
        v[2] = 1.0 if team.alive else 0.0
        v[3] = min(MAX_HAND, len(team.hand)) / MAX_HAND
        v[4] = min(60.0, team.shield_total()) / 30.0
        v[5] = team.sp / 5.0
        v[6] = min(60.0, team.av) / 20.0
        v[7] = team.speed() / 18.0
        v[8] = min(12, len(team.effects)) / 10.0
        v[9] = n5 / 10.0
        v[10] = max_energy
        v[11] = min(3.0, energy_sum / 2.0)
        v[12] = min(5, ults_ready) / 5.0
        off = 13
        for e in team.effects:
            idx = self.effect_index.get(e.key)
            if idx is not None:
                v[off + idx] += min(100.0, float(e.data)) / 50.0
        return v

    def state_vec(self, game, me_tid: int, is_extra: bool = False) -> list[float]:
        me = game.team_by_tid(me_tid)
        out = [0.0] * self.state_dim
        others = [t for t in game.teams if t.tid != me_tid]
        order = [me] + others
        for i, t in enumerate(order[:MAX_TEAMS]):
            base = i * self.team_dim
            out[base:base + self.team_dim] = self.team_slot(game, t, i == 0)
        g0 = MAX_TEAMS * self.team_dim
        alive = [t for t in game.teams if t.alive]
        out[g0 + 0] = min(20, me.turn_index) / 10.0
        out[g0 + 1] = min(150, len(game.deck)) / 100.0
        out[g0 + 2] = min(200, len(game.discard_pile)) / 100.0
        out[g0 + 3] = len(game.teams) / 6.0
        out[g0 + 4] = len(alive) / 6.0
        out[g0 + 5] = 1.0 if is_extra else 0.0
        out[g0 + 6] = min(1.0, sum(len(t.hand) for t in alive) / 60.0)
        out[g0 + 7] = 1.0 if game.duel and me_tid in (game.duel["a"], game.duel["b"]) else 0.0
        return out

    # ------------------------------------------------------------------
    def action_vec(self, game, team, act) -> tuple[list[float], int]:
        """返回 (22 维标量特征 list, 角色索引)。act 为 None 表示 STOP。"""
        v = [0.0] * self.act_dim
        if act is None or act.kind == "stop":
            v[3] = 1.0
            return v, 0
        card = None
        for c in team.hand:
            if c.uid == act.card_uid:
                card = c
                break
        kit = self.assets.kit(card.key) if card is not None else {}
        if act.kind == "basic":
            v[0] = 1.0
            sd = game.basic_option(team, card) or kit.get("skills", {}).get("basic") or self.assets.standard.get("basic", {})
        elif act.kind == "skill":
            v[1] = 1.0
            sd = kit.get("skills", {}).get(act.skill_name, {})
        else:
            v[2] = 1.0
            sd = kit.get("skills", {}).get("ult", {})
        if sd.get("kind") in ("enhanced_basic", "enhanced_skill"):
            v[4] = 1.0
        if card is not None:
            v[5] = card.stars / 5.0
            v[6] = card.energy / max(1.0, float(game.energy_cap(card)))
            v[7] = card.speed() / 18.0
            v[8] = 1.0 if card.basic_used > 0 else 0.0
            v[9] = min(3, card.skill_used) / 3.0
            v[10] = 1.0 if game.basic_option(team, card) is not None else 0.0
            v[11] = 1.0
        needs = int(sd.get("needs", 0))
        tg = [game.team_by_tid(t) for t in act.targets]
        tg = [t for t in tg if t is not None and t.alive]
        v[12] = needs / 3.0
        v[13] = min(3, len(tg)) / 3.0
        if tg:
            hands = [len(t.hand) for t in tg]
            v[14] = min(20, min(hands)) / 20.0
            v[15] = min(20, max(hands)) / 20.0
            v[16] = min(60, sum(hands)) / 20.0
            v[17] = min(60, sum(t.shield_total() for t in tg)) / 20.0
            vuln = 0
            for t in tg:
                vuln += t.effect_sum("VULN", "HYS_VULN", "FINALITY", "PEARL_MARK", "HAPPY_T")
            v[18] = min(300, vuln) / 100.0
            v[19] = sum(1 for h in hands if h <= 2) / 3.0
        cost = sd.get("sp_cost", 1)
        if isinstance(cost, list):
            cost = act.args[0] if act.args else cost[0]
        v[20] = float(cost) / 5.0 if act.kind != "ult" else 0.0
        v[21] = 1.0 if act.args else 0.0
        idx = self.char_index.get(card.key, 0) if card is not None else 0
        return v, idx

    # ------------------------------------------------------------------
    def encode_hand(self, game, team) -> tuple[list[int], list[float]]:
        """己方手牌逐张编码：ids[20]（int）+ 展平的 feats 20×12（float）。"""
        ids = [0] * HAND_SLOTS
        feats = [0.0] * (HAND_SLOTS * HAND_FEAT)
        for i, c in enumerate(team.hand[:HAND_SLOTS]):
            ids[i] = self.char_index.get(c.key, 0)
            kit = self.assets.kit(c.key) or {}
            skills = kit.get("skills", {})
            locked5 = team.has_effect("LOCK5") and c.stars >= 5
            can_basic = game.basic_option(team, c) is not None
            has_skill = any(sd.get("kind") in ("skill", "enhanced_skill") for sd in skills.values())
            can_skill = bool(game.skill_options(team, c)) if not locked5 else False
            ult_ready = bool(game.ult_ready(team, c))
            cap = max(1.0, float(game.energy_cap(c)))
            f = [0.0] * HAND_FEAT
            f[0] = 1.0
            f[1] = c.stars / 5.0
            f[2] = min(1.0, c.energy / cap)
            f[3] = c.speed() / 18.0
            f[4] = 1.0 if c.basic_used > 0 else 0.0
            f[5] = min(3, c.skill_used) / 3.0
            f[6] = 1.0 if can_basic else 0.0
            f[7] = 1.0 if (has_skill and can_skill) else 0.0
            f[8] = 1.0 if ult_ready else 0.0
            f[9] = min(1.0, c.extra_basic / 3.0)
            f[10] = min(1.0, float(game.energy_cap(c)) / 500.0)
            f[11] = 1.0 if locked5 else 0.0
            feats[i * HAND_FEAT:(i + 1) * HAND_FEAT] = f
        return ids, feats

    def encode_full(self, game, me_tid: int, is_extra: bool = False) -> dict:
        """v2 输入（直接是 mx.array）：state [578] f32、hand_ids [20] i32、hand_feats [20,12] f32。"""
        me = game.team_by_tid(me_tid)
        ids, feats = self.encode_hand(game, me)
        st = self.state_vec(game, me_tid, is_extra)
        return {"state": mx.array(st, dtype=mx.float32),
                "hand_ids": mx.array(ids, dtype=mx.int32),
                "hand_feats": mx.array(feats, dtype=mx.float32).reshape(HAND_SLOTS, HAND_FEAT)}


def collate_actions_mlx(spec: MLXFeatureSpec, game, team, actions: list):
    """把候选动作（含末尾 None=STOP）编码为 (act[K,22] f32, char[K] i32, acts)。"""
    acts = list(actions) + [None]
    rows: list[float] = []
    chars: list[int] = []
    for act in acts:
        v, idx = spec.action_vec(game, team, act)
        rows.extend(v)
        chars.append(idx)
    a = mx.array(rows, dtype=mx.float32).reshape(len(acts), spec.act_dim)
    c = mx.array(chars, dtype=mx.int32)
    return a, c, acts