"""状态 / 动作特征化：固定维度向量，供神经网络打分。"""
from __future__ import annotations

import numpy as np

from engine.engine import Game

try:
    import fastbuild as _fb
    _FC = _fb.load()
except Exception:  # noqa: BLE001
    _FC = None

MAX_TEAMS = 6
MAX_HAND = 20
HAND_SLOTS = 20
HAND_FEAT = 12
WATCH_EFFECTS = 0  # 由 FeatureSpec 运行期填充


class FeatureSpec:
    def __init__(self, assets, max_teams: int = MAX_TEAMS, blind: bool = False):
        self.assets = assets
        self.max_teams = int(max_teams)
        # blind=True：公平模式——对「别人的队伍」只编码公开信息（手牌张数/护盾/能量点/行动值/
        # 速度/效果/存活），不编码对手手牌内容能推出来的东西（几张五星、手牌能量、终结技就绪数）。
        self.blind = bool(blind)
        self.char_keys: list[str] = list(assets.char_keys)
        self.char_index = {k: i + 1 for i, k in enumerate(self.char_keys)}  # 0 = 未知/STOP
        self.n_chars = len(self.char_keys) + 1
        self.effect_keys: list[str] = [assets.effects[eid]["key"] for eid in sorted(assets.effects)]
        self.effect_index = {k: i for i, k in enumerate(self.effect_keys)}
        self.n_effects = len(self.effect_keys)
        # 每个队伍槽：13 个标量 + n_effects
        self.team_dim = 13 + self.n_effects
        self.global_dim = 8
        self.state_dim = self.max_teams * self.team_dim + self.global_dim
        # 动作标量：4(kind one-hot+stop) + 6(card 基础) + 12(动作/目标) = 22
        self.act_dim = 22
        self.neg_k = 4
        # C 扩展的预处理参数包（避免 C 里反复读属性）
        self._c_info = None
        if _FC is not None and hasattr(_FC, "feature_full"):
            self._c_info = (
                self.max_teams, 1 if self.blind else 0, self.team_dim, self.global_dim,
                self.state_dim, self.char_index, self.effect_index, self.assets, self.act_dim,
            )

    # ------------------------------------------------------------------
    def team_slot(self, game: Game, team, is_me: bool) -> np.ndarray:
        v = np.zeros(self.team_dim, dtype=np.float32)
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
        if self.blind and not is_me:
            # 对手隐藏信息清零：v[7] 手牌速度、v[9] 五星张数、v[10] 手牌最大能量、
            # v[11] 手牌能量和、v[12] 终结技就绪数 —— 这些都只有看到对手手牌才知道
            v[7] = v[9] = v[10] = v[11] = v[12] = 0.0
        off = 13
        for e in team.effects:
            idx = self.effect_index.get(e.key)
            if idx is not None:
                v[off + idx] += min(100.0, float(e.data)) / 50.0
        return v

    def state_vec(self, game: Game, me_tid: int, is_extra: bool = False) -> np.ndarray:
        me = game.team_by_tid(me_tid)
        out = np.zeros(self.state_dim, dtype=np.float32)
        others = [t for t in game.teams if t.tid != me_tid]
        order = [me] + others
        for i, t in enumerate(order[:self.max_teams]):
            out[i * self.team_dim:(i + 1) * self.team_dim] = self.team_slot(game, t, i == 0)
        g0 = self.max_teams * self.team_dim
        alive = [t for t in game.teams if t.alive]
        out[g0 + 0] = min(20, me.turn_index) / 10.0
        out[g0 + 1] = min(150, len(game.deck)) / 100.0
        out[g0 + 2] = min(200, len(game.discard_pile)) / 100.0
        out[g0 + 3] = len(game.teams) / (6.0 if self.max_teams == 6 else float(self.max_teams))
        out[g0 + 4] = len(alive) / (6.0 if self.max_teams == 6 else float(self.max_teams))
        out[g0 + 5] = 1.0 if is_extra else 0.0
        out[g0 + 6] = min(1.0, sum(len(t.hand) for t in alive) / (60.0 if self.max_teams == 6 else 10.0 * self.max_teams))
        out[g0 + 7] = 1.0 if game.duel and me_tid in (game.duel["a"], game.duel["b"]) else 0.0
        return out

    # ------------------------------------------------------------------
    def action_vec(self, game: Game, team, act) -> tuple[np.ndarray, int]:
        """返回 (标量特征 vec[act_dim], 角色索引)。act 可为 None 表示 STOP。"""
        v = np.zeros(self.act_dim, dtype=np.float32)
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
        # 备注：args_sum 与 energy_cost 合入 v[19]? 保持维度 22 不变，已有信息足够
        idx = self.char_index.get(card.key, 0) if card is not None else 0
        return v, idx

    # ------------------------------------------------------------------
    def encode_state(self, game: Game, me_tid: int, is_extra: bool = False) -> np.ndarray:
        return self.state_vec(game, me_tid, is_extra)

    # ------------------------------------------------------------------
    def encode_hand(self, game: Game, team) -> tuple[np.ndarray, np.ndarray]:
        """己方手牌逐张编码：角色索引 [20] + 12 维卡牌特征 [20,12]（0 号槽 = 空槽填充）。"""
        ids = np.zeros(HAND_SLOTS, dtype=np.int64)
        feats = np.zeros((HAND_SLOTS, HAND_FEAT), dtype=np.float32)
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
            f = feats[i]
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
        return ids, feats

    def encode_full(self, game: Game, me_tid: int, is_extra: bool = False) -> dict:
        """v2 输入：{state [578], hand_ids [20], hand_feats [20,12]}。"""
        me = game.team_by_tid(me_tid)
        ids, feats = self.encode_hand(game, me)
        st = self.state_vec(game, me_tid, is_extra)
        return {"state": st, "hand_ids": ids, "hand_feats": feats}


def collate_actions(spec: FeatureSpec, game: Game, team, actions: list) -> tuple[np.ndarray, np.ndarray, list]:
    """把候选动作（含末尾 None=STOP）编码为 (act[N,A], char[N])。"""
    acts = list(actions) + [None]
    a = np.zeros((len(acts), spec.act_dim), dtype=np.float32)
    c = np.zeros((len(acts),), dtype=np.int64)
    for i, act in enumerate(acts):
        a[i], c[i] = spec.action_vec(game, team, act)
    return a, c, acts

# ----------------------------------------------------------------------
# C 加速入口：与上面纯 Python 版逐项等价（不可用时自动回退 Python）
# ----------------------------------------------------------------------
_state_vec_py = FeatureSpec.state_vec
_encode_hand_py = FeatureSpec.encode_hand
_action_vec_py = FeatureSpec.action_vec
_encode_full_py = FeatureSpec.encode_full
_collate_actions_py = collate_actions

if _FC is not None and hasattr(_FC, "feature_full"):
    def _state_vec_c(self, game: Game, me_tid: int, is_extra: bool = False) -> np.ndarray:
        buf = _FC.feature_state(game, self._c_info, int(me_tid), bool(is_extra))
        return np.frombuffer(buf, dtype=np.float32)

    def _encode_hand_c(self, game: Game, team):
        ibuf, fbuf = _FC.feature_hand(game, self._c_info, team)
        return (np.frombuffer(ibuf, dtype=np.int64),
                np.frombuffer(fbuf, dtype=np.float32).reshape(HAND_SLOTS, HAND_FEAT))

    def _action_vec_c(self, game: Game, team, act):
        buf, idx = _FC.feature_action(game, self._c_info, team, act)
        return np.frombuffer(buf, dtype=np.float32), int(idx)

    def _encode_full_c(self, game: Game, me_tid: int, is_extra: bool = False) -> dict:
        sbuf, ibuf, fbuf = _FC.feature_full(game, self._c_info, int(me_tid), bool(is_extra))
        return {
            "state": np.frombuffer(sbuf, dtype=np.float32),
            "hand_ids": np.frombuffer(ibuf, dtype=np.int64),
            "hand_feats": np.frombuffer(fbuf, dtype=np.float32).reshape(HAND_SLOTS, HAND_FEAT),
        }

    def _collate_actions_c(spec: FeatureSpec, game: Game, team, actions: list):
        acts = list(actions) + [None]
        abuf, cbuf = _FC.feature_actions(game, spec._c_info, team, list(actions))
        return (np.frombuffer(abuf, dtype=np.float32).reshape(len(acts), spec.act_dim),
                np.frombuffer(cbuf, dtype=np.int64), acts)

    FeatureSpec.state_vec = _state_vec_c
    FeatureSpec.encode_hand = _encode_hand_c
    FeatureSpec.action_vec = _action_vec_c
    FeatureSpec.encode_full = _encode_full_c
    collate_actions = _collate_actions_c
